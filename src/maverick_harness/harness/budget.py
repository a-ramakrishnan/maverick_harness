"""Cost and token budget configuration, per-call accounting, and enforcement (M10).

Supports optional per-turn and per-session USD cost and billable-token
(uncached input + output) limits configured via CLI flags, ``~/.maverick/budget.toml``,
``<repo>/.maverick/budget.toml`` (project files can only lower limits), and the
interactive ``/budget`` slash command.
"""

from __future__ import annotations

import logging
import math
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from maverick_harness.agent.pricing import (
    PriceTable,
    estimate_cost_usd,
    estimate_input_cost_usd,
    is_local_model,
    load_price_table,
    normalize_model_name,
)

logger = logging.getLogger(__name__)

EXIT_CODE_BUDGET_EXCEEDED = 3
BUDGET_WARN_RATIO = 0.80
BUDGET_WARN_MODEL_NOTE = (
    "[Mel note: 80% of the budget is used; finish this step and wrap up.]"
)

BudgetScope = Literal["turn", "session"]
BudgetDimension = Literal["cost", "tokens"]

_ALLOWED_BUDGET_KEYS: frozenset[str] = frozenset(
    {
        "max_turn_cost",
        "max_turn_cost_usd",
        "max_session_cost",
        "max_session_cost_usd",
        "max_turn_tokens",
        "max_session_tokens",
    }
)


def default_user_budget_path() -> Path:
    """Return the user-level budget config path (``~/.maverick/budget.toml``)."""
    return Path.home() / ".maverick" / "budget.toml"


def project_budget_path(workspace_root: Path | None) -> Path | None:
    """Return ``<workspace_root>/.maverick/budget.toml`` when a workspace is known."""
    if workspace_root is None:
        return None
    return workspace_root.resolve() / ".maverick" / "budget.toml"


def format_usd(amount: float | None) -> str:
    """Format a USD dollar amount compactly (4 decimals under $0.01, else 2–4)."""
    if amount is None:
        return "–"
    val = max(0.0, float(amount))
    if val == 0.0:
        return "$0.00"
    if val < 0.01:
        return f"${val:.4f}"
    if val < 1.0:
        return f"${val:.4f}".rstrip("0").rstrip(".")
    return f"${val:.2f}"


def format_tokens(count: int) -> str:
    """Format a token count with thousands separators."""
    return f"{max(0, int(count)):,}"


def billable_tokens(
    input_tokens: int,
    output_tokens: int,
    cache_read_tokens: int = 0,
) -> int:
    """Return uncached input + output tokens (matching M13's token measure)."""
    uncached_in = max(0, int(input_tokens) - max(0, int(cache_read_tokens)))
    return uncached_in + max(0, int(output_tokens))


@dataclass
class BudgetLimits:
    """Optional turn and session limits for USD cost and uncached-in + out tokens."""

    max_turn_cost_usd: float | None = None
    max_session_cost_usd: float | None = None
    max_turn_tokens: int | None = None
    max_session_tokens: int | None = None

    def copy(self) -> BudgetLimits:
        return BudgetLimits(
            max_turn_cost_usd=self.max_turn_cost_usd,
            max_session_cost_usd=self.max_session_cost_usd,
            max_turn_tokens=self.max_turn_tokens,
            max_session_tokens=self.max_session_tokens,
        )

    def has_any_limit(self) -> bool:
        return any(
            v is not None
            for v in (
                self.max_turn_cost_usd,
                self.max_session_cost_usd,
                self.max_turn_tokens,
                self.max_session_tokens,
            )
        )

    def has_cost_limit(self) -> bool:
        return (
            self.max_turn_cost_usd is not None or self.max_session_cost_usd is not None
        )

    def has_token_limit(self) -> bool:
        return self.max_turn_tokens is not None or self.max_session_tokens is not None

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_turn_cost_usd": self.max_turn_cost_usd,
            "max_session_cost_usd": self.max_session_cost_usd,
            "max_turn_tokens": self.max_turn_tokens,
            "max_session_tokens": self.max_session_tokens,
        }

    def summary(self) -> str:
        parts: list[str] = []
        if self.max_turn_cost_usd is not None:
            parts.append(f"turn {format_usd(self.max_turn_cost_usd)}")
        if self.max_session_cost_usd is not None:
            parts.append(f"session {format_usd(self.max_session_cost_usd)}")
        if self.max_turn_tokens is not None:
            parts.append(f"turn {format_tokens(self.max_turn_tokens)} tok")
        if self.max_session_tokens is not None:
            parts.append(f"session {format_tokens(self.max_session_tokens)} tok")
        return ", ".join(parts) if parts else "off"


@dataclass
class ResolvedBudgetConfig:
    """Merged budget limits with user/project provenance and any load warnings."""

    limits: BudgetLimits = field(default_factory=BudgetLimits)
    user_limits: BudgetLimits | None = None
    project_limits: BudgetLimits | None = None
    user_path: Path | None = None
    project_path: Path | None = None
    warnings: list[str] = field(default_factory=list)

    @property
    def project_summary(self) -> str:
        if self.project_limits is None or not self.project_limits.has_any_limit():
            return ""
        return self.project_limits.summary()


def _parse_pos_float(value: Any, *, field_name: str, path: Path) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"'{field_name}' in {path} must be a positive number.")
    fval = float(value)
    if not math.isfinite(fval) or fval <= 0.0:
        raise ValueError(
            f"'{field_name}' in {path} must be a finite number > 0 (got {value!r})."
        )
    return fval


def _parse_pos_int(value: Any, *, field_name: str, path: Path) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(
            f"'{field_name}' in {path} must be a positive integer (got {value!r})."
        )
    return int(value)


def _parse_budget_toml(path: Path) -> BudgetLimits:
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise TypeError(f"Budget config {path} must be a TOML table.")
    # Allow either flat top-level keys or a [budget] subtable.
    if set(raw.keys()) == {"budget"} and isinstance(raw["budget"], dict):
        table = raw["budget"]
    else:
        table = raw
    unknown = set(table.keys()) - _ALLOWED_BUDGET_KEYS
    if unknown:
        raise ValueError(
            f"Unknown key(s) in {path}: {', '.join(sorted(unknown))}. "
            "Allowed: max_turn_cost_usd, max_session_cost_usd, max_turn_tokens, max_session_tokens."
        )
    if "max_turn_cost" in table and "max_turn_cost_usd" in table:
        raise ValueError(
            f"Specify only one of 'max_turn_cost' or 'max_turn_cost_usd' in {path}."
        )
    if "max_session_cost" in table and "max_session_cost_usd" in table:
        raise ValueError(
            f"Specify only one of 'max_session_cost' or 'max_session_cost_usd' in {path}."
        )

    turn_cost_raw = table.get("max_turn_cost_usd", table.get("max_turn_cost"))
    sess_cost_raw = table.get("max_session_cost_usd", table.get("max_session_cost"))
    turn_tok_raw = table.get("max_turn_tokens")
    sess_tok_raw = table.get("max_session_tokens")

    return BudgetLimits(
        max_turn_cost_usd=(
            _parse_pos_float(turn_cost_raw, field_name="max_turn_cost_usd", path=path)
            if turn_cost_raw is not None
            else None
        ),
        max_session_cost_usd=(
            _parse_pos_float(
                sess_cost_raw, field_name="max_session_cost_usd", path=path
            )
            if sess_cost_raw is not None
            else None
        ),
        max_turn_tokens=(
            _parse_pos_int(turn_tok_raw, field_name="max_turn_tokens", path=path)
            if turn_tok_raw is not None
            else None
        ),
        max_session_tokens=(
            _parse_pos_int(sess_tok_raw, field_name="max_session_tokens", path=path)
            if sess_tok_raw is not None
            else None
        ),
    )


def _tighten_float(
    base: float | None,
    proj: float | None,
    *,
    label: str,
    warnings: list[str],
) -> float | None:
    if proj is None:
        return base
    if base is None:
        return proj
    if proj > base:
        warnings.append(
            f"Project budget.toml tried to raise {label} from {format_usd(base)} "
            f"to {format_usd(proj)}; keeping tighter limit {format_usd(base)}."
        )
        return base
    return proj


def _tighten_int(
    base: int | None,
    proj: int | None,
    *,
    label: str,
    warnings: list[str],
) -> int | None:
    if proj is None:
        return base
    if base is None:
        return proj
    if proj > base:
        warnings.append(
            f"Project budget.toml tried to raise {label} from {format_tokens(base)} "
            f"to {format_tokens(proj)}; keeping tighter limit {format_tokens(base)}."
        )
        return base
    return proj


def load_budget_config(
    *,
    workspace_root: Path | None = None,
    user_budget_path: Path | None = None,
    cli_max_turn_cost: float | None = None,
    cli_max_session_cost: float | None = None,
    cli_max_turn_tokens: int | None = None,
    cli_max_session_tokens: int | None = None,
) -> ResolvedBudgetConfig:
    """Load user + project ``budget.toml`` and apply explicit CLI overrides.

    A project's ``.maverick/budget.toml`` can only lower (never raise) limits
    set in ``~/.maverick/budget.toml``. Explicit CLI flags override file defaults
    for the current invocation.
    """
    warnings: list[str] = []
    u_path = (user_budget_path or default_user_budget_path()).resolve()
    p_path = project_budget_path(workspace_root)

    user_limits: BudgetLimits | None = None
    if u_path.is_file():
        try:
            user_limits = _parse_budget_toml(u_path)
        except (OSError, tomllib.TOMLDecodeError, TypeError, ValueError) as exc:
            warnings.append(f"Invalid user budget file '{u_path}': {exc}")

    project_limits: BudgetLimits | None = None
    if p_path is not None and p_path.is_file():
        try:
            project_limits = _parse_budget_toml(p_path)
        except (OSError, tomllib.TOMLDecodeError, TypeError, ValueError) as exc:
            warnings.append(f"Invalid project budget file '{p_path}': {exc}")

    merged = user_limits.copy() if user_limits is not None else BudgetLimits()
    if project_limits is not None:
        merged.max_turn_cost_usd = _tighten_float(
            merged.max_turn_cost_usd,
            project_limits.max_turn_cost_usd,
            label="max_turn_cost_usd",
            warnings=warnings,
        )
        merged.max_session_cost_usd = _tighten_float(
            merged.max_session_cost_usd,
            project_limits.max_session_cost_usd,
            label="max_session_cost_usd",
            warnings=warnings,
        )
        merged.max_turn_tokens = _tighten_int(
            merged.max_turn_tokens,
            project_limits.max_turn_tokens,
            label="max_turn_tokens",
            warnings=warnings,
        )
        merged.max_session_tokens = _tighten_int(
            merged.max_session_tokens,
            project_limits.max_session_tokens,
            label="max_session_tokens",
            warnings=warnings,
        )

    # Explicit CLI flags override file defaults for the current run.
    if cli_max_turn_cost is not None:
        if not math.isfinite(cli_max_turn_cost) or cli_max_turn_cost <= 0:
            raise ValueError("--max-turn-cost must be a positive number.")
        merged.max_turn_cost_usd = float(cli_max_turn_cost)
    if cli_max_session_cost is not None:
        if not math.isfinite(cli_max_session_cost) or cli_max_session_cost <= 0:
            raise ValueError("--max-session-cost must be a positive number.")
        merged.max_session_cost_usd = float(cli_max_session_cost)
    if cli_max_turn_tokens is not None:
        if cli_max_turn_tokens <= 0:
            raise ValueError("--max-turn-tokens must be a positive integer.")
        merged.max_turn_tokens = int(cli_max_turn_tokens)
    if cli_max_session_tokens is not None:
        if cli_max_session_tokens <= 0:
            raise ValueError("--max-session-tokens must be a positive integer.")
        merged.max_session_tokens = int(cli_max_session_tokens)

    return ResolvedBudgetConfig(
        limits=merged,
        user_limits=user_limits,
        project_limits=project_limits,
        user_path=u_path if u_path.is_file() else None,
        project_path=p_path if (p_path is not None and p_path.is_file()) else None,
        warnings=warnings,
    )


@dataclass(frozen=True)
class BudgetBreach:
    """Details of a 100% budget limit stop (or pre-request refusal)."""

    scope: BudgetScope
    dimension: BudgetDimension
    spent: float
    limit: float
    overshoot: float
    before_request: bool = False
    projected_spent: float | None = None


@dataclass(frozen=True)
class BudgetThresholdNotice:
    """Details of an 80% budget warning."""

    scope: BudgetScope
    dimension: BudgetDimension
    spent: float
    limit: float
    percent: float
    message: str


@dataclass
class ModelSpend:
    """Per-model call breakdown accumulated within a turn or session."""

    model_spec: str
    requests: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    cache_write_1h_tokens: int = 0
    billable_tokens: int = 0
    cost_usd: float | None = 0.0
    priced: bool = True


class BudgetTracker:
    """Tracks per-call costs and billable tokens across turns and a full session."""

    def __init__(
        self,
        limits: BudgetLimits | None = None,
        *,
        price_table: PriceTable | None = None,
        project_limits: BudgetLimits | None = None,
        warnings: list[str] | None = None,
        session_cost_usd: float = 0.0,
        session_tokens: int = 0,
        session_has_priced_calls: bool = False,
        cache_ttl: str | None = None,
    ) -> None:
        self.limits: BudgetLimits = (
            limits.copy() if limits is not None else BudgetLimits()
        )
        self.cache_ttl: str | None = cache_ttl
        self._explicit_price_table: PriceTable | None = price_table
        self.project_limits: BudgetLimits | None = (
            project_limits.copy() if project_limits is not None else None
        )
        self.config_warnings: list[str] = list(warnings or [])
        self.telemetry_warning: str | None = None

        # Completed turns + seeded telemetry totals prior to the active turn
        self._session_prior_cost_usd: float = max(0.0, float(session_cost_usd))
        self._session_prior_tokens: int = max(0, int(session_tokens))
        self._session_has_priced_calls: bool = bool(
            session_has_priced_calls or session_cost_usd > 0.0
        )

        # Active turn accumulators
        self.turn_cost_usd: float = 0.0
        self.turn_tokens: int = 0
        self.turn_input_tokens: int = 0
        self.turn_output_tokens: int = 0
        self.turn_cache_read_tokens: int = 0
        self.turn_cache_write_tokens: int = 0
        self.turn_cache_write_1h_tokens: int = 0
        self.turn_requests: int = 0
        self.turn_has_priced_calls: bool = False
        self.turn_by_model: dict[str, ModelSpend] = {}
        self.turn_warned_80: bool = False
        self.turn_active: bool = False
        self.last_breach: BudgetBreach | None = None

        # One-time warnings per session
        self._unpriced_warned: set[str] = set()
        self._telemetry_warning_emitted: bool = False
        # Last call per model: normalized_name -> (input_tokens, cache_read_tokens)
        self._last_call_by_model: dict[str, tuple[int, int]] = {}

    def _price_table(self) -> PriceTable:
        return self._explicit_price_table or load_price_table()

    def seed_session_totals(
        self,
        *,
        cost_usd: float,
        tokens: int,
        has_priced_calls: bool | None = None,
        warning: str | None = None,
    ) -> None:
        """Seed prior session totals (e.g. from M32 telemetry index on resume)."""
        self._session_prior_cost_usd = max(0.0, float(cost_usd))
        self._session_prior_tokens = max(0, int(tokens))
        if has_priced_calls is not None:
            self._session_has_priced_calls = has_priced_calls
        elif cost_usd > 0.0:
            self._session_has_priced_calls = True
        if warning:
            self.telemetry_warning = warning
            self._telemetry_warning_emitted = False

    def consume_telemetry_warning(self) -> str | None:
        """Return and mark-emitted any pending broken-telemetry fallback warning."""
        if self.telemetry_warning and not self._telemetry_warning_emitted:
            self._telemetry_warning_emitted = True
            return self.telemetry_warning
        return None

    @property
    def session_cost_usd(self) -> float:
        return self._session_prior_cost_usd + (
            self.turn_cost_usd if self.turn_active else 0.0
        )

    @property
    def session_cost_usd_or_none(self) -> float | None:
        if self._session_has_priced_calls or (
            self.turn_active and self.turn_has_priced_calls
        ):
            return self.session_cost_usd
        return None

    @property
    def turn_cost_usd_or_none(self) -> float | None:
        return self.turn_cost_usd if self.turn_has_priced_calls else None

    @property
    def session_tokens(self) -> int:
        return self._session_prior_tokens + (
            self.turn_tokens if self.turn_active else 0
        )

    def start_turn(self) -> None:
        """Reset per-turn counters at the start of a new user turn."""
        if self.turn_active:
            self.finish_turn()
        self.turn_cost_usd = 0.0
        self.turn_tokens = 0
        self.turn_input_tokens = 0
        self.turn_output_tokens = 0
        self.turn_cache_read_tokens = 0
        self.turn_cache_write_tokens = 0
        self.turn_cache_write_1h_tokens = 0
        self.turn_requests = 0
        self.turn_has_priced_calls = False
        self.turn_by_model = {}
        self.turn_warned_80 = False
        self.turn_active = True

    def finish_turn(self) -> None:
        """Fold the completed (or aborted) turn's spend into the session total."""
        if not self.turn_active:
            return
        self._session_prior_cost_usd += self.turn_cost_usd
        self._session_prior_tokens += self.turn_tokens
        if self.turn_has_priced_calls:
            self._session_has_priced_calls = True
        self.turn_active = False

    def reset_session(self) -> None:
        """Reset both turn and session spend totals (e.g. on `/clear`)."""
        self._session_prior_cost_usd = 0.0
        self._session_prior_tokens = 0
        self._session_has_priced_calls = False
        self.turn_cost_usd = 0.0
        self.turn_tokens = 0
        self.turn_input_tokens = 0
        self.turn_output_tokens = 0
        self.turn_cache_read_tokens = 0
        self.turn_cache_write_tokens = 0
        self.turn_cache_write_1h_tokens = 0
        self.turn_requests = 0
        self.turn_has_priced_calls = False
        self.turn_by_model = {}
        self.turn_warned_80 = False
        self.turn_active = False
        self.last_breach = None
        self._unpriced_warned.clear()
        self._last_call_by_model.clear()

    def invalidate_prompt_cache(self, model_spec: str | None = None) -> None:
        """Clear remembered prompt-cache state (e.g. after compaction or reset)."""
        if model_spec:
            self._last_call_by_model.pop(normalize_model_name(model_spec), None)
        else:
            self._last_call_by_model.clear()

    def last_call_had_cache(self, model_spec: str) -> bool:
        """Return True if the last recorded call for ``model_spec`` had cache reads."""
        entry = self._last_call_by_model.get(normalize_model_name(model_spec))
        return bool(entry is not None and entry[1] > 0)

    def last_call_input_tokens(self, model_spec: str) -> int:
        """Return the last recorded call's input token count for ``model_spec``."""
        entry = self._last_call_by_model.get(normalize_model_name(model_spec))
        return entry[0] if entry is not None else 0

    def check_unpriced_model_warning(self, model_spec: str) -> str | None:
        """Return a one-time warning when a cost limit is set for an unpriced cloud model."""
        if not self.limits.has_cost_limit():
            return None
        if not model_spec or is_local_model(model_spec):
            return None
        table = self._price_table()
        if table.lookup(model_spec) is not None:
            return None
        norm = model_spec.strip().lower()
        if norm in self._unpriced_warned:
            return None
        self._unpriced_warned.add(norm)
        tok_note = (
            "enforcing token limits instead"
            if self.limits.has_token_limit()
            else "add rates in ~/.maverick/prices.toml or set a token limit (--max-turn-tokens / --max-session-tokens)"
        )
        return f"No price entry for '{model_spec}'; cost budget cannot be priced ({tok_note})."

    def record_call(
        self,
        model_spec: str,
        input_tokens: int,
        output_tokens: int,
        cache_read_tokens: int = 0,
        *,
        cache_write_tokens: int = 0,
        cache_write_1h_tokens: int = 0,
        requests: int = 1,
        prompt_tokens: int | None = None,
    ) -> tuple[float | None, str | None]:
        """Record one completed model request priced at its own model's rates.

        Returns ``(call_cost_usd, unpriced_warning_or_none)``.
        """
        in_t = max(0, int(input_tokens))
        out_t = max(0, int(output_tokens))
        cache_t = max(0, int(cache_read_tokens))
        cw_t = max(0, int(cache_write_tokens))
        cw_1h_t = max(0, min(cw_t, int(cache_write_1h_tokens)))
        reqs = max(0, int(requests))
        billable = billable_tokens(in_t, out_t, cache_t)

        table = self._price_table()
        total_prompt = max(in_t, cache_t + cw_t)
        inferred_prompt = (
            max(0, int(prompt_tokens))
            if prompt_tokens is not None
            else (total_prompt // reqs if reqs > 1 else total_prompt)
        )
        call_cost = estimate_cost_usd(
            model_spec,
            in_t,
            out_t,
            cache_t,
            cache_write_tokens=cw_t,
            cache_write_1h_tokens=cw_1h_t,
            prompt_tokens=inferred_prompt,
            price_table=table,
        )
        norm_model = normalize_model_name(model_spec)
        if norm_model and (in_t > 0 or cache_t > 0):
            per_req_in = total_prompt // reqs if reqs > 1 else total_prompt
            per_req_cache = cache_t // reqs if reqs > 1 else cache_t
            self._last_call_by_model[norm_model] = (per_req_in, per_req_cache)
        warn = (
            self.check_unpriced_model_warning(model_spec) if call_cost is None else None
        )

        self.turn_input_tokens += in_t
        self.turn_output_tokens += out_t
        self.turn_cache_read_tokens += cache_t
        self.turn_cache_write_tokens += cw_t
        self.turn_cache_write_1h_tokens += cw_1h_t
        self.turn_tokens += billable
        self.turn_requests += reqs
        if call_cost is not None:
            self.turn_cost_usd += call_cost
            self.turn_has_priced_calls = True

        ms = self.turn_by_model.get(model_spec)
        if ms is None:
            ms = ModelSpend(
                model_spec=model_spec,
                priced=call_cost is not None,
                cost_usd=0.0 if call_cost is not None else None,
            )
            self.turn_by_model[model_spec] = ms
        ms.requests += reqs
        ms.input_tokens += in_t
        ms.output_tokens += out_t
        ms.cache_read_tokens += cache_t
        ms.cache_write_tokens += cw_t
        ms.cache_write_1h_tokens += cw_1h_t
        ms.billable_tokens += billable
        if call_cost is not None:
            ms.priced = True
            ms.cost_usd = (ms.cost_usd or 0.0) + call_cost

        return call_cost, warn

    def check_before_turn(self, model_spec: str = "") -> BudgetBreach | None:
        """Refuse starting a new turn if a session limit is already reached."""
        local = bool(model_spec) and is_local_model(model_spec)
        if (
            not local
            and self.limits.max_session_cost_usd is not None
            and self.session_cost_usd >= self.limits.max_session_cost_usd
        ):
            breach = BudgetBreach(
                scope="session",
                dimension="cost",
                spent=self.session_cost_usd,
                limit=self.limits.max_session_cost_usd,
                overshoot=max(
                    0.0, self.session_cost_usd - self.limits.max_session_cost_usd
                ),
                before_request=True,
            )
            self.last_breach = breach
            return breach
        if (
            self.limits.max_session_tokens is not None
            and self.session_tokens >= self.limits.max_session_tokens
        ):
            breach = BudgetBreach(
                scope="session",
                dimension="tokens",
                spent=float(self.session_tokens),
                limit=float(self.limits.max_session_tokens),
                overshoot=float(
                    max(0, self.session_tokens - self.limits.max_session_tokens)
                ),
                before_request=True,
            )
            self.last_breach = breach
            return breach
        return None

    def check_before_request(
        self,
        model_spec: str,
        estimated_input_tokens: int,
        *,
        last_request_input_tokens: int | None = None,
        last_request_had_cache: bool | None = None,
    ) -> BudgetBreach | None:
        """Stop before sending a request if its incremental input alone would pass a limit.

        When the previous request for this model had cache reads, only newly added
        tokens (``estimated_input_tokens - last_request_input_tokens``) count toward
        billable token limits and are priced at the input rate, while the remaining
        prefix is priced at the ``cache_read`` rate (with prompt-size tiers still
        selected by total ``estimated_input_tokens``). When no caching has been seen,
        the full ``estimated_input_tokens`` is treated as new uncached input.
        """
        est_in = max(0, int(estimated_input_tokens))
        if est_in <= 0:
            return None

        if last_request_had_cache is None:
            had_cache = self.last_call_had_cache(model_spec)
        else:
            had_cache = bool(last_request_had_cache)

        if had_cache:
            prev_in = (
                max(0, int(last_request_input_tokens))
                if last_request_input_tokens is not None
                else self.last_call_input_tokens(model_spec)
            )
            new_tokens = max(0, est_in - prev_in)
            cached_tokens = max(0, est_in - new_tokens)
        else:
            new_tokens = est_in
            cached_tokens = 0

        # Token limits (always apply, including local & unpriced models; cached tokens
        # are excluded from billable tokens).
        if new_tokens > 0 and self.limits.max_turn_tokens is not None:
            projected_t = self.turn_tokens + new_tokens
            if projected_t > self.limits.max_turn_tokens:
                breach = BudgetBreach(
                    scope="turn",
                    dimension="tokens",
                    spent=float(self.turn_tokens),
                    limit=float(self.limits.max_turn_tokens),
                    overshoot=float(projected_t - self.limits.max_turn_tokens),
                    before_request=True,
                    projected_spent=float(projected_t),
                )
                self.last_breach = breach
                return breach
        if new_tokens > 0 and self.limits.max_session_tokens is not None:
            projected_st = self.session_tokens + new_tokens
            if projected_st > self.limits.max_session_tokens:
                breach = BudgetBreach(
                    scope="session",
                    dimension="tokens",
                    spent=float(self.session_tokens),
                    limit=float(self.limits.max_session_tokens),
                    overshoot=float(projected_st - self.limits.max_session_tokens),
                    before_request=True,
                    projected_spent=float(projected_st),
                )
                self.last_breach = breach
                return breach

        # Cost limits (priced cloud models only)
        if self.limits.has_cost_limit() and not is_local_model(model_spec):
            est_cost = estimate_input_cost_usd(
                model_spec,
                est_in,
                cached_input_tokens=cached_tokens,
                cache_ttl=self.cache_ttl,
                price_table=self._price_table(),
            )
            if est_cost is not None:
                if self.limits.max_turn_cost_usd is not None:
                    projected_c = self.turn_cost_usd + est_cost
                    if projected_c > self.limits.max_turn_cost_usd:
                        breach = BudgetBreach(
                            scope="turn",
                            dimension="cost",
                            spent=self.turn_cost_usd,
                            limit=self.limits.max_turn_cost_usd,
                            overshoot=projected_c - self.limits.max_turn_cost_usd,
                            before_request=True,
                            projected_spent=projected_c,
                        )
                        self.last_breach = breach
                        return breach
                if self.limits.max_session_cost_usd is not None:
                    projected_sc = self.session_cost_usd + est_cost
                    if projected_sc > self.limits.max_session_cost_usd:
                        breach = BudgetBreach(
                            scope="session",
                            dimension="cost",
                            spent=self.session_cost_usd,
                            limit=self.limits.max_session_cost_usd,
                            overshoot=projected_sc - self.limits.max_session_cost_usd,
                            before_request=True,
                            projected_spent=projected_sc,
                        )
                        self.last_breach = breach
                        return breach
        return None

    def check_after_request(
        self,
        *,
        model_spec: str = "",
    ) -> tuple[BudgetBreach | None, BudgetThresholdNotice | None]:
        """Evaluate 100% breach and 80% warning thresholds after a completed request."""
        local = bool(model_spec) and is_local_model(model_spec)
        check_cost = not local and (
            self.turn_has_priced_calls or self._session_has_priced_calls
        )

        # 1. Check 100% limits first (cost & tokens, turn & session)
        if check_cost:
            if (
                self.limits.max_turn_cost_usd is not None
                and self.turn_cost_usd >= self.limits.max_turn_cost_usd
            ):
                breach = BudgetBreach(
                    scope="turn",
                    dimension="cost",
                    spent=self.turn_cost_usd,
                    limit=self.limits.max_turn_cost_usd,
                    overshoot=max(
                        0.0, self.turn_cost_usd - self.limits.max_turn_cost_usd
                    ),
                )
                self.last_breach = breach
                return breach, None
            if (
                self.limits.max_session_cost_usd is not None
                and self.session_cost_usd >= self.limits.max_session_cost_usd
            ):
                breach = BudgetBreach(
                    scope="session",
                    dimension="cost",
                    spent=self.session_cost_usd,
                    limit=self.limits.max_session_cost_usd,
                    overshoot=max(
                        0.0, self.session_cost_usd - self.limits.max_session_cost_usd
                    ),
                )
                self.last_breach = breach
                return breach, None

        if (
            self.limits.max_turn_tokens is not None
            and self.turn_tokens >= self.limits.max_turn_tokens
        ):
            breach = BudgetBreach(
                scope="turn",
                dimension="tokens",
                spent=float(self.turn_tokens),
                limit=float(self.limits.max_turn_tokens),
                overshoot=float(max(0, self.turn_tokens - self.limits.max_turn_tokens)),
            )
            self.last_breach = breach
            return breach, None

        if (
            self.limits.max_session_tokens is not None
            and self.session_tokens >= self.limits.max_session_tokens
        ):
            breach = BudgetBreach(
                scope="session",
                dimension="tokens",
                spent=float(self.session_tokens),
                limit=float(self.limits.max_session_tokens),
                overshoot=float(
                    max(0, self.session_tokens - self.limits.max_session_tokens)
                ),
            )
            self.last_breach = breach
            return breach, None

        # 2. Check 80% warning (emitted at most once per turn)
        if self.turn_warned_80:
            return None, None

        candidates: list[BudgetThresholdNotice] = []
        if check_cost and self.limits.max_turn_cost_usd is not None:
            ratio = self.turn_cost_usd / self.limits.max_turn_cost_usd
            if ratio >= BUDGET_WARN_RATIO:
                pct = round(ratio * 100.0, 1)
                candidates.append(
                    BudgetThresholdNotice(
                        scope="turn",
                        dimension="cost",
                        spent=self.turn_cost_usd,
                        limit=self.limits.max_turn_cost_usd,
                        percent=pct,
                        message=(
                            f"Budget warning: {pct:.0f}% of turn cost limit used "
                            f"({format_usd(self.turn_cost_usd)} / {format_usd(self.limits.max_turn_cost_usd)})."
                        ),
                    )
                )
        if check_cost and self.limits.max_session_cost_usd is not None:
            ratio = self.session_cost_usd / self.limits.max_session_cost_usd
            if ratio >= BUDGET_WARN_RATIO:
                pct = round(ratio * 100.0, 1)
                candidates.append(
                    BudgetThresholdNotice(
                        scope="session",
                        dimension="cost",
                        spent=self.session_cost_usd,
                        limit=self.limits.max_session_cost_usd,
                        percent=pct,
                        message=(
                            f"Budget warning: {pct:.0f}% of session cost limit used "
                            f"({format_usd(self.session_cost_usd)} / {format_usd(self.limits.max_session_cost_usd)})."
                        ),
                    )
                )
        if self.limits.max_turn_tokens is not None:
            ratio = self.turn_tokens / self.limits.max_turn_tokens
            if ratio >= BUDGET_WARN_RATIO:
                pct = round(ratio * 100.0, 1)
                candidates.append(
                    BudgetThresholdNotice(
                        scope="turn",
                        dimension="tokens",
                        spent=float(self.turn_tokens),
                        limit=float(self.limits.max_turn_tokens),
                        percent=pct,
                        message=(
                            f"Budget warning: {pct:.0f}% of turn token limit used "
                            f"({format_tokens(self.turn_tokens)} / {format_tokens(self.limits.max_turn_tokens)} tokens)."
                        ),
                    )
                )
        if self.limits.max_session_tokens is not None:
            ratio = self.session_tokens / self.limits.max_session_tokens
            if ratio >= BUDGET_WARN_RATIO:
                pct = round(ratio * 100.0, 1)
                candidates.append(
                    BudgetThresholdNotice(
                        scope="session",
                        dimension="tokens",
                        spent=float(self.session_tokens),
                        limit=float(self.limits.max_session_tokens),
                        percent=pct,
                        message=(
                            f"Budget warning: {pct:.0f}% of session token limit used "
                            f"({format_tokens(self.session_tokens)} / {format_tokens(self.limits.max_session_tokens)} tokens)."
                        ),
                    )
                )

        if candidates:
            # Pick the tightest (highest percentage) notice
            notice = max(candidates, key=lambda n: n.percent)
            self.turn_warned_80 = True
            return None, notice

        return None, None

    def format_breach_message(
        self,
        breach: BudgetBreach,
        *,
        changed_files: list[str] | None = None,
        verify_skipped: bool = False,
    ) -> str:
        """Build a clear stop message with spend, overshoot, side effects, and recovery steps."""
        scope_label = "Turn" if breach.scope == "turn" else "Session"
        dim_label = "cost" if breach.dimension == "cost" else "token"

        if breach.dimension == "cost":
            spent_s = format_usd(breach.spent)
            limit_s = format_usd(breach.limit)
            if breach.before_request and breach.projected_spent is not None:
                proj_s = format_usd(breach.projected_spent)
                over_s = format_usd(breach.overshoot)
                headline = (
                    f"{scope_label} {dim_label} budget would be exceeded before next request: "
                    f"spent {spent_s}, next request projects {proj_s} / {limit_s} (+{over_s} over)."
                )
            elif breach.before_request:
                over_part = (
                    f" (+{format_usd(breach.overshoot)} over)"
                    if breach.overshoot > 1e-9
                    else ""
                )
                headline = (
                    f"{scope_label} {dim_label} budget already reached: "
                    f"spent {spent_s} / {limit_s}{over_part}."
                )
            else:
                over_part = (
                    f" (+{format_usd(breach.overshoot)} over)"
                    if breach.overshoot > 1e-9
                    else ""
                )
                headline = (
                    f"{scope_label} {dim_label} budget exceeded: "
                    f"spent {spent_s} / {limit_s}{over_part}."
                )
            continue_hint = (
                "Continue with `/budget +1` (raise limit by $1), `/budget off`, "
                "or pass `--max-turn-cost` / `--max-session-cost`."
            )
        else:
            spent_s = format_tokens(int(breach.spent))
            limit_s = format_tokens(int(breach.limit))
            if breach.before_request and breach.projected_spent is not None:
                proj_s = format_tokens(int(breach.projected_spent))
                over_s = format_tokens(int(breach.overshoot))
                headline = (
                    f"{scope_label} {dim_label} budget would be exceeded before next request: "
                    f"used {spent_s}, next request projects {proj_s} / {limit_s} tokens (+{over_s} over)."
                )
            elif breach.before_request:
                over_part = (
                    f" (+{format_tokens(int(breach.overshoot))} over)"
                    if int(breach.overshoot) > 0
                    else ""
                )
                headline = (
                    f"{scope_label} {dim_label} budget already reached: "
                    f"used {spent_s} / {limit_s} tokens{over_part}."
                )
            else:
                over_part = (
                    f" (+{format_tokens(int(breach.overshoot))} over)"
                    if int(breach.overshoot) > 0
                    else ""
                )
                headline = (
                    f"{scope_label} {dim_label} budget exceeded: "
                    f"used {spent_s} / {limit_s} tokens{over_part}."
                )
            continue_hint = (
                "Continue with `/budget +20000t` (raise token limit), `/budget off`, "
                "or pass `--max-turn-tokens` / `--max-session-tokens`."
            )

        lines = [headline]
        if changed_files:
            preview = ", ".join(changed_files[:10])
            extra = (
                f" (+{len(changed_files) - 10} more)" if len(changed_files) > 10 else ""
            )
            lines.append(f"Changed files kept (not undone): {preview}{extra}.")
        if verify_skipped:
            lines.append("Verify was skipped due to budget limit.")
        lines.append(continue_hint)
        return " ".join(lines)

    def snapshot(self) -> dict[str, Any]:
        """Return a JSON-serializable budget/spend snapshot for APIs and UIs."""
        # Compute primary progress ratio for UI progress bar
        ratios: list[tuple[float, str, str]] = []
        if self.limits.max_session_cost_usd is not None:
            r = self.session_cost_usd / self.limits.max_session_cost_usd
            ratios.append(
                (
                    r,
                    "session_cost",
                    f"{format_usd(self.session_cost_usd)} / {format_usd(self.limits.max_session_cost_usd)}",
                )
            )
        if self.limits.max_turn_cost_usd is not None:
            r = self.turn_cost_usd / self.limits.max_turn_cost_usd
            ratios.append(
                (
                    r,
                    "turn_cost",
                    f"{format_usd(self.turn_cost_usd)} / {format_usd(self.limits.max_turn_cost_usd)}",
                )
            )
        if self.limits.max_session_tokens is not None:
            r = self.session_tokens / self.limits.max_session_tokens
            ratios.append(
                (
                    r,
                    "session_tokens",
                    f"{format_tokens(self.session_tokens)} / {format_tokens(self.limits.max_session_tokens)} tok",
                )
            )
        if self.limits.max_turn_tokens is not None:
            r = self.turn_tokens / self.limits.max_turn_tokens
            ratios.append(
                (
                    r,
                    "turn_tokens",
                    f"{format_tokens(self.turn_tokens)} / {format_tokens(self.limits.max_turn_tokens)} tok",
                )
            )
        primary = max(ratios, key=lambda x: x[0]) if ratios else None
        return {
            "turn_cost_usd": self.turn_cost_usd_or_none,
            "session_cost_usd": self.session_cost_usd_or_none,
            "turn_tokens": self.turn_tokens,
            "session_tokens": self.session_tokens,
            "limits": self.limits.to_dict(),
            "project_limits": (
                self.project_limits.to_dict()
                if self.project_limits is not None
                and self.project_limits.has_any_limit()
                else None
            ),
            "progress_ratio": round(primary[0], 4) if primary is not None else None,
            "progress_kind": primary[1] if primary is not None else None,
            "progress_label": primary[2] if primary is not None else None,
            "warnings": list(self.config_warnings)
            + ([self.telemetry_warning] if self.telemetry_warning else []),
        }


def apply_budget_slash_command(
    tracker: BudgetTracker,
    raw_arg: str,
) -> tuple[bool, str]:
    """Parse and apply ``/budget ...`` across TUI, Web UI, and Zed.

    Supported forms:
      - ``/budget`` or ``/budget status``
      - ``/budget off``
      - ``/budget +1`` / ``/budget +$0.50`` (raise cost limit by USD delta)
      - ``/budget +20000t`` / ``/budget +20000 tokens`` (raise token limit by delta)
      - ``/budget turn 0.50`` / ``/budget session 5.00``
      - ``/budget turn-tokens 20000`` / ``/budget session-tokens 100000``

    Returns ``(ok, message)``.
    """
    arg = raw_arg.strip()
    if not arg or arg.lower() == "status":
        turn_c = format_usd(tracker.turn_cost_usd_or_none)
        sess_c = format_usd(tracker.session_cost_usd_or_none)
        lines = [
            f"Budget limits: {tracker.limits.summary()}",
            (
                f"Spend: turn {turn_c} ({format_tokens(tracker.turn_tokens)} tok) · "
                f"session {sess_c} ({format_tokens(tracker.session_tokens)} tok)"
            ),
        ]
        if (
            tracker.project_limits is not None
            and tracker.project_limits.has_any_limit()
        ):
            lines.append(
                f"Project budget (.maverick/budget.toml): {tracker.project_limits.summary()}"
            )
        return True, "\n".join(lines)

    lower = arg.lower()
    if lower in {"off", "clear", "none", "disable"}:
        tracker.limits = BudgetLimits()
        tracker.last_breach = None
        return True, "Budget limits turned off for this session."

    tokens = arg.split()
    head = tokens[0]

    # Relative raise: `/budget +1`, `/budget +$0.50`, `/budget +20000t`, `/budget +20000 tokens`
    if head.startswith("+"):
        raw_num = head[1:].lstrip("$")
        is_tok = False
        if raw_num.lower().endswith(("t", "tok", "tokens")):
            is_tok = True
            for suf in ("tokens", "tok", "t"):
                if raw_num.lower().endswith(suf):
                    raw_num = raw_num[: -len(suf)]
                    break
        elif len(tokens) >= 2 and tokens[1].lower() in {"t", "tok", "token", "tokens"}:
            is_tok = True

        if is_tok:
            try:
                delta_t = int(raw_num.replace(",", "").replace("_", ""))
            except ValueError:
                return False, f"Invalid token delta '{head}'. Example: /budget +20000t"
            if delta_t <= 0:
                return False, "Token increment must be positive."
            raised: list[str] = []
            if (
                tracker.last_breach is not None
                and tracker.last_breach.dimension == "tokens"
            ):
                if tracker.last_breach.scope == "session":
                    base = max(
                        tracker.limits.max_session_tokens or 0, tracker.session_tokens
                    )
                    tracker.limits.max_session_tokens = base + delta_t
                    raised.append(
                        f"session={format_tokens(tracker.limits.max_session_tokens)} tok"
                    )
                else:
                    base = max(tracker.limits.max_turn_tokens or 0, tracker.turn_tokens)
                    tracker.limits.max_turn_tokens = base + delta_t
                    raised.append(
                        f"turn={format_tokens(tracker.limits.max_turn_tokens)} tok"
                    )
            else:
                if tracker.limits.max_session_tokens is not None:
                    tracker.limits.max_session_tokens = (
                        max(tracker.limits.max_session_tokens, tracker.session_tokens)
                        + delta_t
                    )
                    raised.append(
                        f"session={format_tokens(tracker.limits.max_session_tokens)} tok"
                    )
                if tracker.limits.max_turn_tokens is not None:
                    tracker.limits.max_turn_tokens = (
                        max(tracker.limits.max_turn_tokens, tracker.turn_tokens)
                        + delta_t
                    )
                    raised.append(
                        f"turn={format_tokens(tracker.limits.max_turn_tokens)} tok"
                    )
                if not raised:
                    tracker.limits.max_session_tokens = tracker.session_tokens + delta_t
                    raised.append(
                        f"session={format_tokens(tracker.limits.max_session_tokens)} tok"
                    )
            tracker.last_breach = None
            return True, f"Raised token budget: {', '.join(raised)}."

        try:
            delta_usd = float(raw_num)
        except ValueError:
            return (
                False,
                f"Invalid budget increment '{head}'. Examples: /budget +1, /budget +0.50, /budget +20000t",
            )
        if not math.isfinite(delta_usd) or delta_usd <= 0:
            return False, "Budget increment must be a positive dollar amount."

        raised_c: list[str] = []
        if tracker.last_breach is not None and tracker.last_breach.dimension == "cost":
            if tracker.last_breach.scope == "session":
                base_c = max(
                    tracker.limits.max_session_cost_usd or 0.0, tracker.session_cost_usd
                )
                tracker.limits.max_session_cost_usd = round(base_c + delta_usd, 6)
                raised_c.append(
                    f"session={format_usd(tracker.limits.max_session_cost_usd)}"
                )
            else:
                base_c = max(
                    tracker.limits.max_turn_cost_usd or 0.0, tracker.turn_cost_usd
                )
                tracker.limits.max_turn_cost_usd = round(base_c + delta_usd, 6)
                raised_c.append(f"turn={format_usd(tracker.limits.max_turn_cost_usd)}")
        else:
            if tracker.limits.max_session_cost_usd is not None:
                tracker.limits.max_session_cost_usd = round(
                    max(tracker.limits.max_session_cost_usd, tracker.session_cost_usd)
                    + delta_usd,
                    6,
                )
                raised_c.append(
                    f"session={format_usd(tracker.limits.max_session_cost_usd)}"
                )
            if tracker.limits.max_turn_cost_usd is not None:
                tracker.limits.max_turn_cost_usd = round(
                    max(tracker.limits.max_turn_cost_usd, tracker.turn_cost_usd)
                    + delta_usd,
                    6,
                )
                raised_c.append(f"turn={format_usd(tracker.limits.max_turn_cost_usd)}")
            if not raised_c:
                tracker.limits.max_session_cost_usd = round(
                    tracker.session_cost_usd + delta_usd, 6
                )
                raised_c.append(
                    f"session={format_usd(tracker.limits.max_session_cost_usd)}"
                )
        tracker.last_breach = None
        return True, f"Raised cost budget: {', '.join(raised_c)}."

    # Explicit setter: `/budget turn 0.50`, `/budget session 5`, `/budget turn-tokens 20000`, `/budget session-tokens 100000`
    if len(tokens) == 2:
        key = tokens[0].lower()
        val_raw = tokens[1].lstrip("$").replace(",", "").replace("_", "")
        if val_raw.lower() in {"off", "none"}:
            if key in {"turn", "turn-cost", "max_turn_cost"}:
                tracker.limits.max_turn_cost_usd = None
                return (
                    True,
                    f"Cleared turn cost limit. Active: {tracker.limits.summary()}",
                )
            if key in {"session", "session-cost", "max_session_cost"}:
                tracker.limits.max_session_cost_usd = None
                return (
                    True,
                    f"Cleared session cost limit. Active: {tracker.limits.summary()}",
                )
            if key in {"turn-tokens", "turn_tokens", "max_turn_tokens"}:
                tracker.limits.max_turn_tokens = None
                return (
                    True,
                    f"Cleared turn token limit. Active: {tracker.limits.summary()}",
                )
            if key in {"session-tokens", "session_tokens", "max_session_tokens"}:
                tracker.limits.max_session_tokens = None
                return (
                    True,
                    f"Cleared session token limit. Active: {tracker.limits.summary()}",
                )

        if key in {"turn", "turn-cost", "max_turn_cost"}:
            try:
                fval = float(val_raw)
            except ValueError:
                return False, f"Invalid USD amount '{tokens[1]}'."
            if not math.isfinite(fval) or fval <= 0:
                return False, "Turn cost limit must be > 0."
            tracker.limits.max_turn_cost_usd = fval
            tracker.last_breach = None
            return True, f"Set turn cost limit to {format_usd(fval)}."

        if key in {"session", "session-cost", "max_session_cost"}:
            try:
                fval = float(val_raw)
            except ValueError:
                return False, f"Invalid USD amount '{tokens[1]}'."
            if not math.isfinite(fval) or fval <= 0:
                return False, "Session cost limit must be > 0."
            tracker.limits.max_session_cost_usd = fval
            tracker.last_breach = None
            return True, f"Set session cost limit to {format_usd(fval)}."

        if key in {"turn-tokens", "turn_tokens", "max_turn_tokens"}:
            try:
                ival = int(val_raw)
            except ValueError:
                return False, f"Invalid token count '{tokens[1]}'."
            if ival <= 0:
                return False, "Turn token limit must be > 0."
            tracker.limits.max_turn_tokens = ival
            tracker.last_breach = None
            return True, f"Set turn token limit to {format_tokens(ival)} tokens."

        if key in {"session-tokens", "session_tokens", "max_session_tokens"}:
            try:
                ival = int(val_raw)
            except ValueError:
                return False, f"Invalid token count '{tokens[1]}'."
            if ival <= 0:
                return False, "Session token limit must be > 0."
            tracker.limits.max_session_tokens = ival
            tracker.last_breach = None
            return True, f"Set session token limit to {format_tokens(ival)} tokens."

    return (
        False,
        (
            "Usage: /budget [status | off | +<usd> | +<tokens>t | turn <usd> | session <usd> | "
            "turn-tokens <n> | session-tokens <n>]"
        ),
    )
