"""Role-based model routing, fallback selection, and capability filtering (M9 Steps 3-5).

Reads optional ``[models]`` tables from ``~/.maverick/config.toml`` and
``<repo>/.maverick/config.toml`` (repo overrides user key-by-key), resolves each
role against PR B's live :class:`ModelPool` and capability registry, picks
configured fallback models on 401/403/429/5xx failures, and selects a larger-
window model when the main model's context window is exceeded.
"""

from __future__ import annotations

import logging
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from maverick_harness.agent.capabilities import (
    ModelCapabilities,
    get_model_capabilities,
)
from maverick_harness.agent.factory import (
    SUPPORTED_PROVIDERS,
    ModelPool,
    parse_model_spec,
)
from maverick_harness.agent.pricing import PriceTable, load_price_table
from maverick_harness.context.compaction import DEFAULT_COMPACTION_RATIO
from maverick_harness.harness.cache import (
    default_user_config_path,
    project_config_path,
)

logger = logging.getLogger(__name__)

ModelRole = Literal["main", "explore", "plan", "reviewer", "summarizer"]
MODEL_ROLES: tuple[ModelRole, ...] = (
    "main",
    "explore",
    "plan",
    "reviewer",
    "summarizer",
)
VALID_MODELS_KEYS: tuple[str, ...] = (*MODEL_ROLES, "fallback")
ConfigSource = Literal["user", "repo"]
ResolutionSource = Literal["cli", "worker", "repo", "user", "main", "pool"]


def format_context_k(tokens: int) -> str:
    """Format a token count compactly for user notices (e.g. ``32K``, ``128K``, ``1M``)."""
    n = max(0, int(tokens))
    if n >= 1_000_000 and n % 1_000_000 == 0:
        return f"{n // 1_000_000}M"
    if n >= 1_000:
        rounded_k = max(1, round(n / 1_000))
        return f"{rounded_k}K"
    return f"{n:,}"


@dataclass(frozen=True)
class CapabilityRequirement:
    """Minimum capabilities a candidate model must satisfy for a request (M9 Step 5)."""

    min_context_tokens: int = 0
    requires_tools: bool = False
    requires_vision: bool = (
        False  # Ready for M21 image inputs; stays inactive until then.
    )


@dataclass(frozen=True)
class SkippedCandidate:
    """A configured candidate skipped during routing/fallback/filtering and why."""

    model_spec: str
    reason: str
    source: str = ""

    def format(self) -> str:
        return f"skipped {self.model_spec}: {self.reason}"


@dataclass(frozen=True)
class ModelsConfig:
    """Merged ``[models]`` configuration from user and project ``config.toml`` files."""

    roles: dict[str, tuple[str, ...]] = field(default_factory=dict)
    fallback: tuple[str, ...] = ()
    sources: dict[str, ConfigSource] = field(default_factory=dict)
    warnings: tuple[str, ...] = ()
    user_path: Path | None = None
    project_path: Path | None = None

    def candidates_for_role(self, role: str) -> tuple[str, ...]:
        return self.roles.get(role, ())

    def source_for_key(self, key: str) -> ConfigSource | None:
        return self.sources.get(key)

    @property
    def has_any(self) -> bool:
        return bool(self.roles or self.fallback)

    def main_and_fallback_models(self) -> list[str]:
        """Return unique configured ``main`` and ``fallback`` models in priority order (F71)."""
        ordered: list[str] = []
        seen: set[str] = set()
        for group in (self.roles.get("main", ()), self.fallback):
            for spec in group:
                if spec not in seen:
                    seen.add(spec)
                    ordered.append(spec)
        return ordered

    def all_configured_models(self) -> list[str]:
        """Return all unique configured models in priority order (main, fallback, other roles)."""
        ordered: list[str] = []
        seen: set[str] = set()
        for group in (
            self.roles.get("main", ()),
            self.fallback,
            self.roles.get("plan", ()),
            self.roles.get("reviewer", ()),
            self.roles.get("explore", ()),
            self.roles.get("summarizer", ()),
        ):
            for spec in group:
                if spec not in seen:
                    seen.add(spec)
                    ordered.append(spec)
        return ordered


def _validate_model_spec_entry(raw: Any) -> tuple[str | None, str | None]:
    """Validate one ``provider:model`` entry, returning ``(normalized, error)``."""
    if not isinstance(raw, str) or not raw.strip():
        return None, f"expected 'provider:model' string, got {raw!r}"
    spec = raw.strip()
    if ":" not in spec:
        return None, f"invalid model '{spec}' (expected 'provider:model')"
    try:
        provider, model_name = parse_model_spec(spec)
    except ValueError as exc:
        return None, str(exc)
    if provider not in SUPPORTED_PROVIDERS:
        supported = ", ".join(SUPPORTED_PROVIDERS)
        return (
            None,
            f"unknown provider '{provider}' in '{spec}' (expected one of: {supported})",
        )
    return f"{provider}:{model_name}", None


def _parse_models_section(
    path: Path,
    source: ConfigSource,
) -> tuple[dict[str, tuple[str, ...]], list[str]]:
    """Parse the ``[models]`` table from a single TOML file, returning ``(entries, warnings)``."""
    if not path.is_file():
        return {}, []
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError):
        return {}, [f"Ignoring invalid config file '{path.name}'."]
    if not isinstance(data, dict):
        return {}, []
    raw_models = data.get("models")
    if raw_models is None:
        return {}, []
    if not isinstance(raw_models, dict):
        return {}, [f"Ignoring non-table [models] section in '{path}'."]

    entries: dict[str, tuple[str, ...]] = {}
    warnings: list[str] = []
    for raw_key, raw_val in raw_models.items():
        key = str(raw_key).strip()
        if key not in VALID_MODELS_KEYS:
            warnings.append(
                f"Ignoring unknown [models] key '{key}' in '{path}' "
                f"(valid keys: {', '.join(VALID_MODELS_KEYS)})."
            )
            continue

        raw_list: list[Any]
        if isinstance(raw_val, str):
            raw_list = [raw_val]
        elif isinstance(raw_val, list):
            raw_list = list(raw_val)
        else:
            warnings.append(
                f"Ignoring invalid [models].{key} in '{path}': "
                "expected a 'provider:model' string or list of strings."
            )
            continue

        valid_specs: list[str] = []
        for item in raw_list:
            normalized, err = _validate_model_spec_entry(item)
            if err is not None:
                warnings.append(f"Ignoring bad [models].{key} entry in '{path}': {err}")
                continue
            if normalized is not None and normalized not in valid_specs:
                valid_specs.append(normalized)
        entries[key] = tuple(valid_specs)
    return entries, warnings


def load_models_config(
    workspace_root: Path | None = None,
    *,
    user_path: Path | None = None,
    project_path: Path | None = None,
) -> ModelsConfig:
    """Load and merge ``[models]`` from user and repo ``config.toml`` (repo overrides user per key)."""
    u_path = user_path if user_path is not None else default_user_config_path()
    p_path = (
        project_path
        if project_path is not None
        else (
            project_config_path(workspace_root) if workspace_root is not None else None
        )
    )

    user_entries, user_warnings = _parse_models_section(u_path, "user")
    proj_entries: dict[str, tuple[str, ...]] = {}
    proj_warnings: list[str] = []
    if p_path is not None and p_path.resolve() != u_path.resolve():
        proj_entries, proj_warnings = _parse_models_section(p_path, "repo")

    merged_roles: dict[str, tuple[str, ...]] = {}
    merged_sources: dict[str, ConfigSource] = {}
    fallback: tuple[str, ...] = ()

    for key, specs in user_entries.items():
        if key == "fallback":
            fallback = specs
        else:
            merged_roles[key] = specs
        merged_sources[key] = "user"

    for key, specs in proj_entries.items():
        if key == "fallback":
            fallback = specs
        else:
            merged_roles[key] = specs
        merged_sources[key] = "repo"

    all_warnings = list(dict.fromkeys([*user_warnings, *proj_warnings]))
    return ModelsConfig(
        roles=merged_roles,
        fallback=fallback,
        sources=merged_sources,
        warnings=tuple(all_warnings),
        user_path=u_path if u_path.is_file() else None,
        project_path=p_path if (p_path is not None and p_path.is_file()) else None,
    )


def _is_in_pool(model_spec: str, pool: ModelPool) -> tuple[bool, str | None]:
    """Check whether ``model_spec`` is currently usable in ``pool``."""
    try:
        provider, _model_name = parse_model_spec(model_spec)
    except ValueError as exc:
        return False, str(exc)

    avail = pool.models_by_provider.get(provider)
    if not avail:
        reason = pool.unavailable_providers.get(provider) or f"{provider} unavailable"
        return False, reason

    # Local servers only serve the models actually installed/loaded right now.
    if provider in {"ollama", "lmstudio"} and model_spec not in avail:
        return False, f"model not loaded in {provider}"
    return True, None


def check_candidate_fits(
    model_spec: str,
    *,
    pool: ModelPool,
    req: CapabilityRequirement | None = None,
    probe_ollama: bool = False,
    price_table: PriceTable | None = None,
    capabilities_override: ModelCapabilities | None = None,
) -> tuple[bool, str | None, ModelCapabilities | None]:
    """Return ``(fits, skip_reason_or_none, capabilities)`` for one candidate model."""
    in_pool, pool_reason = _is_in_pool(model_spec, pool)
    if not in_pool:
        return False, pool_reason, None

    cap = (
        capabilities_override
        if capabilities_override is not None
        else get_model_capabilities(
            model_spec,
            price_table=price_table,
            probe_ollama=probe_ollama,
        )
    )
    need = req if req is not None else CapabilityRequirement()

    if need.min_context_tokens > 0 and cap.context_window < need.min_context_tokens:
        return (
            False,
            f"{format_context_k(cap.context_window)} window < {format_context_k(need.min_context_tokens)} context",
            cap,
        )
    # "unknown" always passes capability checks so unknown models are never blocked.
    if need.requires_tools and cap.tool_calling is False:
        return False, "tool calling not supported", cap
    if need.requires_vision and cap.vision is False:
        return False, "vision not supported", cap

    return True, None, cap


@dataclass(frozen=True)
class RoleResolution:
    """Resolved model for a role, its winning source, and any skipped candidates."""

    role: str
    model_spec: str
    source: ResolutionSource
    skipped: tuple[SkippedCandidate, ...] = ()
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "role": self.role,
            "model_spec": self.model_spec,
            "source": self.source,
            "skipped": [
                {"model_spec": s.model_spec, "reason": s.reason, "source": s.source}
                for s in self.skipped
            ],
        }


def resolve_role_model(
    role: str,
    *,
    pool: ModelPool,
    main_model: str,
    config: ModelsConfig | None = None,
    workspace_root: Path | None = None,
    cli_override: str | None = None,
    worker_models: Sequence[str] | str | None = None,
    req: CapabilityRequirement | None = None,
    probe_ollama: bool = False,
    price_table: PriceTable | None = None,
) -> RoleResolution:
    """Resolve the active model for ``role`` using precedence:

    CLI flag > worker file ``model`` > repo ``[models]`` > user ``[models]`` > ``main_model``.
    Never fails: if no configured candidate fits or is available, falls back to ``main_model``.
    """
    cfg = config if config is not None else load_models_config(workspace_root)
    if cli_override and cli_override.strip():
        return RoleResolution(
            role=role,
            model_spec=cli_override.strip(),
            source="cli",
            skipped=(),
            warnings=cfg.warnings,
        )

    candidates: list[tuple[str, ResolutionSource]] = []
    seen: set[str] = set()

    worker_list: list[str] = []
    if isinstance(worker_models, str) and worker_models.strip():
        worker_list = [worker_models.strip()]
    elif worker_models is not None and not isinstance(worker_models, str):
        worker_list = [str(m).strip() for m in worker_models if str(m).strip()]

    for spec in worker_list:
        if spec not in seen:
            seen.add(spec)
            candidates.append((spec, "worker"))

    cfg_specs = cfg.candidates_for_role(role)
    cfg_src: ResolutionSource = cfg.source_for_key(role) or "user"
    for spec in cfg_specs:
        if spec not in seen:
            seen.add(spec)
            candidates.append((spec, cfg_src))

    tbl = price_table if price_table is not None else load_price_table()
    skipped: list[SkippedCandidate] = []
    for spec, src in candidates:
        fits, reason, _cap = check_candidate_fits(
            spec,
            pool=pool,
            req=req,
            probe_ollama=probe_ollama,
            price_table=tbl,
        )
        if fits:
            return RoleResolution(
                role=role,
                model_spec=spec,
                source=src,
                skipped=tuple(skipped),
                warnings=cfg.warnings,
            )
        skipped.append(
            SkippedCandidate(
                model_spec=spec,
                reason=reason or "unavailable",
                source=src,
            )
        )

    fallback_source: ResolutionSource = "main" if main_model else "pool"
    chosen = main_model or (pool.all_models[0] if pool.all_models else "")
    return RoleResolution(
        role=role,
        model_spec=chosen,
        source=fallback_source,
        skipped=tuple(skipped),
        warnings=cfg.warnings,
    )


def resolve_all_roles(
    *,
    pool: ModelPool,
    main_model: str,
    config: ModelsConfig | None = None,
    workspace_root: Path | None = None,
    worker_models_by_role: Mapping[str, Sequence[str]] | None = None,
    cli_main_override: str | None = None,
    cli_summarizer_override: str | None = None,
    probe_ollama: bool = False,
) -> list[RoleResolution]:
    """Resolve all 5 roles for CLI / doctor / Web UI / status summaries."""
    cfg = config if config is not None else load_models_config(workspace_root)
    tbl = load_price_table()
    w_map = worker_models_by_role or {}

    # Resolve main first so other roles fall back to the resolved main model.
    main_res = resolve_role_model(
        "main",
        pool=pool,
        main_model=main_model,
        config=cfg,
        cli_override=cli_main_override,
        worker_models=w_map.get("main"),
        req=CapabilityRequirement(requires_tools=True),
        probe_ollama=probe_ollama,
        price_table=tbl,
    )
    effective_main = main_res.model_spec or main_model
    results: list[RoleResolution] = [main_res]
    for role in MODEL_ROLES:
        if role == "main":
            continue
        if role == "summarizer":
            if cli_summarizer_override:
                results.append(
                    RoleResolution(
                        role="summarizer",
                        model_spec=cli_summarizer_override.strip(),
                        source="cli",
                        warnings=cfg.warnings,
                    )
                )
            elif cfg.candidates_for_role("summarizer"):
                results.append(
                    resolve_role_model(
                        "summarizer",
                        pool=pool,
                        main_model=effective_main,
                        config=cfg,
                        req=CapabilityRequirement(requires_tools=False),
                        probe_ollama=probe_ollama,
                        price_table=tbl,
                    )
                )
            else:
                results.append(
                    RoleResolution(
                        role="summarizer",
                        model_spec="(heuristic)",
                        source="main",
                        warnings=cfg.warnings,
                    )
                )
            continue
        results.append(
            resolve_role_model(
                role,
                pool=pool,
                main_model=effective_main,
                config=cfg,
                worker_models=w_map.get(role),
                req=CapabilityRequirement(requires_tools=True),
                probe_ollama=probe_ollama,
                price_table=tbl,
            )
        )
    return results


def select_fallback_model(
    *,
    current_model: str,
    pool: ModelPool,
    config: ModelsConfig | None = None,
    workspace_root: Path | None = None,
    req: CapabilityRequirement | None = None,
    probe_ollama: bool = False,
    price_table: PriceTable | None = None,
) -> tuple[str | None, list[SkippedCandidate]]:
    """Pick the first available, fitting fallback from ``[models].fallback`` (Decision 4).

    Returns ``(None, skipped)`` when no fallback is configured or no entry fits.
    """
    cfg = config if config is not None else load_models_config(workspace_root)
    if not cfg.fallback:
        return None, []

    tbl = price_table if price_table is not None else load_price_table()
    skipped: list[SkippedCandidate] = []
    for spec in cfg.fallback:
        if spec == current_model:
            continue
        fits, reason, _cap = check_candidate_fits(
            spec,
            pool=pool,
            req=req,
            probe_ollama=probe_ollama,
            price_table=tbl,
        )
        if fits:
            return spec, skipped
        skipped.append(
            SkippedCandidate(
                model_spec=spec,
                reason=reason or "unavailable",
                source=cfg.source_for_key("fallback") or "user",
            )
        )
    return None, skipped


@dataclass(frozen=True)
class ContextUpgradeChoice:
    """Result of searching for a larger-context model when the main model's window is too small."""

    target_model: str
    target_window: int
    current_window: int
    context_tokens: int
    source: Literal["config", "same_provider"]
    trigger_tokens: int | None = None
    skipped: tuple[SkippedCandidate, ...] = ()

    def format_detail(self) -> str:
        if self.context_tokens > self.current_window:
            return (
                f"context {format_context_k(self.context_tokens)} exceeds the "
                f"{format_context_k(self.current_window)} window"
            )
        trig = (
            self.trigger_tokens
            if self.trigger_tokens is not None
            else int(self.current_window * DEFAULT_COMPACTION_RATIO)
        )
        return (
            f"context {format_context_k(self.context_tokens)} exceeds the "
            f"{format_context_k(trig)} compaction threshold "
            f"({format_context_k(self.current_window)} window)"
        )


def select_context_upgrade_model(
    *,
    current_model: str,
    current_window: int,
    context_tokens: int,
    pool: ModelPool,
    config: ModelsConfig | None = None,
    workspace_root: Path | None = None,
    trigger_tokens: int | None = None,
    requires_tools: bool = True,
    requires_vision: bool = False,
    probe_ollama: bool = False,
    price_table: PriceTable | None = None,
) -> tuple[ContextUpgradeChoice | None, list[SkippedCandidate]]:
    """Find a larger-window model when context crosses the compaction threshold (Decision 6).

    Safeguard:
    1. Configured ``[models].main`` and ``[models].fallback`` entries first (F71; may cross
       providers only if configured).
    2. Same-provider models in ``pool`` next.
    Never automatically moves local -> cloud or across providers unless configured.
    """
    threshold = (
        trigger_tokens
        if (trigger_tokens is not None and trigger_tokens > 0)
        else current_window
    )
    if context_tokens <= threshold:
        return None, []

    cfg = config if config is not None else load_models_config(workspace_root)
    tbl = price_table if price_table is not None else load_price_table()
    try:
        current_provider, _ = parse_model_spec(current_model)
    except ValueError:
        current_provider = ""

    ordered_candidates: list[tuple[str, Literal["config", "same_provider"]]] = []
    seen: set[str] = {current_model}

    # 1. Configured [models].main and [models].fallback entries first (F71)
    for spec in cfg.main_and_fallback_models():
        if spec not in seen:
            seen.add(spec)
            ordered_candidates.append((spec, "config"))

    # 2. Same-provider models in the live pool (never cross-provider / local -> cloud)
    if current_provider:
        for spec in pool.models_by_provider.get(current_provider, []):
            if spec not in seen:
                seen.add(spec)
                ordered_candidates.append((spec, "same_provider"))

    req = CapabilityRequirement(
        min_context_tokens=context_tokens,
        requires_tools=requires_tools,
        requires_vision=requires_vision,
    )
    skipped: list[SkippedCandidate] = []
    for spec, src in ordered_candidates:
        fits, reason, cap = check_candidate_fits(
            spec,
            pool=pool,
            req=req,
            probe_ollama=probe_ollama,
            price_table=tbl,
        )
        if fits and cap is not None and cap.context_window > current_window:
            # When switching proactively before compaction, ensure the target model's
            # own compaction threshold won't immediately compact the same context.
            target_trigger = int(cap.context_window * DEFAULT_COMPACTION_RATIO)
            if context_tokens <= current_window and target_trigger < context_tokens:
                skipped.append(
                    SkippedCandidate(
                        model_spec=spec,
                        reason=(
                            f"compaction threshold {format_context_k(target_trigger)} "
                            f"< {format_context_k(context_tokens)} context"
                        ),
                        source=src,
                    )
                )
                continue
            return (
                ContextUpgradeChoice(
                    target_model=spec,
                    target_window=cap.context_window,
                    current_window=current_window,
                    context_tokens=context_tokens,
                    source=src,
                    trigger_tokens=threshold,
                    skipped=tuple(skipped),
                ),
                skipped,
            )
        skipped.append(
            SkippedCandidate(
                model_spec=spec,
                reason=reason
                or f"window {format_context_k(cap.context_window) if cap else '?'} not larger than {format_context_k(current_window)}",
                source=src,
            )
        )
    return None, skipped
