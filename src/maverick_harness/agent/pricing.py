"""Tiered model pricing loader and USD cost estimator (M10).

Loads built-in model prices from ``agent/prices.toml`` and merges optional user
overrides from ``~/.maverick/prices.toml``. Invalid user price files produce a
clear warning and fall back cleanly to the built-in table.
"""

from __future__ import annotations

import logging
import math
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

logger = logging.getLogger(__name__)

PriceSource = Literal["builtin", "user"]

_LOCAL_PROVIDER_PREFIXES: tuple[str, ...] = ("ollama:", "lmstudio:")
_ALLOWED_MODEL_KEYS: frozenset[str] = frozenset(
    {"input", "cache_read", "cache_write", "cache_write_1h", "output", "tiers"}
)
_ALLOWED_TIER_KEYS: frozenset[str] = frozenset(
    {
        "above_prompt_tokens",
        "input",
        "cache_read",
        "cache_write",
        "cache_write_1h",
        "output",
    }
)


@dataclass(frozen=True)
class PriceTier:
    """Prompt-size pricing tier active when a request exceeds ``above_prompt_tokens``."""

    above_prompt_tokens: int
    input: float
    cache_read: float
    output: float
    cache_write: float = 0.0
    cache_write_1h: float = 0.0

    def __post_init__(self) -> None:
        if self.cache_write == 0.0 and self.input > 0.0:
            object.__setattr__(self, "cache_write", self.input)
        if self.cache_write_1h == 0.0 and self.cache_write > 0.0:
            object.__setattr__(self, "cache_write_1h", self.cache_write)


@dataclass(frozen=True)
class ModelPrice:
    """Base and tiered USD per-1M-token rates for a normalized cloud model name."""

    name: str
    input: float
    cache_read: float
    output: float
    cache_write: float = 0.0
    cache_write_1h: float = 0.0
    tiers: tuple[PriceTier, ...] = ()
    source: PriceSource = "builtin"

    def __post_init__(self) -> None:
        if self.cache_write == 0.0 and self.input > 0.0:
            object.__setattr__(self, "cache_write", self.input)
        if self.cache_write_1h == 0.0 and self.cache_write > 0.0:
            object.__setattr__(self, "cache_write_1h", self.cache_write)

    def rates_for_prompt(self, prompt_tokens: int) -> tuple[float, float, float]:
        """Return ``(input, cache_read, output)`` USD/1M rates for ``prompt_tokens``."""
        in_r, cache_r, _cw5, _cw1h, out_r = self.full_rates_for_prompt(prompt_tokens)
        return in_r, cache_r, out_r

    def full_rates_for_prompt(
        self, prompt_tokens: int
    ) -> tuple[float, float, float, float, float]:
        """Return ``(input, cache_read, cache_write, cache_write_1h, output)`` USD/1M rates."""
        in_r = self.input
        cache_r = self.cache_read
        cw5_r = self.cache_write
        cw1h_r = self.cache_write_1h
        out_r = self.output
        for tier in self.tiers:
            if prompt_tokens > tier.above_prompt_tokens:
                in_r = tier.input
                cache_r = tier.cache_read
                cw5_r = tier.cache_write
                cw1h_r = tier.cache_write_1h
                out_r = tier.output
            else:
                break
        return in_r, cache_r, cw5_r, cw1h_r, out_r


@dataclass
class PriceTable:
    """Resolved model pricing table with provenance and any user-file warnings."""

    models: dict[str, ModelPrice] = field(default_factory=dict)
    builtin_path: Path = field(default_factory=lambda: builtin_prices_path())
    user_path: Path | None = None
    user_loaded: bool = False
    warnings: list[str] = field(default_factory=list)

    def lookup(self, model_spec: str) -> ModelPrice | None:
        if is_local_model(model_spec):
            return None
        name = normalize_model_name(model_spec)
        if not name:
            return None
        return self.models.get(name)


def builtin_prices_path() -> Path:
    """Return the path to the built-in ``prices.toml`` shipped with Mel."""
    return Path(__file__).resolve().parent / "prices.toml"


def default_user_prices_path() -> Path:
    """Return the per-user price override path (``~/.maverick/prices.toml``)."""
    return Path.home() / ".maverick" / "prices.toml"


def is_local_model(model_spec: str) -> bool:
    """Return True if ``model_spec`` targets a local inference server (no USD pricing)."""
    return model_spec.strip().lower().startswith(_LOCAL_PROVIDER_PREFIXES)


def normalize_model_name(model_spec: str) -> str:
    """Normalize ``provider:org/model`` into a lowercase lookup key."""
    lower = model_spec.strip().lower()
    if not lower:
        return ""
    return lower.split(":", 1)[-1].split("/")[-1].strip()


def _parse_rate(value: Any, *, field_name: str, model_key: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(
            f"Model '{model_key}' field '{field_name}' must be a non-negative number."
        )
    fval = float(value)
    if not math.isfinite(fval) or fval < 0.0:
        raise ValueError(
            f"Model '{model_key}' field '{field_name}' must be a finite number >= 0 (got {value!r})."
        )
    return fval


def _parse_prices_toml(
    path: Path,
    *,
    source: PriceSource,
) -> dict[str, ModelPrice]:
    raw_text = path.read_text(encoding="utf-8")
    data = tomllib.loads(raw_text)
    if not isinstance(data, dict):
        raise TypeError("Top-level TOML document must be a table.")
    extra_top = set(data.keys()) - {"models"}
    if extra_top:
        raise ValueError(
            f"Unknown top-level key(s) in {path.name}: {', '.join(sorted(extra_top))}. Expected only '[models.*]'."
        )
    models_raw = data.get("models")
    if models_raw is None:
        return {}
    if not isinstance(models_raw, dict):
        raise TypeError("'models' must be a TOML table mapping model names to rates.")

    parsed: dict[str, ModelPrice] = {}
    for raw_name, entry in models_raw.items():
        if not isinstance(raw_name, str) or not raw_name.strip():
            raise ValueError(
                "Model name keys under [models] must be non-empty strings."
            )
        key = normalize_model_name(raw_name)
        if not isinstance(entry, dict):
            raise TypeError(f"Model '{raw_name}' entry must be a TOML table.")
        unknown_keys = set(entry.keys()) - _ALLOWED_MODEL_KEYS
        if unknown_keys:
            raise ValueError(
                f"Model '{raw_name}' has unknown key(s): {', '.join(sorted(unknown_keys))}."
            )
        if "input" not in entry or "output" not in entry:
            raise ValueError(
                f"Model '{raw_name}' must specify both 'input' and 'output' rates."
            )
        in_rate = _parse_rate(entry["input"], field_name="input", model_key=raw_name)
        out_rate = _parse_rate(entry["output"], field_name="output", model_key=raw_name)
        cache_rate = _parse_rate(
            entry.get("cache_read", in_rate),
            field_name="cache_read",
            model_key=raw_name,
        )
        cache_write_rate = _parse_rate(
            entry.get("cache_write", in_rate),
            field_name="cache_write",
            model_key=raw_name,
        )
        cache_write_1h_rate = _parse_rate(
            entry.get("cache_write_1h", cache_write_rate),
            field_name="cache_write_1h",
            model_key=raw_name,
        )

        tiers_list: list[PriceTier] = []
        raw_tiers = entry.get("tiers", [])
        if raw_tiers is not None:
            if not isinstance(raw_tiers, list):
                raise TypeError(
                    f"Model '{raw_name}' field 'tiers' must be a list of tables."
                )
            seen_thresholds: set[int] = set()
            for idx, tier_raw in enumerate(raw_tiers):
                if not isinstance(tier_raw, dict):
                    raise TypeError(
                        f"Model '{raw_name}' tier #{idx + 1} must be a TOML table."
                    )
                unknown_tier = set(tier_raw.keys()) - _ALLOWED_TIER_KEYS
                if unknown_tier:
                    raise ValueError(
                        f"Model '{raw_name}' tier #{idx + 1} has unknown key(s): "
                        f"{', '.join(sorted(unknown_tier))}."
                    )
                if "above_prompt_tokens" not in tier_raw:
                    raise ValueError(
                        f"Model '{raw_name}' tier #{idx + 1} must specify 'above_prompt_tokens'."
                    )
                thresh_raw = tier_raw["above_prompt_tokens"]
                if (
                    isinstance(thresh_raw, bool)
                    or not isinstance(thresh_raw, int)
                    or thresh_raw <= 0
                ):
                    raise ValueError(
                        f"Model '{raw_name}' tier #{idx + 1} 'above_prompt_tokens' must be a positive integer."
                    )
                if thresh_raw in seen_thresholds:
                    raise ValueError(
                        f"Model '{raw_name}' has duplicate tier threshold {thresh_raw}."
                    )
                seen_thresholds.add(thresh_raw)
                t_in = _parse_rate(
                    tier_raw.get("input", in_rate),
                    field_name=f"tiers[{idx}].input",
                    model_key=raw_name,
                )
                t_out = _parse_rate(
                    tier_raw.get("output", out_rate),
                    field_name=f"tiers[{idx}].output",
                    model_key=raw_name,
                )
                t_cache = _parse_rate(
                    tier_raw.get("cache_read", cache_rate),
                    field_name=f"tiers[{idx}].cache_read",
                    model_key=raw_name,
                )
                t_cw = _parse_rate(
                    tier_raw.get("cache_write", t_in),
                    field_name=f"tiers[{idx}].cache_write",
                    model_key=raw_name,
                )
                t_cw1h = _parse_rate(
                    tier_raw.get("cache_write_1h", t_cw),
                    field_name=f"tiers[{idx}].cache_write_1h",
                    model_key=raw_name,
                )
                tiers_list.append(
                    PriceTier(
                        above_prompt_tokens=thresh_raw,
                        input=t_in,
                        cache_read=t_cache,
                        output=t_out,
                        cache_write=t_cw,
                        cache_write_1h=t_cw1h,
                    )
                )
            tiers_list.sort(key=lambda t: t.above_prompt_tokens)

        parsed[key] = ModelPrice(
            name=key,
            input=in_rate,
            cache_read=cache_rate,
            output=out_rate,
            cache_write=cache_write_rate,
            cache_write_1h=cache_write_1h_rate,
            tiers=tuple(tiers_list),
            source=source,
        )
    return parsed


# Cache keyed by (resolved_user_path, user_mtime_ns_or_none) so tests and live edits stay fresh.
_PRICE_TABLE_CACHE: tuple[str, int | None, PriceTable] | None = None


def clear_price_table_cache() -> None:
    """Reset the in-process cached price table (primarily for tests)."""
    global _PRICE_TABLE_CACHE
    _PRICE_TABLE_CACHE = None


def load_price_table(
    *,
    user_prices_path: Path | None = None,
    builtin_path: Path | None = None,
    use_cache: bool = True,
) -> PriceTable:
    """Load built-in prices and overlay ``~/.maverick/prices.toml`` if present.

    Invalid user price files never raise; instead, a clear warning is attached
    to ``PriceTable.warnings`` and Mel falls back to the built-in table.
    """
    global _PRICE_TABLE_CACHE
    b_path = (builtin_path or builtin_prices_path()).resolve()
    u_path = (user_prices_path or default_user_prices_path()).resolve()

    user_mtime: int | None = None
    try:
        if u_path.is_file():
            user_mtime = u_path.stat().st_mtime_ns
    except OSError:
        user_mtime = None

    if (
        use_cache
        and builtin_path is None
        and _PRICE_TABLE_CACHE is not None
        and _PRICE_TABLE_CACHE[0] == str(u_path)
        and _PRICE_TABLE_CACHE[1] == user_mtime
    ):
        return _PRICE_TABLE_CACHE[2]

    models = _parse_prices_toml(b_path, source="builtin")
    warnings: list[str] = []
    user_loaded = False

    if u_path.is_file():
        try:
            overrides = _parse_prices_toml(u_path, source="user")
            models.update(overrides)
            user_loaded = True
        except (OSError, tomllib.TOMLDecodeError, TypeError, ValueError) as exc:
            msg = (
                f"Invalid user prices file '{u_path}': {exc}. "
                "Falling back to built-in prices."
            )
            warnings.append(msg)
            logger.warning("%s", msg)

    table = PriceTable(
        models=models,
        builtin_path=b_path,
        user_path=u_path if u_path.is_file() else None,
        user_loaded=user_loaded,
        warnings=warnings,
    )
    if use_cache and builtin_path is None:
        _PRICE_TABLE_CACHE = (str(u_path), user_mtime, table)
    return table


def builtin_pricing_per_million() -> dict[str, tuple[float, float, float]]:
    """Return base ``(input, cache_read, output)`` tuples from the built-in prices.toml."""
    models = _parse_prices_toml(builtin_prices_path(), source="builtin")
    return {k: (v.input, v.cache_read, v.output) for k, v in models.items()}


def estimate_cost_usd(
    model_spec: str,
    input_tokens: int,
    output_tokens: int,
    cache_read_tokens: int = 0,
    *,
    cache_write_tokens: int = 0,
    cache_write_1h_tokens: int = 0,
    prompt_tokens: int | None = None,
    price_table: PriceTable | None = None,
) -> float | None:
    """Estimate USD cost for a priced cloud model, or None for local/unpriced models.

    Follows pydantic-ai's inclusive bucket convention:
    - ``input_tokens`` includes ``cache_read_tokens`` and ``cache_write_tokens``.
    - ``cache_write_tokens`` includes ``cache_write_1h_tokens`` (the remainder are 5m writes).

    When ``prompt_tokens`` is provided for a single model request, tiered prompt
    pricing (e.g. >100K prompt tokens on Claude Haiku 5.5) applies. When omitted
    (for cumulative multi-request totals), base rates are used.
    """
    if is_local_model(model_spec):
        return None
    table = price_table or load_price_table()
    entry = table.lookup(model_spec)
    if entry is None:
        return None
    if prompt_tokens is None:
        in_rate = entry.input
        cache_rate = entry.cache_read
        cw5_rate = entry.cache_write
        cw1h_rate = entry.cache_write_1h
        out_rate = entry.output
    else:
        in_rate, cache_rate, cw5_rate, cw1h_rate, out_rate = (
            entry.full_rates_for_prompt(max(0, prompt_tokens))
        )
    in_t = max(0, int(input_tokens))
    cr_t = max(0, int(cache_read_tokens))
    cw_total = max(0, int(cache_write_tokens))
    cw_1h = max(0, min(cw_total, int(cache_write_1h_tokens)))
    cw_5m = max(0, cw_total - cw_1h)
    uncached_in = max(0, in_t - cr_t - cw_total)
    return (
        (uncached_in * in_rate)
        + (cr_t * cache_rate)
        + (cw_5m * cw5_rate)
        + (cw_1h * cw1h_rate)
        + (max(0, int(output_tokens)) * out_rate)
    ) / 1_000_000.0


def estimate_input_cost_usd(
    model_spec: str,
    estimated_input_tokens: int,
    *,
    cached_input_tokens: int = 0,
    cache_ttl: str | None = None,
    price_table: PriceTable | None = None,
) -> float | None:
    """Estimate input-only USD cost for a single upcoming request.

    ``estimated_input_tokens`` is the total prompt size (used for prompt-size
    tier selection, including cache reads & writes); ``cached_input_tokens`` is
    the prefix expected to hit prompt cache and be billed at ``cache_read``.
    When ``cache_ttl`` is ``"5m"`` or ``"1h"``, newly added uncached tokens are
    priced at the corresponding cache-write rate (matching Anthropic billing).
    """
    total_in = max(0, int(estimated_input_tokens))
    cached = max(0, min(total_in, int(cached_input_tokens)))
    new_tokens = max(0, total_in - cached)
    cw_total = 0
    cw_1h = 0
    if cache_ttl == "1h" and new_tokens > 0:
        cw_total = new_tokens
        cw_1h = new_tokens
    elif cache_ttl == "5m" and new_tokens > 0:
        cw_total = new_tokens
    return estimate_cost_usd(
        model_spec,
        total_in,
        0,
        cached,
        cache_write_tokens=cw_total,
        cache_write_1h_tokens=cw_1h,
        prompt_tokens=total_in,
        price_table=price_table,
    )
