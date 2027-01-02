"""Prompt-cache settings, TTL config, prefix fingerprinting, and break classification (M18)."""

from __future__ import annotations

import hashlib
import json
import logging
import tomllib
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from pydantic_ai.models.anthropic import AnthropicModelSettings

logger = logging.getLogger(__name__)

CacheTtl = Literal["5m", "1h", "off"]
CacheBreakReason = Literal[
    "compaction",
    "model_switch",
    "model_fallback",
    "agent_switch",
    "prompt_changed",
    "tools_changed",
    "cache_expired",
    "unknown",
]

VALID_CACHE_TTLS: tuple[CacheTtl, ...] = ("5m", "1h", "off")
CACHE_TTL_SECONDS: dict[CacheTtl, int] = {"5m": 300, "1h": 3600, "off": 0}
INTERACTIVE_CACHE_SURFACES: frozenset[str] = frozenset({"tui", "web", "zed"})
CACHE_REPORTING_PROVIDERS: frozenset[str] = frozenset(
    {"anthropic", "openai", "openrouter"}
)


def default_user_config_path() -> Path:
    """Return the per-user general config file path (``~/.maverick/config.toml``)."""
    return Path.home() / ".maverick" / "config.toml"


def project_config_path(workspace_root: Path) -> Path:
    """Return the per-project config file path (``<repo>/.maverick/config.toml``)."""
    return workspace_root.resolve() / ".maverick" / "config.toml"


def normalize_cache_ttl(raw: str | None) -> CacheTtl | None:
    """Validate and normalize a cache TTL string (``5m``, ``1h``, or ``off``)."""
    if raw is None:
        return None
    val = raw.strip().lower()
    if not val:
        return None
    if val in ("5m", "1h", "off"):
        return val  # type: ignore[return-value]
    valid = ", ".join(VALID_CACHE_TTLS)
    raise ValueError(f"Invalid cache TTL '{raw}'. Must be one of: {valid}.")


def default_cache_ttl_for_surface(surface: str | None) -> CacheTtl:
    """Return the default cache TTL for a Mel surface (1h interactive, 5m batch/eval)."""
    norm = (surface or "").strip().lower()
    if norm in INTERACTIVE_CACHE_SURFACES:
        return "1h"
    return "5m"


def _read_cache_ttl_from_toml(path: Path) -> CacheTtl | None:
    """Read ``cache_ttl`` or ``[cache].ttl`` from a TOML config file if present."""
    if not path.is_file():
        return None
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        logger.warning("Ignoring invalid config file '%s': %s", path, exc)
        return None
    if not isinstance(data, dict):
        return None
    raw: Any = data.get("cache_ttl")
    if raw is None and isinstance(data.get("cache"), dict):
        cache_tbl = data["cache"]
        raw = cache_tbl.get("ttl") or cache_tbl.get("cache_ttl")
    if raw is None:
        return None
    if not isinstance(raw, str):
        logger.warning("Ignoring non-string cache_ttl in '%s' (got %r).", path, raw)
        return None
    try:
        return normalize_cache_ttl(raw)
    except ValueError as exc:
        logger.warning("Ignoring invalid cache_ttl in '%s': %s", path, exc)
        return None


def resolve_cache_ttl(
    surface: str | None = None,
    *,
    cli_override: str | None = None,
    workspace_root: Path | None = None,
    user_config_path: Path | None = None,
) -> CacheTtl:
    """Resolve effective cache TTL: CLI flag > project config > user config > surface default."""
    explicit = normalize_cache_ttl(cli_override)
    if explicit is not None:
        return explicit
    if workspace_root is not None:
        proj = _read_cache_ttl_from_toml(project_config_path(workspace_root))
        if proj is not None:
            return proj
    u_path = (
        user_config_path if user_config_path is not None else default_user_config_path()
    )
    user_val = _read_cache_ttl_from_toml(u_path)
    if user_val is not None:
        return user_val
    return default_cache_ttl_for_surface(surface)


def build_anthropic_cache_settings(cache_ttl: CacheTtl) -> AnthropicModelSettings:
    """Build AnthropicModelSettings with automatic + instructions + tools cache breakpoints."""
    from pydantic_ai.models.anthropic import AnthropicModelSettings

    if cache_ttl == "off":
        return AnthropicModelSettings()
    return AnthropicModelSettings(
        anthropic_cache=cache_ttl,
        anthropic_cache_instructions=cache_ttl,
        anthropic_cache_tool_definitions=cache_ttl,
    )


def compute_prefix_fingerprint(
    system_prompt: str,
    tool_schemas: Sequence[dict[str, Any]],
) -> tuple[str, str, str]:
    """Compute deterministic ``(prefix_hash, prompt_hash, tools_hash)`` (16-hex SHA-256).

    Tool schemas are canonicalized by JSON key sorting (while preserving list order so
    tool ordering regressions are detected by the fingerprint!).
    """
    prompt_hash = hashlib.sha256(system_prompt.encode("utf-8")).hexdigest()[:16]
    canonical_tools = [
        {
            "name": str(s.get("name", "")),
            "description": str(s.get("description", "")),
            "parameters": s.get("parameters")
            if isinstance(s.get("parameters"), dict)
            else {},
        }
        for s in tool_schemas
    ]
    tools_blob = json.dumps(
        canonical_tools, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    tools_hash = hashlib.sha256(tools_blob.encode("utf-8")).hexdigest()[:16]
    prefix_hash = hashlib.sha256(f"{prompt_hash}:{tools_hash}".encode()).hexdigest()[
        :16
    ]
    return prefix_hash, prompt_hash, tools_hash


LOCAL_CACHE_PROVIDERS: frozenset[str] = frozenset({"ollama", "lmstudio"})


def is_local_model(model_spec: str) -> bool:
    """Return True when ``model_spec`` uses a local inference server (Ollama or LM Studio)."""
    lower = (model_spec or "").strip().lower()
    if ":" not in lower:
        return False
    provider = lower.split(":", 1)[0].strip()
    return provider in LOCAL_CACHE_PROVIDERS


def format_local_cache_reread_note(
    model_spec: str, elapsed_seconds: float | None = None
) -> str:
    """Format a quiet, plain-English note when a local model rereads the chat (F166)."""
    raw = (model_spec or "").strip()
    provider, _, model_name = raw.partition(":")
    prov_low = provider.strip().lower()
    short_name = model_name.strip() or raw or "The local model"
    backend_label = "LM Studio" if prov_low == "lmstudio" else "Ollama"
    if elapsed_seconds is not None and elapsed_seconds >= 1.0:
        secs = round(elapsed_seconds)
        return (
            f"{short_name} had to reread this chat (after {secs}s pause). "
            f"{backend_label} had freed its memory."
        )
    return (
        f"{short_name} had to reread this chat. {backend_label} had freed its memory."
    )


def provider_reports_caching(model_spec: str) -> bool:
    """Return True when the model's provider reports prompt-cache token counts."""
    lower = (model_spec or "").strip().lower()
    if ":" not in lower:
        return False
    provider = lower.split(":", 1)[0].strip()
    return provider in CACHE_REPORTING_PROVIDERS


def compute_cache_hit_ratio(
    input_tokens: int,
    cache_read_tokens: int,
    *,
    cache_write_tokens: int = 0,
    model_spec: str = "",
) -> float | None:
    """Return cache hit ratio in ``[0.0, 1.0]``, or ``None`` when caching is not reported."""
    in_t = max(0, int(input_tokens))
    cr_t = max(0, int(cache_read_tokens))
    cw_t = max(0, int(cache_write_tokens))
    if cr_t > 0 and in_t > 0:
        return min(1.0, cr_t / in_t)
    if in_t <= 0:
        return None
    if cw_t > 0 or provider_reports_caching(model_spec):
        return 0.0
    return None


def format_cache_hit_pct(
    input_tokens: int,
    cache_read_tokens: int,
    *,
    cache_write_tokens: int = 0,
    model_spec: str = "",
) -> str:
    """Format cache hit percentage for usage lines (e.g. ``94%`` or ``n/a``)."""
    ratio = compute_cache_hit_ratio(
        input_tokens,
        cache_read_tokens,
        cache_write_tokens=cache_write_tokens,
        model_spec=model_spec,
    )
    if ratio is None:
        return "n/a"
    return f"{round(ratio * 100)}%"


def resolve_resumed_system_prompt(
    saved_system_prompt: str,
    last_active_iso: str,
    *,
    cache_ttl: CacheTtl,
    now: datetime | None = None,
) -> str | None:
    """Reuse saved system prompt on resume if within the cache TTL, else return None to rebuild."""
    if not saved_system_prompt or not saved_system_prompt.strip():
        return None
    ttl_s = CACHE_TTL_SECONDS.get(cache_ttl, 0)
    if ttl_s <= 0 or not last_active_iso:
        return None
    try:
        iso = (
            last_active_iso[:-1] + "+00:00"
            if last_active_iso.endswith("Z")
            else last_active_iso
        )
        last_dt = datetime.fromisoformat(iso)
        if last_dt.tzinfo is None:
            last_dt = last_dt.replace(tzinfo=UTC)
    except ValueError:
        return None
    ref_now = now if now is not None else datetime.now(UTC)
    if ref_now.tzinfo is None:
        ref_now = ref_now.replace(tzinfo=UTC)
    elapsed = (ref_now - last_dt).total_seconds()
    if 0 <= elapsed < ttl_s:
        return saved_system_prompt
    return None


@dataclass(frozen=True)
class CacheBreakDetection:
    """Detected prompt-cache break and its classified cause."""

    reason: CacheBreakReason
    prev_prefix_hash: str
    prefix_hash: str
    prev_cache_read_tokens: int
    cache_read_tokens: int
    cache_write_tokens: int
    input_tokens: int
    elapsed_seconds: float | None
    detail: str


class CacheBreakTracker:
    """Tracks prefix fingerprints & cache reads across requests to classify cache breaks."""

    def __init__(self, *, cache_ttl: CacheTtl = "5m") -> None:
        self.cache_ttl: CacheTtl = cache_ttl
        self.request_count: int = 0
        self.last_model_spec: str = ""
        self.last_agent_name: str = ""
        self.last_prefix_hash: str = ""
        self.last_prompt_hash: str = ""
        self.last_tools_hash: str = ""
        self.last_cache_ttl: CacheTtl = cache_ttl
        self.last_input_tokens: int = 0
        self.last_cache_read_tokens: int = 0
        self.last_cache_write_tokens: int = 0
        self.last_request_ts: float | None = None
        self.ever_saw_cache: bool = False
        self._compacted_since_last: bool = False
        self._fallback_switch_since_last: bool = False

    def mark_compacted(self) -> None:
        """Record that history compaction happened before the next model request."""
        self._compacted_since_last = True

    def mark_model_fallback(self) -> None:
        """Record that Mel switched to a fallback model before the next request (M9)."""
        self._fallback_switch_since_last = True

    def reset(self) -> None:
        """Reset all tracked cache state (e.g. on ``/clear``)."""
        self.request_count = 0
        self.last_model_spec = ""
        self.last_agent_name = ""
        self.last_prefix_hash = ""
        self.last_prompt_hash = ""
        self.last_tools_hash = ""
        self.last_input_tokens = 0
        self.last_cache_read_tokens = 0
        self.last_cache_write_tokens = 0
        self.last_request_ts = None
        self.ever_saw_cache = False
        self._compacted_since_last = False
        self._fallback_switch_since_last = False

    def seed_from_resumed_session(
        self,
        *,
        model_spec: str,
        agent_name: str,
        prefix_hash: str,
        prompt_hash: str,
        tools_hash: str,
        cache_ttl: CacheTtl,
        last_request_ts: float | None = None,
        had_prior_turns: bool = False,
    ) -> None:
        """Seed baseline state on session resume so TTL expiry or prompt rebuilds classify cleanly."""
        if not had_prior_turns:
            return
        self.request_count = max(1, self.request_count)
        self.last_model_spec = model_spec
        self.last_agent_name = agent_name
        self.last_prefix_hash = prefix_hash
        self.last_prompt_hash = prompt_hash
        self.last_tools_hash = tools_hash
        self.last_cache_ttl = cache_ttl
        self.last_request_ts = last_request_ts
        if provider_reports_caching(model_spec) and cache_ttl != "off":
            self.ever_saw_cache = True

    def observe_request(
        self,
        *,
        model_spec: str,
        agent_name: str,
        prefix_hash: str,
        prompt_hash: str,
        tools_hash: str,
        cache_ttl: CacheTtl,
        input_tokens: int,
        cache_read_tokens: int,
        cache_write_tokens: int = 0,
        now_ts: float | None = None,
    ) -> CacheBreakDetection | None:
        """Record a completed model request and return a ``CacheBreakDetection`` if cache broke."""
        in_t = max(0, int(input_tokens))
        cr_t = max(0, int(cache_read_tokens))
        cw_t = max(0, int(cache_write_tokens))
        ts = now_ts if now_ts is not None else datetime.now(UTC).timestamp()

        compacted = self._compacted_since_last
        self._compacted_since_last = False
        fallback_switch = self._fallback_switch_since_last
        self._fallback_switch_since_last = False

        detection: CacheBreakDetection | None = None
        has_prior = self.request_count > 0
        reports_cache = (
            cr_t > 0
            or cw_t > 0
            or self.ever_saw_cache
            or (cache_ttl != "off" and provider_reports_caching(model_spec))
        )

        if has_prior and reports_cache and cache_ttl != "off":
            elapsed: float | None = (
                max(0.0, ts - self.last_request_ts)
                if self.last_request_ts is not None
                else None
            )
            prev_cached_baseline = max(
                self.last_cache_read_tokens,
                self.last_cache_write_tokens,
            )
            ttl_s = CACHE_TTL_SECONDS.get(self.last_cache_ttl, 0)
            expired = elapsed is not None and ttl_s > 0 and elapsed > ttl_s

            # Determine whether cache reads actually dropped / missed relative to prior prefix.
            prior_had_cache_material = (
                self.ever_saw_cache
                or prev_cached_baseline > 0
                or self.last_input_tokens >= 1024
            )
            dropped = compacted or (
                prior_had_cache_material
                and (
                    (
                        fallback_switch
                        and bool(self.last_model_spec)
                        and model_spec != self.last_model_spec
                    )
                    or (cr_t == 0 and in_t >= 1024)
                    or (
                        self.last_cache_read_tokens > 0
                        and cr_t < int(self.last_cache_read_tokens * 0.5)
                    )
                    or (
                        self.last_input_tokens >= 1024
                        and cw_t >= int(self.last_input_tokens * 0.5)
                        and cr_t < int(self.last_input_tokens * 0.5)
                    )
                )
            )

            if dropped:
                reason: CacheBreakReason
                if compacted:
                    reason = "compaction"
                    detail = (
                        f"Conversation compacted; {cr_t:,} tokens still read from cache"
                        if cr_t > 0
                        else "Conversation compacted; prefix rebuilt"
                    )
                elif self.last_model_spec and model_spec != self.last_model_spec:
                    if fallback_switch:
                        reason = "model_fallback"
                        detail = (
                            f"Model fallback ({self.last_model_spec} -> {model_spec})"
                        )
                    else:
                        reason = "model_switch"
                        detail = (
                            f"Model switched ({self.last_model_spec} -> {model_spec})"
                        )
                elif self.last_agent_name and agent_name != self.last_agent_name:
                    reason = "agent_switch"
                    detail = f"Agent switched ({self.last_agent_name} -> {agent_name})"
                elif expired:
                    reason = "cache_expired"
                    el_str = f"{round(elapsed)}s" if elapsed is not None else "unknown"
                    detail = f"Cache TTL ({self.last_cache_ttl}) expired after {el_str}"
                elif self.last_prompt_hash and prompt_hash != self.last_prompt_hash:
                    reason = "prompt_changed"
                    detail = f"System prompt hash changed ({self.last_prompt_hash} -> {prompt_hash})"
                elif self.last_tools_hash and tools_hash != self.last_tools_hash:
                    reason = "tools_changed"
                    detail = f"Tool definitions hash changed ({self.last_tools_hash} -> {tools_hash})"
                else:
                    reason = "unknown"
                    if is_local_model(model_spec):
                        detail = format_local_cache_reread_note(model_spec, elapsed)
                    else:
                        detail = (
                            f"Cache read dropped ({self.last_cache_read_tokens:,} -> {cr_t:,} tokens) "
                            "with identical prompt, tools, model, and active TTL"
                        )
                detection = CacheBreakDetection(
                    reason=reason,
                    prev_prefix_hash=self.last_prefix_hash,
                    prefix_hash=prefix_hash,
                    prev_cache_read_tokens=self.last_cache_read_tokens,
                    cache_read_tokens=cr_t,
                    cache_write_tokens=cw_t,
                    input_tokens=in_t,
                    elapsed_seconds=round(elapsed, 2) if elapsed is not None else None,
                    detail=detail,
                )

        self.request_count += 1
        self.last_model_spec = model_spec
        self.last_agent_name = agent_name
        self.last_prefix_hash = prefix_hash
        self.last_prompt_hash = prompt_hash
        self.last_tools_hash = tools_hash
        self.last_cache_ttl = cache_ttl
        self.last_input_tokens = in_t
        self.last_cache_read_tokens = cr_t
        self.last_cache_write_tokens = cw_t
        self.last_request_ts = ts
        if cr_t > 0 or cw_t > 0:
            self.ever_saw_cache = True
        return detection
