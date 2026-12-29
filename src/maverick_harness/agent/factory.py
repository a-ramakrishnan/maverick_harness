from __future__ import annotations

import json
import os
import stat
import time
import urllib.parse
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from dotenv import load_dotenv

if TYPE_CHECKING:
    from pydantic_ai.models import Model

from maverick_harness.agent.pricing import (
    builtin_pricing_per_million,
)
from maverick_harness.agent.pricing import (
    estimate_cost_usd as _estimate_cost_usd_tiered,
)
from maverick_harness.context.compaction import (
    context_window_for_model,
    register_model_context_window,
)
from maverick_harness.harness.cache import (
    CacheTtl,
    build_anthropic_cache_settings,
    normalize_cache_ttl,
)

DEFAULT_MODEL = "openai:gpt-6.1-terra"
DEFAULT_ANTHROPIC_MODEL = "anthropic:claude-opus-5-5"
DEFAULT_OPENROUTER_MODEL = "openrouter:anthropic/claude-sonnet-4"
DEFAULT_OPENAI_MODELS: tuple[str, ...] = (
    DEFAULT_MODEL,
    "openai:gpt-6.2-sol",
    "openai:gpt-6.2-astra",
)
DEFAULT_ANTHROPIC_MODELS: tuple[str, ...] = (
    DEFAULT_ANTHROPIC_MODEL,
    "anthropic:claude-sonnet-5-5",
    "anthropic:claude-haiku-5-5",
)
DEFAULT_OPENROUTER_MODELS: tuple[str, ...] = (
    DEFAULT_OPENROUTER_MODEL,
    "openrouter:anthropic/claude-opus-4.5",
)
DEFAULT_MODELS: tuple[str, ...] = (
    *DEFAULT_OPENAI_MODELS,
    *DEFAULT_ANTHROPIC_MODELS,
    *DEFAULT_OPENROUTER_MODELS,
)
PROVIDER_MAX_RETRIES = 8
OPENAI_MAX_RETRIES = PROVIDER_MAX_RETRIES
SUPPORTED_PROVIDERS = ("openai", "anthropic", "openrouter", "ollama", "lmstudio")

PROVIDER_API_KEY_ENV: dict[str, str] = {
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
}
_ENV_KEY_TO_PROVIDER: dict[str, str] = {
    "OPENAI_API_KEY": "openai",
    "ANTHROPIC_API_KEY": "anthropic",
    "OPENROUTER_API_KEY": "openrouter",
    "OLLAMA_BASE_URL": "ollama",
    "LMSTUDIO_BASE_URL": "lmstudio",
}
NO_MODEL_AVAILABLE_ERROR: str = (
    "No model available: set ANTHROPIC_API_KEY / OPENAI_API_KEY / OPENROUTER_API_KEY "
    "or start Ollama / LM Studio"
)
DEFAULT_PROVIDER_PAUSE_SECONDS: float = 30.0

# Approximate USD per 1M tokens: (input, cached_input, output)
# Loaded from the built-in agent/prices.toml (base tier); kept for backwards compatibility.
MODEL_PRICING_PER_MILLION: dict[str, tuple[float, float, float]] = (
    builtin_pricing_per_million()
)

_openrouter_windows_loaded = False


def mask_secret(value: str | None) -> str:
    """Return a masked preview of a secret key (never exposing the full value)."""
    if not value:
        return ""
    clean = value.strip()
    if len(clean) <= 8:
        return "****"
    return f"{clean[:4]}...{clean[-4:]}"


def default_user_env_path() -> Path:
    """Return the per-user Mel Harness config env file (~/.maverick/.env)."""
    return Path.home() / ".maverick" / ".env"


def default_traces_dir() -> Path:
    """Return the per-user default traces directory (~/.maverick/traces)."""
    return Path.home() / ".maverick" / "traces"


def estimate_cost_usd(
    model_spec: str,
    input_tokens: int,
    output_tokens: int,
    cache_read_tokens: int = 0,
    *,
    cache_write_tokens: int = 0,
    cache_write_1h_tokens: int = 0,
    prompt_tokens: int | None = None,
) -> float | None:
    """Estimate USD cost for priced cloud models (reading prices.toml + overrides), or None."""
    return _estimate_cost_usd_tiered(
        model_spec,
        input_tokens,
        output_tokens,
        cache_read_tokens,
        cache_write_tokens=cache_write_tokens,
        cache_write_1h_tokens=cache_write_1h_tokens,
        prompt_tokens=prompt_tokens,
    )


def load_harness_env() -> None:
    """Load project-local .env first, then ~/.maverick/.env (shell env > project .env > user .env)."""
    local_env = Path.cwd() / ".env"
    if local_env.is_file():
        load_dotenv(local_env)
    user_env = default_user_env_path()
    if user_env.is_file():
        load_dotenv(user_env)


def save_env_key(key_name: str, value: str, env_path: Path | None = None) -> Path:
    """Safely create or update `KEY=value` in env file (default ~/.maverick/.env, mode 0600)."""
    target = (env_path or default_user_env_path()).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    if os.name == "posix" and target.parent == default_user_env_path().resolve().parent:
        target.parent.chmod(stat.S_IRWXU)
    sanitized_val = value.replace("\n", "").replace("\r", "").strip()
    lines: list[str] = []
    if target.exists():
        lines = target.read_text(encoding="utf-8").splitlines()
    prefix = f"{key_name}="
    replaced = False
    new_lines: list[str] = []
    for ln in lines:
        if ln.startswith(prefix) or ln.lstrip().startswith(f"export {prefix}"):
            if not replaced:
                new_lines.append(f"{key_name}={sanitized_val}")
                replaced = True
        else:
            new_lines.append(ln)
    if not replaced:
        new_lines.append(f"{key_name}={sanitized_val}")
    target.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
    if os.name == "posix":
        target.chmod(stat.S_IRUSR | stat.S_IWUSR)
    provider = _ENV_KEY_TO_PROVIDER.get(key_name)
    if provider is not None:
        GLOBAL_PROVIDER_HEALTH.clear_provider(provider)
    return target


_ORIG_URLOPEN = urllib.request.urlopen
_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})


def urlopen_local(req: urllib.request.Request, *, timeout: float = 1.5) -> Any:
    """Open a local probe request, bypassing HTTP(S)_PROXY for loopback hosts.

    If a test has monkeypatched ``urllib.request.urlopen``, delegate to it so
    existing offline unit tests continue to intercept the request.
    """
    host = (urllib.parse.urlparse(req.full_url).hostname or "").lower()
    if urllib.request.urlopen is _ORIG_URLOPEN and host in _LOOPBACK_HOSTS:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        return opener.open(req, timeout=timeout)
    return urllib.request.urlopen(req, timeout=timeout)


def detect_local_ollama_models(
    base_url: str | None = None,
    *,
    timeout: float = 1.5,
) -> list[str]:
    """Return installed local Ollama model names if the server is reachable, else []."""
    raw = (
        (base_url or os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1"))
        .rstrip("/")
        .removesuffix("/v1")
    )
    tags_url = f"{raw}/api/tags"
    try:
        req = urllib.request.Request(tags_url, headers={"Accept": "application/json"})
        with urlopen_local(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except Exception:  # noqa: BLE001
        return []
    models: list[str] = []
    for item in payload.get("models") or []:
        if isinstance(item, dict) and isinstance(item.get("name"), str):
            name = item["name"].strip()
            if name and "embed" not in name.lower():
                models.append(name)
    return models


def detect_ollama_running_models(
    base_url: str | None = None,
    *,
    timeout: float = 1.5,
) -> list[dict[str, Any]]:
    """Return currently loaded Ollama models from /api/ps (including context_length), else []."""
    raw = (
        (base_url or os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1"))
        .rstrip("/")
        .removesuffix("/v1")
    )
    ps_url = f"{raw}/api/ps"
    try:
        req = urllib.request.Request(ps_url, headers={"Accept": "application/json"})
        with urlopen_local(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except Exception:  # noqa: BLE001
        return []
    result: list[dict[str, Any]] = []
    for item in payload.get("models") or []:
        if isinstance(item, dict) and isinstance(item.get("name"), str):
            result.append(item)
    return result


def detect_local_lmstudio_models(
    base_url: str | None = None,
    *,
    timeout: float = 1.5,
) -> list[str]:
    """Return loaded local LM Studio model IDs from ``/v1/models`` if reachable, else []."""
    raw = (
        base_url or os.getenv("LMSTUDIO_BASE_URL", "http://localhost:1234/v1")
    ).rstrip("/")
    models_url = f"{raw}/models" if raw.endswith("/v1") else f"{raw}/v1/models"
    try:
        req = urllib.request.Request(models_url, headers={"Accept": "application/json"})
        with urlopen_local(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except Exception:  # noqa: BLE001
        return []
    models: list[str] = []
    entries = payload.get("data")
    if not isinstance(entries, list):
        entries = payload.get("models")
    for item in entries or []:
        if not isinstance(item, dict):
            continue
        raw_id = item.get("id") or item.get("name")
        if isinstance(raw_id, str):
            name = raw_id.strip()
            if name and "embed" not in name.lower() and name not in models:
                models.append(name)
    return models


@dataclass(frozen=True)
class ProviderHealthEvent:
    """Outcome emitted when a provider transitions to dropped or paused (M9)."""

    provider: str
    action: Literal["dropped", "paused"]
    reason: str
    pause_seconds: float | None = None
    first_notice: bool = True


class ProviderHealthTracker:
    """Per-session tracker for provider auth failures (drop) and rate/server errors (pause)."""

    def __init__(
        self,
        *,
        pause_seconds: float = DEFAULT_PROVIDER_PAUSE_SECONDS,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self._pause_seconds = max(0.0, float(pause_seconds))
        self._clock: Callable[[], float] = clock or time.monotonic
        self._dropped: dict[str, str] = {}
        self._paused: dict[str, tuple[float, str]] = {}

    def record_error(
        self,
        provider: str,
        message: str,
        *,
        status_code: int | None = None,
    ) -> ProviderHealthEvent | None:
        """Record a provider error; returns a transition event if dropped or paused."""
        prov = (provider or "").strip().lower()
        if not prov:
            return None
        from maverick_harness.evals.replay import classify_provider_error

        kind, code = classify_provider_error(message, status_code=status_code)
        if kind == "auth_error":
            err_code = code if code in {401, 403} else 401
            reason = f"{err_code} earlier this session"
            already_dropped = prov in self._dropped
            self._dropped[prov] = reason
            self._paused.pop(prov, None)
            return ProviderHealthEvent(
                provider=prov,
                action="dropped",
                reason=reason,
                pause_seconds=None,
                first_notice=not already_dropped,
            )
        if kind in {"rate_limit", "server_error"}:
            err_code = code or (429 if kind == "rate_limit" else 500)
            label = "rate-limited" if kind == "rate_limit" else "server error"
            reason = f"{err_code} {label} (paused {round(self._pause_seconds)}s)"
            now = self._clock()
            prev = self._paused.get(prov)
            already_paused = prev is not None and now < prev[0]
            self._paused[prov] = (now + self._pause_seconds, reason)
            return ProviderHealthEvent(
                provider=prov,
                action="paused",
                reason=reason,
                pause_seconds=self._pause_seconds,
                first_notice=not already_paused,
            )
        return None

    def clear_provider(self, provider: str) -> None:
        """Restore a provider (e.g. after saving a new API key or updating its URL)."""
        prov = (provider or "").strip().lower()
        self._dropped.pop(prov, None)
        self._paused.pop(prov, None)

    def clear_all(self) -> None:
        """Reset all tracked provider health state."""
        self._dropped.clear()
        self._paused.clear()

    def unavailable_reason(self, provider: str) -> str | None:
        """Return the reason ``provider`` is currently dropped/paused, or None if healthy."""
        prov = (provider or "").strip().lower()
        if prov in self._dropped:
            return self._dropped[prov]
        paused = self._paused.get(prov)
        if paused is not None:
            resume_at, reason = paused
            if self._clock() < resume_at:
                return reason
            self._paused.pop(prov, None)
        return None

    def is_available(self, provider: str) -> bool:
        return self.unavailable_reason(provider) is None

    def snapshot_unavailable(self) -> dict[str, str]:
        """Return ``{provider: reason}`` for all currently dropped or paused providers."""
        out: dict[str, str] = {}
        for prov in list(self._dropped.keys()) + list(self._paused.keys()):
            reason = self.unavailable_reason(prov)
            if reason is not None:
                out[prov] = reason
        return out


GLOBAL_PROVIDER_HEALTH: ProviderHealthTracker = ProviderHealthTracker()


@dataclass(frozen=True)
class ModelPool:
    """Snapshot of currently available models grouped by provider + missing-provider reasons."""

    models_by_provider: dict[str, tuple[str, ...]]
    unavailable_providers: dict[str, str]
    preferred_default: str | None = None

    @property
    def all_models(self) -> list[str]:
        ordered: list[str] = []
        if self.preferred_default:
            for models in self.models_by_provider.values():
                if self.preferred_default in models:
                    ordered.append(self.preferred_default)
                    break
        for models in self.models_by_provider.values():
            for spec in models:
                if spec not in ordered:
                    ordered.append(spec)
        return ordered

    @property
    def is_empty(self) -> bool:
        return not self.models_by_provider

    def available_providers(self) -> list[str]:
        return list(self.models_by_provider.keys())

    def to_dict(self) -> dict[str, Any]:
        return {
            "models": self.all_models,
            "models_by_provider": {
                prov: list(specs) for prov, specs in self.models_by_provider.items()
            },
            "unavailable_providers": dict(self.unavailable_providers),
        }


def _call_local_detector(
    detector: Callable[..., list[str]], probe_timeout: float
) -> list[str]:
    """Call a local model detector while staying compatible with 0-arg test mocks like ``list``."""
    if probe_timeout == 1.5:
        return detector()
    try:
        return detector(timeout=probe_timeout)
    except TypeError:
        return detector()


def build_model_pool(
    default_model: str | None = None,
    *,
    ollama_models: list[str] | None = None,
    lmstudio_models: list[str] | None = None,
    health: ProviderHealthTracker | None = None,
    load_env: bool = True,
    probe_timeout: float = 1.5,
) -> ModelPool:
    """Build the live available model pool across cloud keys and local servers (M9 Step 1).

    - Loads ``.env`` / ``~/.maverick/.env`` first (when ``load_env=True``).
    - Adds ``default_model`` only when its provider is currently available.
    - Returns an empty pool (never ``DEFAULT_MODELS``) when no provider is available.
    - Probes Ollama and LM Studio and checks per-session/global provider health.
    """
    if load_env:
        load_harness_env()

    def _health_reason(prov: str) -> str | None:
        if health is not None:
            r = health.unavailable_reason(prov)
            if r is not None:
                return r
        return GLOBAL_PROVIDER_HEALTH.unavailable_reason(prov)

    models_by_provider: dict[str, list[str]] = {}
    unavailable: dict[str, str] = {}

    cloud_catalogs: tuple[tuple[str, str, tuple[str, ...]], ...] = (
        ("openai", "OPENAI_API_KEY", DEFAULT_OPENAI_MODELS),
        ("anthropic", "ANTHROPIC_API_KEY", DEFAULT_ANTHROPIC_MODELS),
        ("openrouter", "OPENROUTER_API_KEY", DEFAULT_OPENROUTER_MODELS),
    )
    for prov, env_var, specs in cloud_catalogs:
        key_val = (os.getenv(env_var) or "").strip()
        if not key_val:
            unavailable[prov] = f"no {env_var}"
            continue
        h_reason = _health_reason(prov)
        if h_reason is not None:
            unavailable[prov] = h_reason
            continue
        models_by_provider[prov] = list(specs)

    ollama_health = _health_reason("ollama")
    if ollama_health is not None:
        unavailable["ollama"] = ollama_health
    else:
        detected_ollama = (
            ollama_models
            if ollama_models is not None
            else _call_local_detector(detect_local_ollama_models, probe_timeout)
        )
        if detected_ollama:
            models_by_provider["ollama"] = [
                f"ollama:{name}" for name in detected_ollama
            ]
        else:
            unavailable["ollama"] = "Ollama not running"

    lms_health = _health_reason("lmstudio")
    if lms_health is not None:
        unavailable["lmstudio"] = lms_health
    else:
        detected_lms = (
            lmstudio_models
            if lmstudio_models is not None
            else _call_local_detector(detect_local_lmstudio_models, probe_timeout)
        )
        if detected_lms:
            models_by_provider["lmstudio"] = [
                f"lmstudio:{name}" for name in detected_lms
            ]
        else:
            unavailable["lmstudio"] = "LM Studio not running"

    preferred: str | None = None
    if default_model and ":" in default_model:
        try:
            def_prov, _ = parse_model_spec(default_model)
        except ValueError:
            def_prov = ""
        if def_prov and def_prov in models_by_provider:
            preferred = default_model
            if default_model not in models_by_provider[def_prov]:
                models_by_provider[def_prov].insert(0, default_model)

    return ModelPool(
        models_by_provider={
            prov: tuple(specs) for prov, specs in models_by_provider.items()
        },
        unavailable_providers=unavailable,
        preferred_default=preferred,
    )


def list_available_models(
    default_model: str | None = None,
    *,
    ollama_models: list[str] | None = None,
    lmstudio_models: list[str] | None = None,
    health: ProviderHealthTracker | None = None,
    load_env: bool = True,
) -> list[str]:
    """Return deduplicated model specs available right now (empty list if none)."""
    return build_model_pool(
        default_model=default_model,
        ollama_models=ollama_models,
        lmstudio_models=lmstudio_models,
        health=health,
        load_env=load_env,
    ).all_models


def _ollama_names_match(requested: str, candidate: str) -> bool:
    req = requested.strip().lower()
    cand = candidate.strip().lower()
    if req == cand:
        return True
    if ":" not in req and cand == f"{req}:latest":
        return True
    return bool(":" not in cand and req == f"{cand}:latest")


def check_ollama_model_ready(
    model_spec: str,
    base_url: str | None = None,
    *,
    timeout: float = 1.5,
) -> None:
    """For ollama:<model>, verify Ollama is reachable and the model is pulled; raise actionable RuntimeError."""
    if not model_spec.lower().startswith("ollama:"):
        return
    _, model_name = parse_model_spec(model_spec)
    raw = (
        (base_url or os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1"))
        .rstrip("/")
        .removesuffix("/v1")
    )
    tags_url = f"{raw}/api/tags"
    try:
        req = urllib.request.Request(tags_url, headers={"Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except Exception as e:
        raise RuntimeError(
            f"Ollama is not reachable at {raw}. Start Ollama (`ollama serve` or open the Ollama app) and retry."
        ) from e

    installed = [
        str(item.get("name", "")).strip()
        for item in (payload.get("models") or [])
        if isinstance(item, dict) and isinstance(item.get("name"), str)
    ]
    if not any(_ollama_names_match(model_name, name) for name in installed):
        raise RuntimeError(
            f"Ollama model '{model_name}' is not installed. Run `ollama pull {model_name}` and retry."
        )


_OLLAMA_UNRELIABLE_DEFAULT_CTX = 4096


def check_ollama_context_mismatch(
    model_spec: str,
    *,
    context_window: int | None = None,
    base_url: str | None = None,
    observed_prompt_tokens: int | None = None,
    estimated_prompt_tokens: int | None = None,
) -> str | None:
    """Return a 1-line warning if a loaded Ollama model's context_length is smaller than the assumed window.

    F129: Ollama dynamic-context builds (``--ctx-size 0``) often report ``context_length=4096``
    in ``/api/ps`` even when reading much larger prompts in full. For ``4096``, only warn when
    a real request confirms truncation (``estimated_prompt_tokens`` exceeds ``4096`` while Ollama
    reported ``observed_prompt_tokens <= 4096``). For any reported ``context_length``, never warn
    when ``observed_prompt_tokens`` already exceeds it.
    """
    if not model_spec.lower().startswith("ollama:"):
        return None
    _, model_name = parse_model_spec(model_spec)
    assumed = context_window_for_model(
        model_spec, context_window_override=context_window
    )
    for item in detect_ollama_running_models(base_url=base_url):
        name = str(item.get("name", ""))
        ctx_len = item.get("context_length")
        if (
            _ollama_names_match(model_name, name)
            and isinstance(ctx_len, int)
            and ctx_len > 0
            and ctx_len < assumed
        ):
            if observed_prompt_tokens is not None and observed_prompt_tokens > ctx_len:
                return None
            if ctx_len == _OLLAMA_UNRELIABLE_DEFAULT_CTX:
                is_truncated = (
                    observed_prompt_tokens is not None
                    and observed_prompt_tokens > 0
                    and observed_prompt_tokens <= ctx_len
                    and estimated_prompt_tokens is not None
                    and estimated_prompt_tokens > int(ctx_len * 1.15)
                )
                if not is_truncated:
                    return None
            return (
                f"Ollama loaded '{name}' with context_length={ctx_len:,}, "
                f"but Mel assumes {assumed:,}. "
                f"Set OLLAMA_CONTEXT_LENGTH={assumed} on the Ollama server and restart Ollama "
                f"(or pass --context-window {ctx_len})."
            )
    return None


def fetch_openrouter_context_windows(timeout: float = 2.0) -> int:
    """Fetch OpenRouter's public model catalog and register context lengths. Returns count."""
    try:
        req = urllib.request.Request(
            "https://openrouter.ai/api/v1/models",
            headers={"Accept": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except Exception:  # noqa: BLE001
        return 0
    count = 0
    for item in payload.get("data") or []:
        if not isinstance(item, dict):
            continue
        mid = item.get("id")
        ctx = item.get("context_length")
        if isinstance(mid, str) and isinstance(ctx, int) and ctx > 0:
            register_model_context_window(f"openrouter:{mid}", ctx)
            count += 1
    return count


def _ensure_openrouter_windows_loaded() -> None:
    global _openrouter_windows_loaded
    if not _openrouter_windows_loaded:
        _openrouter_windows_loaded = True
        fetch_openrouter_context_windows()


def parse_model_spec(model_spec: str) -> tuple[str, str]:
    """Split and validate a 'provider:model_name' string."""
    if ":" not in model_spec:
        raise ValueError(
            f"Invalid model '{model_spec}'. Expected format 'provider:model_name', "
            f"e.g. '{DEFAULT_MODEL}', '{DEFAULT_OPENROUTER_MODEL}', "
            "or 'ollama:qwen3.5:4b'."
        )
    provider_name, model_name = model_spec.split(":", 1)
    provider_name = provider_name.strip().lower()
    model_name = model_name.strip()
    if not provider_name or not model_name:
        raise ValueError(
            f"Invalid model '{model_spec}'. Both provider and model name are required."
        )
    return provider_name, model_name


def create_model(
    model_spec: str = DEFAULT_MODEL,
    *,
    cache_ttl: CacheTtl | str | None = None,
) -> Model:
    """Resolve a 'provider:model_name' string into a Pydantic AI Model."""
    load_harness_env()
    provider_name, model_name = parse_model_spec(model_spec)
    resolved_ttl: CacheTtl = normalize_cache_ttl(cache_ttl) or "5m"

    if provider_name == "anthropic":
        api_key = os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            raise RuntimeError(
                "Missing ANTHROPIC_API_KEY in .env or environment. "
                "Set ANTHROPIC_API_KEY, or pass --model openai:<model> or --model ollama:<model>."
            )
        from anthropic import AsyncAnthropic
        from pydantic_ai.models.anthropic import AnthropicModel
        from pydantic_ai.providers.anthropic import AnthropicProvider

        return AnthropicModel(
            model_name,
            provider=AnthropicProvider(
                anthropic_client=AsyncAnthropic(
                    api_key=api_key,
                    max_retries=PROVIDER_MAX_RETRIES,
                )
            ),
            settings=build_anthropic_cache_settings(resolved_ttl),
        )

    if provider_name == "openrouter":
        api_key = os.getenv("OPENROUTER_API_KEY")
        if not api_key:
            raise RuntimeError(
                "Missing OPENROUTER_API_KEY in .env or environment. "
                "Set OPENROUTER_API_KEY, or pass --model openai:<model> or --model ollama:<model>."
            )
        from pydantic_ai.models.openrouter import OpenRouterModel
        from pydantic_ai.providers.openrouter import OpenRouterProvider

        _ensure_openrouter_windows_loaded()
        return OpenRouterModel(
            model_name,
            provider=OpenRouterProvider(api_key=api_key, app_title="maverick-agent"),
        )

    if provider_name == "openai":
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError(
                "Missing OPENAI_API_KEY in .env or environment. "
                "Set OPENAI_API_KEY, or pass --model openrouter:<model> or --model ollama:<model>."
            )
        from openai import AsyncOpenAI
        from pydantic_ai.models.openai import OpenAIResponsesModel
        from pydantic_ai.providers.openai import OpenAIProvider

        return OpenAIResponsesModel(
            model_name,
            provider=OpenAIProvider(
                openai_client=AsyncOpenAI(
                    api_key=api_key,
                    max_retries=OPENAI_MAX_RETRIES,
                )
            ),
        )

    if provider_name == "ollama":
        from pydantic_ai.models.openai import OpenAIChatModel
        from pydantic_ai.providers.openai import OpenAIProvider

        base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
        return OpenAIChatModel(
            model_name,
            provider=OpenAIProvider(base_url=base_url, api_key="ollama"),
        )

    if provider_name == "lmstudio":
        from pydantic_ai.models.openai import OpenAIChatModel
        from pydantic_ai.providers.openai import OpenAIProvider

        base_url = os.getenv("LMSTUDIO_BASE_URL", "http://localhost:1234/v1")
        return OpenAIChatModel(
            model_name,
            provider=OpenAIProvider(base_url=base_url, api_key="lmstudio"),
        )

    supported = ", ".join(f"'{p}'" for p in SUPPORTED_PROVIDERS)
    raise ValueError(f"Unsupported provider '{provider_name}'. Supported: {supported}.")
