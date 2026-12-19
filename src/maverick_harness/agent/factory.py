import json
import os
import stat
import urllib.request
from pathlib import Path
from typing import Any

from anthropic import AsyncAnthropic
from dotenv import load_dotenv
from openai import AsyncOpenAI
from pydantic_ai.models import Model
from pydantic_ai.models.anthropic import AnthropicModel
from pydantic_ai.models.openai import OpenAIChatModel, OpenAIResponsesModel
from pydantic_ai.models.openrouter import OpenRouterModel
from pydantic_ai.providers.anthropic import AnthropicProvider
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.providers.openrouter import OpenRouterProvider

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
    return target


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
        with urllib.request.urlopen(req, timeout=timeout) as resp:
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
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except Exception:  # noqa: BLE001
        return []
    result: list[dict[str, Any]] = []
    for item in payload.get("models") or []:
        if isinstance(item, dict) and isinstance(item.get("name"), str):
            result.append(item)
    return result


def list_available_models(
    default_model: str | None = None,
    *,
    ollama_models: list[str] | None = None,
) -> list[str]:
    """Return deduplicated model specs available in the current environment."""
    ordered: list[str] = []

    def _add(spec: str) -> None:
        if spec and spec not in ordered:
            ordered.append(spec)

    if default_model:
        _add(default_model)

    if os.getenv("OPENAI_API_KEY"):
        for spec in DEFAULT_OPENAI_MODELS:
            _add(spec)

    if os.getenv("ANTHROPIC_API_KEY"):
        for spec in DEFAULT_ANTHROPIC_MODELS:
            _add(spec)

    if os.getenv("OPENROUTER_API_KEY"):
        for spec in DEFAULT_OPENROUTER_MODELS:
            _add(spec)

    detected = (
        ollama_models if ollama_models is not None else detect_local_ollama_models()
    )
    for name in detected:
        _add(f"ollama:{name}")

    if not ordered:
        for spec in DEFAULT_MODELS:
            _add(spec)

    return ordered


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


def check_ollama_context_mismatch(
    model_spec: str,
    *,
    context_window: int | None = None,
    base_url: str | None = None,
) -> str | None:
    """Return a 1-line warning if a loaded Ollama model's context_length is smaller than the assumed window."""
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
        base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
        return OpenAIChatModel(
            model_name,
            provider=OpenAIProvider(base_url=base_url, api_key="ollama"),
        )

    if provider_name == "lmstudio":
        base_url = os.getenv("LMSTUDIO_BASE_URL", "http://localhost:1234/v1")
        return OpenAIChatModel(
            model_name,
            provider=OpenAIProvider(base_url=base_url, api_key="lmstudio"),
        )

    supported = ", ".join(f"'{p}'" for p in SUPPORTED_PROVIDERS)
    raise ValueError(f"Unsupported provider '{provider_name}'. Supported: {supported}.")
