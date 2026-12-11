import json
import os
import urllib.request

from dotenv import load_dotenv
from openai import AsyncOpenAI
from pydantic_ai.models import Model
from pydantic_ai.models.openai import OpenAIChatModel, OpenAIResponsesModel
from pydantic_ai.models.openrouter import OpenRouterModel
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.providers.openrouter import OpenRouterProvider

from maverick_harness.context.compaction import register_model_context_window

DEFAULT_MODEL = "openai:gpt-6.1-terra"
DEFAULT_OPENROUTER_MODEL = "openrouter:anthropic/claude-sonnet-4"
OPENAI_MAX_RETRIES = 8
SUPPORTED_PROVIDERS = ("openai", "openrouter", "ollama", "lmstudio")

_openrouter_windows_loaded = False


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
            "e.g. 'openai:gpt-6.2-sol', 'openrouter:anthropic/claude-sonnet-4.5', "
            "or 'ollama:qwen3-coder'."
        )
    provider_name, model_name = model_spec.split(":", 1)
    provider_name = provider_name.strip().lower()
    model_name = model_name.strip()
    if not provider_name or not model_name:
        raise ValueError(
            f"Invalid model '{model_spec}'. Both provider and model name are required."
        )
    return provider_name, model_name


def create_model(model_spec: str = DEFAULT_MODEL) -> Model:
    """Resolve a 'provider:model_name' string into a Pydantic AI Model."""
    load_dotenv()
    provider_name, model_name = parse_model_spec(model_spec)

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
