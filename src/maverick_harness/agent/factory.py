import os

from dotenv import load_dotenv
from openai import AsyncOpenAI
from pydantic_ai.models import Model
from pydantic_ai.models.openai import OpenAIChatModel, OpenAIResponsesModel
from pydantic_ai.models.openrouter import OpenRouterModel
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.providers.openrouter import OpenRouterProvider

DEFAULT_MODEL = "openai:gpt-6.1-terra"
OPENAI_MAX_RETRIES = 8
SUPPORTED_PROVIDERS = ("openai", "openrouter", "ollama", "lmstudio")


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
            raise RuntimeError("Missing OPENROUTER_API_KEY in .env or environment.")
        return OpenRouterModel(
            model_name,
            provider=OpenRouterProvider(api_key=api_key, app_title="maverick-agent"),
        )

    if provider_name == "openai":
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("Missing OPENAI_API_KEY in .env or environment.")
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
