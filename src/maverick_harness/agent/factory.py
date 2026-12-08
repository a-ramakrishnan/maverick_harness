import os

from dotenv import load_dotenv
from openai import AsyncOpenAI
from pydantic_ai.models import Model
from pydantic_ai.models.openai import OpenAIResponsesModel
from pydantic_ai.models.openrouter import OpenRouterModel
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.providers.openrouter import OpenRouterProvider

# Default model to be used
DEFAULT_MODEL = "openai:gpt-6.1-terra"
OPENAI_MAX_RETRIES = 8


def create_model(model_spec: str = DEFAULT_MODEL) -> Model:
    """Resolve a 'provider:model_name' string into a Pydantic AI Model."""
    load_dotenv()
    if ":" not in model_spec:
        raise ValueError(
            f"Invalid model '{model_spec}'. Expected format 'provider:model_name', "
            "e.g. 'openai:gpt-6.1-terra' or 'openrouter:anthropic/claude-sonnet-4'."
        )
    provider_name, model_name = model_spec.split(":", 1)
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
    raise ValueError(
        f"Unsupported provider '{provider_name}'. Supported: 'openrouter', 'openai'."
    )
