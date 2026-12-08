import dataclasses

from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    ModelResponsePart,
    TextPart,
    ThinkingPart,
    ToolCallPart,
)


def provider_of(model_spec: str) -> str:
    """Return the provider prefix of a 'provider:model' spec (lowercase)."""
    if ":" not in model_spec:
        return ""
    return model_spec.split(":", 1)[0].strip().lower()


def sanitize_history_for_model_switch(
    messages: list[ModelMessage],
) -> tuple[list[ModelMessage], int]:
    """Strip provider-specific thinking/vendor metadata for safe model switching.

    Preserves all ModelRequest parts verbatim (including ToolReturnPart.outcome,
    retry, metadata, and timestamp), strips ThinkingPart blocks, and clears
    provider_name/provider_details/id/provider_response_id on responses.

    Returns (sanitized_messages, stripped_parts_count).
    """
    cleaned: list[ModelMessage] = []
    stripped_count = 0

    for msg in messages:
        if isinstance(msg, ModelRequest):
            if msg.parts:
                cleaned.append(ModelRequest(parts=list(msg.parts)))
        elif isinstance(msg, ModelResponse):
            resp_parts: list[ModelResponsePart] = []
            for part in msg.parts:
                if isinstance(part, ThinkingPart):
                    stripped_count += 1
                    continue
                if isinstance(part, (TextPart, ToolCallPart)):
                    resp_parts.append(
                        dataclasses.replace(
                            part,
                            id=None,
                            provider_name=None,
                            provider_details=None,
                        )
                    )
                else:
                    resp_parts.append(part)
            if resp_parts:
                cleaned.append(ModelResponse(parts=resp_parts))

    return cleaned, stripped_count
