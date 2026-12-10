import dataclasses

from maverick_harness.context.transcript import (
    TextItem,
    ThinkingItem,
    ToolCallItem,
    TranscriptMessage,
    TranscriptPart,
)


def provider_of(model_spec: str) -> str:
    """Return the provider prefix of a 'provider:model' spec (lowercase)."""
    if ":" not in model_spec:
        return ""
    return model_spec.split(":", 1)[0].strip().lower()


def sanitize_history_for_model_switch(
    messages: list[TranscriptMessage],
) -> tuple[list[TranscriptMessage], int]:
    """Strip provider-specific thinking/vendor metadata for safe model switching.

    Preserves all request parts verbatim (including tool return outcomes, retries,
    and metadata), strips ThinkingItem blocks, and clears provider_name /
    provider_details / id on response parts and response envelopes.

    Returns (sanitized_messages, stripped_parts_count).
    """
    cleaned: list[TranscriptMessage] = []
    stripped_count = 0

    for msg in messages:
        if msg.role == "request":
            if msg.parts:
                cleaned.append(TranscriptMessage(role="request", parts=list(msg.parts)))
        elif msg.role == "response":
            resp_parts: list[TranscriptPart] = []
            for part in msg.parts:
                if isinstance(part, ThinkingItem):
                    stripped_count += 1
                    continue
                if isinstance(part, (TextItem, ToolCallItem)):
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
                cleaned.append(TranscriptMessage(role="response", parts=resp_parts))

    return cleaned, stripped_count
