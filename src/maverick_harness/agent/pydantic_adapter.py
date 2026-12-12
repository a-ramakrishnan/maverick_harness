"""Adapter converting between pydantic-ai ModelMessage and Mel's stdlib TranscriptMessage."""

import dataclasses
from typing import Any, Literal, cast

from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelRequestPart,
    ModelResponse,
    ModelResponsePart,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)

from maverick_harness.context.transcript import (
    OpaqueItem,
    TextItem,
    ThinkingItem,
    ToolCallItem,
    ToolResultItem,
    TranscriptMessage,
    TranscriptPart,
)


def _part_from_pydantic(part: Any) -> TranscriptPart:
    if isinstance(part, UserPromptPart):
        return TextItem(content=str(part.content), raw=part)
    if isinstance(part, TextPart):
        return TextItem(
            content=part.content,
            id=part.id,
            provider_name=part.provider_name,
            provider_details=part.provider_details,
            raw=part,
        )
    if isinstance(part, ThinkingPart):
        return ThinkingItem(
            content=part.content,
            id=part.id,
            signature=part.signature,
            provider_name=part.provider_name,
            provider_details=part.provider_details,
            raw=part,
        )
    if isinstance(part, ToolCallPart):
        return ToolCallItem(
            tool_name=part.tool_name,
            args=part.args,
            tool_call_id=part.tool_call_id,
            id=part.id,
            provider_name=part.provider_name,
            provider_details=part.provider_details,
            raw=part,
        )
    if isinstance(part, ToolReturnPart):
        return ToolResultItem(
            tool_name=part.tool_name,
            content=part.content,
            tool_call_id=part.tool_call_id,
            outcome=part.outcome,
            retry=part.retry,
            metadata=part.metadata,
            raw=part,
        )
    return OpaqueItem(raw=part)


_ToolOutcome = Literal["success", "failed", "denied", "interrupted", "retried"]
_VALID_TOOL_OUTCOMES: frozenset[str] = frozenset(
    {"success", "failed", "denied", "interrupted", "retried"}
)


def _normalize_tool_outcome(outcome: str | None) -> _ToolOutcome:
    if outcome in _VALID_TOOL_OUTCOMES:
        return cast(_ToolOutcome, outcome)
    return "success"


def _request_part_to_pydantic(part: TranscriptPart) -> ModelRequestPart:
    if isinstance(part, TextItem):
        if isinstance(part.raw, UserPromptPart):
            if str(part.raw.content) == part.content:
                return part.raw
            return dataclasses.replace(part.raw, content=part.content)
        return UserPromptPart(content=part.content)
    if isinstance(part, ToolResultItem):
        outcome = _normalize_tool_outcome(part.outcome)
        if isinstance(part.raw, ToolReturnPart):
            return dataclasses.replace(
                part.raw,
                tool_name=part.tool_name,
                content=part.content,
                tool_call_id=part.tool_call_id,
                outcome=outcome,
                retry=part.retry,
                metadata=part.metadata,
            )
        return ToolReturnPart(
            tool_name=part.tool_name,
            content=part.content,
            tool_call_id=part.tool_call_id,
            outcome=outcome,
            retry=part.retry,
            metadata=part.metadata,
        )
    if isinstance(part, OpaqueItem):
        return part.raw
    raise TypeError(f"Unsupported request part type: {type(part).__name__}")


def _response_part_to_pydantic(part: TranscriptPart) -> ModelResponsePart:
    if isinstance(part, TextItem):
        if isinstance(part.raw, TextPart):
            return dataclasses.replace(
                part.raw,
                content=part.content,
                id=part.id,
                provider_name=part.provider_name,
                provider_details=part.provider_details,
            )
        return TextPart(
            content=part.content,
            id=part.id,
            provider_name=part.provider_name,
            provider_details=part.provider_details,
        )
    if isinstance(part, ThinkingItem):
        if isinstance(part.raw, ThinkingPart):
            return dataclasses.replace(
                part.raw,
                content=part.content,
                id=part.id,
                signature=part.signature,
                provider_name=part.provider_name,
                provider_details=part.provider_details,
            )
        return ThinkingPart(
            content=part.content,
            id=part.id,
            signature=part.signature,
            provider_name=part.provider_name,
            provider_details=part.provider_details,
        )
    if isinstance(part, ToolCallItem):
        if isinstance(part.raw, ToolCallPart):
            return dataclasses.replace(
                part.raw,
                tool_name=part.tool_name,
                args=part.args,
                tool_call_id=part.tool_call_id,
                id=part.id,
                provider_name=part.provider_name,
                provider_details=part.provider_details,
            )
        return ToolCallPart(
            tool_name=part.tool_name,
            args=part.args,
            tool_call_id=part.tool_call_id,
            id=part.id,
            provider_name=part.provider_name,
            provider_details=part.provider_details,
        )
    if isinstance(part, OpaqueItem):
        return part.raw
    raise TypeError(f"Unsupported response part type: {type(part).__name__}")


def from_pydantic_messages(messages: list[ModelMessage]) -> list[TranscriptMessage]:
    """Convert pydantic-ai ModelMessage list into provider-agnostic TranscriptMessages."""
    transcript: list[TranscriptMessage] = []
    for msg in messages:
        if isinstance(msg, ModelRequest):
            transcript.append(
                TranscriptMessage(
                    role="request",
                    parts=[_part_from_pydantic(p) for p in msg.parts],
                    raw=msg,
                )
            )
        elif isinstance(msg, ModelResponse):
            transcript.append(
                TranscriptMessage(
                    role="response",
                    parts=[_part_from_pydantic(p) for p in msg.parts],
                    raw=msg,
                )
            )
    return transcript


def to_pydantic_messages(transcript: list[TranscriptMessage]) -> list[ModelMessage]:
    """Convert provider-agnostic TranscriptMessages back into pydantic-ai ModelMessages."""
    messages: list[ModelMessage] = []
    for msg in transcript:
        if msg.role == "request":
            req_parts = [_request_part_to_pydantic(p) for p in msg.parts]
            if isinstance(msg.raw, ModelRequest):
                messages.append(dataclasses.replace(msg.raw, parts=req_parts))
            else:
                messages.append(ModelRequest(parts=req_parts))
        elif msg.role == "response":
            resp_parts = [_response_part_to_pydantic(p) for p in msg.parts]
            if isinstance(msg.raw, ModelResponse):
                messages.append(dataclasses.replace(msg.raw, parts=resp_parts))
            else:
                messages.append(ModelResponse(parts=resp_parts))
    return messages
