"""Provider-agnostic conversation transcript types (standard library only)."""

from dataclasses import dataclass, field
from typing import Any, Literal


@dataclass
class TextItem:
    """Plain text content (user prompt inside a request, or assistant text inside a response)."""

    content: str
    id: str | None = None
    provider_name: str | None = None
    provider_details: dict[str, Any] | None = None
    raw: Any = None


@dataclass
class ThinkingItem:
    """Reasoning / thinking block tagged with its originating provider."""

    content: str
    id: str | None = None
    signature: str | None = None
    provider_name: str | None = None
    provider_details: dict[str, Any] | None = None
    raw: Any = None


@dataclass
class ToolCallItem:
    """A tool invocation emitted by the model."""

    tool_name: str
    args: Any
    tool_call_id: str
    id: str | None = None
    provider_name: str | None = None
    provider_details: dict[str, Any] | None = None
    raw: Any = None


@dataclass
class ToolResultItem:
    """A tool execution result returned to the model."""

    tool_name: str
    content: Any
    tool_call_id: str
    outcome: str | None = None
    retry: Any = None
    metadata: Any = None
    raw: Any = None


@dataclass
class OpaqueItem:
    """Fallback wrapper preserving SDK-specific parts (e.g. RetryPromptPart) losslessly."""

    raw: Any


TranscriptPart = TextItem | ThinkingItem | ToolCallItem | ToolResultItem | OpaqueItem


@dataclass
class TranscriptMessage:
    """One turn message in the provider-agnostic transcript."""

    role: Literal["request", "response"]
    parts: list[TranscriptPart] = field(default_factory=list)
    raw: Any = None
