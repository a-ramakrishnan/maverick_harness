from typing import Any

from pydantic import BaseModel, Field


class TurnStarted(BaseModel):
    """Emitted at the beginning of a turn so traces capture the original prompt."""

    prompt: str
    agent_name: str = "build"
    model_spec: str = ""


class RulePinned(BaseModel):
    """Emitted when the user pins one or more '!PIN ->' rules."""

    rules: list[str]
    dropped: list[str] = []


class ToolCallStarted(BaseModel):
    tool_name: str
    args: str
    tool_call_id: str = ""


class ToolCallFinished(BaseModel):
    tool_name: str
    output_preview: str
    full_output: str | None = None
    tool_call_id: str = ""
    is_error: bool = False
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    requests: int = 0
    metadata: dict[str, Any] | None = None


class AssistantTextDelta(BaseModel):
    """A piece of the assistant's reply text, streamed as it is generated."""

    text: str


class AssistantReply(BaseModel):
    """Emitted with the agent's final response and usage metrics for the turn."""

    text: str
    model_spec: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    requests: int = 0
    duration_ms: int = 0


class ContextCompacted(BaseModel):
    """Emitted when message history is automatically compacted mid-run."""

    before_messages: int
    after_messages: int
    tokens_before: int
    tokens_after: int
    stages: list[dict[str, Any]] = Field(default_factory=list)
    decision_tokens: int = 0
    decision_source: str = "estimate"
    estimated_tokens: int = 0
    summary_sha256: str = ""
    summary_chars: int = 0
    summary_text: str = ""
    agent_name: str = ""
    still_over_budget: bool = False


class RunError(BaseModel):
    message: str
    kind: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    requests: int = 0
    duration_ms: int = 0


HarnessEvent = (
    TurnStarted
    | RulePinned
    | ToolCallStarted
    | ToolCallFinished
    | AssistantTextDelta
    | AssistantReply
    | ContextCompacted
    | RunError
)
