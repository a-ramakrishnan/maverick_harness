from pydantic import BaseModel


class TurnStarted(BaseModel):
    """Emitted at the beginning of a turn so traces capture the original prompt."""

    prompt: str
    agent_name: str = "build"
    model_spec: str = ""


class ToolCallStarted(BaseModel):
    tool_name: str
    args: str


class ToolCallFinished(BaseModel):
    tool_name: str
    output_preview: str
    full_output: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    requests: int = 0


class AssistantReply(BaseModel):
    """Emitted with the agent's final response and usage metrics for the turn."""

    text: str
    model_spec: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    requests: int = 0


class ContextCompacted(BaseModel):
    """Emitted when message history is automatically compacted mid-run."""

    before_messages: int
    after_messages: int
    tokens_before: int
    tokens_after: int


class RunError(BaseModel):
    message: str
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    requests: int = 0


HarnessEvent = (
    TurnStarted
    | ToolCallStarted
    | ToolCallFinished
    | AssistantReply
    | ContextCompacted
    | RunError
)
