from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

from maverick_harness.harness.cache import CacheBreakReason
from maverick_harness.tools.todo import TodoItem

PermissionOutcome = Literal[
    "allowed_auto",
    "approved_once",
    "approved_session",
    "rejected",
    "denied_rule",
    "denied_unattended",
]

PermissionDecider = Literal[
    "policy",
    "user",
    "user_terminal",
    "user_web",
    "user_zed",
    "unattended",
]


class TurnStarted(BaseModel):
    """Emitted at the beginning of a turn so traces capture the original prompt."""

    prompt: str
    agent_name: str = "build"
    model_spec: str = ""
    surface: str = ""
    session_id: str = ""
    workspace: str = ""
    cache_ttl: str = ""
    prefix_hash: str = ""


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
    cache_write_tokens: int = 0
    cache_write_1h_tokens: int = 0
    requests: int = 0
    metadata: dict[str, Any] | None = None
    output_ref: dict[str, Any] | None = None


class AssistantTextDelta(BaseModel):
    """A piece of the assistant's reply text, streamed as it is generated."""

    text: str
    request_index: int = 0
    snapshot: bool = False


class AssistantNote(BaseModel):
    """Saved intermediate assistant text emitted before tool steps or kept on Stop (M50 PR 1A)."""

    text: str
    request_index: int = 0
    partial: bool = False


class AssistantThinkingDelta(BaseModel):
    """A piece of the assistant's thinking text, streamed live (M50 PR 1B)."""

    text: str
    request_index: int = 0
    snapshot: bool = False


class AssistantThinking(BaseModel):
    """Saved per-request assistant thinking with duration (M50 PR 1B)."""

    text: str
    request_index: int = 0
    duration_ms: int = 0
    partial: bool = False


class LiveThinkingReset(BaseModel):
    """Ephemeral live signal to discard buffered thinking after model switch or error (M50 PR 1B)."""

    reason: Literal["model_switch", "error", "done"] = "model_switch"
    request_index: int = 0


class ToolOutputDelta(BaseModel):
    """A live chunk of stdout/stderr from a running `run_bash` tool call (M50 PR 1B)."""

    tool_call_id: str
    tool_name: str = "run_bash"
    stream: Literal["stdout", "stderr"] = "stdout"
    text: str
    snapshot: bool = False


TurnStageKind = Literal[
    "reading",
    "thinking",
    "preparing_next_step",
    "writing",
    "preparing_step",
    "running_step",
    "waiting",
]


class TurnStage(BaseModel):
    """Ephemeral live stage update emitted while a turn is working (M50 PR 1A)."""

    stage: TurnStageKind
    tool_name: str = ""
    request_index: int = 0


class LiveTextReset(BaseModel):
    """Ephemeral live signal to discard buffered text after model switch or failure (M50 PR 1A)."""

    reason: Literal["model_switch", "error", "note", "reply"] = "model_switch"
    request_index: int = 0


class AssistantReply(BaseModel):
    """Emitted with the agent's final response and usage metrics for the turn."""

    text: str
    model_spec: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    cache_write_1h_tokens: int = 0
    cache_ttl: str = ""
    requests: int = 0
    duration_ms: int = 0
    verify_status: str = ""
    cost_usd: float | None = None
    session_cost_usd: float | None = None
    session_tokens: int = 0
    awaiting_input: bool = False
    awaiting_input_kind: Literal["", "question", "plan_approval"] = ""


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
    note: str = ""


class PermissionDecision(BaseModel):
    """Audit record emitted for every tool call permission decision (M3)."""

    tool_name: str
    tool_call_id: str = ""
    args: dict[str, Any] = Field(default_factory=dict)
    risk_class: str = ""
    outcome: PermissionOutcome
    source: str = ""
    reason: str = ""
    decided_by: PermissionDecider = "policy"
    agent_name: str = ""
    decided_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())


class ProvenanceRecorded(BaseModel):
    """Audit record emitted whenever the agent writes or downloads a tracked file (M11)."""

    path: str
    display_path: str
    sha256: str
    origin: str
    tool_call_id: str = ""
    agent_name: str = ""
    size_bytes: int = 0


class RepeatedCall(BaseModel):
    """Emitted when Mel detects a repeated identical tool call (M4)."""

    tool_name: str
    args_preview: str = ""
    count: int
    action: Literal["noted", "stopped"]
    agent_name: str = ""


VerifyEventStatus = Literal[
    "passed",
    "failed",
    "skipped_no_changes",
    "skipped_missing_tool",
    "not_approved",
    "timeout",
]


class VerifyStarted(BaseModel):
    """Emitted when Mel starts running the project verify command (M5)."""

    command: str
    attempt: int = 1


class VerifyFinished(BaseModel):
    """Emitted when Mel finishes running (or skipping) the verify command (M5)."""

    command: str
    status: VerifyEventStatus
    exit_code: int | None = None
    duration_ms: int = 0
    output_preview: str = ""
    attempt: int = 1


class TodoUpdated(BaseModel):
    """Emitted whenever the agent or user updates the session todo list (M6)."""

    items: list[TodoItem] = Field(default_factory=list)
    source: Literal["model", "user"] = "model"
    step: int = 0
    tool_calls: int = 0
    verify_status: str = ""


class BudgetWarning(BaseModel):
    """Emitted at 80% of a budget limit, for unpriced models, or on telemetry fallback (M10)."""

    scope: Literal["turn", "session", "model", "telemetry"]
    dimension: Literal["cost", "tokens", "unpriced", "telemetry"]
    spent: float = 0.0
    limit: float = 0.0
    percent: float = 0.0
    message: str
    model_spec: str = ""


class ModelRequestStats(BaseModel):
    """Per-request prefix fingerprint and prompt-cache statistics (M18)."""

    request_index: int
    model_spec: str = ""
    agent_name: str = ""
    prefix_hash: str = ""
    prompt_hash: str = ""
    tools_hash: str = ""
    cache_ttl: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    cache_write_1h_tokens: int = 0
    cost_usd: float | None = None


class CacheBreak(BaseModel):
    """Emitted when prompt-cache reads drop unexpectedly or after a known invalidation (M18)."""

    reason: CacheBreakReason
    request_index: int = 0
    model_spec: str = ""
    agent_name: str = ""
    cache_ttl: str = ""
    prev_prefix_hash: str = ""
    prefix_hash: str = ""
    prev_cache_read_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    input_tokens: int = 0
    elapsed_seconds: float | None = None
    detail: str = ""


ModelSwitchReason = Literal["fallback", "return_to_main", "context_window"]


class ModelSwitch(BaseModel):
    """Emitted when Mel automatically switches models (M9 fallback, return, or context window)."""

    from_model: str
    to_model: str
    reason: ModelSwitchReason
    detail: str = ""
    error_kind: str = ""


class ProviderUnavailable(BaseModel):
    """Emitted when a provider is dropped (401/403) or paused (429/5xx) during a session (M9)."""

    provider: str
    reason: str
    action: Literal["dropped", "paused"]
    pause_seconds: float | None = None
    model_spec: str = ""


class QuestionAsked(BaseModel):
    """Emitted when the agent asks the user a question or submits a plan for approval (M39)."""

    request_id: str
    question: str
    options: list[str] = Field(default_factory=list)
    kind: Literal["question", "plan_approval"] = "question"
    plan: str = ""
    tool_call_id: str = ""
    agent_name: str = ""


class QuestionAnswered(BaseModel):
    """Emitted when a user or scripted handler replies to a question or plan prompt (M39)."""

    request_id: str
    kind: Literal["question", "plan_approval"] = "question"
    answer: str = ""
    selected_option: str | None = None
    plan_decision: Literal["approve", "approve_auto_edits", "reject"] | None = None
    answered_by: PermissionDecider = "user"
    cancelled: bool = False
    tool_call_id: str = ""
    agent_name: str = ""


class PlanModeChanged(BaseModel):
    """Emitted when plan mode is turned on or off (M39)."""

    active: bool
    source: Literal["model", "user", "plan_approved", "plan_rejected"] = "model"
    previous_permission_mode: str = ""
    permission_mode: str = ""
    plan_summary: str = ""
    agent_name: str = ""


class SleepStarted(BaseModel):
    """Emitted when the built-in ``sleep`` tool starts waiting (M39 Phase 4)."""

    seconds: float
    requested_seconds: float = 0.0
    reason: str = ""
    tool_call_id: str = ""
    agent_name: str = ""


class SleepFinished(BaseModel):
    """Emitted when the built-in ``sleep`` tool finishes or is cancelled (M39 Phase 4)."""

    seconds_slept: float
    cancelled: bool = False
    tool_call_id: str = ""
    agent_name: str = ""


class SteerQueued(BaseModel):
    """Emitted when a user steer message is accepted during a running turn (M45)."""

    steer_id: str
    text: str


class SteerDelivered(BaseModel):
    """Emitted when a pending steer message is delivered to the model (M45)."""

    steer_id: str
    text: str


class HelperProgress(BaseModel):
    """Short progress entry emitted while a delegated helper works (F133)."""

    helper_name: str
    tool_name: str = ""
    summary: str
    status: Literal["running", "done", "error", "stopped"] = "running"
    step: int = 0
    parent_tool_call_id: str = ""


class SteerReturned(BaseModel):
    """Emitted when an unconfirmed steer is returned to the user on stop/interrupt/error (M45)."""

    steer_id: str = ""
    text: str
    reason: str = ""


class RunError(BaseModel):
    message: str
    kind: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    cache_write_1h_tokens: int = 0
    cache_ttl: str = ""
    requests: int = 0
    duration_ms: int = 0
    cost_usd: float | None = None
    session_cost_usd: float | None = None
    session_tokens: int = 0


HarnessEvent = (
    TurnStarted
    | RulePinned
    | ToolCallStarted
    | ToolCallFinished
    | HelperProgress
    | PermissionDecision
    | ProvenanceRecorded
    | RepeatedCall
    | VerifyStarted
    | VerifyFinished
    | TodoUpdated
    | BudgetWarning
    | ModelRequestStats
    | CacheBreak
    | AssistantTextDelta
    | AssistantNote
    | AssistantThinkingDelta
    | AssistantThinking
    | LiveThinkingReset
    | ToolOutputDelta
    | TurnStage
    | LiveTextReset
    | AssistantReply
    | ContextCompacted
    | ModelSwitch
    | ProviderUnavailable
    | QuestionAsked
    | QuestionAnswered
    | PlanModeChanged
    | SleepStarted
    | SleepFinished
    | SteerQueued
    | SteerDelivered
    | SteerReturned
    | RunError
)
