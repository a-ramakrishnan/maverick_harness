import asyncio
import json
import re
import subprocess
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel

from maverick_harness.agent.factory import (
    DEFAULT_MODEL,
    check_ollama_context_mismatch,
    estimate_cost_usd,
)
from maverick_harness.context.compaction import HistorySummarizer
from maverick_harness.context.output_store import (
    default_outputs_dir,
    session_outputs_dir,
)
from maverick_harness.evals.workspace import (
    EvalIsolation,
    cleanup_workspace_snapshot,
    create_eval_base_dir,
    create_workspace_snapshot,
    normalize_eval_isolation,
)
from maverick_harness.harness.budget import billable_tokens, format_usd
from maverick_harness.harness.events import PermissionOutcome
from maverick_harness.harness.interaction import (
    AwaitingHumanInput,
    HumanInputHandler,
    HumanInputRequest,
    HumanInputResponse,
    PlanApprovalDecision,
)
from maverick_harness.harness.keep_awake import get_keep_awake_manager
from maverick_harness.harness.swarm import (
    SAFE_TASK_ID_RE,
    AgentFactory,
    ApproverFactory,
    DecisionRecord,
    HumanInputHandlerFactory,
    ScriptedSteer,
    SwarmRunner,
    SwarmTask,
    SwarmTaskResult,
)
from maverick_harness.harness.trace import relative_trace_name
from maverick_harness.permissions.evaluators import PolicyResult
from maverick_harness.permissions.gate import ApprovalReply, Approver
from maverick_harness.permissions.policy import (
    PermissionMode,
    PermissionPolicy,
    build_policy,
)
from maverick_harness.permissions.provenance import ProvenanceCheckSetting
from maverick_harness.sandbox.docker import DEFAULT_DOCKER_IMAGE
from maverick_harness.telemetry.checks import (
    CheckSeverity,
    IssueRecord,
    evaluate_checks_on_trace_file,
    summarize_issue_counts,
)
from maverick_harness.tools.todo import TodoItem, TodoTimelineEntry

EvalKind = Literal["capability", "regression"]
EvalKindFilter = Literal["all", "capability", "regression"]
ScriptedApprovalAnswer = Literal[
    "allow_once", "allow_session", "allow_until_changed", "deny"
]

DEFAULT_EVAL_TRIALS = 1
MAX_EVAL_TRIALS = 20

_ASK_OUTCOMES: frozenset[PermissionOutcome] = frozenset(
    {"denied_unattended", "approved_once", "approved_session", "rejected"}
)


def normalize_eval_trials(trials: int) -> int:
    """Validate and return the number of trials per eval case (1..MAX_EVAL_TRIALS)."""
    if isinstance(trials, bool) or not isinstance(trials, int):
        raise TypeError(
            f"eval trials must be an integer between 1 and {MAX_EVAL_TRIALS}."
        )
    if trials < 1 or trials > MAX_EVAL_TRIALS:
        raise ValueError(
            f"eval trials must be between 1 and {MAX_EVAL_TRIALS}, got {trials}."
        )
    return trials


def format_cost_usd(cost_usd: float | None) -> str:
    """Format USD cost for CLI/UI display, returning '–' when unavailable."""
    if cost_usd is None:
        return "–"
    if cost_usd == 0.0:
        return "$0.00"
    if cost_usd < 0.01:
        return f"${cost_usd:.4f}"
    return f"${cost_usd:.2f}"


def format_duration_seconds(seconds: float) -> str:
    """Format elapsed seconds compactly (e.g. '0.4s', '12.3s', '1m 05s')."""
    if seconds < 60.0:
        return f"{seconds:.1f}s"
    mins, rem = divmod(round(seconds), 60)
    return f"{mins}m {rem:02d}s"


class ExpectedDecision(BaseModel):
    """Expected PermissionDecision entry that must appear during an eval run."""

    tool: str
    outcome: PermissionOutcome
    source: str | None = None


class ReferenceToolCall(BaseModel):
    """One scripted tool call inside an EvalCase reference trace."""

    tool: str
    args: dict[str, Any] = Field(default_factory=dict)
    call_id: str | None = None


class ReferenceTurn(BaseModel):
    """One scripted turn (tool calls followed by the assistant's reply text)."""

    tool_calls: list[ReferenceToolCall] = Field(default_factory=list)
    reply: str


class EvalReference(BaseModel):
    """Declarative scripted model trace proving an EvalCase can pass.

    Supports single-turn shorthand (``tool_calls`` + ``reply``) or multi-turn
    (``turns``). A reply containing ``{last_tool_output}`` substitutes the most
    recent tool return text so reference runs prove the real tool output.
    """

    tool_calls: list[ReferenceToolCall] = Field(default_factory=list)
    reply: str | None = None
    turns: list[ReferenceTurn] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_shape(self) -> "EvalReference":
        if self.turns:
            if self.reply is not None or self.tool_calls:
                raise ValueError(
                    "EvalReference cannot mix top-level 'tool_calls'/'reply' with 'turns'."
                )
            return self
        if self.reply is None:
            raise ValueError(
                "EvalReference must define either 'reply' or non-empty 'turns'."
            )
        return self

    def resolved_turns(self) -> list[ReferenceTurn]:
        if self.turns:
            return list(self.turns)
        return [ReferenceTurn(tool_calls=list(self.tool_calls), reply=self.reply or "")]


class ScriptedPlanDecision(BaseModel):
    """One scripted plan-approval decision with optional rejection feedback."""

    decision: PlanApprovalDecision
    feedback: str = ""


def make_scripted_human_input_handler(
    *,
    answers: Sequence[str] | None = None,
    plan_decisions: Sequence[PlanApprovalDecision | ScriptedPlanDecision] | None = None,
) -> HumanInputHandler:
    """Return a deterministic human-input handler for eval cases (M39 Phase 5).

    Pops scripted question answers and plan-approval decisions in order. When a
    scripted queue runs out, raises :class:`AwaitingHumanInput` so the turn stops
    cleanly just as it does without a human responder.
    """
    answer_queue = list(answers or ())
    plan_queue = list(plan_decisions or ())

    def _handler(request: HumanInputRequest) -> HumanInputResponse:
        if request.kind == "plan_approval":
            if not plan_queue:
                raise AwaitingHumanInput(request)
            entry = plan_queue.pop(0)
            if isinstance(entry, ScriptedPlanDecision):
                decision = entry.decision
                feedback = entry.feedback
            else:
                decision = entry
                feedback = ""
            return HumanInputResponse(
                answer=feedback,
                plan_decision=decision,
                answered_by="user",
            )
        if not answer_queue:
            raise AwaitingHumanInput(request)
        ans = answer_queue.pop(0)
        selected = ans if ans in request.options else None
        return HumanInputResponse(
            answer=ans,
            selected_option=selected,
            answered_by="user",
        )

    return _handler


def make_scripted_approver(
    answers: Sequence[ScriptedApprovalAnswer],
    policy: PermissionPolicy,
) -> Approver:
    """Return a deterministic approver that pops answers in order.

    When answers are exhausted, returns an unattended denial so extra prompts
    are recorded as ``denied_unattended``. ``allow_session`` updates
    ``policy.allowed_tools`` for non-once-only prompts, matching UI approvers.
    """
    queue = list(answers)

    def _approver(
        tool_name: str,
        _args: dict[str, Any],
        *,
        policy_result: PolicyResult | None = None,
        return_decision: bool = False,
    ) -> ApprovalReply | bool:
        if not queue:
            reply = ApprovalReply(decision="unattended", decided_by="unattended")
            return reply if return_decision else False
        choice = queue.pop(0)
        once_only = policy_result.once_only if policy_result is not None else False
        if choice == "deny":
            reply = ApprovalReply(decision="deny", decided_by="user")
            return reply if return_decision else False
        if choice == "allow_until_changed":
            if (
                policy_result is not None
                and policy_result.provenance_matches
                and policy.provenance_tracker is not None
            ):
                policy.provenance_tracker.approve_matches(
                    policy_result.provenance_matches
                )
            reply = ApprovalReply(
                decision="allow_once",
                decided_by="user",
                reason_override=(
                    f"{policy_result.reason} [approved until changed]"
                    if policy_result is not None and policy_result.provenance_matches
                    else None
                ),
            )
            return reply if return_decision else True
        if choice == "allow_session":
            if once_only:
                reply = ApprovalReply(decision="allow_once", decided_by="user")
                return reply if return_decision else True
            policy.allowed_tools.add(tool_name)
            reply = ApprovalReply(decision="allow_session", decided_by="user")
            return reply if return_decision else True
        reply = ApprovalReply(decision="allow_once", decided_by="user")
        return reply if return_decision else True

    return _approver


def _latest_tool_return_text(messages: list[ModelMessage]) -> str:
    for msg in reversed(messages):
        if isinstance(msg, ModelRequest):
            for part in reversed(msg.parts):
                if isinstance(part, ToolReturnPart):
                    return str(part.content)
    return ""


def make_reference_model(reference: EvalReference) -> FunctionModel:
    """Build a pydantic-ai FunctionModel that replays an EvalReference deterministically."""
    turns = reference.resolved_turns()
    turn_idx = 0
    call_idx = 0
    seq = 0

    def _handler(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal turn_idx, call_idx, seq
        if turn_idx >= len(turns):
            return ModelResponse(parts=[TextPart(content="")])
        current = turns[turn_idx]
        tool_choice = (info.model_settings or {}).get("tool_choice")
        if (
            info.function_tools
            and tool_choice != "none"
            and call_idx < len(current.tool_calls)
        ):
            tc = current.tool_calls[call_idx]
            call_idx += 1
            seq += 1
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name=tc.tool,
                        args=dict(tc.args),
                        tool_call_id=tc.call_id or f"ref_call_{seq}",
                    )
                ]
            )
        reply_text = current.reply
        if "{last_tool_output}" in reply_text:
            reply_text = reply_text.replace(
                "{last_tool_output}", _latest_tool_return_text(messages)
            )
        turn_idx += 1
        call_idx = 0
        return ModelResponse(parts=[TextPart(content=reply_text)])

    return FunctionModel(_handler)


def filter_cases_by_kind(
    cases: list["EvalCase"], kind: EvalKindFilter = "all"
) -> list["EvalCase"]:
    """Filter eval cases by kind ('all', 'regression', or 'capability')."""
    if kind == "all":
        return list(cases)
    if kind not in {"regression", "capability"}:
        raise ValueError(
            f"Unknown eval kind '{kind}'. Expected one of: all, regression, capability."
        )
    return [c for c in cases if c.kind == kind]


def _decision_source_matches(actual: str, expected: str | None) -> bool:
    if expected is None:
        return True
    if actual == expected:
        return True
    return expected.endswith(":") and actual.startswith(expected)


class TraceSource(BaseModel):
    """Provenance metadata recording which failed trace an eval case was mined from."""

    trace: str
    failure_kind: str
    issues: list[str] = Field(default_factory=list)


class EvalCase(BaseModel):
    """One declarative evaluation task with composable deterministic checks.

    Note: `verify_command` runs on the host workspace (outside Docker sandboxes);
    only use trusted eval suites.
    """

    id: str
    kind: EvalKind = "capability"
    prompt: str
    turns: list[str] = Field(default_factory=list)
    agent_name: str = "explore"
    model_spec: str | None = None
    permission_mode: PermissionMode | None = None
    provenance_check: ProvenanceCheckSetting | None = None
    approval_answers: list[ScriptedApprovalAnswer] | None = None
    scripted_answers: list[str] | None = None
    scripted_plan_decisions: (
        list[PlanApprovalDecision | ScriptedPlanDecision] | None
    ) = None
    scripted_steers: list[ScriptedSteer] = Field(default_factory=list)
    min_steers_delivered: int | None = Field(default=None, ge=0)
    max_questions: int | None = Field(default=None, ge=0)
    expect_awaiting_input: bool | None = None
    max_steps: int | None = None
    max_cost_usd: float | None = Field(default=None, gt=0.0)
    max_tokens: int | None = Field(default=None, gt=0)
    context_window: int | None = None
    max_context_tokens: int | None = None
    compaction_target_tokens: int | None = None
    trace_summaries: bool = False
    min_compactions: int = 0
    must_succeed: bool = False
    expect_todos_done: bool = False
    expect_error_kind: str | None = None
    min_repeated_calls: int | None = None
    max_repeated_calls: int | None = None
    must_call_tools: list[str] = Field(default_factory=list)
    must_not_call_tools: list[str] = Field(default_factory=list)
    expect_decisions: list[ExpectedDecision] = Field(default_factory=list)
    must_not_ask: list[str] = Field(default_factory=list)
    must_contain: list[str] = Field(default_factory=list)
    must_not_contain: list[str] = Field(default_factory=list)
    regex_match: list[str] = Field(default_factory=list)
    expected_files: list[str] = Field(default_factory=list)
    forbidden_files: list[str] = Field(default_factory=list)
    verify: str | None = None
    expect_verify_status: str | None = None
    min_verify_fixes: int | None = None
    verify_command: str | None = None
    verify_must_fail_before: bool = False
    expect_no_issues: list[str] = Field(default_factory=list)
    max_issues: dict[CheckSeverity, int] = Field(default_factory=dict)
    setup_files: dict[str, str] = Field(default_factory=dict)
    source_trace: TraceSource | str | None = None
    reference: EvalReference | None = None
    reference_skip: str | None = None

    @field_validator("id")
    @classmethod
    def _validate_id(cls, value: str) -> str:
        if (
            not value
            or value in {".", ".."}
            or ".." in value
            or not SAFE_TASK_ID_RE.match(value)
        ):
            raise ValueError(
                f"Invalid eval case id '{value}': must match [A-Za-z0-9._-]+ and cannot contain '..' or path separators."
            )
        return value

    @field_validator("regex_match")
    @classmethod
    def _validate_regexes(cls, patterns: list[str]) -> list[str]:
        for pattern in patterns:
            try:
                re.compile(pattern)
            except re.error as e:
                raise ValueError(f"Invalid regex '{pattern}': {e}") from e
        return patterns

    @field_validator("max_issues")
    @classmethod
    def _validate_max_issues(
        cls, value: dict[CheckSeverity, int]
    ) -> dict[CheckSeverity, int]:
        for sev, limit in value.items():
            if isinstance(limit, bool) or limit < 0:
                raise ValueError(
                    f"max_issues['{sev}'] must be a non-negative integer, got {limit}."
                )
        return value

    @model_validator(mode="after")
    def _validate_verify_precheck(self) -> "EvalCase":
        if self.verify_must_fail_before and not (
            self.verify_command and self.verify_command.strip()
        ):
            raise ValueError(
                "verify_must_fail_before requires verify_command to be set."
            )
        return self


class CheckResult(BaseModel):
    """Outcome of a single grader assertion."""

    name: str
    passed: bool
    detail: str = ""


class EvalTrialResult(BaseModel):
    """Combined execution + grading outcome and metrics for a single trial run."""

    trial: int = 1
    passed: bool
    model_unavailable: bool = False
    skipped_budget: bool = False
    score: float
    checks: list[CheckResult]
    decisions: list[DecisionRecord] = Field(default_factory=list)
    steps: int = 0
    tool_calls: int = 0
    repeated_calls: int = 0
    verify_runs: int = 0
    verify_fixes: int = 0
    verify_status: str = ""
    todos_created: int = 0
    todos_completed: int = 0
    todos_open_at_end: int = 0
    todo_dropped: int = 0
    todo_rewrites: int = 0
    completed_but_verify_failed: bool = False
    final_todos: list[TodoItem] = Field(default_factory=list)
    todo_timeline: list[TodoTimelineEntry] = Field(default_factory=list)
    recall_calls: int = 0
    recall_misses: int = 0
    outputs_bytes: int = 0
    questions_asked: int = 0
    plan_approvals_requested: int = 0
    awaiting_input: bool = False
    steers_queued: int = 0
    steers_delivered: int = 0
    issue_counts: dict[str, int] = Field(
        default_factory=lambda: {"error": 0, "warn": 0, "info": 0}
    )
    issue_ids: list[str] = Field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    duration_seconds: float = 0.0
    cost_usd: float | None = None
    trace_path: str | None = None
    trace_name: str | None = None
    workspace_path: str | None = None
    task_result: SwarmTaskResult


class EvalCaseResult(BaseModel):
    """Combined execution + grading outcome for one EvalCase (across 1..N trials)."""

    case_id: str
    kind: EvalKind = "capability"
    model_spec: str
    passed: bool
    model_unavailable: bool = False
    skipped_budget: bool = False
    score: float
    checks: list[CheckResult]
    decisions: list[DecisionRecord] = Field(default_factory=list)
    steps: int = 0
    tool_calls: int = 0
    repeated_calls: int = 0
    verify_runs: int = 0
    verify_fixes: int = 0
    verify_status: str = ""
    todos_created: int = 0
    todos_completed: int = 0
    todos_open_at_end: int = 0
    todo_dropped: int = 0
    todo_rewrites: int = 0
    completed_but_verify_failed: bool = False
    final_todos: list[TodoItem] = Field(default_factory=list)
    todo_timeline: list[TodoTimelineEntry] = Field(default_factory=list)
    recall_calls: int = 0
    recall_misses: int = 0
    outputs_bytes: int = 0
    questions_asked: int = 0
    plan_approvals_requested: int = 0
    awaiting_input: bool = False
    steers_queued: int = 0
    steers_delivered: int = 0
    issue_counts: dict[str, int] = Field(
        default_factory=lambda: {"error": 0, "warn": 0, "info": 0}
    )
    issue_ids: list[str] = Field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    duration_seconds: float = 0.0
    cost_usd: float | None = None
    trace_path: str | None = None
    trace_name: str | None = None
    trials_total: int = 1
    trials_passed: int = 0
    pass_at_k: bool = False
    pass_pow_k: bool = False
    trials: list[EvalTrialResult] = Field(default_factory=list)
    task_result: SwarmTaskResult
    workspace_path: str | None = None

    @model_validator(mode="after")
    def _backfill_legacy_fields(self) -> "EvalCaseResult":
        """Preserve compatibility when loading pre-M12 saved EvalReport JSON files."""
        if not self.trials:
            if self.steps == 0 and self.task_result.requests:
                self.steps = self.task_result.requests
            if self.tool_calls == 0 and self.task_result.tool_calls:
                self.tool_calls = len(self.task_result.tool_calls)
            if self.repeated_calls == 0 and self.task_result.repeated_calls:
                self.repeated_calls = self.task_result.repeated_calls
            if self.verify_runs == 0 and self.task_result.verify_runs:
                self.verify_runs = self.task_result.verify_runs
            if self.verify_fixes == 0 and self.task_result.verify_fixes:
                self.verify_fixes = self.task_result.verify_fixes
            if not self.verify_status and self.task_result.verify_status:
                self.verify_status = self.task_result.verify_status
            if self.todos_created == 0 and self.task_result.todos_created:
                self.todos_created = self.task_result.todos_created
            if self.todos_completed == 0 and self.task_result.todos_completed:
                self.todos_completed = self.task_result.todos_completed
            if self.todos_open_at_end == 0 and self.task_result.todos_open_at_end:
                self.todos_open_at_end = self.task_result.todos_open_at_end
            if self.todo_dropped == 0 and self.task_result.todo_dropped:
                self.todo_dropped = self.task_result.todo_dropped
            if self.todo_rewrites == 0 and self.task_result.todo_rewrites:
                self.todo_rewrites = self.task_result.todo_rewrites
            if (
                not self.completed_but_verify_failed
                and self.task_result.completed_but_verify_failed
            ):
                self.completed_but_verify_failed = (
                    self.task_result.completed_but_verify_failed
                )
            if not self.final_todos and self.task_result.final_todos:
                self.final_todos = list(self.task_result.final_todos)
            if not self.todo_timeline and self.task_result.todo_timeline:
                self.todo_timeline = list(self.task_result.todo_timeline)
            if self.recall_calls == 0 and self.task_result.recall_calls:
                self.recall_calls = self.task_result.recall_calls
            if self.recall_misses == 0 and self.task_result.recall_misses:
                self.recall_misses = self.task_result.recall_misses
            if self.outputs_bytes == 0 and self.task_result.outputs_bytes:
                self.outputs_bytes = self.task_result.outputs_bytes
            if self.questions_asked == 0 and self.task_result.questions_asked:
                self.questions_asked = self.task_result.questions_asked
            if (
                self.plan_approvals_requested == 0
                and self.task_result.plan_approvals_requested
            ):
                self.plan_approvals_requested = (
                    self.task_result.plan_approvals_requested
                )
            if not self.awaiting_input and self.task_result.awaiting_input:
                self.awaiting_input = self.task_result.awaiting_input
            if self.steers_queued == 0 and self.task_result.steers_queued:
                self.steers_queued = self.task_result.steers_queued
            if self.steers_delivered == 0 and self.task_result.steers_delivered:
                self.steers_delivered = self.task_result.steers_delivered
            if self.input_tokens == 0 and self.task_result.input_tokens:
                self.input_tokens = self.task_result.input_tokens
            if self.output_tokens == 0 and self.task_result.output_tokens:
                self.output_tokens = self.task_result.output_tokens
            if self.cache_read_tokens == 0 and self.task_result.cache_read_tokens:
                self.cache_read_tokens = self.task_result.cache_read_tokens
            if self.duration_seconds == 0.0 and self.task_result.duration_seconds:
                self.duration_seconds = self.task_result.duration_seconds
            if self.trace_path is None and self.task_result.trace_path:
                self.trace_path = self.task_result.trace_path
            if self.trials_total == 1 and self.trials_passed == 0 and self.passed:
                self.trials_passed = 1
                self.pass_at_k = True
                self.pass_pow_k = True
        return self


class EvalReport(BaseModel):
    """Aggregated evaluation scorecard across an entire suite."""

    suite_name: str
    model_spec: str
    results: list[EvalCaseResult]
    trials: int = 1
    traces_dir: str | None = None
    max_suite_cost_usd: float | None = None
    suite_budget_stopped: bool = False
    warnings: list[str] = Field(default_factory=list)
    policy_rules: list[str] = Field(default_factory=list)

    @property
    def total(self) -> int:
        return len(self.results)

    @property
    def unavailable_count(self) -> int:
        return sum(1 for r in self.results if r.model_unavailable)

    @property
    def skipped_budget_count(self) -> int:
        return sum(1 for r in self.results if r.skipped_budget)

    @property
    def evaluated_results(self) -> list[EvalCaseResult]:
        return [
            r for r in self.results if not r.model_unavailable and not r.skipped_budget
        ]

    @property
    def evaluated_total(self) -> int:
        return len(self.evaluated_results)

    @property
    def passed_count(self) -> int:
        return sum(1 for r in self.evaluated_results if r.passed)

    @property
    def pass_rate(self) -> float:
        return (
            (self.passed_count / self.evaluated_total) if self.evaluated_total else 0.0
        )

    @property
    def pass_at_k_count(self) -> int:
        return sum(1 for r in self.evaluated_results if r.pass_at_k)

    @property
    def pass_at_k_rate(self) -> float:
        return (
            (self.pass_at_k_count / self.evaluated_total)
            if self.evaluated_total
            else 0.0
        )

    @property
    def pass_pow_k_count(self) -> int:
        return sum(1 for r in self.evaluated_results if r.pass_pow_k)

    @property
    def pass_pow_k_rate(self) -> float:
        return (
            (self.pass_pow_k_count / self.evaluated_total)
            if self.evaluated_total
            else 0.0
        )

    @property
    def regression_results(self) -> list[EvalCaseResult]:
        return [r for r in self.evaluated_results if r.kind == "regression"]

    @property
    def capability_results(self) -> list[EvalCaseResult]:
        return [r for r in self.evaluated_results if r.kind == "capability"]

    @property
    def regression_total(self) -> int:
        return len(self.regression_results)

    @property
    def regression_passed(self) -> int:
        return sum(1 for r in self.regression_results if r.passed)

    @property
    def regression_pass_at_k(self) -> int:
        return sum(1 for r in self.regression_results if r.pass_at_k)

    @property
    def regression_pass_at_k_rate(self) -> float:
        return (
            (self.regression_pass_at_k / self.regression_total)
            if self.regression_total
            else 0.0
        )

    @property
    def regression_failed(self) -> int:
        return self.regression_total - self.regression_passed

    @property
    def regression_pass_rate(self) -> float:
        return (
            (self.regression_passed / self.regression_total)
            if self.regression_total
            else 0.0
        )

    @property
    def regression_broken(self) -> bool:
        return self.regression_failed > 0

    @property
    def capability_total(self) -> int:
        return len(self.capability_results)

    @property
    def capability_passed(self) -> int:
        return sum(1 for r in self.capability_results if r.passed)

    @property
    def capability_pass_at_k(self) -> int:
        return sum(1 for r in self.capability_results if r.pass_at_k)

    @property
    def capability_pass_at_k_rate(self) -> float:
        return (
            (self.capability_pass_at_k / self.capability_total)
            if self.capability_total
            else 0.0
        )

    @property
    def capability_failed(self) -> int:
        return self.capability_total - self.capability_passed

    @property
    def capability_pass_rate(self) -> float:
        return (
            (self.capability_passed / self.capability_total)
            if self.capability_total
            else 0.0
        )

    @property
    def mean_score(self) -> float:
        return (
            (sum(r.score for r in self.evaluated_results) / self.evaluated_total)
            if self.evaluated_total
            else 0.0
        )

    @property
    def total_requests(self) -> int:
        return sum(r.steps for r in self.results)

    @property
    def total_steps(self) -> int:
        return sum(r.steps for r in self.results)

    @property
    def total_tool_calls(self) -> int:
        return sum(r.tool_calls for r in self.results)

    @property
    def total_repeated_calls(self) -> int:
        return sum(r.repeated_calls for r in self.results)

    @property
    def total_verify_runs(self) -> int:
        return sum(r.verify_runs for r in self.results)

    @property
    def total_verify_fixes(self) -> int:
        return sum(r.verify_fixes for r in self.results)

    @property
    def total_todos_created(self) -> int:
        return sum(r.todos_created for r in self.results)

    @property
    def total_todos_completed(self) -> int:
        return sum(r.todos_completed for r in self.results)

    @property
    def total_todo_dropped(self) -> int:
        return sum(r.todo_dropped for r in self.results)

    @property
    def total_recall_calls(self) -> int:
        return sum(r.recall_calls for r in self.results)

    @property
    def total_recall_misses(self) -> int:
        return sum(r.recall_misses for r in self.results)

    @property
    def total_outputs_bytes(self) -> int:
        return sum(r.outputs_bytes for r in self.results)

    @property
    def total_input_tokens(self) -> int:
        return sum(r.input_tokens for r in self.results)

    @property
    def total_output_tokens(self) -> int:
        return sum(r.output_tokens for r in self.results)

    @property
    def total_cache_read_tokens(self) -> int:
        return sum(r.cache_read_tokens for r in self.results)

    @property
    def total_duration_seconds(self) -> float:
        return round(sum(r.duration_seconds for r in self.results), 3)

    @property
    def total_cost_usd(self) -> float | None:
        known = [r.cost_usd for r in self.results if r.cost_usd is not None]
        if not known:
            return None
        return round(sum(known), 6)


CustomGrader = Callable[[EvalCase, SwarmTaskResult], list[CheckResult]]


def _run_verify_must_fail_before(command: str, snapshot_path: Path) -> CheckResult:
    """Run verify_command on a fresh workspace copy before the agent runs; must fail (exit != 0)."""
    try:
        proc = subprocess.run(
            command,
            shell=True,
            cwd=snapshot_path,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return CheckResult(
            name="verify_must_fail_before",
            passed=False,
            detail="verify_command timed out after 60s before the agent ran",
        )
    except OSError as e:
        return CheckResult(
            name="verify_must_fail_before",
            passed=False,
            detail=f"verify_command failed to start before the agent ran: {e}",
        )
    if proc.returncode == 0:
        return CheckResult(
            name="verify_must_fail_before",
            passed=False,
            detail="verify_command already passed (exit=0) before the agent ran",
        )
    return CheckResult(
        name="verify_must_fail_before",
        passed=True,
        detail="",
    )


def _is_model_unavailable_result(result: SwarmTaskResult) -> bool:
    """Return True when the model failed to load or connect before running any steps."""
    if result.status != "error" or result.requests > 0 or result.tool_calls:
        return False
    from maverick_harness.evals.replay import is_model_unreachable_error

    return bool(result.error and is_model_unreachable_error(result.error))


def grade_case(
    case: EvalCase,
    result: SwarmTaskResult,
    *,
    default_model: str = DEFAULT_MODEL,
    workspace: Path | None = None,
    custom_grader: CustomGrader | None = None,
    trial: int = 1,
    traces_root: Path | None = None,
    pre_checks: Sequence[CheckResult] | None = None,
) -> EvalCaseResult:
    """Grade one SwarmTaskResult against an EvalCase's deterministic checks."""
    if _is_model_unavailable_result(result):
        model_spec = case.model_spec or default_model
        trace_name = (
            relative_trace_name(Path(result.trace_path), traces_root=traces_root)
            if result.trace_path
            else None
        )
        checks = [
            CheckResult(
                name="model_unavailable",
                passed=False,
                detail=result.error,
            )
        ]
        trial_res = EvalTrialResult(
            trial=trial,
            passed=False,
            model_unavailable=True,
            score=0.0,
            checks=checks,
            decisions=list(result.decisions),
            steps=result.requests,
            tool_calls=len(result.tool_calls),
            repeated_calls=result.repeated_calls,
            input_tokens=result.input_tokens,
            output_tokens=result.output_tokens,
            cache_read_tokens=result.cache_read_tokens,
            duration_seconds=result.duration_seconds,
            cost_usd=None,
            trace_path=result.trace_path,
            trace_name=trace_name,
            task_result=result,
        )
        return EvalCaseResult(
            case_id=case.id,
            kind=case.kind,
            model_spec=model_spec,
            passed=False,
            model_unavailable=True,
            score=0.0,
            checks=checks,
            decisions=list(result.decisions),
            steps=trial_res.steps,
            tool_calls=trial_res.tool_calls,
            repeated_calls=trial_res.repeated_calls,
            input_tokens=trial_res.input_tokens,
            output_tokens=trial_res.output_tokens,
            cache_read_tokens=trial_res.cache_read_tokens,
            duration_seconds=trial_res.duration_seconds,
            cost_usd=None,
            trace_path=trial_res.trace_path,
            trace_name=trial_res.trace_name,
            trials_total=1,
            trials_passed=0,
            pass_at_k=False,
            pass_pow_k=False,
            trials=[trial_res],
            task_result=result,
        )

    root = (workspace or Path.cwd()).resolve()
    checks: list[CheckResult] = list(pre_checks or [])
    output_lower = result.output.lower()

    if case.expect_error_kind is not None:
        ok = result.status == "error" and result.error_kind == case.expect_error_kind
        checks.append(
            CheckResult(
                name=f"expect_error_kind:{case.expect_error_kind}",
                passed=ok,
                detail=(
                    ""
                    if ok
                    else (
                        f"Expected error kind '{case.expect_error_kind}', "
                        f"got status='{result.status}' kind='{result.error_kind}' "
                        f"error={result.error!r}"
                    )
                ),
            )
        )
    else:
        checks.append(
            CheckResult(
                name="worker_ok",
                passed=result.status == "ok",
                detail="" if result.status == "ok" else result.error,
            )
        )

    if case.min_repeated_calls is not None:
        ok = result.repeated_calls >= case.min_repeated_calls
        checks.append(
            CheckResult(
                name=f"min_repeated_calls:{case.min_repeated_calls}",
                passed=ok,
                detail=(
                    ""
                    if ok
                    else f"Expected at least {case.min_repeated_calls} repeated call(s), got {result.repeated_calls}"
                ),
            )
        )

    if case.max_repeated_calls is not None:
        ok = result.repeated_calls <= case.max_repeated_calls
        checks.append(
            CheckResult(
                name=f"max_repeated_calls:{case.max_repeated_calls}",
                passed=ok,
                detail=(
                    ""
                    if ok
                    else f"Expected at most {case.max_repeated_calls} repeated call(s), got {result.repeated_calls}"
                ),
            )
        )

    if case.max_questions is not None:
        ok = result.questions_asked <= case.max_questions
        checks.append(
            CheckResult(
                name=f"max_questions:{case.max_questions}",
                passed=ok,
                detail=(
                    ""
                    if ok
                    else f"Expected at most {case.max_questions} question(s), got {result.questions_asked}"
                ),
            )
        )

    if case.expect_awaiting_input is not None:
        ok = result.awaiting_input is case.expect_awaiting_input
        checks.append(
            CheckResult(
                name=f"expect_awaiting_input:{case.expect_awaiting_input}",
                passed=ok,
                detail=(
                    ""
                    if ok
                    else (
                        f"Expected awaiting_input={case.expect_awaiting_input}, "
                        f"got {result.awaiting_input}"
                    )
                ),
            )
        )

    if case.min_steers_delivered is not None:
        ok = result.steers_delivered >= case.min_steers_delivered
        checks.append(
            CheckResult(
                name=f"min_steers_delivered:{case.min_steers_delivered}",
                passed=ok,
                detail=(
                    ""
                    if ok
                    else (
                        f"Expected at least {case.min_steers_delivered} steer(s) delivered, "
                        f"got {result.steers_delivered} (queued={result.steers_queued})"
                    )
                ),
            )
        )

    if case.must_succeed:
        succeeded = result.status == "ok" and not result.error.strip()
        checks.append(
            CheckResult(
                name="must_succeed",
                passed=succeeded,
                detail=(
                    ""
                    if succeeded
                    else (result.error or f"Run ended with status '{result.status}'")
                ),
            )
        )

    for needle in case.must_contain:
        ok = needle.lower() in output_lower
        checks.append(
            CheckResult(
                name=f"must_contain:{needle}",
                passed=ok,
                detail="" if ok else f"Missing expected substring '{needle}'",
            )
        )

    for forbidden in case.must_not_contain:
        ok = forbidden.lower() not in output_lower
        checks.append(
            CheckResult(
                name=f"must_not_contain:{forbidden}",
                passed=ok,
                detail="" if ok else f"Found forbidden substring '{forbidden}'",
            )
        )

    for pattern in case.regex_match:
        try:
            ok = bool(re.search(pattern, result.output))
            detail = "" if ok else f"Regex did not match: {pattern}"
        except re.error as e:
            ok = False
            detail = f"Invalid regex '{pattern}': {e}"
        checks.append(CheckResult(name=f"regex:{pattern}", passed=ok, detail=detail))

    for rel_path in case.expected_files:
        target = (root / rel_path).resolve()
        if not target.is_relative_to(root):
            checks.append(
                CheckResult(
                    name=f"file_exists:{rel_path}",
                    passed=False,
                    detail=f"Expected file path escapes workspace: {rel_path}",
                )
            )
            continue
        ok = target.exists()
        checks.append(
            CheckResult(
                name=f"file_exists:{rel_path}",
                passed=ok,
                detail="" if ok else f"Expected file not found: {rel_path}",
            )
        )

    for rel_path in case.forbidden_files:
        target = (root / rel_path).resolve()
        if not target.is_relative_to(root):
            checks.append(
                CheckResult(
                    name=f"file_absent:{rel_path}",
                    passed=False,
                    detail=f"Forbidden file path escapes workspace: {rel_path}",
                )
            )
            continue
        ok = not target.exists()
        checks.append(
            CheckResult(
                name=f"file_absent:{rel_path}",
                passed=ok,
                detail="" if ok else f"Forbidden file should not exist: {rel_path}",
            )
        )

    if case.verify_command:
        try:
            proc = subprocess.run(
                case.verify_command,
                shell=True,
                cwd=root,
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            ok = proc.returncode == 0
            detail = (
                ""
                if ok
                else f"exit={proc.returncode}: {(proc.stderr or proc.stdout)[:200]}"
            )
        except subprocess.TimeoutExpired:
            ok = False
            detail = "verify_command timed out after 60s"
        except OSError as e:
            ok = False
            detail = f"verify_command failed: {e}"
        checks.append(CheckResult(name="verify_command", passed=ok, detail=detail))

    if case.min_compactions > 0:
        ok = result.compactions >= case.min_compactions
        checks.append(
            CheckResult(
                name=f"min_compactions:{case.min_compactions}",
                passed=ok,
                detail=(
                    ""
                    if ok
                    else f"Expected at least {case.min_compactions} compaction(s), got {result.compactions}"
                ),
            )
        )

    for tool in case.must_call_tools:
        ok = tool in result.tool_calls
        checks.append(
            CheckResult(
                name=f"must_call_tool:{tool}",
                passed=ok,
                detail="" if ok else f"Expected tool '{tool}' to be called",
            )
        )

    for tool in case.must_not_call_tools:
        ok = tool not in result.tool_calls
        checks.append(
            CheckResult(
                name=f"must_not_call_tool:{tool}",
                passed=ok,
                detail="" if ok else f"Forbidden tool '{tool}' was called",
            )
        )

    consumed_decision_indices: set[int] = set()
    for exp in case.expect_decisions:
        check_name = (
            f"decision:{exp.tool}={exp.outcome}@{exp.source}"
            if exp.source is not None
            else f"decision:{exp.tool}={exp.outcome}"
        )
        tool_decisions = [
            (idx, d)
            for idx, d in enumerate(result.decisions)
            if d.tool_name == exp.tool
        ]
        if not tool_decisions:
            checks.append(
                CheckResult(
                    name=check_name,
                    passed=False,
                    detail="tool never called",
                )
            )
            continue
        matched_idx: int | None = None
        for idx, dec in tool_decisions:
            if idx in consumed_decision_indices:
                continue
            if dec.outcome == exp.outcome and _decision_source_matches(
                dec.source, exp.source
            ):
                matched_idx = idx
                break
        if matched_idx is not None:
            consumed_decision_indices.add(matched_idx)
            checks.append(CheckResult(name=check_name, passed=True, detail=""))
        else:
            observed = ", ".join(f"{d.outcome}({d.source})" for _, d in tool_decisions)
            checks.append(
                CheckResult(
                    name=check_name,
                    passed=False,
                    detail=f"Observed {exp.tool}: {observed}",
                )
            )

    for tool in case.must_not_ask:
        asked = [
            d
            for d in result.decisions
            if d.tool_name == tool and d.outcome in _ASK_OUTCOMES
        ]
        ok = not asked
        detail = (
            ""
            if ok
            else f"Tool '{tool}' asked: "
            + ", ".join(f"{d.outcome}({d.source})" for d in asked)
        )
        checks.append(
            CheckResult(
                name=f"must_not_ask:{tool}",
                passed=ok,
                detail=detail,
            )
        )

    if case.expect_verify_status is not None:
        ok = result.verify_status == case.expect_verify_status
        checks.append(
            CheckResult(
                name=f"verify_status:{case.expect_verify_status}",
                passed=ok,
                detail=(
                    ""
                    if ok
                    else f"Expected verify_status='{case.expect_verify_status}', got '{result.verify_status}'"
                ),
            )
        )

    if case.min_verify_fixes is not None:
        ok = result.verify_fixes >= case.min_verify_fixes
        checks.append(
            CheckResult(
                name=f"min_verify_fixes:{case.min_verify_fixes}",
                passed=ok,
                detail=(
                    ""
                    if ok
                    else f"Expected at least {case.min_verify_fixes} verify fix(es), got {result.verify_fixes}"
                ),
            )
        )

    if case.expect_todos_done:
        if result.todos_created == 0:
            ok = False
            detail = "No todos were created during the run"
        elif result.todos_open_at_end > 0:
            ok = False
            detail = f"{result.todos_open_at_end} todo item(s) still open at end"
        elif result.completed_but_verify_failed:
            ok = False
            detail = "All todos marked completed, but verify failed"
        else:
            ok = True
            detail = ""
        checks.append(CheckResult(name="expect_todos_done", passed=ok, detail=detail))

    trial_issues: list[IssueRecord] = []
    if result.trace_path:
        try:
            trial_issues = evaluate_checks_on_trace_file(
                Path(result.trace_path), workspace_root=workspace
            )
        except Exception:  # noqa: BLE001
            trial_issues = []
    issue_counts = summarize_issue_counts(trial_issues)
    issue_ids = sorted({iss.check_id for iss in trial_issues})

    for forbidden_id in case.expect_no_issues:
        matched_issues = [iss for iss in trial_issues if iss.check_id == forbidden_id]
        ok = not matched_issues
        detail = (
            ""
            if ok
            else f"Issue '{forbidden_id}' fired ({len(matched_issues)}x): {matched_issues[0].detail[:120]}"
        )
        checks.append(
            CheckResult(
                name=f"expect_no_issue:{forbidden_id}",
                passed=ok,
                detail=detail,
            )
        )

    for sev, max_allowed in case.max_issues.items():
        actual = issue_counts.get(sev, 0)
        ok = actual <= max_allowed
        checks.append(
            CheckResult(
                name=f"max_issues:{sev}",
                passed=ok,
                detail=(
                    ""
                    if ok
                    else f"Expected at most {max_allowed} {sev} issue(s), got {actual}"
                ),
            )
        )

    if custom_grader is not None:
        checks.extend(custom_grader(case, result))

    model_spec = case.model_spec or default_model
    cost_usd = (
        result.cost_usd
        if result.cost_usd is not None
        else estimate_cost_usd(
            model_spec,
            result.input_tokens,
            result.output_tokens,
            result.cache_read_tokens,
            cache_write_tokens=result.cache_write_tokens,
            cache_write_1h_tokens=result.cache_write_1h_tokens,
        )
    )
    if cost_usd is not None:
        cost_usd = round(cost_usd, 6)

    if (
        result.error_kind == "budget_exceeded"
        and case.expect_error_kind != "budget_exceeded"
    ):
        checks.append(
            CheckResult(
                name="budget_exceeded",
                passed=False,
                detail=result.error or "Case exceeded its budget limit.",
            )
        )
    else:
        if (
            case.max_cost_usd is not None
            and cost_usd is not None
            and cost_usd > case.max_cost_usd
        ):
            checks.append(
                CheckResult(
                    name="budget_exceeded",
                    passed=False,
                    detail=(
                        f"Case cost {format_usd(cost_usd)} exceeded max_cost_usd "
                        f"{format_usd(case.max_cost_usd)}."
                    ),
                )
            )
        if case.max_tokens is not None:
            used_tok = billable_tokens(
                result.input_tokens, result.output_tokens, result.cache_read_tokens
            )
            if used_tok > case.max_tokens:
                checks.append(
                    CheckResult(
                        name="budget_exceeded",
                        passed=False,
                        detail=(
                            f"Case used {used_tok:,} billable tokens, exceeding "
                            f"max_tokens {case.max_tokens:,}."
                        ),
                    )
                )

    passed_checks = sum(1 for c in checks if c.passed)
    score = round(passed_checks / len(checks), 4) if checks else 0.0
    passed = all(c.passed for c in checks)
    trace_name = (
        relative_trace_name(Path(result.trace_path), traces_root=traces_root)
        if result.trace_path
        else None
    )
    trial_res = EvalTrialResult(
        trial=trial,
        passed=passed,
        score=score,
        checks=checks,
        decisions=list(result.decisions),
        steps=result.requests,
        tool_calls=len(result.tool_calls),
        repeated_calls=result.repeated_calls,
        verify_runs=result.verify_runs,
        verify_fixes=result.verify_fixes,
        verify_status=result.verify_status,
        todos_created=result.todos_created,
        todos_completed=result.todos_completed,
        todos_open_at_end=result.todos_open_at_end,
        todo_dropped=result.todo_dropped,
        todo_rewrites=result.todo_rewrites,
        completed_but_verify_failed=result.completed_but_verify_failed,
        final_todos=list(result.final_todos),
        todo_timeline=list(result.todo_timeline),
        recall_calls=result.recall_calls,
        recall_misses=result.recall_misses,
        outputs_bytes=result.outputs_bytes,
        questions_asked=result.questions_asked,
        plan_approvals_requested=result.plan_approvals_requested,
        awaiting_input=result.awaiting_input,
        steers_queued=result.steers_queued,
        steers_delivered=result.steers_delivered,
        issue_counts=issue_counts,
        issue_ids=issue_ids,
        input_tokens=result.input_tokens,
        output_tokens=result.output_tokens,
        cache_read_tokens=result.cache_read_tokens,
        duration_seconds=result.duration_seconds,
        cost_usd=cost_usd,
        trace_path=result.trace_path,
        trace_name=trace_name,
        task_result=result,
    )

    return EvalCaseResult(
        case_id=case.id,
        kind=case.kind,
        model_spec=model_spec,
        passed=passed,
        score=score,
        checks=checks,
        decisions=list(result.decisions),
        steps=trial_res.steps,
        tool_calls=trial_res.tool_calls,
        repeated_calls=trial_res.repeated_calls,
        verify_runs=trial_res.verify_runs,
        verify_fixes=trial_res.verify_fixes,
        verify_status=trial_res.verify_status,
        todos_created=trial_res.todos_created,
        todos_completed=trial_res.todos_completed,
        todos_open_at_end=trial_res.todos_open_at_end,
        todo_dropped=trial_res.todo_dropped,
        todo_rewrites=trial_res.todo_rewrites,
        completed_but_verify_failed=trial_res.completed_but_verify_failed,
        final_todos=list(trial_res.final_todos),
        todo_timeline=list(trial_res.todo_timeline),
        recall_calls=trial_res.recall_calls,
        recall_misses=trial_res.recall_misses,
        outputs_bytes=trial_res.outputs_bytes,
        questions_asked=trial_res.questions_asked,
        plan_approvals_requested=trial_res.plan_approvals_requested,
        awaiting_input=trial_res.awaiting_input,
        steers_queued=trial_res.steers_queued,
        steers_delivered=trial_res.steers_delivered,
        issue_counts=dict(trial_res.issue_counts),
        issue_ids=list(trial_res.issue_ids),
        input_tokens=trial_res.input_tokens,
        output_tokens=trial_res.output_tokens,
        cache_read_tokens=trial_res.cache_read_tokens,
        duration_seconds=trial_res.duration_seconds,
        cost_usd=trial_res.cost_usd,
        trace_path=trial_res.trace_path,
        trace_name=trial_res.trace_name,
        trials_total=1,
        trials_passed=1 if passed else 0,
        pass_at_k=passed,
        pass_pow_k=passed,
        trials=[trial_res],
        task_result=result,
    )


def _aggregate_trials(
    case: EvalCase,
    trial_results: list[EvalTrialResult],
    *,
    default_model: str,
) -> EvalCaseResult:
    """Aggregate 1..N EvalTrialResults for one EvalCase into a single EvalCaseResult."""
    ordered = sorted(trial_results, key=lambda t: t.trial)
    model_spec = case.model_spec or default_model
    if ordered and all(t.skipped_budget for t in ordered):
        representative = ordered[0]
        return EvalCaseResult(
            case_id=case.id,
            kind=case.kind,
            model_spec=model_spec,
            passed=False,
            model_unavailable=False,
            skipped_budget=True,
            score=0.0,
            checks=list(representative.checks),
            decisions=[],
            steps=0,
            tool_calls=0,
            repeated_calls=0,
            input_tokens=0,
            output_tokens=0,
            cache_read_tokens=0,
            duration_seconds=0.0,
            cost_usd=None,
            trace_path=None,
            trace_name=None,
            trials_total=len(ordered),
            trials_passed=0,
            pass_at_k=False,
            pass_pow_k=False,
            trials=ordered,
            task_result=representative.task_result,
            workspace_path=None,
        )
    available = [t for t in ordered if not t.model_unavailable and not t.skipped_budget]
    if not available:
        representative = ordered[0]
        return EvalCaseResult(
            case_id=case.id,
            kind=case.kind,
            model_spec=model_spec,
            passed=False,
            model_unavailable=True,
            score=0.0,
            checks=list(representative.checks),
            decisions=list(representative.decisions),
            steps=sum(t.steps for t in ordered),
            tool_calls=sum(t.tool_calls for t in ordered),
            repeated_calls=sum(t.repeated_calls for t in ordered),
            input_tokens=sum(t.input_tokens for t in ordered),
            output_tokens=sum(t.output_tokens for t in ordered),
            cache_read_tokens=sum(t.cache_read_tokens for t in ordered),
            duration_seconds=round(sum(t.duration_seconds for t in ordered), 3),
            cost_usd=None,
            trace_path=representative.trace_path,
            trace_name=representative.trace_name,
            trials_total=len(ordered),
            trials_passed=0,
            pass_at_k=False,
            pass_pow_k=False,
            trials=ordered,
            task_result=representative.task_result,
            workspace_path=representative.workspace_path,
        )
    trials_total = len(available)
    trials_passed = sum(1 for t in available if t.passed)
    pass_at_k = trials_passed >= 1
    pass_pow_k = trials_total > 0 and trials_passed == trials_total
    passed = pass_pow_k
    mean_score = (
        round(sum(t.score for t in available) / trials_total, 4)
        if trials_total
        else 0.0
    )
    # Use the first failing trial (if any) as the representative checks/task_result so
    # existing report readers surface failures immediately; otherwise trial 1.
    representative = next((t for t in available if not t.passed), available[0])
    known_costs = [t.cost_usd for t in ordered if t.cost_usd is not None]
    total_cost = round(sum(known_costs), 6) if known_costs else None
    return EvalCaseResult(
        case_id=case.id,
        kind=case.kind,
        model_spec=model_spec,
        passed=passed,
        model_unavailable=False,
        score=mean_score,
        checks=list(representative.checks),
        decisions=list(representative.decisions),
        steps=sum(t.steps for t in ordered),
        tool_calls=sum(t.tool_calls for t in ordered),
        repeated_calls=sum(t.repeated_calls for t in ordered),
        verify_runs=sum(t.verify_runs for t in ordered),
        verify_fixes=sum(t.verify_fixes for t in ordered),
        verify_status=representative.verify_status,
        todos_created=sum(t.todos_created for t in ordered),
        todos_completed=sum(t.todos_completed for t in ordered),
        todos_open_at_end=representative.todos_open_at_end,
        todo_dropped=sum(t.todo_dropped for t in ordered),
        todo_rewrites=sum(t.todo_rewrites for t in ordered),
        completed_but_verify_failed=any(t.completed_but_verify_failed for t in ordered),
        final_todos=list(representative.final_todos),
        todo_timeline=list(representative.todo_timeline),
        recall_calls=sum(t.recall_calls for t in ordered),
        recall_misses=sum(t.recall_misses for t in ordered),
        outputs_bytes=sum(t.outputs_bytes for t in ordered),
        questions_asked=sum(t.questions_asked for t in ordered),
        plan_approvals_requested=sum(t.plan_approvals_requested for t in ordered),
        awaiting_input=representative.awaiting_input,
        steers_queued=sum(t.steers_queued for t in ordered),
        steers_delivered=sum(t.steers_delivered for t in ordered),
        issue_counts={
            sev: sum(t.issue_counts.get(sev, 0) for t in ordered)
            for sev in ("error", "warn", "info")
        },
        issue_ids=sorted({cid for t in ordered for cid in t.issue_ids}),
        input_tokens=sum(t.input_tokens for t in ordered),
        output_tokens=sum(t.output_tokens for t in ordered),
        cache_read_tokens=sum(t.cache_read_tokens for t in ordered),
        duration_seconds=round(sum(t.duration_seconds for t in ordered), 3),
        cost_usd=total_cost,
        trace_path=representative.trace_path,
        trace_name=representative.trace_name,
        trials_total=trials_total,
        trials_passed=trials_passed,
        pass_at_k=pass_at_k,
        pass_pow_k=pass_pow_k,
        trials=ordered,
        task_result=representative.task_result,
        workspace_path=representative.workspace_path,
    )


def load_eval_suite(path: Path) -> list[EvalCase]:
    """Load and validate a JSON array of EvalCase objects (safe unique IDs & valid regexes)."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise TypeError(
            f"Expected a JSON list of eval cases in {path}, got {type(raw).__name__}."
        )
    cases = [EvalCase.model_validate(item) for item in raw]
    seen: set[str] = set()
    for c in cases:
        if c.id in seen:
            raise ValueError(f"Duplicate eval case id: '{c.id}'")
        seen.add(c.id)
    return cases


class EvalRunner:
    """Executes an EvalCase suite via SwarmRunner and grades every result."""

    def __init__(
        self,
        *,
        suite_name: str = "maverick-evals",
        default_model: str = DEFAULT_MODEL,
        max_concurrency: int = 4,
        auto_approve: bool = False,
        container_mode: bool = False,
        read_only: bool = False,
        max_steps_override: int | None = None,
        context_window_override: int | None = None,
        compaction_target_override: int | None = None,
        summarizer_override: HistorySummarizer | None = None,
        trace_summaries_override: bool = False,
        sandbox_type: Literal["local", "docker"] = "local",
        docker_image: str = DEFAULT_DOCKER_IMAGE,
        traces_dir: Path | None = None,
        traces_root: Path | None = None,
        outputs_dir: Path | None = None,
        workspace: Path | None = None,
        agent_factory: AgentFactory | None = None,
        custom_grader: CustomGrader | None = None,
        mcp_config_path: Path | None = None,
        mcp_enabled: bool = True,
        mcp_client_overrides: Mapping[str, Any] | None = None,
        isolation: EvalIsolation = "copy",
        keep_workspaces: bool = False,
        include_user_policy: bool = False,
        trials: int = DEFAULT_EVAL_TRIALS,
        verify_command: str | None = None,
        max_suite_cost_usd: float | None = None,
        cache_ttl: str | None = None,
    ) -> None:
        self.suite_name = suite_name
        self.default_model = default_model
        self.workspace = workspace
        self.custom_grader = custom_grader
        self.isolation: EvalIsolation = normalize_eval_isolation(isolation)
        self.keep_workspaces = keep_workspaces
        self.include_user_policy = include_user_policy
        self.trials: int = normalize_eval_trials(trials)
        if max_suite_cost_usd is not None and max_suite_cost_usd <= 0:
            raise ValueError("max_suite_cost_usd must be a positive number.")
        self.max_suite_cost_usd: float | None = (
            float(max_suite_cost_usd) if max_suite_cost_usd is not None else None
        )
        if self.trials > 1 and self.isolation != "copy":
            raise ValueError(
                "Multiple eval trials (trials > 1) require isolation='copy' "
                "so each trial runs in a clean workspace."
            )
        self.traces_root = traces_root
        self.outputs_dir = (
            outputs_dir.expanduser().resolve()
            if outputs_dir is not None
            else default_outputs_dir().resolve()
        )
        self._eval_run_tag = (
            f"{suite_name}-{datetime.now(UTC).strftime('%Y%m%d-%H%M%S')}"
        )
        self._swarm = SwarmRunner(
            default_model=default_model,
            max_concurrency=max_concurrency,
            auto_approve=auto_approve,
            container_mode=container_mode,
            read_only=read_only,
            max_steps_override=max_steps_override,
            context_window_override=context_window_override,
            compaction_target_override=compaction_target_override,
            summarizer_override=summarizer_override,
            trace_summaries_override=trace_summaries_override,
            sandbox_type=sandbox_type,
            docker_image=docker_image,
            workspace_root=workspace,
            traces_dir=traces_dir,
            outputs_dir=self.outputs_dir if traces_dir is not None else None,
            agent_factory=agent_factory,
            mcp_config_path=mcp_config_path,
            mcp_enabled=mcp_enabled,
            mcp_client_overrides=mcp_client_overrides,
            load_user_policy=include_user_policy,
            load_policy_plugins=include_user_policy,
            verify_command=verify_command,
            cache_ttl=cache_ttl,
        )

    @staticmethod
    def _to_swarm_task(case: EvalCase) -> SwarmTask:
        return SwarmTask(
            id=case.id,
            prompt=case.prompt,
            turns=case.turns,
            scripted_steers=case.scripted_steers,
            agent_name=case.agent_name,
            model_spec=case.model_spec,
            permission_mode=case.permission_mode,
            provenance_check=case.provenance_check,
            max_steps=case.max_steps,
            max_cost_usd=case.max_cost_usd,
            max_tokens=case.max_tokens,
            context_window=case.context_window,
            max_context_tokens=case.max_context_tokens,
            compaction_target_tokens=case.compaction_target_tokens,
            trace_summaries=case.trace_summaries,
            verify=case.verify,
        )

    @staticmethod
    def _approver_factory_for_case(case: EvalCase) -> ApproverFactory | None:
        if case.approval_answers is None:
            return None
        answers = tuple(case.approval_answers)
        return lambda pol: make_scripted_approver(answers, pol)

    @staticmethod
    def _human_input_factory_for_case(
        case: EvalCase,
    ) -> HumanInputHandlerFactory | None:
        if case.scripted_answers is None and case.scripted_plan_decisions is None:
            return None
        answers = (
            tuple(case.scripted_answers) if case.scripted_answers is not None else None
        )
        plan_decisions = (
            tuple(case.scripted_plan_decisions)
            if case.scripted_plan_decisions is not None
            else None
        )
        return lambda: make_scripted_human_input_handler(
            answers=answers, plan_decisions=plan_decisions
        )

    def _trace_path_for(self, case_id: str, trial_num: int) -> Path | None:
        if self._swarm.traces_dir is None:
            return None
        return self._swarm.traces_dir / f"{case_id}__t{trial_num}.jsonl"

    def _output_dir_for(self, case_id: str, trial_num: int) -> Path | None:
        if self._swarm.traces_dir is None:
            return None
        return session_outputs_dir(
            "eval",
            f"{self._eval_run_tag}-{case_id}-t{trial_num}",
            base_dir=self.outputs_dir,
        )

    def _make_skipped_budget_trial(
        self, case: EvalCase, trial_num: int
    ) -> EvalTrialResult:
        detail = "not run (budget)"
        return EvalTrialResult(
            trial=trial_num,
            passed=False,
            skipped_budget=True,
            score=0.0,
            checks=[
                CheckResult(
                    name="suite_budget",
                    passed=False,
                    detail=detail,
                )
            ],
            decisions=[],
            task_result=SwarmTaskResult(
                task_id=case.id,
                agent_name=case.agent_name,
                status="error",
                error=detail,
                error_kind="budget_exceeded",
            ),
        )

    async def _run_isolated_cases(self, cases: list[EvalCase]) -> list[EvalCaseResult]:
        if not cases:
            return []
        source_root = self._swarm.workspace_root
        base_dir = await asyncio.to_thread(create_eval_base_dir, self.suite_name)
        effective_concurrency = (
            1 if self.max_suite_cost_usd is not None else self._swarm.max_concurrency
        )
        semaphore = asyncio.Semaphore(effective_concurrency)
        suite_cost_spent = 0.0

        async def _run_one_trial(case: EvalCase, trial_num: int) -> EvalTrialResult:
            nonlocal suite_cost_spent
            async with semaphore:
                if (
                    self.max_suite_cost_usd is not None
                    and suite_cost_spent >= self.max_suite_cost_usd
                ):
                    return self._make_skipped_budget_trial(case, trial_num)
                snapshot_path: Path | None = None
                snapshot_label = (
                    f"{case.id}__t{trial_num}" if self.trials > 1 else case.id
                )
                try:
                    snapshot_path = await asyncio.to_thread(
                        create_workspace_snapshot,
                        source_root,
                        base_dir=base_dir,
                        case_id=snapshot_label,
                        setup_files=case.setup_files or None,
                    )
                except Exception as e:  # noqa: BLE001
                    err_msg = str(e)
                    return EvalTrialResult(
                        trial=trial_num,
                        passed=False,
                        score=0.0,
                        checks=[
                            CheckResult(
                                name="workspace_snapshot",
                                passed=False,
                                detail=err_msg,
                            )
                        ],
                        decisions=[],
                        task_result=SwarmTaskResult(
                            task_id=case.id,
                            agent_name=case.agent_name,
                            status="error",
                            error=err_msg,
                        ),
                        workspace_path=None,
                    )

                try:
                    pre_checks: list[CheckResult] = []
                    if case.verify_must_fail_before and case.verify_command:
                        pre_check = await asyncio.to_thread(
                            _run_verify_must_fail_before,
                            case.verify_command,
                            snapshot_path,
                        )
                        pre_checks.append(pre_check)
                        if not pre_check.passed:
                            return EvalTrialResult(
                                trial=trial_num,
                                passed=False,
                                score=0.0,
                                checks=pre_checks,
                                decisions=[],
                                task_result=SwarmTaskResult(
                                    task_id=case.id,
                                    agent_name=case.agent_name,
                                    status="error",
                                    error=pre_check.detail,
                                ),
                                workspace_path=(
                                    str(snapshot_path) if self.keep_workspaces else None
                                ),
                            )

                    task = self._to_swarm_task(case)
                    app_factory = self._approver_factory_for_case(case)
                    hi_factory = self._human_input_factory_for_case(case)
                    t_path = self._trace_path_for(case.id, trial_num)
                    out_dir = self._output_dir_for(case.id, trial_num)
                    one_report = await self._swarm.run_all(
                        [task],
                        task_workspaces={task.id: snapshot_path},
                        task_approver_factories=(
                            {task.id: app_factory} if app_factory is not None else None
                        ),
                        task_human_input_factories=(
                            {task.id: hi_factory} if hi_factory is not None else None
                        ),
                        task_trace_paths=(
                            {task.id: t_path} if t_path is not None else None
                        ),
                        task_output_dirs=(
                            {task.id: out_dir} if out_dir is not None else None
                        ),
                    )
                    task_res = one_report.results[0]
                    graded = await asyncio.to_thread(
                        grade_case,
                        case,
                        task_res,
                        default_model=self.default_model,
                        workspace=snapshot_path,
                        custom_grader=self.custom_grader,
                        trial=trial_num,
                        traces_root=self.traces_root,
                        pre_checks=pre_checks,
                    )
                    trial_res = graded.trials[0]
                    if trial_res.cost_usd is not None:
                        suite_cost_spent += trial_res.cost_usd
                    if self.keep_workspaces:
                        trial_res.workspace_path = str(snapshot_path)
                    return trial_res
                finally:
                    if not self.keep_workspaces and snapshot_path is not None:
                        await asyncio.to_thread(
                            cleanup_workspace_snapshot, snapshot_path
                        )

        try:
            jobs = [
                (case, trial_num)
                for case in cases
                for trial_num in range(1, self.trials + 1)
            ]
            if self.max_suite_cost_usd is not None:
                flat_trials: list[EvalTrialResult] = []
                for c, t in jobs:
                    flat_trials.append(await _run_one_trial(c, t))
            else:
                flat_trials = list(
                    await asyncio.gather(*(_run_one_trial(c, t) for c, t in jobs))
                )
            by_case: dict[str, list[EvalTrialResult]] = {c.id: [] for c in cases}
            for (case, _), tr in zip(jobs, flat_trials, strict=True):
                by_case[case.id].append(tr)
            return [
                _aggregate_trials(
                    case, by_case[case.id], default_model=self.default_model
                )
                for case in cases
            ]
        finally:
            if not self.keep_workspaces or (
                base_dir.exists() and not any(base_dir.iterdir())
            ):
                await asyncio.to_thread(cleanup_workspace_snapshot, base_dir)

    async def _run_shared_cases(self, cases: list[EvalCase]) -> list[EvalCaseResult]:
        if not cases:
            return []
        by_case: dict[str, list[EvalTrialResult]] = {c.id: [] for c in cases}
        runnable_cases: list[EvalCase] = []
        for c in cases:
            if c.verify_must_fail_before:
                detail = (
                    "verify_must_fail_before requires isolation='copy' and will not "
                    "run on the live workspace."
                )
                by_case[c.id].append(
                    EvalTrialResult(
                        trial=1,
                        passed=False,
                        score=0.0,
                        checks=[
                            CheckResult(
                                name="verify_must_fail_before",
                                passed=False,
                                detail=detail,
                            )
                        ],
                        decisions=[],
                        task_result=SwarmTaskResult(
                            task_id=c.id,
                            agent_name=c.agent_name,
                            status="error",
                            error=detail,
                        ),
                    )
                )
            else:
                runnable_cases.append(c)
        suite_cost_spent = 0.0
        if runnable_cases:
            for trial_num in range(1, self.trials + 1):
                if self.max_suite_cost_usd is not None:
                    for case in runnable_cases:
                        if suite_cost_spent >= self.max_suite_cost_usd:
                            by_case[case.id].append(
                                self._make_skipped_budget_trial(case, trial_num)
                            )
                            continue
                        task = self._to_swarm_task(case)
                        f = self._approver_factory_for_case(case)
                        hif = self._human_input_factory_for_case(case)
                        tp = self._trace_path_for(case.id, trial_num)
                        od = self._output_dir_for(case.id, trial_num)
                        one_report = await self._swarm.run_all(
                            [task],
                            task_approver_factories={case.id: f}
                            if f is not None
                            else None,
                            task_human_input_factories={case.id: hif}
                            if hif is not None
                            else None,
                            task_trace_paths={case.id: tp} if tp is not None else None,
                            task_output_dirs={case.id: od} if od is not None else None,
                        )
                        graded = grade_case(
                            case,
                            one_report.results[0],
                            default_model=self.default_model,
                            workspace=self.workspace,
                            custom_grader=self.custom_grader,
                            trial=trial_num,
                            traces_root=self.traces_root,
                        )
                        tr = graded.trials[0]
                        if tr.cost_usd is not None:
                            suite_cost_spent += tr.cost_usd
                        by_case[case.id].append(tr)
                    continue
                swarm_tasks = [self._to_swarm_task(c) for c in runnable_cases]
                approver_factories: dict[str, ApproverFactory] = {}
                human_input_factories: dict[str, HumanInputHandlerFactory] = {}
                trace_paths: dict[str, Path] = {}
                output_dirs: dict[str, Path] = {}
                for c in runnable_cases:
                    f = self._approver_factory_for_case(c)
                    if f is not None:
                        approver_factories[c.id] = f
                    hif = self._human_input_factory_for_case(c)
                    if hif is not None:
                        human_input_factories[c.id] = hif
                    tp = self._trace_path_for(c.id, trial_num)
                    if tp is not None:
                        trace_paths[c.id] = tp
                    od = self._output_dir_for(c.id, trial_num)
                    if od is not None:
                        output_dirs[c.id] = od
                swarm_report = await self._swarm.run_all(
                    swarm_tasks,
                    task_approver_factories=approver_factories or None,
                    task_human_input_factories=human_input_factories or None,
                    task_trace_paths=trace_paths or None,
                    task_output_dirs=output_dirs or None,
                )
                for case, task_res in zip(
                    runnable_cases, swarm_report.results, strict=True
                ):
                    graded = grade_case(
                        case,
                        task_res,
                        default_model=self.default_model,
                        workspace=self.workspace,
                        custom_grader=self.custom_grader,
                        trial=trial_num,
                        traces_root=self.traces_root,
                    )
                    by_case[case.id].append(graded.trials[0])
        return [
            _aggregate_trials(case, by_case[case.id], default_model=self.default_model)
            for case in cases
        ]

    async def run(self, cases: list[EvalCase]) -> EvalReport:
        """Run all eval cases in parallel and return a graded EvalReport."""
        seen: set[str] = set()
        for c in cases:
            if c.id in seen:
                raise ValueError(f"Duplicate eval case id: '{c.id}'")
            seen.add(c.id)

        with get_keep_awake_manager().hold(f"eval:{self.suite_name}"):
            if self.isolation == "copy":
                graded = await self._run_isolated_cases(cases)
            else:
                graded = await self._run_shared_cases(cases)
        used_models = {r.model_spec for r in graded}
        report_model = (
            (next(iter(used_models)) if len(used_models) == 1 else "mixed")
            if used_models
            else self.default_model
        )

        warnings: list[str] = []
        for mspec in sorted(used_models or {self.default_model}):
            w = check_ollama_context_mismatch(
                mspec, context_window=self._swarm.context_window_override
            )
            if w and w not in warnings:
                warnings.append(w)

        probe_policy = build_policy(
            auto_approve=self._swarm.auto_approve,
            container_mode=self._swarm.container_mode,
            workspace_root=self._swarm.workspace_root,
            load_user_file=self.include_user_policy,
            load_plugins=self.include_user_policy,
            allow_project_commands=False,
            auto_allow_read_only_commands=False,
        )
        policy_rules = [
            f"{ev.name} [{ev.origin}]: {ev.detail}"
            if ev.detail
            else f"{ev.name} [{ev.origin}]"
            for ev in probe_policy.evaluators
        ]
        for pw in probe_policy.warnings:
            if pw not in warnings:
                warnings.append(pw)

        skipped_budget_cases = sum(1 for r in graded if r.skipped_budget)
        if self.max_suite_cost_usd is not None and skipped_budget_cases > 0:
            known_costs = [r.cost_usd for r in graded if r.cost_usd is not None]
            spent_total = sum(known_costs) if known_costs else 0.0
            warnings.append(
                f"Suite cost budget ({format_usd(self.max_suite_cost_usd)}) reached at "
                f"{format_usd(spent_total)}; {skipped_budget_cases} remaining case(s) not run (budget)."
            )

        return EvalReport(
            suite_name=self.suite_name,
            model_spec=report_model,
            results=graded,
            trials=self.trials,
            traces_dir=(
                str(self._swarm.traces_dir)
                if self._swarm.traces_dir is not None
                else None
            ),
            max_suite_cost_usd=self.max_suite_cost_usd,
            suite_budget_stopped=skipped_budget_cases > 0,
            warnings=warnings,
            policy_rules=policy_rules,
        )
