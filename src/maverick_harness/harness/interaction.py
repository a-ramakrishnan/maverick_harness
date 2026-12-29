"""Shared human-interaction channel for questions and plan approval (M39).

Both ``ask_user`` and ``exit_plan_mode`` block on a single async bridge
(:class:`HumanInputBridge`) bound via :data:`ACTIVE_HUMAN_INPUT_BRIDGE` during
``HarnessRunner.run_turn()``:

- Interactive surfaces (TUI, Web UI, VS Code, Zed) and scripted evals supply a
  :data:`HumanInputHandler` that presents the request and returns a
  :class:`HumanInputResponse`.
- Unattended runs (no human handler, regardless of ``--yes``) raise
  :class:`AwaitingHumanInput`, which ``HarnessRunner`` catches to end the turn
  cleanly with the open question or plan as the ``AssistantReply`` and
  :data:`EXIT_CODE_AWAITING_INPUT` (4) in headless CLI runs.
- Subagents calling ``ask_user`` raise :class:`SubagentQuestionRaised`, which
  returns the question cleanly to the parent agent via ``delegate_task``.
"""

from __future__ import annotations

import inspect
import json
import uuid
from collections.abc import Awaitable, Callable
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

from maverick_harness.harness.keep_awake import get_keep_awake_manager

if TYPE_CHECKING:
    from maverick_harness.harness.events import PermissionDecider

EXIT_CODE_AWAITING_INPUT = 4

MAX_QUESTION_OPTIONS = 4
MAX_QUESTION_CHARS = 2_000
MAX_OPTION_CHARS = 300
MAX_PLAN_CHARS = 32_000

EXCLUSIVE_INTERACTION_TOOLS: frozenset[str] = frozenset({"ask_user", "exit_plan_mode"})
PLAN_MODE_TOOL_NAMES: frozenset[str] = frozenset({"enter_plan_mode", "exit_plan_mode"})

HumanInputKind = Literal["question", "plan_approval"]
PlanApprovalDecision = Literal["approve", "approve_auto_edits", "reject"]


@dataclass(frozen=True)
class HumanInputRequest:
    """A single pending request waiting on a human (or scripted) response."""

    request_id: str
    kind: HumanInputKind
    question: str
    options: tuple[str, ...] = ()
    plan: str = ""
    agent_name: str = ""
    tool_call_id: str = ""

    @classmethod
    def new(
        cls,
        *,
        kind: HumanInputKind,
        question: str,
        options: list[str] | tuple[str, ...] = (),
        plan: str = "",
        agent_name: str = "",
        tool_call_id: str = "",
    ) -> HumanInputRequest:
        return cls(
            request_id=f"req-{uuid.uuid4().hex[:10]}",
            kind=kind,
            question=question,
            options=tuple(options),
            plan=plan,
            agent_name=agent_name,
            tool_call_id=tool_call_id,
        )


@dataclass(frozen=True)
class HumanInputResponse:
    """Reply returned by a human or scripted handler for a :class:`HumanInputRequest`."""

    answer: str = ""
    selected_option: str | None = None
    plan_decision: PlanApprovalDecision | None = None
    answered_by: PermissionDecider = "user"
    cancelled: bool = False


HumanInputHandler = Callable[
    [HumanInputRequest], HumanInputResponse | Awaitable[HumanInputResponse]
]


def format_unattended_reply(request: HumanInputRequest) -> str:
    """Format an unanswered question or unapproved plan as the final AssistantReply."""
    if request.kind == "plan_approval":
        header = request.question.strip() or "Plan awaiting approval"
        body = request.plan.strip()
        if body:
            return f"{header}\n\n{body}"
        return header
    lines = [request.question.strip()]
    if request.options:
        lines.append("")
        for idx, opt in enumerate(request.options, start=1):
            lines.append(f"{idx}. {opt}")
    return "\n".join(lines)


def format_subagent_question_for_parent(request: HumanInputRequest) -> str:
    """Format a subagent's ``ask_user`` call to return cleanly to its parent agent."""
    who = request.agent_name or "subagent"
    lines = [
        f"[Subagent '{who}' paused with a question]",
        f"Question: {request.question.strip()}",
    ]
    if request.options:
        lines.append("Suggested options:")
        for idx, opt in enumerate(request.options, start=1):
            lines.append(f"  {idx}. {opt}")
    lines.append(
        "Answer this question yourself if you know it, or use ask_user to ask the user, "
        "then re-delegate if needed."
    )
    return "\n".join(lines)


class AwaitingHumanInput(Exception):
    """Raised when a tool requires human input but no human responder is available."""

    def __init__(self, request: HumanInputRequest) -> None:
        self.request = request
        super().__init__(format_unattended_reply(request))

    def format_reply(self) -> str:
        return format_unattended_reply(self.request)


class SubagentQuestionRaised(Exception):
    """Raised when a delegated subagent calls ``ask_user`` so it bubbles to the parent."""

    def __init__(self, request: HumanInputRequest) -> None:
        self.request = request
        super().__init__(format_subagent_question_for_parent(request))

    def format_for_parent(self) -> str:
        return format_subagent_question_for_parent(self.request)


@dataclass
class HumanInputBridge:
    """Per-turn bridge connecting interaction tools to the active HarnessRunner."""

    handler: HumanInputHandler | None = None
    emit_event: Callable[[Any], None] | None = None
    policy: Any = None
    agent_name: str = ""
    is_subagent: bool = False
    on_plan_approved: Callable[[str], None] | None = None
    on_plan_mode_changed: Callable[[bool], None] | None = None
    on_stopped_helper_progress: Callable[[Any], None] | None = None
    sleep_budget: Any = None
    web_turn_state: Any = None
    pending_unattended: AwaitingHumanInput | None = field(default=None, init=False)
    pending_subagent_question: SubagentQuestionRaised | None = field(
        default=None, init=False
    )
    preactivated_plan_mode_call_id: str = field(default="", init=False)
    preactivated_prev_mode: str = field(default="", init=False)

    def emit(self, event: Any) -> None:
        if self.emit_event is not None:
            self.emit_event(event)

    def record_stopped_helper(self, event: Any) -> None:
        if self.on_stopped_helper_progress is not None:
            self.on_stopped_helper_progress(event)
        if self.emit_event is not None:
            self.emit_event(event)

    async def request_input(self, request: HumanInputRequest) -> HumanInputResponse:
        """Send ``request`` to the active handler, or stop cleanly if none is available."""
        if self.is_subagent:
            exc = SubagentQuestionRaised(request)
            self.pending_subagent_question = exc
            raise exc
        if self.handler is None:
            exc = AwaitingHumanInput(request)
            self.pending_unattended = exc
            raise exc
        try:
            with get_keep_awake_manager().pause_active():
                raw = self.handler(request)
                if inspect.isawaitable(raw):
                    res = await raw
                else:
                    res = raw
        except AwaitingHumanInput as exc:
            self.pending_unattended = exc
            raise
        if isinstance(res, HumanInputResponse):
            return res
        if isinstance(res, str):
            return HumanInputResponse(answer=res)
        raise TypeError(
            f"HumanInputHandler must return HumanInputResponse (got {type(res).__name__})."
        )


ACTIVE_HUMAN_INPUT_BRIDGE: ContextVar[HumanInputBridge | None] = ContextVar(
    "maverick_active_human_input_bridge", default=None
)

# Maps tool_call_id -> denial reason for sibling tool calls blocked because an
# exclusive interaction tool (ask_user / exit_plan_mode) was invoked in the same step.
ACTIVE_STEP_BLOCKED_CALLS: ContextVar[dict[str, str] | None] = ContextVar(
    "maverick_active_step_blocked_calls", default=None
)

PLAN_APPROVED_RESULT_PREFIX = "Plan approved"
APPROVED_PLAN_START = "<!-- maverick:approved_plan:start -->"
APPROVED_PLAN_END = "<!-- maverick:approved_plan:end -->"
_SUMMARY_V1_MARKER = "<!-- maverick:summary:v1 -->"

_SUMMARY_SECTION_HEADERS: frozenset[str] = frozenset(
    {
        "## Todo list",
        "## Approved plan",
        "## Original goal",
        "## Current task",
        "## Earlier user requests",
        "## Working state",
        "## History summary",
    }
)


def _is_compaction_summary_text(text: str) -> bool:
    """Return True only when ``text`` looks like a real Mel compaction summary block."""
    stripped = text.lstrip()
    return stripped.startswith(_SUMMARY_V1_MARKER) or (
        stripped.startswith("[PINNED MEMORY") and _SUMMARY_V1_MARKER in stripped
    )


def extract_approved_plan_from_transcript(messages: list[Any]) -> str:
    """Extract the latest approved plan from TranscriptMessages (tool calls or summary).

    Only extracts from:
    1. ``messages[0]`` when it is a real compaction summary block (ignoring any
       user-pasted text containing ``## Approved plan`` in regular prompts), and
    2. Actual ``exit_plan_mode`` tool calls whose return starts with
       :data:`PLAN_APPROVED_RESULT_PREFIX`.
    """
    plan_by_call_id: dict[str, str] = {}
    latest_approved = ""

    for msg_idx, msg in enumerate(messages):
        role = getattr(msg, "role", None)
        parts = getattr(msg, "parts", ())
        if role == "response":
            for part in parts:
                if getattr(part, "tool_name", None) == "exit_plan_mode":
                    cid = str(getattr(part, "tool_call_id", "") or "")
                    raw_args = getattr(part, "args", None)
                    plan_val = _extract_plan_arg(raw_args)
                    if cid and plan_val:
                        plan_by_call_id[cid] = plan_val
        elif role == "request":
            for part in parts:
                part_cls = type(part).__name__
                if part_cls == "ToolResultItem" and (
                    getattr(part, "tool_name", None) == "exit_plan_mode"
                ):
                    cid = str(getattr(part, "tool_call_id", "") or "")
                    content = str(getattr(part, "content", "") or "")
                    if (
                        content.startswith(PLAN_APPROVED_RESULT_PREFIX)
                        and cid in plan_by_call_id
                    ):
                        latest_approved = plan_by_call_id[cid]
                elif msg_idx == 0 and part_cls in {"TextItem", "UserPromptItem"}:
                    text = str(getattr(part, "content", "") or "")
                    if _is_compaction_summary_text(text):
                        from_summary = _extract_approved_plan_from_summary_text(text)
                        if from_summary:
                            latest_approved = from_summary
    return latest_approved


def _extract_plan_arg(raw_args: Any) -> str:
    if isinstance(raw_args, dict):
        val = raw_args.get("plan")
        return val.strip() if isinstance(val, str) else ""
    if isinstance(raw_args, str):
        try:
            parsed = json.loads(raw_args)
            if isinstance(parsed, dict) and isinstance(parsed.get("plan"), str):
                return parsed["plan"].strip()
        except (ValueError, TypeError):
            return ""
    return ""


def _extract_approved_plan_from_summary_text(text: str) -> str:
    # Only recognize Mel's delimited ## Approved plan block (placed before ## Original goal),
    # so headings inside the plan never truncate it and pasted text is never mistaken for one.
    plan_hdr_prefix = f"## Approved plan\n{APPROVED_PLAN_START}\n"
    ph_idx = text.find(plan_hdr_prefix)
    if ph_idx == -1:
        return ""
    goal_idx = text.find("\n## Original goal\n")
    if goal_idx != -1 and ph_idx > goal_idx:
        return ""
    after_start = ph_idx + len(plan_hdr_prefix)
    e_idx = text.find(APPROVED_PLAN_END, after_start)
    if e_idx == -1:
        return ""
    return text[after_start:e_idx].strip()
