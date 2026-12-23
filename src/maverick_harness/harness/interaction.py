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
    pending_unattended: AwaitingHumanInput | None = field(default=None, init=False)
    pending_subagent_question: SubagentQuestionRaised | None = field(
        default=None, init=False
    )
    preactivated_plan_mode_call_id: str = field(default="", init=False)
    preactivated_prev_mode: str = field(default="", init=False)

    def emit(self, event: Any) -> None:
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
        raw = self.handler(request)
        if inspect.isawaitable(raw):
            res = await raw
        else:
            res = raw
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


def extract_approved_plan_from_transcript(messages: list[Any]) -> str:
    """Extract the latest approved plan from TranscriptMessages (tool calls or summary)."""
    plan_by_call_id: dict[str, str] = {}
    latest_approved = ""

    for msg in messages:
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
                elif part_cls in {"TextItem", "UserPromptItem"}:
                    text = str(getattr(part, "content", "") or "")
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
    marker = "## Approved plan"
    idx = text.find(marker)
    if idx == -1:
        return ""
    after = text[idx + len(marker) :]
    lines = after.splitlines()
    start = 0
    while start < len(lines) and not lines[start].strip():
        start += 1
    captured: list[str] = []
    for line in lines[start:]:
        stripped = line.strip()
        if stripped in _SUMMARY_SECTION_HEADERS and stripped != marker:
            break
        captured.append(line)
    return "\n".join(captured).strip()
