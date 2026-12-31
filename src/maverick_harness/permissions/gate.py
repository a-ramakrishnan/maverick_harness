"""Permission gate wrappers and audit decision recording (M3)."""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import Awaitable, Callable
from contextvars import ContextVar
from dataclasses import dataclass
from functools import wraps
from pathlib import Path
from typing import Any, Literal

from pydantic_ai import RunContext

from maverick_harness.context.compaction import redact_structure
from maverick_harness.harness.events import (
    PermissionDecider,
    PermissionDecision,
    PermissionOutcome,
)
from maverick_harness.harness.interaction import ACTIVE_STEP_BLOCKED_CALLS
from maverick_harness.harness.keep_awake import get_keep_awake_manager
from maverick_harness.permissions.evaluators import PolicyResult
from maverick_harness.permissions.policy import Decision, PermissionPolicy
from maverick_harness.tools.files import preflight_edit_file

ApprovalString = Literal[
    "allow_once",
    "allow_session",
    "allow_project",
    "allow_git_viewing_session",
    "deny",
]


@dataclass(frozen=True)
class PermissionCheckResult:
    """Structured outcome of evaluating (and optionally prompting for) a tool call."""

    allowed: bool
    outcome: PermissionOutcome
    denial_message: str | None = None
    once_only: bool = False
    source: str = ""
    reason: str = ""


@dataclass(frozen=True)
class ApprovalReply:
    """Rich approval outcome returned by built-in UI/ACP approvers when requested."""

    decision: Literal[
        "allow_once",
        "allow_session",
        "allow_project",
        "allow_git_viewing_session",
        "deny",
        "session_allow",
        "unattended",
    ]
    decided_by: PermissionDecider = "user"
    source_override: str | None = None
    reason_override: str | None = None

    def __bool__(self) -> bool:
        return self.decision not in {"deny", "unattended"}


ApprovalResult = bool | ApprovalString | ApprovalReply
Approver = Callable[..., ApprovalResult | Awaitable[ApprovalResult]]
DecisionCallback = Callable[[PermissionDecision], None]

# Active per-task decision sink & agent name set by HarnessRunner.run_turn so
# shared toolsets (e.g. MCP servers across parent + delegated subagents) record
# decisions onto the exact active agent's event stream without race conditions.
ACTIVE_DECISION_CONTEXT: ContextVar[tuple[DecisionCallback, str] | None] = ContextVar(
    "maverick_active_decision_context", default=None
)
# Active tool_call_id bound while a gated tool executes so tools that self-truncate
# (run_bash, web_fetch) can store their full output under the exact tool_call_id.
ACTIVE_TOOL_CALL_ID: ContextVar[str] = ContextVar(
    "maverick_active_tool_call_id", default=""
)
# Active per-turn live tool output sink bound by HarnessRunner ONLY for parent
# live-stage turns (never subagents or verify) so `run_bash` streams chunks tied
# to its tool_call_id (M50 PR 1B).
ToolOutputCallback = Callable[[str, Literal["stdout", "stderr"], str], None]
ACTIVE_TOOL_OUTPUT_CALLBACK: ContextVar[ToolOutputCallback | None] = ContextVar(
    "maverick_active_tool_output_callback", default=None
)


def _approver_kwarg_support(approver: Approver) -> tuple[bool, bool]:
    try:
        params = inspect.signature(approver).parameters
    except (TypeError, ValueError):
        return False, False
    has_var_kw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
    return (
        "policy_result" in params or has_var_kw,
        "return_decision" in params or has_var_kw,
    )


def _call_approver(
    approver: Approver,
    tool_name: str,
    kwargs: dict[str, Any],
    result: PolicyResult,
) -> ApprovalResult | Awaitable[ApprovalResult]:
    accepts_policy, accepts_return_decision = _approver_kwarg_support(approver)
    call_kwargs: dict[str, Any] = {}
    if accepts_policy:
        call_kwargs["policy_result"] = result
    if accepts_return_decision:
        call_kwargs["return_decision"] = True
    if call_kwargs:
        return approver(tool_name, kwargs, **call_kwargs)
    return approver(tool_name, kwargs)


def _normalize_approver_result(
    raw: ApprovalResult,
) -> tuple[bool, PermissionOutcome, PermissionDecider, str | None, str | None]:
    if isinstance(raw, ApprovalReply):
        if raw.decision == "session_allow":
            return (
                True,
                "allowed_auto",
                raw.decided_by,
                raw.source_override or "session_allow_zed",
                raw.reason_override,
            )
        if raw.decision == "allow_project":
            return (
                True,
                "approved_session",
                raw.decided_by,
                raw.source_override or "project_allowlist",
                raw.reason_override or "Allowed for this project",
            )
        if raw.decision == "allow_git_viewing_session":
            return (
                True,
                "approved_session",
                raw.decided_by,
                raw.source_override or "git_viewing_session",
                raw.reason_override or "Allowed Git viewing commands in this session",
            )
        if raw.decision == "allow_session":
            return (
                True,
                "approved_session",
                raw.decided_by,
                raw.source_override,
                raw.reason_override,
            )
        if raw.decision == "allow_once":
            return (
                True,
                "approved_once",
                raw.decided_by,
                raw.source_override,
                raw.reason_override,
            )
        if raw.decision == "unattended":
            return (
                False,
                "denied_unattended",
                "unattended",
                raw.source_override,
                raw.reason_override,
            )
        return (
            False,
            "rejected",
            raw.decided_by,
            raw.source_override,
            raw.reason_override,
        )
    if isinstance(raw, str):
        norm = raw.strip().lower()
        if norm == "allow_project":
            return (
                True,
                "approved_session",
                "user",
                "project_allowlist",
                "Allowed for this project",
            )
        if norm == "allow_git_viewing_session":
            return (
                True,
                "approved_session",
                "user",
                "git_viewing_session",
                "Allowed Git viewing commands in this session",
            )
        if norm == "allow_session":
            return True, "approved_session", "user", None, None
        if norm == "allow_once":
            return True, "approved_once", "user", None, None
        if norm == "deny":
            return False, "rejected", "user", None, None
    if bool(raw):
        return True, "approved_once", "user", None, None
    return False, "rejected", "user", None, None


def _emit_decision(
    *,
    tool_name: str,
    tool_call_id: str,
    kwargs: dict[str, Any],
    result: PolicyResult,
    outcome: PermissionOutcome,
    decided_by: PermissionDecider,
    on_decision: DecisionCallback | None,
    agent_name: str,
    source_override: str | None = None,
    reason_override: str | None = None,
) -> None:
    active_ctx = ACTIVE_DECISION_CONTEXT.get()
    sink = on_decision or (active_ctx[0] if active_ctx is not None else None)
    if sink is None:
        return
    resolved_agent = agent_name or (active_ctx[1] if active_ctx is not None else "")
    redacted_args = redact_structure(dict(kwargs))
    if not isinstance(redacted_args, dict):
        redacted_args = {}
    sink(
        PermissionDecision(
            tool_name=tool_name,
            tool_call_id=tool_call_id,
            args=redacted_args,
            risk_class=result.risk_class.value,
            outcome=outcome,
            source=source_override or result.source,
            reason=reason_override if reason_override is not None else result.reason,
            decided_by=decided_by,
            agent_name=resolved_agent,
        )
    )


def _preflight_edit_before_ask(
    tool_name: str,
    kwargs: dict[str, Any],
    policy: PermissionPolicy,
    *,
    workspace_root: Path | None = None,
    allow_outside_workspace: bool | None = None,
) -> str | None:
    """Validate ``edit_file`` before prompting so impossible edits fail without asking (F149)."""
    if tool_name != "edit_file":
        return None
    root = workspace_root if workspace_root is not None else policy.workspace_root
    if root is None:
        return None
    allow_outside = (
        policy.container_mode
        if allow_outside_workspace is None
        else allow_outside_workspace
    )
    return preflight_edit_file(
        kwargs,
        workspace_root=root,
        allow_outside_workspace=allow_outside,
    )


def _check_permission_sync_result(
    tool_name: str,
    kwargs: dict[str, Any],
    policy: PermissionPolicy,
    approver: Approver | None,
    *,
    tool_call_id: str = "",
    on_decision: DecisionCallback | None = None,
    agent_name: str = "",
    pending_write: Any = None,
    workspace_root: Path | None = None,
    allow_outside_workspace: bool | None = None,
) -> PermissionCheckResult:
    """Evaluate a tool call synchronously and return a structured PermissionCheckResult."""
    blocked_map = ACTIVE_STEP_BLOCKED_CALLS.get()
    if blocked_map is not None and tool_call_id and tool_call_id in blocked_map:
        reason = blocked_map[tool_call_id]
        blocked_result = PolicyResult(
            decision=Decision.DENY,
            risk_class=policy.classify(tool_name),
            source="exclusive_interaction_step",
            reason=reason,
        )
        _emit_decision(
            tool_name=tool_name,
            tool_call_id=tool_call_id,
            kwargs=kwargs,
            result=blocked_result,
            outcome="denied_rule",
            decided_by="policy",
            on_decision=on_decision,
            agent_name=agent_name,
        )
        return PermissionCheckResult(
            allowed=False,
            outcome="denied_rule",
            denial_message=reason,
            once_only=False,
            source="exclusive_interaction_step",
            reason=reason,
        )
    result = policy.evaluate_detailed(
        tool_name, kwargs, allow_project_commands=(approver is not None)
    )

    if result.decision is Decision.DENY:
        _emit_decision(
            tool_name=tool_name,
            tool_call_id=tool_call_id,
            kwargs=kwargs,
            result=result,
            outcome="denied_rule",
            decided_by="policy",
            on_decision=on_decision,
            agent_name=agent_name,
        )
        return PermissionCheckResult(
            allowed=False,
            outcome="denied_rule",
            denial_message=f"Permission denied for '{tool_name}': {result.reason}",
            once_only=result.once_only,
            source=result.source,
            reason=result.reason,
        )

    if result.decision is Decision.ASK:
        if approver is None:
            _emit_decision(
                tool_name=tool_name,
                tool_call_id=tool_call_id,
                kwargs=kwargs,
                result=result,
                outcome="denied_unattended",
                decided_by="unattended",
                on_decision=on_decision,
                agent_name=agent_name,
            )
            if result.once_only:
                msg = (
                    f"Permission denied for '{tool_name}': {result.reason} "
                    "(unattended runs cannot approve once-only policy prompts)."
                )
            else:
                msg = (
                    f"Permission denied for '{tool_name}': approval required "
                    "but running non-interactively without --auto-approve."
                )
            return PermissionCheckResult(
                allowed=False,
                outcome="denied_unattended",
                denial_message=msg,
                once_only=result.once_only,
                source=result.source,
                reason=result.reason,
            )
        tracker = policy.provenance_tracker
        if tool_name == "edit_file" and tracker is not None:
            waited = tracker.wait_for_earlier_pending_writes_for_path_sync(
                kwargs.get("path"),
                before_entry=pending_write,
            )
            if waited:
                result = policy.evaluate_detailed(
                    tool_name, kwargs, allow_project_commands=(approver is not None)
                )
                if result.decision is Decision.DENY:
                    _emit_decision(
                        tool_name=tool_name,
                        tool_call_id=tool_call_id,
                        kwargs=kwargs,
                        result=result,
                        outcome="denied_rule",
                        decided_by="policy",
                        on_decision=on_decision,
                        agent_name=agent_name,
                    )
                    return PermissionCheckResult(
                        allowed=False,
                        outcome="denied_rule",
                        denial_message=f"Permission denied for '{tool_name}': {result.reason}",
                        once_only=result.once_only,
                        source=result.source,
                        reason=result.reason,
                    )
                if result.decision is Decision.ALLOW:
                    _emit_decision(
                        tool_name=tool_name,
                        tool_call_id=tool_call_id,
                        kwargs=kwargs,
                        result=result,
                        outcome="allowed_auto",
                        decided_by="policy",
                        on_decision=on_decision,
                        agent_name=agent_name,
                    )
                    return PermissionCheckResult(
                        allowed=True,
                        outcome="allowed_auto",
                        denial_message=None,
                        once_only=result.once_only,
                        source=result.source,
                        reason=result.reason,
                    )
        preflight_err = _preflight_edit_before_ask(
            tool_name,
            kwargs,
            policy,
            workspace_root=workspace_root,
            allow_outside_workspace=allow_outside_workspace,
        )
        if preflight_err is not None:
            return PermissionCheckResult(
                allowed=False,
                outcome="denied_rule",
                denial_message=preflight_err,
                once_only=False,
                source="edit_preflight",
                reason=preflight_err,
            )
        if pending_write is not None and tracker is not None:
            tracker.set_pending_write_awaiting_approval(pending_write, True)
        try:
            with get_keep_awake_manager().pause_active():
                raw_answer = _call_approver(approver, tool_name, kwargs, result)
            if inspect.isawaitable(raw_answer):
                raise TypeError(
                    "Async approver cannot be used in a synchronous tool wrapper."
                )
        finally:
            if pending_write is not None and tracker is not None:
                tracker.set_pending_write_awaiting_approval(pending_write, False)
        allowed, outcome, decided_by, src_ov, reason_ov = _normalize_approver_result(
            raw_answer
        )
        _emit_decision(
            tool_name=tool_name,
            tool_call_id=tool_call_id,
            kwargs=kwargs,
            result=result,
            outcome=outcome,
            decided_by=decided_by,
            on_decision=on_decision,
            agent_name=agent_name,
            source_override=src_ov,
            reason_override=reason_ov,
        )
        if not allowed:
            if outcome == "denied_unattended":
                if result.once_only:
                    msg = (
                        f"Permission denied for '{tool_name}': {result.reason} "
                        "(unattended runs cannot approve once-only policy prompts)."
                    )
                else:
                    msg = (
                        f"Permission denied for '{tool_name}': approval required "
                        "but running non-interactively without --auto-approve."
                    )
            else:
                msg = (
                    f"Permission denied: user rejected '{tool_name}'. "
                    "Ask the user how they would like to proceed or choose a safer approach."
                )
            return PermissionCheckResult(
                allowed=False,
                outcome=outcome,
                denial_message=msg,
                once_only=result.once_only,
                source=src_ov or result.source,
                reason=reason_ov or result.reason,
            )
        return PermissionCheckResult(
            allowed=True,
            outcome=outcome,
            denial_message=None,
            once_only=result.once_only,
            source=src_ov or result.source,
            reason=reason_ov or result.reason,
        )

    if tool_name == "edit_file" and policy.provenance_tracker is not None:
        policy.provenance_tracker.wait_for_earlier_pending_writes_for_path_sync(
            kwargs.get("path"),
            before_entry=pending_write,
        )
    _emit_decision(
        tool_name=tool_name,
        tool_call_id=tool_call_id,
        kwargs=kwargs,
        result=result,
        outcome="allowed_auto",
        decided_by="policy",
        on_decision=on_decision,
        agent_name=agent_name,
    )
    return PermissionCheckResult(
        allowed=True,
        outcome="allowed_auto",
        denial_message=None,
        once_only=result.once_only,
        source=result.source,
        reason=result.reason,
    )


def _check_permission_sync(
    tool_name: str,
    kwargs: dict[str, Any],
    policy: PermissionPolicy,
    approver: Approver | None,
    *,
    tool_call_id: str = "",
    on_decision: DecisionCallback | None = None,
    agent_name: str = "",
    pending_write: Any = None,
    workspace_root: Path | None = None,
    allow_outside_workspace: bool | None = None,
) -> str | None:
    """Return a denial message string if blocked, or None if execution is allowed."""
    res = _check_permission_sync_result(
        tool_name=tool_name,
        kwargs=kwargs,
        policy=policy,
        approver=approver,
        tool_call_id=tool_call_id,
        on_decision=on_decision,
        agent_name=agent_name,
        pending_write=pending_write,
        workspace_root=workspace_root,
        allow_outside_workspace=allow_outside_workspace,
    )
    return res.denial_message


async def check_permission_async(
    tool_name: str,
    kwargs: dict[str, Any],
    policy: PermissionPolicy,
    approver: Approver | None,
    *,
    precomputed: PolicyResult | None = None,
    tool_call_id: str = "",
    on_decision: DecisionCallback | None = None,
    agent_name: str = "",
    pending_write: Any = None,
    workspace_root: Path | None = None,
    allow_outside_workspace: bool | None = None,
) -> PermissionCheckResult:
    """Evaluate a tool call against ``policy`` (prompting ``approver`` if needed).

    Emits the M3 ``PermissionDecision`` audit record and returns a structured
    :class:`PermissionCheckResult` so callers never need to parse denial strings.
    """
    blocked_map = ACTIVE_STEP_BLOCKED_CALLS.get()
    if blocked_map is not None and tool_call_id and tool_call_id in blocked_map:
        reason = blocked_map[tool_call_id]
        blocked_result = PolicyResult(
            decision=Decision.DENY,
            risk_class=policy.classify(tool_name),
            source="exclusive_interaction_step",
            reason=reason,
        )
        _emit_decision(
            tool_name=tool_name,
            tool_call_id=tool_call_id,
            kwargs=kwargs,
            result=blocked_result,
            outcome="denied_rule",
            decided_by="policy",
            on_decision=on_decision,
            agent_name=agent_name,
        )
        return PermissionCheckResult(
            allowed=False,
            outcome="denied_rule",
            denial_message=reason,
            once_only=False,
            source="exclusive_interaction_step",
            reason=reason,
        )
    result = (
        precomputed
        if precomputed is not None
        else policy.evaluate_detailed(tool_name, kwargs)
    )

    if result.decision is Decision.DENY:
        _emit_decision(
            tool_name=tool_name,
            tool_call_id=tool_call_id,
            kwargs=kwargs,
            result=result,
            outcome="denied_rule",
            decided_by="policy",
            on_decision=on_decision,
            agent_name=agent_name,
        )
        return PermissionCheckResult(
            allowed=False,
            outcome="denied_rule",
            denial_message=f"Permission denied for '{tool_name}': {result.reason}",
            once_only=result.once_only,
            source=result.source,
            reason=result.reason,
        )

    if result.decision is Decision.ASK:
        if approver is None:
            _emit_decision(
                tool_name=tool_name,
                tool_call_id=tool_call_id,
                kwargs=kwargs,
                result=result,
                outcome="denied_unattended",
                decided_by="unattended",
                on_decision=on_decision,
                agent_name=agent_name,
            )
            if result.once_only:
                msg = (
                    f"Permission denied for '{tool_name}': {result.reason} "
                    "(unattended runs cannot approve once-only policy prompts)."
                )
            else:
                msg = (
                    f"Permission denied for '{tool_name}': approval required "
                    "but running non-interactively without --auto-approve."
                )
            return PermissionCheckResult(
                allowed=False,
                outcome="denied_unattended",
                denial_message=msg,
                once_only=result.once_only,
                source=result.source,
                reason=result.reason,
            )
        tracker = policy.provenance_tracker
        if tool_name == "edit_file" and tracker is not None:
            waited = await tracker.wait_for_earlier_pending_writes_for_path(
                kwargs.get("path"),
                before_entry=pending_write,
            )
            if waited and precomputed is None:
                result = policy.evaluate_detailed(
                    tool_name, kwargs, allow_project_commands=(approver is not None)
                )
                if result.decision is Decision.DENY:
                    _emit_decision(
                        tool_name=tool_name,
                        tool_call_id=tool_call_id,
                        kwargs=kwargs,
                        result=result,
                        outcome="denied_rule",
                        decided_by="policy",
                        on_decision=on_decision,
                        agent_name=agent_name,
                    )
                    return PermissionCheckResult(
                        allowed=False,
                        outcome="denied_rule",
                        denial_message=f"Permission denied for '{tool_name}': {result.reason}",
                        once_only=result.once_only,
                        source=result.source,
                        reason=result.reason,
                    )
                if result.decision is Decision.ALLOW:
                    _emit_decision(
                        tool_name=tool_name,
                        tool_call_id=tool_call_id,
                        kwargs=kwargs,
                        result=result,
                        outcome="allowed_auto",
                        decided_by="policy",
                        on_decision=on_decision,
                        agent_name=agent_name,
                    )
                    return PermissionCheckResult(
                        allowed=True,
                        outcome="allowed_auto",
                        denial_message=None,
                        once_only=result.once_only,
                        source=result.source,
                        reason=result.reason,
                    )
        preflight_err = _preflight_edit_before_ask(
            tool_name,
            kwargs,
            policy,
            workspace_root=workspace_root,
            allow_outside_workspace=allow_outside_workspace,
        )
        if preflight_err is not None:
            return PermissionCheckResult(
                allowed=False,
                outcome="denied_rule",
                denial_message=preflight_err,
                once_only=False,
                source="edit_preflight",
                reason=preflight_err,
            )
        if pending_write is not None and tracker is not None:
            tracker.set_pending_write_awaiting_approval(pending_write, True)
        try:
            with get_keep_awake_manager().pause_active():
                raw_answer = _call_approver(approver, tool_name, kwargs, result)
                if inspect.isawaitable(raw_answer):
                    raw_answer = await raw_answer
        finally:
            if pending_write is not None and tracker is not None:
                tracker.set_pending_write_awaiting_approval(pending_write, False)
        allowed, outcome, decided_by, src_ov, reason_ov = _normalize_approver_result(
            raw_answer
        )
        _emit_decision(
            tool_name=tool_name,
            tool_call_id=tool_call_id,
            kwargs=kwargs,
            result=result,
            outcome=outcome,
            decided_by=decided_by,
            on_decision=on_decision,
            agent_name=agent_name,
            source_override=src_ov,
            reason_override=reason_ov,
        )
        if not allowed:
            if outcome == "denied_unattended":
                if result.once_only:
                    msg = (
                        f"Permission denied for '{tool_name}': {result.reason} "
                        "(unattended runs cannot approve once-only policy prompts)."
                    )
                else:
                    msg = (
                        f"Permission denied for '{tool_name}': approval required "
                        "but running non-interactively without --auto-approve."
                    )
            else:
                msg = (
                    f"Permission denied: user rejected '{tool_name}'. "
                    "Ask the user how they would like to proceed or choose a safer approach."
                )
            return PermissionCheckResult(
                allowed=False,
                outcome=outcome,
                denial_message=msg,
                once_only=result.once_only,
                source=src_ov or result.source,
                reason=reason_ov or result.reason,
            )
        return PermissionCheckResult(
            allowed=True,
            outcome=outcome,
            denial_message=None,
            once_only=result.once_only,
            source=src_ov or result.source,
            reason=reason_ov or result.reason,
        )

    if tool_name == "edit_file" and policy.provenance_tracker is not None:
        await policy.provenance_tracker.wait_for_earlier_pending_writes_for_path(
            kwargs.get("path"),
            before_entry=pending_write,
        )
    _emit_decision(
        tool_name=tool_name,
        tool_call_id=tool_call_id,
        kwargs=kwargs,
        result=result,
        outcome="allowed_auto",
        decided_by="policy",
        on_decision=on_decision,
        agent_name=agent_name,
    )
    return PermissionCheckResult(
        allowed=True,
        outcome="allowed_auto",
        denial_message=None,
        once_only=result.once_only,
        source=result.source,
        reason=result.reason,
    )


async def _check_permission_async(
    tool_name: str,
    kwargs: dict[str, Any],
    policy: PermissionPolicy,
    approver: Approver | None,
    *,
    precomputed: PolicyResult | None = None,
    tool_call_id: str = "",
    on_decision: DecisionCallback | None = None,
    agent_name: str = "",
    pending_write: Any = None,
) -> str | None:
    """Async version of _check_permission supporting both sync and async approvers."""
    res = await check_permission_async(
        tool_name,
        kwargs,
        policy,
        approver,
        precomputed=precomputed,
        tool_call_id=tool_call_id,
        on_decision=on_decision,
        agent_name=agent_name,
        pending_write=pending_write,
    )
    return res.denial_message


def _format_denied_write_reason(denied_by: str) -> str:
    if denied_by == "rule":
        return "blocked by Mel's permission rules"
    if denied_by == "unattended":
        return "denied because this run is unattended and cannot ask for approval"
    return "denied by the user"


def _denied_by_from_outcome(
    outcome: PermissionOutcome,
) -> Literal["user", "rule", "unattended"]:
    if outcome == "denied_rule":
        return "rule"
    if outcome == "denied_unattended":
        return "unattended"
    return "user"


def _check_denied_pending_writes_for_bash(
    kwargs: dict[str, Any],
    policy: PermissionPolicy,
    *,
    tool_call_id: str = "",
    on_decision: DecisionCallback | None = None,
    agent_name: str = "",
) -> str | None:
    """Block a same-step ``run_bash`` if a file write it references was denied (F143/F147)."""
    tracker = policy.provenance_tracker
    if tracker is None:
        return None
    command = str(kwargs.get("command", ""))
    workdir = str(kwargs.get("workdir", "."))
    denied_refs = tracker.denied_pending_writes_detailed_for_command(
        command, workdir=workdir
    )
    if not denied_refs:
        return None
    if len(denied_refs) == 1:
        display_path, _origin, denied_by = denied_refs[0]
        why = _format_denied_write_reason(denied_by)
        msg = (
            f"Command not run: the write to '{display_path}' was {why}, "
            "so the file was not written."
        )
    else:
        reasons = {who for _, _, who in denied_refs}
        if len(reasons) == 1:
            why = _format_denied_write_reason(next(iter(reasons)))
            names = ", ".join(f"'{p}'" for p, _, _ in denied_refs)
            msg = (
                f"Command not run: the writes to {names} were {why}, "
                "so those files were not written."
            )
        else:
            parts = ", ".join(
                f"'{p}' ({_format_denied_write_reason(who)})"
                for p, _, who in denied_refs
            )
            msg = (
                f"Command not run: required file writes did not happen ({parts}), "
                "so those files were not written."
            )
    blocked_result = PolicyResult(
        decision=Decision.DENY,
        risk_class=policy.classify("run_bash"),
        source="denied_pending_write",
        reason=msg,
    )
    _emit_decision(
        tool_name="run_bash",
        tool_call_id=tool_call_id,
        kwargs=kwargs,
        result=blocked_result,
        outcome="denied_rule",
        decided_by="policy",
        on_decision=on_decision,
        agent_name=agent_name,
    )
    return msg


def _is_write_result_error(result: Any) -> bool:
    text = str(result or "").lstrip()
    return text.startswith(("Error:", "Permission denied", "Denied:", "Blocked:"))


def _sync_tracker_warnings(policy: PermissionPolicy) -> None:
    tracker = policy.provenance_tracker
    if tracker is None or not tracker.warnings:
        return
    for w in tracker.warnings:
        if w not in policy.warnings:
            policy.warnings.append(w)


def _record_provenance_after_tool(
    tool_name: str,
    kwargs: dict[str, Any],
    result: Any,
    policy: PermissionPolicy,
    *,
    pre_snapshot: Any = None,
    tool_call_id: str = "",
    agent_name: str = "",
) -> None:
    tracker = policy.provenance_tracker
    if tracker is None:
        return
    active_ctx = ACTIVE_DECISION_CONTEXT.get()
    resolved_agent = agent_name or (active_ctx[1] if active_ctx is not None else "")
    if tool_name in {"write_file", "edit_file"}:
        if _is_write_result_error(result):
            return
        raw_path = kwargs.get("path")
        if isinstance(raw_path, str) and raw_path.strip():
            tracker.record_path(
                raw_path,
                origin=tool_name,
                tool_call_id=tool_call_id,
                agent_name=resolved_agent,
            )
    elif tool_name == "run_bash":
        command = str(kwargs.get("command", ""))
        workdir = str(kwargs.get("workdir", "."))
        tracker.record_bash_effects(
            command,
            workdir=workdir,
            pre_snapshot=pre_snapshot,
            tool_call_id=tool_call_id,
            agent_name=resolved_agent,
        )
    _sync_tracker_warnings(policy)


def _attach_ctx_signature(
    wrapper: Callable[..., Any], tool_fn: Callable[..., Any]
) -> None:
    sig = inspect.signature(tool_fn)
    ctx_param = inspect.Parameter(
        "ctx",
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
        annotation=RunContext[Any],
    )
    wrapper.__signature__ = sig.replace(  # type: ignore[attr-defined]
        parameters=[ctx_param, *sig.parameters.values()]
    )
    orig_ann = dict(getattr(tool_fn, "__annotations__", {}))
    wrapper.__annotations__ = {"ctx": RunContext[Any], **orig_ann}


def wrap_tool_with_permission(
    tool_fn: Callable[..., Any],
    policy: PermissionPolicy,
    approver: Approver | None = None,
    on_late_result: Callable[[str, dict[str, Any], Any], None] | None = None,
    *,
    on_decision: DecisionCallback | None = None,
    agent_name: str = "",
    takes_ctx: bool = False,
    workspace_root: Path | None = None,
) -> Callable[..., Any]:
    """Wrap a sync or async tool function so every call passes through PermissionPolicy first."""
    is_async_tool = inspect.iscoroutinefunction(tool_fn)
    is_async_approver = approver is not None and inspect.iscoroutinefunction(approver)
    tool_ws_root: Path | None = getattr(tool_fn, "_mel_workspace_root", None)
    is_builtin_edit = bool(getattr(tool_fn, "_mel_builtin_edit_file", False))
    tool_allow_outside: bool | None = getattr(
        tool_fn, "_mel_allow_outside_workspace", None
    )

    def _effective_edit_root() -> Path | None:
        if workspace_root is not None:
            return workspace_root
        if tool_ws_root is not None:
            return tool_ws_root
        if policy.workspace_root is not None:
            return policy.workspace_root
        if is_builtin_edit:
            return Path.cwd().resolve()
        return None

    if is_async_tool or is_async_approver:
        if takes_ctx:

            @wraps(tool_fn)
            async def gated_async_ctx_tool(
                ctx: RunContext[Any], *args: Any, **kwargs: Any
            ) -> Any:
                call_id = str(getattr(ctx, "tool_call_id", "") or "")
                tracker = policy.provenance_tracker
                pending_write = (
                    tracker.begin_pending_write(
                        kwargs.get("path"),
                        origin=tool_fn.__name__,
                        tool_call_id=call_id,
                    )
                    if (
                        tracker is not None
                        and tool_fn.__name__ in {"write_file", "edit_file"}
                    )
                    else None
                )
                write_denied = False
                write_denied_by: Literal["user", "rule", "unattended"] = "user"
                try:
                    if tracker is not None and tool_fn.__name__ == "run_bash":
                        await tracker.wait_for_pending_writes()
                        blocked_by_write = _check_denied_pending_writes_for_bash(
                            kwargs,
                            policy,
                            tool_call_id=call_id,
                            on_decision=on_decision,
                            agent_name=agent_name,
                        )
                        if blocked_by_write is not None:
                            return blocked_by_write
                    perm = await check_permission_async(
                        tool_fn.__name__,
                        kwargs,
                        policy,
                        approver,
                        tool_call_id=call_id,
                        on_decision=on_decision,
                        agent_name=agent_name,
                        pending_write=pending_write,
                        workspace_root=_effective_edit_root(),
                        allow_outside_workspace=tool_allow_outside,
                    )
                    if not perm.allowed:
                        if perm.source != "edit_preflight":
                            write_denied = True
                            write_denied_by = _denied_by_from_outcome(perm.outcome)
                        return perm.denial_message
                    pre_snap = (
                        tracker.snapshot_for_bash()
                        if (tool_fn.__name__ == "run_bash" and tracker is not None)
                        else None
                    )
                    _sync_tracker_warnings(policy)
                    call_tok = ACTIVE_TOOL_CALL_ID.set(call_id)
                    try:
                        if is_async_tool:
                            res = await tool_fn(*args, **kwargs)
                            _record_provenance_after_tool(
                                tool_fn.__name__,
                                kwargs,
                                res,
                                policy,
                                pre_snapshot=pre_snap,
                                tool_call_id=call_id,
                                agent_name=agent_name,
                            )
                            return res
                        fut = asyncio.ensure_future(
                            asyncio.to_thread(tool_fn, *args, **kwargs)
                        )
                        try:
                            res = await asyncio.shield(fut)
                            _record_provenance_after_tool(
                                tool_fn.__name__,
                                kwargs,
                                res,
                                policy,
                                pre_snapshot=pre_snap,
                                tool_call_id=call_id,
                                agent_name=agent_name,
                            )
                            return res
                        except asyncio.CancelledError:
                            if tool_fn.__name__ in {"write_file", "edit_file"}:
                                try:
                                    result = (
                                        await fut
                                    )  # the thread is already writing; let it land
                                except Exception as e:  # noqa: BLE001
                                    result = f"Error: {e}"
                                _record_provenance_after_tool(
                                    tool_fn.__name__,
                                    kwargs,
                                    result,
                                    policy,
                                    tool_call_id=call_id,
                                    agent_name=agent_name,
                                )
                                if on_late_result is not None:
                                    on_late_result(
                                        tool_fn.__name__, dict(kwargs), result
                                    )
                            raise
                    finally:
                        ACTIVE_TOOL_CALL_ID.reset(call_tok)
                finally:
                    if pending_write is not None and tracker is not None:
                        tracker.end_pending_write(
                            pending_write,
                            denied=write_denied,
                            denied_by=write_denied_by,
                        )

            _attach_ctx_signature(gated_async_ctx_tool, tool_fn)
            return gated_async_ctx_tool

        @wraps(tool_fn)
        async def gated_async_tool(*args: Any, **kwargs: Any) -> Any:
            tracker = policy.provenance_tracker
            pending_write = (
                tracker.begin_pending_write(kwargs.get("path"), origin=tool_fn.__name__)
                if (
                    tracker is not None
                    and tool_fn.__name__ in {"write_file", "edit_file"}
                )
                else None
            )
            write_denied = False
            write_denied_by: Literal["user", "rule", "unattended"] = "user"
            try:
                if tracker is not None and tool_fn.__name__ == "run_bash":
                    await tracker.wait_for_pending_writes()
                    blocked_by_write = _check_denied_pending_writes_for_bash(
                        kwargs,
                        policy,
                        on_decision=on_decision,
                        agent_name=agent_name,
                    )
                    if blocked_by_write is not None:
                        return blocked_by_write
                perm = await check_permission_async(
                    tool_fn.__name__,
                    kwargs,
                    policy,
                    approver,
                    on_decision=on_decision,
                    agent_name=agent_name,
                    pending_write=pending_write,
                    workspace_root=_effective_edit_root(),
                    allow_outside_workspace=tool_allow_outside,
                )
                if not perm.allowed:
                    if perm.source != "edit_preflight":
                        write_denied = True
                        write_denied_by = _denied_by_from_outcome(perm.outcome)
                    return perm.denial_message
                pre_snap = (
                    tracker.snapshot_for_bash()
                    if (tool_fn.__name__ == "run_bash" and tracker is not None)
                    else None
                )
                _sync_tracker_warnings(policy)
                if is_async_tool:
                    res = await tool_fn(*args, **kwargs)
                    _record_provenance_after_tool(
                        tool_fn.__name__,
                        kwargs,
                        res,
                        policy,
                        pre_snapshot=pre_snap,
                        agent_name=agent_name,
                    )
                    return res
                fut = asyncio.ensure_future(asyncio.to_thread(tool_fn, *args, **kwargs))
                try:
                    res = await asyncio.shield(fut)
                    _record_provenance_after_tool(
                        tool_fn.__name__,
                        kwargs,
                        res,
                        policy,
                        pre_snapshot=pre_snap,
                        agent_name=agent_name,
                    )
                    return res
                except asyncio.CancelledError:
                    if tool_fn.__name__ in {"write_file", "edit_file"}:
                        try:
                            result = (
                                await fut
                            )  # the thread is already writing; let it land
                        except Exception as e:  # noqa: BLE001
                            result = f"Error: {e}"
                        _record_provenance_after_tool(
                            tool_fn.__name__,
                            kwargs,
                            result,
                            policy,
                            agent_name=agent_name,
                        )
                        if on_late_result is not None:
                            on_late_result(tool_fn.__name__, dict(kwargs), result)
                    raise
            finally:
                if pending_write is not None and tracker is not None:
                    tracker.end_pending_write(
                        pending_write,
                        denied=write_denied,
                        denied_by=write_denied_by,
                    )

        return gated_async_tool

    if takes_ctx:

        @wraps(tool_fn)
        def gated_ctx_tool(ctx: RunContext[Any], *args: Any, **kwargs: Any) -> Any:
            call_id = str(getattr(ctx, "tool_call_id", "") or "")
            tracker = policy.provenance_tracker
            pending_write = (
                tracker.begin_pending_write(
                    kwargs.get("path"),
                    origin=tool_fn.__name__,
                    tool_call_id=call_id,
                )
                if (
                    tracker is not None
                    and tool_fn.__name__ in {"write_file", "edit_file"}
                )
                else None
            )
            write_denied = False
            write_denied_by: Literal["user", "rule", "unattended"] = "user"
            try:
                if tracker is not None and tool_fn.__name__ == "run_bash":
                    tracker.wait_for_pending_writes_sync()
                    blocked_by_write = _check_denied_pending_writes_for_bash(
                        kwargs,
                        policy,
                        tool_call_id=call_id,
                        on_decision=on_decision,
                        agent_name=agent_name,
                    )
                    if blocked_by_write is not None:
                        return blocked_by_write
                perm = _check_permission_sync_result(
                    tool_name=tool_fn.__name__,
                    kwargs=kwargs,
                    policy=policy,
                    approver=approver,
                    tool_call_id=call_id,
                    on_decision=on_decision,
                    agent_name=agent_name,
                    pending_write=pending_write,
                    workspace_root=_effective_edit_root(),
                    allow_outside_workspace=tool_allow_outside,
                )
                if not perm.allowed:
                    if perm.source != "edit_preflight":
                        write_denied = True
                        write_denied_by = _denied_by_from_outcome(perm.outcome)
                    return perm.denial_message
                pre_snap = (
                    tracker.snapshot_for_bash()
                    if (tool_fn.__name__ == "run_bash" and tracker is not None)
                    else None
                )
                _sync_tracker_warnings(policy)
                call_tok = ACTIVE_TOOL_CALL_ID.set(call_id)
                try:
                    res = tool_fn(*args, **kwargs)
                    _record_provenance_after_tool(
                        tool_fn.__name__,
                        kwargs,
                        res,
                        policy,
                        pre_snapshot=pre_snap,
                        tool_call_id=call_id,
                        agent_name=agent_name,
                    )
                    return res
                finally:
                    ACTIVE_TOOL_CALL_ID.reset(call_tok)
            finally:
                if pending_write is not None and tracker is not None:
                    tracker.end_pending_write(
                        pending_write,
                        denied=write_denied,
                        denied_by=write_denied_by,
                    )

        _attach_ctx_signature(gated_ctx_tool, tool_fn)
        return gated_ctx_tool

    @wraps(tool_fn)
    def gated_tool(*args: Any, **kwargs: Any) -> Any:
        tracker = policy.provenance_tracker
        pending_write = (
            tracker.begin_pending_write(kwargs.get("path"), origin=tool_fn.__name__)
            if (tracker is not None and tool_fn.__name__ in {"write_file", "edit_file"})
            else None
        )
        write_denied = False
        write_denied_by: Literal["user", "rule", "unattended"] = "user"
        try:
            if tracker is not None and tool_fn.__name__ == "run_bash":
                tracker.wait_for_pending_writes_sync()
                blocked_by_write = _check_denied_pending_writes_for_bash(
                    kwargs,
                    policy,
                    on_decision=on_decision,
                    agent_name=agent_name,
                )
                if blocked_by_write is not None:
                    return blocked_by_write
            perm = _check_permission_sync_result(
                tool_name=tool_fn.__name__,
                kwargs=kwargs,
                policy=policy,
                approver=approver,
                on_decision=on_decision,
                agent_name=agent_name,
                pending_write=pending_write,
                workspace_root=_effective_edit_root(),
                allow_outside_workspace=tool_allow_outside,
            )
            if not perm.allowed:
                if perm.source != "edit_preflight":
                    write_denied = True
                    write_denied_by = _denied_by_from_outcome(perm.outcome)
                return perm.denial_message
            pre_snap = (
                tracker.snapshot_for_bash()
                if (tool_fn.__name__ == "run_bash" and tracker is not None)
                else None
            )
            _sync_tracker_warnings(policy)
            res = tool_fn(*args, **kwargs)
            _record_provenance_after_tool(
                tool_fn.__name__,
                kwargs,
                res,
                policy,
                pre_snapshot=pre_snap,
                agent_name=agent_name,
            )
            return res
        finally:
            if pending_write is not None and tracker is not None:
                tracker.end_pending_write(
                    pending_write,
                    denied=write_denied,
                    denied_by=write_denied_by,
                )

    return gated_tool
