"""Interactive tools: ``ask_user``, ``enter_plan_mode``, and ``exit_plan_mode`` (M39)."""

from __future__ import annotations

import re
from collections.abc import Awaitable, Callable
from typing import Any

from maverick_harness.harness.events import (
    PlanModeChanged,
    QuestionAnswered,
    QuestionAsked,
)
from maverick_harness.harness.interaction import (
    ACTIVE_HUMAN_INPUT_BRIDGE,
    MAX_OPTION_CHARS,
    MAX_PLAN_CHARS,
    MAX_QUESTION_CHARS,
    MAX_QUESTION_OPTIONS,
    PLAN_APPROVED_RESULT_PREFIX,
    AwaitingHumanInput,
    HumanInputRequest,
    PlanApprovalDecision,
    extract_approved_plan_from_transcript,
)
from maverick_harness.permissions.gate import ACTIVE_TOOL_CALL_ID

__all__ = [
    "PLAN_APPROVED_RESULT_PREFIX",
    "extract_approved_plan_from_transcript",
    "is_question_only_reply",
    "make_ask_user_tool",
    "make_plan_mode_tools",
    "resolve_plan_decision",
]


def _normalize_options(options: list[str] | None) -> tuple[list[str], str | None]:
    if options is None:
        return [], None
    if not isinstance(options, list):
        return [], "Error: options must be a list of strings."
    cleaned: list[str] = []
    seen: set[str] = set()
    for raw in options:
        if not isinstance(raw, str):
            return [], "Error: each option in ask_user must be a string."
        opt = raw.strip()
        if not opt:
            continue
        if len(opt) > MAX_OPTION_CHARS:
            return (
                [],
                f"Error: option exceeds {MAX_OPTION_CHARS} characters.",
            )
        key = opt.lower()
        if key not in seen:
            seen.add(key)
            cleaned.append(opt)
    if len(cleaned) > MAX_QUESTION_OPTIONS:
        return (
            [],
            (
                f"Error: ask_user accepts at most {MAX_QUESTION_OPTIONS} suggested options "
                f"(got {len(cleaned)}). Ask one focused question at a time."
            ),
        )
    return cleaned, None


def make_ask_user_tool() -> Callable[..., Awaitable[str]]:
    """Create the ``ask_user`` tool backed by :data:`ACTIVE_HUMAN_INPUT_BRIDGE`."""

    async def ask_user(
        question: str,
        options: list[str] | None = None,
    ) -> str:
        """Ask the user a single clarifying question and wait for their reply.

        Use this only when the user's answer will materially change the work.
        Ask one question at a time, optionally offering up to 4 concise suggested
        answers (the user can always type a custom reply).

        Args:
            question: The single clear question to ask the user.
            options: Up to 4 optional suggested answers.
        """
        q_text = (question or "").strip()
        if not q_text:
            return "Error: ask_user requires a non-empty question."
        if len(q_text) > MAX_QUESTION_CHARS:
            return (
                f"Error: question exceeds {MAX_QUESTION_CHARS} characters "
                f"(got {len(q_text)})."
            )
        norm_opts, opt_err = _normalize_options(options)
        if opt_err is not None:
            return opt_err

        call_id = ACTIVE_TOOL_CALL_ID.get()
        bridge = ACTIVE_HUMAN_INPUT_BRIDGE.get()
        agent_name = bridge.agent_name if bridge is not None else ""

        req = HumanInputRequest.new(
            kind="question",
            question=q_text,
            options=norm_opts,
            agent_name=agent_name,
            tool_call_id=call_id,
        )

        if bridge is None:
            raise AwaitingHumanInput(req)

        if bridge.is_subagent:
            await bridge.request_input(req)
            return ""

        bridge.emit(
            QuestionAsked(
                request_id=req.request_id,
                question=req.question,
                options=list(req.options),
                kind="question",
                tool_call_id=call_id,
                agent_name=agent_name,
            )
        )

        resp = await bridge.request_input(req)
        bridge.emit(
            QuestionAnswered(
                request_id=req.request_id,
                kind="question",
                answer=resp.answer,
                selected_option=resp.selected_option,
                answered_by=resp.answered_by,
                cancelled=resp.cancelled,
                tool_call_id=call_id,
                agent_name=agent_name,
            )
        )

        if resp.cancelled:
            return "User cancelled the question without answering."
        answer_text = (resp.answer or resp.selected_option or "").strip()
        if not answer_text:
            return "User submitted an empty answer."
        return f"User answered: {answer_text}"

    return ask_user


def make_plan_mode_tools() -> tuple[
    Callable[..., Awaitable[str]],
    Callable[..., Awaitable[str]],
]:
    """Create ``enter_plan_mode`` and ``exit_plan_mode`` tools for mutating main agents."""

    async def enter_plan_mode(reason: str = "") -> str:
        """Enter plan mode to explore and design a plan before editing any files.

        Use plan mode ONLY for large, multi-file, or risky work, or when the
        user explicitly asks for a plan. Do NOT enter plan mode for small,
        clear, or straightforward requests — inspect and implement them directly.

        While in plan mode, file writes/edits are refused, shell and MCP calls
        require approval every time, and only read-only subagents may run.
        When your plan is ready, call ``exit_plan_mode(plan=...)`` to submit it
        for approval rather than ending with only a plain text reply.

        Args:
            reason: Optional short note explaining why you are entering plan mode.
        """
        bridge = ACTIVE_HUMAN_INPUT_BRIDGE.get()
        if bridge is None or bridge.policy is None:
            return "Error: plan mode is unavailable in this execution context."
        if bridge.is_subagent:
            return "Error: subagents cannot enter or exit plan mode."

        policy = bridge.policy
        call_id = ACTIVE_TOOL_CALL_ID.get()
        was_preactivated = bool(
            bridge.preactivated_plan_mode_call_id
            and (not call_id or call_id == bridge.preactivated_plan_mode_call_id)
        )
        if was_preactivated:
            prev_mode = bridge.preactivated_prev_mode or policy.mode
            already_active = False
            bridge.preactivated_plan_mode_call_id = ""
            bridge.preactivated_prev_mode = ""
        else:
            prev_mode = policy.mode
            already_active = bool(policy.plan_mode)
            policy.enter_plan_mode(source="model")
        if not already_active:
            if bridge.on_plan_mode_changed is not None:
                bridge.on_plan_mode_changed(True)
            bridge.emit(
                PlanModeChanged(
                    active=True,
                    source="model",
                    previous_permission_mode=prev_mode,
                    permission_mode=policy.mode,
                    agent_name=bridge.agent_name,
                )
            )
        note = f" ({reason.strip()})" if reason and reason.strip() else ""
        if already_active:
            return (
                f"Already in plan mode{note}. File edits remain disabled until you call "
                "exit_plan_mode(plan=...) and the user approves your plan."
            )
        return (
            f"Entered plan mode{note}. File writes/edits are now refused, shell and MCP "
            "tools require approval every time, and only read-only subagents may run. "
            "Investigate the codebase and call exit_plan_mode(plan=...) when ready."
        )

    async def exit_plan_mode(plan: str, summary: str = "") -> str:
        """Submit your completed plan for user approval to leave plan mode and begin work.

        The user can approve (restoring the previous permission mode), approve with
        auto-accept edits, or reject with feedback (keeping you in plan mode).

        Args:
            plan: The concrete, step-by-step implementation plan in Markdown.
            summary: Optional one-line summary shown as the approval prompt title.
        """
        plan_text = (plan or "").strip()
        if not plan_text:
            return "Error: exit_plan_mode requires a non-empty plan."
        if len(plan_text) > MAX_PLAN_CHARS:
            return (
                f"Error: plan exceeds {MAX_PLAN_CHARS} characters "
                f"(got {len(plan_text)})."
            )

        bridge = ACTIVE_HUMAN_INPUT_BRIDGE.get()
        if bridge is None or bridge.policy is None:
            return "Error: plan mode is unavailable in this execution context."
        if bridge.is_subagent:
            return "Error: subagents cannot enter or exit plan mode."

        policy = bridge.policy
        if not policy.plan_mode:
            return "Error: not currently in plan mode. Call enter_plan_mode first."

        call_id = ACTIVE_TOOL_CALL_ID.get()
        prompt_title = (summary or "").strip() or "Review and approve this plan"
        req = HumanInputRequest.new(
            kind="plan_approval",
            question=prompt_title,
            options=("Approve", "Approve & auto-accept edits", "Reject with feedback"),
            plan=plan_text,
            agent_name=bridge.agent_name,
            tool_call_id=call_id,
        )

        bridge.emit(
            QuestionAsked(
                request_id=req.request_id,
                question=req.question,
                options=list(req.options),
                kind="plan_approval",
                plan=req.plan,
                tool_call_id=call_id,
                agent_name=bridge.agent_name,
            )
        )

        resp = await bridge.request_input(req)
        decision: PlanApprovalDecision = resolve_plan_decision(resp)

        bridge.emit(
            QuestionAnswered(
                request_id=req.request_id,
                kind="plan_approval",
                answer=resp.answer,
                selected_option=resp.selected_option,
                plan_decision=decision,
                answered_by=resp.answered_by,
                cancelled=resp.cancelled,
                tool_call_id=call_id,
                agent_name=bridge.agent_name,
            )
        )

        if resp.cancelled or decision == "reject":
            feedback = (resp.answer or "").strip()
            fb_line = f"\nUser feedback: {feedback}" if feedback else ""
            return (
                f"Plan rejected — remaining in plan mode.{fb_line}\n"
                "Revise the plan and call exit_plan_mode again when ready."
            )

        prev_mode = policy.mode
        restored_mode = policy.exit_plan_mode(decision)
        if bridge.on_plan_approved is not None:
            bridge.on_plan_approved(plan_text)
        if bridge.on_plan_mode_changed is not None:
            bridge.on_plan_mode_changed(False)
        bridge.emit(
            PlanModeChanged(
                active=False,
                source="plan_approved",
                previous_permission_mode=prev_mode,
                permission_mode=restored_mode,
                plan_summary=prompt_title,
                agent_name=bridge.agent_name,
            )
        )

        if decision == "approve_auto_edits" and restored_mode == "auto_edits":
            return (
                f"{PLAN_APPROVED_RESULT_PREFIX} with auto-accept edits enabled "
                "(permission mode is now 'auto_edits'; protected paths still require approval). "
                "Plan mode is now off. Begin executing the approved plan in this turn."
            )
        return (
            f"{PLAN_APPROVED_RESULT_PREFIX}. Plan mode is now off "
            f"(permission mode is '{restored_mode}'). "
            "Begin executing the approved plan in this turn."
        )

    return enter_plan_mode, exit_plan_mode


_CODE_FENCE_RE = re.compile(r"```.*?```", re.DOTALL)
_PLAN_STEP_RE = re.compile(r"^\s*(?:\d+[.)]|[-*+])\s+\S")
_NUMBERED_STEP_RE = re.compile(r"^\s*\d+[.)]\s+(.+)$")
_BULLET_STEP_RE = re.compile(r"^\s*[-*+]\s+(.+)$")
_HEADING_RE = re.compile(r"^\s*#{1,6}\s+\S")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_QUESTION_LEADIN_RE = re.compile(
    r"^(?:before\b|quick question|one question|a (?:few|couple of) questions|"
    r"to clarify|could you clarify|can you clarify|(?:please )?(?:clarify|confirm|let me know)|"
    r"i need to know|questions?:)",
    re.IGNORECASE,
)
_PLAN_HEADING_OR_LEADIN_RE = re.compile(
    r"(?:^\s*(?:#{1,6}\s+|\*{2})?(?:(?:implementation|proposed|revised|updated|action|execution|migration|refactoring)\s+)?plan\b(?:\s*\*{2})?\s*:?"
    r"|^\s*(?:#{1,6}\s+|\*{2})?(?:implementation\s+steps|steps\s+to\s+(?:implement|fix|update|change|migrate)|proposed\s+changes|planned\s+changes|changes\s+to\s+make|files\s+to\s+(?:modify|edit|change|update)|approach|roadmap)\b(?:\s*\*{2})?\s*:?"
    r"|\b(?:here(?:'s| is)\s+(?:the|my|a|an)\s+(?:updated\s+|revised\s+|proposed\s+|implementation\s+)?plan|my\s+(?:updated\s+|revised\s+)?plan\s+is)\b)",
    re.IGNORECASE,
)
_PLAN_IMPERATIVE_VERB_RE = re.compile(
    r"^(?:\*{1,2}|`)?(?:add|create|update|edit|modify|change|replace|remove|delete|fix|"
    r"implement|refactor|extract|rename|move|write|configure|wire|register|integrate|"
    r"migrate|run|verify|test|check|expose|return|handle|pass|use|switch|keep|ensure|"
    r"install|build|split|clean|drop|convert|introduce|adjust|simplify|guard|validate|"
    r"refactor|rewrite|wrap|publish|persist|restore)\b",
    re.IGNORECASE,
)
_PLAN_FUTURE_INTENT_RE = re.compile(
    r"\b(?:i\s+will|i'll|we\s+will|we'll|i\s+plan\s+to|i'm\s+going\s+to|"
    r"i\s+(?:would|'d)\s+(?:first\s+)?(?:add|create|update|edit|modify|change|replace|remove|delete|fix|implement|refactor|write|rename|move|migrate|switch|configure|wire|extract|split|rewrite|run|verify|test)|"
    r"first,\s+i\s+(?:would|will|'d|'ll))\b",
    re.IGNORECASE,
)
_PLAN_PROSE_SEQUENCE_RE = re.compile(
    r"\b(?:i\s+would|i'd|i\s+will|i'll|we\s+would|we\s+will)\s+(?:start\s+by|first)\b.{3,240}\b(?:then|next|after\s+that|finally)\b",
    re.IGNORECASE | re.DOTALL,
)
_PLAN_FILE_OR_CODE_REF_RE = re.compile(
    r"(?:`[^`\n]+`|\b[\w./-]+\.(?:py|ts|tsx|js|jsx|mjs|cjs|json|toml|yaml|yml|md|rs|go|sh|css|html|sql)\b"
    r"|\b(?:in|to|from)\s+(?:the\s+)?(?:cli|server|ui|database|config|tests?|module|function|class|endpoint|route|component|file)\b)",
    re.IGNORECASE,
)
_PLAN_CHANGE_ACTION_STEP_RE = re.compile(
    r"^(?:\*{1,2}|`)?(?:add|create|update|edit|modify|change|replace|remove|delete|fix|"
    r"implement|refactor|extract|rename|move|write|configure|wire|register|integrate|"
    r"migrate|expose|handle|switch|convert|introduce|adjust|simplify|guard|validate|"
    r"rewrite|wrap|publish|persist|restore|split|drop|clean|build|install)\b\s+\S+",
    re.IGNORECASE,
)
_DESCRIPTIVE_LIST_ITEM_RE = re.compile(
    r"^(?:\*{1,2}|`)?[A-Za-z0-9_/-]+(?:\*{1,2}|`)?\s*(?:-|—|–|:)\s*"
    r"(?:adds|creates|lists|shows|prints|deletes|removes|updates|marks|toggles|edits|"
    r"returns|displays|runs|handles|stores|saves|loads|checks|parses|reads|writes|"
    r"finds|opens|closes|starts|stops|sets|gets|uses|takes|accepts|supports|allows|"
    r"lets|exits|quits)\b",
    re.IGNORECASE,
)
_INLINE_NUMBERED_SPLIT_RE = re.compile(r"(?=(?:^|\s)\d+[.)]\s+)")
_DESCRIPTIVE_LEADIN_RE = re.compile(
    r"^(?:it\s+has\s+these|here\s+are\s+the\s+(?:available|existing|current)|"
    r"available\s+(?:commands|options|features)|"
    r"the\s+(?:file|script|app|tool|program)\s+(?:has|supports|provides|contains)|"
    r"you\s+can(?:\s+do\s+the\s+following)?)\b",
    re.IGNORECASE,
)
_PLAN_APPROVAL_CUE_RE = re.compile(
    r"\b(?:once\s+approved|if\s+you\s+approve|after\s+approval|approve\s+(?:this|the)\s+plan|"
    r"ready\s+to\s+(?:proceed|implement|execute|apply|start)|shall\s+i\s+proceed|"
    r"would\s+you\s+like\s+me\s+to\s+proceed|let\s+me\s+know\s+if\s+you(?:'d| would)\s+like\s+me\s+to\s+(?:proceed|start|implement|apply))\b",
    re.IGNORECASE,
)


def is_question_only_reply(text: str) -> bool:
    """Return True when ``text`` is empty or only asks the user clarifying question(s) (F152)."""
    cleaned = (text or "").strip()
    if not cleaned:
        return True
    stripped = _CODE_FENCE_RE.sub("", cleaned).strip()
    if not stripped:
        return False
    if "?" not in stripped:
        return False

    lines = [ln.strip() for ln in stripped.splitlines() if ln.strip()]
    if not lines:
        return True

    non_question_plan_lines = 0
    question_sentences = 0
    has_non_question_step = False
    for line in lines:
        if _HEADING_RE.match(line):
            continue
        if _PLAN_STEP_RE.match(line):
            if line.endswith("?"):
                question_sentences += 1
            else:
                non_question_plan_lines += 2
                has_non_question_step = True
            continue
        for sent in _SENTENCE_SPLIT_RE.split(line):
            part = sent.strip()
            if not part:
                continue
            if part.endswith("?"):
                question_sentences += 1
            elif part.endswith(":") or _QUESTION_LEADIN_RE.match(part):
                continue
            else:
                non_question_plan_lines += 1

    if question_sentences == 0:
        return len(stripped) <= 240 and stripped.endswith("?")
    if non_question_plan_lines == 0:
        return True
    return (
        len(stripped) <= 240
        and non_question_plan_lines <= 1
        and stripped.endswith("?")
        and not has_non_question_step
    )


def looks_like_written_plan(text: str) -> bool:
    """Return True only when ``text`` is a written implementation plan (F152, F157).

    Distinguishes real written plans (explicit plan headings/lead-ins, steps that
    name files or changes to make, or first-person implementation proposals like
    ``I would first ..., then ...``) from ordinary explanatory answers (such as
    ``It has these commands: 1. Add - adds a task`` or ``it will create an empty list``)
    and clarifying questions.
    """
    cleaned = (text or "").strip()
    if not cleaned or is_question_only_reply(cleaned):
        return False
    stripped = _CODE_FENCE_RE.sub("", cleaned).strip()
    if not stripped:
        return False

    lines = [ln.strip() for ln in stripped.splitlines() if ln.strip()]
    if not lines:
        return False

    has_plan_heading = any(_PLAN_HEADING_OR_LEADIN_RE.search(ln) for ln in lines[:8])
    has_future_intent = bool(
        _PLAN_FUTURE_INTENT_RE.search(stripped)
        or _PLAN_PROSE_SEQUENCE_RE.search(stripped)
    )
    has_approval_cue = bool(_PLAN_APPROVAL_CUE_RE.search(stripped))
    leadin_lines = [
        ln
        for ln in lines[:4]
        if not _NUMBERED_STEP_RE.match(ln) and not _BULLET_STEP_RE.match(ln)
    ]
    has_descriptive_leadin = any(
        _DESCRIPTIVE_LEADIN_RE.search(ln) for ln in leadin_lines
    )

    # Expand inline numbered steps like "1. Add a rename command 2. Update the tests 3. Run them"
    # so single-line and multi-line numbered step lists are handled identically (F174).
    step_lines: list[str] = []
    for ln in lines:
        if len(re.findall(r"(?:^|\s)\d+[.)]\s+", ln)) >= 2:
            for part in _INLINE_NUMBERED_SPLIT_RE.split(ln):
                cleaned_part = part.strip()
                if cleaned_part:
                    step_lines.append(cleaned_part)
        else:
            step_lines.append(ln)

    numbered_items = 0
    numbered_imperatives = 0
    numbered_concrete_steps = 0
    numbered_action_steps = 0
    bullet_imperatives = 0
    bullet_concrete_steps = 0
    bullet_action_steps = 0
    for ln in step_lines:
        m_num = _NUMBERED_STEP_RE.match(ln)
        if m_num:
            body = m_num.group(1).strip()
            numbered_items += 1
            if not _DESCRIPTIVE_LIST_ITEM_RE.match(
                body
            ) and _PLAN_IMPERATIVE_VERB_RE.match(body):
                numbered_imperatives += 1
                if _PLAN_FILE_OR_CODE_REF_RE.search(body):
                    numbered_concrete_steps += 1
                if _PLAN_CHANGE_ACTION_STEP_RE.match(body):
                    numbered_action_steps += 1
            continue
        m_bul = _BULLET_STEP_RE.match(ln)
        if m_bul:
            body = m_bul.group(1).strip()
            if not _DESCRIPTIVE_LIST_ITEM_RE.match(
                body
            ) and _PLAN_IMPERATIVE_VERB_RE.match(body):
                bullet_imperatives += 1
                if _PLAN_FILE_OR_CODE_REF_RE.search(body):
                    bullet_concrete_steps += 1
                if _PLAN_CHANGE_ACTION_STEP_RE.match(body):
                    bullet_action_steps += 1

    # 1. Explicit plan heading/lead-in with steps, future intent, or non-trivial body
    if has_plan_heading and (
        numbered_items >= 1
        or bullet_imperatives >= 1
        or has_future_intent
        or has_approval_cue
        or len(lines) >= 2
    ):
        return True

    # 2. Prose or step plan with explicit approval cue or first-person implementation intent
    if has_approval_cue or has_future_intent:
        return True

    # 3. Without a plan heading or first-person intent, ordinary descriptive lists
    # ("It has these commands: 1. Add - adds a task...") are NOT plans.
    if has_descriptive_leadin:
        return False

    # 4. Numbered/bulleted action steps that name files or things to change (F157, F174)
    if numbered_items >= 2 and (
        numbered_concrete_steps >= 1
        or (numbered_imperatives >= 2 and numbered_action_steps >= 2)
    ):
        return True
    return bullet_imperatives >= 2 and (
        bullet_concrete_steps >= 2 or bullet_action_steps >= 2
    )


def resolve_plan_decision(resp: Any) -> PlanApprovalDecision:
    if resp.cancelled:
        return "reject"
    if resp.plan_decision in {"approve", "approve_auto_edits", "reject"}:
        return resp.plan_decision
    raw = (resp.selected_option or resp.answer or "").strip().lower()
    if raw in {"approve_auto_edits", "auto_edits", "2", "approve & auto-accept edits"}:
        return "approve_auto_edits"
    if raw in {"approve", "yes", "y", "1", "ok"}:
        return "approve"
    return "reject"


_resolve_plan_decision = resolve_plan_decision
