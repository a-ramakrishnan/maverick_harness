import asyncio
import hashlib
import json
import time
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from pydantic_ai import (
    Agent,
    FunctionToolCallEvent,
    FunctionToolResultEvent,
    UsageLimitExceeded,
    UsageLimits,
)
from pydantic_ai.exceptions import ContentFilterError
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    PartDeltaEvent,
    PartStartEvent,
    RetryPromptPart,
    SystemPromptPart,
    TextPart,
    TextPartDelta,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.usage import RunUsage

from maverick_harness.agent.loop import CodingAgent
from maverick_harness.agent.pydantic_adapter import (
    from_pydantic_messages,
    to_pydantic_messages,
)
from maverick_harness.context.compaction import (
    CHARS_PER_TOKEN,
    DEFAULT_KEEP_RECENT,
    LATEST_TOOL_RESULT_MAX_CHARS,
    MAX_PINNED_RULES,
    CompactionReport,
    _is_summary_block,
    compact_messages,
    estimate_tokens,
    extract_pinned_instructions,
    extract_pins_from_text,
    extract_todos_from_transcript,
    format_trace_summary,
    maybe_compact_with_report,
    redact_secrets,
    redact_structure,
    shorten_tool_outputs,
)
from maverick_harness.context.transcript import TextItem
from maverick_harness.harness.events import (
    AssistantReply,
    AssistantTextDelta,
    ContextCompacted,
    HarnessEvent,
    PermissionDecision,
    ProvenanceRecorded,
    RepeatedCall,
    RulePinned,
    RunError,
    TodoUpdated,
    ToolCallFinished,
    ToolCallStarted,
    TurnStarted,
    VerifyFinished,
    VerifyStarted,
)
from maverick_harness.harness.loop_tracker import (
    MUTATING_FILE_TOOLS,
    RepeatDecision,
    RepeatTracker,
    is_tool_error_result,
    workspace_snapshot,
)
from maverick_harness.harness.verify import (
    VerifyConfigError,
    format_verify_failure_note,
    resolve_verify_config,
    run_verify_command,
)
from maverick_harness.permissions.gate import ACTIVE_DECISION_CONTEXT
from maverick_harness.tools.todo import (
    TODO_CLEARED_NOTE,
    TodoItem,
    format_todo_carryover_note,
    validate_todo_items,
)
from maverick_harness.tools.web import parse_web_fetch_trace_summary


def extract_todos_from_messages(messages: list[ModelMessage]) -> list[TodoItem]:
    """Reconstruct the active todo list from pydantic-ai ModelMessage history."""
    if not messages:
        return []
    return extract_todos_from_transcript(from_pydantic_messages(messages))


def _is_standalone_todo_clear_request(msg: ModelMessage) -> bool:
    """True when ``msg`` is the standalone clear marker written by ``clear_todos()``."""
    return (
        isinstance(msg, ModelRequest)
        and len(msg.parts) == 1
        and isinstance(msg.parts[0], SystemPromptPart)
        and msg.parts[0].content == TODO_CLEARED_NOTE
    )


_DOOM_LOOP_SUMMARY_PROMPT = (
    "You were stopped because you repeated the same tool call with identical "
    "arguments too many times. Tools are now disabled. In about 5 short lines, "
    "summarize: (1) what you tried, (2) what is already done, (3) what is "
    "blocking you, and (4) what you need from the user to proceed."
)
_ARGS_PREVIEW_MAX_CHARS = 160


def _format_args_preview(args_json: str, args_dict: dict[str, Any] | None) -> str:
    if args_dict is not None:
        safe = redact_structure(args_dict)
        try:
            text = json.dumps(safe, sort_keys=True, ensure_ascii=False)
        except TypeError:
            text = redact_secrets(str(safe))
    else:
        text = redact_secrets(args_json)
    if len(text) > _ARGS_PREVIEW_MAX_CHARS:
        return text[: _ARGS_PREVIEW_MAX_CHARS - 3] + "..."
    return text


def _can_stream(model: Any) -> bool:
    from pydantic_ai.models.function import FunctionModel

    return not (isinstance(model, FunctionModel) and model.stream_function is None)


def repair_dangling_tool_calls(
    messages: list[ModelMessage],
    *,
    completed_returns: dict[str, ToolReturnPart] | None = None,
    cancel_message: str = "Cancelled by user.",
) -> list[ModelMessage]:
    """Ensure every ToolCallPart in any ModelResponse has a matching ToolReturnPart."""
    repaired: list[ModelMessage] = []
    idx = 0
    total = len(messages)
    while idx < total:
        msg = messages[idx]
        if isinstance(msg, ModelResponse):
            tool_calls = [p for p in msg.parts if isinstance(p, ToolCallPart)]
            repaired.append(msg)
            if tool_calls:
                next_msg = messages[idx + 1] if idx + 1 < total else None
                if isinstance(next_msg, ModelRequest):
                    answered_ids = {
                        p.tool_call_id
                        for p in next_msg.parts
                        if isinstance(p, (ToolReturnPart, RetryPromptPart))
                        and p.tool_call_id
                    }
                    missing: list[ToolReturnPart] = []
                    for call in tool_calls:
                        if call.tool_call_id not in answered_ids:
                            if (
                                completed_returns
                                and call.tool_call_id in completed_returns
                            ):
                                missing.append(completed_returns[call.tool_call_id])
                            else:
                                missing.append(
                                    ToolReturnPart(
                                        tool_name=call.tool_name,
                                        content=cancel_message,
                                        tool_call_id=call.tool_call_id,
                                        outcome="interrupted",
                                    )
                                )
                    if missing:
                        repaired.append(ModelRequest(parts=[*next_msg.parts, *missing]))
                    else:
                        repaired.append(next_msg)
                    idx += 2
                    continue
                synthesized = [
                    (
                        completed_returns[call.tool_call_id]
                        if completed_returns and call.tool_call_id in completed_returns
                        else ToolReturnPart(
                            tool_name=call.tool_name,
                            content=cancel_message,
                            tool_call_id=call.tool_call_id,
                            outcome="interrupted",
                        )
                    )
                    for call in tool_calls
                ]
                repaired.append(ModelRequest(parts=synthesized))
            idx += 1
            continue
        if isinstance(msg, ModelRequest) and not msg.parts:
            idx += 1
            continue
        repaired.append(msg)
        idx += 1
    return repaired


class _ContextLimitExceeded(Exception):
    """Internal signal raised by the history processor when history cannot fit."""

    def __init__(self, tokens_after: int, hard_limit: int) -> None:
        self.tokens_after = tokens_after
        self.hard_limit = hard_limit
        super().__init__(
            f"Context cannot be reduced below the limit "
            f"({tokens_after:,} > {hard_limit:,} tokens). "
            "Try /reset or switching to a larger-context model."
        )


class _DoomLoopDetected(Exception):
    """Internal signal raised by the history processor when repeat threshold hits stop."""

    def __init__(
        self,
        decision: RepeatDecision,
        messages: list[ModelMessage],
    ) -> None:
        self.decision = decision
        self.messages = list(messages)
        super().__init__(
            f"Doom-loop detected: '{decision.tool_name}' was called "
            f"{decision.count} times with identical arguments."
        )


class HarnessRunner:
    """Headless orchestrator that streams typed HarnessEvents for each turn."""

    def __init__(
        self,
        agent: CodingAgent,
        max_context_tokens: int | None = None,
        context_window: int | None = None,
        compaction_target_tokens: int | None = None,
        stream_text: bool = False,
        *,
        verify_enabled: bool = True,
        verify_command: str | None = None,
        verify_timeout_seconds: int | None = None,
        verify_max_fix_attempts: int | None = None,
        verify_approvals_path: Path | None = None,
        verify_source: str = "flag",
        is_subagent: bool = False,
        surface: str = "",
        session_id: str = "",
    ) -> None:
        self._agent = agent
        self._lock = asyncio.Lock()
        self.stream_text = stream_text
        self.verify_enabled = verify_enabled
        self.verify_command = verify_command
        self.verify_timeout_seconds = verify_timeout_seconds
        self.verify_max_fix_attempts = verify_max_fix_attempts
        self.verify_approvals_path = verify_approvals_path
        self._verify_source = "eval" if verify_source == "eval" else "flag"
        self.is_subagent = is_subagent
        self.surface = surface
        self.session_id = session_id
        self.last_verify_status: str = ""
        if context_window is not None:
            self._agent.context_window = context_window
        if max_context_tokens is not None:
            self._agent.max_context_tokens = max_context_tokens
        if compaction_target_tokens is not None:
            self._agent.compaction_target_tokens = compaction_target_tokens
        self._last_request_input_tokens = 0
        self._last_request_model_spec = ""
        self._last_request_message_count = 0
        self.last_compaction_report: CompactionReport | None = None
        self.live_messages: list[ModelMessage] | None = None
        self.decision_counts: dict[str, int] = {}
        self.todos: list[TodoItem] = extract_todos_from_messages(agent.message_history)
        self._todo_cleared_pending: bool = False
        self._todo_carryover_pending: bool = False
        self._todo_step_count: int = 0
        self._todo_tool_call_count: int = 0

    def sync_todos_from_history(self) -> list[TodoItem]:
        """Rebuild ``self.todos`` from ``self.agent.message_history`` (after resume/revert)."""
        self.todos = extract_todos_from_messages(self.agent.message_history)
        self._todo_cleared_pending = False
        self._todo_carryover_pending = False
        return list(self.todos)

    def clear_todos(self) -> TodoUpdated:
        """Clear the session todo list and persist the clear note to history immediately."""
        self.todos = []
        self._todo_carryover_pending = False
        history = self.agent.message_history
        if history:
            if not _is_standalone_todo_clear_request(history[-1]):
                history.append(
                    ModelRequest(parts=[SystemPromptPart(content=TODO_CLEARED_NOTE)])
                )
            self._todo_cleared_pending = False
        else:
            self._todo_cleared_pending = True
        return TodoUpdated(
            items=[],
            source="user",
            step=self._todo_step_count,
            tool_calls=self._todo_tool_call_count,
            verify_status=self.last_verify_status,
        )

    @property
    def agent(self) -> CodingAgent:
        return self._agent

    @agent.setter
    def agent(self, new_agent: CodingAgent) -> None:
        self._agent = new_agent
        self._last_request_input_tokens = 0
        self._last_request_model_spec = ""
        self._last_request_message_count = 0
        if (
            self.todos
            and extract_todos_from_messages(new_agent.message_history) != self.todos
        ):
            self._todo_carryover_pending = True

    @property
    def max_context_tokens(self) -> int | None:
        return self.agent.max_context_tokens

    @max_context_tokens.setter
    def max_context_tokens(self, value: int | None) -> None:
        self.agent.max_context_tokens = value

    def _effective_max_tokens(self) -> int:
        return self.agent.effective_max_context_tokens()

    def _hard_context_limit(self) -> int:
        if self.agent.max_context_tokens is not None:
            latest_result_tokens = LATEST_TOOL_RESULT_MAX_CHARS // CHARS_PER_TOKEN
            return self.agent.max_context_tokens + latest_result_tokens
        return self.agent.effective_context_window()

    def _overhead_tokens(self) -> int:
        return self.agent.measured_overhead_tokens()

    def _total_usage(self, run_usage: RunUsage) -> tuple[int, int, int, int]:
        sub_in, sub_out, sub_cache, sub_req = self.agent.subagent_usage
        sum_in, sum_out, sum_cache, sum_req = self.agent.summarizer_usage
        return (
            (run_usage.input_tokens or 0) + sub_in + sum_in,
            (run_usage.output_tokens or 0) + sub_out + sum_out,
            (run_usage.cache_read_tokens or 0) + sub_cache + sum_cache,
            (run_usage.requests or 0) + sub_req + sum_req,
        )

    def _wrapped_summarizer(self) -> Any:
        base = self.agent.summarizer
        if base is None:
            return None

        def _call(step_lines: list[str], existing: str) -> str | None:
            res = base(step_lines, existing)
            u = getattr(base, "last_usage", None)
            if isinstance(u, tuple) and len(u) == 4:
                self.agent.summarizer_usage[0] += int(u[0] or 0)
                self.agent.summarizer_usage[1] += int(u[1] or 0)
                self.agent.summarizer_usage[2] += int(u[2] or 0)
                self.agent.summarizer_usage[3] += int(u[3] or 0)
            return res

        return _call

    def _compact_history(
        self,
        pydantic_messages: list[ModelMessage],
    ) -> tuple[list[ModelMessage], ContextCompacted | None]:
        """Run transcript compaction on pydantic-ai messages via the adapter."""
        transcript = from_pydantic_messages(pydantic_messages)
        if len(transcript) < self._last_request_message_count:
            self._last_request_input_tokens = 0
            self._last_request_message_count = 0
        limit = self._effective_max_tokens()
        target = self.agent.effective_compaction_target_tokens()
        hard_limit = self._hard_context_limit()
        overhead = self._overhead_tokens()
        compacted, report = maybe_compact_with_report(
            transcript,
            max_tokens=limit,
            target_tokens=target,
            overhead_tokens=overhead,
            actual_input_tokens=self._last_request_input_tokens,
            store=self.agent.output_store,
            git_changed_files=self.agent.detect_git_changed_files,
            summarizer=self._wrapped_summarizer(),
            include_summary_text=self.agent.trace_summaries,
        )
        event: ContextCompacted | None = None
        if report.did_compact:
            before_count = len(transcript)
            self._last_request_input_tokens = 0
            self._last_request_message_count = 0
            event = ContextCompacted(
                before_messages=before_count,
                after_messages=len(compacted),
                tokens_before=report.tokens_before,
                tokens_after=report.tokens_after,
                stages=report.stages,
                decision_tokens=report.decision_tokens,
                decision_source=report.decision_source,
                estimated_tokens=report.estimated_tokens,
                summary_sha256=report.summary_sha256,
                summary_chars=report.summary_chars,
                summary_text=report.summary_text,
                agent_name=self.agent.agent_name,
                still_over_budget=report.still_over_budget,
            )
            result_msgs = to_pydantic_messages(compacted)
        else:
            result_msgs = pydantic_messages

        if report.tokens_after > hard_limit:
            raise _ContextLimitExceeded(report.tokens_after, hard_limit)
        return result_msgs, event

    async def run_turn(self, user_prompt: str) -> AsyncIterator[HarnessEvent]:
        """Run one user turn and yield live tool & reply events."""
        async with self._lock:
            turn_start = time.monotonic()

            def _elapsed_ms() -> int:
                return max(0, round((time.monotonic() - turn_start) * 1000))

            limits = UsageLimits(request_limit=self.agent.max_steps)
            run_usage = RunUsage()
            prev_cumulative_input = 0
            repeat_tracker = RepeatTracker()
            pending_compactions: list[ContextCompacted] = []
            pending_repeated_calls: list[RepeatedCall] = []
            bash_pre_snapshots: dict[str, str | None] = {}
            bash_workspace_changed: dict[str, bool | None] = {}
            self.agent.subagent_usage[:] = [0, 0, 0, 0]
            self.agent.summarizer_usage[:] = [0, 0, 0, 0]
            self.agent.subagent_compactions.clear()
            self.agent.pending_decisions.clear()
            self.agent.subagent_decisions.clear()
            self.agent.subagent_repeated_calls.clear()
            self.agent.late_tool_results.clear()

            def _drain_decisions() -> list[PermissionDecision]:
                drained: list[PermissionDecision] = []
                while self.agent.pending_decisions:
                    dec = self.agent.pending_decisions.pop(0)
                    self.decision_counts[dec.outcome] = (
                        self.decision_counts.get(dec.outcome, 0) + 1
                    )
                    drained.append(dec)
                while self.agent.subagent_decisions:
                    dec = self.agent.subagent_decisions.pop(0)
                    self.decision_counts[dec.outcome] = (
                        self.decision_counts.get(dec.outcome, 0) + 1
                    )
                    drained.append(dec)
                return drained

            def _drain_repeated_calls() -> list[RepeatedCall]:
                drained: list[RepeatedCall] = []
                while pending_repeated_calls:
                    drained.append(pending_repeated_calls.pop(0))
                while self.agent.subagent_repeated_calls:
                    drained.append(self.agent.subagent_repeated_calls.pop(0))
                return drained

            def _drain_provenance() -> list[ProvenanceRecorded]:
                drained: list[ProvenanceRecorded] = []
                while self.agent.pending_provenance:
                    drained.append(self.agent.pending_provenance.pop(0))
                return drained

            if self.agent.policy.provenance_tracker is not None:
                self.agent.policy.provenance_tracker.invalidate_snapshot_cache()
                if self.agent.policy.provenance_tracker._on_record is None:
                    self.agent.policy.provenance_tracker.set_on_record(
                        self.agent.record_provenance
                    )

            if self._last_request_model_spec != self.agent.model_spec:
                self._last_request_input_tokens = 0
                self._last_request_message_count = 0
                self._last_request_model_spec = self.agent.model_spec

            yield TurnStarted(
                prompt=user_prompt,
                agent_name=self.agent.agent_name,
                model_spec=self.agent.model_spec,
                surface=self.surface,
                session_id=self.session_id,
                workspace=str(self.agent.workspace_root.resolve()),
            )

            new_pins = extract_pins_from_text(user_prompt)
            if new_pins:
                existing_pins = extract_pinned_instructions(
                    from_pydantic_messages(self.agent.message_history)
                )
                merged = list(existing_pins)
                for rule in new_pins:
                    if rule not in merged:
                        merged.append(rule)
                dropped = (
                    merged[:-MAX_PINNED_RULES] if len(merged) > MAX_PINNED_RULES else []
                )
                yield RulePinned(rules=new_pins, dropped=dropped)

            # Repair any dangling tool calls left over from an interrupted turn
            if self.agent.message_history:
                self.agent.message_history = repair_dangling_tool_calls(
                    self.agent.message_history
                )

            # Between-turn compaction pass before starting the model loop
            try:
                if self.agent.message_history:
                    compacted_hist, pre_ev = self._compact_history(
                        self.agent.message_history
                    )
                    self.agent.message_history = compacted_hist
                    if pre_ev is not None:
                        yield pre_ev
            except _ContextLimitExceeded as e:
                yield RunError(
                    message=str(e), kind="max_tokens", duration_ms=_elapsed_ms()
                )
                return

            pre_turn_history = list(self.agent.message_history)
            pre_turn_len = len(pre_turn_history)
            completed_returns: dict[str, ToolReturnPart] = {}
            self.agent.output_store.clear_pre_saved()
            self.last_verify_status = ""
            turn_start_snapshot = (
                workspace_snapshot(self.agent.workspace_root)
                if (not self.is_subagent and not self.agent.read_only)
                else None
            )
            mutated_in_turn = False
            processed_call_ids: set[str] = set()
            for msg in pre_turn_history:
                if isinstance(msg, ModelRequest):
                    for part in msg.parts:
                        if isinstance(part, ToolReturnPart) and part.tool_call_id:
                            processed_call_ids.add(part.tool_call_id)
                elif isinstance(msg, ModelResponse):
                    for part in msg.parts:
                        if isinstance(part, ToolCallPart) and part.tool_call_id:
                            processed_call_ids.add(part.tool_call_id)

            def _check_repeats_in_messages(
                messages: list[ModelMessage],
            ) -> list[ModelMessage]:
                nonlocal mutated_in_turn
                call_lookup: dict[str, tuple[str, str, dict[str, Any] | None]] = {}
                for msg in messages:
                    if isinstance(msg, ModelResponse):
                        for part in msg.parts:
                            if isinstance(part, ToolCallPart) and part.tool_call_id:
                                try:
                                    args_dict: dict[str, Any] | None = (
                                        part.args_as_dict()
                                    )
                                except Exception:  # noqa: BLE001
                                    args_dict = None
                                call_lookup[part.tool_call_id] = (
                                    part.tool_name,
                                    part.args_as_json_str(),
                                    args_dict,
                                )

                updated_messages = list(messages)
                for msg_idx, msg in enumerate(updated_messages):
                    if not isinstance(msg, ModelRequest):
                        continue
                    new_parts = list(msg.parts)
                    extra_system_parts: list[SystemPromptPart] = []
                    msg_modified = False
                    for part_idx, part in enumerate(new_parts):
                        if not isinstance(part, ToolReturnPart):
                            continue
                        call_id = part.tool_call_id or f"idx:{msg_idx}:{part_idx}"
                        if call_id in processed_call_ids:
                            continue
                        processed_call_ids.add(call_id)

                        call_info = call_lookup.get(part.tool_call_id)
                        if call_info is not None:
                            tool_name, args_json, args_dict = call_info
                        else:
                            tool_name = part.tool_name
                            args_json = "{}"
                            args_dict = None

                        decision = repeat_tracker.record_call(tool_name, args_json)
                        if decision.action == "note":
                            pending_repeated_calls.append(
                                RepeatedCall(
                                    tool_name=tool_name,
                                    args_preview=_format_args_preview(
                                        args_json, args_dict
                                    ),
                                    count=decision.count,
                                    action="noted",
                                    agent_name=self.agent.agent_name,
                                )
                            )
                            new_content = (
                                part.content + decision.note
                                if isinstance(part.content, str)
                                else f"{part.content}{decision.note}"
                            )
                            new_parts[part_idx] = ToolReturnPart(
                                tool_name=part.tool_name,
                                content=new_content,
                                tool_call_id=part.tool_call_id,
                                timestamp=part.timestamp,
                                metadata=part.metadata,
                                outcome=part.outcome,
                            )
                            # Also send the note as a harness/system-level part in the
                            # same request so models don't dismiss it as tool output (F40).
                            extra_system_parts.append(
                                SystemPromptPart(content=decision.note.strip())
                            )
                            msg_modified = True
                        elif decision.action == "stop":
                            if msg_modified:
                                updated_messages[msg_idx] = ModelRequest(
                                    parts=[*new_parts, *extra_system_parts],
                                    instructions=msg.instructions,
                                    timestamp=msg.timestamp,
                                    run_id=msg.run_id,
                                    metadata=msg.metadata,
                                )
                            pending_repeated_calls.append(
                                RepeatedCall(
                                    tool_name=tool_name,
                                    args_preview=_format_args_preview(
                                        args_json, args_dict
                                    ),
                                    count=decision.count,
                                    action="stopped",
                                    agent_name=self.agent.agent_name,
                                )
                            )
                            raise _DoomLoopDetected(decision, updated_messages)

                        content_str = str(part.content)
                        succeeded = not is_tool_error_result(content_str)
                        ws_changed = (
                            bash_workspace_changed.pop(part.tool_call_id, None)
                            if tool_name == "run_bash"
                            else None
                        )
                        cmd = (
                            args_dict.get("command")
                            if isinstance(args_dict, dict) and tool_name == "run_bash"
                            else None
                        )
                        if succeeded and (
                            tool_name in MUTATING_FILE_TOOLS
                            or (tool_name == "run_bash" and ws_changed is True)
                        ):
                            mutated_in_turn = True
                        repeat_tracker.record_tool_result(
                            tool_name,
                            succeeded=succeeded,
                            workspace_changed=ws_changed,
                            command=str(cmd) if cmd is not None else None,
                            args=args_json,
                        )
                    if msg_modified:
                        updated_messages[msg_idx] = ModelRequest(
                            parts=[*new_parts, *extra_system_parts],
                            instructions=msg.instructions,
                            timestamp=msg.timestamp,
                            run_id=msg.run_id,
                            metadata=msg.metadata,
                        )
                return updated_messages

            def _mid_turn_processor(
                messages: list[ModelMessage],
            ) -> list[ModelMessage]:
                nonlocal prev_cumulative_input
                checked = _check_repeats_in_messages(messages)
                self.live_messages = list(checked)
                cur_cumulative = run_usage.input_tokens or 0
                if cur_cumulative > prev_cumulative_input:
                    self._last_request_input_tokens = (
                        cur_cumulative - prev_cumulative_input
                    )
                    self._last_request_model_spec = self.agent.model_spec
                    self._last_request_message_count = len(checked)
                    prev_cumulative_input = cur_cumulative

                processed, ev = self._compact_history(checked)
                if ev is not None:
                    pending_compactions.append(ev)
                return processed

            self.agent._history_processor = _mid_turn_processor
            decision_ctx_token = ACTIVE_DECISION_CONTEXT.set(
                (self.agent.record_decision, self.agent.agent_name)
            )
            try:
                next_history: list[ModelMessage] = list(self.agent.message_history)
                if next_history and _is_standalone_todo_clear_request(next_history[-1]):
                    self._todo_cleared_pending = False
                    self._todo_carryover_pending = False
                    next_history[-1] = ModelRequest(
                        parts=[
                            SystemPromptPart(content=TODO_CLEARED_NOTE),
                            UserPromptPart(content=user_prompt),
                        ]
                    )
                    next_prompt: str | None = None
                elif self._todo_cleared_pending:
                    self._todo_cleared_pending = False
                    self._todo_carryover_pending = False
                    next_history.append(
                        ModelRequest(
                            parts=[
                                SystemPromptPart(content=TODO_CLEARED_NOTE),
                                UserPromptPart(content=user_prompt),
                            ]
                        )
                    )
                    next_prompt = None
                elif self._todo_carryover_pending and self.todos:
                    self._todo_carryover_pending = False
                    next_history.append(
                        ModelRequest(
                            parts=[
                                SystemPromptPart(
                                    content=format_todo_carryover_note(self.todos)
                                ),
                                UserPromptPart(content=user_prompt),
                            ]
                        )
                    )
                    next_prompt = None
                else:
                    next_prompt = user_prompt
                emitted_text = False
                verify_attempt = 0
                final_reply_text: str | None = None
                final_verify_status = ""
                todo_call_args: dict[str, Any] = {}
                turn_tool_calls = 0

                while True:
                    self.agent._history_processor = _mid_turn_processor
                    async with self.agent._agent.iter(
                        next_prompt,
                        message_history=next_history,
                        usage_limits=limits,
                        usage=run_usage,
                    ) as run:
                        try:
                            async for node in run:
                                while pending_compactions:
                                    yield pending_compactions.pop(0)
                                while self.agent.subagent_compactions:
                                    yield self.agent.subagent_compactions.pop(0)
                                for dec in _drain_decisions():
                                    yield dec
                                for prov in _drain_provenance():
                                    yield prov
                                for rep in _drain_repeated_calls():
                                    yield rep
                                if Agent.is_call_tools_node(node):
                                    # M11: pre-register same-step write_file/edit_file calls BEFORE
                                    # pydantic-ai dispatches tool calls concurrently, so any same-step
                                    # run_bash waits for the writes to land and record provenance first.
                                    prov_tracker = self.agent.policy.provenance_tracker
                                    if (
                                        prov_tracker is not None
                                        and not self.agent.read_only
                                    ):
                                        resp_parts = getattr(
                                            getattr(node, "model_response", None),
                                            "parts",
                                            (),
                                        )
                                        for resp_part in resp_parts:
                                            if not isinstance(resp_part, ToolCallPart):
                                                continue
                                            if resp_part.tool_name not in {
                                                "write_file",
                                                "edit_file",
                                            }:
                                                continue
                                            p_args: Any = None
                                            try:
                                                p_args = resp_part.args_as_dict()
                                            except Exception:  # noqa: BLE001
                                                p_args = None
                                            if not isinstance(p_args, dict):
                                                continue
                                            p_path = p_args.get("path")
                                            if (
                                                not isinstance(p_path, str)
                                                or not p_path.strip()
                                            ):
                                                continue
                                            if resp_part.tool_name == "write_file" and (
                                                set(p_args.keys())
                                                != {"path", "content"}
                                                or not isinstance(
                                                    p_args.get("content"), str
                                                )
                                            ):
                                                continue
                                            if resp_part.tool_name == "edit_file" and (
                                                set(p_args.keys())
                                                != {"path", "old_text", "new_text"}
                                                or not (
                                                    isinstance(
                                                        p_args.get("old_text"), str
                                                    )
                                                    and isinstance(
                                                        p_args.get("new_text"), str
                                                    )
                                                )
                                            ):
                                                continue
                                            prov_tracker.begin_pending_write(
                                                p_path,
                                                origin=resp_part.tool_name,
                                                tool_call_id=str(
                                                    getattr(
                                                        resp_part, "tool_call_id", ""
                                                    )
                                                    or ""
                                                ),
                                            )
                                    try:
                                        async with node.stream(run.ctx) as stream:
                                            async for event in stream:
                                                if isinstance(
                                                    event, FunctionToolCallEvent
                                                ):
                                                    turn_tool_calls += 1
                                                    self._todo_tool_call_count += 1
                                                    sig = (
                                                        event.part.tool_name,
                                                        event.part.args_as_json_str(),
                                                    )
                                                    call_id = (
                                                        getattr(
                                                            event.part,
                                                            "tool_call_id",
                                                            "",
                                                        )
                                                        or ""
                                                    )
                                                    if (
                                                        sig[0] == "todo_write"
                                                        and call_id
                                                    ):
                                                        try:
                                                            todo_call_args[call_id] = (
                                                                event.part.args_as_dict()
                                                            )
                                                        except Exception:  # noqa: BLE001
                                                            todo_call_args[call_id] = (
                                                                None
                                                            )
                                                    if sig[0] == "run_bash" and call_id:
                                                        bash_pre_snapshots[call_id] = (
                                                            workspace_snapshot(
                                                                self.agent.workspace_root
                                                            )
                                                        )
                                                    self.live_messages = list(
                                                        run.all_messages()
                                                    )
                                                    yield ToolCallStarted(
                                                        tool_name=sig[0],
                                                        args=sig[1],
                                                        tool_call_id=call_id,
                                                    )
                                                elif isinstance(
                                                    event, FunctionToolResultEvent
                                                ):
                                                    call_id = (
                                                        getattr(
                                                            event.part,
                                                            "tool_call_id",
                                                            "",
                                                        )
                                                        or ""
                                                    )
                                                    if (
                                                        prov_tracker is not None
                                                        and call_id
                                                    ):
                                                        prov_tracker.end_pending_write_by_id(
                                                            call_id
                                                        )
                                                    for dec in _drain_decisions():
                                                        yield dec
                                                    for prov in _drain_provenance():
                                                        yield prov
                                                    for rep in _drain_repeated_calls():
                                                        yield rep
                                                    if (
                                                        event.part.tool_name
                                                        == "run_bash"
                                                        and call_id
                                                    ):
                                                        before_snap = (
                                                            bash_pre_snapshots.pop(
                                                                call_id, None
                                                            )
                                                        )
                                                        if before_snap is not None:
                                                            after_snap = workspace_snapshot(
                                                                self.agent.workspace_root
                                                            )
                                                            if after_snap is not None:
                                                                bash_workspace_changed[
                                                                    call_id
                                                                ] = (
                                                                    after_snap
                                                                    != before_snap
                                                                )
                                                    if isinstance(
                                                        event.part, ToolReturnPart
                                                    ):
                                                        completed_returns[
                                                            event.part.tool_call_id
                                                        ] = event.part
                                                    content = str(event.part.content)
                                                    if (
                                                        event.part.tool_name
                                                        in MUTATING_FILE_TOOLS
                                                        and not is_tool_error_result(
                                                            content
                                                        )
                                                    ):
                                                        mutated_in_turn = True
                                                    web_meta: dict[str, Any] | None = (
                                                        None
                                                    )
                                                    if (
                                                        event.part.tool_name
                                                        == "web_fetch"
                                                    ):
                                                        parsed_web = parse_web_fetch_trace_summary(
                                                            content
                                                        )
                                                        if parsed_web is not None:
                                                            preview, web_meta = (
                                                                parsed_web
                                                            )
                                                        else:
                                                            preview = (
                                                                content[:200] + "..."
                                                                if len(content) > 200
                                                                else content
                                                            )
                                                    else:
                                                        preview = (
                                                            content[:200] + "..."
                                                            if len(content) > 200
                                                            else content
                                                        )
                                                    if call_id:
                                                        if self.agent.output_store.consume_pre_saved(
                                                            call_id
                                                        ):
                                                            stored_ref = self.agent.output_store.get_ref(
                                                                call_id
                                                            )
                                                        else:
                                                            stored_ref = self.agent.output_store.put(
                                                                call_id, content
                                                            )
                                                    else:
                                                        stored_ref = None
                                                    in_t, out_t, cache_t, reqs = (
                                                        self._total_usage(run_usage)
                                                    )
                                                    self.live_messages = list(
                                                        run.all_messages()
                                                    )
                                                    yield ToolCallFinished(
                                                        tool_name=event.part.tool_name,
                                                        output_preview=preview,
                                                        full_output=(
                                                            content
                                                            if event.part.tool_name
                                                            == "delegate_task"
                                                            else None
                                                        ),
                                                        tool_call_id=call_id,
                                                        is_error=content.startswith(
                                                            (
                                                                "Error:",
                                                                "Permission denied",
                                                                "Denied:",
                                                            )
                                                        ),
                                                        input_tokens=in_t,
                                                        output_tokens=out_t,
                                                        cache_read_tokens=cache_t,
                                                        requests=reqs,
                                                        metadata=web_meta,
                                                        output_ref=(
                                                            stored_ref.to_dict()
                                                            if stored_ref is not None
                                                            else None
                                                        ),
                                                    )
                                                    if (
                                                        event.part.tool_name
                                                        == "todo_write"
                                                    ):
                                                        raw_todo_args = (
                                                            todo_call_args.pop(
                                                                call_id, None
                                                            )
                                                        )
                                                        if not is_tool_error_result(
                                                            content
                                                        ) and isinstance(
                                                            raw_todo_args, dict
                                                        ):
                                                            try:
                                                                updated_todos = validate_todo_items(
                                                                    raw_todo_args.get(
                                                                        "items"
                                                                    )
                                                                )
                                                            except (
                                                                ValueError,
                                                                TypeError,
                                                            ):
                                                                updated_todos = None
                                                            if (
                                                                updated_todos
                                                                is not None
                                                            ):
                                                                self.todos = (
                                                                    updated_todos
                                                                )
                                                                self._todo_step_count = reqs
                                                                yield TodoUpdated(
                                                                    items=list(
                                                                        self.todos
                                                                    ),
                                                                    source="model",
                                                                    step=reqs,
                                                                    tool_calls=turn_tool_calls,
                                                                    verify_status=self.last_verify_status,
                                                                )
                                    finally:
                                        if prov_tracker is not None:
                                            prov_tracker.clear_pending_writes()
                                elif (
                                    self.stream_text
                                    and Agent.is_model_request_node(node)
                                    and _can_stream(self.agent.model)
                                ):
                                    async with node.stream(run.ctx) as request_stream:
                                        first_in_request = True
                                        async for ev in request_stream:
                                            text = ""
                                            if isinstance(
                                                ev, PartStartEvent
                                            ) and isinstance(ev.part, TextPart):
                                                text = ev.part.content
                                            elif isinstance(
                                                ev, PartDeltaEvent
                                            ) and isinstance(ev.delta, TextPartDelta):
                                                text = ev.delta.content_delta
                                            if text:
                                                if first_in_request and emitted_text:
                                                    text = "\n\n" + text
                                                first_in_request = False
                                                emitted_text = True
                                                yield AssistantTextDelta(text=text)
                        except UsageLimitExceeded:
                            _check_repeats_in_messages(list(run.all_messages()))
                            raise
                        except asyncio.CancelledError:
                            self.agent.sandbox.cancel_running()
                            partial = run.all_messages()
                            late = self.agent.late_tool_results
                            for m in partial[pre_turn_len:]:
                                if not isinstance(m, ModelResponse):
                                    continue
                                for p in m.parts:
                                    if (
                                        not isinstance(p, ToolCallPart)
                                        or p.tool_call_id in completed_returns
                                    ):
                                        continue
                                    for i, (name, kw, res) in enumerate(late):
                                        if (
                                            name == p.tool_name
                                            and kw == p.args_as_dict()
                                        ):
                                            completed_returns[p.tool_call_id] = (
                                                ToolReturnPart(
                                                    tool_name=name,
                                                    content=(
                                                        f"{res}\n"
                                                        "(The turn was stopped, but this call had already finished.)"
                                                    ),
                                                    tool_call_id=p.tool_call_id,
                                                )
                                            )
                                            del late[i]
                                            break
                            late.clear()
                            if any(
                                isinstance(m, ModelResponse)
                                for m in partial[pre_turn_len:]
                            ):
                                self.agent.message_history = repair_dangling_tool_calls(
                                    partial,
                                    completed_returns=completed_returns,
                                )
                            else:
                                self.agent.message_history = pre_turn_history
                            raise

                    while pending_compactions:
                        yield pending_compactions.pop(0)
                    while self.agent.subagent_compactions:
                        yield self.agent.subagent_compactions.pop(0)

                    cur_cumulative = run_usage.input_tokens or 0
                    if cur_cumulative > prev_cumulative_input:
                        self._last_request_input_tokens = (
                            cur_cumulative - prev_cumulative_input
                        )
                        self._last_request_model_spec = self.agent.model_spec

                    for dec in _drain_decisions():
                        yield dec
                    for prov in _drain_provenance():
                        yield prov
                    for rep in _drain_repeated_calls():
                        yield rep

                    if run.result is None:
                        break

                    turn_messages = list(run.result.all_messages())
                    self.agent.message_history = turn_messages
                    if self._last_request_input_tokens:
                        self._last_request_message_count = len(turn_messages)
                    final_reply_text = str(run.result.output)

                    # M5: verify-before-finishing hook (editable non-subagent turns only).
                    if (
                        self.is_subagent
                        or self.agent.read_only
                        or not self.verify_enabled
                    ):
                        break

                    try:
                        resolved_verify = resolve_verify_config(
                            self.agent.workspace_root,
                            explicit_command=self.verify_command,
                            timeout_seconds=self.verify_timeout_seconds,
                            max_fix_attempts=self.verify_max_fix_attempts,
                            store_path=self.verify_approvals_path,
                            source=(
                                "eval" if self._verify_source == "eval" else "flag"
                            ),
                        )
                    except VerifyConfigError as ve:
                        final_verify_status = "verify_failed"
                        self.last_verify_status = "failed"
                        yield VerifyFinished(
                            command=self.verify_command or "",
                            status="failed",
                            exit_code=None,
                            duration_ms=0,
                            output_preview=f"Invalid verify config: {ve}",
                            attempt=verify_attempt + 1,
                        )
                        break

                    if resolved_verify.config is None:
                        break

                    cfg = resolved_verify.config
                    if verify_attempt == 0:
                        after_turn_snap = workspace_snapshot(self.agent.workspace_root)
                        if (
                            turn_start_snapshot is not None
                            and after_turn_snap is not None
                        ):
                            files_changed = after_turn_snap != turn_start_snapshot
                        else:
                            files_changed = mutated_in_turn
                        if not files_changed:
                            final_verify_status = "skipped_no_changes"
                            self.last_verify_status = "skipped_no_changes"
                            break

                    if not resolved_verify.is_approved:
                        final_verify_status = "not_approved"
                        self.last_verify_status = "not_approved"
                        yield VerifyFinished(
                            command=cfg.command,
                            status="not_approved",
                            exit_code=None,
                            duration_ms=0,
                            output_preview=(
                                "Project .maverick/verify.toml is not approved "
                                f"(state: {resolved_verify.approval_state or 'unknown'}). "
                                "Run `mel verify approve` to enable."
                            ),
                            attempt=0,
                        )
                        break

                    verify_attempt += 1
                    yield VerifyStarted(command=cfg.command, attempt=verify_attempt)
                    try:
                        vres = await asyncio.to_thread(
                            run_verify_command,
                            cfg,
                            self.agent.sandbox,
                            workspace_root=self.agent.workspace_root,
                        )
                    except asyncio.CancelledError:
                        self.agent.sandbox.cancel_running()
                        self.agent.message_history = turn_messages
                        raise

                    yield VerifyFinished(
                        command=vres.command,
                        status=vres.status,
                        exit_code=vres.exit_code,
                        duration_ms=vres.duration_ms,
                        output_preview=vres.output_preview,
                        attempt=verify_attempt,
                    )

                    if vres.status == "passed":
                        final_verify_status = "passed"
                        self.last_verify_status = "passed"
                        break

                    if vres.status == "timeout":
                        final_verify_status = "timeout"
                        self.last_verify_status = "timeout"
                        break

                    # Failed verify: retry up to cfg.max_fix_attempts times in the same turn.
                    if verify_attempt <= cfg.max_fix_attempts:
                        note_text = format_verify_failure_note(
                            command=vres.command,
                            exit_code=vres.exit_code,
                            output=vres.output,
                            attempt=verify_attempt,
                            max_attempts=cfg.max_fix_attempts,
                        )
                        fix_req = ModelRequest(
                            parts=[
                                SystemPromptPart(content=note_text),
                                UserPromptPart(
                                    content="Fix the verify failure reported by Mel above."
                                ),
                            ]
                        )
                        next_history = [*turn_messages, fix_req]
                        self.agent.message_history = next_history
                        next_prompt = None
                        continue

                    # Fix attempts exhausted: keep the reply with verify_failed status (no RunError).
                    final_verify_status = "verify_failed"
                    self.last_verify_status = "verify_failed"
                    break

                if final_reply_text is not None:
                    in_t, out_t, cache_t, reqs = self._total_usage(run_usage)
                    yield AssistantReply(
                        text=final_reply_text,
                        model_spec=self.agent.model_spec,
                        input_tokens=in_t,
                        output_tokens=out_t,
                        cache_read_tokens=cache_t,
                        requests=reqs,
                        duration_ms=_elapsed_ms(),
                        verify_status=final_verify_status,
                    )

            except _DoomLoopDetected as dl:
                while pending_compactions:
                    yield pending_compactions.pop(0)
                while self.agent.subagent_compactions:
                    yield self.agent.subagent_compactions.pop(0)
                for dec in _drain_decisions():
                    yield dec
                for prov in _drain_provenance():
                    yield prov
                for rep in _drain_repeated_calls():
                    yield rep

                clean_messages = repair_dangling_tool_calls(
                    dl.messages,
                    completed_returns=completed_returns,
                )
                summary_text = ""
                summary_usage = RunUsage()
                # Clear the history processor so the summary request doesn't re-enter
                # repeat detection, while keeping the agent's normal tool definitions
                # (required by Anthropic when history contains tool calls) and blocking
                # tool execution via tool_choice="none".
                self.agent._history_processor = None
                try:
                    async with self.agent._agent.iter(
                        _DOOM_LOOP_SUMMARY_PROMPT,
                        message_history=clean_messages,
                        model_settings={"tool_choice": "none"},
                        usage_limits=UsageLimits(request_limit=1),
                        usage=summary_usage,
                    ) as summary_run:
                        async for node in summary_run:
                            if Agent.is_call_tools_node(node) and any(
                                isinstance(p, ToolCallPart)
                                for p in node.model_response.parts
                            ):
                                # Model ignored tool_choice="none"; refuse to run tools.
                                break
                        if summary_run.result is not None:
                            summary_text = str(summary_run.result.output or "").strip()
                except Exception:  # noqa: BLE001
                    summary_text = ""

                run_usage.incr(summary_usage)
                in_t, out_t, cache_t, reqs = self._total_usage(run_usage)

                if summary_text:
                    self.agent.message_history = [
                        *clean_messages,
                        ModelResponse(parts=[TextPart(content=summary_text)]),
                    ]
                    yield AssistantReply(
                        text=summary_text,
                        model_spec=self.agent.model_spec,
                        input_tokens=in_t,
                        output_tokens=out_t,
                        cache_read_tokens=cache_t,
                        requests=reqs,
                        duration_ms=_elapsed_ms(),
                    )
                    yield RunError(
                        message=str(dl),
                        kind="doom_loop",
                        duration_ms=_elapsed_ms(),
                    )
                else:
                    self.agent.message_history = clean_messages
                    yield RunError(
                        message=str(dl),
                        kind="doom_loop",
                        input_tokens=in_t,
                        output_tokens=out_t,
                        cache_read_tokens=cache_t,
                        requests=reqs,
                        duration_ms=_elapsed_ms(),
                    )

            except _ContextLimitExceeded as e:
                while pending_compactions:
                    yield pending_compactions.pop(0)
                while self.agent.subagent_compactions:
                    yield self.agent.subagent_compactions.pop(0)
                for dec in _drain_decisions():
                    yield dec
                for prov in _drain_provenance():
                    yield prov
                for rep in _drain_repeated_calls():
                    yield rep
                in_t, out_t, cache_t, reqs = self._total_usage(run_usage)
                yield RunError(
                    message=str(e),
                    kind="max_tokens",
                    input_tokens=in_t,
                    output_tokens=out_t,
                    cache_read_tokens=cache_t,
                    requests=reqs,
                    duration_ms=_elapsed_ms(),
                )
            except UsageLimitExceeded:
                for dec in _drain_decisions():
                    yield dec
                for prov in _drain_provenance():
                    yield prov
                for rep in _drain_repeated_calls():
                    yield rep
                in_t, out_t, cache_t, reqs = self._total_usage(run_usage)
                yield RunError(
                    message=f"Reached max step limit ({self.agent.max_steps}).",
                    kind="max_steps",
                    input_tokens=in_t,
                    output_tokens=out_t,
                    cache_read_tokens=cache_t,
                    requests=reqs,
                    duration_ms=_elapsed_ms(),
                )
            except ContentFilterError as e:
                in_t, out_t, cache_t, reqs = self._total_usage(run_usage)
                yield RunError(
                    message=e.message,
                    kind="refusal",
                    input_tokens=in_t,
                    output_tokens=out_t,
                    cache_read_tokens=cache_t,
                    requests=reqs,
                    duration_ms=_elapsed_ms(),
                )
            except Exception as e:  # noqa: BLE001
                in_t, out_t, cache_t, reqs = self._total_usage(run_usage)
                msg = str(e)
                lower = msg.lower()
                kind = (
                    "refusal"
                    if ("cyber_policy" in lower or "cybersecurity risk" in lower)
                    else ""
                )
                yield RunError(
                    message=msg,
                    kind=kind,
                    input_tokens=in_t,
                    output_tokens=out_t,
                    cache_read_tokens=cache_t,
                    requests=reqs,
                    duration_ms=_elapsed_ms(),
                )
            finally:
                if self.agent.policy.provenance_tracker is not None:
                    self.agent.policy.provenance_tracker.clear_pending_writes()
                ACTIVE_DECISION_CONTEXT.reset(decision_ctx_token)
                self.agent._history_processor = None
                self.live_messages = None

    async def run_verify_now(self) -> AsyncIterator[HarnessEvent]:
        """Run the configured verify command immediately (for `/verify now` & Web UI button)."""
        async with self._lock:
            try:
                resolved = resolve_verify_config(
                    self.agent.workspace_root,
                    explicit_command=self.verify_command,
                    timeout_seconds=self.verify_timeout_seconds,
                    max_fix_attempts=self.verify_max_fix_attempts,
                    store_path=self.verify_approvals_path,
                    source=("eval" if self._verify_source == "eval" else "flag"),
                )
            except VerifyConfigError as ve:
                self.last_verify_status = "failed"
                yield VerifyFinished(
                    command=self.verify_command or "",
                    status="failed",
                    exit_code=None,
                    duration_ms=0,
                    output_preview=f"Invalid verify config: {ve}",
                    attempt=1,
                )
                return

            if resolved.config is None:
                yield VerifyFinished(
                    command="",
                    status="skipped_no_changes",
                    exit_code=None,
                    duration_ms=0,
                    output_preview=(
                        "No verify command configured. Add .maverick/verify.toml "
                        "(or run `mel verify init`) or pass --verify."
                    ),
                    attempt=0,
                )
                return

            cfg = resolved.config
            if not resolved.is_approved:
                self.last_verify_status = "not_approved"
                yield VerifyFinished(
                    command=cfg.command,
                    status="not_approved",
                    exit_code=None,
                    duration_ms=0,
                    output_preview=(
                        "Project .maverick/verify.toml is not approved "
                        f"(state: {resolved.approval_state or 'unknown'}). "
                        "Run `mel verify approve` to enable."
                    ),
                    attempt=0,
                )
                return

            yield VerifyStarted(command=cfg.command, attempt=1)
            try:
                vres = await asyncio.to_thread(
                    run_verify_command,
                    cfg,
                    self.agent.sandbox,
                    workspace_root=self.agent.workspace_root,
                )
            except asyncio.CancelledError:
                self.agent.sandbox.cancel_running()
                raise

            self.last_verify_status = vres.status
            yield VerifyFinished(
                command=vres.command,
                status=vres.status,
                exit_code=vres.exit_code,
                duration_ms=vres.duration_ms,
                output_preview=vres.output_preview,
                attempt=1,
            )

    def compact_now(self) -> tuple[int, int]:
        """Manually shorten oversized tool outputs and compact history. Returns (before, after)."""
        overhead = self._overhead_tokens()
        target = self.agent.effective_compaction_target_tokens()
        transcript = from_pydantic_messages(self.agent.message_history)
        before = estimate_tokens(transcript, overhead_tokens=overhead)
        stages: list[dict[str, Any]] = []

        shortened = shorten_tool_outputs(
            transcript,
            max_tokens=target,
            overhead_tokens=overhead,
            force=True,
            store=self.agent.output_store,
        )
        after_shorten = estimate_tokens(shortened, overhead_tokens=overhead)
        if after_shorten < before:
            stages.append(
                {
                    "stage": "shorten_tool_outputs",
                    "tokens_saved": before - after_shorten,
                }
            )

        current = shortened
        prev_est = after_shorten
        cached_git: list[str] | None = None
        git_fetched = False

        def _lazy_git() -> list[str] | None:
            nonlocal cached_git, git_fetched
            if not git_fetched:
                cached_git = self.agent.detect_git_changed_files()
                git_fetched = True
            return cached_git

        final_keep: int | None = None
        todos_ovr: list[TodoItem] | None = (
            [] if (self._todo_cleared_pending or not self.todos) else None
        )
        for keep in (DEFAULT_KEEP_RECENT, 4, 2):
            candidate = compact_messages(
                current,
                keep_recent=keep,
                git_changed_files=_lazy_git,
                summarizer=None,
                todos_override=todos_ovr,
            )
            cand_est = estimate_tokens(candidate, overhead_tokens=overhead)
            if cand_est < prev_est:
                stages.append(
                    {
                        "stage": f"compact_keep_{keep}",
                        "tokens_saved": prev_est - cand_est,
                    }
                )
                final_keep = keep
            current = candidate
            prev_est = cand_est
            if cand_est <= target:
                break

        wrapped_sum = self._wrapped_summarizer()
        if wrapped_sum is not None and final_keep is not None:
            llm_succeeded = False

            def _tracked(step_lines: list[str], existing: str) -> str | None:
                nonlocal llm_succeeded
                res = wrapped_sum(step_lines, existing)
                if isinstance(res, str) and res.strip():
                    llm_succeeded = True
                return res

            llm_candidate = compact_messages(
                shortened,
                keep_recent=final_keep,
                git_changed_files=_lazy_git,
                summarizer=_tracked,
            )
            if llm_succeeded:
                llm_est = estimate_tokens(llm_candidate, overhead_tokens=overhead)
                if llm_est < prev_est:
                    stages.append(
                        {
                            "stage": "llm_summarizer",
                            "tokens_saved": prev_est - llm_est,
                        }
                    )
                    current = llm_candidate
                    prev_est = llm_est
                else:
                    stages.append(
                        {"stage": "llm_summarizer_fallback", "tokens_saved": 0}
                    )
            else:
                stages.append({"stage": "llm_summarizer_fallback", "tokens_saved": 0})

        compacted = current
        after = prev_est

        summary_sha256 = ""
        summary_chars = 0
        summary_text = ""
        if compacted and compacted[0].role == "request":
            head_text = "\n".join(
                str(p.content) for p in compacted[0].parts if isinstance(p, TextItem)
            )
            if _is_summary_block(head_text):
                summary_chars = len(head_text)
                summary_sha256 = hashlib.sha256(head_text.encode("utf-8")).hexdigest()[
                    :16
                ]
                if self.agent.trace_summaries:
                    summary_text = format_trace_summary(head_text)

        self.last_compaction_report = CompactionReport(
            did_compact=bool(stages),
            decision_tokens=before,
            decision_source="estimate",
            estimated_tokens=before,
            tokens_before=before,
            tokens_after=after,
            stages=stages,
            summary_sha256=summary_sha256,
            summary_chars=summary_chars,
            summary_text=summary_text,
        )
        self.agent.message_history = to_pydantic_messages(compacted)
        self._last_request_input_tokens = 0
        return before, after

    def reset(self) -> None:
        """Reset conversation history."""
        self._last_request_input_tokens = 0
        self._last_request_model_spec = ""
        self._last_request_message_count = 0
        self.last_compaction_report = None
        self.todos = []
        self._todo_cleared_pending = False
        self._todo_carryover_pending = False
        self.agent.reset()
