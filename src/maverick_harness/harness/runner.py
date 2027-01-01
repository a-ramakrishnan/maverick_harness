import asyncio
import hashlib
import json
import re
import threading
import time
import uuid
from collections.abc import AsyncGenerator, AsyncIterator, Sequence
from contextlib import aclosing, suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic_ai import (
    Agent,
    FunctionToolCallEvent,
    FunctionToolResultEvent,
    UsageLimitExceeded,
    UsageLimits,
)
from pydantic_ai.exceptions import ContentFilterError, UserError
from pydantic_ai.messages import (
    EnqueuedMessagesEvent,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    PartDeltaEvent,
    PartStartEvent,
    RetryPromptPart,
    SystemPromptPart,
    TextPart,
    TextPartDelta,
    ThinkingPart,
    ThinkingPartDelta,
    ToolCallPart,
    ToolCallPartDelta,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.usage import RunUsage

from maverick_harness.agent.factory import (
    ModelPool,
    ProviderHealthTracker,
    build_model_pool,
    parse_model_spec,
)
from maverick_harness.agent.loop import CodingAgent
from maverick_harness.agent.pydantic_adapter import (
    from_pydantic_messages,
    to_pydantic_messages,
)
from maverick_harness.agent.routing import (
    CapabilityRequirement,
    ContextUpgradeChoice,
    check_candidate_fits,
    load_models_config,
    select_context_upgrade_model,
    select_fallback_model,
)
from maverick_harness.context.compaction import (
    CHARS_PER_TOKEN,
    DEFAULT_COMPACTION_RATIO,
    DEFAULT_KEEP_RECENT,
    LATEST_TOOL_RESULT_MAX_CHARS,
    MAX_PINNED_RULES,
    CompactionReport,
    StreamingSecretRedactor,
    _is_summary_block,
    compact_messages,
    estimate_tokens,
    extract_pinned_instructions,
    extract_pins_from_text,
    extract_todos_from_transcript,
    format_date_note,
    format_trace_summary,
    maybe_compact_with_report,
    redact_secrets,
    redact_structure,
    shorten_tool_outputs,
)
from maverick_harness.context.transcript import TextItem
from maverick_harness.harness.budget import (
    BUDGET_WARN_MODEL_NOTE,
    BudgetBreach,
    BudgetTracker,
)
from maverick_harness.harness.cache import (
    CacheBreakTracker,
    compute_prefix_fingerprint,
    normalize_cache_ttl,
)
from maverick_harness.harness.events import (
    AssistantNote,
    AssistantReply,
    AssistantTextDelta,
    AssistantThinking,
    AssistantThinkingDelta,
    BudgetWarning,
    CacheBreak,
    ContextCompacted,
    HarnessEvent,
    HelperProgress,
    LiveTextReset,
    LiveThinkingReset,
    ModelRequestStats,
    ModelSwitch,
    PlanModeChanged,
    ProviderUnavailable,
    QuestionAnswered,
    QuestionAsked,
    RepeatedCall,
    RulePinned,
    RunError,
    SteerDelivered,
    SteerQueued,
    TodoUpdated,
    ToolCallFinished,
    ToolCallStarted,
    ToolOutputDelta,
    TurnStage,
    TurnStarted,
    VerifyFinished,
    VerifyStarted,
)
from maverick_harness.harness.interaction import (
    ACTIVE_HUMAN_INPUT_BRIDGE,
    ACTIVE_STEP_BLOCKED_CALLS,
    EXCLUSIVE_INTERACTION_TOOLS,
    MAX_PLAN_CHARS,
    PLAN_APPROVED_RESULT_PREFIX,
    AwaitingHumanInput,
    HumanInputBridge,
    HumanInputHandler,
    HumanInputRequest,
    SubagentQuestionRaised,
)
from maverick_harness.harness.keep_awake import (
    ACTIVE_KEEP_AWAKE_LEASE,
    get_keep_awake_manager,
)
from maverick_harness.harness.loop_tracker import (
    MUTATING_FILE_TOOLS,
    RepeatDecision,
    RepeatTracker,
    is_permission_denial_result,
    is_tool_error_result,
    workspace_snapshot,
)
from maverick_harness.harness.verify import (
    FallbackVerifySpec,
    VerifyConfigError,
    check_verify_tool_available,
    detect_fallback_verify,
    detect_python_fallback_verify,
    format_verify_failure_note,
    is_missing_tool_result,
    resolve_verify_auto_enabled,
    resolve_verify_config,
    run_verify_command,
)
from maverick_harness.permissions.gate import (
    ACTIVE_DECISION_CONTEXT,
    ACTIVE_TOOL_OUTPUT_CALLBACK,
    check_permission_async,
)
from maverick_harness.tools.interaction import (
    is_question_only_reply,
    looks_like_written_plan,
    resolve_plan_decision,
)
from maverick_harness.tools.sleep import SleepBudget, load_sleep_config
from maverick_harness.tools.todo import (
    TODO_CLEARED_NOTE,
    TodoItem,
    format_todo_carryover_note,
    validate_todo_items,
)
from maverick_harness.tools.web import WebTurnState, parse_web_fetch_trace_summary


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
_FAILED_EDIT_DOOM_LOOP_SUMMARY_PROMPT = (
    "You were stopped because edit_file failed too many times in a row on the "
    "same file. Tools are now disabled. In about 5 short lines, summarize: "
    "(1) what you tried, (2) what is already done, (3) what is blocking you, "
    "and (4) what you need from the user to proceed."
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


def _append_note_to_last_request(
    msgs: list[ModelMessage], note: str
) -> list[ModelMessage]:
    """Append a harness note to the latest ModelRequest without breaking prompt caching.

    Uses ``UserPromptPart`` rather than ``SystemPromptPart`` because adding the first
    mid-conversation ``SystemPromptPart`` causes pydantic-ai's ``AnthropicModel`` to
    prepend an extra preamble block at ``system[0]``, invalidating the entire cached
    prefix. Returning the updated list from ``ProcessHistory`` keeps the note in the
    saved message history so subsequent requests keep the exact same prefix.
    """
    for idx in range(len(msgs) - 1, -1, -1):
        m = msgs[idx]
        if isinstance(m, ModelRequest):
            out = list(msgs)
            out[idx] = ModelRequest(
                parts=[*m.parts, UserPromptPart(content=note)],
                instructions=m.instructions,
                timestamp=m.timestamp,
                run_id=m.run_id,
                metadata=m.metadata,
            )
            return out
    return [*msgs, ModelRequest(parts=[UserPromptPart(content=note)])]


def _budget_warning_from_notice(notice: Any, model_spec: str) -> BudgetWarning:
    return BudgetWarning(
        scope=notice.scope,
        dimension=notice.dimension,
        spent=notice.spent,
        limit=notice.limit,
        percent=notice.percent,
        message=notice.message,
        model_spec=model_spec,
    )


def _preregister_pending_writes(prov_tracker: Any, node: Any) -> None:
    """Pre-register same-step write_file/edit_file calls before concurrent tool dispatch."""
    resp_parts = getattr(getattr(node, "model_response", None), "parts", ())
    for resp_part in resp_parts:
        if not isinstance(resp_part, ToolCallPart):
            continue
        if resp_part.tool_name not in {"write_file", "edit_file"}:
            continue
        p_args: Any = None
        try:
            p_args = resp_part.args_as_dict()
        except Exception:  # noqa: BLE001
            p_args = None
        if not isinstance(p_args, dict):
            continue
        p_path = p_args.get("path")
        if not isinstance(p_path, str) or not p_path.strip():
            continue
        if resp_part.tool_name == "write_file" and (
            set(p_args.keys()) != {"path", "content"}
            or not isinstance(p_args.get("content"), str)
        ):
            continue
        if resp_part.tool_name == "edit_file" and (
            set(p_args.keys()) != {"path", "old_text", "new_text"}
            or not (
                isinstance(p_args.get("old_text"), str)
                and isinstance(p_args.get("new_text"), str)
            )
        ):
            continue
        prov_tracker.begin_pending_write(
            p_path,
            origin=resp_part.tool_name,
            tool_call_id=str(getattr(resp_part, "tool_call_id", "") or ""),
        )


def _reconcile_cancelled_messages(
    partial: list[ModelMessage],
    *,
    pre_turn_len: int,
    pre_turn_history: list[ModelMessage],
    completed_returns: dict[str, ToolReturnPart],
    late: list[tuple[str, dict[str, Any], str]],
    cancel_message: str = "Cancelled by user.",
) -> list[ModelMessage]:
    """Repair dangling tool calls after a mid-turn cancel or error."""
    for m in partial[pre_turn_len:]:
        if not isinstance(m, ModelResponse):
            continue
        for p in m.parts:
            if not isinstance(p, ToolCallPart) or p.tool_call_id in completed_returns:
                continue
            for i, (name, kw, res) in enumerate(late):
                if name == p.tool_name and kw == p.args_as_dict():
                    completed_returns[p.tool_call_id] = ToolReturnPart(
                        tool_name=name,
                        content=(
                            f"{res}\n"
                            "(The turn was stopped, but this call had already finished.)"
                        ),
                        tool_call_id=p.tool_call_id,
                    )
                    del late[i]
                    break
    late.clear()
    if any(isinstance(m, ModelResponse) for m in partial[pre_turn_len:]):
        if cancel_message != "Cancelled by user.":
            return repair_dangling_tool_calls(
                partial,
                completed_returns=completed_returns,
                cancel_message=cancel_message,
            )
        return repair_dangling_tool_calls(
            partial,
            completed_returns=completed_returns,
        )
    return pre_turn_history


def _check_repeats_in_turn_messages(
    messages: list[ModelMessage],
    *,
    repeat_tracker: RepeatTracker,
    processed_call_ids: set[str],
    bash_workspace_changed: dict[str, bool | None],
    pending_repeated_calls: list[RepeatedCall],
    mutated_paths: list[str],
    agent_name: str,
) -> tuple[list[ModelMessage], bool]:
    """Scan new tool returns for repeated calls, returning (updated_messages, mutated)."""
    mutated = False
    call_lookup: dict[str, tuple[str, str, dict[str, Any] | None]] = {}
    for msg in messages:
        if isinstance(msg, ModelResponse):
            for part in msg.parts:
                if isinstance(part, ToolCallPart) and part.tool_call_id:
                    try:
                        args_dict: dict[str, Any] | None = part.args_as_dict()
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
                        args_preview=_format_args_preview(args_json, args_dict),
                        count=decision.count,
                        action="noted",
                        agent_name=agent_name,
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
                        args_preview=_format_args_preview(args_json, args_dict),
                        count=decision.count,
                        action="stopped",
                        agent_name=agent_name,
                    )
                )
                raise _DoomLoopDetected(decision, updated_messages)

            content_str = str(part.content)
            succeeded = not is_tool_error_result(content_str)
            permission_denied = is_permission_denial_result(content_str)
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
                mutated = True
                if (
                    tool_name in MUTATING_FILE_TOOLS
                    and isinstance(args_dict, dict)
                    and isinstance(args_dict.get("path"), str)
                    and args_dict["path"].strip()
                ):
                    mutated_paths.append(args_dict["path"].strip())
            repeat_tracker.record_tool_result(
                tool_name,
                succeeded=succeeded,
                workspace_changed=ws_changed,
                command=str(cmd) if cmd is not None else None,
                args=args_json,
                permission_denied=permission_denied,
            )
            result_decision = repeat_tracker.last_result_decision
            if result_decision is not None and result_decision.action == "note":
                if decision.action == "none":
                    pending_repeated_calls.append(
                        RepeatedCall(
                            tool_name=tool_name,
                            args_preview=_format_args_preview(args_json, args_dict),
                            count=result_decision.count,
                            action="noted",
                            agent_name=agent_name,
                        )
                    )
                    cur_part = new_parts[part_idx]
                    assert isinstance(cur_part, ToolReturnPart)
                    new_content = (
                        cur_part.content + result_decision.note
                        if isinstance(cur_part.content, str)
                        else f"{cur_part.content}{result_decision.note}"
                    )
                    new_parts[part_idx] = ToolReturnPart(
                        tool_name=cur_part.tool_name,
                        content=new_content,
                        tool_call_id=cur_part.tool_call_id,
                        timestamp=cur_part.timestamp,
                        metadata=cur_part.metadata,
                        outcome=cur_part.outcome,
                    )
                    extra_system_parts.append(
                        SystemPromptPart(content=result_decision.note.strip())
                    )
                    msg_modified = True
            elif result_decision is not None and result_decision.action == "stop":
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
                        args_preview=_format_args_preview(args_json, args_dict),
                        count=result_decision.count,
                        action="stopped",
                        agent_name=agent_name,
                    )
                )
                raise _DoomLoopDetected(result_decision, updated_messages)
        if msg_modified:
            updated_messages[msg_idx] = ModelRequest(
                parts=[*new_parts, *extra_system_parts],
                instructions=msg.instructions,
                timestamp=msg.timestamp,
                run_id=msg.run_id,
                metadata=msg.metadata,
            )
    return updated_messages, mutated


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
                        repaired.append(
                            ModelRequest(
                                parts=[*next_msg.parts, *missing],
                                instructions=next_msg.instructions,
                                timestamp=next_msg.timestamp,
                                run_id=next_msg.run_id,
                                metadata=next_msg.metadata,
                            )
                        )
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


def _collect_processed_call_ids(history: Sequence[ModelMessage]) -> set[str]:
    """Return tool_call_ids already present in ``history`` before the current turn."""
    ids: set[str] = set()
    for msg in history:
        if isinstance(msg, ModelRequest):
            for part in msg.parts:
                if isinstance(part, ToolReturnPart) and part.tool_call_id:
                    ids.add(part.tool_call_id)
        elif isinstance(msg, ModelResponse):
            for part in msg.parts:
                if isinstance(part, ToolCallPart) and part.tool_call_id:
                    ids.add(part.tool_call_id)
    return ids


def _safe_reset_context_var(var: Any, token: Any) -> None:
    """Reset a ContextVar token without failing if finalized in a different context (F179)."""
    if token is None:
        return
    with suppress(ValueError):
        var.reset(token)


DEFAULT_THINKING_QUIET_SECONDS = 2.0
_LIVE_OUTPUT_BRIDGE_MAX_BUFFERED_CHARS = 131_072
_LIVE_OUTPUT_BRIDGE_TRIM_TO_CHARS = 65_536


class _LiveToolOutputBridge:
    """Thread-safe bounded bridge from sandbox worker threads to the runner's asyncio queue.

    Redacts secrets (F245) BEFORE buffering/trimming so a cut under flood (e.g. `yes`) can
    never split an API key or private key block and let half of it escape. Coalesces rapid
    bursts so the event loop receives at most one wakeup per drain cycle.
    """

    def __init__(
        self,
        loop: asyncio.AbstractEventLoop,
        queue: asyncio.Queue[HarnessEvent],
        *,
        max_buffered_chars: int = _LIVE_OUTPUT_BRIDGE_MAX_BUFFERED_CHARS,
        trim_to_chars: int = _LIVE_OUTPUT_BRIDGE_TRIM_TO_CHARS,
    ) -> None:
        self._loop = loop
        self._queue = queue
        self._max_buffered_chars = max_buffered_chars
        self._trim_to_chars = min(trim_to_chars, max_buffered_chars)
        self._lock = threading.Lock()
        self._buffers: dict[tuple[str, Literal["stdout", "stderr"]], str] = {}
        self._redactors: dict[
            tuple[str, Literal["stdout", "stderr"]], StreamingSecretRedactor
        ] = {}
        self._scheduled = False
        self._closed = False

    def _append_safe_locked(
        self, key: tuple[str, Literal["stdout", "stderr"]], safe_text: str
    ) -> None:
        if not safe_text:
            return
        combined = self._buffers.get(key, "") + safe_text
        if len(combined) > self._max_buffered_chars:
            combined = combined[-self._trim_to_chars :]
        self._buffers[key] = combined

    def push(
        self,
        call_id: str,
        stream: Literal["stdout", "stderr"],
        text: str,
    ) -> None:
        if not text or not call_id:
            return
        should_schedule = False
        with self._lock:
            if self._closed:
                return
            key = (call_id, stream)
            redactor = self._redactors.get(key)
            if redactor is None:
                redactor = StreamingSecretRedactor(command_output=True)
                self._redactors[key] = redactor
            safe_text = redactor.feed(text)
            if safe_text:
                self._append_safe_locked(key, safe_text)
                if not self._scheduled:
                    self._scheduled = True
                    should_schedule = True
        if should_schedule:
            with suppress(RuntimeError):
                self._loop.call_soon_threadsafe(self.drain)

    def flush_call(self, call_id: str) -> None:
        """Flush buffered redactor tails for one finished tool call and drain to the queue."""
        if not call_id:
            self.drain()
            return
        with self._lock:
            for stream in ("stdout", "stderr"):
                key: tuple[str, Literal["stdout", "stderr"]] = (call_id, stream)
                redactor = self._redactors.pop(key, None)
                if redactor is not None:
                    self._append_safe_locked(key, redactor.flush())
        self.drain()

    def drain(self) -> None:
        with self._lock:
            items = list(self._buffers.items())
            self._buffers.clear()
            self._scheduled = False
        for (call_id, stream), text in items:
            if text:
                self._queue.put_nowait(
                    ToolOutputDelta(
                        tool_call_id=call_id,
                        tool_name="run_bash",
                        stream=stream,
                        text=text,
                    )
                )

    def close(self) -> None:
        with self._lock:
            self._closed = True
            for key, redactor in list(self._redactors.items()):
                self._append_safe_locked(key, redactor.flush())
            self._redactors.clear()
        self.drain()


def _extract_thinking_from_response(resp: ModelResponse) -> str:
    """Extract concatenated ThinkingPart text from a completed ModelResponse."""
    chunks = [
        p.content
        for p in resp.parts
        if isinstance(p, ThinkingPart) and p.content and p.content.strip()
    ]
    return "\n\n".join(chunks)


async def _stream_request_deltas(
    node: Any,
    run_ctx: Any,
    emitted_text_flag: list[bool],
    *,
    emit_stages: bool = False,
    request_index: int = 0,
    thinking_quiet_seconds: float = DEFAULT_THINKING_QUIET_SECONDS,
    emitted_thinking_reqs: set[int] | None = None,
) -> AsyncGenerator[
    AssistantTextDelta | AssistantThinkingDelta | AssistantThinking | TurnStage,
    None,
]:
    """Stream text/thinking deltas (and optional stage updates) from a ModelRequestNode."""
    async with node.stream(run_ctx) as request_stream:
        first_in_request = True
        current_stage = "reading"
        current_tool = ""
        thinking_chunks: list[str] = []
        thinking_started_at: float | None = None
        thinking_ended_at: float | None = None
        last_thinking_at: float | None = None
        quiet_limit = max(0.0, float(thinking_quiet_seconds))

        stream_iter = request_stream.__aiter__()
        next_task: asyncio.Task[Any] | None = None
        try:
            while True:
                if next_task is None:
                    next_task = asyncio.create_task(stream_iter.__anext__())
                if (
                    emit_stages
                    and current_stage == "thinking"
                    and last_thinking_at is not None
                    and quiet_limit > 0.0
                ):
                    remaining = quiet_limit - (time.monotonic() - last_thinking_at)
                    if remaining <= 0.0:
                        current_stage = "preparing_next_step"
                        yield TurnStage(
                            stage="preparing_next_step",
                            request_index=request_index,
                        )
                        continue
                    done, _ = await asyncio.wait({next_task}, timeout=remaining)
                    if not done:
                        current_stage = "preparing_next_step"
                        yield TurnStage(
                            stage="preparing_next_step",
                            request_index=request_index,
                        )
                        continue
                    try:
                        ev = next_task.result()
                    except StopAsyncIteration:
                        next_task = None
                        break
                    next_task = None
                else:
                    try:
                        ev = await next_task
                    except StopAsyncIteration:
                        next_task = None
                        break
                    next_task = None

                if emit_stages:
                    if isinstance(ev, PartStartEvent):
                        if isinstance(ev.part, ThinkingPart):
                            now = time.monotonic()
                            if thinking_started_at is None:
                                thinking_started_at = now
                            last_thinking_at = now
                            thinking_ended_at = now
                            if current_stage != "thinking":
                                current_stage = "thinking"
                                yield TurnStage(
                                    stage="thinking", request_index=request_index
                                )
                            t_chunk = ev.part.content or ""
                            if t_chunk:
                                thinking_chunks.append(t_chunk)
                                yield AssistantThinkingDelta(
                                    text=t_chunk, request_index=request_index
                                )
                        elif isinstance(ev.part, ToolCallPart):
                            if (
                                current_stage == "thinking"
                                and last_thinking_at is not None
                            ):
                                now = time.monotonic()
                                cap = (
                                    last_thinking_at + quiet_limit
                                    if quiet_limit > 0.0
                                    else now
                                )
                                thinking_ended_at = max(
                                    thinking_ended_at or now, min(now, cap)
                                )
                            tool_name = getattr(ev.part, "tool_name", "") or ""
                            if current_stage != "preparing_step" or (
                                tool_name and tool_name != current_tool
                            ):
                                current_stage = "preparing_step"
                                current_tool = tool_name
                                yield TurnStage(
                                    stage="preparing_step",
                                    tool_name=tool_name,
                                    request_index=request_index,
                                )
                    elif isinstance(ev, PartDeltaEvent):
                        if isinstance(ev.delta, ThinkingPartDelta):
                            t_chunk = getattr(ev.delta, "content_delta", None) or ""
                            if t_chunk:
                                now = time.monotonic()
                                if thinking_started_at is None:
                                    thinking_started_at = now
                                last_thinking_at = now
                                thinking_ended_at = now
                                if current_stage != "thinking":
                                    current_stage = "thinking"
                                    yield TurnStage(
                                        stage="thinking", request_index=request_index
                                    )
                                thinking_chunks.append(t_chunk)
                                yield AssistantThinkingDelta(
                                    text=t_chunk, request_index=request_index
                                )
                        elif isinstance(ev.delta, ToolCallPartDelta):
                            if (
                                current_stage == "thinking"
                                and last_thinking_at is not None
                            ):
                                now = time.monotonic()
                                cap = (
                                    last_thinking_at + quiet_limit
                                    if quiet_limit > 0.0
                                    else now
                                )
                                thinking_ended_at = max(
                                    thinking_ended_at or now, min(now, cap)
                                )
                            tool_name = getattr(ev.delta, "tool_name_delta", None) or ""
                            if current_stage != "preparing_step":
                                current_stage = "preparing_step"
                                current_tool = tool_name
                                yield TurnStage(
                                    stage="preparing_step",
                                    tool_name=tool_name,
                                    request_index=request_index,
                                )
                text = ""
                if isinstance(ev, PartStartEvent) and isinstance(ev.part, TextPart):
                    text = ev.part.content
                elif isinstance(ev, PartDeltaEvent) and isinstance(
                    ev.delta, TextPartDelta
                ):
                    text = ev.delta.content_delta
                if text:
                    if emit_stages:
                        if current_stage == "thinking" and last_thinking_at is not None:
                            now = time.monotonic()
                            cap = (
                                last_thinking_at + quiet_limit
                                if quiet_limit > 0.0
                                else now
                            )
                            thinking_ended_at = max(
                                thinking_ended_at or now, min(now, cap)
                            )
                        if current_stage != "writing":
                            current_stage = "writing"
                            yield TurnStage(
                                stage="writing", request_index=request_index
                            )
                    if not emit_stages and first_in_request and emitted_text_flag[0]:
                        text = "\n\n" + text
                    first_in_request = False
                    emitted_text_flag[0] = True
                    yield AssistantTextDelta(text=text, request_index=request_index)
        finally:
            if next_task is not None and not next_task.done():
                next_task.cancel()
            if next_task is not None:
                with suppress(BaseException):
                    await next_task

        if emit_stages and thinking_chunks:
            full_thinking = "".join(thinking_chunks)
            if full_thinking.strip():
                t_start = thinking_started_at or time.monotonic()
                t_end = thinking_ended_at or t_start
                dur_ms = max(0, int((t_end - t_start) * 1000))
                if emitted_thinking_reqs is not None:
                    emitted_thinking_reqs.add(request_index)
                yield AssistantThinking(
                    text=full_thinking,
                    request_index=request_index,
                    duration_ms=dur_ms,
                )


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
        if decision.reason == "failed_edits":
            target = f" on '{decision.target_path}'" if decision.target_path else ""
            msg = (
                f"Doom-loop detected: '{decision.tool_name}' failed "
                f"{decision.count} times in a row{target}. "
                "Stopping to ask the user how to proceed."
            )
        else:
            msg = (
                f"Doom-loop detected: '{decision.tool_name}' was called "
                f"{decision.count} times with identical arguments."
            )
        super().__init__(msg)


class _BudgetExceeded(Exception):
    """Internal signal raised when a turn or session cost/token limit is reached."""

    def __init__(
        self,
        breach: BudgetBreach,
        messages: list[ModelMessage] | None = None,
    ) -> None:
        self.breach = breach
        self.messages = list(messages) if messages is not None else None
        super().__init__(
            f"Budget exceeded ({breach.scope} {breach.dimension}: {breach.spent} / {breach.limit})"
        )


class _ContextWindowUpgrade(Exception):
    """Internal signal raised when main context exceeds current model's window and a bigger model fits."""

    def __init__(
        self,
        choice: ContextUpgradeChoice,
        messages: list[ModelMessage],
    ) -> None:
        self.choice = choice
        self.messages = list(messages)
        super().__init__(choice.format_detail())


@dataclass
class PendingSteer:
    """One mid-turn user steer message tracked by HarnessRunner (M45)."""

    steer_id: str
    text: str
    enqueue_id: str | None = None
    delivered: bool = False
    confirmed: bool = False
    delivered_at_responses: int = -1


def _count_model_responses(messages: Sequence[ModelMessage]) -> int:
    return sum(1 for m in messages if isinstance(m, ModelResponse))


def _build_steer_request(item: PendingSteer) -> ModelRequest:
    """Build a ModelRequest tagged with ``item.steer_id`` for exact identity removal."""
    return ModelRequest(
        parts=[
            UserPromptPart(content=item.text),
            UserPromptPart(content=format_date_note()),
        ],
        metadata={"mel_steer_id": item.steer_id},
    )


_REJECTED_TOOL_RESULT_NOTE = "[Tool output withheld: the provider rejected this result]"

_REJECTION_STATUS_PATTERNS = (
    re.compile(r"\bstatus[_\s-]*code\s*[:=]\s*(400|413|422)\b", re.IGNORECASE),
    re.compile(
        r"\bhttp(?:/\d+(?:\.\d+)?)?\s*(?:error|status)?\s*[:=]?\s*(400|413|422)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\berror\s+code\s*[:=]\s*(400|413|422)\b", re.IGNORECASE),
    re.compile(r"\bstatus\s*[:=]\s*(400|413|422)\b", re.IGNORECASE),
    re.compile(r"^\s*(400|413|422)\b", re.IGNORECASE),
    re.compile(
        r"\b(?:returned|response|error|failed\s+with)\s*[:=(]?\s*(400|413|422)\b",
        re.IGNORECASE,
    ),
)

_REJECTION_TEXT_MARKERS = (
    "badrequesterror",
    "unprocessableentityerror",
    "invalid_request_error",
    "content_filter",
    "content filter",
    "content policy",
    "usage policy",
    "cyber_policy",
    "cybersecurity risk",
    "prompt is too long",
    "context_length_exceeded",
    "maximum context length",
    "request_too_large",
    "payload too large",
    "input is too long",
)


_BILLING_ERROR_MARKERS = (
    "credit balance is too low",
    "insufficient_quota",
    "insufficient credits",
    "insufficient balance",
    "out of credits",
    "billing hard limit",
    "billing_not_active",
    "exceeded your current quota",
    "payment required",
)


def _is_request_rejection_error(
    exc: BaseException,
    msg: str,
    *,
    status_code: int | None,
    err_kind: str,
) -> bool:
    """Return True when the provider rejected the request payload itself (F98/F99).

    Matches content filters, context limits, and HTTP 400/413/422 rejections.
    Returns False for transient failures (429/5xx), auth errors (401/403), and
    billing/credit errors (e.g. Anthropic HTTP 400 "credit balance is too low").
    """
    if isinstance(exc, (ContentFilterError, _ContextLimitExceeded)):
        return True
    if err_kind == "policy_refusal":
        return True
    if err_kind in {"auth_error", "rate_limit", "server_error", "model_unreachable"}:
        return False
    lower = msg.lower()
    if any(marker in lower for marker in _BILLING_ERROR_MARKERS):
        return False
    if status_code in {400, 413, 422}:
        return True
    if status_code is not None and (
        status_code in {401, 403, 429} or status_code >= 500
    ):
        return False
    for pat in _REJECTION_STATUS_PATTERNS:
        if pat.search(msg):
            return True
    return any(marker in lower for marker in _REJECTION_TEXT_MARKERS)


def _redact_newest_unanswered_tool_results(
    messages: list[ModelMessage],
    *,
    note: str = _REJECTED_TOOL_RESULT_NOTE,
) -> list[ModelMessage]:
    """Replace ToolReturnPart contents after the last ModelResponse with ``note`` (F98).

    Earlier tool results already succeeded in prior requests and are preserved.
    """
    last_resp_idx = -1
    for idx in range(len(messages) - 1, -1, -1):
        if isinstance(messages[idx], ModelResponse):
            last_resp_idx = idx
            break
    if last_resp_idx < 0 or last_resp_idx == len(messages) - 1:
        return messages
    updated = list(messages)
    for idx in range(last_resp_idx + 1, len(updated)):
        msg = updated[idx]
        if not isinstance(msg, ModelRequest):
            continue
        if not any(isinstance(p, ToolReturnPart) for p in msg.parts):
            continue
        new_parts = [
            (
                ToolReturnPart(
                    tool_name=p.tool_name,
                    content=note,
                    tool_call_id=p.tool_call_id,
                    timestamp=p.timestamp,
                    metadata=p.metadata,
                    outcome=p.outcome,
                )
                if isinstance(p, ToolReturnPart)
                else p
            )
            for p in msg.parts
        ]
        updated[idx] = ModelRequest(
            parts=new_parts,
            instructions=msg.instructions,
            timestamp=msg.timestamp,
            run_id=msg.run_id,
            metadata=msg.metadata,
        )
    return updated


def _strip_steer_messages(
    messages: list[ModelMessage], steer_ids: set[str]
) -> list[ModelMessage]:
    """Remove ModelRequests belonging to ``steer_ids`` without matching by text."""
    if not steer_ids or not messages:
        return messages
    return [
        m
        for m in messages
        if not (
            isinstance(m, ModelRequest)
            and isinstance(m.metadata, dict)
            and m.metadata.get("mel_steer_id") in steer_ids
        )
    ]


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
        emit_live_stages: bool = False,
        thinking_quiet_seconds: float = DEFAULT_THINKING_QUIET_SECONDS,
        verify_enabled: bool = True,
        verify_command: str | None = None,
        verify_timeout_seconds: int | None = None,
        verify_max_fix_attempts: int | None = None,
        verify_approvals_path: Path | None = None,
        verify_source: str = "flag",
        is_subagent: bool = False,
        surface: str = "",
        session_id: str = "",
        budget_tracker: BudgetTracker | None = None,
        provider_health: ProviderHealthTracker | None = None,
        human_input_handler: HumanInputHandler | None = None,
    ) -> None:
        self._agent = agent
        self._lock = asyncio.Lock()
        self.stream_text = stream_text
        self.emit_live_stages = emit_live_stages
        self.thinking_quiet_seconds = max(0.0, float(thinking_quiet_seconds))
        self.verify_enabled = verify_enabled
        self.verify_command = verify_command
        self.verify_timeout_seconds = verify_timeout_seconds
        self.verify_max_fix_attempts = verify_max_fix_attempts
        self.verify_approvals_path = verify_approvals_path
        self._verify_source = "eval" if verify_source == "eval" else "flag"
        self._turn_active: bool = False
        self._active_run: Any = None
        self._pending_steers: list[PendingSteer] = []
        self._delivered_steer_ids: set[str] = set()
        self._drained_steer_ids: set[str] = set()
        self._pending_steer_events: list[SteerDelivered] = []
        self._live_turn_events: asyncio.Queue[HarnessEvent] | None = None
        self._stopped_helper_progress: list[HelperProgress] = []
        self.is_subagent = is_subagent
        self.surface = surface
        self.session_id = session_id
        self.human_input_handler: HumanInputHandler | None = human_input_handler
        self.budget_tracker: BudgetTracker = (
            budget_tracker if budget_tracker is not None else BudgetTracker()
        )
        if self.budget_tracker.cache_ttl is None:
            self.budget_tracker.cache_ttl = agent.cache_ttl
        self._agent.budget_tracker = self.budget_tracker
        self.cache_tracker: CacheBreakTracker = CacheBreakTracker(
            cache_ttl=agent.cache_ttl
        )
        self.last_request_at: str = ""
        self.last_verify_status: str = ""
        self._missing_verify_tools_noted: set[str] = set()
        self._unattended_auto_verify_noted: set[str] = set()
        self._max_context_cap_noted: bool = False
        self.provider_health: ProviderHealthTracker = (
            provider_health if provider_health is not None else ProviderHealthTracker()
        )
        self._agent.provider_health = self.provider_health
        self.model_pool: ModelPool | None = None
        self.primary_model_spec: str = agent.model_spec
        self._last_known_model_spec: str = agent.model_spec
        self._on_fallback: bool = False
        self._fallback_trigger_kind: str = ""
        self._fallback_source_provider: str = ""
        if context_window is not None:
            self._agent.context_window = context_window
        if max_context_tokens is not None:
            self._agent.max_context_tokens = max_context_tokens
        if compaction_target_tokens is not None:
            self._agent.compaction_target_tokens = compaction_target_tokens
        self._last_request_input_tokens = 0
        self._last_request_cache_read_tokens = 0
        self._last_request_estimated_input = 0
        self._last_request_model_spec = ""
        self._last_request_message_count = 0
        self._ollama_ctx_warned_models: set[str] = set()
        self.last_compaction_report: CompactionReport | None = None
        self.live_messages: list[ModelMessage] | None = None
        self.decision_counts: dict[str, int] = {}
        self.todos: list[TodoItem] = extract_todos_from_messages(agent.message_history)
        self._todo_cleared_pending: bool = False
        self._todo_carryover_pending: bool = False
        self._pending_plan_mode_note: str = ""
        self._todo_step_count: int = 0
        self._todo_tool_call_count: int = 0

    def refresh_pool(self, *, probe_timeout: float = 0.35) -> ModelPool:
        """Refresh the live model pool (with a cheap local Ollama/LM Studio probe)."""
        pool = build_model_pool(
            default_model=self.agent.model_spec,
            health=self.provider_health,
            load_env=False,
            probe_timeout=probe_timeout,
        )
        self.model_pool = pool
        return pool

    def _current_pool(self, *, probe_timeout: float = 0.35) -> ModelPool:
        """Return an up-to-date ModelPool reflecting current provider health."""
        if self.model_pool is not None:
            return build_model_pool(
                default_model=self.agent.model_spec,
                ollama_models=[
                    s.split(":", 1)[1]
                    for s in self.model_pool.models_by_provider.get("ollama", ())
                    if ":" in s
                ],
                lmstudio_models=[
                    s.split(":", 1)[1]
                    for s in self.model_pool.models_by_provider.get("lmstudio", ())
                    if ":" in s
                ],
                health=self.provider_health,
                load_env=False,
            )
        return self.refresh_pool(probe_timeout=probe_timeout)

    def _reset_request_token_tracking(self) -> None:
        self._last_request_input_tokens = 0
        self._last_request_cache_read_tokens = 0
        self._last_request_estimated_input = 0
        self._last_request_message_count = 0
        self._last_request_model_spec = self.agent.model_spec

    def _find_context_upgrade(
        self, messages: Sequence[ModelMessage]
    ) -> ContextUpgradeChoice | None:
        """Return a larger-window model choice when main context crosses the compaction threshold."""
        if self.is_subagent:
            return None
        # F72: an explicit --max-context-tokens cap triggers compaction on any model,
        # so switching to a bigger model wouldn't avoid it — keep compacting instead.
        if self.agent.max_context_tokens is not None:
            return None
        cur_window = self.agent.effective_context_window()
        if cur_window <= 0:
            return None
        compaction_threshold = int(cur_window * DEFAULT_COMPACTION_RATIO)
        transcript = from_pydantic_messages(list(messages))
        est_tokens = estimate_tokens(
            transcript, overhead_tokens=self._overhead_tokens()
        )
        effective_ctx = max(est_tokens, self._last_request_input_tokens)
        if effective_ctx <= compaction_threshold:
            return None
        pool = self._current_pool()
        choice, _skipped = select_context_upgrade_model(
            current_model=self.agent.model_spec,
            current_window=cur_window,
            context_tokens=effective_ctx,
            trigger_tokens=compaction_threshold,
            pool=pool,
            workspace_root=self.agent.workspace_root,
            requires_tools=bool(self.agent.frozen_tool_names),
        )
        return choice

    def _apply_context_upgrade(self, choice: ContextUpgradeChoice) -> ModelSwitch:
        """Switch the main agent to ``choice.target_model`` without compacting."""
        old_model = self.agent.model_spec
        if (
            self.agent.context_window is not None
            and self.agent.context_window < choice.target_window
        ):
            self.agent.context_window = None
        self.agent.switch_model(choice.target_model, compact_if_needed=False)
        self.primary_model_spec = self.agent.model_spec
        self._last_known_model_spec = self.agent.model_spec
        self._on_fallback = False
        self._fallback_trigger_kind = ""
        self._fallback_source_provider = ""
        self.budget_tracker.invalidate_prompt_cache(old_model)
        self._reset_request_token_tracking()
        return ModelSwitch(
            from_model=old_model,
            to_model=self.agent.model_spec,
            reason="context_window",
            detail=choice.format_detail(),
        )

    def _maybe_return_to_main_model(self, user_prompt: str) -> ModelSwitch | None:
        """At turn start, return from a fallback to the primary model once healthy again."""
        if self.is_subagent or not self._on_fallback:
            return None
        target = self.primary_model_spec
        if not target or target == self.agent.model_spec:
            self._on_fallback = False
            return None
        pool = self._current_pool()
        probe_msgs: list[ModelMessage] = list(self.agent.message_history)
        if user_prompt:
            probe_msgs.append(ModelRequest(parts=[UserPromptPart(content=user_prompt)]))
        est_tokens = estimate_tokens(
            from_pydantic_messages(probe_msgs),
            overhead_tokens=self._overhead_tokens(),
        )
        fits, _reason, _cap = check_candidate_fits(
            target,
            pool=pool,
            req=CapabilityRequirement(
                min_context_tokens=est_tokens,
                requires_tools=bool(self.agent.frozen_tool_names),
            ),
        )
        if not fits:
            return None
        old_model = self.agent.model_spec
        try:
            self.agent.switch_model(target)
        except Exception:  # noqa: BLE001
            return None
        try:
            prov, _ = parse_model_spec(target)
        except ValueError:
            prov = "main provider"
        self._on_fallback = False
        self._fallback_trigger_kind = ""
        self._fallback_source_provider = ""
        self._last_known_model_spec = self.agent.model_spec
        self.budget_tracker.invalidate_prompt_cache(old_model)
        self._reset_request_token_tracking()
        return ModelSwitch(
            from_model=old_model,
            to_model=self.agent.model_spec,
            reason="return_to_main",
            detail=f"{prov} healthy again; returning to main model",
        )

    @property
    def turn_active(self) -> bool:
        """Return True while ``run_turn`` is executing."""
        return self._turn_active

    def steer(self, text: str) -> PendingSteer | None:
        """Inject a mid-turn steer message without cancelling the running turn (M45).

        Safe to call while a turn is running (including during a long command,
        open approval, question, verify step, or model switch). Returns the
        created :class:`PendingSteer`, or ``None`` if no turn is active or
        ``text`` is empty.
        """
        clean = (text or "").strip()
        if not clean or not self._turn_active:
            return None
        item = PendingSteer(
            steer_id=f"steer-{uuid.uuid4().hex[:8]}",
            text=clean,
        )
        self._pending_steers.append(item)
        if self._active_run is not None:
            try:
                item.enqueue_id = self._active_run.enqueue(
                    _build_steer_request(item), priority="asap"
                )
            except (UserError, RuntimeError):
                # The active pydantic-ai run just closed; run_turn will drain
                # item before finishing so it is delivered exactly once.
                item.enqueue_id = None
        if self._live_turn_events is not None:
            self._live_turn_events.put_nowait(
                SteerQueued(steer_id=item.steer_id, text=clean)
            )
        return item

    def pending_steers(self) -> list[PendingSteer]:
        """Return undelivered steer messages currently waiting for the next step."""
        return [s for s in self._pending_steers if not s.delivered]

    def drain_stopped_helper_progress(self) -> list[HelperProgress]:
        """Return and clear any partial helper notes captured when Stop interrupted a helper (F133)."""
        items = list(self._stopped_helper_progress)
        self._stopped_helper_progress.clear()
        return items

    def drain_undelivered_steers(self) -> list[str]:
        """Remove and return all unconfirmed steer texts in FIFO order (Stop/Ctrl-C/error).

        Also strips any already-sent (but unanswered) steer requests from saved
        history by ``steer_id`` so a steer is never both in history and handed back.
        """
        texts: list[str] = []
        for item in self._pending_steers:
            if item.confirmed:
                continue
            if self._active_run is not None and item.enqueue_id:
                with suppress(Exception):
                    self._active_run.dequeue(item.enqueue_id)
            self._drained_steer_ids.add(item.steer_id)
            texts.append(item.text)
        self._pending_steers.clear()
        if self._drained_steer_ids:
            self.agent.message_history = _strip_steer_messages(
                self.agent.message_history, self._drained_steer_ids
            )
            if self.live_messages is not None:
                self.live_messages = _strip_steer_messages(
                    self.live_messages, self._drained_steer_ids
                )
        return texts

    def _confirm_delivered_steers(self, response_count: int) -> None:
        """Confirm delivered steers once a subsequent ModelResponse has succeeded."""
        if not self._pending_steers:
            return
        for item in self._pending_steers:
            if (
                item.delivered
                and not item.confirmed
                and item.delivered_at_responses >= 0
                and response_count > item.delivered_at_responses
            ):
                item.confirmed = True
        self._pending_steers = [s for s in self._pending_steers if not s.confirmed]

    def _mark_steer_delivered(
        self,
        item: PendingSteer,
        *,
        repeat_tracker: RepeatTracker,
        response_count: int,
    ) -> None:
        if item.delivered or item.steer_id in self._delivered_steer_ids:
            item.delivered = True
            return
        item.delivered = True
        item.delivered_at_responses = response_count
        self._delivered_steer_ids.add(item.steer_id)
        repeat_tracker.reset()
        self._pending_steer_events.append(
            SteerDelivered(steer_id=item.steer_id, text=item.text)
        )

    def _sync_delivered_steers(
        self,
        run: Any,
        *,
        repeat_tracker: RepeatTracker,
        confirm_existing: bool = True,
    ) -> None:
        """Confirm completed steers and detect newly drained steers on ``run``."""
        if not self._pending_steers:
            return
        resp_count = 0
        if run is not None:
            with suppress(Exception):
                resp_count = _count_model_responses(run.all_messages())
            if confirm_existing:
                self._confirm_delivered_steers(resp_count)
            try:
                still_queued = {
                    pm.enqueue_id for pm in (getattr(run, "pending_messages", ()) or ())
                }
            except Exception:  # noqa: BLE001
                still_queued = set()
            for item in self._pending_steers:
                if (
                    not item.delivered
                    and item.enqueue_id is not None
                    and item.enqueue_id not in still_queued
                ):
                    self._mark_steer_delivered(
                        item,
                        repeat_tracker=repeat_tracker,
                        response_count=resp_count,
                    )

    def _sync_delivered_steer_by_enqueue_id(
        self,
        enqueue_id: str,
        *,
        repeat_tracker: RepeatTracker,
        response_count: int,
    ) -> None:
        if not enqueue_id or not self._pending_steers:
            return
        for item in self._pending_steers:
            if not item.delivered and item.enqueue_id == enqueue_id:
                self._mark_steer_delivered(
                    item,
                    repeat_tracker=repeat_tracker,
                    response_count=response_count,
                )

    def _requeue_undelivered_steers_onto(self, run: Any) -> None:
        for item in self._pending_steers:
            if not item.delivered:
                item.enqueue_id = run.enqueue(
                    _build_steer_request(item), priority="asap"
                )

    def _dequeue_undelivered_steers_from(self, run: Any) -> None:
        if run is None:
            return
        for item in self._pending_steers:
            if not item.delivered and item.enqueue_id:
                with suppress(Exception):
                    run.dequeue(item.enqueue_id)

    def _consume_late_steers(
        self,
        turn_messages: list[ModelMessage],
        *,
        repeat_tracker: RepeatTracker,
    ) -> bool:
        """Append any steers still undelivered after a run finishes so they run once."""
        late = [s for s in self._pending_steers if not s.delivered]
        if not late:
            return False
        resp_count = _count_model_responses(turn_messages)
        for ls in late:
            turn_messages.append(_build_steer_request(ls))
            self._mark_steer_delivered(
                ls, repeat_tracker=repeat_tracker, response_count=resp_count
            )
        return True

    def _reset_turn_agent_buffers(self) -> None:
        self.agent.subagent_usage[:] = [0, 0, 0, 0]
        self.agent.summarizer_usage[:] = [0, 0, 0, 0]
        self.agent.subagent_compactions.clear()
        self.agent.pending_decisions.clear()
        self.agent.subagent_decisions.clear()
        self.agent.subagent_repeated_calls.clear()
        self.agent.subagent_budget_warnings.clear()
        self.agent.subagent_model_request_stats.clear()
        self.agent.subagent_model_switches.clear()
        self.agent.late_tool_results.clear()
        self._pending_steers.clear()
        self._delivered_steer_ids.clear()
        self._drained_steer_ids.clear()
        self._pending_steer_events.clear()
        self._active_run = None

    def _save_partial_turn_history(
        self,
        *,
        active_run: Any,
        fallback_msgs: list[ModelMessage],
        pre_turn_len: int,
        pre_turn_history: list[ModelMessage],
        completed_returns: dict[str, ToolReturnPart],
        cancel_message: str,
        redact_newest_tool_results: bool = False,
    ) -> None:
        """Preserve completed turn steps in history on cancel/error (F97/F98), stripping drained steers."""
        partial_msgs = (
            list(active_run.all_messages())
            if active_run is not None
            else list(fallback_msgs)
        )
        reconciled = _strip_steer_messages(
            _reconcile_cancelled_messages(
                partial_msgs,
                pre_turn_len=pre_turn_len,
                pre_turn_history=pre_turn_history,
                completed_returns=completed_returns,
                late=self.agent.late_tool_results,
                cancel_message=cancel_message,
            ),
            self._drained_steer_ids,
        )
        if redact_newest_tool_results:
            reconciled = _redact_newest_unanswered_tool_results(reconciled)
        self.agent.message_history = reconciled

    def _build_final_assistant_reply(
        self,
        *,
        text: str,
        run_usage: RunUsage,
        duration_ms: int,
        verify_status: str,
    ) -> AssistantReply:
        self._turn_active = False
        in_t, out_t, cache_t, reqs = self._total_usage(run_usage)
        if not self.is_subagent:
            self.budget_tracker.finish_turn()
        return AssistantReply(
            text=text,
            model_spec=self.agent.model_spec,
            input_tokens=in_t,
            output_tokens=out_t,
            cache_read_tokens=cache_t,
            cache_write_tokens=getattr(run_usage, "cache_write_tokens", 0) or 0,
            cache_write_1h_tokens=getattr(run_usage, "cache_write_1h_tokens", 0) or 0,
            cache_ttl=self.agent.cache_ttl,
            requests=reqs,
            duration_ms=duration_ms,
            verify_status=verify_status,
            cost_usd=self.budget_tracker.turn_cost_usd_or_none,
            session_cost_usd=self.budget_tracker.session_cost_usd_or_none,
            session_tokens=self.budget_tracker.session_tokens,
        )

    def _resolve_post_verify_continuation(
        self,
        *,
        verify_outcome: dict[str, Any],
        turn_messages: list[ModelMessage],
        repeat_tracker: RepeatTracker,
    ) -> tuple[bool, list[ModelMessage], str]:
        """Decide whether the while-loop should continue after verify/late steers."""
        if verify_outcome.get("action") == "retry":
            next_hist = [*turn_messages, verify_outcome["fix_req"]]
            self.agent.message_history = next_hist
            return True, next_hist, ""
        status = str(verify_outcome.get("status") or "")
        if self._consume_late_steers(turn_messages, repeat_tracker=repeat_tracker):
            self.agent.message_history = turn_messages
            return True, turn_messages, ""
        # Stop accepting steers atomically before yielding the final AssistantReply.
        self._turn_active = False
        return False, turn_messages, status

    def _try_fallback_switch(
        self,
        *,
        err_kind: str,
        next_history: list[ModelMessage],
        next_prompt: str | None,
        run_all_msgs_before_error: list[ModelMessage],
        completed_returns: dict[str, ToolReturnPart],
    ) -> tuple[ModelSwitch, list[ModelMessage], str | None] | None:
        """Attempt a configured ``[models].fallback`` switch on 401/403/429/5xx."""
        if err_kind not in {"auth_error", "rate_limit", "server_error"}:
            return None
        models_cfg = load_models_config(self.agent.workspace_root)
        if not models_cfg.fallback:
            return None
        fb_pool = self._current_pool()
        if len(run_all_msgs_before_error) > len(next_history):
            retry_history: list[ModelMessage] = repair_dangling_tool_calls(
                run_all_msgs_before_error,
                completed_returns=completed_returns,
            )
            retry_prompt: str | None = None
        else:
            retry_history = list(next_history)
            retry_prompt = next_prompt
        est_msgs = list(retry_history)
        if retry_prompt:
            est_msgs.append(ModelRequest(parts=[UserPromptPart(content=retry_prompt)]))
        est_tok = estimate_tokens(
            from_pydantic_messages(est_msgs),
            overhead_tokens=self._overhead_tokens(),
        )
        fb_target, _fb_skipped = select_fallback_model(
            current_model=self.agent.model_spec,
            pool=fb_pool,
            config=models_cfg,
            req=CapabilityRequirement(
                min_context_tokens=est_tok,
                requires_tools=bool(self.agent.frozen_tool_names),
            ),
        )
        if fb_target is None:
            return None
        old_model = self.agent.model_spec
        try:
            failed_provider, _ = parse_model_spec(old_model)
        except ValueError:
            failed_provider = "provider"
        self.agent.message_history = list(retry_history)
        self.agent.switch_model(fb_target)
        self.cache_tracker.mark_model_fallback()
        self.budget_tracker.invalidate_prompt_cache(old_model)
        self._on_fallback = True
        self._fallback_trigger_kind = err_kind
        self._fallback_source_provider = failed_provider
        self._last_known_model_spec = self.agent.model_spec
        self._reset_request_token_tracking()
        switch_ev = ModelSwitch(
            from_model=old_model,
            to_model=self.agent.model_spec,
            reason="fallback",
            detail=f"{failed_provider} {err_kind}; switched to fallback",
            error_kind=err_kind,
        )
        return switch_ev, list(self.agent.message_history), retry_prompt

    async def _prepare_turn_model_and_pool(
        self, user_prompt: str
    ) -> ModelSwitch | None:
        """Reset turn-start trackers, sync manual switches, refresh pool, and return to main."""
        if self.agent.policy.provenance_tracker is not None:
            self.agent.policy.provenance_tracker.invalidate_snapshot_cache()
            if self.agent.policy.provenance_tracker._on_record is None:
                self.agent.policy.provenance_tracker.set_on_record(
                    self.agent.record_provenance
                )
        if self.agent.model_spec != self._last_known_model_spec:
            self.primary_model_spec = self.agent.model_spec
            self._last_known_model_spec = self.agent.model_spec
            self._on_fallback = False
            self._fallback_trigger_kind = ""
            self._fallback_source_provider = ""
        if not self.is_subagent:
            try:
                await asyncio.to_thread(self.refresh_pool, probe_timeout=0.35)
            except Exception:  # noqa: BLE001, S110
                pass
        return_switch_ev = self._maybe_return_to_main_model(user_prompt)
        if self._last_request_model_spec != self.agent.model_spec:
            self._reset_request_token_tracking()
        return return_switch_ev

    def _maybe_pre_turn_context_upgrade(self, user_prompt: str) -> ModelSwitch | None:
        """Before turn compaction, upgrade the main model if context exceeds its window."""
        if self.is_subagent:
            return None
        pre_ctx_msgs: list[ModelMessage] = list(self.agent.message_history)
        if user_prompt:
            pre_ctx_msgs.append(
                ModelRequest(parts=[UserPromptPart(content=user_prompt)])
            )
        pre_upgrade = self._find_context_upgrade(pre_ctx_msgs)
        if pre_upgrade is None:
            return None
        try:
            return self._apply_context_upgrade(pre_upgrade)
        except Exception:  # noqa: BLE001
            return None

    def _record_approved_plan(self, plan_text: str) -> None:
        self.agent.approved_plan = plan_text.strip()

    def set_plan_mode(
        self,
        active: bool,
        *,
        source: Literal["user", "model"] = "user",
    ) -> PlanModeChanged | None:
        """Toggle plan mode manually (e.g. ``/plan``) and return a PlanModeChanged event if changed."""
        policy = self.agent.policy
        if active:
            if policy.plan_mode:
                return None
            prev_mode = policy.mode
            policy.enter_plan_mode(source=source)
            if source == "user":
                self._pending_plan_mode_note = (
                    "[Mel note: The user turned plan mode ON. File writes/edits are refused "
                    "until you call exit_plan_mode(plan=...) and the user approves it.]"
                )
            return PlanModeChanged(
                active=True,
                source=source,
                previous_permission_mode=prev_mode,
                permission_mode=policy.mode,
                agent_name=self.agent.agent_name,
            )
        if not policy.plan_mode:
            return None
        prev_mode = policy.mode
        restored_mode = policy.exit_plan_mode("approve")
        if source == "user":
            self._pending_plan_mode_note = (
                "[Mel note: The user turned plan mode OFF manually (without approving a plan). "
                f"File writes now follow the '{restored_mode}' permission mode.]"
            )
        return PlanModeChanged(
            active=False,
            source=source,
            previous_permission_mode=prev_mode,
            permission_mode=restored_mode,
            agent_name=self.agent.agent_name,
        )

    async def _stream_call_tools_node(
        self,
        node: Any,
        run: Any,
        *,
        todo_call_args: dict[str, Any],
        bash_pre_snapshots: dict[str, str | None],
        bash_workspace_changed: dict[str, bool | None],
        completed_returns: dict[str, ToolReturnPart],
        pending_repeated_calls: list[RepeatedCall],
        run_usage: RunUsage,
        turn_tool_calls_ref: list[int],
        mutated_in_turn_ref: list[bool],
        interaction_bridge: HumanInputBridge,
        live_interaction_queue: asyncio.Queue[HarnessEvent],
        repeat_tracker: RepeatTracker,
    ) -> AsyncGenerator[HarnessEvent, None]:
        """Stream one CallToolsNode with M11 provenance & M39 interaction guards."""
        prov_tracker = self.agent.policy.provenance_tracker
        if prov_tracker is not None and not self.agent.read_only:
            _preregister_pending_writes(prov_tracker, node)

        tool_calls = [
            p for p in node.model_response.parts if isinstance(p, ToolCallPart)
        ]
        blocked_calls: dict[str, str] | None = None
        blocked_token: Any = None

        # M39 Phase 1: exclusive interaction tools (ask_user / exit_plan_mode) run alone.
        primary_exclusive: ToolCallPart | None = None
        for call in tool_calls:
            if call.tool_name in EXCLUSIVE_INTERACTION_TOOLS and (
                call.tool_name == "ask_user"
                or (not self.agent.read_only and not self.is_subagent)
            ):
                primary_exclusive = call
                break
        if primary_exclusive is not None and len(tool_calls) > 1:
            blocked_calls = {}
            for other in tool_calls:
                if other.tool_call_id != primary_exclusive.tool_call_id:
                    blocked_calls[other.tool_call_id] = (
                        f"Error: cannot run '{other.tool_name}' in the same step as "
                        f"'{primary_exclusive.tool_name}'. Wait for the user's response first."
                    )
            blocked_token = ACTIVE_STEP_BLOCKED_CALLS.set(blocked_calls)

        # M39 Phase 2: if enter_plan_mode is called in this step alongside other tools,
        # pre-activate plan mode before any sibling write_file/edit_file executes.
        preactivated_here = False
        if (
            not self.agent.read_only
            and not self.is_subagent
            and not self.agent.policy.plan_mode
        ):
            for call in tool_calls:
                if call.tool_name == "enter_plan_mode" and (
                    blocked_calls is None or call.tool_call_id not in blocked_calls
                ):
                    prev_mode = self.agent.policy.mode
                    self.agent.policy.enter_plan_mode(source="model")
                    interaction_bridge.preactivated_plan_mode_call_id = (
                        call.tool_call_id
                    )
                    interaction_bridge.preactivated_prev_mode = prev_mode
                    preactivated_here = True
                    break

        output_bridge: _LiveToolOutputBridge | None = None
        output_cb_token: Any = None
        if self.emit_live_stages and not self.is_subagent:
            output_bridge = _LiveToolOutputBridge(
                asyncio.get_running_loop(), live_interaction_queue
            )
            output_cb_token = ACTIVE_TOOL_OUTPUT_CALLBACK.set(output_bridge.push)

        try:
            async with node.stream(run.ctx) as stream:
                stream_iter = stream.__aiter__()
                stream_task: asyncio.Task[Any] = asyncio.create_task(
                    stream_iter.__anext__()
                )
                queue_task: asyncio.Task[HarnessEvent] = asyncio.create_task(
                    live_interaction_queue.get()
                )
                try:
                    while True:
                        done, _ = await asyncio.wait(
                            {stream_task, queue_task},
                            return_when=asyncio.FIRST_COMPLETED,
                        )
                        if queue_task in done:
                            yield queue_task.result()
                            while not live_interaction_queue.empty():
                                yield live_interaction_queue.get_nowait()
                            queue_task = asyncio.create_task(
                                live_interaction_queue.get()
                            )
                        if stream_task in done:
                            if output_bridge is not None:
                                output_bridge.drain()
                            while not live_interaction_queue.empty():
                                yield live_interaction_queue.get_nowait()
                            try:
                                event = stream_task.result()
                            except StopAsyncIteration:
                                break
                            if isinstance(event, FunctionToolCallEvent):
                                turn_tool_calls_ref[0] += 1
                                yield self._process_tool_call_event(
                                    event,
                                    todo_call_args=todo_call_args,
                                    bash_pre_snapshots=bash_pre_snapshots,
                                    all_messages=list(run.all_messages()),
                                )
                            elif isinstance(event, EnqueuedMessagesEvent):
                                self._sync_delivered_steer_by_enqueue_id(
                                    event.enqueue_id,
                                    repeat_tracker=repeat_tracker,
                                    response_count=_count_model_responses(
                                        run.all_messages()
                                    ),
                                )
                                while self._pending_steer_events:
                                    yield self._pending_steer_events.pop(0)
                            elif isinstance(event, FunctionToolResultEvent):
                                if output_bridge is not None:
                                    cid = getattr(
                                        getattr(event, "result", None),
                                        "tool_call_id",
                                        "",
                                    )
                                    output_bridge.flush_call(str(cid or ""))
                                    while not live_interaction_queue.empty():
                                        yield live_interaction_queue.get_nowait()
                                res_events, did_mutate = (
                                    self._process_tool_result_event(
                                        event,
                                        prov_tracker=prov_tracker,
                                        pending_repeated_calls=pending_repeated_calls,
                                        bash_pre_snapshots=bash_pre_snapshots,
                                        bash_workspace_changed=bash_workspace_changed,
                                        completed_returns=completed_returns,
                                        todo_call_args=todo_call_args,
                                        run_usage=run_usage,
                                        all_messages=list(run.all_messages()),
                                        turn_tool_calls=turn_tool_calls_ref[0],
                                    )
                                )
                                if did_mutate:
                                    mutated_in_turn_ref[0] = True
                                for ev in res_events:
                                    yield ev
                            stream_task = asyncio.create_task(stream_iter.__anext__())
                finally:
                    for pending_task in (stream_task, queue_task):
                        if not pending_task.done():
                            pending_task.cancel()
                        with suppress(BaseException):
                            await pending_task
            if output_bridge is not None:
                output_bridge.close()
            while not live_interaction_queue.empty():
                yield live_interaction_queue.get_nowait()
        finally:
            if output_bridge is not None:
                output_bridge.close()
            if output_cb_token is not None:
                _safe_reset_context_var(ACTIVE_TOOL_OUTPUT_CALLBACK, output_cb_token)
            if blocked_token is not None:
                with suppress(ValueError):
                    ACTIVE_STEP_BLOCKED_CALLS.reset(blocked_token)
            if preactivated_here and interaction_bridge.preactivated_plan_mode_call_id:
                # enter_plan_mode never ran (e.g., failed argument validation): revert.
                self.agent.policy.plan_mode = False
                self.agent.policy.plan_mode_source = None
                self.agent.policy.pre_plan_mode = None
                interaction_bridge.preactivated_plan_mode_call_id = ""
                interaction_bridge.preactivated_prev_mode = ""
            if prov_tracker is not None:
                prov_tracker.clear_pending_writes()

    async def _run_verify_after_reply(
        self,
        *,
        verify_attempt_ref: list[int],
        turn_start_snapshot: str | None,
        mutated_in_turn: bool,
        mutated_paths: list[str],
        turn_messages: list[ModelMessage],
        pending_budget_warnings: list[BudgetWarning],
        pending_cache_events: list[HarnessEvent],
        outcome_ref: dict[str, Any],
    ) -> AsyncIterator[HarnessEvent]:
        """Run M5/F60 verify-before-finishing after a model reply.

        Populates ``outcome_ref`` with ``{"action": "break" | "retry", "status": str, "fix_req": ModelRequest | None}``.
        """
        cfg, fb_spec, gate_status, gate_event = self._check_verify_gate(
            verify_attempt=verify_attempt_ref[0],
            turn_start_snapshot=turn_start_snapshot,
            mutated_in_turn=mutated_in_turn,
            mutated_paths=mutated_paths,
        )
        if gate_event is not None:
            yield gate_event
        if cfg is None:
            outcome_ref["action"] = "break"
            outcome_ref["status"] = gate_status
            return

        if fb_spec is not None and not cfg.trusted:
            allowed, deny_ev = await self._authorize_auto_verify(
                cfg=cfg,
                fb_spec=fb_spec,
                verify_attempt=verify_attempt_ref[0],
            )
            for ev in self._drain_pending_events(
                pending_budget_warnings=pending_budget_warnings,
                pending_cache_events=pending_cache_events,
                include_compactions=False,
            ):
                yield ev
            if not allowed:
                if deny_ev is not None:
                    yield deny_ev
                outcome_ref["action"] = "break"
                outcome_ref["status"] = "not_approved"
                return

        verify_attempt_ref[0] += 1
        attempt = verify_attempt_ref[0]
        yield VerifyStarted(command=cfg.command, attempt=attempt)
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

        if fb_spec is not None and is_missing_tool_result(vres, fb_spec.required_tool):
            # F73 Rule 2: if a non-Python fallback fails because its tool is missing
            # and some .py/.pyi files changed, run the trusted Python check on those
            # files once instead of skipping.
            py_fb: FallbackVerifySpec | None = None
            if fb_spec.kind != "python" and self.agent.workspace_root is not None:
                changed_files = self._collect_turn_changed_files(
                    list(mutated_paths), turn_start_snapshot
                )
                cand = detect_python_fallback_verify(
                    self.agent.workspace_root,
                    changed_files=changed_files,
                    timeout_seconds=self.verify_timeout_seconds,
                    max_fix_attempts=self.verify_max_fix_attempts,
                )
                if (
                    cand is not None
                    and check_verify_tool_available(
                        cand.required_tool, self.agent.sandbox
                    )
                    is not False
                ):
                    py_fb = cand
            if py_fb is not None:
                self._missing_verify_tools_noted.add(fb_spec.required_tool)
                cfg = py_fb.config
                fb_spec = py_fb
                yield VerifyStarted(command=cfg.command, attempt=attempt)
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
            if is_missing_tool_result(vres, fb_spec.required_tool):
                self.last_verify_status = "skipped_missing_tool"
                if fb_spec.required_tool not in self._missing_verify_tools_noted:
                    self._missing_verify_tools_noted.add(fb_spec.required_tool)
                    yield VerifyFinished(
                        command=vres.command,
                        status="skipped_missing_tool",
                        exit_code=vres.exit_code,
                        duration_ms=vres.duration_ms,
                        output_preview=(
                            f"Skipped auto-verify ({fb_spec.kind}): "
                            f"'{fb_spec.required_tool}' is not installed."
                        ),
                        attempt=attempt,
                    )
                outcome_ref["action"] = "break"
                outcome_ref["status"] = "skipped_missing_tool"
                return

        yield VerifyFinished(
            command=vres.command,
            status=vres.status,
            exit_code=vres.exit_code,
            duration_ms=vres.duration_ms,
            output_preview=vres.output_preview,
            attempt=attempt,
        )

        if vres.status in {"passed", "timeout"}:
            self.last_verify_status = vres.status
            outcome_ref["action"] = "break"
            outcome_ref["status"] = vres.status
            return

        if attempt <= cfg.max_fix_attempts:
            note_text = format_verify_failure_note(
                command=vres.command,
                exit_code=vres.exit_code,
                output=vres.output,
                attempt=attempt,
                max_attempts=cfg.max_fix_attempts,
            )
            outcome_ref["action"] = "retry"
            outcome_ref["fix_req"] = ModelRequest(
                parts=[
                    SystemPromptPart(content=note_text),
                    UserPromptPart(
                        content="Fix the verify failure reported by Mel above."
                    ),
                ]
            )
            return

        self.last_verify_status = "verify_failed"
        outcome_ref["action"] = "break"
        outcome_ref["status"] = "verify_failed"

    def _finalize_interaction_pause(
        self,
        exc: AwaitingHumanInput | SubagentQuestionRaised,
        *,
        awaiting_partial_msgs: list[ModelMessage],
        pre_turn_history: list[ModelMessage],
        completed_returns: dict[str, ToolReturnPart],
        run_usage: RunUsage,
        duration_ms: int,
    ) -> AssistantReply:
        """Repair history and build the AssistantReply when a turn pauses on human/parent input."""
        self._turn_active = False
        if isinstance(exc, AwaitingHumanInput):
            reply_text = exc.format_reply()
            cancel_msg = "Paused: awaiting user input."
            kind: Literal["", "question", "plan_approval"] = exc.request.kind
        else:
            reply_text = exc.format_for_parent()
            cancel_msg = "Subagent paused with a question for the parent agent."
            kind = "question"

        base_msgs = awaiting_partial_msgs or pre_turn_history
        repaired = repair_dangling_tool_calls(
            base_msgs,
            completed_returns=completed_returns,
            cancel_message=cancel_msg,
        )
        self.agent.message_history = [
            *repaired,
            ModelResponse(parts=[TextPart(content=reply_text)]),
        ]
        in_t, out_t, cache_t, reqs = self._total_usage(run_usage)
        if not self.is_subagent:
            self.budget_tracker.finish_turn()
        return AssistantReply(
            text=reply_text,
            awaiting_input=True,
            awaiting_input_kind=kind,
            model_spec=self.agent.model_spec,
            input_tokens=in_t,
            output_tokens=out_t,
            cache_read_tokens=cache_t,
            cache_write_tokens=getattr(run_usage, "cache_write_tokens", 0) or 0,
            cache_write_1h_tokens=getattr(run_usage, "cache_write_1h_tokens", 0) or 0,
            cache_ttl=self.agent.cache_ttl,
            requests=reqs,
            duration_ms=duration_ms,
            cost_usd=self.budget_tracker.turn_cost_usd_or_none,
            session_cost_usd=self.budget_tracker.session_cost_usd_or_none,
            session_tokens=self.budget_tracker.session_tokens,
        )

    def _finalize_budget_breach_error(
        self,
        be: _BudgetExceeded,
        *,
        completed_returns: dict[str, ToolReturnPart],
        mutated_paths: list[str],
        turn_start_snapshot: str | None,
        mutated_in_turn: bool,
        duration_ms: int,
        run_usage: RunUsage,
    ) -> RunError:
        """Reconcile history and construct the RunError when a turn hits its budget limit."""
        if be.messages is not None:
            self.agent.message_history = repair_dangling_tool_calls(
                be.messages,
                completed_returns=completed_returns,
                cancel_message="Stopped: budget limit reached.",
            )
        changed_files = self._collect_turn_changed_files(
            mutated_paths, turn_start_snapshot
        )
        verify_skipped = (
            not self.is_subagent
            and not self.agent.read_only
            and self.verify_enabled
            and bool(changed_files or mutated_in_turn)
            and self._is_verify_configured_for_changes()
        )
        stop_msg = self.budget_tracker.format_breach_message(
            be.breach,
            changed_files=changed_files,
            verify_skipped=verify_skipped,
        )
        if not self.is_subagent:
            self.budget_tracker.finish_turn()
        return self._build_turn_error(
            message=stop_msg,
            kind="budget_exceeded",
            duration_ms=duration_ms,
            run_usage=run_usage,
        )

    def _extract_error_status_and_kind(
        self, exc: Exception, msg: str
    ) -> tuple[int | None, str]:
        from maverick_harness.evals.replay import classify_provider_error

        status_code = getattr(exc, "status_code", None)
        if not isinstance(status_code, int):
            resp = getattr(exc, "response", None)
            resp_code = getattr(resp, "status_code", None)
            status_code = resp_code if isinstance(resp_code, int) else None
        kind, _code = classify_provider_error(msg, status_code=status_code)
        return status_code, kind

    def _record_provider_error(
        self, exc: Exception, msg: str
    ) -> ProviderUnavailable | None:
        """Classify a provider error into session health and return a trace event if newly unavailable."""
        status_code, _kind = self._extract_error_status_and_kind(exc, msg)
        try:
            provider, _ = parse_model_spec(self.agent.model_spec)
        except ValueError:
            return None
        ev = self.provider_health.record_error(provider, msg, status_code=status_code)
        if ev is None:
            return None
        if self.model_pool is not None:
            self.model_pool = build_model_pool(
                default_model=self.agent.model_spec,
                ollama_models=[
                    s.split(":", 1)[1]
                    for s in self.model_pool.models_by_provider.get("ollama", ())
                    if ":" in s
                ],
                lmstudio_models=[
                    s.split(":", 1)[1]
                    for s in self.model_pool.models_by_provider.get("lmstudio", ())
                    if ":" in s
                ],
                health=self.provider_health,
                load_env=False,
            )
        if not ev.first_notice:
            return None
        return ProviderUnavailable(
            provider=ev.provider,
            reason=ev.reason,
            action=ev.action,
            pause_seconds=ev.pause_seconds,
            model_spec=self.agent.model_spec,
        )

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
        self._agent.budget_tracker = self.budget_tracker
        self.budget_tracker.cache_ttl = new_agent.cache_ttl
        self.cache_tracker.cache_ttl = new_agent.cache_ttl
        self._last_request_input_tokens = 0
        self._last_request_cache_read_tokens = 0
        self._last_request_estimated_input = 0
        self._last_request_model_spec = ""
        self._last_request_message_count = 0
        self._ollama_ctx_warned_models.clear()
        self.budget_tracker.invalidate_prompt_cache()
        if (
            self.todos
            and extract_todos_from_messages(new_agent.message_history) != self.todos
        ):
            self._todo_carryover_pending = True

    def seed_resumed_cache(
        self,
        *,
        model_spec: str,
        agent_name: str,
        system_prompt: str = "",
        cache_ttl: str = "",
        last_request_at: str = "",
        had_prior_turns: bool = True,
    ) -> None:
        """Seed cache-break tracking from a persisted session on resume."""
        if not had_prior_turns:
            return
        ts_epoch: float | None = None
        if last_request_at:
            try:
                parsed = datetime.fromisoformat(last_request_at)
                if parsed.tzinfo is None:
                    parsed = parsed.replace(tzinfo=UTC)
                ts_epoch = parsed.timestamp()
            except ValueError:
                ts_epoch = None
        eff_prompt = system_prompt or self.agent._instructions
        prefix_hash, prompt_hash, tools_hash = compute_prefix_fingerprint(
            eff_prompt, self.agent._frozen_tool_schemas
        )
        try:
            norm_ttl = normalize_cache_ttl(cache_ttl) or self.agent.cache_ttl
        except ValueError:
            norm_ttl = self.agent.cache_ttl
        self.cache_tracker.seed_from_resumed_session(
            model_spec=model_spec or self.agent.model_spec,
            agent_name=agent_name or self.agent.agent_name,
            prefix_hash=prefix_hash,
            prompt_hash=prompt_hash,
            tools_hash=tools_hash,
            cache_ttl=norm_ttl,
            last_request_ts=ts_epoch,
            had_prior_turns=had_prior_turns,
        )
        if last_request_at:
            self.last_request_at = last_request_at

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

    def _wrapped_summarizer(
        self,
        *,
        pending_budget_warnings: list[BudgetWarning] | None = None,
    ) -> Any:
        base = self.agent.summarizer
        if base is None:
            return None

        def _call(step_lines: list[str], existing: str) -> str | None:
            res = base(step_lines, existing)
            u = getattr(base, "last_usage", None)
            if isinstance(u, tuple) and len(u) == 4:
                s_in = int(u[0] or 0)
                s_out = int(u[1] or 0)
                s_cache = int(u[2] or 0)
                s_req = int(u[3] or 0)
                self.agent.summarizer_usage[0] += s_in
                self.agent.summarizer_usage[1] += s_out
                self.agent.summarizer_usage[2] += s_cache
                self.agent.summarizer_usage[3] += s_req
                if s_in or s_out or s_cache or s_req:
                    sum_model = (
                        getattr(base, "model_spec", None) or self.agent.model_spec
                    )
                    _, warn = self.budget_tracker.record_call(
                        str(sum_model),
                        s_in,
                        s_out,
                        s_cache,
                        requests=s_req or 1,
                    )
                    if warn and pending_budget_warnings is not None:
                        pending_budget_warnings.append(
                            BudgetWarning(
                                scope="model",
                                dimension="unpriced",
                                message=warn,
                                model_spec=str(sum_model),
                            )
                        )
            return res

        return _call

    def _compact_history(
        self,
        pydantic_messages: list[ModelMessage],
        *,
        pending_budget_warnings: list[BudgetWarning] | None = None,
        already_compacted_in_turn: bool = False,
    ) -> tuple[list[ModelMessage], ContextCompacted | None]:
        """Run transcript compaction on pydantic-ai messages via the adapter."""
        transcript = from_pydantic_messages(pydantic_messages)
        if len(transcript) < self._last_request_message_count:
            self._last_request_input_tokens = 0
            self._last_request_cache_read_tokens = 0
            self._last_request_estimated_input = 0
            self._last_request_message_count = 0
            self.budget_tracker.invalidate_prompt_cache(self.agent.model_spec)
        limit = self._effective_max_tokens()
        target = self.agent.effective_compaction_target_tokens()
        hard_limit = self._hard_context_limit()
        overhead = self._overhead_tokens()
        if already_compacted_in_turn:
            est_now = estimate_tokens(transcript, overhead_tokens=overhead)
            if max(est_now, self._last_request_input_tokens) <= hard_limit:
                return pydantic_messages, None
        compacted, report = maybe_compact_with_report(
            transcript,
            max_tokens=limit,
            target_tokens=target,
            overhead_tokens=overhead,
            actual_input_tokens=self._last_request_input_tokens,
            store=self.agent.output_store,
            git_changed_files=self.agent.detect_git_changed_files,
            summarizer=self._wrapped_summarizer(
                pending_budget_warnings=pending_budget_warnings
            ),
            include_summary_text=self.agent.trace_summaries,
            approved_plan_override=self.agent.approved_plan or None,
        )
        event: ContextCompacted | None = None
        if report.did_compact:
            before_count = len(transcript)
            self._last_request_input_tokens = 0
            self._last_request_cache_read_tokens = 0
            self._last_request_estimated_input = 0
            self._last_request_message_count = 0
            self.budget_tracker.invalidate_prompt_cache(self.agent.model_spec)
            self.cache_tracker.mark_compacted()
            cap_note = ""
            if (
                not self.is_subagent
                and self.agent.max_context_tokens is not None
                and not self._max_context_cap_noted
            ):
                self._max_context_cap_noted = True
                cap_note = (
                    f"Compacting at your --max-context-tokens "
                    f"{self.agent.max_context_tokens}; automatic model switching is off."
                )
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
                note=cap_note,
            )
            result_msgs = to_pydantic_messages(compacted)
        else:
            result_msgs = pydantic_messages

        if report.tokens_after > hard_limit:
            raise _ContextLimitExceeded(report.tokens_after, hard_limit)
        return result_msgs, event

    def _collect_turn_changed_files(
        self,
        mutated_paths: list[str],
        turn_start_snapshot: str | None,
    ) -> list[str]:
        found: list[str] = []
        seen: set[str] = set()
        for p in mutated_paths:
            if p not in seen:
                seen.add(p)
                found.append(p)
        if turn_start_snapshot is not None and self.agent.workspace_root is not None:
            after_snap = workspace_snapshot(self.agent.workspace_root)
            if after_snap is not None and after_snap != turn_start_snapshot:
                for gf in self.agent.detect_git_changed_files() or []:
                    if gf not in seen:
                        seen.add(gf)
                        found.append(gf)
        return found

    def _is_verify_configured_for_changes(self) -> bool:
        if self.agent.workspace_root is None or getattr(
            self.agent, "no_workspace", False
        ):
            return False
        try:
            rv = resolve_verify_config(
                self.agent.workspace_root,
                explicit_command=self.verify_command,
                timeout_seconds=self.verify_timeout_seconds,
                max_fix_attempts=self.verify_max_fix_attempts,
                store_path=self.verify_approvals_path,
                source=("eval" if self._verify_source == "eval" else "flag"),
            )
            return rv.config is not None
        except VerifyConfigError:
            return True

    async def _generate_doom_loop_summary(
        self,
        clean_messages: list[ModelMessage],
        *,
        decision: RepeatDecision | None = None,
    ) -> tuple[str, RunUsage]:
        summary_text = ""
        summary_usage = RunUsage()
        self.agent._history_processor = None
        prompt = (
            _FAILED_EDIT_DOOM_LOOP_SUMMARY_PROMPT
            if decision is not None and decision.reason == "failed_edits"
            else _DOOM_LOOP_SUMMARY_PROMPT
        )
        try:
            async with self.agent._agent.iter(
                prompt,
                message_history=clean_messages,
                model_settings={"tool_choice": "none"},
                usage_limits=UsageLimits(request_limit=1),
                usage=summary_usage,
            ) as summary_run:
                async for node in summary_run:
                    if Agent.is_call_tools_node(node) and any(
                        isinstance(p, ToolCallPart) for p in node.model_response.parts
                    ):
                        break
                if summary_run.result is not None:
                    summary_text = str(summary_run.result.output or "").strip()
        except Exception:  # noqa: BLE001
            summary_text = ""
        return summary_text, summary_usage

    def _build_turn_error(
        self,
        *,
        message: str,
        kind: str,
        duration_ms: int,
        run_usage: RunUsage | None = None,
    ) -> RunError:
        self._turn_active = False
        in_t = out_t = cache_t = cw_t = cw_1h_t = reqs = 0
        if run_usage is not None:
            in_t, out_t, cache_t, reqs = self._total_usage(run_usage)
            cw_t = getattr(run_usage, "cache_write_tokens", 0) or 0
            cw_1h_t = getattr(run_usage, "cache_write_1h_tokens", 0) or 0
        return RunError(
            message=message,
            kind=kind,
            input_tokens=in_t,
            output_tokens=out_t,
            cache_read_tokens=cache_t,
            cache_write_tokens=cw_t,
            cache_write_1h_tokens=cw_1h_t,
            cache_ttl=self.agent.cache_ttl,
            requests=reqs,
            duration_ms=duration_ms,
            cost_usd=self.budget_tracker.turn_cost_usd_or_none
            if run_usage is not None
            else None,
            session_cost_usd=self.budget_tracker.session_cost_usd_or_none,
            session_tokens=self.budget_tracker.session_tokens,
        )

    def _record_request_delta(
        self,
        run_usage: RunUsage,
        synced: list[int],
        *,
        pending_budget_warnings: list[BudgetWarning],
        pending_cache_events: list[HarnessEvent],
    ) -> None:
        """Record any newly completed request delta into budget, fingerprint, and cache trackers."""
        cur_in = run_usage.input_tokens or 0
        cur_out = run_usage.output_tokens or 0
        cur_cache = run_usage.cache_read_tokens or 0
        cur_cw = getattr(run_usage, "cache_write_tokens", 0) or 0
        cur_cw_1h = getattr(run_usage, "cache_write_1h_tokens", 0) or 0
        cur_reqs = run_usage.requests or 0
        d_in = max(0, cur_in - synced[0])
        d_out = max(0, cur_out - synced[1])
        d_cache = max(0, cur_cache - synced[2])
        d_cw = max(0, cur_cw - synced[3])
        d_cw_1h = max(0, cur_cw_1h - synced[4])
        d_reqs = max(0, cur_reqs - synced[5])
        if not (d_in or d_out or d_cache or d_cw or d_cw_1h or d_reqs):
            return
        synced[:] = [cur_in, cur_out, cur_cache, cur_cw, cur_cw_1h, cur_reqs]
        self.budget_tracker.cache_ttl = self.agent.cache_ttl
        call_cost, warn = self.budget_tracker.record_call(
            self.agent.model_spec,
            d_in,
            d_out,
            d_cache,
            cache_write_tokens=d_cw,
            cache_write_1h_tokens=d_cw_1h,
            requests=d_reqs or 1,
        )
        if warn:
            pending_budget_warnings.append(
                BudgetWarning(
                    scope="model",
                    dimension="unpriced",
                    message=warn,
                    model_spec=self.agent.model_spec,
                )
            )
        if (
            not self.is_subagent
            and self.agent.model_spec.lower().startswith("ollama:")
            and d_in > 0
            and d_in <= 4096
            and self._last_request_estimated_input > int(4096 * 1.15)
            and self.agent.model_spec not in self._ollama_ctx_warned_models
        ):
            from maverick_harness.agent.factory import check_ollama_context_mismatch

            ctx_warn = check_ollama_context_mismatch(
                self.agent.model_spec,
                context_window=self.agent.context_window,
                observed_prompt_tokens=d_in,
                estimated_prompt_tokens=self._last_request_estimated_input,
            )
            if ctx_warn:
                self._ollama_ctx_warned_models.add(self.agent.model_spec)
                pending_budget_warnings.append(
                    BudgetWarning(
                        scope="model",
                        dimension="tokens",
                        message=ctx_warn,
                        model_spec=self.agent.model_spec,
                    )
                )
        self.last_request_at = datetime.now(UTC).isoformat()
        prefix_hash, prompt_hash, tools_hash = self.agent.prefix_fingerprint()
        req_idx = self.cache_tracker.request_count + 1
        pending_cache_events.append(
            ModelRequestStats(
                request_index=req_idx,
                model_spec=self.agent.model_spec,
                agent_name=self.agent.agent_name,
                prefix_hash=prefix_hash,
                prompt_hash=prompt_hash,
                tools_hash=tools_hash,
                cache_ttl=self.agent.cache_ttl,
                input_tokens=d_in,
                output_tokens=d_out,
                cache_read_tokens=d_cache,
                cache_write_tokens=d_cw,
                cache_write_1h_tokens=d_cw_1h,
                cost_usd=call_cost,
            )
        )
        if self.is_subagent:
            self.cache_tracker.request_count += 1
            return
        brk = self.cache_tracker.observe_request(
            model_spec=self.agent.model_spec,
            agent_name=self.agent.agent_name,
            prefix_hash=prefix_hash,
            prompt_hash=prompt_hash,
            tools_hash=tools_hash,
            cache_ttl=self.agent.cache_ttl,
            input_tokens=d_in,
            cache_read_tokens=d_cache,
            cache_write_tokens=d_cw,
        )
        if brk is not None:
            pending_cache_events.append(
                CacheBreak(
                    reason=brk.reason,
                    request_index=req_idx,
                    model_spec=self.agent.model_spec,
                    agent_name=self.agent.agent_name,
                    cache_ttl=self.agent.cache_ttl,
                    prev_prefix_hash=brk.prev_prefix_hash,
                    prefix_hash=brk.prefix_hash,
                    prev_cache_read_tokens=brk.prev_cache_read_tokens,
                    cache_read_tokens=brk.cache_read_tokens,
                    cache_write_tokens=brk.cache_write_tokens,
                    input_tokens=brk.input_tokens,
                    elapsed_seconds=brk.elapsed_seconds,
                    detail=brk.detail,
                )
            )

    def _drain_pending_events(
        self,
        *,
        pending_compactions: list[ContextCompacted] | None = None,
        pending_repeated_calls: list[RepeatedCall] | None = None,
        pending_budget_warnings: list[BudgetWarning] | None = None,
        pending_cache_events: list[HarnessEvent] | None = None,
        include_compactions: bool = True,
        include_budget: bool = True,
    ) -> list[HarnessEvent]:
        events: list[HarnessEvent] = []
        if self._live_turn_events is not None:
            while not self._live_turn_events.empty():
                events.append(self._live_turn_events.get_nowait())
        while self._pending_steer_events:
            events.append(self._pending_steer_events.pop(0))
        if include_compactions:
            if pending_compactions is not None:
                while pending_compactions:
                    events.append(pending_compactions.pop(0))
            while self.agent.subagent_compactions:
                events.append(self.agent.subagent_compactions.pop(0))
        while self.agent.pending_decisions:
            dec = self.agent.pending_decisions.pop(0)
            self.decision_counts[dec.outcome] = (
                self.decision_counts.get(dec.outcome, 0) + 1
            )
            events.append(dec)
        while self.agent.subagent_decisions:
            dec = self.agent.subagent_decisions.pop(0)
            self.decision_counts[dec.outcome] = (
                self.decision_counts.get(dec.outcome, 0) + 1
            )
            events.append(dec)
        while self.agent.pending_provenance:
            events.append(self.agent.pending_provenance.pop(0))
        if pending_repeated_calls is not None:
            while pending_repeated_calls:
                events.append(pending_repeated_calls.pop(0))
        while self.agent.subagent_repeated_calls:
            events.append(self.agent.subagent_repeated_calls.pop(0))
        if pending_cache_events is not None:
            while pending_cache_events:
                events.append(pending_cache_events.pop(0))
        while self.agent.subagent_model_request_stats:
            events.append(self.agent.subagent_model_request_stats.pop(0))
        while self.agent.subagent_model_switches:
            events.append(self.agent.subagent_model_switches.pop(0))
        if include_budget:
            if pending_budget_warnings is not None:
                while pending_budget_warnings:
                    events.append(pending_budget_warnings.pop(0))
            while self.agent.subagent_budget_warnings:
                events.append(self.agent.subagent_budget_warnings.pop(0))
        return events

    def _process_tool_result_event(
        self,
        event: FunctionToolResultEvent,
        *,
        prov_tracker: Any,
        pending_repeated_calls: list[RepeatedCall],
        bash_pre_snapshots: dict[str, str | None],
        bash_workspace_changed: dict[str, bool | None],
        completed_returns: dict[str, ToolReturnPart],
        todo_call_args: dict[str, Any],
        run_usage: RunUsage,
        all_messages: list[ModelMessage],
        turn_tool_calls: int,
    ) -> tuple[list[HarnessEvent], bool]:
        """Handle a FunctionToolResultEvent and return (events_to_yield, mutated)."""
        out_events: list[HarnessEvent] = []
        mutated = False
        call_id = getattr(event.part, "tool_call_id", "") or ""
        if prov_tracker is not None and call_id:
            prov_tracker.end_pending_write_by_id(call_id)
        out_events.extend(
            self._drain_pending_events(
                pending_repeated_calls=pending_repeated_calls,
                include_compactions=False,
                include_budget=False,
            )
        )
        if event.part.tool_name == "run_bash" and call_id:
            before_snap = bash_pre_snapshots.pop(call_id, None)
            if before_snap is not None and self.agent.workspace_root is not None:
                after_snap = workspace_snapshot(self.agent.workspace_root)
                if after_snap is not None:
                    bash_workspace_changed[call_id] = after_snap != before_snap
        if isinstance(event.part, ToolReturnPart):
            completed_returns[event.part.tool_call_id] = event.part
        content = str(event.part.content)
        if event.part.tool_name in MUTATING_FILE_TOOLS and not is_tool_error_result(
            content
        ):
            mutated = True
        web_meta: dict[str, Any] | None = None
        if event.part.tool_name == "web_fetch":
            parsed_web = parse_web_fetch_trace_summary(content)
            if parsed_web is not None:
                preview, web_meta = parsed_web
            else:
                preview = content[:200] + "..." if len(content) > 200 else content
        else:
            preview = content[:200] + "..." if len(content) > 200 else content
        if call_id:
            if self.agent.output_store.consume_pre_saved(call_id):
                stored_ref = self.agent.output_store.get_ref(call_id)
            else:
                stored_ref = self.agent.output_store.put(call_id, content)
        else:
            stored_ref = None
        in_t, out_t, cache_t, reqs = self._total_usage(run_usage)
        self.live_messages = list(all_messages)
        out_events.append(
            ToolCallFinished(
                tool_name=event.part.tool_name,
                output_preview=preview,
                full_output=(
                    content if event.part.tool_name == "delegate_task" else None
                ),
                tool_call_id=call_id,
                is_error=content.startswith(("Error:", "Permission denied", "Denied:")),
                input_tokens=in_t,
                output_tokens=out_t,
                cache_read_tokens=cache_t,
                cache_write_tokens=getattr(run_usage, "cache_write_tokens", 0) or 0,
                cache_write_1h_tokens=getattr(run_usage, "cache_write_1h_tokens", 0)
                or 0,
                requests=reqs,
                metadata=web_meta,
                output_ref=(stored_ref.to_dict() if stored_ref is not None else None),
            )
        )
        if event.part.tool_name == "todo_write":
            raw_todo_args = todo_call_args.pop(call_id, None)
            if not is_tool_error_result(content) and isinstance(raw_todo_args, dict):
                try:
                    updated_todos = validate_todo_items(raw_todo_args.get("items"))
                except (ValueError, TypeError):
                    updated_todos = None
                if updated_todos is not None:
                    self.todos = updated_todos
                    self._todo_step_count = reqs
                    out_events.append(
                        TodoUpdated(
                            items=list(self.todos),
                            source="model",
                            step=reqs,
                            tool_calls=turn_tool_calls,
                            verify_status=self.last_verify_status,
                        )
                    )
        return out_events, mutated

    def _prepare_turn_input(
        self, user_prompt: str
    ) -> tuple[list[ModelMessage], str | None]:
        next_history: list[ModelMessage] = list(self.agent.message_history)
        plan_note = self._pending_plan_mode_note
        self._pending_plan_mode_note = ""
        extra_notes: list[UserPromptPart] = (
            [UserPromptPart(content=plan_note)] if plan_note else []
        )
        date_part = UserPromptPart(content=format_date_note())
        if next_history and _is_standalone_todo_clear_request(next_history[-1]):
            self._todo_cleared_pending = False
            self._todo_carryover_pending = False
            next_history[-1] = ModelRequest(
                parts=[
                    SystemPromptPart(content=TODO_CLEARED_NOTE),
                    *extra_notes,
                    UserPromptPart(content=user_prompt),
                    date_part,
                ]
            )
            return next_history, None
        if self._todo_cleared_pending:
            self._todo_cleared_pending = False
            self._todo_carryover_pending = False
            next_history.append(
                ModelRequest(
                    parts=[
                        SystemPromptPart(content=TODO_CLEARED_NOTE),
                        *extra_notes,
                        UserPromptPart(content=user_prompt),
                        date_part,
                    ]
                )
            )
            return next_history, None
        if self._todo_carryover_pending and self.todos:
            self._todo_carryover_pending = False
            next_history.append(
                ModelRequest(
                    parts=[
                        SystemPromptPart(
                            content=format_todo_carryover_note(self.todos)
                        ),
                        *extra_notes,
                        UserPromptPart(content=user_prompt),
                        date_part,
                    ]
                )
            )
            return next_history, None
        next_history.append(
            ModelRequest(
                parts=[
                    *extra_notes,
                    UserPromptPart(content=user_prompt),
                    date_part,
                ]
            )
        )
        return next_history, None

    def _process_tool_call_event(
        self,
        event: FunctionToolCallEvent,
        *,
        todo_call_args: dict[str, Any],
        bash_pre_snapshots: dict[str, str | None],
        all_messages: list[ModelMessage],
    ) -> ToolCallStarted:
        self._todo_tool_call_count += 1
        sig = (event.part.tool_name, event.part.args_as_json_str())
        call_id = getattr(event.part, "tool_call_id", "") or ""
        if sig[0] == "todo_write" and call_id:
            try:
                todo_call_args[call_id] = event.part.args_as_dict()
            except Exception:  # noqa: BLE001
                todo_call_args[call_id] = None
        if sig[0] == "run_bash" and call_id and self.agent.workspace_root is not None:
            bash_pre_snapshots[call_id] = workspace_snapshot(self.agent.workspace_root)
        self.live_messages = list(all_messages)
        return ToolCallStarted(tool_name=sig[0], args=sig[1], tool_call_id=call_id)

    def _check_verify_gate(
        self,
        *,
        verify_attempt: int,
        turn_start_snapshot: str | None,
        mutated_in_turn: bool,
        mutated_paths: Sequence[str] = (),
    ) -> tuple[Any | None, FallbackVerifySpec | None, str, VerifyFinished | None]:
        """Resolve verify config (or F60 build fallback) and gate checks.

        Returns ``(cfg_to_run, fallback_spec, final_status, early_event)``.
        """
        if (
            self.is_subagent
            or self.agent.read_only
            or not self.verify_enabled
            or self.agent.workspace_root is None
            or getattr(self.agent, "no_workspace", False)
        ):
            return None, None, "", None
        try:
            resolved_verify = resolve_verify_config(
                self.agent.workspace_root,
                explicit_command=self.verify_command,
                timeout_seconds=self.verify_timeout_seconds,
                max_fix_attempts=self.verify_max_fix_attempts,
                store_path=self.verify_approvals_path,
                source=("eval" if self._verify_source == "eval" else "flag"),
            )
        except VerifyConfigError as ve:
            self.last_verify_status = "failed"
            return (
                None,
                None,
                "verify_failed",
                VerifyFinished(
                    command=self.verify_command or "",
                    status="failed",
                    exit_code=None,
                    duration_ms=0,
                    output_preview=f"Invalid verify config: {ve}",
                    attempt=verify_attempt + 1,
                ),
            )
        if resolved_verify.config is None:
            # F60: build-fallback verify when no verify.toml / --verify is configured.
            if verify_attempt == 0:
                after_turn_snap = workspace_snapshot(self.agent.workspace_root)
                if turn_start_snapshot is not None and after_turn_snap is not None:
                    files_changed = after_turn_snap != turn_start_snapshot
                else:
                    files_changed = mutated_in_turn
                if not files_changed:
                    return None, None, "", None
            if not resolve_verify_auto_enabled(self.agent.workspace_root):
                return None, None, "", None
            changed_files = self._collect_turn_changed_files(
                list(mutated_paths), turn_start_snapshot
            )
            fb = detect_fallback_verify(
                self.agent.workspace_root,
                changed_files=changed_files,
                timeout_seconds=self.verify_timeout_seconds,
                max_fix_attempts=self.verify_max_fix_attempts,
            )
            if fb is None:
                return None, None, "", None
            avail = check_verify_tool_available(fb.required_tool, self.agent.sandbox)
            if avail is False or fb.required_tool in self._missing_verify_tools_noted:
                # F73 Rule 2: when a non-Python fallback tool is missing and some
                # .py/.pyi files changed, fall back to trusted Python py_compile.
                if fb.kind != "python":
                    py_fb = detect_python_fallback_verify(
                        self.agent.workspace_root,
                        changed_files=changed_files,
                        timeout_seconds=self.verify_timeout_seconds,
                        max_fix_attempts=self.verify_max_fix_attempts,
                    )
                    if (
                        py_fb is not None
                        and check_verify_tool_available(
                            py_fb.required_tool, self.agent.sandbox
                        )
                        is not False
                    ):
                        return py_fb.config, py_fb, "", None
                self.last_verify_status = "skipped_missing_tool"
                if fb.required_tool not in self._missing_verify_tools_noted:
                    self._missing_verify_tools_noted.add(fb.required_tool)
                    return (
                        None,
                        None,
                        "skipped_missing_tool",
                        VerifyFinished(
                            command=fb.command,
                            status="skipped_missing_tool",
                            exit_code=127,
                            duration_ms=0,
                            output_preview=(
                                f"Skipped auto-verify ({fb.kind}): "
                                f"'{fb.required_tool}' is not installed."
                            ),
                            attempt=0,
                        ),
                    )
                return None, None, "skipped_missing_tool", None
            return fb.config, fb, "", None

        cfg = resolved_verify.config
        if verify_attempt == 0:
            after_turn_snap = workspace_snapshot(self.agent.workspace_root)
            if turn_start_snapshot is not None and after_turn_snap is not None:
                files_changed = after_turn_snap != turn_start_snapshot
            else:
                files_changed = mutated_in_turn
            if not files_changed:
                self.last_verify_status = "skipped_no_changes"
                return None, None, "skipped_no_changes", None
        if not resolved_verify.is_approved:
            self.last_verify_status = "not_approved"
            return (
                None,
                None,
                "not_approved",
                VerifyFinished(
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
                ),
            )
        return cfg, None, "", None

    async def _authorize_auto_verify(
        self,
        *,
        cfg: Any,
        fb_spec: FallbackVerifySpec,
        verify_attempt: int,
    ) -> tuple[bool, VerifyFinished | None]:
        """Gate untrusted F60 auto-verify commands through the permission policy like `run_bash`."""
        perm = await check_permission_async(
            "run_bash",
            {"command": cfg.command},
            self.agent.policy,
            self.agent.approver,
            tool_call_id=f"verify-auto-{verify_attempt + 1}",
            on_decision=self.agent.record_decision,
            agent_name=self.agent.agent_name,
        )
        if perm.allowed:
            return True, None
        self.last_verify_status = "not_approved"
        denial = perm.denial_message or perm.reason or "permission denied"
        if perm.outcome == "denied_unattended":
            if fb_spec.kind in self._unattended_auto_verify_noted:
                return False, None
            self._unattended_auto_verify_noted.add(fb_spec.kind)
            note = (
                f"Skipped auto-verify ({fb_spec.kind}): {denial}"
                if perm.once_only
                else (
                    f"Skipped auto-verify ({fb_spec.kind}): requires approval "
                    f"in {self.agent.policy.mode} mode (unattended run)."
                )
            )
            return (
                False,
                VerifyFinished(
                    command=cfg.command,
                    status="not_approved",
                    exit_code=None,
                    duration_ms=0,
                    output_preview=note,
                    attempt=0,
                ),
            )
        return (
            False,
            VerifyFinished(
                command=cfg.command,
                status="not_approved",
                exit_code=None,
                duration_ms=0,
                output_preview=f"Skipped auto-verify ({fb_spec.kind}): {denial}",
                attempt=0,
            ),
        )

    async def _maybe_prompt_implicit_plan_approval(
        self,
        *,
        final_reply_text: str,
        turn_messages: list[ModelMessage],
        pre_turn_len: int,
        implicit_plan_prompt_count_ref: list[int],
        interaction_bridge: HumanInputBridge,
        outcome_ref: dict[str, Any],
    ) -> AsyncIterator[HarnessEvent]:
        """F152: prompt for plan approval when a model-initiated plan ends as plain text."""
        last_enter_idx = -1
        for idx, msg in enumerate(turn_messages):
            if isinstance(msg, ModelResponse) and any(
                isinstance(p, ToolCallPart) and p.tool_name == "enter_plan_mode"
                for p in msg.parts
            ):
                last_enter_idx = idx
        scan_start = last_enter_idx if last_enter_idx >= 0 else pre_turn_len
        called_exit_plan_mode = any(
            isinstance(p, ToolCallPart) and p.tool_name == "exit_plan_mode"
            for m in turn_messages[scan_start:]
            if isinstance(m, ModelResponse)
            for p in m.parts
        )
        if (
            self.is_subagent
            or self.agent.read_only
            or not self.agent.policy.plan_mode
            or self.agent.policy.plan_mode_source != "model"
            or self.human_input_handler is None
            or called_exit_plan_mode
            or implicit_plan_prompt_count_ref[0] >= 10
            or not final_reply_text.strip()
            or is_question_only_reply(final_reply_text)
            or not looks_like_written_plan(final_reply_text)
        ):
            return

        implicit_plan_prompt_count_ref[0] += 1
        plan_text = final_reply_text.strip()[:MAX_PLAN_CHARS]
        plan_req = HumanInputRequest.new(
            kind="plan_approval",
            question="Review and approve this plan",
            options=(
                "Approve",
                "Approve & auto-accept edits",
                "Reject with feedback",
            ),
            plan=plan_text,
            agent_name=self.agent.agent_name,
        )
        yield QuestionAsked(
            request_id=plan_req.request_id,
            question=plan_req.question,
            options=list(plan_req.options),
            kind="plan_approval",
            plan=plan_req.plan,
            agent_name=self.agent.agent_name,
        )
        plan_resp = await interaction_bridge.request_input(plan_req)
        plan_decision = resolve_plan_decision(plan_resp)
        yield QuestionAnswered(
            request_id=plan_req.request_id,
            kind="plan_approval",
            answer=plan_resp.answer,
            selected_option=plan_resp.selected_option,
            plan_decision=plan_decision,
            answered_by=plan_resp.answered_by,
            cancelled=plan_resp.cancelled,
            agent_name=self.agent.agent_name,
        )
        if not plan_resp.cancelled and plan_decision in {
            "approve",
            "approve_auto_edits",
        }:
            prev_mode = self.agent.policy.mode
            restored_mode = self.agent.policy.exit_plan_mode(plan_decision)
            self._record_approved_plan(plan_text)
            yield PlanModeChanged(
                active=False,
                source="plan_approved",
                previous_permission_mode=prev_mode,
                permission_mode=restored_mode,
                plan_summary=plan_req.question,
                agent_name=self.agent.agent_name,
            )
            if plan_decision == "approve_auto_edits" and restored_mode == "auto_edits":
                cont_note = (
                    f"{PLAN_APPROVED_RESULT_PREFIX} with auto-accept edits enabled "
                    "(permission mode is now 'auto_edits'; protected paths still require approval). "
                    "Plan mode is now off. Begin executing the approved plan in this turn."
                )
            else:
                cont_note = (
                    f"{PLAN_APPROVED_RESULT_PREFIX}. Plan mode is now off "
                    f"(permission mode is '{restored_mode}'). "
                    "Begin executing the approved plan in this turn."
                )
            outcome_ref["continue_messages"] = [
                *turn_messages,
                ModelRequest(parts=[UserPromptPart(content=cont_note)]),
            ]
            return

        feedback = (plan_resp.answer or "").strip()
        if not plan_resp.cancelled and feedback:
            reject_note = (
                f"Plan rejected — remaining in plan mode.\n"
                f"User feedback: {feedback}\n"
                "Revise the plan and call exit_plan_mode(plan=...) when ready."
            )
            outcome_ref["continue_messages"] = [
                *turn_messages,
                ModelRequest(parts=[UserPromptPart(content=reject_note)]),
            ]

    async def _run_post_reply_hooks(
        self,
        *,
        final_reply_text: str,
        turn_messages: list[ModelMessage],
        pre_turn_len: int,
        implicit_plan_prompt_count_ref: list[int],
        interaction_bridge: HumanInputBridge,
        verify_attempt_ref: list[int],
        turn_start_snapshot: Any,
        mutated_in_turn: bool,
        mutated_paths: list[str],
        pending_budget_warnings: list[BudgetWarning],
        pending_cache_events: list[HarnessEvent],
        repeat_tracker: RepeatTracker,
        outcome_ref: dict[str, Any],
    ) -> AsyncIterator[HarnessEvent]:
        """Run F152 implicit plan approval and M5/F60 post-reply verification hooks."""
        plan_outcome: dict[str, Any] = {}
        async for plan_ev in self._maybe_prompt_implicit_plan_approval(
            final_reply_text=final_reply_text,
            turn_messages=turn_messages,
            pre_turn_len=pre_turn_len,
            implicit_plan_prompt_count_ref=implicit_plan_prompt_count_ref,
            interaction_bridge=interaction_bridge,
            outcome_ref=plan_outcome,
        ):
            yield plan_ev
        plan_continue_msgs = plan_outcome.get("continue_messages")
        if plan_continue_msgs is not None:
            self.agent.message_history = plan_continue_msgs
            repeat_tracker.reset()
            outcome_ref["should_continue"] = True
            outcome_ref["next_history"] = plan_continue_msgs
            outcome_ref["clear_reply"] = True
            return

        verify_outcome: dict[str, Any] = {}
        async for v_ev in self._run_verify_after_reply(
            verify_attempt_ref=verify_attempt_ref,
            turn_start_snapshot=turn_start_snapshot,
            mutated_in_turn=mutated_in_turn,
            mutated_paths=mutated_paths,
            turn_messages=turn_messages,
            pending_budget_warnings=pending_budget_warnings,
            pending_cache_events=pending_cache_events,
            outcome_ref=verify_outcome,
        ):
            yield v_ev
        should_cont, next_hist, verify_status = self._resolve_post_verify_continuation(
            verify_outcome=verify_outcome,
            turn_messages=turn_messages,
            repeat_tracker=repeat_tracker,
        )
        outcome_ref["should_continue"] = should_cont
        outcome_ref["next_history"] = next_hist
        outcome_ref["verify_status"] = verify_status

    def _collect_pre_turn_events(
        self,
        *,
        user_prompt: str,
        return_switch_ev: HarnessEvent | None,
        elapsed_ms: int,
    ) -> tuple[list[HarnessEvent], bool]:
        """Collect pre-turn warnings/pins and check pre-turn budget breach.

        Returns ``(events, should_abort)``.
        """
        events: list[HarnessEvent] = []
        if return_switch_ev is not None:
            events.append(return_switch_ev)

        tel_warn = self.budget_tracker.consume_telemetry_warning()
        if tel_warn:
            events.append(
                BudgetWarning(
                    scope="telemetry",
                    dimension="telemetry",
                    message=tel_warn,
                    model_spec=self.agent.model_spec,
                )
            )
        unpriced_warn = self.budget_tracker.check_unpriced_model_warning(
            self.agent.model_spec
        )
        if unpriced_warn:
            events.append(
                BudgetWarning(
                    scope="model",
                    dimension="unpriced",
                    message=unpriced_warn,
                    model_spec=self.agent.model_spec,
                )
            )
        if not self.is_subagent:
            pre_turn_breach = self.budget_tracker.check_before_turn(
                self.agent.model_spec
            )
            if pre_turn_breach is not None:
                self._turn_active = False
                self._live_turn_events = None
                events.append(
                    RunError(
                        message=self.budget_tracker.format_breach_message(
                            pre_turn_breach
                        ),
                        kind="budget_exceeded",
                        duration_ms=elapsed_ms,
                        cost_usd=0.0
                        if self.budget_tracker.session_cost_usd_or_none is not None
                        else None,
                        session_cost_usd=self.budget_tracker.session_cost_usd_or_none,
                        session_tokens=self.budget_tracker.session_tokens,
                    )
                )
                return events, True
            self.budget_tracker.start_turn()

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
            events.append(RulePinned(rules=new_pins, dropped=dropped))

        # Repair any dangling tool calls left over from an interrupted turn
        if self.agent.message_history:
            self.agent.message_history = repair_dangling_tool_calls(
                self.agent.message_history
            )

        # M9 Step 5 (Decision 6): if main model's window is smaller than the
        # current context, switch to a bigger-window model instead of compacting.
        pre_upgrade_ev = self._maybe_pre_turn_context_upgrade(user_prompt)
        if pre_upgrade_ev is not None:
            events.append(pre_upgrade_ev)

        return events, False

    async def _iter_agent_run(
        self,
        *,
        next_prompt: Any,
        next_history: list[ModelMessage],
        limits: UsageLimits,
        run_usage: RunUsage,
        active_run_ref: list[Any],
        run_all_msgs_ref: list[list[ModelMessage]],
        repeat_tracker: RepeatTracker,
        pending_compactions: list[ContextCompacted],
        pending_repeated_calls: list[RepeatedCall],
        pending_budget_warnings: list[BudgetWarning],
        pending_cache_events: list[HarnessEvent],
        fallback_retried_ref: list[bool],
        inject_80_ref: list[bool],
        sync_budget_usage: Any,
        todo_call_args: dict[str, Any],
        bash_pre_snapshots: dict[str, str | None],
        bash_workspace_changed: dict[str, bool | None],
        completed_returns: dict[str, ToolReturnPart],
        turn_tool_calls_ref: list[int],
        mutated_in_turn_ref: list[bool],
        interaction_bridge: HumanInputBridge,
        live_interaction_queue: asyncio.Queue[HarnessEvent],
        emitted_text_flag: list[bool],
        request_index_ref: list[int],
    ) -> AsyncGenerator[HarnessEvent, None]:
        """Run a single ``agent.iter(...)`` loop with explicit ``aclosing`` cleanup (F179)."""
        closing_gen = False
        emitted_thinking_reqs: set[int] = set()
        req_started_at = 0.0
        try:
            async with self.agent._agent.iter(
                next_prompt,
                message_history=next_history,
                usage_limits=limits,
                usage=run_usage,
            ) as run:
                active_run_ref[0] = run
                self._active_run = run
                self._requeue_undelivered_steers_onto(run)
                try:
                    async for node in run:
                        run_all_msgs_ref[0] = list(run.all_messages())
                        self._sync_delivered_steers(run, repeat_tracker=repeat_tracker)
                        for ev in self._drain_pending_events(
                            pending_compactions=pending_compactions,
                            pending_repeated_calls=pending_repeated_calls,
                            pending_budget_warnings=pending_budget_warnings,
                            pending_cache_events=pending_cache_events,
                        ):
                            yield ev
                        if Agent.is_call_tools_node(node):
                            fallback_retried_ref[0] = False
                            sync_budget_usage()
                            if (
                                self.emit_live_stages
                                and request_index_ref[0] not in emitted_thinking_reqs
                            ):
                                non_stream_thinking = _extract_thinking_from_response(
                                    node.model_response
                                )
                                if non_stream_thinking:
                                    emitted_thinking_reqs.add(request_index_ref[0])
                                    dur_ms = (
                                        max(
                                            0,
                                            int(
                                                (time.monotonic() - req_started_at)
                                                * 1000
                                            ),
                                        )
                                        if req_started_at > 0.0
                                        else 0
                                    )
                                    yield AssistantThinking(
                                        text=non_stream_thinking,
                                        request_index=request_index_ref[0],
                                        duration_ms=dur_ms,
                                    )
                            has_tool_calls = any(
                                isinstance(p, ToolCallPart)
                                for p in node.model_response.parts
                            )
                            if self.emit_live_stages and has_tool_calls:
                                note_text = "\n\n".join(
                                    p.content.strip()
                                    for p in node.model_response.parts
                                    if isinstance(p, TextPart) and p.content.strip()
                                )
                                if note_text:
                                    yield AssistantNote(
                                        text=note_text,
                                        request_index=request_index_ref[0],
                                    )
                                yield TurnStage(
                                    stage="running_step",
                                    request_index=request_index_ref[0],
                                )
                            for ev in self._drain_pending_events(
                                pending_budget_warnings=pending_budget_warnings,
                                pending_cache_events=pending_cache_events,
                                include_compactions=False,
                            ):
                                yield ev
                            node_breach, node_notice = (
                                self.budget_tracker.check_after_request(
                                    model_spec=self.agent.model_spec
                                )
                            )
                            if node_notice is not None:
                                inject_80_ref[0] = True
                                yield _budget_warning_from_notice(
                                    node_notice, self.agent.model_spec
                                )
                            if node_breach is not None:
                                raise _BudgetExceeded(
                                    node_breach, list(run.all_messages())
                                )
                            async with aclosing(
                                self._stream_call_tools_node(
                                    node,
                                    run,
                                    todo_call_args=todo_call_args,
                                    bash_pre_snapshots=bash_pre_snapshots,
                                    bash_workspace_changed=bash_workspace_changed,
                                    completed_returns=completed_returns,
                                    pending_repeated_calls=pending_repeated_calls,
                                    run_usage=run_usage,
                                    turn_tool_calls_ref=turn_tool_calls_ref,
                                    mutated_in_turn_ref=mutated_in_turn_ref,
                                    interaction_bridge=interaction_bridge,
                                    live_interaction_queue=live_interaction_queue,
                                    repeat_tracker=repeat_tracker,
                                )
                            ) as tool_stream:
                                async for tool_ev in tool_stream:
                                    yield tool_ev
                        elif Agent.is_model_request_node(node):
                            request_index_ref[0] += 1
                            req_idx = request_index_ref[0]
                            req_started_at = time.monotonic()
                            if self.emit_live_stages:
                                yield TurnStage(stage="reading", request_index=req_idx)
                            if self.stream_text and _can_stream(self.agent.model):
                                async with aclosing(
                                    _stream_request_deltas(
                                        node,
                                        run.ctx,
                                        emitted_text_flag,
                                        emit_stages=self.emit_live_stages,
                                        request_index=req_idx,
                                        thinking_quiet_seconds=self.thinking_quiet_seconds,
                                        emitted_thinking_reqs=emitted_thinking_reqs,
                                    )
                                ) as delta_stream:
                                    async for delta_ev in delta_stream:
                                        yield delta_ev
                        elif (
                            Agent.is_end_node(node)
                            and self.emit_live_stages
                            and request_index_ref[0] not in emitted_thinking_reqs
                        ):
                            all_msgs = list(run.all_messages())
                            last_resp = next(
                                (
                                    m
                                    for m in reversed(all_msgs)
                                    if isinstance(m, ModelResponse)
                                ),
                                None,
                            )
                            if last_resp is not None:
                                non_stream_thinking = _extract_thinking_from_response(
                                    last_resp
                                )
                                if non_stream_thinking:
                                    emitted_thinking_reqs.add(request_index_ref[0])
                                    dur_ms = (
                                        max(
                                            0,
                                            int(
                                                (time.monotonic() - req_started_at)
                                                * 1000
                                            ),
                                        )
                                        if req_started_at > 0.0
                                        else 0
                                    )
                                    yield AssistantThinking(
                                        text=non_stream_thinking,
                                        request_index=request_index_ref[0],
                                        duration_ms=dur_ms,
                                    )
                except GeneratorExit:
                    closing_gen = True
                    self.agent.sandbox.cancel_running()
                    raise
                self._sync_delivered_steers(run, repeat_tracker=repeat_tracker)
                self._active_run = None
        except Exception:
            if closing_gen:
                # Closing run_turn() from another context can make pydantic-ai's
                # __aexit__ raise ValueError on ContextVar.reset; never treat that
                # as a provider error or yield during GeneratorExit (F179).
                raise GeneratorExit from None
            raise

    async def _finalize_doom_loop_events(
        self,
        dl: _DoomLoopDetected,
        *,
        pending_compactions: list[ContextCompacted],
        pending_repeated_calls: list[RepeatedCall],
        completed_returns: dict[str, ToolReturnPart],
        run_usage: RunUsage,
        sync_budget_usage: Any,
        elapsed_ms: Any,
    ) -> list[HarnessEvent]:
        """Build final events and update history when doom-loop protection stops a turn."""
        self._turn_active = False
        out: list[HarnessEvent] = list(
            self._drain_pending_events(
                pending_compactions=pending_compactions,
                pending_repeated_calls=pending_repeated_calls,
                include_budget=False,
            )
        )
        clean_messages = repair_dangling_tool_calls(
            dl.messages,
            completed_returns=completed_returns,
        )
        summary_text, summary_usage = await self._generate_doom_loop_summary(
            clean_messages,
            decision=dl.decision,
        )
        run_usage.incr(summary_usage)
        sync_budget_usage()
        in_t, out_t, cache_t, reqs = self._total_usage(run_usage)
        if not self.is_subagent:
            self.budget_tracker.finish_turn()

        if summary_text:
            self.agent.message_history = [
                *clean_messages,
                ModelResponse(parts=[TextPart(content=summary_text)]),
            ]
            out.append(
                AssistantReply(
                    text=summary_text,
                    model_spec=self.agent.model_spec,
                    input_tokens=in_t,
                    output_tokens=out_t,
                    cache_read_tokens=cache_t,
                    requests=reqs,
                    duration_ms=elapsed_ms(),
                    cost_usd=self.budget_tracker.turn_cost_usd_or_none,
                    session_cost_usd=self.budget_tracker.session_cost_usd_or_none,
                    session_tokens=self.budget_tracker.session_tokens,
                )
            )
            out.append(
                self._build_turn_error(
                    message=str(dl),
                    kind="doom_loop",
                    duration_ms=elapsed_ms(),
                )
            )
        else:
            self.agent.message_history = clean_messages
            out.append(
                self._build_turn_error(
                    message=str(dl),
                    kind="doom_loop",
                    duration_ms=elapsed_ms(),
                    run_usage=run_usage,
                )
            )
        return out

    def _finalize_terminal_error_events(
        self,
        exc: Exception,
        *,
        recorded_provider_error_exc: Exception | None,
        pending_compactions: list[ContextCompacted],
        pending_repeated_calls: list[RepeatedCall],
        run_usage: RunUsage,
        sync_budget_usage: Any,
        elapsed_ms: Any,
    ) -> list[HarnessEvent]:
        """Build final events for terminal turn errors (context/step limits, refusal, generic)."""
        out: list[HarnessEvent] = []
        if isinstance(exc, _ContextLimitExceeded):
            out.extend(
                self._drain_pending_events(
                    pending_compactions=pending_compactions,
                    pending_repeated_calls=pending_repeated_calls,
                    include_budget=False,
                )
            )
            sync_budget_usage()
            if not self.is_subagent:
                self.budget_tracker.finish_turn()
            out.append(
                self._build_turn_error(
                    message=str(exc),
                    kind="max_tokens",
                    duration_ms=elapsed_ms(),
                    run_usage=run_usage,
                )
            )
            return out
        if isinstance(exc, UsageLimitExceeded):
            out.extend(
                self._drain_pending_events(
                    pending_repeated_calls=pending_repeated_calls,
                    include_compactions=False,
                    include_budget=False,
                )
            )
            sync_budget_usage()
            if not self.is_subagent:
                self.budget_tracker.finish_turn()
            out.append(
                self._build_turn_error(
                    message=f"Reached max step limit ({self.agent.max_steps}).",
                    kind="max_steps",
                    duration_ms=elapsed_ms(),
                    run_usage=run_usage,
                )
            )
            return out
        if isinstance(exc, ContentFilterError):
            sync_budget_usage()
            if not self.is_subagent:
                self.budget_tracker.finish_turn()
            out.append(
                self._build_turn_error(
                    message=exc.message,
                    kind="refusal",
                    duration_ms=elapsed_ms(),
                    run_usage=run_usage,
                )
            )
            return out
        sync_budget_usage()
        if not self.is_subagent:
            self.budget_tracker.finish_turn()
        msg = str(exc)
        if exc is not recorded_provider_error_exc:
            unavail_ev = self._record_provider_error(exc, msg)
            if unavail_ev is not None:
                out.append(unavail_ev)
        lower = msg.lower()
        kind = (
            "refusal"
            if ("cyber_policy" in lower or "cybersecurity risk" in lower)
            else ""
        )
        out.append(
            self._build_turn_error(
                message=msg,
                kind=kind,
                duration_ms=elapsed_ms(),
                run_usage=run_usage,
            )
        )
        return out

    async def run_turn(self, user_prompt: str) -> AsyncGenerator[HarnessEvent, None]:
        """Run one user turn and yield live tool & reply events."""
        gen: Any = self._run_turn_impl(user_prompt)
        async with aclosing(gen) as events:
            async for ev in events:
                yield ev

    async def _run_turn_impl(self, user_prompt: str) -> AsyncIterator[HarnessEvent]:
        async with self._lock:
            turn_start = time.monotonic()

            def _elapsed_ms() -> int:
                return max(0, round((time.monotonic() - turn_start) * 1000))

            live_interaction_queue: asyncio.Queue[HarnessEvent] = asyncio.Queue()
            self._live_turn_events = live_interaction_queue
            self._stopped_helper_progress.clear()
            self._turn_active = True
            self._reset_turn_agent_buffers()

            limits = UsageLimits(request_limit=self.agent.max_steps)
            run_usage = RunUsage()
            prev_cumulative_input = 0
            prev_cumulative_cache = 0
            repeat_tracker = RepeatTracker()
            pending_compactions: list[ContextCompacted] = []
            pending_repeated_calls: list[RepeatedCall] = []
            pending_budget_warnings: list[BudgetWarning] = []
            pending_cache_events: list[HarnessEvent] = []
            bash_pre_snapshots: dict[str, str | None] = {}
            bash_workspace_changed: dict[str, bool | None] = {}
            mutated_paths: list[str] = []
            usage_synced: list[int] = [0, 0, 0, 0, 0, 0]
            compacted_in_turn = False
            inject_80_ref = [False]

            def _sync_budget_usage() -> None:
                self._record_request_delta(
                    run_usage,
                    usage_synced,
                    pending_budget_warnings=pending_budget_warnings,
                    pending_cache_events=pending_cache_events,
                )

            return_switch_ev = await self._prepare_turn_model_and_pool(user_prompt)

            yield TurnStarted(
                prompt=user_prompt,
                agent_name=self.agent.agent_name,
                model_spec=self.agent.model_spec,
                surface=self.surface,
                session_id=self.session_id,
                workspace=(
                    str(self.agent.workspace_root.resolve())
                    if self.agent.workspace_root is not None
                    else ""
                ),
                cache_ttl=self.agent.cache_ttl,
                prefix_hash=self.agent.prefix_fingerprint()[0],
            )
            pre_turn_events, pre_turn_aborted = self._collect_pre_turn_events(
                user_prompt=user_prompt,
                return_switch_ev=return_switch_ev,
                elapsed_ms=_elapsed_ms(),
            )
            for ev in pre_turn_events:
                yield ev
            if pre_turn_aborted:
                return

            # Between-turn compaction pass before starting the model loop
            try:
                if self.agent.message_history:
                    compacted_hist, pre_ev = self._compact_history(
                        self.agent.message_history,
                        pending_budget_warnings=pending_budget_warnings,
                        already_compacted_in_turn=compacted_in_turn,
                    )
                    self.agent.message_history = compacted_hist
                    for ev in self._drain_pending_events(
                        pending_budget_warnings=pending_budget_warnings,
                        pending_cache_events=pending_cache_events,
                        include_compactions=False,
                    ):
                        yield ev
                    if pre_ev is not None:
                        compacted_in_turn = True
                        yield pre_ev
            except _ContextLimitExceeded as e:
                if not self.is_subagent:
                    self.budget_tracker.finish_turn()
                yield RunError(
                    message=str(e),
                    kind="max_tokens",
                    duration_ms=_elapsed_ms(),
                    cost_usd=self.budget_tracker.turn_cost_usd_or_none,
                    session_cost_usd=self.budget_tracker.session_cost_usd_or_none,
                    session_tokens=self.budget_tracker.session_tokens,
                )
                return

            pre_turn_history = list(self.agent.message_history)
            pre_turn_len = len(pre_turn_history)
            completed_returns: dict[str, ToolReturnPart] = {}
            self.agent.output_store.clear_pre_saved()
            self.last_verify_status = ""
            turn_start_snapshot = (
                workspace_snapshot(self.agent.workspace_root)
                if (
                    self.agent.workspace_root is not None
                    and not self.is_subagent
                    and not self.agent.read_only
                )
                else None
            )
            mutated_in_turn = False
            processed_call_ids = _collect_processed_call_ids(pre_turn_history)

            def _check_repeats_in_messages(
                messages: list[ModelMessage],
            ) -> list[ModelMessage]:
                nonlocal mutated_in_turn
                updated, did_mutate = _check_repeats_in_turn_messages(
                    messages,
                    repeat_tracker=repeat_tracker,
                    processed_call_ids=processed_call_ids,
                    bash_workspace_changed=bash_workspace_changed,
                    pending_repeated_calls=pending_repeated_calls,
                    mutated_paths=mutated_paths,
                    agent_name=self.agent.agent_name,
                )
                if did_mutate:
                    mutated_in_turn = True
                return updated

            def _mid_turn_processor(
                messages: list[ModelMessage],
            ) -> list[ModelMessage]:
                nonlocal prev_cumulative_input, prev_cumulative_cache
                nonlocal compacted_in_turn
                self._sync_delivered_steers(
                    self._active_run,
                    repeat_tracker=repeat_tracker,
                )
                checked = _check_repeats_in_messages(messages)
                self.live_messages = list(checked)
                cur_cumulative = run_usage.input_tokens or 0
                cur_cumulative_cache = run_usage.cache_read_tokens or 0
                if cur_cumulative > prev_cumulative_input:
                    self._last_request_input_tokens = (
                        cur_cumulative - prev_cumulative_input
                    )
                    self._last_request_cache_read_tokens = max(
                        0, cur_cumulative_cache - prev_cumulative_cache
                    )
                    self._last_request_model_spec = self.agent.model_spec
                    self._last_request_message_count = len(checked)
                    prev_cumulative_input = cur_cumulative
                    prev_cumulative_cache = cur_cumulative_cache

                _sync_budget_usage()
                breach, notice = self.budget_tracker.check_after_request(
                    model_spec=self.agent.model_spec
                )
                if breach is not None:
                    raise _BudgetExceeded(breach, checked)
                if notice is not None:
                    pending_budget_warnings.append(
                        _budget_warning_from_notice(notice, self.agent.model_spec)
                    )
                    inject_80_ref[0] = True

                # M9 Step 5 (Decision 6): upgrade main model if context exceeds window
                # before falling back to compaction.
                mid_upgrade = self._find_context_upgrade(checked)
                if mid_upgrade is not None:
                    raise _ContextWindowUpgrade(mid_upgrade, checked)

                processed, ev = self._compact_history(
                    checked,
                    pending_budget_warnings=pending_budget_warnings,
                    already_compacted_in_turn=compacted_in_turn,
                )
                if ev is not None:
                    compacted_in_turn = True
                    pending_compactions.append(ev)

                # Compaction may have invoked an LLM summarizer; re-check budget.
                breach2, notice2 = self.budget_tracker.check_after_request(
                    model_spec=self.agent.model_spec
                )
                if breach2 is not None:
                    raise _BudgetExceeded(breach2, processed)
                if notice2 is not None:
                    pending_budget_warnings.append(
                        _budget_warning_from_notice(notice2, self.agent.model_spec)
                    )
                    inject_80_ref[0] = True

                if inject_80_ref[0]:
                    inject_80_ref[0] = False
                    processed = _append_note_to_last_request(
                        processed, BUDGET_WARN_MODEL_NOTE
                    )

                est_in = estimate_tokens(
                    from_pydantic_messages(processed),
                    overhead_tokens=self._overhead_tokens(),
                )
                had_cache = (
                    self._last_request_cache_read_tokens > 0
                    or self.budget_tracker.last_call_had_cache(self.agent.model_spec)
                )
                prev_in = (
                    self._last_request_estimated_input
                    if self._last_request_estimated_input > 0
                    else (
                        self._last_request_input_tokens
                        if self._last_request_input_tokens > 0
                        else self.budget_tracker.last_call_input_tokens(
                            self.agent.model_spec
                        )
                    )
                )
                pre_breach = self.budget_tracker.check_before_request(
                    self.agent.model_spec,
                    est_in,
                    last_request_input_tokens=prev_in if had_cache else None,
                    last_request_had_cache=had_cache,
                )
                if pre_breach is not None:
                    raise _BudgetExceeded(pre_breach, processed)
                self._last_request_estimated_input = est_in
                return processed

            self.agent._history_processor = _mid_turn_processor
            decision_ctx_token = ACTIVE_DECISION_CONTEXT.set(
                (self.agent.record_decision, self.agent.agent_name)
            )
            keep_awake_mgr = get_keep_awake_manager()
            existing_lease = ACTIVE_KEEP_AWAKE_LEASE.get()
            if existing_lease is not None:
                own_keep_awake_lease: str | None = None
                keep_awake_ctx_token = None
            else:
                own_keep_awake_lease = keep_awake_mgr.acquire(
                    f"turn:{self.agent.agent_name}"
                )
                keep_awake_ctx_token = ACTIVE_KEEP_AWAKE_LEASE.set(own_keep_awake_lease)
            sleep_cfg = load_sleep_config(self.agent.workspace_root)
            interaction_bridge = HumanInputBridge(
                handler=self.human_input_handler,
                emit_event=live_interaction_queue.put_nowait,
                policy=self.agent.policy,
                agent_name=self.agent.agent_name,
                is_subagent=self.is_subagent,
                on_plan_approved=self._record_approved_plan,
                on_stopped_helper_progress=self._stopped_helper_progress.append,
                sleep_budget=SleepBudget(
                    max_seconds=sleep_cfg.max_seconds,
                    max_turn_seconds=sleep_cfg.max_turn_seconds,
                ),
                web_turn_state=WebTurnState(),
            )
            interaction_ctx_token = ACTIVE_HUMAN_INPUT_BRIDGE.set(interaction_bridge)
            # Delegated helpers must never inherit the parent's live command output callback.
            subagent_output_ctx_token = (
                ACTIVE_TOOL_OUTPUT_CALLBACK.set(None) if self.is_subagent else None
            )
            awaiting_partial_msgs: list[ModelMessage] = []
            recorded_provider_error_exc: Exception | None = None
            try:
                next_history, next_prompt = self._prepare_turn_input(user_prompt)
                emitted_text_flag = [False]
                request_index_ref = [0]
                verify_attempt_ref = [0]
                final_reply_text: str | None = None
                final_verify_status = ""
                todo_call_args: dict[str, Any] = {}
                turn_tool_calls_ref = [0]
                mutated_in_turn_ref = [mutated_in_turn]
                fallback_retried_for_request = False
                implicit_plan_prompt_count_ref = [0]

                while True:
                    self.agent._history_processor = _mid_turn_processor
                    run_all_msgs_ref: list[list[ModelMessage]] = [[]]
                    active_run_ref: list[Any] = [None]
                    fallback_retried_ref = [fallback_retried_for_request]
                    try:
                        async with aclosing(
                            self._iter_agent_run(
                                next_prompt=next_prompt,
                                next_history=next_history,
                                limits=limits,
                                run_usage=run_usage,
                                active_run_ref=active_run_ref,
                                run_all_msgs_ref=run_all_msgs_ref,
                                repeat_tracker=repeat_tracker,
                                pending_compactions=pending_compactions,
                                pending_repeated_calls=pending_repeated_calls,
                                pending_budget_warnings=pending_budget_warnings,
                                pending_cache_events=pending_cache_events,
                                fallback_retried_ref=fallback_retried_ref,
                                inject_80_ref=inject_80_ref,
                                sync_budget_usage=_sync_budget_usage,
                                todo_call_args=todo_call_args,
                                bash_pre_snapshots=bash_pre_snapshots,
                                bash_workspace_changed=bash_workspace_changed,
                                completed_returns=completed_returns,
                                turn_tool_calls_ref=turn_tool_calls_ref,
                                mutated_in_turn_ref=mutated_in_turn_ref,
                                interaction_bridge=interaction_bridge,
                                live_interaction_queue=live_interaction_queue,
                                emitted_text_flag=emitted_text_flag,
                                request_index_ref=request_index_ref,
                            )
                        ) as iter_events:
                            async for iter_ev in iter_events:
                                yield iter_ev
                        run = active_run_ref[0]
                        fallback_retried_for_request = fallback_retried_ref[0]
                        if mutated_in_turn_ref[0]:
                            mutated_in_turn = True
                    except UsageLimitExceeded:
                        active_run = active_run_ref[0]
                        if active_run is not None:
                            _check_repeats_in_messages(list(active_run.all_messages()))
                        self._save_partial_turn_history(
                            active_run=active_run,
                            fallback_msgs=run_all_msgs_ref[0],
                            pre_turn_len=pre_turn_len,
                            pre_turn_history=pre_turn_history,
                            completed_returns=completed_returns,
                            cancel_message="Stopped: max step limit reached.",
                        )
                        raise
                    except (asyncio.CancelledError, KeyboardInterrupt, GeneratorExit):
                        active_run = active_run_ref[0]
                        self.agent.sandbox.cancel_running()
                        self._dequeue_undelivered_steers_from(active_run)
                        self._active_run = None
                        self._save_partial_turn_history(
                            active_run=active_run,
                            fallback_msgs=run_all_msgs_ref[0],
                            pre_turn_len=pre_turn_len,
                            pre_turn_history=pre_turn_history,
                            completed_returns=completed_returns,
                            cancel_message="Cancelled by user.",
                        )
                        raise
                    except _ContextWindowUpgrade as upg:
                        self._active_run = None
                        self.agent.message_history = list(upg.messages)
                        yield self._apply_context_upgrade(upg.choice)
                        next_history = list(self.agent.message_history)
                        next_prompt = None
                        continue
                    except (AwaitingHumanInput, SubagentQuestionRaised):
                        active_run = active_run_ref[0]
                        awaiting_partial_msgs = (
                            list(active_run.all_messages())
                            if active_run is not None
                            else list(run_all_msgs_ref[0])
                        )
                        raise
                    except (_DoomLoopDetected, _BudgetExceeded):
                        raise
                    except (_ContextLimitExceeded, ContentFilterError) as limit_exc:
                        active_run = active_run_ref[0]
                        self._save_partial_turn_history(
                            active_run=active_run,
                            fallback_msgs=run_all_msgs_ref[0],
                            pre_turn_len=pre_turn_len,
                            pre_turn_history=pre_turn_history,
                            completed_returns=completed_returns,
                            cancel_message=f"Stopped: {limit_exc}",
                            redact_newest_tool_results=True,
                        )
                        raise
                    except Exception as req_exc:
                        active_run = active_run_ref[0]
                        run_all_msgs_before_error = run_all_msgs_ref[0]
                        if interaction_bridge.pending_unattended is not None:
                            awaiting_partial_msgs = (
                                list(active_run.all_messages())
                                if active_run is not None
                                else list(run_all_msgs_before_error)
                            )
                            raise interaction_bridge.pending_unattended from req_exc
                        if interaction_bridge.pending_subagent_question is not None:
                            awaiting_partial_msgs = (
                                list(active_run.all_messages())
                                if active_run is not None
                                else list(run_all_msgs_before_error)
                            )
                            raise (
                                interaction_bridge.pending_subagent_question
                            ) from req_exc
                        _sync_budget_usage()
                        req_msg = str(req_exc)
                        _code, err_kind = self._extract_error_status_and_kind(
                            req_exc, req_msg
                        )
                        unavail_ev = self._record_provider_error(req_exc, req_msg)
                        recorded_provider_error_exc = req_exc
                        if unavail_ev is not None:
                            yield unavail_ev
                        if not fallback_retried_for_request:
                            self._sync_delivered_steers(
                                active_run,
                                repeat_tracker=repeat_tracker,
                                confirm_existing=False,
                            )
                            fallback_msgs = (
                                list(active_run.all_messages())
                                if active_run is not None
                                else run_all_msgs_before_error
                            )
                            self._active_run = None
                            fb_result = self._try_fallback_switch(
                                err_kind=err_kind,
                                next_history=next_history,
                                next_prompt=next_prompt,
                                run_all_msgs_before_error=fallback_msgs,
                                completed_returns=completed_returns,
                            )
                            if fb_result is not None:
                                switch_ev, next_history, next_prompt = fb_result
                                fallback_retried_for_request = True
                                if self.emit_live_stages:
                                    yield LiveTextReset(
                                        reason="model_switch",
                                        request_index=request_index_ref[0],
                                    )
                                    yield LiveThinkingReset(
                                        reason="model_switch",
                                        request_index=request_index_ref[0],
                                    )
                                yield switch_ev
                                continue
                        self._save_partial_turn_history(
                            active_run=active_run,
                            fallback_msgs=run_all_msgs_before_error,
                            pre_turn_len=pre_turn_len,
                            pre_turn_history=pre_turn_history,
                            completed_returns=completed_returns,
                            cancel_message="Stopped: model error.",
                            redact_newest_tool_results=_is_request_rejection_error(
                                req_exc,
                                req_msg,
                                status_code=_code,
                                err_kind=err_kind,
                            ),
                        )
                        self._active_run = None
                        raise

                    cur_cumulative = run_usage.input_tokens or 0
                    cur_cumulative_cache = run_usage.cache_read_tokens or 0
                    if cur_cumulative > prev_cumulative_input:
                        self._last_request_input_tokens = (
                            cur_cumulative - prev_cumulative_input
                        )
                        self._last_request_cache_read_tokens = max(
                            0, cur_cumulative_cache - prev_cumulative_cache
                        )
                        self._last_request_model_spec = self.agent.model_spec
                        prev_cumulative_input = cur_cumulative
                        prev_cumulative_cache = cur_cumulative_cache

                    _sync_budget_usage()
                    for ev in self._drain_pending_events(
                        pending_compactions=pending_compactions,
                        pending_repeated_calls=pending_repeated_calls,
                        pending_budget_warnings=pending_budget_warnings,
                        pending_cache_events=pending_cache_events,
                    ):
                        yield ev
                    end_breach, end_notice = self.budget_tracker.check_after_request(
                        model_spec=self.agent.model_spec
                    )
                    if end_notice is not None:
                        inject_80_ref[0] = True
                        yield _budget_warning_from_notice(
                            end_notice, self.agent.model_spec
                        )
                    if end_breach is not None:
                        end_msgs = (
                            list(run.result.all_messages())
                            if run.result is not None
                            else list(run.all_messages())
                        )
                        raise _BudgetExceeded(end_breach, end_msgs)

                    if run.result is None:
                        self._turn_active = False
                        break

                    turn_messages = list(run.result.all_messages())
                    self._confirm_delivered_steers(
                        _count_model_responses(turn_messages)
                    )
                    self.agent.message_history = turn_messages
                    if self._last_request_input_tokens:
                        self._last_request_message_count = len(turn_messages)
                    final_reply_text = str(run.result.output)

                    # F152 implicit plan approval + M5/F60 verify-before-finishing hooks.
                    awaiting_partial_msgs = list(turn_messages)
                    post_outcome: dict[str, Any] = {}
                    async for post_ev in self._run_post_reply_hooks(
                        final_reply_text=final_reply_text,
                        turn_messages=turn_messages,
                        pre_turn_len=pre_turn_len,
                        implicit_plan_prompt_count_ref=implicit_plan_prompt_count_ref,
                        interaction_bridge=interaction_bridge,
                        verify_attempt_ref=verify_attempt_ref,
                        turn_start_snapshot=turn_start_snapshot,
                        mutated_in_turn=mutated_in_turn,
                        mutated_paths=mutated_paths,
                        pending_budget_warnings=pending_budget_warnings,
                        pending_cache_events=pending_cache_events,
                        repeat_tracker=repeat_tracker,
                        outcome_ref=post_outcome,
                    ):
                        yield post_ev
                    if post_outcome.get("verify_status") is not None:
                        final_verify_status = post_outcome["verify_status"]
                    if post_outcome.get("should_continue"):
                        if (
                            self.emit_live_stages
                            and final_reply_text
                            and final_reply_text.strip()
                        ):
                            yield AssistantNote(
                                text=final_reply_text.strip(),
                                request_index=request_index_ref[0],
                            )
                        next_history = post_outcome["next_history"]
                        next_prompt = None
                        if post_outcome.get("clear_reply"):
                            final_reply_text = None
                        continue
                    break

                if final_reply_text is not None:
                    _sync_budget_usage()
                    for ev in self._drain_pending_events(
                        pending_budget_warnings=pending_budget_warnings,
                        pending_cache_events=pending_cache_events,
                        include_compactions=False,
                    ):
                        yield ev
                    yield self._build_final_assistant_reply(
                        text=final_reply_text,
                        run_usage=run_usage,
                        duration_ms=_elapsed_ms(),
                        verify_status=final_verify_status,
                    )

            except (AwaitingHumanInput, SubagentQuestionRaised) as pause_exc:
                while not live_interaction_queue.empty():
                    yield live_interaction_queue.get_nowait()
                _sync_budget_usage()
                for ev in self._drain_pending_events(
                    pending_compactions=pending_compactions,
                    pending_repeated_calls=pending_repeated_calls,
                    pending_budget_warnings=pending_budget_warnings,
                    pending_cache_events=pending_cache_events,
                ):
                    yield ev
                yield self._finalize_interaction_pause(
                    pause_exc,
                    awaiting_partial_msgs=awaiting_partial_msgs,
                    pre_turn_history=pre_turn_history,
                    completed_returns=completed_returns,
                    run_usage=run_usage,
                    duration_ms=_elapsed_ms(),
                )

            except _BudgetExceeded as be:
                _sync_budget_usage()
                for ev in self._drain_pending_events(
                    pending_compactions=pending_compactions,
                    pending_repeated_calls=pending_repeated_calls,
                    pending_budget_warnings=pending_budget_warnings,
                    pending_cache_events=pending_cache_events,
                ):
                    yield ev
                yield self._finalize_budget_breach_error(
                    be,
                    completed_returns=completed_returns,
                    mutated_paths=mutated_paths,
                    turn_start_snapshot=turn_start_snapshot,
                    mutated_in_turn=mutated_in_turn,
                    duration_ms=_elapsed_ms(),
                    run_usage=run_usage,
                )

            except _DoomLoopDetected as dl:
                for ev in await self._finalize_doom_loop_events(
                    dl,
                    pending_compactions=pending_compactions,
                    pending_repeated_calls=pending_repeated_calls,
                    completed_returns=completed_returns,
                    run_usage=run_usage,
                    sync_budget_usage=_sync_budget_usage,
                    elapsed_ms=_elapsed_ms,
                ):
                    yield ev

            except Exception as exc:  # noqa: BLE001
                for ev in self._finalize_terminal_error_events(
                    exc,
                    recorded_provider_error_exc=recorded_provider_error_exc,
                    pending_compactions=pending_compactions,
                    pending_repeated_calls=pending_repeated_calls,
                    run_usage=run_usage,
                    sync_budget_usage=_sync_budget_usage,
                    elapsed_ms=_elapsed_ms,
                ):
                    yield ev
            finally:
                self._turn_active = False
                self._active_run = None
                self._live_turn_events = None
                if not self.is_subagent and self.budget_tracker.turn_active:
                    _sync_budget_usage()
                    self.budget_tracker.finish_turn()
                if self.agent.policy.provenance_tracker is not None:
                    self.agent.policy.provenance_tracker.clear_pending_writes()
                if own_keep_awake_lease is not None:
                    keep_awake_mgr.release(own_keep_awake_lease)
                _safe_reset_context_var(ACTIVE_KEEP_AWAKE_LEASE, keep_awake_ctx_token)
                _safe_reset_context_var(
                    ACTIVE_TOOL_OUTPUT_CALLBACK, subagent_output_ctx_token
                )
                _safe_reset_context_var(
                    ACTIVE_HUMAN_INPUT_BRIDGE, interaction_ctx_token
                )
                _safe_reset_context_var(ACTIVE_DECISION_CONTEXT, decision_ctx_token)
                self.agent._history_processor = None
                self.live_messages = None

    async def run_verify_now(self) -> AsyncIterator[HarnessEvent]:
        """Run the configured verify command immediately (for `/verify now` & Web UI button)."""
        async with self._lock:
            if self.agent.workspace_root is None or getattr(
                self.agent, "no_workspace", False
            ):
                yield VerifyFinished(
                    command="",
                    status="skipped_no_changes",
                    exit_code=None,
                    duration_ms=0,
                    output_preview=(
                        "No project folder is attached to this chat yet. "
                        "Choose a folder first to run checks."
                    ),
                    attempt=0,
                )
                return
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
            with get_keep_awake_manager().hold("verify", reuse_parent=True):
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
                approved_plan_override=self.agent.approved_plan or None,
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
                approved_plan_override=self.agent.approved_plan or None,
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
        self._last_request_cache_read_tokens = 0
        self._last_request_estimated_input = 0
        self.budget_tracker.invalidate_prompt_cache(self.agent.model_spec)
        if stages:
            self.cache_tracker.mark_compacted()
        return before, after

    def reset(self) -> None:
        """Reset conversation history."""
        self._last_request_input_tokens = 0
        self._last_request_cache_read_tokens = 0
        self._last_request_estimated_input = 0
        self._last_request_model_spec = ""
        self._last_request_message_count = 0
        self._ollama_ctx_warned_models.clear()
        self.budget_tracker.invalidate_prompt_cache()
        self.cache_tracker.reset()
        self.last_compaction_report = None
        self.todos = []
        self._todo_cleared_pending = False
        self._todo_carryover_pending = False
        self._pending_plan_mode_note = ""
        self.agent.reset()
