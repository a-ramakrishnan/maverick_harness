import asyncio
import hashlib
import time
from collections.abc import AsyncIterator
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
    TextPart,
    TextPartDelta,
    ToolCallPart,
    ToolReturnPart,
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
    format_trace_summary,
    maybe_compact_with_report,
    shorten_tool_outputs,
)
from maverick_harness.context.transcript import TextItem
from maverick_harness.harness.events import (
    AssistantReply,
    AssistantTextDelta,
    ContextCompacted,
    HarnessEvent,
    PermissionDecision,
    RulePinned,
    RunError,
    ToolCallFinished,
    ToolCallStarted,
    TurnStarted,
)
from maverick_harness.permissions.gate import ACTIVE_DECISION_CONTEXT
from maverick_harness.tools.web import parse_web_fetch_trace_summary

MAX_IDENTICAL_TOOL_CALLS = 3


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


class HarnessRunner:
    """Headless orchestrator that streams typed HarnessEvents for each turn."""

    def __init__(
        self,
        agent: CodingAgent,
        max_context_tokens: int | None = None,
        context_window: int | None = None,
        compaction_target_tokens: int | None = None,
        stream_text: bool = False,
    ) -> None:
        self._agent = agent
        self._lock = asyncio.Lock()
        self.stream_text = stream_text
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

    @property
    def agent(self) -> CodingAgent:
        return self._agent

    @agent.setter
    def agent(self, new_agent: CodingAgent) -> None:
        self._agent = new_agent
        self._last_request_input_tokens = 0
        self._last_request_model_spec = ""
        self._last_request_message_count = 0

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
            recent_calls: list[tuple[str, str]] = []
            pending_compactions: list[ContextCompacted] = []
            self.agent.subagent_usage[:] = [0, 0, 0, 0]
            self.agent.summarizer_usage[:] = [0, 0, 0, 0]
            self.agent.subagent_compactions.clear()
            self.agent.pending_decisions.clear()
            self.agent.subagent_decisions.clear()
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

            if self._last_request_model_spec != self.agent.model_spec:
                self._last_request_input_tokens = 0
                self._last_request_message_count = 0
                self._last_request_model_spec = self.agent.model_spec

            yield TurnStarted(
                prompt=user_prompt,
                agent_name=self.agent.agent_name,
                model_spec=self.agent.model_spec,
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

            def _mid_turn_processor(
                messages: list[ModelMessage],
            ) -> list[ModelMessage]:
                nonlocal prev_cumulative_input
                self.live_messages = list(messages)
                cur_cumulative = run_usage.input_tokens or 0
                if cur_cumulative > prev_cumulative_input:
                    self._last_request_input_tokens = (
                        cur_cumulative - prev_cumulative_input
                    )
                    self._last_request_model_spec = self.agent.model_spec
                    self._last_request_message_count = len(messages)
                    prev_cumulative_input = cur_cumulative

                processed, ev = self._compact_history(messages)
                if ev is not None:
                    pending_compactions.append(ev)
                return processed

            self.agent._history_processor = _mid_turn_processor
            decision_ctx_token = ACTIVE_DECISION_CONTEXT.set(
                (self.agent.record_decision, self.agent.agent_name)
            )
            try:
                async with self.agent._agent.iter(
                    user_prompt,
                    message_history=self.agent.message_history,
                    usage_limits=limits,
                    usage=run_usage,
                ) as run:
                    emitted_text = False
                    try:
                        async for node in run:
                            while pending_compactions:
                                yield pending_compactions.pop(0)
                            while self.agent.subagent_compactions:
                                yield self.agent.subagent_compactions.pop(0)
                            for dec in _drain_decisions():
                                yield dec
                            if Agent.is_call_tools_node(node):
                                async with node.stream(run.ctx) as stream:
                                    async for event in stream:
                                        if isinstance(event, FunctionToolCallEvent):
                                            sig = (
                                                event.part.tool_name,
                                                event.part.args_as_json_str(),
                                            )
                                            recent_calls.append(sig)
                                            if (
                                                len(recent_calls)
                                                >= MAX_IDENTICAL_TOOL_CALLS
                                                and len(
                                                    set(
                                                        recent_calls[
                                                            -MAX_IDENTICAL_TOOL_CALLS:
                                                        ]
                                                    )
                                                )
                                                == 1
                                            ):
                                                in_t, out_t, cache_t, reqs = (
                                                    self._total_usage(run_usage)
                                                )
                                                yield RunError(
                                                    message=(
                                                        f"Doom-loop detected: '{sig[0]}' was called "
                                                        f"{MAX_IDENTICAL_TOOL_CALLS} times in a row with "
                                                        "identical arguments."
                                                    ),
                                                    input_tokens=in_t,
                                                    output_tokens=out_t,
                                                    cache_read_tokens=cache_t,
                                                    requests=reqs,
                                                )
                                                return

                                            self.live_messages = list(
                                                run.all_messages()
                                            )
                                            yield ToolCallStarted(
                                                tool_name=sig[0],
                                                args=sig[1],
                                                tool_call_id=getattr(
                                                    event.part, "tool_call_id", ""
                                                )
                                                or "",
                                            )
                                        elif isinstance(event, FunctionToolResultEvent):
                                            for dec in _drain_decisions():
                                                yield dec
                                            if isinstance(event.part, ToolReturnPart):
                                                completed_returns[
                                                    event.part.tool_call_id
                                                ] = event.part
                                            content = str(event.part.content)
                                            web_meta: dict[str, Any] | None = None
                                            if event.part.tool_name == "web_fetch":
                                                parsed_web = (
                                                    parse_web_fetch_trace_summary(
                                                        content
                                                    )
                                                )
                                                if parsed_web is not None:
                                                    preview, web_meta = parsed_web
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
                                                tool_call_id=getattr(
                                                    event.part, "tool_call_id", ""
                                                )
                                                or "",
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
                                            )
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
                                    if name == p.tool_name and kw == p.args_as_dict():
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
                            isinstance(m, ModelResponse) for m in partial[pre_turn_len:]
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
                if run.result is not None:
                    self.agent.message_history = run.result.all_messages()
                    if self._last_request_input_tokens:
                        self._last_request_message_count = len(
                            self.agent.message_history
                        )
                    in_t, out_t, cache_t, reqs = self._total_usage(run_usage)
                    yield AssistantReply(
                        text=str(run.result.output),
                        model_spec=self.agent.model_spec,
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
                ACTIVE_DECISION_CONTEXT.reset(decision_ctx_token)
                self.agent._history_processor = None
                self.live_messages = None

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
        for keep in (DEFAULT_KEEP_RECENT, 4, 2):
            candidate = compact_messages(
                current,
                keep_recent=keep,
                git_changed_files=_lazy_git,
                summarizer=None,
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
        self.agent.reset()
