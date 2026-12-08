import asyncio
from collections.abc import AsyncIterator

from pydantic_ai import (
    Agent,
    FunctionToolCallEvent,
    FunctionToolResultEvent,
    UsageLimitExceeded,
    UsageLimits,
)
from pydantic_ai.usage import RunUsage

from maverick_harness.agent.loop import CodingAgent
from maverick_harness.context.compaction import (
    DEFAULT_MAX_TOKENS,
    compact_messages,
    estimate_tokens,
    maybe_compact,
)
from maverick_harness.harness.events import (
    AssistantReply,
    ContextCompacted,
    HarnessEvent,
    RunError,
    ToolCallFinished,
    ToolCallStarted,
    TurnStarted,
)

MAX_IDENTICAL_TOOL_CALLS = 3


class HarnessRunner:
    """Headless orchestrator that streams typed HarnessEvents for each turn."""

    def __init__(
        self,
        agent: CodingAgent,
        max_context_tokens: int = DEFAULT_MAX_TOKENS,
    ) -> None:
        self.agent = agent
        self._lock = asyncio.Lock()
        self.max_context_tokens = max_context_tokens

    def _total_usage(self, run_usage: RunUsage) -> tuple[int, int, int, int]:
        sub_in, sub_out, sub_cache, sub_req = self.agent.subagent_usage
        return (
            (run_usage.input_tokens or 0) + sub_in,
            (run_usage.output_tokens or 0) + sub_out,
            (run_usage.cache_read_tokens or 0) + sub_cache,
            (run_usage.requests or 0) + sub_req,
        )

    async def run_turn(self, user_prompt: str) -> AsyncIterator[HarnessEvent]:
        """Run one user turn and yield live tool & reply events."""
        async with self._lock:
            limits = UsageLimits(request_limit=self.agent.max_steps)
            run_usage = RunUsage()
            recent_calls: list[tuple[str, str]] = []
            self.agent.subagent_usage[:] = [0, 0, 0, 0]

            yield TurnStarted(
                prompt=user_prompt,
                agent_name=self.agent.agent_name,
                model_spec=self.agent.model_spec,
            )

            try:
                async with self.agent._agent.iter(
                    user_prompt,
                    message_history=self.agent.message_history,
                    usage_limits=limits,
                    usage=run_usage,
                ) as run:
                    async for node in run:
                        if Agent.is_model_request_node(node):
                            history = run.ctx.state.message_history
                            tokens_before = estimate_tokens(history)
                            compacted, did_compact = maybe_compact(
                                history, max_tokens=self.max_context_tokens
                            )
                            if did_compact:
                                before_count = len(history)
                                run.ctx.state.message_history = compacted
                                yield ContextCompacted(
                                    before_messages=before_count,
                                    after_messages=len(compacted),
                                    tokens_before=tokens_before,
                                    tokens_after=estimate_tokens(compacted),
                                )
                        elif Agent.is_call_tools_node(node):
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

                                        yield ToolCallStarted(
                                            tool_name=sig[0],
                                            args=sig[1],
                                        )
                                    elif isinstance(event, FunctionToolResultEvent):
                                        content = str(event.part.content)
                                        preview = (
                                            content[:200] + "..."
                                            if len(content) > 200
                                            else content
                                        )
                                        in_t, out_t, cache_t, reqs = self._total_usage(
                                            run_usage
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
                                            input_tokens=in_t,
                                            output_tokens=out_t,
                                            cache_read_tokens=cache_t,
                                            requests=reqs,
                                        )

                if run.result is not None:
                    self.agent.message_history = run.result.all_messages()
                    in_t, out_t, cache_t, reqs = self._total_usage(run_usage)
                    yield AssistantReply(
                        text=str(run.result.output),
                        model_spec=self.agent.model_spec,
                        input_tokens=in_t,
                        output_tokens=out_t,
                        cache_read_tokens=cache_t,
                        requests=reqs,
                    )

            except UsageLimitExceeded:
                in_t, out_t, cache_t, reqs = self._total_usage(run_usage)
                yield RunError(
                    message=f"Reached max step limit ({self.agent.max_steps}).",
                    input_tokens=in_t,
                    output_tokens=out_t,
                    cache_read_tokens=cache_t,
                    requests=reqs,
                )
            except Exception as e:  # noqa: BLE001
                in_t, out_t, cache_t, reqs = self._total_usage(run_usage)
                yield RunError(
                    message=str(e),
                    input_tokens=in_t,
                    output_tokens=out_t,
                    cache_read_tokens=cache_t,
                    requests=reqs,
                )

    def compact_now(self) -> tuple[int, int]:
        """Manually compact stored conversation history. Returns (before_tokens, after_tokens)."""
        before = estimate_tokens(self.agent.message_history)
        self.agent.message_history = compact_messages(self.agent.message_history)
        after = estimate_tokens(self.agent.message_history)
        return before, after

    def reset(self) -> None:
        """Reset conversation history."""
        self.agent.reset()
