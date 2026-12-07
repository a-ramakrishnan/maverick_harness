from collections.abc import Callable
from typing import Any

from pydantic_ai import Agent, UsageLimitExceeded, UsageLimits
from pydantic_ai.messages import ModelMessage
from pydantic_ai.usage import RunUsage

from maverick_harness.agent.factory import DEFAULT_MODEL, create_model
from maverick_harness.agent.prompts import build_system_prompt
from maverick_harness.permissions.gate import Approver, wrap_tool_with_permission
from maverick_harness.permissions.policy import PermissionPolicy
from maverick_harness.sandbox.base import SandboxBackend
from maverick_harness.sandbox.local import LocalSandbox
from maverick_harness.tools.registry import get_tools


class CodingAgent:
    """Core ReAct loop wrapping a Pydantic AI Agent with coding tools & history."""

    def __init__(
        self,
        model_spec: str = DEFAULT_MODEL,
        *,
        read_only: bool = False,
        max_steps: int = 25,
        policy: PermissionPolicy | None = None,
        approver: Approver | None = None,
        sandbox: SandboxBackend | None = None,
        autonomous: bool = False,
        tools: list[Callable[..., Any]] | None = None,
        extra_tools: list[Callable[..., Any]] | None = None,
        system_prompt: str | None = None,
        agent_name: str | None = None,
    ) -> None:
        self.agent_name = (
            agent_name
            if agent_name is not None
            else ("explore" if read_only else "build")
        )
        self.model_spec = model_spec
        self.max_steps = max_steps
        self.policy = policy or PermissionPolicy(auto_approve=False)
        self.message_history: list[ModelMessage] = []
        self.last_usage: tuple[int, int, int, int] = (0, 0, 0, 0)
        self.subagent_usage: list[int] = [0, 0, 0, 0]
        self.sandbox: SandboxBackend = sandbox or LocalSandbox()

        instructions = (
            system_prompt
            if system_prompt is not None
            else build_system_prompt(read_only=read_only, autonomous=autonomous)
        )
        self._agent = Agent(
            model=create_model(model_spec),
            instructions=instructions,
        )

        tool_list = (
            list(tools)
            if tools is not None
            else get_tools(
                read_only=read_only,
                sandbox=self.sandbox,
                container_mode=self.policy.container_mode,
            )
        )
        if extra_tools:
            tool_list.extend(extra_tools)
        for tool_fn in tool_list:
            gated = wrap_tool_with_permission(tool_fn, self.policy, approver)
            self._agent.tool_plain(gated)

    def run_turn(self, user_prompt: str) -> str:
        """Run one user turn (may execute multiple LLM <-> tool steps internally)."""
        limits = UsageLimits(request_limit=self.max_steps)
        run_usage = RunUsage()
        try:
            result = self._agent.run_sync(
                user_prompt,
                message_history=self.message_history,
                usage_limits=limits,
                usage=run_usage,
            )
            self.message_history = result.all_messages()
            return str(result.output)
        except UsageLimitExceeded:
            return f"[Stopped: reached max step limit ({self.max_steps})]"
        finally:
            self.last_usage = (
                run_usage.input_tokens or 0,
                run_usage.output_tokens or 0,
                run_usage.cache_read_tokens or 0,
                run_usage.requests or 0,
            )

    async def run_turn_async(self, user_prompt: str) -> str:
        """Async version of run_turn (safe to await from inside async tools / event loops)."""
        limits = UsageLimits(request_limit=self.max_steps)
        run_usage = RunUsage()
        try:
            result = await self._agent.run(
                user_prompt,
                message_history=self.message_history,
                usage_limits=limits,
                usage=run_usage,
            )
            self.message_history = result.all_messages()
            return str(result.output)
        except UsageLimitExceeded:
            return f"[Stopped: reached max step limit ({self.max_steps})]"
        finally:
            self.last_usage = (
                run_usage.input_tokens or 0,
                run_usage.output_tokens or 0,
                run_usage.cache_read_tokens or 0,
                run_usage.requests or 0,
            )

    def reset(self) -> None:
        """Clear conversation history to start a fresh session."""
        self.message_history = []

    def close(self) -> None:
        """Release any sandbox resources (e.g. Docker container)."""
        self.sandbox.close()
