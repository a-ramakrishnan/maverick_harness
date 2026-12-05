from collections.abc import Callable
from typing import Any

from pydantic_ai import Agent, UsageLimitExceeded, UsageLimits
from pydantic_ai.messages import ModelMessage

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
        system_prompt: str | None = None,
    ) -> None:
        self.model_spec = model_spec
        self.max_steps = max_steps
        self.policy = policy or PermissionPolicy(auto_approve=False)
        self.message_history: list[ModelMessage] = []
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
            tools
            if tools is not None
            else get_tools(
                read_only=read_only,
                sandbox=self.sandbox,
                container_mode=self.policy.container_mode,
            )
        )
        for tool_fn in tool_list:
            gated = wrap_tool_with_permission(tool_fn, self.policy, approver)
            self._agent.tool_plain(gated)

    def run_turn(self, user_prompt: str) -> str:
        """Run one user turn (may execute multiple LLM <-> tool steps internally)."""
        limits = UsageLimits(request_limit=self.max_steps)
        try:
            result = self._agent.run_sync(
                user_prompt,
                message_history=self.message_history,
                usage_limits=limits,
            )
        except UsageLimitExceeded:
            return f"[Stopped: reached max step limit ({self.max_steps})]"

        self.message_history = result.all_messages()
        return result.output

    def reset(self) -> None:
        """Clear conversation history to start a fresh session."""
        self.message_history = []

    def close(self) -> None:
        """Release any sandbox resources (e.g. Docker container)."""
        self.sandbox.close()
