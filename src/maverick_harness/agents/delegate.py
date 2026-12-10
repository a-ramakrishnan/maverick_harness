from collections.abc import Awaitable, Callable
from typing import Any

from maverick_harness.agent.factory import DEFAULT_MODEL
from maverick_harness.agent.loop import CodingAgent
from maverick_harness.agent.prompts import build_system_prompt
from maverick_harness.agents.catalog import (
    AgentSpec,
    format_subagent_catalog,
    get_agent_spec,
)
from maverick_harness.permissions.gate import Approver
from maverick_harness.permissions.policy import PermissionPolicy
from maverick_harness.sandbox.base import SandboxBackend

MAX_DELEGATE_OUTPUT_CHARS = 6_000


def make_delegate_tool(
    *,
    default_model: str | Callable[[], str] = DEFAULT_MODEL,
    catalog: dict[str, AgentSpec] | None = None,
    sandbox: SandboxBackend | None = None,
    container_mode: bool = False,
    allow_mutating_subagents: bool = False,
    on_usage: Callable[[int, int, int, int], None] | None = None,
) -> Callable[[str, str], Awaitable[str]]:
    """Create an async `delegate_task(agent_name, task)` tool bound to a catalog & runtime config."""

    async def delegate_task(agent_name: str, task: str) -> str:
        """Delegate a focused subtask to a specialized subagent in an isolated context window.

        Use `explore` for broad codebase searches, `plan` for architecture/implementation plans,
        and `reviewer` for reviewing code changes.

        Args:
            agent_name: Name of the subagent from the Available subagents catalog.
            task: Clear, self-contained task description and what to return.
        """
        try:
            spec = get_agent_spec(agent_name, catalog=catalog)
        except ValueError as e:
            return f"Error: {e}"

        if spec.can_delegate:
            return (
                f"Error: cannot delegate to '{agent_name}' "
                "(subagent recursion is disabled)."
            )

        if not spec.read_only and not allow_mutating_subagents:
            return (
                f"Error: cannot delegate to mutating agent '{agent_name}' "
                "without explicit allow_mutating_subagents=True."
            )

        resolved_default = default_model() if callable(default_model) else default_model
        base_prompt = build_system_prompt(read_only=spec.read_only, autonomous=True)
        sub_prompt = f"{base_prompt}\nRole instructions ({spec.name}):\n{spec.role_instructions}\n"

        sub_policy = PermissionPolicy(
            auto_approve=not spec.read_only and allow_mutating_subagents,
            container_mode=container_mode,
        )
        subagent = CodingAgent(
            model_spec=spec.model_override or resolved_default,
            read_only=spec.read_only,
            max_steps=spec.max_steps,
            policy=sub_policy,
            approver=None,
            sandbox=sandbox,
            autonomous=True,
            system_prompt=sub_prompt,
            agent_name=spec.name,
        )
        try:
            output = await subagent.run_turn_async(task)
        except Exception as e:  # noqa: BLE001
            return f"Error: subagent '{agent_name}' failed: {e}"
        finally:
            if on_usage is not None:
                on_usage(*subagent.last_usage)
            if sandbox is None:
                subagent.close()

        if len(output) > MAX_DELEGATE_OUTPUT_CHARS:
            return (
                output[:MAX_DELEGATE_OUTPUT_CHARS] + "\n... [subagent output truncated]"
            )
        return output

    return delegate_task


def build_agent_from_spec(
    agent_name: str = "build",
    *,
    model_spec: str = DEFAULT_MODEL,
    read_only_override: bool = False,
    max_steps_override: int | None = None,
    policy: PermissionPolicy | None = None,
    approver: Approver | None = None,
    sandbox: SandboxBackend | None = None,
    autonomous: bool = False,
    catalog: dict[str, AgentSpec] | None = None,
    context_window: int | None = None,
    max_context_tokens: int | None = None,
    compaction_target_tokens: int | None = None,
) -> CodingAgent:
    """Build a CodingAgent configured from an AgentSpec (with delegate_task if allowed)."""
    spec = get_agent_spec(agent_name, catalog=catalog)
    effective_read_only = read_only_override or spec.read_only
    effective_max_steps = (
        max_steps_override if max_steps_override is not None else spec.max_steps
    )
    effective_model = spec.model_override or model_spec
    effective_policy = policy or PermissionPolicy(auto_approve=False)

    base_prompt = build_system_prompt(
        read_only=effective_read_only, autonomous=autonomous
    )
    prompt_parts = [
        base_prompt,
        f"Role instructions ({spec.name}):\n{spec.role_instructions}",
    ]

    sub_usage = [0, 0, 0, 0]
    parent_ref: list[CodingAgent] = []

    def _record_sub_usage(in_tok: int, out_tok: int, cache_tok: int, reqs: int) -> None:
        sub_usage[0] += in_tok
        sub_usage[1] += out_tok
        sub_usage[2] += cache_tok
        sub_usage[3] += reqs

    def _current_parent_model() -> str:
        return parent_ref[0].model_spec if parent_ref else effective_model

    extra_tools: list[Callable[..., Any]] = []
    if spec.can_delegate and not effective_read_only:
        sub_catalog = format_subagent_catalog(catalog=catalog, exclude={spec.name})
        if sub_catalog:
            prompt_parts.append(sub_catalog)
        extra_tools.append(
            make_delegate_tool(
                default_model=_current_parent_model,
                catalog=catalog,
                sandbox=sandbox,
                container_mode=effective_policy.container_mode,
                on_usage=_record_sub_usage,
            )
        )

    agent = CodingAgent(
        model_spec=effective_model,
        read_only=effective_read_only,
        max_steps=effective_max_steps,
        policy=effective_policy,
        approver=approver,
        sandbox=sandbox,
        autonomous=autonomous,
        extra_tools=extra_tools,
        system_prompt="\n\n".join(prompt_parts) + "\n",
        agent_name=spec.name,
        context_window=context_window,
        max_context_tokens=max_context_tokens,
        compaction_target_tokens=compaction_target_tokens,
    )
    parent_ref.append(agent)
    agent.subagent_usage = sub_usage
    return agent
