from pydantic import BaseModel

from maverick_harness.agents.workers import (
    WorkerSource,
    load_builtin_workers,
)
from maverick_harness.permissions.evaluators import PermissionMode


class AgentSpec(BaseModel):
    """Declarative configuration for a primary agent or isolated subagent."""

    name: str
    description: str
    role_instructions: str
    read_only: bool = True
    max_steps: int = 15
    can_delegate: bool = False
    model_override: str | None = None
    model_candidates: tuple[str, ...] = ()
    tools: tuple[str, ...] | None = None
    permission_mode: PermissionMode | None = None
    source: WorkerSource = "builtin"
    source_path: str | None = None


BUILTIN_AGENTS: dict[str, AgentSpec] = load_builtin_workers()


def get_agent_spec(
    name: str,
    *,
    catalog: dict[str, AgentSpec] | None = None,
) -> AgentSpec:
    """Look up an AgentSpec by name from the given catalog (or BUILTIN_AGENTS)."""
    registry = catalog if catalog is not None else BUILTIN_AGENTS
    spec = registry.get(name)
    if spec is None:
        available = ", ".join(sorted(registry))
        raise ValueError(f"Unknown agent '{name}'. Available agents: {available}")
    return spec


def format_subagent_catalog(
    *,
    catalog: dict[str, AgentSpec] | None = None,
    exclude: set[str] | None = None,
) -> str:
    """Format a compact catalog of delegatable subagents for the parent's system prompt."""
    registry = catalog if catalog is not None else BUILTIN_AGENTS
    excluded = exclude or set()
    entries = [
        f"- `{spec.name}` ({'read-only' if spec.read_only else 'full'}): {spec.description}"
        for spec in registry.values()
        if spec.name not in excluded
    ]
    if not entries:
        return ""
    return (
        "Available subagents (call `delegate_task(agent_name, task)` to run focused work "
        "in a clean, isolated context window):\n" + "\n".join(entries)
    )
