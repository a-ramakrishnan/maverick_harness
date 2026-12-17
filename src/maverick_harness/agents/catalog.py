from pydantic import BaseModel


class AgentSpec(BaseModel):
    """Declarative configuration for a primary agent or isolated subagent."""

    name: str
    description: str
    role_instructions: str
    read_only: bool = True
    max_steps: int = 15
    can_delegate: bool = False
    model_override: str | None = None


BUILTIN_AGENTS: dict[str, AgentSpec] = {
    "build": AgentSpec(
        name="build",
        description="Full-access coding agent that explores, edits files, runs tests, and delegates research.",
        role_instructions=(
            "You are the primary Build agent. For large or unfamiliar repositories, delegate "
            "broad codebase exploration to the `explore` subagent so your main context stays clean. "
            "For multi-step tasks (3 or more steps), use `todo_write` to track your plan, keep at "
            "most one item `in_progress` at a time, and mark items `completed` as you finish them."
        ),
        read_only=False,
        max_steps=50,
        can_delegate=True,
    ),
    "plan": AgentSpec(
        name="plan",
        description="Read-only software architect that inspects code and produces step-by-step implementation plans.",
        role_instructions=(
            "You are the Plan agent (read-only). Inspect relevant files thoroughly and return a "
            "concrete, ordered implementation plan citing exact file paths, symbols, and risks. "
            "Do not attempt to edit files or run shell commands. "
            "For multi-step plans (3 or more steps), record the steps with `todo_write` and keep "
            "at most one item `in_progress` at a time."
        ),
        read_only=True,
        max_steps=20,
        can_delegate=False,
    ),
    "explore": AgentSpec(
        name="explore",
        description="Fast read-only codebase researcher that maps files, symbols, and root causes in an isolated context.",
        role_instructions=(
            "You are the Explore subagent (read-only). Use glob_files, grep_search, and read_file "
            "to answer the delegated research question quickly and accurately. Return a concise, "
            "structured summary with exact file paths and line numbers—never dump raw full files."
        ),
        read_only=True,
        max_steps=15,
        can_delegate=False,
    ),
    "reviewer": AgentSpec(
        name="reviewer",
        description="Read-only code reviewer that checks diffs and files for bugs, edge cases, and regressions.",
        role_instructions=(
            "You are the Code Reviewer subagent (read-only). Inspect the target files carefully "
            "for correctness bugs, missing edge cases, security issues, and test gaps. Report "
            "findings ordered by severity with exact file paths and line numbers."
        ),
        read_only=True,
        max_steps=15,
        can_delegate=False,
    ),
}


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
