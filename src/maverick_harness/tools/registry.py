from collections.abc import Callable
from pathlib import Path

from maverick_harness.context.output_store import OutputStore
from maverick_harness.context.skills import make_load_skill_tool
from maverick_harness.sandbox.base import SandboxBackend
from maverick_harness.sandbox.local import LocalSandbox
from maverick_harness.tools.files import make_file_tools
from maverick_harness.tools.recall import make_recall_tool
from maverick_harness.tools.shell import make_bash_tool


def get_tools(
    *,
    read_only: bool = False,
    sandbox: SandboxBackend | None = None,
    container_mode: bool = False,
    store: OutputStore | None = None,
    workspace_root: Path | None = None,
) -> list[Callable]:
    """Return the tool functions to expose to an agent."""
    effective_root: Path | None = (
        workspace_root.resolve()
        if workspace_root is not None
        else getattr(sandbox, "workspace_root", None)
    )
    ro_file_tools, rw_file_tools = make_file_tools(
        allow_outside_workspace=container_mode,
        workspace_root=effective_root,
    )
    read_only_tools: list[Callable] = [
        *ro_file_tools,
        make_load_skill_tool(effective_root),
    ]
    if store is not None:
        read_only_tools.append(make_recall_tool(store))

    if read_only:
        return read_only_tools

    backend = sandbox or LocalSandbox(
        workspace_root=effective_root,
        allow_outside_workspace=container_mode,
    )
    return [
        *read_only_tools,
        *rw_file_tools,
        make_bash_tool(backend),
    ]
