from collections.abc import Callable

from maverick_harness.context.output_store import OutputStore
from maverick_harness.context.skills import load_skill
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
) -> list[Callable]:
    """Return the tool functions to expose to an agent."""
    ro_file_tools, rw_file_tools = make_file_tools(
        allow_outside_workspace=container_mode
    )
    read_only_tools: list[Callable] = [*ro_file_tools, load_skill]
    if store is not None:
        read_only_tools.append(make_recall_tool(store))

    if read_only:
        return read_only_tools

    backend = sandbox or LocalSandbox(allow_outside_workspace=container_mode)
    return [
        *read_only_tools,
        *rw_file_tools,
        make_bash_tool(backend),
    ]
