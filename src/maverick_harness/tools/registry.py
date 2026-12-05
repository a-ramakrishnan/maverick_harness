from collections.abc import Callable

from maverick_harness.context.skills import load_skill
from maverick_harness.sandbox.base import SandboxBackend
from maverick_harness.sandbox.local import LocalSandbox
from maverick_harness.tools.files import (
    edit_file,
    glob_files,
    grep_search,
    read_file,
    write_file,
)
from maverick_harness.tools.shell import make_bash_tool

READ_ONLY_TOOLS: list[Callable] = [
    read_file,
    glob_files,
    grep_search,
    load_skill,
]

def get_tools(
    *,
    read_only: bool = False,
    sandbox: SandboxBackend | None = None,
) -> list[Callable]:
    """Return the tool functions to expose to an agent."""
    if read_only:
        return list(READ_ONLY_TOOLS)

    backend = sandbox or LocalSandbox()
    return [
        *READ_ONLY_TOOLS,
        write_file,
        edit_file,
        make_bash_tool(backend),
    ]
