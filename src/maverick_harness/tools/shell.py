from collections.abc import Callable
from pathlib import Path

from maverick_harness.sandbox.base import SandboxBackend
from maverick_harness.sandbox.local import LocalSandbox

HEAD_CHARS = 4_000
TAIL_CHARS = 11_000
MAX_OUTPUT_CHARS = HEAD_CHARS + TAIL_CHARS
MIN_TIMEOUT_SECONDS = 1
MAX_TIMEOUT_SECONDS = 120


def _truncate_head_tail(text: str) -> str:
    """Keep the beginning and end of long command output so tracebacks aren't lost."""
    if len(text) <= MAX_OUTPUT_CHARS:
        return text
    omitted = len(text) - MAX_OUTPUT_CHARS
    return (
        text[:HEAD_CHARS]
        + f"\n\n... [{omitted:,} chars omitted from middle] ...\n\n"
        + text[-TAIL_CHARS:]
    )


def _resolve_workdir(workdir: str) -> Path | str:

    root = Path.cwd().resolve()
    target = (root / workdir).resolve()
    if not target.is_relative_to(root):
        return f"Error: workdir '{workdir}' escapes workspace root."
    if not target.exists() or not target.is_dir():
        return f"Error: workdir does not exist or is not a directory: '{workdir}'."
    return target


def make_bash_tool(sandbox: SandboxBackend) -> Callable[..., str]:
    """Create a `run_bash` tool bound to the given SandboxBackend."""

    def run_bash(
        command: str,
        workdir: str = ".",
        timeout_seconds: int = 30,
    ) -> str:
        """Execute a shell command inside the workspace and return its exit code and output.

        Args:
            command: Shell command to run (e.g. 'pytest', 'git status', 'ruff check .').
            workdir: Working directory relative to workspace root (default: '.').
            timeout_seconds: Timeout in seconds, clamped between 1 and 120 (default: 30).
        """
        clamped = max(MIN_TIMEOUT_SECONDS, min(timeout_seconds, MAX_TIMEOUT_SECONDS))
        res = sandbox.run(command=command, workdir=workdir, timeout_seconds=clamped)

        parts = [f"exit_code: {res.exit_code}"]
        if res.stdout:
            parts.append(f"--- stdout ---\n{res.stdout}")
        if res.stderr:
            parts.append(f"--- stderr ---\n{res.stderr}")
        return _truncate_head_tail("\n".join(parts))

    return run_bash


# Default local bash tool for direct imports/tests
run_bash = make_bash_tool(LocalSandbox())
