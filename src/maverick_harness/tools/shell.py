import inspect
import uuid
from collections.abc import Callable

from maverick_harness.context.output_store import OutputStore
from maverick_harness.permissions.gate import (
    ACTIVE_TOOL_CALL_ID,
    ACTIVE_TOOL_OUTPUT_CALLBACK,
)
from maverick_harness.sandbox.base import OutputStreamKind, SandboxBackend
from maverick_harness.sandbox.local import LocalSandbox

HEAD_CHARS = 4_000
TAIL_CHARS = 11_000
MAX_OUTPUT_CHARS = HEAD_CHARS + TAIL_CHARS
MIN_TIMEOUT_SECONDS = 1
MAX_TIMEOUT_SECONDS = 120


def _sandbox_accepts_on_output(sandbox: SandboxBackend) -> bool:
    """Return True if ``sandbox.run`` accepts the optional ``on_output`` keyword arg."""
    try:
        params = inspect.signature(sandbox.run).parameters
    except (TypeError, ValueError):
        return False
    return "on_output" in params or any(
        p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
    )


def _truncate_head_tail(
    text: str,
    *,
    store: OutputStore | None = None,
    call_id: str | None = None,
) -> str:
    """Keep the beginning and end of long command output; store full output for recall."""
    if len(text) <= MAX_OUTPUT_CHARS:
        return text
    omitted = len(text) - MAX_OUTPUT_CHARS
    total_lines = len(text.splitlines())
    if store is not None:
        ref_id = (call_id or "").strip() or f"bash_{uuid.uuid4().hex[:10]}"
        store.put(ref_id, text)
        if ref_id in store:
            store.mark_pre_saved(ref_id)
            stored_lines = store.line_count(ref_id) or total_lines
            return (
                text[:HEAD_CHARS]
                + f"\n\n... [{omitted:,} chars omitted from middle ({stored_lines:,} total lines); "
                f"full output stored as '{ref_id}'; use "
                f"recall_output('{ref_id}', start_line=1, end_line=200) to read any range] ...\n\n"
                + text[-TAIL_CHARS:]
            )
    return (
        text[:HEAD_CHARS]
        + f"\n\n... [{omitted:,} chars omitted from middle] ...\n\n"
        + text[-TAIL_CHARS:]
    )


def make_bash_tool(
    sandbox: SandboxBackend,
    *,
    store: OutputStore | None = None,
) -> Callable[..., str]:
    """Create a `run_bash` tool bound to the given SandboxBackend (and optional OutputStore)."""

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
        active_id = ACTIVE_TOOL_CALL_ID.get() or None
        output_cb = ACTIVE_TOOL_OUTPUT_CALLBACK.get()
        if output_cb is not None and active_id and _sandbox_accepts_on_output(sandbox):
            bound_id = active_id

            def _emit_chunk(stream: OutputStreamKind, chunk: str) -> None:
                output_cb(bound_id, stream, chunk)

            res = sandbox.run(
                command=command,
                workdir=workdir,
                timeout_seconds=clamped,
                on_output=_emit_chunk,
            )
        else:
            res = sandbox.run(command=command, workdir=workdir, timeout_seconds=clamped)

        parts = [f"exit_code: {res.exit_code}"]
        if res.stdout:
            parts.append(f"--- stdout ---\n{res.stdout}")
        if res.stderr:
            parts.append(f"--- stderr ---\n{res.stderr}")
        full_text = "\n".join(parts)
        return _truncate_head_tail(full_text, store=store, call_id=active_id)

    return run_bash


# Default local bash tool for direct imports/tests
run_bash = make_bash_tool(LocalSandbox())
