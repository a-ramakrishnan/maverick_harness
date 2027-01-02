from __future__ import annotations

import codecs
import os
import select
import subprocess
import time
from collections.abc import Callable
from contextlib import suppress
from typing import Literal, Protocol

from pydantic import BaseModel

OutputStreamKind = Literal["stdout", "stderr"]
OutputChunkCallback = Callable[[OutputStreamKind, str], None]


def command_env() -> dict[str, str]:
    """Build child command environment with PYTHONUNBUFFERED=1 unless already set by user."""
    env = os.environ.copy()
    env.setdefault("PYTHONUNBUFFERED", "1")
    return env


def normalize_universal_newlines(text: str) -> str:
    """Match subprocess text=True universal newlines: convert CRLF first, then lone CR."""
    return text.replace("\r\n", "\n").replace("\r", "\n")


def read_popen_live(
    proc: subprocess.Popen[bytes],
    *,
    timeout_seconds: float,
    on_output: OutputChunkCallback | None = None,
) -> tuple[str, str]:
    """Read stdout and stderr from a binary Popen incrementally until EOF and process exit.

    Uses incremental UTF-8 decoding (so multibyte characters split across OS read chunks
    stay intact), delivers decoded pieces to ``on_output`` while the process runs, and
    raises ``subprocess.TimeoutExpired`` on deadline expiry.
    """
    assert proc.stdout is not None and proc.stderr is not None
    open_fds: dict[int, OutputStreamKind] = {
        proc.stdout.fileno(): "stdout",
        proc.stderr.fileno(): "stderr",
    }
    decoders = {
        "stdout": codecs.getincrementaldecoder("utf-8")(errors="replace"),
        "stderr": codecs.getincrementaldecoder("utf-8")(errors="replace"),
    }
    chunks: dict[OutputStreamKind, list[str]] = {"stdout": [], "stderr": []}
    deadline = time.monotonic() + timeout_seconds

    def _deliver(stream: OutputStreamKind, text: str) -> None:
        if not text:
            return
        chunks[stream].append(text)
        if on_output is not None:
            with suppress(Exception):
                on_output(stream, text)

    try:
        while open_fds:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise subprocess.TimeoutExpired(proc.args, timeout_seconds)
            ready, _, _ = select.select(
                list(open_fds.keys()), [], [], min(remaining, 0.1)
            )
            for fd in ready:
                stream = open_fds[fd]
                try:
                    raw = os.read(fd, 65536)
                except OSError:
                    raw = b""
                if not raw:
                    tail = decoders[stream].decode(b"", final=True)
                    _deliver(stream, tail)
                    del open_fds[fd]
                else:
                    text = decoders[stream].decode(raw, final=False)
                    _deliver(stream, text)

        remaining = max(0.0, deadline - time.monotonic())
        proc.wait(timeout=remaining)
    finally:
        for pipe in (proc.stdout, proc.stderr):
            try:
                pipe.close()
            except OSError:
                pass

    stdout_text = normalize_universal_newlines("".join(chunks["stdout"]))
    stderr_text = normalize_universal_newlines("".join(chunks["stderr"]))
    return stdout_text, stderr_text


class CommandResult(BaseModel):
    """Structured result returned by any SandboxBackend."""

    exit_code: int
    stdout: str = ""
    stderr: str = ""
    timed_out: bool = False


class SandboxBackend(Protocol):
    """Interface for swappable command execution environments (local, Docker, Modal)."""

    name: str

    def run(
        self,
        command: str,
        workdir: str = ".",
        timeout_seconds: int = 30,
        *,
        on_output: OutputChunkCallback | None = None,
    ) -> CommandResult:
        """Execute a shell command inside the sandbox."""
        ...

    def cancel_running(self) -> bool:
        """Terminate any currently running command. Returns True if a process was killed."""
        ...

    def close(self) -> None:
        """Release any resources (e.g., stop/remove container)."""
        ...


class NoWorkspaceSandbox:
    """Fail-closed sandbox for folderless chats (M50 PR 2B).

    Never executes commands and never falls back to ``Path.cwd()``.
    """

    name: str = "none"
    workspace_root: None = None

    def run(
        self,
        command: str,
        workdir: str = ".",
        timeout_seconds: int = 30,
        *,
        on_output: OutputChunkCallback | None = None,
    ) -> CommandResult:
        del command, workdir, timeout_seconds, on_output
        raise RuntimeError("No project folder is attached to this chat.")

    def cancel_running(self) -> bool:
        return False

    def close(self) -> None:
        return None
