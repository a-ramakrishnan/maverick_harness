from typing import Protocol

from pydantic import BaseModel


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
    ) -> CommandResult:
        """Execute a shell command inside the sandbox."""
        ...

    def cancel_running(self) -> bool:
        """Terminate any currently running command. Returns True if a process was killed."""
        ...

    def close(self) -> None:
        """Release any resources (e.g., stop/remove container)."""
        ...
