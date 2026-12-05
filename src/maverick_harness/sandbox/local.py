import subprocess
from pathlib import Path

from maverick_harness.sandbox.base import CommandResult


class LocalSandbox:
    """Executes shell commands directly on the local host inside workspace_root."""

    name = "local"

    def __init__(
            self,
            workspace_root: Path | None = None,
            *,
            allow_outside_workspace: bool = False,
        ) -> None:
            self.workspace_root = (workspace_root or Path.cwd()).resolve()
            self.allow_outside_workspace = allow_outside_workspace

    def _resolve_workdir(self, workdir: str) -> Path | str:
        target = (self.workspace_root / workdir).resolve()
        if not self.allow_outside_workspace and not target.is_relative_to(self.workspace_root):
            return f"Error: workdir '{workdir}' escapes workspace root."
        if not target.exists() or not target.is_dir():
            return f"Error: workdir does not exist or is not a directory: '{workdir}'."
        return target

    def run(
        self,
        command: str,
        workdir: str = ".",
        timeout_seconds: int = 30,
    ) -> CommandResult:
        cwd = self._resolve_workdir(workdir)
        if isinstance(cwd, str):
            return CommandResult(exit_code=1, stderr=cwd)

        try:
            result = subprocess.run(
                command,
                shell=True,
                cwd=cwd,
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                check=False,
            )
            return CommandResult(
                exit_code=result.returncode,
                stdout=result.stdout.strip(),
                stderr=result.stderr.strip(),
            )
        except subprocess.TimeoutExpired:
            return CommandResult(
                exit_code=124,
                stderr=f"Error: command timed out after {timeout_seconds}s: {command}",
                timed_out=True,
            )
        except (OSError, ValueError) as e:
            return CommandResult(exit_code=1, stderr=f"Error executing command: {e}")

    def close(self) -> None:
        """Nothing to tear down for local host execution."""
