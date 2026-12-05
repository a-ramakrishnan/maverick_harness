import platform
import shutil
import subprocess
import time
from collections.abc import Callable
from pathlib import Path, PurePosixPath

from maverick_harness.sandbox.base import CommandResult

DEFAULT_DOCKER_IMAGE = "python:3.12-slim"


class DockerSandbox:
    """Executes shell commands inside an isolated, persistent Docker container."""

    name = "docker"

    def __init__(
        self,
        workspace_root: Path | None = None,
        *,
        image: str = DEFAULT_DOCKER_IMAGE,
        network_enabled: bool = False,
        daemon_approver: Callable[[str], bool] | None = None,
    ) -> None:
        if not shutil.which("docker"):
            raise RuntimeError(
                "Docker CLI not found on PATH. Install Docker Desktop or Colima first."
            )

        self.workspace_root = (workspace_root or Path.cwd()).resolve()
        self.image = image
        self.network_enabled = network_enabled
        self.daemon_approver = daemon_approver
        self._container_id: str | None = None

    def _ensure_started(self) -> str:
        """Lazily start the session container on first command."""
        if self._container_id is not None:
            return self._container_id

        self._ensure_daemon_running()

        cmd = [
            "docker",
            "run",
            "-d",
            "--rm",
            "-v",
            f"{self.workspace_root}:/workspace",
            "-w",
            "/workspace",
            "--memory",
            "1g",
            "--cpus",
            "2",
            "--pids-limit",
            "256",
        ]
        if not self.network_enabled:
            cmd.extend(["--network", "none"])
        cmd.extend([self.image, "sleep", "infinity"])

        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            raise RuntimeError(
                f"Failed to start Docker sandbox (is Docker daemon running?): {res.stderr.strip()}"
            )
        self._container_id = res.stdout.strip()
        return self._container_id

    def _resolve_container_workdir(self, workdir: str) -> str | None:
        """Ensure workdir stays inside /workspace and return its POSIX container path."""
        target = (self.workspace_root / workdir).resolve()
        if not target.is_relative_to(self.workspace_root):
            return None
        rel = target.relative_to(self.workspace_root)
        return str(PurePosixPath("/workspace") / rel.as_posix())

    def _is_daemon_ready(self) -> bool:
        res = subprocess.run(
            ["docker", "info"],
            capture_output=True,
            text=True,
            check=False,
        )
        return res.returncode == 0

    def _ensure_daemon_running(self, wait_seconds: int = 30) -> None:
        """Start Docker Desktop or Colima on macOS if the daemon is not running."""
        if self._is_daemon_ready():
            return

        if self.daemon_approver is not None:
            approved = self.daemon_approver(
                "Docker daemon is not running. Start Docker Desktop / Colima now?"
            )
            if not approved:
                raise RuntimeError(
                    "Docker daemon is not running (auto-start declined by user)."
                )

        if platform.system() == "Darwin":
            if Path("/Applications/Docker.app").exists():
                subprocess.run(["open", "-a", "Docker"], check=False)
            elif shutil.which("colima"):
                subprocess.run(["colima", "start"], capture_output=True, check=False)

        deadline = time.monotonic() + wait_seconds
        while time.monotonic() < deadline:
            if self._is_daemon_ready():
                return
            time.sleep(1.0)

        raise RuntimeError(
            "Docker daemon is not running and could not be started automatically. "
            "Start Docker Desktop or Colima and try again."
        )

    def run(
        self,
        command: str,
        workdir: str = ".",
        timeout_seconds: int = 30,
    ) -> CommandResult:
        container_cwd = self._resolve_container_workdir(workdir)
        if container_cwd is None:
            return CommandResult(
                exit_code=1,
                stderr=f"Error: workdir '{workdir}' escapes workspace root.",
            )

        try:
            container_id = self._ensure_started()
            result = subprocess.run(
                [
                    "docker",
                    "exec",
                    "-w",
                    container_cwd,
                    container_id,
                    "sh",
                    "-c",
                    command,
                ],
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
        except (OSError, RuntimeError, ValueError) as e:
            return CommandResult(
                exit_code=1, stderr=f"Error executing in Docker sandbox: {e}"
            )

    def close(self) -> None:
        """Stop and remove the session container if it was started."""
        if self._container_id is None:
            return
        subprocess.run(
            ["docker", "rm", "-f", self._container_id],
            capture_output=True,
            text=True,
            check=False,
        )
        self._container_id = None
