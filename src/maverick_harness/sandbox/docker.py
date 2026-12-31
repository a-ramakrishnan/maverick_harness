import os
import platform
import shutil
import signal
import subprocess
import threading
import time
from collections.abc import Callable
from pathlib import Path, PurePosixPath

from maverick_harness.sandbox.base import (
    CommandResult,
    OutputChunkCallback,
    read_popen_live,
)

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
        self._active_proc: subprocess.Popen[bytes] | None = None
        self._proc_lock = threading.Lock()
        self._cancelled = False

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
        *,
        on_output: OutputChunkCallback | None = None,
    ) -> CommandResult:
        container_cwd = self._resolve_container_workdir(workdir)
        if container_cwd is None:
            return CommandResult(
                exit_code=1,
                stderr=f"Error: workdir '{workdir}' escapes workspace root.",
            )

        proc: subprocess.Popen[bytes] | None = None
        try:
            container_id = self._ensure_started()
            py_unbuffered = os.environ.get("PYTHONUNBUFFERED", "1")
            proc = subprocess.Popen(
                [
                    "docker",
                    "exec",
                    "-e",
                    f"PYTHONUNBUFFERED={py_unbuffered}",
                    "-w",
                    container_cwd,
                    container_id,
                    "sh",
                    "-c",
                    command,
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                start_new_session=True,
            )
            with self._proc_lock:
                self._cancelled = False
                self._active_proc = proc
            stdout, stderr = read_popen_live(
                proc,
                timeout_seconds=timeout_seconds,
                on_output=on_output,
            )
            with self._proc_lock:
                was_cancelled = self._cancelled
                self._cancelled = False
            if was_cancelled:
                return CommandResult(
                    exit_code=137,
                    stdout=stdout.strip(),
                    stderr="Command cancelled by user.",
                )
            return CommandResult(
                exit_code=proc.returncode,
                stdout=stdout.strip(),
                stderr=stderr.strip(),
            )
        except subprocess.TimeoutExpired:
            if proc is not None:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except OSError:
                    proc.kill()
                try:
                    proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    pass
            return CommandResult(
                exit_code=124,
                stderr=f"Error: command timed out after {timeout_seconds}s: {command}",
                timed_out=True,
            )
        except (OSError, RuntimeError, ValueError) as e:
            return CommandResult(
                exit_code=1, stderr=f"Error executing in Docker sandbox: {e}"
            )
        finally:
            if proc is not None:
                with self._proc_lock:
                    if self._active_proc is proc:
                        self._active_proc = None

    def cancel_running(self) -> bool:
        """Terminate an in-flight docker exec command and recycle the container."""
        with self._proc_lock:
            proc = self._active_proc
            cid = self._container_id
            if proc is None or proc.poll() is not None:
                return False
            self._cancelled = True
            self._container_id = None
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except OSError:
            try:
                proc.kill()
            except OSError:
                pass
        if cid is not None:
            subprocess.run(
                ["docker", "rm", "-f", cid],
                capture_output=True,
                text=True,
                check=False,
            )
        return True

    def close(self) -> None:
        """Stop and remove the session container if it was started."""
        self.cancel_running()
        with self._proc_lock:
            cid = self._container_id
            self._container_id = None
        if cid is None:
            return
        subprocess.run(
            ["docker", "rm", "-f", cid],
            capture_output=True,
            text=True,
            check=False,
        )
