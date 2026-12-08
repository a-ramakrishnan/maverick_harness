import os
import select
import shlex
import shutil
import signal
import subprocess
import tempfile
import threading
import time
import uuid
from pathlib import Path

from maverick_harness.sandbox.base import CommandResult

RESTART_NOTICE = (
    "[Note: persistent shell was restarted; previous cwd, env vars, "
    "and background processes were reset]"
)


class LocalSandbox:
    """Executes shell commands directly on the local host inside workspace_root.

    When `persistent=True` (enabled automatically in `--container-mode`), maintains a
    long-lived bash/sh session so `cd`, environment variables, and activated virtualenvs
    persist across calls, while isolating process groups for clean timeout/exit teardown.
    """

    name = "local"

    def __init__(
        self,
        workspace_root: Path | None = None,
        *,
        allow_outside_workspace: bool = False,
        persistent: bool = False,
    ) -> None:
        self.workspace_root = (workspace_root or Path.cwd()).resolve()
        self.allow_outside_workspace = allow_outside_workspace
        self.persistent = persistent
        self._proc: subprocess.Popen[bytes] | None = None
        self._lock = threading.Lock()
        self._was_restarted = False

    def _resolve_workdir(self, workdir: str) -> Path | str:
        target = (self.workspace_root / workdir).resolve()
        if not self.allow_outside_workspace and not target.is_relative_to(
            self.workspace_root
        ):
            return f"Error: workdir '{workdir}' escapes workspace root."
        if not target.exists() or not target.is_dir():
            return f"Error: workdir does not exist or is not a directory: '{workdir}'."
        return target

    def _ensure_shell(self) -> subprocess.Popen[bytes]:
        if self._proc is not None and self._proc.poll() is None:
            return self._proc
        shell = shutil.which("bash") or "/bin/sh"
        argv = [shell, "--norc", "--noprofile"] if shell.endswith("bash") else [shell]
        self._proc = subprocess.Popen(
            argv,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            cwd=self.workspace_root,
            start_new_session=True,
        )
        return self._proc

    def _kill_shell(self, *, mark_restarted: bool = False) -> None:
        proc = self._proc
        self._proc = None
        if mark_restarted:
            self._was_restarted = True
        if proc is None:
            return
        try:
            if proc.poll() is None:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except ProcessLookupError:
            pass
        except OSError:
            proc.kill()
        for pipe in (proc.stdin, proc.stdout):
            if pipe is not None:
                try:
                    pipe.close()
                except OSError:
                    pass
        try:
            proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            pass

    def _run_persistent(
        self,
        command: str,
        workdir: str,
        timeout_seconds: int,
    ) -> CommandResult:
        with self._lock:
            exec_cmd = command
            if workdir != ".":
                cwd = self._resolve_workdir(workdir)
                if isinstance(cwd, str):
                    return CommandResult(exit_code=1, stderr=cwd)
                exec_cmd = f"(cd {shlex.quote(str(cwd))} && {{\n{command}\n}})"

            restarted_prefix = ""
            if self._was_restarted:
                restarted_prefix = f"{RESTART_NOTICE}\n"
                self._was_restarted = False

            proc = self._ensure_shell()
            assert proc.stdin is not None and proc.stdout is not None

            token = uuid.uuid4().hex
            marker = f"__MAVERICK_RC_{token}__="
            cmd_fd, cmd_path_str = tempfile.mkstemp(
                prefix="maverick_cmd_", suffix=".sh"
            )
            os.write(cmd_fd, f"{exec_cmd}\n".encode())
            os.close(cmd_fd)
            cmd_path = Path(cmd_path_str)

            err_fd, err_path_str = tempfile.mkstemp(prefix="maverick_err_")
            os.close(err_fd)
            err_path = Path(err_path_str)

            script = (
                f"exec 3>&2 2>{shlex.quote(err_path_str)}\n"
                f". {shlex.quote(cmd_path_str)} </dev/null\n"
                "__m_rc=$?\n"
                "exec 2>&3 3>&-\n"
                f'printf "\\n{marker}%d\\n" "$__m_rc"\n'
            )
            try:
                proc.stdin.write(script.encode("utf-8"))
                proc.stdin.flush()

                out_fd = proc.stdout.fileno()
                buf = bytearray()
                marker_bytes = marker.encode("utf-8")
                deadline = time.monotonic() + timeout_seconds

                while True:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        self._kill_shell(mark_restarted=True)
                        return CommandResult(
                            exit_code=124,
                            stdout=buf.decode("utf-8", errors="replace").strip(),
                            stderr=(
                                f"{restarted_prefix}"
                                f"Error: command timed out after {timeout_seconds}s: {command}"
                            ).strip(),
                            timed_out=True,
                        )
                    ready, _, _ = select.select([out_fd], [], [], min(remaining, 0.2))
                    if not ready:
                        continue
                    chunk = os.read(out_fd, 65536)
                    if not chunk:
                        rc = proc.wait(timeout=2)
                        self._kill_shell(mark_restarted=True)
                        stderr_text = (
                            err_path.read_text(
                                encoding="utf-8", errors="replace"
                            ).strip()
                            if err_path.exists()
                            else ""
                        )
                        return CommandResult(
                            exit_code=rc,
                            stdout=buf.decode("utf-8", errors="replace").strip(),
                            stderr=f"{restarted_prefix}{stderr_text}".strip(),
                        )
                    buf.extend(chunk)
                    idx = buf.rfind(marker_bytes)
                    if idx != -1:
                        nl = buf.find(b"\n", idx + len(marker_bytes))
                        if nl != -1:
                            rc_bytes = buf[idx + len(marker_bytes) : nl]
                            rc = int(rc_bytes.decode("utf-8", errors="replace").strip())
                            stdout_text = (
                                buf[:idx].decode("utf-8", errors="replace").strip()
                            )
                            stderr_text = (
                                err_path.read_text(
                                    encoding="utf-8", errors="replace"
                                ).strip()
                                if err_path.exists()
                                else ""
                            )
                            return CommandResult(
                                exit_code=rc,
                                stdout=stdout_text,
                                stderr=f"{restarted_prefix}{stderr_text}".strip(),
                            )
            except (OSError, ValueError) as e:
                self._kill_shell(mark_restarted=True)
                return CommandResult(
                    exit_code=1,
                    stderr=f"{restarted_prefix}Error executing command: {e}".strip(),
                )
            finally:
                cmd_path.unlink(missing_ok=True)
                err_path.unlink(missing_ok=True)

    def run(
        self,
        command: str,
        workdir: str = ".",
        timeout_seconds: int = 30,
    ) -> CommandResult:
        if self.persistent:
            return self._run_persistent(command, workdir, timeout_seconds)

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
        """Terminate the persistent shell process group if active."""
        with self._lock:
            self._kill_shell(mark_restarted=False)
