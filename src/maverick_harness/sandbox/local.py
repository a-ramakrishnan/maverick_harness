import codecs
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
from contextlib import suppress
from pathlib import Path

from maverick_harness.sandbox.base import (
    CommandResult,
    OutputChunkCallback,
    command_env,
    normalize_universal_newlines,
    read_popen_live,
)

RESTART_NOTICE = (
    "[Note: persistent shell was restarted; previous cwd, env vars, "
    "and background processes were reset]"
)


def _trailing_prefix_overlap(data: bytes | bytearray, needle: bytes) -> int:
    """Return length of the longest suffix of ``data`` that matches a prefix of ``needle``."""
    max_k = min(len(data), len(needle))
    for k in range(max_k, 0, -1):
        if data[-k:] == needle[:k]:
            return k
    return 0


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
        self._active_proc: subprocess.Popen[bytes] | None = None
        self._active_procs: set[subprocess.Popen[bytes]] = set()
        self._starting_runs: int = 0
        self._cancel_gen: int = 0
        self._lock = threading.Lock()
        self._proc_lock = threading.Lock()
        self._cancelled = False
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
        proc = subprocess.Popen(
            argv,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            cwd=self.workspace_root,
            env=command_env(),
            start_new_session=True,
        )
        with self._proc_lock:
            self._proc = proc
        return proc

    def _kill_process_group(
        self, proc: subprocess.Popen[bytes] | subprocess.Popen[str]
    ) -> None:
        try:
            if proc.poll() is None:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except ProcessLookupError:
            pass
        except OSError:
            try:
                proc.kill()
            except OSError:
                pass

    def _kill_shell(self, *, mark_restarted: bool = False) -> None:
        with self._proc_lock:
            proc = self._proc
            self._proc = None
        if mark_restarted:
            self._was_restarted = True
        if proc is None:
            return
        self._kill_process_group(proc)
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

    def cancel_running(self) -> bool:
        """Kill any currently running shell process group immediately."""
        killed = False
        procs_to_kill: list[subprocess.Popen[bytes] | subprocess.Popen[str]] = []
        with self._proc_lock:
            self._cancel_gen += 1
            if self._starting_runs > 0:
                killed = True
            for proc in list(self._active_procs):
                if proc.poll() is None:
                    killed = True
                    procs_to_kill.append(proc)
            if (
                self._active_proc is not None
                and self._active_proc not in self._active_procs
                and self._active_proc.poll() is None
            ):
                killed = True
                procs_to_kill.append(self._active_proc)
            if self._proc is not None and self._proc.poll() is None:
                self._cancelled = True
                self._was_restarted = True
                killed = True
                procs_to_kill.append(self._proc)
        for proc in procs_to_kill:
            self._kill_process_group(proc)
        return killed

    def _run_persistent(
        self,
        command: str,
        workdir: str,
        timeout_seconds: int,
        *,
        on_output: OutputChunkCallback | None = None,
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

            with self._proc_lock:
                self._cancelled = False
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

            out_decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
            err_decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
            emitted_out_offset = 0
            err_offset = 0

            def _emit_live(stream: str, text: str) -> None:
                if not text or on_output is None:
                    return
                with suppress(Exception):
                    on_output("stderr" if stream == "stderr" else "stdout", text)

            def _drain_err_live(*, final: bool = False) -> None:
                nonlocal err_offset
                if on_output is None:
                    return
                try:
                    if err_path.exists():
                        with err_path.open("rb") as ef:
                            ef.seek(err_offset)
                            new_bytes = ef.read()
                        if new_bytes:
                            err_offset += len(new_bytes)
                            text = err_decoder.decode(new_bytes, final=final)
                            _emit_live("stderr", text)
                            return
                    if final:
                        tail = err_decoder.decode(b"", final=True)
                        _emit_live("stderr", tail)
                except OSError:
                    pass

            try:
                proc.stdin.write(script.encode("utf-8"))
                proc.stdin.flush()

                out_fd = proc.stdout.fileno()
                buf = bytearray()
                marker_bytes = marker.encode("utf-8")
                deadline = time.monotonic() + timeout_seconds
                poll_slice = 0.05 if on_output is not None else 0.2

                while True:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        _drain_err_live(final=True)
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
                    ready, _, _ = select.select(
                        [out_fd], [], [], min(remaining, poll_slice)
                    )
                    if not ready:
                        _drain_err_live(final=False)
                        continue
                    chunk = os.read(out_fd, 65536)
                    if not chunk:
                        if on_output is not None and len(buf) > emitted_out_offset:
                            tail_text = out_decoder.decode(
                                bytes(buf[emitted_out_offset:]), final=True
                            )
                            emitted_out_offset = len(buf)
                            _emit_live("stdout", tail_text)
                        elif on_output is not None:
                            _emit_live("stdout", out_decoder.decode(b"", final=True))
                        _drain_err_live(final=True)
                        rc = proc.wait(timeout=2)
                        with self._proc_lock:
                            was_cancelled = self._cancelled
                            self._cancelled = False
                        self._kill_shell(mark_restarted=True)
                        stderr_text = (
                            err_path.read_text(
                                encoding="utf-8", errors="replace"
                            ).strip()
                            if err_path.exists()
                            else ""
                        )
                        if was_cancelled:
                            return CommandResult(
                                exit_code=137,
                                stdout=buf.decode("utf-8", errors="replace").strip(),
                                stderr="Command cancelled by user.",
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
                            if on_output is not None:
                                if idx > emitted_out_offset:
                                    piece = out_decoder.decode(
                                        bytes(buf[emitted_out_offset:idx]), final=True
                                    )
                                    emitted_out_offset = idx
                                    _emit_live("stdout", piece)
                                else:
                                    _emit_live(
                                        "stdout", out_decoder.decode(b"", final=True)
                                    )
                            _drain_err_live(final=True)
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
                    elif on_output is not None:
                        unemitted = buf[emitted_out_offset:]
                        hold = _trailing_prefix_overlap(unemitted, marker_bytes)
                        safe_end = len(buf) - hold
                        if safe_end > emitted_out_offset:
                            piece = out_decoder.decode(
                                bytes(buf[emitted_out_offset:safe_end]), final=False
                            )
                            emitted_out_offset = safe_end
                            _emit_live("stdout", piece)
                    _drain_err_live(final=False)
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
        *,
        on_output: OutputChunkCallback | None = None,
    ) -> CommandResult:
        if self.persistent:
            return self._run_persistent(
                command, workdir, timeout_seconds, on_output=on_output
            )

        cwd = self._resolve_workdir(workdir)
        if isinstance(cwd, str):
            return CommandResult(exit_code=1, stderr=cwd)

        proc: subprocess.Popen[bytes] | None = None
        registered_start = False
        with self._proc_lock:
            start_gen = self._cancel_gen
            self._starting_runs += 1
            registered_start = True
        try:
            proc = subprocess.Popen(
                command,
                shell=True,
                cwd=cwd,
                env=command_env(),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                start_new_session=True,
            )
            cancelled_during_start = False
            with self._proc_lock:
                self._starting_runs = max(0, self._starting_runs - 1)
                registered_start = False
                if self._cancel_gen != start_gen:
                    # F210: a Stop arrived between entering run()/Popen and registering proc.
                    cancelled_during_start = True
                else:
                    self._active_proc = proc
                    self._active_procs.add(proc)
            if cancelled_during_start:
                self._kill_process_group(proc)
                try:
                    raw_out, _raw_err = proc.communicate(timeout=2)
                    stdout = normalize_universal_newlines(
                        raw_out.decode("utf-8", errors="replace")
                    )
                except subprocess.TimeoutExpired:
                    stdout = ""
                return CommandResult(
                    exit_code=137,
                    stdout=stdout.strip(),
                    stderr="Command cancelled by user.",
                )
            stdout, stderr = read_popen_live(
                proc,
                timeout_seconds=timeout_seconds,
                on_output=on_output,
            )
            with self._proc_lock:
                # F211: decide cancellation strictly from this call's generation so
                # concurrent stops or failed Popen calls never leak into the next run().
                was_cancelled = self._cancel_gen != start_gen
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
                self._kill_process_group(proc)
                try:
                    proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    pass
            return CommandResult(
                exit_code=124,
                stderr=f"Error: command timed out after {timeout_seconds}s: {command}",
                timed_out=True,
            )
        except (OSError, ValueError) as e:
            return CommandResult(exit_code=1, stderr=f"Error executing command: {e}")
        finally:
            with self._proc_lock:
                if registered_start:
                    self._starting_runs = max(0, self._starting_runs - 1)
                if proc is not None:
                    self._active_procs.discard(proc)
                    if self._active_proc is proc:
                        self._active_proc = next(iter(self._active_procs), None)

    def close(self) -> None:
        """Terminate any running command and the persistent shell process group if active."""
        self.cancel_running()
        with self._lock:
            self._kill_shell(mark_restarted=False)
