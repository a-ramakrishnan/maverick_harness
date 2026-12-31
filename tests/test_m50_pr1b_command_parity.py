"""Baseline parity tests for command execution (M50 PR 1B Phase 2).

Written and verified against unmodified main (60a930d) BEFORE introducing
live streaming command output, so the new streaming implementation is proven
to return identical CommandResult and run_bash tool outputs to the model.
"""

from __future__ import annotations

import os
import signal
import sys
import threading
import time
from contextlib import suppress
from pathlib import Path

import pytest

from maverick_harness.context.output_store import OutputStore
from maverick_harness.permissions.gate import ACTIVE_TOOL_CALL_ID
from maverick_harness.sandbox.base import CommandResult
from maverick_harness.sandbox.local import LocalSandbox
from maverick_harness.tools.shell import (
    HEAD_CHARS,
    MAX_OUTPUT_CHARS,
    TAIL_CHARS,
    make_bash_tool,
)


def _make_sandbox(tmp_path: Path, *, persistent: bool) -> LocalSandbox:
    ws = tmp_path / ("ws_persistent" if persistent else "ws_local")
    ws.mkdir(parents=True, exist_ok=True)
    return LocalSandbox(workspace_root=ws, persistent=persistent)


@pytest.mark.parametrize("persistent", [False, True], ids=["local", "persistent"])
def test_baseline_command_success_and_mixed_streams(
    tmp_path: Path, persistent: bool
) -> None:
    sb = _make_sandbox(tmp_path, persistent=persistent)
    try:
        res = sb.run("printf 'hello\\nworld\\n'")
        assert res.exit_code == 0
        assert res.stdout == "hello\nworld"
        assert res.stderr == ""
        assert res.timed_out is False

        mixed = sb.run("printf 'out1\\n'; printf 'err1\\n' >&2")
        assert mixed.exit_code == 0
        assert mixed.stdout == "out1"
        assert mixed.stderr == "err1"
        assert mixed.timed_out is False

        tool = make_bash_tool(sb)
        out = tool("printf 'out1\\n'; printf 'err1\\n' >&2")
        assert out == "exit_code: 0\n--- stdout ---\nout1\n--- stderr ---\nerr1"
    finally:
        sb.close()


@pytest.mark.parametrize("persistent", [False, True], ids=["local", "persistent"])
def test_baseline_command_failure_exit_code_and_streams(
    tmp_path: Path, persistent: bool
) -> None:
    sb = _make_sandbox(tmp_path, persistent=persistent)
    try:
        cmd = "printf 'partial\\n'; printf 'boom\\n' >&2; exit 42"
        # In persistent shell, `exit 42` inside `. script.sh` would kill the shell;
        # `( ... exit 42 )` tests non-zero exit code identically across both runners.
        sub_cmd = f"({cmd})"
        res = sb.run(sub_cmd)
        assert res.exit_code == 42
        assert res.stdout == "partial"
        assert res.stderr == "boom"
        assert res.timed_out is False

        tool = make_bash_tool(sb)
        out = tool(sub_cmd)
        assert out == "exit_code: 42\n--- stdout ---\npartial\n--- stderr ---\nboom"
    finally:
        sb.close()


@pytest.mark.parametrize("persistent", [False, True], ids=["local", "persistent"])
def test_baseline_command_time_limit(tmp_path: Path, persistent: bool) -> None:
    sb = _make_sandbox(tmp_path, persistent=persistent)
    try:
        cmd = "printf 'before_timeout\\n'; sleep 10"
        res = sb.run(cmd, timeout_seconds=1)
        assert res.exit_code == 124
        assert res.timed_out is True
        assert f"Error: command timed out after 1s: {cmd}" in res.stderr

        # Subsequent command after timeout still works cleanly.
        after = sb.run("echo recovered")
        assert after.exit_code == 0
        assert after.stdout == "recovered"
    finally:
        sb.close()


@pytest.mark.parametrize("persistent", [False, True], ids=["local", "persistent"])
def test_baseline_command_stop_cancel(tmp_path: Path, persistent: bool) -> None:
    sb = _make_sandbox(tmp_path, persistent=persistent)
    try:
        marker = sb.workspace_root / "started.txt"
        cmd = f"printf 'running\\n' > {marker}; printf 'hello_live\\n'; sleep 30"
        result_box: list[CommandResult] = []

        def _worker() -> None:
            result_box.append(sb.run(cmd, timeout_seconds=20))

        t = threading.Thread(target=_worker, daemon=True)
        t.start()
        deadline = time.monotonic() + 5.0
        while not marker.exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert marker.exists(), "Command did not start in time"
        time.sleep(0.05)

        killed = sb.cancel_running()
        assert killed is True
        t.join(timeout=5.0)
        assert not t.is_alive()
        res = result_box[0]
        assert res.exit_code == 137
        assert res.stderr == "Command cancelled by user."
        assert res.timed_out is False

        # Next command succeeds cleanly with exit_code 0.
        nxt = sb.run("echo after_stop")
        assert nxt.exit_code == 0
        assert nxt.stdout == "after_stop"
    finally:
        sb.close()


@pytest.mark.parametrize("persistent", [False, True], ids=["local", "persistent"])
def test_baseline_command_background_program_does_not_hang(
    tmp_path: Path, persistent: bool
) -> None:
    sb = _make_sandbox(tmp_path, persistent=persistent)
    pid_file = sb.workspace_root / "bg.pid"
    try:
        cmd = (
            f"sleep 30 >/dev/null 2>&1 </dev/null & echo $! > {pid_file}; echo bg_done"
        )
        t0 = time.monotonic()
        res = sb.run(cmd, timeout_seconds=10)
        elapsed = time.monotonic() - t0
        assert elapsed < 4.0, f"Background command hung for {elapsed:.2f}s"
        assert res.exit_code == 0
        assert res.stdout == "bg_done"
        assert res.stderr == ""
        assert res.timed_out is False
    finally:
        if pid_file.exists():
            with suppress(OSError, ValueError):
                bg_pid = int(pid_file.read_text(encoding="utf-8").strip())
                os.kill(bg_pid, signal.SIGKILL)
        sb.close()


@pytest.mark.parametrize("persistent", [False, True], ids=["local", "persistent"])
def test_baseline_command_no_output(tmp_path: Path, persistent: bool) -> None:
    sb = _make_sandbox(tmp_path, persistent=persistent)
    try:
        res = sb.run("true")
        assert res.exit_code == 0
        assert res.stdout == ""
        assert res.stderr == ""
        assert res.timed_out is False

        tool = make_bash_tool(sb)
        assert tool("true") == "exit_code: 0"
    finally:
        sb.close()


@pytest.mark.parametrize("persistent", [False, True], ids=["local", "persistent"])
def test_baseline_command_special_characters(tmp_path: Path, persistent: bool) -> None:
    sb = _make_sandbox(tmp_path, persistent=persistent)
    try:
        script_path = sb.workspace_root / "emit_special.py"
        script_path.write_text(
            "import sys\n"
            "sys.stdout.buffer.write(\n"
            "    b'caf\\xc3\\xa9 \\xe6\\x97\\xa5\\xe6\\x9c\\xac\\xe8\\xaa\\x9e "
            "\\xf0\\x9f\\x9a\\x80\\t\\x1b[31mred\\x1b[0m\\n'\n"
            "    + b'quotes: \\'single\\' \"double\" \\\\ slash\\n'\n"
            ")\n",
            encoding="utf-8",
        )
        res = sb.run(f"{sys.executable} {script_path}")
        assert res.exit_code == 0
        assert "café 日本語 🚀\t\x1b[31mred\x1b[0m" in res.stdout
        assert "quotes: 'single' \"double\" \\ slash" in res.stdout
        assert res.timed_out is False
    finally:
        sb.close()


@pytest.mark.parametrize("persistent", [False, True], ids=["local", "persistent"])
def test_baseline_command_10mb_output_parity_and_output_store(
    tmp_path: Path, persistent: bool
) -> None:
    sb = _make_sandbox(tmp_path, persistent=persistent)
    store_dir = tmp_path / "outputs" / "web" / ("sess_p" if persistent else "sess_l")
    store = OutputStore(session_dir=store_dir, base_dir=tmp_path / "outputs")
    try:
        py = sys.executable
        # 10,500 lines * 1001 bytes = ~10.51 MB of deterministic output
        cmd = f"{py} -c \"import sys; line = ('0123456789' * 100) + '\\n'; sys.stdout.write(line * 10500)\""
        res = sb.run(cmd, timeout_seconds=30)
        assert res.exit_code == 0
        assert res.timed_out is False
        expected_stdout = (("0123456789" * 100 + "\n") * 10500).strip()
        assert len(res.stdout) == len(expected_stdout)
        assert res.stdout[:200] == expected_stdout[:200]
        assert res.stdout[-200:] == expected_stdout[-200:]

        # Verify exact model-facing tool string + disk-backed OutputStore contents
        tool = make_bash_tool(sb, store=store)
        tok = ACTIVE_TOOL_CALL_ID.set("call_10mb")
        try:
            model_text = tool(cmd, timeout_seconds=30)
        finally:
            ACTIVE_TOOL_CALL_ID.reset(tok)

        expected_full = f"exit_code: 0\n--- stdout ---\n{expected_stdout}"
        expected_omitted = len(expected_full) - MAX_OUTPUT_CHARS
        assert model_text.startswith(expected_full[:HEAD_CHARS])
        assert model_text.endswith(expected_full[-TAIL_CHARS:])
        assert f"{expected_omitted:,} chars omitted from middle" in model_text
        assert "full output stored as 'call_10mb'" in model_text
        assert "call_10mb" in store
        stored_lines = store.get_lines("call_10mb", start_line=1, end_line=5)
        assert stored_lines is not None
        assert "exit_code: 0" in stored_lines
    finally:
        sb.close()


def _install_fake_docker_cli(tmp_path: Path, workspace: Path) -> Path:
    """Install a deterministic fake `docker` binary in tmp_path/bin for DockerSandbox parity tests."""
    bin_dir = tmp_path / "fake_docker_bin"
    bin_dir.mkdir(exist_ok=True)
    docker_bin = bin_dir / "docker"
    docker_bin.write_text(
        f"#!{sys.executable}\n"
        "import os, subprocess, sys\n"
        f"WORKSPACE = {str(workspace)!r}\n"
        "args = sys.argv[1:]\n"
        "if not args:\n"
        "    sys.exit(1)\n"
        "sub = args[0]\n"
        "if sub == 'info':\n"
        "    sys.exit(0)\n"
        "if sub == 'run':\n"
        "    print('fake-container-id-123')\n"
        "    sys.exit(0)\n"
        "if sub == 'rm':\n"
        "    sys.exit(0)\n"
        "if sub == 'exec':\n"
        "    # Parse optional -w <dir> and -e K=V flags before container_id + sh -c <cmd>\n"
        "    i = 1\n"
        "    cwd = WORKSPACE\n"
        "    env = os.environ.copy()\n"
        "    while i < len(args) and args[i].startswith('-'):\n"
        "        flag = args[i]\n"
        "        if flag == '-w' and i + 1 < len(args):\n"
        "            rel = args[i + 1].removeprefix('/workspace').lstrip('/')\n"
        "            cwd = os.path.join(WORKSPACE, rel) if rel else WORKSPACE\n"
        "            i += 2\n"
        "        elif flag == '-e' and i + 1 < len(args):\n"
        "            kv = args[i + 1]\n"
        "            if '=' in kv:\n"
        "                k, v = kv.split('=', 1)\n"
        "                env[k] = v\n"
        "            i += 2\n"
        "        else:\n"
        "            i += 1\n"
        "    # args[i] is container_id, args[i+1:] is the command (e.g. ['sh', '-c', cmd])\n"
        "    cmd_argv = args[i + 1 :]\n"
        "    proc = subprocess.run(cmd_argv, cwd=cwd, env=env)\n"
        "    sys.exit(proc.returncode)\n"
        "sys.exit(1)\n",
        encoding="utf-8",
    )
    docker_bin.chmod(0o755)
    return bin_dir


def test_baseline_docker_sandbox_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Baseline DockerSandbox parity across success, failure, timeout, stop, special chars, 10 MB."""
    from maverick_harness.sandbox.docker import DockerSandbox

    ws = tmp_path / "docker_ws"
    ws.mkdir()
    bin_dir = _install_fake_docker_cli(tmp_path, ws)
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ.get('PATH', '')}")

    sb = DockerSandbox(workspace_root=ws)
    try:
        # Success (stdout + stderr)
        res_ok = sb.run("printf 'd_out\\n'; printf 'd_err\\n' >&2")
        assert res_ok.exit_code == 0
        assert res_ok.stdout == "d_out"
        assert res_ok.stderr == "d_err"
        assert res_ok.timed_out is False

        # Failure
        res_fail = sb.run("printf 'bad\\n' >&2; exit 42")
        assert res_fail.exit_code == 42
        assert res_fail.stderr == "bad"

        # No output
        res_empty = sb.run("true")
        assert res_empty.exit_code == 0
        assert res_empty.stdout == ""
        assert res_empty.stderr == ""

        # Special chars
        res_sp = sb.run(f"{sys.executable} -c \"print('café 日本語 🚀')\"")
        assert res_sp.exit_code == 0
        assert res_sp.stdout == "café 日本語 🚀"

        # Timeout
        res_to = sb.run("sleep 10", timeout_seconds=1)
        assert res_to.exit_code == 124
        assert res_to.timed_out is True
        assert "timed out after 1s" in res_to.stderr

        # Stop / cancel
        out_box: list[CommandResult] = []

        def _worker() -> None:
            out_box.append(sb.run("printf 'before\\n'; sleep 10", timeout_seconds=15))

        t = threading.Thread(target=_worker)
        t.start()
        time.sleep(0.35)
        assert sb.cancel_running() is True
        t.join(timeout=5)
        assert not t.is_alive()
        res_cancel = out_box[0]
        assert res_cancel.exit_code == 137
        assert res_cancel.stderr == "Command cancelled by user."

        # 10 MB output
        py = sys.executable
        cmd_10mb = f"{py} -c \"import sys; line = ('0123456789' * 100) + '\\n'; sys.stdout.write(line * 10500)\""
        res_10mb = sb.run(cmd_10mb, timeout_seconds=30)
        assert res_10mb.exit_code == 0
        assert len(res_10mb.stdout) == len(
            (("0123456789" * 100 + "\n") * 10500).strip()
        )

        # Lone carriage returns converted to newlines in final stdout and stderr (matches main text=True)
        res_cr = sb.run(
            "printf '10%%\\r50%%\\r100%%\\n'; printf '10%%\\r50%%\\r100%%\\n' >&2"
        )
        assert res_cr.exit_code == 0
        assert res_cr.stdout == "10%\n50%\n100%"
        assert res_cr.stderr == "10%\n50%\n100%"
    finally:
        sb.close()


def test_baseline_local_carriage_returns_stdout_stderr_and_stop(
    tmp_path: Path,
) -> None:
    """LocalSandbox normalizes lone \\r to \\n in final stdout/stderr (including after Stop), matching main."""
    sb = _make_sandbox(tmp_path, persistent=False)
    try:
        res = sb.run(
            "printf '10%%\\r50%%\\r100%%\\n'; printf '10%%\\r50%%\\r100%%\\n' >&2"
        )
        assert res.exit_code == 0
        assert res.stdout == "10%\n50%\n100%"
        assert res.stderr == "10%\n50%\n100%"

        # Output kept after Stop also normalizes lone \r -> \n
        marker = sb.workspace_root / "cr_started.txt"
        out_box: list[CommandResult] = []

        def _worker() -> None:
            out_box.append(
                sb.run(
                    f"printf '10%%\\r50%%\\r'; printf 'go' > {marker}; sleep 20",
                    timeout_seconds=25,
                )
            )

        t = threading.Thread(target=_worker, daemon=True)
        t.start()
        deadline = time.monotonic() + 5.0
        while not marker.exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert marker.exists()
        time.sleep(0.05)
        assert sb.cancel_running() is True
        t.join(timeout=5.0)
        assert not t.is_alive()
        stopped_res = out_box[0]
        assert stopped_res.exit_code == 137
        assert stopped_res.stdout == "10%\n50%"
        assert "\r" not in stopped_res.stdout
    finally:
        sb.close()
