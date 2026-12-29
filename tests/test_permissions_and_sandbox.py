from pathlib import Path

from maverick_harness.permissions.gate import wrap_tool_with_permission
from maverick_harness.permissions.policy import Decision, PermissionPolicy
from maverick_harness.sandbox.local import LocalSandbox
from maverick_harness.tools.shell import make_bash_tool


def test_policy_host_vs_container_mode() -> None:
    host_policy = PermissionPolicy(auto_approve=True, container_mode=False)
    container_policy = PermissionPolicy(auto_approve=True, container_mode=True)

    # Host blocks sudo & rm -rf /
    assert (
        host_policy.evaluate("run_bash", {"command": "sudo apt-get update"})[0]
        is Decision.DENY
    )
    assert host_policy.evaluate("run_bash", {"command": "rm -rf /"})[0] is Decision.DENY

    # Container allows sudo, STILL blocks rm -rf /
    assert (
        container_policy.evaluate("run_bash", {"command": "sudo apt-get update"})[0]
        is Decision.ALLOW
    )
    assert (
        container_policy.evaluate("run_bash", {"command": "rm -rf /"})[0]
        is Decision.DENY
    )


def test_policy_custom_domain_read_only_tools() -> None:
    fin_policy = PermissionPolicy(auto_approve=False, read_only_tools={"fetch_price"})
    assert fin_policy.evaluate("fetch_price", {"symbol": "AAPL"})[0] is Decision.ALLOW
    assert fin_policy.evaluate("submit_order", {"symbol": "AAPL"})[0] is Decision.ASK


def test_permission_gate_approve_and_reject(tmp_path: Path) -> None:
    sb = LocalSandbox(workspace_root=tmp_path)
    bash_tool = make_bash_tool(sb)
    policy = PermissionPolicy(auto_approve=False)

    rejected = wrap_tool_with_permission(
        bash_tool, policy, approver=lambda _n, _a: False
    )
    assert "user rejected" in rejected(command="echo hi")

    approved = wrap_tool_with_permission(
        bash_tool, policy, approver=lambda _n, _a: True
    )
    assert "hi" in approved(command="echo hi")

    non_interactive = wrap_tool_with_permission(bash_tool, policy, approver=None)
    assert "without --auto-approve" in non_interactive(command="echo hi")


def test_persistent_local_sandbox_state_stderr_timeout_and_exit_recovery(
    tmp_path: Path,
) -> None:
    sub = tmp_path / "subdir"
    sub.mkdir()
    sb = LocalSandbox(
        workspace_root=tmp_path,
        allow_outside_workspace=True,
        persistent=True,
    )
    try:
        # 1. cd and export persist across calls
        r1 = sb.run("export MAV_TEST_VAR=42 && cd subdir")
        assert r1.exit_code == 0

        r2 = sb.run('echo "$MAV_TEST_VAR" && pwd && echo warn_msg >&2')
        assert r2.exit_code == 0
        assert "42" in r2.stdout
        assert "subdir" in r2.stdout
        assert "warn_msg" in r2.stderr

        # 2. Non-zero exit code preserves session
        r3 = sb.run("false")
        assert r3.exit_code == 1
        assert sb.run('echo "$MAV_TEST_VAR"').stdout == "42"

        # 3. Timeout kills hung command and next call recovers cleanly
        r_to = sb.run("sleep 5", timeout_seconds=1)
        assert r_to.timed_out is True
        assert r_to.exit_code == 124
        assert sb.run("echo recovered").stdout == "recovered"

        # 4. Explicit shell `exit` cleanly respawns on next call
        r_ex = sb.run("exit 7")
        assert r_ex.exit_code == 7
        assert sb.run("echo alive").stdout == "alive"
    finally:
        sb.close()


def test_f210_local_sandbox_stop_between_popen_and_register_is_not_lost(
    tmp_path: Path,
    monkeypatch,
) -> None:
    import subprocess
    import threading
    import time

    sb = LocalSandbox(workspace_root=tmp_path)
    orig_popen = subprocess.Popen
    popen_returned = threading.Event()
    cancel_finished = threading.Event()
    spawned: list[subprocess.Popen[str]] = []

    def delayed_popen(*args, **kwargs):
        proc = orig_popen(*args, **kwargs)
        spawned.append(proc)
        popen_returned.set()
        # Hold right between Popen returning and LocalSandbox.run registering _active_proc.
        assert cancel_finished.wait(timeout=5.0), "cancel_running was never called"
        return proc

    monkeypatch.setattr(subprocess, "Popen", delayed_popen)

    result_box: list[object] = []

    def _run_cmd() -> None:
        result_box.append(sb.run("sleep 30", timeout_seconds=30))

    t0 = time.monotonic()
    worker = threading.Thread(target=_run_cmd)
    worker.start()

    assert popen_returned.wait(timeout=5.0), "Popen did not start in time"
    killed = sb.cancel_running()
    cancel_finished.set()
    worker.join(timeout=5.0)
    elapsed = time.monotonic() - t0

    assert not worker.is_alive(), "run() hung instead of honouring Stop"
    assert elapsed < 5.0
    assert killed is True
    assert len(result_box) == 1
    res = result_box[0]
    assert res.exit_code == 137  # type: ignore[attr-defined]
    assert "cancelled" in res.stderr.lower()  # type: ignore[attr-defined]
    assert spawned and spawned[0].poll() is not None

    # Subsequent commands on the same sandbox must still work normally.
    monkeypatch.setattr(subprocess, "Popen", orig_popen)
    after = sb.run("echo still-works", timeout_seconds=10)
    assert after.exit_code == 0
    assert after.stdout == "still-works"


def test_f211_concurrent_stopped_commands_do_not_poison_next_command(
    tmp_path: Path,
) -> None:
    import threading
    import time

    sb = LocalSandbox(workspace_root=tmp_path)
    results: list[object] = [None, None]

    def _run_idx(idx: int) -> None:
        results[idx] = sb.run("sleep 30", timeout_seconds=30)

    t0 = threading.Thread(target=_run_idx, args=(0,))
    t1 = threading.Thread(target=_run_idx, args=(1,))
    t0.start()
    t1.start()

    # Wait until both processes are registered in _active_procs.
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        with sb._proc_lock:
            if len(sb._active_procs) == 2:
                break
        time.sleep(0.01)
    with sb._proc_lock:
        assert len(sb._active_procs) == 2

    assert sb.cancel_running() is True
    t0.join(timeout=5.0)
    t1.join(timeout=5.0)
    assert not t0.is_alive() and not t1.is_alive()
    for res in results:
        assert res is not None
        assert res.exit_code == 137  # type: ignore[attr-defined]
        assert "cancelled" in res.stderr.lower()  # type: ignore[attr-defined]

    # Next command must succeed with exit code 0 (never falsely reported as cancelled).
    next_res = sb.run("echo next-ok", timeout_seconds=10)
    assert next_res.exit_code == 0
    assert next_res.stdout == "next-ok"


def test_f211_stop_while_popen_fails_does_not_poison_next_command(
    tmp_path: Path,
    monkeypatch,
) -> None:
    import subprocess
    import threading

    sb = LocalSandbox(workspace_root=tmp_path)
    orig_popen = subprocess.Popen
    entered_popen = threading.Event()
    cancel_finished = threading.Event()

    def failing_popen(*_args, **_kwargs):
        entered_popen.set()
        assert cancel_finished.wait(timeout=5.0), "cancel_running was never called"
        raise OSError("spawn failed")

    monkeypatch.setattr(subprocess, "Popen", failing_popen)
    result_box: list[object] = []

    def _run_cmd() -> None:
        result_box.append(sb.run("echo fail", timeout_seconds=10))

    worker = threading.Thread(target=_run_cmd)
    worker.start()

    assert entered_popen.wait(timeout=5.0)
    assert sb.cancel_running() is True
    cancel_finished.set()
    worker.join(timeout=5.0)

    assert not worker.is_alive()
    assert len(result_box) == 1
    err_res = result_box[0]
    assert err_res.exit_code == 1  # type: ignore[attr-defined]
    assert "spawn failed" in err_res.stderr  # type: ignore[attr-defined]

    # Next command must succeed with exit code 0 (never falsely reported as cancelled).
    monkeypatch.setattr(subprocess, "Popen", orig_popen)
    next_res = sb.run("echo after-popen-error", timeout_seconds=10)
    assert next_res.exit_code == 0
    assert next_res.stdout == "after-popen-error"
