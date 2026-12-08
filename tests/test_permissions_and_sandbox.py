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
