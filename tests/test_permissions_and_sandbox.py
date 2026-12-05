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
