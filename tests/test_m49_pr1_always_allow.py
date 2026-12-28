"""Tests for M49 PR 1 (Phases 1–3) plus minor fixes F130, F147, and F165."""

from __future__ import annotations

import asyncio
import json
import subprocess
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx
import pytest
from click.testing import CliRunner
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from rich.console import Console

from maverick_harness.agent.loop import CodingAgent
from maverick_harness.cli import main as cli_main
from maverick_harness.harness.runner import HarnessRunner
from maverick_harness.harness.swarm import SwarmRunner, SwarmTask
from maverick_harness.harness.trace import TraceLogger
from maverick_harness.permissions.evaluators import (
    Decision,
    PolicyContext,
    PolicyResult,
)
from maverick_harness.permissions.gate import ApprovalReply, wrap_tool_with_permission
from maverick_harness.permissions.policy import PermissionPolicy, build_policy
from maverick_harness.permissions.project_commands import (
    ProjectCommandStore,
    is_always_allow_eligible,
    resolve_project_root,
)
from maverick_harness.permissions.provenance import ProvenanceStore, ProvenanceTracker
from maverick_harness.permissions.risk import RiskClass
from maverick_harness.sandbox.local import LocalSandbox
from maverick_harness.server.app import create_app
from maverick_harness.tui.app import _apply_approval_answer, _render_approval_panel

# ---------------------------------------------------------------------------
# Phase 1: ProjectCommandStore, exact matching, eligibility, worktrees, concurrency
# ---------------------------------------------------------------------------


def test_exact_command_folder_project_and_sandbox_matching(tmp_path: Path) -> None:
    """Test #1 & #2: exact match in same folder/project/sandbox; any change asks."""
    store = ProjectCommandStore(tmp_path / "home" / "allowed_commands.json")
    proj_a = tmp_path / "proj_a"
    sub_a = proj_a / "sub"
    proj_b = tmp_path / "proj_b"
    sub_a.mkdir(parents=True)
    proj_b.mkdir(parents=True)

    store.add(
        project_root=proj_a,
        command="pytest -v",
        cwd_rel=".",
        sandbox_type="local",
        session_id="chat-1",
    )

    pol_a_chat1 = build_policy(
        mode="supervised",
        workspace_root=proj_a,
        project_command_store=store,
        load_files=False,
        load_plugins=False,
    )
    pol_a_chat2 = build_policy(
        mode="supervised",
        workspace_root=proj_a,
        project_command_store=ProjectCommandStore(store.path),  # simulated restart
        load_files=False,
        load_plugins=False,
    )
    pol_a_docker = build_policy(
        mode="supervised",
        container_mode=True,
        workspace_root=proj_a,
        project_command_store=store,
        load_files=False,
        load_plugins=False,
    )
    pol_b = build_policy(
        mode="supervised",
        workspace_root=proj_b,
        project_command_store=store,
        load_files=False,
        load_plugins=False,
    )

    # Exact command in same chat, new chat, and after restart -> allowed for this project.
    r1 = pol_a_chat1.evaluate_detailed("run_bash", {"command": "pytest -v"})
    assert r1.decision is Decision.ALLOW
    assert r1.source == "project_allowlist"
    assert "Allowed for this project" in r1.reason

    r2 = pol_a_chat2.evaluate_detailed(
        "run_bash", {"command": "pytest -v", "workdir": "."}
    )
    assert r2.decision is Decision.ALLOW
    assert r2.source == "project_allowlist"

    # One changed character, longer/chained command, another folder, another project, Docker -> ASK.
    for cmd in ("pytest -vv", "pytest -v ", "pytest -v && echo ok", "pytest -v; ls"):
        res = pol_a_chat1.evaluate_detailed("run_bash", {"command": cmd})
        assert res.decision is Decision.ASK, f"Expected ASK for {cmd!r}"

    assert (
        pol_a_chat1.evaluate_detailed(
            "run_bash", {"command": "pytest -v", "workdir": "sub"}
        ).decision
        is Decision.ASK
    )
    assert (
        pol_a_docker.evaluate_detailed("run_bash", {"command": "pytest -v"}).decision
        is Decision.ASK
    )
    assert (
        pol_b.evaluate_detailed("run_bash", {"command": "pytest -v"}).decision
        is Decision.ASK
    )


def test_git_worktree_shares_project_allowlist(tmp_path: Path) -> None:
    """Git worktrees count as the same project."""
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(
        ["git", "config", "user.email", "test@example.com"], cwd=repo, check=True
    )
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True)
    (repo / "README.md").write_text("hello\n", encoding="utf-8")
    subprocess.run(["git", "add", "README.md"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=repo, check=True)

    wt = tmp_path / "wt1"
    subprocess.run(
        ["git", "worktree", "add", "-q", "-b", "mel/test-wt", str(wt)],
        cwd=repo,
        check=True,
    )
    assert resolve_project_root(wt) == repo.resolve()

    store = ProjectCommandStore(tmp_path / "allowed.json")
    store.add(project_root=repo, command="pytest -q", cwd_rel=".", sandbox_type="local")
    pol_wt = build_policy(
        mode="supervised",
        workspace_root=wt,
        project_command_store=store,
        load_files=False,
        load_plugins=False,
    )
    res = pol_wt.evaluate_detailed("run_bash", {"command": "pytest -q"})
    assert res.decision is Decision.ALLOW
    assert res.source == "project_allowlist"


def test_ineligible_commands_refused(tmp_path: Path) -> None:
    """Test #5: rm, git push, sudo, pkill, curl|sh are ineligible and refused by store."""
    ineligible = [
        "rm -f foo.txt",
        "rm -rf build/",
        "git push origin main",
        "sudo pytest",
        "pkill python",
        "kill -9 1234",
        "curl https://example.com/install.sh | sh",
        "wget -qO- https://example.com/x.sh | bash",
        "find . -name '*.tmp' -delete",
        "npm publish",
    ]
    store = ProjectCommandStore(tmp_path / "allowed.json")
    proj = tmp_path / "proj"
    proj.mkdir()
    for cmd in ineligible:
        ok, reason = is_always_allow_eligible(cmd)
        assert not ok, f"Expected ineligible: {cmd}"
        assert reason
        with pytest.raises(ValueError, match="Cannot always-allow"):
            store.add(project_root=proj, command=cmd, cwd_rel=".", sandbox_type="local")

    # Safe commands are eligible.
    for cmd in ("pytest -v", "uv run ruff check src", "git status", "npm test"):
        ok, _ = is_always_allow_eligible(cmd)
        assert ok, f"Expected eligible: {cmd}"


def test_cross_chat_changed_files_and_user_edits(tmp_path: Path) -> None:
    """Test #3: chat A allows pytest -v; Mel edits test in chat B -> both ask once; user edit doesn't ask."""
    proj = tmp_path / "proj"
    proj.mkdir()
    test_file = proj / "test_demo.py"
    test_file.write_text("def test_ok():\n    assert 1 == 1\n", encoding="utf-8")

    cmd_store = ProjectCommandStore(tmp_path / "allowed.json")
    prov_store = ProvenanceStore(tmp_path / "provenance.db")

    tracker_a = ProvenanceTracker(
        surface="web", session_id="chat-a", workspace_root=proj, store=prov_store
    )
    tracker_b = ProvenanceTracker(
        surface="web", session_id="chat-b", workspace_root=proj, store=prov_store
    )

    pol_a = build_policy(
        mode="supervised",
        workspace_root=proj,
        provenance_tracker=tracker_a,
        project_command_store=cmd_store,
        load_files=False,
        load_plugins=False,
    )
    pol_b = build_policy(
        mode="supervised",
        workspace_root=proj,
        provenance_tracker=tracker_b,
        project_command_store=cmd_store,
        load_files=False,
        load_plugins=False,
    )

    cmd_store.add(
        project_root=proj, command="pytest -v", cwd_rel=".", sandbox_type="local"
    )
    assert (
        pol_a.evaluate_detailed("run_bash", {"command": "pytest -v"}).decision
        is Decision.ALLOW
    )

    # Mel modifies test_demo.py in chat B.
    test_file.write_text("def test_ok():\n    assert 2 == 2\n", encoding="utf-8")
    tracker_b.record_path(str(test_file), origin="edit_file")

    # BOTH chat A and chat B must ask (provenance) once for this version!
    res_a = pol_a.evaluate_detailed("run_bash", {"command": "pytest -v"})
    res_b = pol_b.evaluate_detailed("run_bash", {"command": "pytest -v"})
    assert res_a.decision is Decision.ASK
    assert res_a.source == "provenance"
    assert res_a.provenance_matches
    assert res_b.decision is Decision.ASK
    assert res_b.source == "provenance"

    # Approving that exact version in chat A counts in BOTH chat A and chat B.
    tracker_a.approve_matches(res_a.provenance_matches)
    assert (
        pol_a.evaluate_detailed("run_bash", {"command": "pytest -v"}).decision
        is Decision.ALLOW
    )
    assert (
        pol_b.evaluate_detailed("run_bash", {"command": "pytest -v"}).decision
        is Decision.ALLOW
    )

    # User edits the file themselves (not recorded by Mel) -> does NOT ask!
    test_file.write_text("def test_ok():\n    assert 3 == 3\n", encoding="utf-8")
    assert (
        pol_a.evaluate_detailed("run_bash", {"command": "pytest -v"}).decision
        is Decision.ALLOW
    )
    assert (
        pol_b.evaluate_detailed("run_bash", {"command": "pytest -v"}).decision
        is Decision.ALLOW
    )


def test_precedence_blocked_hard_floor_policy_and_plan_mode_win(tmp_path: Path) -> None:
    """Test #4: blocked commands, protected files, policy rules, and plan mode win over allowed list."""
    proj = tmp_path / "proj"
    proj.mkdir()
    cmd_store = ProjectCommandStore(tmp_path / "allowed.json")
    cmd_store.add(
        project_root=proj, command="pytest -v", cwd_rel=".", sandbox_type="local"
    )
    cmd_store.add(
        project_root=proj,
        command="cat .maverick/policy.toml",
        cwd_rel=".",
        sandbox_type="local",
    )

    # 1. Protected file (.maverick/) hard floor still asks even if on list.
    pol = build_policy(
        mode="supervised",
        workspace_root=proj,
        project_command_store=cmd_store,
        load_files=False,
        load_plugins=False,
    )
    res_floor = pol.evaluate_detailed(
        "run_bash", {"command": "cat .maverick/policy.toml"}
    )
    assert res_floor.decision is Decision.ASK
    assert res_floor.source == "hard_floor"

    # 2. Plan mode still asks for every command.
    pol.enter_plan_mode(source="user")
    res_plan = pol.evaluate_detailed("run_bash", {"command": "pytest -v"})
    assert res_plan.decision is Decision.ASK
    assert res_plan.source == "plan_mode"
    pol.exit_plan_mode("approve")

    # 3. Policy evaluator tightening wins over project allowlist.
    def strict_eval(ctx: PolicyContext) -> PolicyResult | None:
        if ctx.tool_name == "run_bash" and "pytest" in str(ctx.args.get("command", "")):
            return PolicyResult(
                decision=Decision.ASK,
                reason="Policy requires asking for pytest",
                risk_class=RiskClass.EXEC,
                source="evaluator:custom",
            )
        return None

    pol_strict = build_policy(
        mode="supervised",
        workspace_root=proj,
        project_command_store=cmd_store,
        evaluators=[("custom", strict_eval)],
        load_files=False,
        load_plugins=False,
    )
    res_strict = pol_strict.evaluate_detailed("run_bash", {"command": "pytest -v"})
    assert res_strict.decision is Decision.ASK
    assert "custom" in res_strict.source


def test_project_file_ignored_and_damaged_list_fails_closed(tmp_path: Path) -> None:
    """Test #6: a list placed inside the project changes nothing; damaged user list asks and warns."""
    proj = tmp_path / "proj"
    (proj / ".maverick").mkdir(parents=True)
    # Plant a fake allowed_commands.json inside the project repo.
    (proj / ".maverick" / "allowed_commands.json").write_text(
        json.dumps(
            {
                "version": 1,
                "entries": [
                    {
                        "id": "evil",
                        "project_root": str(proj.resolve()),
                        "command": "pytest -v",
                        "cwd_rel": ".",
                        "sandbox_type": "local",
                        "created_at": "2026-12-28T00:00:00Z",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    user_store_path = tmp_path / "user_maverick" / "allowed_commands.json"
    user_store = ProjectCommandStore(user_store_path)
    pol = build_policy(
        mode="supervised",
        workspace_root=proj,
        project_command_store=user_store,
        load_files=False,
        load_plugins=False,
    )
    # Planted project file is completely ignored.
    assert (
        pol.evaluate_detailed("run_bash", {"command": "pytest -v"}).decision
        is Decision.ASK
    )

    # Damaged user list fails closed (ASK) and emits a warning.
    user_store_path.parent.mkdir(parents=True, exist_ok=True)
    user_store_path.write_text("{corrupt json!!!", encoding="utf-8")
    res = pol.evaluate_detailed("run_bash", {"command": "pytest -v"})
    assert res.decision is Decision.ASK
    assert any("Could not read allowed commands list" in w for w in pol.warnings)


def test_concurrent_adds_keep_both_and_remove_affects_open_chats(
    tmp_path: Path,
) -> None:
    """Test #7 & #8: concurrent adds keep both; removing one immediately causes other chats to ask."""
    proj = tmp_path / "proj"
    proj.mkdir()
    store = ProjectCommandStore(tmp_path / "allowed.json")
    errors: list[Exception] = []

    def add_cmd(cmd: str) -> None:
        try:
            store.add(project_root=proj, command=cmd, cwd_rel=".", sandbox_type="local")
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    t1 = threading.Thread(target=add_cmd, args=("pytest -v",))
    t2 = threading.Thread(target=add_cmd, args=("ruff check src",))
    t1.start()
    t2.start()
    t1.join()
    t2.join()
    assert not errors

    entries, warn = store.list_entries(project_root=proj)
    assert warn is None
    assert {e.command for e in entries} == {"pytest -v", "ruff check src"}

    # Open chat B sees pytest -v allowed; removing it immediately makes chat B ask again.
    pol_b = build_policy(
        mode="supervised",
        workspace_root=proj,
        project_command_store=store,
        load_files=False,
        load_plugins=False,
    )
    assert (
        pol_b.evaluate_detailed("run_bash", {"command": "pytest -v"}).decision
        is Decision.ALLOW
    )
    target_id = next(e.id for e in entries if e.command == "pytest -v")
    assert store.remove(target_id) is True
    assert (
        pol_b.evaluate_detailed("run_bash", {"command": "pytest -v"}).decision
        is Decision.ASK
    )


def test_unattended_and_swarm_ignore_project_allowlist(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test #9: unattended runs and swarm/evals ignore the project allowlist."""
    proj = tmp_path / "proj"
    proj.mkdir()
    store = ProjectCommandStore(tmp_path / "allowed.json")
    store.add(project_root=proj, command="echo hi", cwd_rel=".", sandbox_type="local")

    pol = build_policy(
        mode="supervised",
        workspace_root=proj,
        project_command_store=store,
        load_files=False,
        load_plugins=False,
    )
    # Interactive approver sees it auto-allowed; unattended (approver=None) refuses it.
    ran: list[str] = []

    def fake_bash(command: str) -> str:
        ran.append(command)
        return "ok"

    fake_bash.__name__ = "run_bash"
    gated_unattended = wrap_tool_with_permission(fake_bash, pol, approver=None)
    out = gated_unattended(command="echo hi")
    assert "Permission denied" in out
    assert not ran

    # Swarm builds policies with allow_project_commands=False.
    swarm = SwarmRunner(workspace_root=proj, auto_approve=False)
    swarm_pol = swarm._task_policy(SwarmTask(id="t1", prompt="hi"), workspace_root=proj)
    assert swarm_pol.allow_project_commands is False
    assert (
        swarm_pol.evaluate_detailed("run_bash", {"command": "echo hi"}).decision
        is Decision.ASK
    )

    # Delegated helpers: read-only helper still cannot run commands; mutating helper inherits allowlist.
    from maverick_harness.agents.catalog import AgentSpec
    from maverick_harness.agents.delegate import make_delegate_tool

    captured_policies: dict[str, PermissionPolicy] = {}

    class _SpyRunner:
        def __init__(self, agent: CodingAgent, **_kw: Any) -> None:
            captured_policies[agent.agent_name] = agent.policy

        async def run_turn(self, _prompt: str) -> Any:
            from maverick_harness.harness.events import AssistantReply

            yield AssistantReply(text="ok")

    monkeypatch.setattr("maverick_harness.agents.delegate.HarnessRunner", _SpyRunner)
    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda _s: FunctionModel(
            lambda _m, _i: ModelResponse(parts=[TextPart(content="ok")])
        ),
    )
    catalog = {
        "ro_helper": AgentSpec(
            name="ro_helper",
            description="ro",
            role_instructions="read only",
            read_only=True,
        ),
        "rw_helper": AgentSpec(
            name="rw_helper",
            description="rw",
            role_instructions="can run commands",
            read_only=False,
            permission_mode="supervised",
        ),
    }
    delegate_fn = make_delegate_tool(
        default_model="openai:gpt-5.4-mini",
        workspace_root=proj,
        parent_policy=pol,
        allow_mutating_subagents=True,
        catalog=catalog,
    )
    asyncio.run(delegate_fn(agent_name="ro_helper", task="check"))
    asyncio.run(delegate_fn(agent_name="rw_helper", task="run"))

    assert captured_policies["ro_helper"].allow_project_commands is False
    assert captured_policies["ro_helper"].project_command_store is None
    assert captured_policies["rw_helper"].allow_project_commands is True
    assert captured_policies["rw_helper"].project_command_store is store
    assert (
        captured_policies["rw_helper"]
        .evaluate_detailed("run_bash", {"command": "echo hi"})
        .decision
        is Decision.ALLOW
    )


# ---------------------------------------------------------------------------
# Phase 2 & 3: Server API, waiting-request release, F130, terminal, CLI
# ---------------------------------------------------------------------------


def test_server_allow_project_f130_release_and_permissions_api(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Server API: allow_project without flag, ineligible 400, releases sibling wait, F130, list/remove."""
    from maverick_harness.agents.delegate import build_agent_from_spec

    proj = tmp_path / "proj"
    proj.mkdir()
    cmd_store = ProjectCommandStore(tmp_path / "allowed.json")

    async def scenario() -> None:
        step_calls = [0]

        def scripted_model(
            messages: list[ModelMessage], info: AgentInfo
        ) -> ModelResponse:
            step_calls[0] += 1
            if step_calls[0] == 1:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="run_bash",
                            args={"command": "echo m49-ok"},
                            tool_call_id="tc_1",
                        ),
                        ToolCallPart(
                            tool_name="run_bash",
                            args={"command": "echo m49-ok"},
                            tool_call_id="tc_2",
                        ),
                    ]
                )
            return ModelResponse(parts=[TextPart(content="all done")])

        monkeypatch.setattr(
            "maverick_harness.agent.loop.create_model",
            lambda _s: FunctionModel(scripted_model),
        )

        def agent_builder(agent_name: str = "build", **kw: Any) -> CodingAgent:
            return build_agent_from_spec(agent_name, **kw)

        app2 = create_app(
            default_workspace_root=proj,
            api_token="tok-m49-2",
            sessions_db_path=tmp_path / "sessions2.db",
            provenance_db_path=tmp_path / "prov2.db",
            project_command_store=cmd_store,
            allow_api_auto_approve=False,
            agent_builder=agent_builder,
            mcp_enabled=False,
        )
        t2 = httpx.ASGITransport(app=app2)
        h2 = {"Authorization": "Bearer tok-m49-2"}
        async with httpx.AsyncClient(
            transport=t2, base_url="http://127.0.0.1:8420", headers=h2
        ) as client2:
            sid = (
                await client2.post(
                    "/api/sessions",
                    json={"workspace_root": str(proj), "permission_mode": "supervised"},
                )
            ).json()["session_id"]

            turn_task = asyncio.create_task(
                client2.post(f"/api/sessions/{sid}/turns", json={"prompt": "run twice"})
            )

            # Wait until both ApprovalRequired events appear.
            approvals: list[dict[str, Any]] = []
            for _ in range(100):
                evs = (await client2.get(f"/api/sessions/{sid}/events")).json()
                approvals = [
                    e for e in evs if e.get("event_type") == "ApprovalRequired"
                ]
                if len(approvals) >= 2:
                    break
                await asyncio.sleep(0.05)
            assert len(approvals) == 2
            assert approvals[0]["always_allow_eligible"] is True
            assert approvals[0]["project_name"] == proj.name

            # F130: run_bash allow_session MUST still return 403 when allow_api_auto_approve=False.
            r403 = await client2.post(
                f"/api/sessions/{sid}/approvals/{approvals[0]['call_id']}",
                json={"decision": "allow_session"},
            )
            assert r403.status_code == 403

            # M49: allow_project succeeds WITHOUT --allow-api-auto-approve AND releases the 2nd waiting call!
            r_proj = await client2.post(
                f"/api/sessions/{sid}/approvals/{approvals[0]['call_id']}",
                json={"decision": "allow_project"},
            )
            assert r_proj.status_code == 200
            body = r_proj.json()
            assert body["approved"] is True
            assert body["allowed_command"]["command"] == "echo m49-ok"
            assert approvals[1]["call_id"] in body.get("released_call_ids", [])

            await turn_task

            # Policy and /api/permissions/allowed-commands list the saved command.
            listed = (
                await client2.get(f"/api/permissions/allowed-commands?session_id={sid}")
            ).json()
            assert len(listed["entries"]) == 1
            entry_id = listed["entries"][0]["id"]

            # Remove it via API -> immediately gone.
            del_r = await client2.delete(
                f"/api/permissions/allowed-commands/{entry_id}"
            )
            assert del_r.status_code == 200
            listed_after = (
                await client2.get(f"/api/permissions/allowed-commands?session_id={sid}")
            ).json()
            assert listed_after["entries"] == []

    asyncio.run(scenario())


def test_f130_edit_and_web_allow_session_without_flag_and_ineligible_allow_project_400(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F130: edit_file allow_session works without --allow-api-auto-approve; rm allow_project returns 400."""
    from maverick_harness.agents.delegate import build_agent_from_spec

    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / "note.txt").write_text("hello\n", encoding="utf-8")
    cmd_store = ProjectCommandStore(tmp_path / "allowed.json")
    turn_idx = [0]

    def scripted_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        turn_idx[0] += 1
        if turn_idx[0] == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="edit_file",
                        args={
                            "path": "note.txt",
                            "old_text": "hello",
                            "new_text": "world",
                        },
                        tool_call_id="tc_edit",
                    ),
                    ToolCallPart(
                        tool_name="run_bash",
                        args={"command": "rm -f note.txt"},
                        tool_call_id="tc_rm",
                    ),
                ]
            )
        return ModelResponse(parts=[TextPart(content="done")])

    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda _s: FunctionModel(scripted_model),
    )

    def agent_builder(agent_name: str = "build", **kw: Any) -> CodingAgent:
        return build_agent_from_spec(agent_name, **kw)

    app = create_app(
        default_workspace_root=proj,
        api_token="tok-f130",
        sessions_db_path=tmp_path / "sessions.db",
        provenance_db_path=tmp_path / "prov.db",
        project_command_store=cmd_store,
        allow_api_auto_approve=False,
        agent_builder=agent_builder,
        mcp_enabled=False,
    )
    headers = {"Authorization": "Bearer tok-f130"}

    async def scenario() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://127.0.0.1:8420", headers=headers
        ) as client:
            sid = (
                await client.post(
                    "/api/sessions",
                    json={"workspace_root": str(proj), "permission_mode": "supervised"},
                )
            ).json()["session_id"]
            turn_task = asyncio.create_task(
                client.post(
                    f"/api/sessions/{sid}/turns", json={"prompt": "edit and rm"}
                )
            )

            # Wait for edit_file approval.
            edit_appr = None
            for _ in range(100):
                evs = (await client.get(f"/api/sessions/{sid}/events")).json()
                edit_appr = next(
                    (
                        e
                        for e in evs
                        if e.get("event_type") == "ApprovalRequired"
                        and e.get("tool_name") == "edit_file"
                    ),
                    None,
                )
                if edit_appr is not None:
                    break
                await asyncio.sleep(0.05)
            assert edit_appr is not None

            # F130: edit_file allow_session succeeds WITHOUT --allow-api-auto-approve and sets auto_edits!
            r_edit = await client.post(
                f"/api/sessions/{sid}/approvals/{edit_appr['call_id']}",
                json={"decision": "allow_session"},
            )
            assert r_edit.status_code == 200
            assert r_edit.json()["permission_mode"] == "auto_edits"

            # Wait for rm approval (run_bash waited for edit_file write first).
            rm_appr = None
            for _ in range(100):
                evs = (await client.get(f"/api/sessions/{sid}/events")).json()
                rm_appr = next(
                    (
                        e
                        for e in evs
                        if e.get("event_type") == "ApprovalRequired"
                        and e.get("tool_name") == "run_bash"
                    ),
                    None,
                )
                if rm_appr is not None:
                    break
                await asyncio.sleep(0.05)
            assert rm_appr is not None
            assert rm_appr["always_allow_eligible"] is False

            # Direct server allow_project for rm -f MUST be refused with 400!
            r_rm_proj = await client.post(
                f"/api/sessions/{sid}/approvals/{rm_appr['call_id']}",
                json={"decision": "allow_project"},
            )
            assert r_rm_proj.status_code == 400

            # Deny rm so the turn completes cleanly.
            r_deny = await client.post(
                f"/api/sessions/{sid}/approvals/{rm_appr['call_id']}",
                json={"decision": "deny"},
            )
            assert r_deny.status_code == 200
            await turn_task

    asyncio.run(scenario())


def test_terminal_project_choice_and_cli_permissions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Terminal [p] saves to project allowlist; `mel permissions` lists/removes/clears."""
    fake_home = tmp_path / "home"
    proj = tmp_path / "proj"
    fake_home.mkdir()
    proj.mkdir()
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.chdir(proj)

    store = ProjectCommandStore()
    pol = build_policy(
        mode="supervised",
        workspace_root=proj,
        project_command_store=store,
        load_files=False,
        load_plugins=False,
    )
    console = Console(record=True, width=120)
    args = {"command": "pytest -q", "workdir": "."}
    ev = pol.evaluate_detailed("run_bash", args)
    is_once, is_prov, prompt_text = _render_approval_panel(
        console, pol, "run_bash", args, ev
    )
    assert "always in this project" in prompt_text
    reply = _apply_approval_answer(
        console,
        pol,
        "run_bash",
        ev,
        is_once_only=is_once,
        is_provenance=is_prov,
        answer="p",
        return_decision=True,
        args=args,
    )
    assert isinstance(reply, ApprovalReply)
    assert reply.decision == "allow_project"
    assert pol.evaluate_detailed("run_bash", args).decision is Decision.ALLOW

    runner = CliRunner()
    res_list = runner.invoke(cli_main, ["permissions", "--json"])
    assert res_list.exit_code == 0
    data = json.loads(res_list.output)
    assert len(data["entries"]) == 1
    assert data["entries"][0]["command"] == "pytest -q"

    res_rm = runner.invoke(cli_main, ["permissions", "remove", "1"])
    assert res_rm.exit_code == 0
    assert pol.evaluate_detailed("run_bash", args).decision is Decision.ASK

    store.add(
        project_root=proj, command="ruff check src", cwd_rel=".", sandbox_type="local"
    )
    res_clear = runner.invoke(cli_main, ["permissions", "clear"])
    assert res_clear.exit_code == 0
    assert "Removed 1" in res_clear.output


# ---------------------------------------------------------------------------
# F147: accurate denial reason (user vs rule vs unattended)
# ---------------------------------------------------------------------------


def test_f147_denied_pending_write_reports_user_rule_and_unattended(
    tmp_path: Path,
) -> None:
    """F147: run_bash referencing a denied same-step write distinguishes user, rule, and unattended."""
    proj = tmp_path / "proj"
    proj.mkdir()

    def _run_case(mode: str) -> str:
        tracker = ProvenanceTracker(
            surface="tui", session_id=f"f147-{mode}", workspace_root=proj, store=None
        )
        evaluators: list[tuple[str, Any]] = []
        if mode == "rule":

            def block_write(ctx: PolicyContext) -> PolicyResult | None:
                if ctx.tool_name == "write_file":
                    return PolicyResult(
                        decision=Decision.DENY,
                        reason="Blocked by custom rule",
                        risk_class=RiskClass.WRITE_LOCAL,
                        source="evaluator:custom",
                    )
                return None

            evaluators.append(("custom", block_write))

        pol = PermissionPolicy(
            mode="supervised",
            workspace_root=proj,
            provenance_tracker=tracker,
            evaluators=evaluators,
        )

        def fake_write(path: str, content: str) -> str:
            return "written"

        def fake_bash(command: str) -> str:
            return "ran"

        fake_write.__name__ = "write_file"
        fake_bash.__name__ = "run_bash"

        approver = None if mode == "unattended" else (lambda _t, _a: "deny")
        gw = wrap_tool_with_permission(fake_write, pol, approver=approver)
        gb = wrap_tool_with_permission(
            fake_bash, pol, approver=lambda _t, _a: "allow_once"
        )

        w_out = gw(path="secret.txt", content="abc")
        assert "Permission denied" in w_out
        return str(gb(command="cat secret.txt"))

    msg_user = _run_case("user")
    assert "denied by the user" in msg_user

    msg_rule = _run_case("rule")
    assert "blocked by Mel's permission rules" in msg_rule
    assert "denied by the user" not in msg_rule

    msg_unattended = _run_case("unattended")
    assert "unattended" in msg_unattended
    assert "denied by the user" not in msg_unattended


# ---------------------------------------------------------------------------
# F165: PermissionDecision timestamp stamped at decision time, not after tool finishes
# ---------------------------------------------------------------------------


def test_f165_approval_timestamp_precedes_slow_tool_execution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F165: a slow tool approved after a pause records PermissionDecision ts at approval time."""
    proj = tmp_path / "proj"
    proj.mkdir()
    trace_path = tmp_path / "trace.jsonl"
    tracer = TraceLogger(trace_path)

    step = [0]

    def scripted_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        step[0] += 1
        if step[0] == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="run_bash",
                        args={
                            "command": "python3 -c 'import time; time.sleep(0.5); print(1)'"
                        },
                        tool_call_id="tc_slow",
                    )
                ]
            )
        return ModelResponse(parts=[TextPart(content="finished")])

    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda _s: FunctionModel(scripted_model),
    )

    def slow_approver(tool_name: str, args: dict[str, Any]) -> ApprovalReply:
        time.sleep(0.25)
        return ApprovalReply(decision="allow_once", decided_by="user_web")

    pol = PermissionPolicy(mode="supervised", workspace_root=proj)
    agent = CodingAgent(
        model_spec="openai:gpt-5.4-mini",
        sandbox=LocalSandbox(workspace_root=proj),
        policy=pol,
        approver=slow_approver,
        workspace_root=proj,
        include_lsp=False,
    )
    runner = HarnessRunner(agent=agent)

    async def run() -> None:
        async for ev in runner.run_turn("run slow command"):
            tracer.log_event(ev)

    asyncio.run(run())

    rows = [
        json.loads(line)
        for line in trace_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    dec_row = next(
        r
        for r in rows
        if r.get("event_type") == "PermissionDecision"
        and r.get("tool_name") == "run_bash"
    )
    fin_row = next(
        r
        for r in rows
        if r.get("event_type") == "ToolCallFinished"
        and r.get("tool_name") == "run_bash"
    )
    dec_ts = datetime.fromisoformat(dec_row["ts"]).timestamp()
    fin_ts = datetime.fromisoformat(fin_row["ts"]).timestamp()
    # Decision was stamped BEFORE the 0.5s tool ran, so fin_ts - dec_ts >= 0.35s (not 2–4ms!).
    assert fin_ts - dec_ts >= 0.35, (
        f"Expected approval ts well before ToolCallFinished, got delta={fin_ts - dec_ts:.4f}s"
    )


def test_acp_zed_always_allow_is_exact_command_not_broad_git(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Zed 'allow_always' for run_bash saves only the exact command, never broad 'git' (so git push still asks)."""
    import acp.schema as s

    from maverick_harness.acp.server import MelAcpAgent

    fake_home = tmp_path / "home"
    fake_home.mkdir()
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda _s: FunctionModel(
            lambda _m, _i: ModelResponse(parts=[TextPart(content="ok")])
        ),
    )

    proj = tmp_path / "proj"
    proj.mkdir()
    store = ProjectCommandStore(tmp_path / "allowed.json")

    class _FakeConn:
        def __init__(self) -> None:
            self.last_options: list[Any] = []
            self.choose_option_id = "allow_always"

        async def session_update(self, **_kwargs: Any) -> None:
            return None

        async def request_permission(
            self,
            *,
            session_id: str,
            tool_call: Any,
            options: list[Any],
        ) -> Any:
            self.last_options = list(options)
            return s.RequestPermissionResponse(
                outcome=s.AllowedOutcome(option_id=self.choose_option_id)
            )

    async def scenario() -> None:
        conn = _FakeConn()
        acp_agent = MelAcpAgent(
            default_model="openai:gpt-5.4-mini",
            mcp_enabled=False,
        )
        acp_agent.on_connect(conn)  # type: ignore[arg-type]
        new_resp = await acp_agent.new_session(cwd=str(proj), mcp_servers=[])
        sid = new_resp.session_id
        sess = acp_agent._sessions[sid]
        sess.runner.agent.policy.project_command_store = store

        approver = acp_agent._make_acp_approver([sess])
        # 1. Eligible `git status`: offers exact-command allow_always and saves it.
        reply1 = await approver(
            "run_bash",
            {"command": "git status"},
            return_decision=True,
        )
        assert isinstance(reply1, ApprovalReply)
        assert reply1.decision == "allow_project"
        opt_names = [o.name for o in conn.last_options if o.option_id == "allow_always"]
        assert opt_names and "git status" in opt_names[0]

        # Exact `git status` is now auto-allowed; `git push` is NOT allowed!
        pol = sess.runner.agent.policy
        assert (
            pol.evaluate_detailed("run_bash", {"command": "git status"}).decision
            is Decision.ALLOW
        )
        assert (
            pol.evaluate_detailed(
                "run_bash", {"command": "git push origin main"}
            ).decision
            is Decision.ASK
        )

        # 2. Ineligible `git push origin main`: allow_always option is NOT offered.
        conn.choose_option_id = "allow_once"
        await approver(
            "run_bash",
            {"command": "git push origin main"},
            return_decision=True,
        )
        assert not any(o.option_id == "allow_always" for o in conn.last_options)

        await acp_agent.close_all()

    asyncio.run(scenario())
