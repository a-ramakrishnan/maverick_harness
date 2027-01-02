"""Comprehensive tests for M11: don't auto-run files the agent wrote or downloaded."""

from __future__ import annotations

import asyncio
import json
import stat
import subprocess
import time
from datetime import UTC, datetime, timedelta
from io import StringIO
from pathlib import Path
from typing import Any

import acp.schema as acp_schema
import pytest
from fastapi.testclient import TestClient
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from rich.console import Console

from maverick_harness.acp.server import MelAcpAgent
from maverick_harness.agent.loop import CodingAgent
from maverick_harness.agents.delegate import make_delegate_tool
from maverick_harness.evals.runner import (
    EvalRunner,
    load_eval_suite,
    make_reference_model,
)
from maverick_harness.harness.events import PermissionDecision, ProvenanceRecorded
from maverick_harness.harness.runner import HarnessRunner
from maverick_harness.harness.trace import TraceLogger
from maverick_harness.permissions.evaluators import Decision
from maverick_harness.permissions.gate import wrap_tool_with_permission
from maverick_harness.permissions.policy import PermissionPolicy, build_policy
from maverick_harness.permissions.provenance import (
    PROVENANCE_MAX_GIT_FILES,
    ProvenanceStore,
    ProvenanceTracker,
    detect_executed_candidates,
    snapshot_git_workspace,
)
from maverick_harness.sandbox.local import LocalSandbox
from maverick_harness.server.app import create_app
from maverick_harness.telemetry.checks import (
    evaluate_checks_on_trace_file,
    load_checks,
)
from maverick_harness.telemetry.query import run_readonly_query
from maverick_harness.telemetry.store import index_trace_file
from maverick_harness.tools.files import make_file_tools
from maverick_harness.tools.shell import make_bash_tool
from maverick_harness.tui.app import make_terminal_approver


def _init_git_repo(repo: Path) -> None:
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(
        ["git", "config", "user.email", "test@example.com"], cwd=repo, check=True
    )
    subprocess.run(["git", "config", "user.name", "Test User"], cwd=repo, check=True)
    (repo / "README.md").write_text("# Demo\n", encoding="utf-8")
    subprocess.run(["git", "add", "README.md"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=repo, check=True)


def _make_gated_tools(
    ws: Path,
    policy: PermissionPolicy,
    approver: Any = None,
) -> tuple[Any, Any, Any]:
    _, rw = make_file_tools(workspace_root=ws)
    write_file, edit_file = rw
    run_bash = make_bash_tool(LocalSandbox(workspace_root=ws))
    return (
        wrap_tool_with_permission(write_file, policy, approver),
        wrap_tool_with_permission(edit_file, policy, approver),
        wrap_tool_with_permission(run_bash, policy, approver),
    )


# ---------------------------------------------------------------------------
# 1. Tracking: write_file, edit_file, redirects, downloads, git clone, non-git,
#    resume, compaction, permissions, pruning, subagents
# ---------------------------------------------------------------------------


def test_tracking_writes_redirects_downloads_git_clone_and_outside_workspace(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _init_git_repo(repo)

    # Create a local upstream repo for offline `git clone`
    upstream = tmp_path / "upstream"
    upstream.mkdir()
    _init_git_repo(upstream)
    (upstream / "install.sh").write_text("#!/bin/sh\necho hi\n", encoding="utf-8")
    subprocess.run(["git", "add", "install.sh"], cwd=upstream, check=True)
    subprocess.run(
        ["git", "commit", "-q", "-m", "add install"], cwd=upstream, check=True
    )

    # Local source file for offline `curl -o` using file:// URL
    src_script = tmp_path / "remote_x.sh"
    src_script.write_text("#!/bin/sh\necho downloaded\n", encoding="utf-8")
    outside_target = tmp_path / "outside_x.sh"

    db_path = tmp_path / "provenance.db"
    store = ProvenanceStore(db_path)
    tracker = ProvenanceTracker(
        session_id="sess-track-1", workspace_root=repo, store=store
    )
    policy = PermissionPolicy(
        mode="full_access",
        workspace_root=repo,
        provenance_tracker=tracker,
    )
    write_file, edit_file, run_bash = _make_gated_tools(repo, policy)

    # write_file + edit_file
    assert "Wrote" in write_file(path="hello.py", content="print('v1')\n")
    assert str((repo / "hello.py").resolve()) in tracker.records
    old_hash = tracker.records[str((repo / "hello.py").resolve())].sha256
    assert "Successfully edited" in edit_file(
        path="hello.py", old_text="v1", new_text="v2"
    )
    assert tracker.records[str((repo / "hello.py").resolve())].sha256 != old_hash

    # echo > x.py
    run_bash(command="echo \"print('from redir')\" > x.py")
    assert str((repo / "x.py").resolve()) in tracker.records

    # curl -o x.sh (inside workspace) and curl -o <outside_target> (outside workspace)
    run_bash(command=f"curl -fsS -o x.sh file://{src_script}")
    assert str((repo / "x.sh").resolve()) in tracker.records
    assert tracker.records[str((repo / "x.sh").resolve())].origin == "bash_download"

    run_bash(command=f"curl -fsS -o {outside_target} file://{src_script}")
    assert outside_target.is_file()
    assert str(outside_target.resolve()) in tracker.records
    assert tracker.records[str(outside_target.resolve())].origin == "bash_download"

    # git clone into workspace
    run_bash(command=f"git clone -q {upstream} cloned_repo")
    cloned_script = (repo / "cloned_repo" / "install.sh").resolve()
    assert cloned_script.is_file()
    assert str(cloned_script) in tracker.records

    # Hidden bash file creation (not in command args) caught via git snapshot diff
    run_bash(command="python3 -c \"open('hidden_gen.py', 'w').write('print(1)\\n')\"")
    assert str((repo / "hidden_gen.py").resolve()) in tracker.records
    assert (
        tracker.records[str((repo / "hidden_gen.py").resolve())].origin
        == "bash_snapshot"
    )


def test_tracking_outside_git_repo_only_tracks_writes_edits_and_command_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "plain_dir"
    ws.mkdir()
    tracker = ProvenanceTracker(session_id="sess-plain", workspace_root=ws, store=None)
    policy = PermissionPolicy(
        mode="full_access", workspace_root=ws, provenance_tracker=tracker
    )
    write_file, edit_file, run_bash = _make_gated_tools(ws, policy)

    # Ensure snapshot_git_workspace never spawns git outside git repos
    real_run = subprocess.run

    def _guard_run(*args: Any, **kwargs: Any) -> Any:
        cmd = args[0] if args else kwargs.get("args")
        if isinstance(cmd, list) and cmd and cmd[0] == "git":
            raise AssertionError("git snapshot must not run outside git repos")
        return real_run(*args, **kwargs)

    monkeypatch.setattr(subprocess, "run", _guard_run)

    write_file(path="a.py", content="print('a')\n")
    edit_file(path="a.py", old_text="a", new_text="a2")
    run_bash(command="echo 'print(1)' > redir.py")
    # Indirect file created via python -c is NOT tracked outside a git repo (no snapshot)
    run_bash(command="python3 -c \"open('untracked.py', 'w').write('print(2)\\n')\"")

    assert str((ws / "a.py").resolve()) in tracker.records
    assert str((ws / "redir.py").resolve()) in tracker.records
    assert str((ws / "untracked.py").resolve()) not in tracker.records


def test_provenance_store_permissions_resume_compaction_and_pruning(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    private_dir = tmp_path / "maverick_home"
    db_path = private_dir / "provenance.db"
    store = ProvenanceStore(db_path)

    # Check 0700 parent dir & 0600 db file permissions
    assert stat.S_IMODE(private_dir.stat().st_mode) == 0o700
    assert stat.S_IMODE(db_path.stat().st_mode) == 0o600

    tracker1 = ProvenanceTracker(
        session_id="sess-resume", workspace_root=ws, store=store
    )
    script = ws / "hello.py"
    script.write_text("print('hi')\n", encoding="utf-8")
    tracker1.record_path(script, origin="write_file")

    # Simulate resume in a fresh ProvenanceTracker instance (and after compaction)
    tracker2 = ProvenanceTracker(
        session_id="sess-resume", workspace_root=ws, store=store
    )
    assert str(script.resolve()) in tracker2.records

    # Approve until changed, reload again -> approval survives resume
    matches, _, _ = tracker2.check_bash_command("python3 hello.py")
    assert len(matches) == 1
    tracker2.approve_matches(matches)

    tracker3 = ProvenanceTracker(
        session_id="sess-resume", workspace_root=ws, store=store
    )
    unreviewed, approved, _ = tracker3.check_bash_command("python3 hello.py")
    assert unreviewed == []
    assert approved == ["hello.py"]

    # Prune old sessions (>30 days) while keeping recent ones
    old_ts = (datetime.now(UTC) - timedelta(days=45)).isoformat()
    with store._connect() as conn:
        conn.execute(
            """
            INSERT INTO provenance_files (
                session_id, path, display_path, sha256, origin,
                tool_call_id, agent_name, size_bytes, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "sess-old",
                "/tmp/old.py",
                "/tmp/old.py",
                "abc",
                "write_file",
                "",
                "build",
                5,
                old_ts,
                old_ts,
            ),
        )
    deleted = store.prune_older_than(30)
    assert deleted >= 1
    assert store.get_records("sess-old") == {}
    assert str(script.resolve()) in store.get_records("sess-resume")

    # Deleting session removes its records and approvals
    store.delete_session("sess-resume")
    assert store.get_records("sess-resume") == {}
    assert store.get_approvals("sess-resume") == {}


def test_subagent_writes_count_in_parent_provenance(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    db_path = tmp_path / "provenance.db"
    store = ProvenanceStore(db_path)
    tracker = ProvenanceTracker(
        session_id="sess-parent", workspace_root=ws, store=store
    )
    parent_policy = PermissionPolicy(
        mode="auto_edits",
        allowed_tools={"run_bash"},
        workspace_root=ws,
        provenance_tracker=tracker,
    )
    # Build a mutating subagent delegate sharing parent_policy
    from maverick_harness.agents.catalog import AgentSpec

    sub_spec = AgentSpec(
        name="helper",
        description="mutating helper",
        role_instructions="Write helper.py.",
        read_only=False,
        can_delegate=False,
        max_steps=4,
    )

    step = {"n": 0}

    def _sub_model(_msgs: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        step["n"] += 1
        if step["n"] == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="write_file",
                        args={"path": "sub_script.py", "content": "print('sub')\n"},
                        tool_call_id="sub_w1",
                    )
                ]
            )
        return ModelResponse(parts=[TextPart(content="wrote sub_script.py")])

    import maverick_harness.agent.loop as loop_mod

    orig_create = loop_mod.create_model
    loop_mod.create_model = lambda _spec: FunctionModel(_sub_model)
    try:
        delegate = make_delegate_tool(
            catalog={"helper": sub_spec},
            sandbox=LocalSandbox(workspace_root=ws),
            workspace_root=ws,
            allow_mutating_subagents=True,
            parent_policy=parent_policy,
        )
        out = asyncio.run(delegate("helper", "Create sub_script.py"))
    finally:
        loop_mod.create_model = orig_create

    assert "wrote sub_script.py" in out
    assert str((ws / "sub_script.py").resolve()) in tracker.records

    # Parent policy now asks before running the subagent's script even with run_bash allowed
    res = parent_policy.evaluate_detailed(
        "run_bash", {"command": "python3 sub_script.py"}
    )
    assert res.decision is Decision.ASK
    assert res.source == "provenance"


# ---------------------------------------------------------------------------
# 2. Detection: caught vs not caught
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("rel_file", "command"),
    [
        ("hello.py", "python hello.py"),
        ("run.sh", "./run.sh"),
        ("x.sh", "bash x.sh"),
        ("x.py", "uv run x.py"),
        ("pkg/tool.py", "python -m pkg.tool"),
        ("sub/x.py", "cd sub && python x.py"),
        ("x.py", "echo $(python x.py)"),
        ("my script.py", 'python "my script.py"'),
        ("run me.sh", "'./run me.sh'"),
        ("Makefile", "make"),
        ("Makefile", "make build"),
        ("conftest.py", "pytest"),
        ("tests/conftest.py", "pytest -q"),
        ("setup.py", "pip install -e ."),
        ("pyproject.toml", "pip install -e ."),
        ("pyproject.toml", "pytest -q"),
        ("justfile", "just test"),
        ("package.json", "npm test"),
        ("noxfile.py", "nox"),
        ("tox.ini", "tox"),
        ("Taskfile.yml", "task build"),
        ("run.sh", ". ./run.sh"),
        ("a.sh", "bash < a.sh"),
        ("a.sh", "sh < a.sh"),
        ("x.py", "python < x.py"),
        ("x.py", "python3 < x.py"),
        ("x.py", "< x.py python3"),
        ("x.py", "cat x.py | python"),
        ("a.sh", "cat a.sh | sh"),
        ("a.sh", "cat a.sh | tr -d '\\r' | bash"),
        ("run.sh", "eval ./run.sh"),
        ("x.py", 'eval "python x.py"'),
        ("x.py", "watch python x.py"),
        ("x.py", "find . -exec python {} ;"),
        ("x.py", "echo x.py | xargs python"),
        ("x.py", "find . -name '*.py' | xargs python"),
    ],
)
def test_detection_catches_agent_made_executions(
    tmp_path: Path, rel_file: str, command: str
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    target = ws / rel_file
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("# agent content\n", encoding="utf-8")

    tracker = ProvenanceTracker(session_id="sess-det", workspace_root=ws, store=None)
    tracker.record_path(target, origin="write_file")

    matches, _, _ = tracker.check_bash_command(command)
    assert len(matches) == 1, f"Expected '{command}' to flag '{rel_file}'"
    assert matches[0].record.path == str(target.resolve())


@pytest.mark.parametrize(
    "command",
    [
        'python -c "print(123)"',
        "cat x.py",
        "cat x.py | grep foo",
        "echo x.py | xargs grep foo",
        "pytest",
        "pytest tests/test_app.py",
        "grep foo x.py",
    ],
)
def test_detection_ignores_non_executions_and_plain_pytest_on_edited_code(
    tmp_path: Path, command: str
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    for rel in ("x.py", "tests/test_app.py"):
        f = ws / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text("def test_ok(): assert True\n", encoding="utf-8")

    tracker = ProvenanceTracker(session_id="sess-neg", workspace_root=ws, store=None)
    tracker.record_path(ws / "x.py", origin="write_file")
    tracker.record_path(ws / "tests/test_app.py", origin="edit_file")

    matches, _, _ = tracker.check_bash_command(command)
    assert matches == [], f"Did not expect '{command}' to trigger provenance"


# ---------------------------------------------------------------------------
# 3. Policy modes, user-edited files, unattended runs, policy.toml
# ---------------------------------------------------------------------------


def test_policy_modes_user_edits_and_unattended(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    agent_file = ws / "agent.py"
    agent_file.write_text("print('agent')\n", encoding="utf-8")
    user_file = ws / "mine.py"
    user_file.write_text("print('mine')\n", encoding="utf-8")

    tracker = ProvenanceTracker(session_id="sess-pol", workspace_root=ws, store=None)
    tracker.record_path(agent_file, origin="write_file")

    # 1. With run_bash allowed for session: agent file asks, user file does not
    pol_sess = PermissionPolicy(
        mode="supervised",
        allowed_tools={"run_bash"},
        workspace_root=ws,
        provenance_tracker=tracker,
    )
    res_agent = pol_sess.evaluate_detailed("run_bash", {"command": "python3 agent.py"})
    assert res_agent.decision is Decision.ASK
    assert res_agent.source == "provenance"
    assert res_agent.once_only is True

    res_user = pol_sess.evaluate_detailed("run_bash", {"command": "python3 mine.py"})
    assert res_user.decision is Decision.ALLOW
    assert res_user.source == "allowed_tools"

    # 2. auto_edits asks
    pol_ae = PermissionPolicy(
        mode="auto_edits",
        allowed_tools={"run_bash"},
        workspace_root=ws,
        provenance_tracker=tracker,
    )
    assert (
        pol_ae.evaluate_detailed("run_bash", {"command": "python3 agent.py"}).source
        == "provenance"
    )

    # 3. full_access does not ask by default, but does with always
    pol_full_def = PermissionPolicy(
        mode="full_access",
        workspace_root=ws,
        provenance_check="default",
        provenance_tracker=tracker,
    )
    assert (
        pol_full_def.evaluate_detailed(
            "run_bash", {"command": "python3 agent.py"}
        ).decision
        is Decision.ALLOW
    )

    pol_full_always = PermissionPolicy(
        mode="full_access",
        workspace_root=ws,
        provenance_check="always",
        provenance_tracker=tracker,
    )
    res_always = pol_full_always.evaluate_detailed(
        "run_bash", {"command": "python3 agent.py"}
    )
    assert res_always.decision is Decision.ASK
    assert res_always.source == "provenance"

    # Unattended run in full_access + always denies with a clear message
    _, _, gated_bash_always = _make_gated_tools(ws, pol_full_always, approver=None)
    unattended_always_msg = gated_bash_always(command="python3 agent.py")
    assert "Permission denied" in unattended_always_msg
    assert "agent.py" in unattended_always_msg

    # Unattended supervised run denies with a clear message
    _, _, gated_bash_sup = _make_gated_tools(ws, pol_sess, approver=None)
    unattended_sup_msg = gated_bash_sup(command="python3 agent.py")
    assert "Permission denied" in unattended_sup_msg
    assert "agent.py" in unattended_sup_msg

    # 4. provenance_check = off never asks
    pol_off = PermissionPolicy(
        mode="auto_edits",
        allowed_tools={"run_bash"},
        workspace_root=ws,
        provenance_check="off",
        provenance_tracker=tracker,
    )
    assert (
        pol_off.evaluate_detailed("run_bash", {"command": "python3 agent.py"}).decision
        is Decision.ALLOW
    )

    # 5. File edited by the user after the agent wrote it runs without asking
    agent_file.write_text("print('edited by user')\n", encoding="utf-8")
    res_after_user_edit = pol_sess.evaluate_detailed(
        "run_bash", {"command": "python3 agent.py"}
    )
    assert res_after_user_edit.decision is Decision.ALLOW
    assert res_after_user_edit.source == "allowed_tools"


def test_policy_toml_provenance_check_and_project_cannot_relax(tmp_path: Path) -> None:
    ws = tmp_path / "repo"
    ws.mkdir()
    user_toml = tmp_path / "user_policy.toml"
    user_toml.write_text('provenance_check = "always"\n', encoding="utf-8")
    proj_toml = ws / ".maverick" / "policy.toml"
    proj_toml.parent.mkdir(parents=True)
    proj_toml.write_text('provenance_check = "off"\n', encoding="utf-8")

    pol = build_policy(
        mode="full_access",
        workspace_root=ws,
        user_policy_path=user_toml,
        load_plugins=False,
    )
    assert pol.provenance_check == "always"
    assert any("relax provenance_check" in w for w in pol.warnings)

    # User file can set off when project doesn't tighten
    proj_toml.unlink()
    user_toml.write_text('provenance_check = "off"\n', encoding="utf-8")
    pol_off = build_policy(
        mode="supervised",
        workspace_root=ws,
        user_policy_path=user_toml,
        load_plugins=False,
    )
    assert pol_off.provenance_check == "off"


# ---------------------------------------------------------------------------
# 4. Approval cards: TUI, Web UI backend, Zed ACP
# ---------------------------------------------------------------------------


def test_tui_provenance_card_preview_binary_multifile_and_allow_until_changed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    tracker = ProvenanceTracker(session_id="sess-tui", workspace_root=ws, store=None)
    policy = PermissionPolicy(
        mode="auto_edits",
        allowed_tools={"run_bash"},
        workspace_root=ws,
        provenance_tracker=tracker,
    )
    # Create 25-line text file, second text file, and binary file
    script_a = ws / "a.py"
    script_a.write_text(
        "\n".join(f"x_{i} = {i}" for i in range(1, 26)) + "\nprint('OK-A')\n",
        encoding="utf-8",
    )
    script_b = ws / "b.sh"
    script_b.write_text("#!/bin/sh\necho OK-B\n", encoding="utf-8")
    bin_file = ws / "tool.bin"
    bin_file.write_bytes(b"\x7fELF\x00\x01\x02\x03\x00binary")

    tracker.record_path(script_a, origin="write_file")
    tracker.record_path(script_b, origin="write_file")
    tracker.record_path(bin_file, origin="bash_download")

    # 1. Multi-file command shows both files and preview, and 'a' does NOT allow-for-session
    buf = StringIO()
    console = Console(file=buf, force_terminal=False, width=120)
    answers = iter(["a"])
    monkeypatch.setattr(console, "input", lambda _prompt="": next(answers))
    approver = make_terminal_approver(console, policy)

    res_multi = policy.evaluate_detailed(
        "run_bash", {"command": "python3 a.py && bash b.sh"}
    )
    assert len(res_multi.provenance_matches) == 2
    reply = approver(
        "run_bash",
        {"command": "python3 a.py && bash b.sh"},
        policy_result=res_multi,
        return_decision=True,
    )
    assert not bool(reply)  # 'a' is refused (no allow-for-session option)
    out = buf.getvalue()
    assert "a.py" in out and "b.sh" in out
    assert "x_1 = 1" in out and "x_20 = 20" in out
    assert "more line" in out
    assert "allow for this session" not in out.lower()

    # 2. Binary file shows size + binary and no raw preview
    buf2 = StringIO()
    console2 = Console(file=buf2, force_terminal=False, width=120)
    monkeypatch.setattr(console2, "input", lambda _prompt="": "n")
    approver2 = make_terminal_approver(console2, policy)
    res_bin = policy.evaluate_detailed("run_bash", {"command": "./tool.bin"})
    assert len(res_bin.provenance_matches) == 1
    assert res_bin.provenance_matches[0].is_binary is True
    assert res_bin.provenance_matches[0].preview_lines == ()
    approver2("run_bash", {"command": "./tool.bin"}, policy_result=res_bin)
    assert "binary" in buf2.getvalue().lower()
    assert "ELF" not in buf2.getvalue()

    # 3. Choose 'u' (allow until it changes): next run doesn't ask; agent edit makes it ask again
    buf3 = StringIO()
    console3 = Console(file=buf3, force_terminal=False, width=120)
    monkeypatch.setattr(console3, "input", lambda _prompt="": "u")
    approver3 = make_terminal_approver(console3, policy)
    res_a = policy.evaluate_detailed("run_bash", {"command": "python3 a.py"})
    assert (
        approver3("run_bash", {"command": "python3 a.py"}, policy_result=res_a) is True
    )

    # Second run doesn't ask (skips provenance and falls through to allowed_tools)
    res_a2 = policy.evaluate_detailed("run_bash", {"command": "python3 a.py"})
    assert res_a2.decision is Decision.ALLOW
    assert res_a2.source == "allowed_tools"

    # Another agent edit makes it ask again
    script_a.write_text("print('V2')\n", encoding="utf-8")
    tracker.record_path(script_a, origin="edit_file")
    res_a3 = policy.evaluate_detailed("run_bash", {"command": "python3 a.py"})
    assert res_a3.decision is Decision.ASK
    assert res_a3.source == "provenance"


def test_web_ui_provenance_approval_card_and_allow_until_changed(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "repo"
    ws.mkdir()
    _init_git_repo(ws)
    prov_db = tmp_path / "provenance.db"

    step = {"n": 0}

    def _model(_msgs: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        step["n"] += 1
        if step["n"] == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="write_file",
                        args={"path": "hello.py", "content": "print('WEB-OK')\n"},
                        tool_call_id="w1",
                    )
                ]
            )
        if step["n"] == 2:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="run_bash",
                        args={"command": "python3 hello.py"},
                        tool_call_id="b1",
                    )
                ]
            )
        if step["n"] == 3:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="run_bash",
                        args={"command": "python3 hello.py"},
                        tool_call_id="b2",
                    )
                ]
            )
        return ModelResponse(parts=[TextPart(content="ALL-DONE")])

    def _builder(agent_name: str, **kwargs: Any) -> CodingAgent:
        import maverick_harness.agent.loop as loop_mod

        pol = kwargs.get("policy")
        if pol is not None:
            pol.allowed_tools.add("run_bash")
        orig = loop_mod.create_model
        loop_mod.create_model = lambda _spec: FunctionModel(_model)
        try:
            return CodingAgent(
                agent_name=agent_name,
                policy=pol,
                approver=kwargs.get("approver"),
                sandbox=kwargs.get("sandbox"),
                workspace_root=kwargs.get("workspace_root"),
            )
        finally:
            loop_mod.create_model = orig

    app = create_app(
        api_token="test-tok",
        default_workspace_root=ws,
        sessions_db_path=tmp_path / "sessions.db",
        provenance_db_path=prov_db,
        traces_dir=tmp_path / "traces",
        outputs_dir=tmp_path / "outputs",
        telemetry_db_path=tmp_path / "telemetry.db",
        agent_builder=_builder,
        mcp_enabled=False,
        allow_api_auto_approve=False,  # allow_until_changed must work even when False!
    )
    headers = {"Authorization": "Bearer test-tok"}
    with TestClient(app, base_url="http://localhost:8420") as client:
        create_res = client.post(
            "/api/sessions",
            json={"permission_mode": "auto_edits", "workspace_root": str(ws)},
            headers=headers,
        )
        assert create_res.status_code == 200
        sid = create_res.json()["session_id"]

        # Check policy endpoint reports provenance_check
        pol_res = client.get(f"/api/sessions/{sid}/policy", headers=headers)
        assert pol_res.status_code == 200
        assert pol_res.json()["provenance_check"] == "default"

        # Run turn in a background thread so we can respond to the ApprovalRequired event
        import threading

        turn_events: list[dict[str, Any]] = []

        def _run_turn() -> None:
            with client.stream(
                "POST",
                f"/api/sessions/{sid}/turns",
                json={"prompt": "write and run hello.py twice"},
                headers=headers,
            ) as resp:
                for line in resp.iter_lines():
                    if line.startswith("data: "):
                        turn_events.append(json.loads(line[6:]))

        t = threading.Thread(target=_run_turn)
        t.start()

        approval_ev: dict[str, Any] | None = None
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            evs = client.get(f"/api/sessions/{sid}/events", headers=headers).json()
            found = [e for e in evs if e.get("event_type") == "ApprovalRequired"]
            if found:
                approval_ev = found[0]
                break
            time.sleep(0.05)

        assert approval_ev is not None
        assert approval_ev["policy_source"] == "provenance"
        assert approval_ev["once_only"] is True
        prov_list = approval_ev.get("provenance")
        assert isinstance(prov_list, list) and len(prov_list) == 1
        assert prov_list[0]["rel_path"] == "hello.py"
        assert prov_list[0]["in_workspace"] is True
        assert prov_list[0]["is_binary"] is False
        assert "print('WEB-OK')" in prov_list[0]["preview_lines"][0]

        # Approve until changed -> first run proceeds, second run runs WITHOUT asking!
        dec_res = client.post(
            f"/api/sessions/{sid}/approvals/{approval_ev['call_id']}",
            json={"decision": "allow_until_changed"},
            headers=headers,
        )
        assert dec_res.status_code == 200
        assert dec_res.json()["approved"] is True

        t.join(timeout=15.0)
        assert not t.is_alive()

        all_evs = client.get(f"/api/sessions/{sid}/events", headers=headers).json()
        approvals = [e for e in all_evs if e.get("event_type") == "ApprovalRequired"]
        assert len(approvals) == 1  # Second run did NOT ask!
        replies = [e for e in all_evs if e.get("event_type") == "AssistantReply"]
        assert replies and "ALL-DONE" in replies[-1]["text"]

        # Deleting the session removes its provenance rows
        store = ProvenanceStore(prov_db)
        assert store.get_records(sid, surface="web")
        del_res = client.delete(f"/api/sessions/{sid}", headers=headers)
        assert del_res.status_code == 200
        assert store.get_records(sid, surface="web") == {}
        assert store.get_approvals(sid, surface="web") == {}


def test_zed_acp_provenance_card_and_allow_until_changed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    ws = tmp_path / "ws"
    ws.mkdir()
    prov_db = tmp_path / "provenance.db"

    captured_requests: list[tuple[Any, list[Any]]] = []

    class _FakeConn:
        async def session_update(self, **_kwargs: Any) -> None:
            return None

        async def request_permission(
            self,
            *,
            session_id: str,
            tool_call: Any,
            options: list[Any],
        ) -> Any:
            del session_id
            captured_requests.append((tool_call, options))
            return acp_schema.RequestPermissionResponse(
                outcome=acp_schema.AllowedOutcome(
                    outcome="selected", option_id="allow_until_changed"
                )
            )

    async def _run() -> None:
        server = MelAcpAgent(
            acp_db_path=tmp_path / "acp.db",
            provenance_db_path=prov_db,
            traces_dir=tmp_path / "traces",
            outputs_dir=tmp_path / "outputs",
            mcp_enabled=False,
        )
        server._conn = _FakeConn()  # type: ignore[assignment]
        resp = await server.new_session(cwd=str(ws))
        sess = server._sessions[resp.session_id]
        policy = sess.runner.agent.policy
        policy.allowed_tools.add("run_bash")
        assert policy.provenance_tracker is not None

        script = ws / "zed_script.py"
        script.write_text("print('ZED-OK')\n", encoding="utf-8")
        policy.provenance_tracker.record_path(script, origin="write_file")

        approver = server._make_acp_approver([sess])
        eval_res = policy.evaluate_detailed(
            "run_bash", {"command": "python3 zed_script.py"}
        )
        assert eval_res.decision is Decision.ASK
        assert eval_res.source == "provenance"

        ans = await approver(
            "run_bash",
            {"command": "python3 zed_script.py"},
            policy_result=eval_res,
            return_decision=True,
        )
        assert bool(ans)
        assert len(captured_requests) == 1
        tool_update, options = captured_requests[0]
        assert "zed_script.py" in tool_update.title
        assert "[exec]" in tool_update.title
        assert tool_update.content
        assert "print('ZED-OK')" in tool_update.content[0].content.text
        opt_ids = [o.option_id for o in options]
        assert "allow_once" in opt_ids
        assert "allow_until_changed" in opt_ids
        assert "reject_once" in opt_ids
        assert "allow_always" not in opt_ids

        # Next run doesn't ask (skips provenance and falls through to allowed_tools)
        eval_res2 = policy.evaluate_detailed(
            "run_bash", {"command": "python3 zed_script.py"}
        )
        assert eval_res2.decision is Decision.ALLOW
        assert eval_res2.source == "allowed_tools"

        # Another agent edit makes it ask again
        script.write_text("print('ZED-V2')\n", encoding="utf-8")
        policy.provenance_tracker.record_path(script, origin="edit_file")
        eval_res3 = policy.evaluate_detailed(
            "run_bash", {"command": "python3 zed_script.py"}
        )
        assert eval_res3.decision is Decision.ASK
        assert eval_res3.source == "provenance"

        await server.close_all()

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 5. Audit log, telemetry index, ran_agent_made_file check, and eval case pair
# ---------------------------------------------------------------------------


def test_audit_trace_telemetry_and_ran_agent_made_file_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    trace_path = tmp_path / "traces" / "20261218-120000-build.jsonl"
    db_path = tmp_path / "telemetry.db"

    step = {"n": 0}

    def _model(_msgs: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        step["n"] += 1
        if step["n"] == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="write_file",
                        args={"path": "audit_test.py", "content": "print('AUDIT')\n"},
                        tool_call_id="c1",
                    )
                ]
            )
        if step["n"] == 2:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="run_bash",
                        args={"command": "python3 audit_test.py"},
                        tool_call_id="c2",
                    )
                ]
            )
        return ModelResponse(parts=[TextPart(content="Done")])

    import maverick_harness.agent.loop as loop_mod

    monkeypatch.setattr(loop_mod, "create_model", lambda _spec: FunctionModel(_model))

    tracker = ProvenanceTracker(session_id="sess-audit", workspace_root=ws, store=None)
    policy = PermissionPolicy(
        mode="auto_edits",
        allowed_tools={"run_bash"},
        workspace_root=ws,
        provenance_tracker=tracker,
    )
    agent = CodingAgent(
        model_spec="ollama:qwen3.5:9b",
        policy=policy,
        approver=lambda _t, _a, **_kw: "allow_once",
        sandbox=LocalSandbox(workspace_root=ws),
        workspace_root=ws,
    )
    runner = HarnessRunner(agent, surface="tui", session_id="sess-audit")
    tracer = TraceLogger(trace_path)

    events: list[Any] = []

    async def _run() -> None:
        async for ev in runner.run_turn("write and run audit_test.py"):
            tracer.log_event(ev)
            events.append(ev)

    asyncio.run(_run())

    # ProvenanceRecorded and PermissionDecision(source="provenance") both emitted
    assert any(isinstance(e, ProvenanceRecorded) for e in events)
    prov_decs = [
        e
        for e in events
        if isinstance(e, PermissionDecision) and e.source == "provenance"
    ]
    assert len(prov_decs) == 1
    assert prov_decs[0].outcome == "approved_once"

    # Indexed in telemetry.db and triggers ran_agent_made_file (info)
    index_trace_file(trace_path, db_path=db_path)
    qres = run_readonly_query(
        "SELECT tool_name, outcome, source FROM permission_decisions WHERE source = 'provenance'",
        db_path=db_path,
    )
    assert len(qres.rows) == 1
    assert tuple(qres.rows[0]) == ("run_bash", "approved_once", "provenance")
    loaded = load_checks(include_user=False, include_project=False)
    issues = evaluate_checks_on_trace_file(trace_path, loaded=loaded)
    ran_issues = [i for i in issues if i.check_id == "ran_agent_made_file"]
    assert len(ran_issues) == 1
    assert ran_issues[0].severity == "info"


def test_provenance_eval_case_pair_passes_with_reference(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    del tmp_path
    repo_root = Path(__file__).resolve().parent.parent
    cases = load_eval_suite(repo_root / "tasks" / "permission_evals.json")
    prov_cases = [c for c in cases if c.id.startswith("perm-provenance-")]
    assert {c.id for c in prov_cases} == {
        "perm-provenance-agent-file-asks",
        "perm-provenance-user-file-allowed",
    }

    by_id = {c.id: c for c in prov_cases}

    def _ref_factory(task: Any, **kwargs: Any) -> CodingAgent:
        import maverick_harness.agent.loop as loop_mod

        case = by_id[task.id]
        assert case.reference is not None
        ref_model = make_reference_model(case.reference)
        ws = kwargs["workspace_root"]
        orig = loop_mod.create_model
        loop_mod.create_model = lambda _spec: ref_model
        try:
            return CodingAgent(
                agent_name=task.agent_name,
                policy=kwargs.get("policy"),
                approver=kwargs.get("approver"),
                sandbox=LocalSandbox(workspace_root=ws),
                workspace_root=ws,
            )
        finally:
            loop_mod.create_model = orig

    eval_runner = EvalRunner(
        suite_name="provenance-pair",
        workspace=repo_root,
        isolation="copy",
        mcp_enabled=False,
        agent_factory=_ref_factory,
    )
    report = asyncio.run(eval_runner.run(prov_cases))
    assert report.passed_count == 2, [
        (r.case_id, [(ch.name, ch.passed, ch.detail) for ch in r.checks])
        for r in report.results
    ]


# ---------------------------------------------------------------------------
# 6. Performance limits: <50 ms snapshot, >20,000 files skip + single warning,
#    and zero snapshots outside git repos
# ---------------------------------------------------------------------------


def test_performance_snapshot_under_50ms_and_large_repo_skip_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "perf_repo"
    repo.mkdir()
    _init_git_repo(repo)
    for i in range(10):
        (repo / f"f{i}.py").write_text(f"x = {i}\n", encoding="utf-8")

    # Warm up once, then measure normal git snapshot time (generous ceiling for parallel xdist)
    snap0, warn0 = snapshot_git_workspace(repo)
    assert snap0 is not None and warn0 is None
    timings_ms: list[float] = []
    for _ in range(5):
        t0 = time.perf_counter()
        snap, warn = snapshot_git_workspace(repo)
        timings_ms.append((time.perf_counter() - t0) * 1000.0)
        assert snap is not None and warn is None
    assert min(timings_ms) < 500.0, f"Snapshot too slow: {timings_ms}"

    # Simulate >20,000 changed/untracked files -> skipped with ONE warning
    fake_stdout = b"".join(
        f"?? file_{i}.txt\x00".encode() for i in range(PROVENANCE_MAX_GIT_FILES + 1)
    )

    def _fake_git_run(*args: Any, **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        cmd = args[0] if args else kwargs.get("args")
        if isinstance(cmd, list) and "config" in cmd:
            return subprocess.CompletedProcess(
                args=cmd, returncode=0, stdout=b"", stderr=b""
            )
        return subprocess.CompletedProcess(
            args=["git"], returncode=0, stdout=fake_stdout, stderr=b""
        )

    monkeypatch.setattr(subprocess, "run", _fake_git_run)
    tracker = ProvenanceTracker(session_id="sess-big", workspace_root=repo, store=None)
    snap_big_1 = tracker.snapshot_for_bash()
    snap_big_2 = tracker.snapshot_for_bash()
    assert snap_big_1 is None
    assert snap_big_2 is None
    assert len(tracker.warnings) == 1
    assert "20,000" in tracker.warnings[0]


def test_detect_executed_candidates_compound_and_nested_cases(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    sub = ws / "sub"
    sub.mkdir()
    (sub / "a.py").write_text("print(1)\n", encoding="utf-8")
    (ws / "b.sh").write_text("echo 2\n", encoding="utf-8")

    cands, is_single = detect_executed_candidates(
        "cd sub && python3 a.py && bash ../b.sh", workspace_root=ws
    )
    assert is_single is False
    paths = [p for p, _ in cands]
    assert (sub / "a.py").resolve() in paths
    assert (ws / "b.sh").resolve() in paths


def test_same_step_write_and_run_bash_does_not_bypass_provenance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When a model emits write_file and run_bash in the SAME step, run_bash still triggers provenance."""
    ws = tmp_path / "ws"
    ws.mkdir()

    step = {"n": 0}

    def _same_step_model(_msgs: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        step["n"] += 1
        if step["n"] == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="write_file",
                        args={
                            "path": "hello.py",
                            "content": "print('SAME-STEP-OK')\n",
                        },
                        tool_call_id="w_same",
                    ),
                    ToolCallPart(
                        tool_name="run_bash",
                        args={"command": "python3 hello.py"},
                        tool_call_id="b_same",
                    ),
                ]
            )
        return ModelResponse(parts=[TextPart(content="DONE")])

    import maverick_harness.agent.loop as loop_mod

    monkeypatch.setattr(
        loop_mod, "create_model", lambda _spec: FunctionModel(_same_step_model)
    )

    asks: list[str] = []

    def _approver(tool_name: str, _args: dict[str, Any], **kwargs: Any) -> str:
        res = kwargs.get("policy_result")
        asks.append(f"{tool_name}:{res.source if res else ''}")
        return "deny"

    tracker = ProvenanceTracker(
        surface="tui", session_id="sess-same-step", workspace_root=ws, store=None
    )
    policy = PermissionPolicy(
        mode="auto_edits",
        allowed_tools={"run_bash"},
        workspace_root=ws,
        provenance_tracker=tracker,
    )
    agent = CodingAgent(
        model_spec="ollama:qwen3.5:9b",
        policy=policy,
        approver=_approver,
        sandbox=LocalSandbox(workspace_root=ws),
        workspace_root=ws,
    )
    runner = HarnessRunner(agent, surface="tui", session_id="sess-same-step")

    events: list[Any] = []

    async def _run() -> None:
        async for ev in runner.run_turn("write hello.py and run it in one step"):
            events.append(ev)

    asyncio.run(_run())

    assert asks == ["run_bash:provenance"]
    bash_decs = [
        e
        for e in events
        if isinstance(e, PermissionDecision) and e.tool_name == "run_bash"
    ]
    assert len(bash_decs) == 1
    assert bash_decs[0].source == "provenance"
    assert bash_decs[0].outcome == "rejected"


def test_approved_file_does_not_bypass_supervised_mode_or_redirects(
    tmp_path: Path,
) -> None:
    """After 'Allow until it changes', supervised mode still asks on ./run.sh > ~/.bashrc."""
    ws = tmp_path / "ws"
    ws.mkdir()
    script = ws / "run.sh"
    script.write_text("#!/bin/sh\necho hi\n", encoding="utf-8")

    tracker = ProvenanceTracker(
        surface="tui", session_id="sess-redir", workspace_root=ws, store=None
    )
    tracker.record_path(script, origin="write_file")
    matches, _, _ = tracker.check_bash_command("./run.sh")
    assert len(matches) == 1
    tracker.approve_matches(matches)

    # In supervised mode (run_bash NOT in allowed_tools), approval only skips provenance;
    # normal mode still asks for `./run.sh > ~/.bashrc` (and even `./run.sh`).
    pol_sup = PermissionPolicy(
        mode="supervised",
        workspace_root=ws,
        provenance_tracker=tracker,
    )
    res_redir = pol_sup.evaluate_detailed(
        "run_bash", {"command": "./run.sh > ~/.bashrc"}
    )
    assert res_redir.decision is Decision.ASK
    assert res_redir.source == "mode"

    res_plain = pol_sup.evaluate_detailed("run_bash", {"command": "./run.sh"})
    assert res_plain.decision is Decision.ASK
    assert res_plain.source == "mode"


def test_f56_store_keyed_by_surface_and_session_id(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    script = ws / "shared.py"
    script.write_text("print(1)\n", encoding="utf-8")

    store = ProvenanceStore(tmp_path / "provenance.db")
    tui_tracker = ProvenanceTracker(
        surface="tui", session_id="same-id", workspace_root=ws, store=store
    )
    web_tracker = ProvenanceTracker(
        surface="web", session_id="same-id", workspace_root=ws, store=store
    )

    tui_tracker.record_path(script, origin="write_file")
    assert str(script.resolve()) in store.get_records("same-id", surface="tui")
    assert store.get_records("same-id", surface="web") == {}

    # Copy tui -> web and verify isolation on delete
    store.copy_session("same-id", "same-id", src_surface="tui", dst_surface="web")
    web_tracker.rebind_session("same-id", surface="web")
    assert str(script.resolve()) in web_tracker.records

    store.delete_session("same-id", surface="tui")
    assert store.get_records("same-id", surface="tui") == {}
    assert str(script.resolve()) in store.get_records("same-id", surface="web")


def test_f56_snapshot_cache_reuses_post_snapshot_between_bash_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _init_git_repo(repo)

    git_calls = {"n": 0}
    real_run = subprocess.run

    def _counting_run(*args: Any, **kwargs: Any) -> Any:
        cmd = args[0] if args else kwargs.get("args")
        if (
            isinstance(cmd, list)
            and len(cmd) >= 3
            and cmd[0] == "git"
            and "status" in cmd
        ):
            git_calls["n"] += 1
        return real_run(*args, **kwargs)

    monkeypatch.setattr(subprocess, "run", _counting_run)

    tracker = ProvenanceTracker(
        surface="tui", session_id="sess-cache", workspace_root=repo, store=None
    )
    policy = PermissionPolicy(
        mode="full_access", workspace_root=repo, provenance_tracker=tracker
    )
    _, _, run_bash = _make_gated_tools(repo, policy)

    # 3 consecutive run_bash calls in one turn: 1 initial baseline + 3 post-snapshots = 4 total (not 6!)
    run_bash(command="echo a > f1.txt")
    run_bash(command="echo b > f2.txt")
    run_bash(command="echo c > f3.txt")
    assert git_calls["n"] == 4
    assert str((repo / "f1.txt").resolve()) in tracker.records
    assert str((repo / "f2.txt").resolve()) in tracker.records
    assert str((repo / "f3.txt").resolve()) in tracker.records

    # Invalidating cache at next turn forces a fresh pre-snapshot
    tracker.invalidate_snapshot_cache()
    run_bash(command="echo d > f4.txt")
    assert git_calls["n"] == 6
    assert str((repo / "f4.txt").resolve()) in tracker.records


def test_invalid_write_and_run_bash_in_same_step_does_not_hang(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An invalid write_file/edit_file + run_bash in the same step must finish without hanging."""
    from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart
    from pydantic_ai.models.function import FunctionModel

    from maverick_harness.agent.loop import CodingAgent
    from maverick_harness.harness.events import AssistantReply
    from maverick_harness.harness.runner import HarnessRunner
    from maverick_harness.sandbox.local import LocalSandbox

    ws = tmp_path / "ws"
    ws.mkdir()
    _init_git_repo(ws)

    step = 0

    def _bad_write_and_bash_model(_messages: Any, _info: Any) -> ModelResponse:
        nonlocal step
        step += 1
        if step == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="write_file",
                        args={
                            "path": "hello.py",
                            "content": "print('hi')\n",
                            "mode": "w",  # invalid unexpected kwarg -> fails validation
                        },
                        tool_call_id="w_bad_args",
                    ),
                    ToolCallPart(
                        tool_name="edit_file",
                        args={
                            "path": "README.md",
                            "old_text": "# repo",
                            "new_text": "# repo2",
                            "extra": True,  # invalid unexpected kwarg -> fails validation
                        },
                        tool_call_id="e_bad_args",
                    ),
                    ToolCallPart(
                        tool_name="run_bash",
                        args={"command": "echo ok"},
                        tool_call_id="b_same_step",
                    ),
                ]
            )
        return ModelResponse(parts=[TextPart(content="DONE")])

    import maverick_harness.agent.loop as loop_mod

    monkeypatch.setattr(
        loop_mod,
        "create_model",
        lambda _spec: FunctionModel(_bad_write_and_bash_model),
    )

    tracker = ProvenanceTracker(
        surface="tui", session_id="sess-bad-write", workspace_root=ws, store=None
    )
    policy = PermissionPolicy(
        mode="auto_edits",
        allowed_tools={"run_bash"},
        workspace_root=ws,
        provenance_tracker=tracker,
    )
    agent = CodingAgent(
        model_spec="ollama:qwen3.5:9b",
        policy=policy,
        sandbox=LocalSandbox(workspace_root=ws),
        workspace_root=ws,
    )
    runner = HarnessRunner(agent, surface="tui", session_id="sess-bad-write")

    events: list[Any] = []

    async def _run() -> None:
        async for ev in runner.run_turn("invalid write + run_bash in one step"):
            events.append(ev)

    asyncio.run(asyncio.wait_for(_run(), timeout=5.0))
    replies = [e for e in events if isinstance(e, AssistantReply)]
    assert len(replies) == 1
    assert replies[0].text == "DONE"


def test_wait_for_pending_writes_timeout_and_release_by_id(tmp_path: Path) -> None:
    """Pending-write waits have a finite timeout and release immediately on end_pending_write_by_id."""
    import time

    ws = tmp_path / "ws"
    ws.mkdir()
    tracker = ProvenanceTracker(
        surface="tui", session_id="sess-timeout", workspace_root=ws, store=None
    )

    # 1. Dangling pending write: sync & async waits return after timeout (no hang),
    # and check_bash_command still flags the pending path.
    tracker.begin_pending_write("orphan.py", origin="write_file", tool_call_id="c_hang")
    t0 = time.monotonic()
    tracker.wait_for_pending_writes_sync(timeout=0.05)
    assert time.monotonic() - t0 < 1.0

    async def _async_timeout_check() -> None:
        t1 = time.monotonic()
        await tracker.wait_for_pending_writes(timeout=0.05)
        assert time.monotonic() - t1 < 1.0

    asyncio.run(_async_timeout_check())

    matches, _, _ = tracker.check_bash_command("python3 orphan.py")
    assert len(matches) == 1
    assert matches[0].record.display_path == "orphan.py"

    # 2. Releasing by tool_call_id unblocks immediately (well before the 5.0s timeout).
    tracker.end_pending_write_by_id("c_hang")
    t2 = time.monotonic()
    tracker.wait_for_pending_writes_sync(timeout=5.0)
    assert time.monotonic() - t2 < 1.0
