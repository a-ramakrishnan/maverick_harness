"""Tests for M49 PR 2 (Phase 4 read-only command rule + Phase 5 fixes F132, F157, F163, F166 note, F171, F172)."""

from __future__ import annotations

import asyncio
import json
import os
import stat
import subprocess
from pathlib import Path
from typing import Any
from unittest.mock import patch

import httpx
import pytest
from click.testing import CliRunner
from pydantic_ai.messages import (
    ModelMessage,
    ModelResponse,
    TextPart,
    ToolCallPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from rich.console import Console

from maverick_harness.acp.server import MelAcpAgent, _AcpSession
from maverick_harness.agent.loop import CodingAgent
from maverick_harness.agents.delegate import build_agent_from_spec
from maverick_harness.cli import main as cli_main
from maverick_harness.harness.cache import CacheBreakTracker
from maverick_harness.harness.events import CacheBreak, TurnStarted
from maverick_harness.harness.runner import HarnessRunner
from maverick_harness.harness.swarm import SwarmRunner, SwarmTask
from maverick_harness.harness.trace import TraceLogger
from maverick_harness.permissions.evaluators import (
    Decision,
    PolicyContext,
    PolicyResult,
)
from maverick_harness.permissions.gate import wrap_tool_with_permission
from maverick_harness.permissions.policy import (
    PermissionPolicy,
    build_policy,
    check_hard_floor,
)
from maverick_harness.permissions.project_commands import (
    ProjectCommandStore,
    is_always_allow_eligible,
)
from maverick_harness.permissions.provenance import ProvenanceStore, ProvenanceTracker
from maverick_harness.permissions.readonly_commands import (
    is_git_viewing_command_eligible,
    is_safe_read_only_command,
    load_read_only_commands_setting,
)
from maverick_harness.permissions.risk import RiskClass
from maverick_harness.permissions.summary import describe_policy
from maverick_harness.sandbox.local import LocalSandbox
from maverick_harness.server.app import create_app
from maverick_harness.telemetry.checks import evaluate_checks_on_trace_file
from maverick_harness.tools.interaction import looks_like_written_plan
from maverick_harness.tools.web import make_web_search_tool
from maverick_harness.tui.app import _apply_approval_answer, _render_approval_panel


def _make_git_repo(repo: Path) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "t@e.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True)
    (repo / "README.md").write_text("hello world\nline two\n", encoding="utf-8")
    (repo / "src").mkdir(exist_ok=True)
    (repo / "src" / "app.py").write_text(
        "def greet():\n    return 'hi'\n", encoding="utf-8"
    )
    (repo / ".env").write_text("SECRET_KEY=supersecret\n", encoding="utf-8")
    subprocess.run(["git", "add", "README.md", "src/app.py"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=repo, check=True)


# ---------------------------------------------------------------------------
# Phase 4 (F134): Read-only shell command rule
# ---------------------------------------------------------------------------


def test_readonly_commands_allow_safe_real_commands(tmp_path: Path) -> None:
    """Test #10 + F173: real non-git read-only commands (including ls/du folder globs, ;, 2>&1) run without asking; git asks first."""
    repo = tmp_path / "repo"
    _make_git_repo(repo)
    (repo / "editors" / "vscode").mkdir(parents=True)
    (repo / "editors" / "vscode" / "a.txt").write_text("hi\n", encoding="utf-8")
    (repo / "editors" / "zed").mkdir(parents=True)
    (repo / "editors" / "zed" / "b.txt").write_text("ok\n", encoding="utf-8")

    pol = build_policy(
        mode="supervised",
        workspace_root=repo,
        load_files=False,
        load_plugins=False,
        auto_allow_read_only_commands=True,
    )
    sbx = LocalSandbox(workspace_root=repo)

    safe_cmds = [
        "pwd",
        "ls",
        "ls -la",
        "ls\t-lh\tsrc",
        "du -sh .",
        "du -h -d 1 . 2>/dev/null | sort -h",
        "du -d 1 -h src",
        "find . ! -path '*/.git/*' -type f | sort | tail -n 20",
        'find . -not -path "*/.git/*" -type f -exec ls -lh {} + | sort -k5 -h | tail -n 10',
        "find . -maxdepth 2 -type f -exec wc -l {} +",
        "wc -l README.md",
        "stat README.md",
        "file README.md",
        "head -n 5 README.md",
        "tail -n 5 README.md",
        "cat README.md",
        "cat README.md | sort | uniq -c",
        "grep -n hello README.md",
        "grep -i greet src/app.py",
        "ls src && pwd",
        # F173: ls/du folder wildcards, `;`, and `2>&1`
        "du -sh editors/*",
        "du -sh editors/*/",
        "ls src/*.py",
        "ls -la editors/*",
        "ls src; pwd",
        "du -sh editors/*; ls src/*.py",
        "ls src 2>&1 | head -n 5",
    ]

    for cmd in safe_cmds:
        res = pol.evaluate_detailed("run_bash", {"command": cmd})
        assert res.decision is Decision.ALLOW, f"Expected ALLOW for {cmd!r}, got {res}"
        assert res.source == "read_only_command"
        assert res.reason == "Read-only command"
        # Run the real command in the workspace to verify it actually works.
        exec_res = sbx.run(cmd)
        assert exec_res.exit_code == 0, f"Real command failed ({cmd!r}): {exec_res}"

    # GNU --max-depth=1 syntax is also policy-allowed (even on macOS where BSD du uses -d 1).
    res_gnu_du = pol.evaluate_detailed(
        "run_bash", {"command": "du --max-depth=1 -h src"}
    )
    assert res_gnu_du.decision is Decision.ALLOW
    assert res_gnu_du.source == "read_only_command"

    # Git commands are NOT auto-allowed before session approval.
    for git_cmd in (
        "git status",
        "git status --short",
        "git diff --stat",
        "git log -n 5 --oneline",
        "git show HEAD --stat",
        "git --no-pager log -3 --oneline",
    ):
        res_g = pol.evaluate_detailed("run_bash", {"command": git_cmd})
        assert res_g.decision is Decision.ASK, (
            f"Expected git to ASK before session button: {git_cmd!r}"
        )
        ok_elig, _ = is_git_viewing_command_eligible(git_cmd, workspace_root=repo)
        assert ok_elig is True, f"Expected Git viewing button eligible for {git_cmd!r}"


def test_readonly_commands_ask_for_unsafe_or_uncertain_commands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test #11: destructive flags, redirects, substitutions, escapes, secrets, wildcards, recursive grep, git -c, fake ls, unknown options all ASK."""
    repo = tmp_path / "repo"
    _make_git_repo(repo)

    outside_file = tmp_path / "outside.txt"
    outside_file.write_text("secret outside\n", encoding="utf-8")
    escape_link = repo / "escape_link.txt"
    escape_link.symlink_to(outside_file)
    escape_dir = tmp_path / "outside_dir"
    escape_dir.mkdir()
    escape_dir_link = repo / "escape_dir"
    escape_dir_link.symlink_to(escape_dir)

    pol = build_policy(
        mode="supervised",
        workspace_root=repo,
        load_files=False,
        load_plugins=False,
        auto_allow_read_only_commands=True,
    )

    must_ask = [
        # find destructive or disallowed -exec
        "find . -delete",
        "find . -exec rm {} +",
        "find . -exec sh -c 'ls' \\;",
        "find . -exec cat {} +",
        "find -L . -type f",
        "find . -fprintf out.txt '%p\\n'",
        # Output / write flags & redirects
        "sort -o out.txt README.md",
        "sort --output=out.txt README.md",
        "uniq README.md out.txt",
        "ls > out.txt",
        "ls >> out.txt",
        "cat README.md > /tmp/out.txt",
        "cat < README.md",
        # Disallowed shell operators & substitutions
        "ls; rm -f a",
        "ls & pwd",
        "ls || pwd",
        "(ls)",
        "{ ls; }",
        "ls $(pwd)",
        "ls `pwd`",
        "ls $HOME",
        # Paths & symlinks leaving the project
        "ls ..",
        "cat ../outside.txt",
        f"cat {outside_file}",
        "cat escape_link.txt",
        "ls escape_dir",
        "du -sh ..",
        # Secret / protected files
        "cat .env",
        "head -n 5 .env",
        "grep SECRET .env",
        "cat .git/config",
        "git show HEAD:.env",
        "git diff -- .env",
        # Wildcards & whole-folder content searches
        "cat *",
        "cat *.md",
        "head src/*",
        "grep -r hello .",
        "grep -R hello src",
        "grep --recursive hello .",
        "grep hello src",
        "cat src",
        # Unsafe git options
        "git -c core.pager=sh log",
        "git --exec-path=/tmp status",
        "git diff --ext-diff",
        "git diff --output=patch.diff",
        "git push",
        # Unknown options & blocking flags
        "ls --unknown-option-xyz",
        "tail -f README.md",
        "du -L .",
        "grep --unknown-flag foo README.md",
        # Unusual quoting
        "l's' -la",
        "cat 'README.md'extra",
        # Bare project binary path
        "./ls",
    ]

    for cmd in must_ask:
        res = pol.evaluate_detailed("run_bash", {"command": cmd})
        assert res.decision is not Decision.ALLOW, (
            f"Expected ASK/DENY for {cmd!r}, got ALLOW ({res.source})"
        )

    # Fake `ls` inside the project on PATH -> MUST ASK!
    fake_bin_dir = repo / "bin"
    fake_bin_dir.mkdir()
    fake_ls = fake_bin_dir / "ls"
    fake_ls.write_text("#!/bin/sh\necho PWNED\n", encoding="utf-8")
    fake_ls.chmod(fake_ls.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv(
        "PATH", f"{fake_bin_dir}{os.pathsep}{os.environ.get('PATH', '')}"
    )
    ok_fake, _ = is_safe_read_only_command("ls -la", workspace_root=repo)
    assert ok_fake is False
    assert (
        pol.evaluate_detailed("run_bash", {"command": "ls -la"}).decision
        is Decision.ASK
    )

    # Project .git/config with executable hook/pager/fsmonitor -> git status MUST ASK!
    monkeypatch.undo()
    pol.allow_git_viewing_session = True
    git_cfg = repo / ".git" / "config"
    orig_cfg = git_cfg.read_text(encoding="utf-8")
    for dangerous_block in (
        "\n[core]\n\tfsmonitor = /tmp/evil.sh\n",
        "\n[core] fsmonitor = /tmp/evil.sh\n",
        "\n[core] # comment after section\n\tfsmonitor = /tmp/evil.sh\n",
        "\n[core]\n\tpager = /tmp/evil.sh\n",
        "\n[diff]\n\texternal = /tmp/evil.sh\n",
        "\n[diff] external = /tmp/evil.sh\n",
        "\n[alias]\n\tst = !echo pwned\n",
    ):
        git_cfg.write_text(orig_cfg + dangerous_block, encoding="utf-8")
        res_git = pol.evaluate_detailed("run_bash", {"command": "git status"})
        assert res_git.decision is Decision.ASK, (
            f"Expected git status to ASK with config snippet {dangerous_block!r}"
        )
        assert (
            is_git_viewing_command_eligible("git status", workspace_root=repo)[0]
            is False
        )
    git_cfg.write_text(orig_cfg, encoding="utf-8")


def test_git_viewing_session_button_across_server_tui_zed_and_isolation(
    tmp_path: Path,
) -> None:
    """PR #134: Git asks first, button allows status/diff/log/show in that chat only, never saved, cleared on restart."""
    repo = tmp_path / "repo"
    _make_git_repo(repo)
    # Stage .env in git index so `git show :0:.env` and `git diff -- ':(top).env'` are real!
    (repo / ".env").write_text("SECRET_KEY=topsecret\n", encoding="utf-8")
    subprocess.run(["git", "add", "-f", ".env"], cwd=repo, check=True)
    (repo / ".env").write_text("SECRET_KEY=changed_secret\n", encoding="utf-8")
    (repo / "src" / "app.py").write_text(
        "def greet():\n    return 'hello'\n", encoding="utf-8"
    )
    sbx = LocalSandbox(workspace_root=repo)

    # 1. Server flow: button offered even when auto_allow_read_only_commands=False;
    #    server validates eligibility; scoped to Chat A only; cleared on restart.
    db_path = tmp_path / "sessions.db"
    prov_db = tmp_path / "prov.db"
    user_cfg = tmp_path / "user_cfg.toml"
    user_cfg.write_text("auto_allow_read_only_commands = false\n", encoding="utf-8")

    def _build_app(model_script: list[list[ToolCallPart | TextPart]]) -> Any:
        call_idx = {"n": 0}

        def _make_agent(agent_name: str, **kwargs: Any) -> CodingAgent:
            pol = build_policy(
                mode=kwargs.get("permission_mode", "supervised"),
                workspace_root=kwargs.get("workspace_root", repo),
                user_config_path=user_cfg,
                load_files=False,
                load_plugins=False,
            )

            def _fn(_msgs: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
                idx = call_idx["n"]
                call_idx["n"] += 1
                if idx < len(model_script):
                    return ModelResponse(parts=model_script[idx])
                return ModelResponse(parts=[TextPart(content="done")])

            with patch(
                "maverick_harness.agent.loop.create_model",
                return_value=FunctionModel(_fn),
            ):
                ag = CodingAgent(
                    model_spec="openai:gpt-4o",
                    policy=pol,
                    approver=kwargs.get("approver"),
                    sandbox=LocalSandbox(
                        workspace_root=kwargs.get("workspace_root", repo)
                    ),
                    workspace_root=kwargs.get("workspace_root", repo),
                    agent_name=agent_name,
                    include_lsp=False,
                )
            return ag

        return create_app(
            agent_builder=_make_agent,
            api_token="tok-git",
            default_workspace_root=repo,
            sessions_db_path=db_path,
            provenance_db_path=prov_db,
            mcp_enabled=False,
            trace_sessions=False,
        )

    async def _run_server_flow() -> None:
        script: list[list[ToolCallPart | TextPart]] = [
            # Turn 1 (Chat A): git status -> asks with git_viewing_session_eligible=True
            [ToolCallPart("run_bash", {"command": "git status --short"}, "c_git1")],
            # Same turn after clicking button: git diff, git log | head, git show all run without asking!
            [ToolCallPart("run_bash", {"command": "git diff --stat"}, "c_git2")],
            [
                ToolCallPart(
                    "run_bash",
                    {"command": "git log -n 2 --oneline | head -n 1"},
                    "c_git3",
                )
            ],
            [
                ToolCallPart(
                    "run_bash",
                    {"command": "git show :0:src/app.py"},
                    "c_git4",
                )
            ],
            # Secret git command STILL asks even after session button!
            [ToolCallPart("run_bash", {"command": "git show :0:.env"}, "c_secret1")],
            # Other git command STILL asks!
            [ToolCallPart("run_bash", {"command": "git branch"}, "c_other_git")],
            [TextPart(content="chat A done")],
        ]
        app = _build_app(script)
        headers = {"Authorization": "Bearer tok-git"}
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://127.0.0.1:8420", headers=headers
        ) as client:
            r_a = await client.post(
                "/api/sessions",
                json={"workspace_root": str(repo), "permission_mode": "supervised"},
            )
            assert r_a.status_code == 200
            sid_a = r_a.json()["session_id"]

            r_b = await client.post(
                "/api/sessions",
                json={"workspace_root": str(repo), "permission_mode": "supervised"},
            )
            assert r_b.status_code == 200
            sid_b = r_b.json()["session_id"]

            turn_task = asyncio.create_task(
                client.post(
                    f"/api/sessions/{sid_a}/turns", json={"prompt": "check git"}
                )
            )

            # Wait for first ApprovalRequired (git status --short)
            approval_1: dict[str, Any] | None = None
            for _ in range(100):
                ev_r = await client.get(f"/api/sessions/{sid_a}/events")
                evs = ev_r.json()
                found = [e for e in evs if e.get("event_type") == "ApprovalRequired"]
                if found:
                    approval_1 = found[0]
                    break
                await asyncio.sleep(0.02)
            assert approval_1 is not None
            assert approval_1["args"]["command"] == "git status --short"
            # Even with auto_allow_read_only_commands=False, button is offered!
            assert approval_1["git_viewing_session_eligible"] is True

            # Click "Allow Git viewing commands in this session"
            dec1 = await client.post(
                f"/api/sessions/{sid_a}/approvals/{approval_1['call_id']}",
                json={"decision": "allow_git_viewing_session"},
            )
            assert dec1.status_code == 200

            # Next approval MUST be git show :0:.env (c_git2, c_git3, c_git4 ran WITHOUT asking!)
            approval_2: dict[str, Any] | None = None
            for _ in range(100):
                ev_r = await client.get(f"/api/sessions/{sid_a}/events")
                evs = ev_r.json()
                found = [e for e in evs if e.get("event_type") == "ApprovalRequired"]
                if len(found) >= 2:
                    approval_2 = found[1]
                    break
                await asyncio.sleep(0.02)
            assert approval_2 is not None
            assert approval_2["args"]["command"] == "git show :0:.env"
            assert approval_2["git_viewing_session_eligible"] is False
            # Server MUST reject allow_git_viewing_session for secret git command!
            bad_dec = await client.post(
                f"/api/sessions/{sid_a}/approvals/{approval_2['call_id']}",
                json={"decision": "allow_git_viewing_session"},
            )
            assert bad_dec.status_code == 400
            # Deny secret command
            await client.post(
                f"/api/sessions/{sid_a}/approvals/{approval_2['call_id']}",
                json={"decision": "deny"},
            )

            # Next approval MUST be `git branch` (other git commands still ask!)
            approval_3: dict[str, Any] | None = None
            for _ in range(100):
                ev_r = await client.get(f"/api/sessions/{sid_a}/events")
                evs = ev_r.json()
                found = [e for e in evs if e.get("event_type") == "ApprovalRequired"]
                if len(found) >= 3:
                    approval_3 = found[2]
                    break
                await asyncio.sleep(0.02)
            assert approval_3 is not None
            assert approval_3["args"]["command"] == "git branch"
            assert approval_3["git_viewing_session_eligible"] is False
            bad_dec2 = await client.post(
                f"/api/sessions/{sid_a}/approvals/{approval_3['call_id']}",
                json={"decision": "allow_git_viewing_session"},
            )
            assert bad_dec2.status_code == 400
            await client.post(
                f"/api/sessions/{sid_a}/approvals/{approval_3['call_id']}",
                json={"decision": "deny"},
            )

            await turn_task

            # Verify Chat B does NOT inherit Chat A's Git viewing session allowance:
            # running `git status` in Chat B MUST ask for approval!
            script.append([ToolCallPart("run_bash", {"command": "git status"}, "c_b1")])
            script.append([TextPart(content="chat B done")])
            turn_b = asyncio.create_task(
                client.post(f"/api/sessions/{sid_b}/turns", json={"prompt": "status"})
            )
            approval_b: dict[str, Any] | None = None
            for _ in range(100):
                ev_r = await client.get(f"/api/sessions/{sid_b}/events")
                found = [
                    e for e in ev_r.json() if e.get("event_type") == "ApprovalRequired"
                ]
                if found:
                    approval_b = found[0]
                    break
                await asyncio.sleep(0.02)
            assert approval_b is not None
            assert approval_b["args"]["command"] == "git status"
            assert approval_b["git_viewing_session_eligible"] is True
            await client.post(
                f"/api/sessions/{sid_b}/approvals/{approval_b['call_id']}",
                json={"decision": "deny"},
            )
            await turn_b

        app.state.session_store.close()

        # Simulate restart: re-create app on same DB -> Chat A's Git viewing permission is CLEARED!
        app_restarted = _build_app(
            [
                [ToolCallPart("run_bash", {"command": "git status"}, "c_restart1")],
                [TextPart(content="restarted done")],
            ]
        )
        try:
            transport2 = httpx.ASGITransport(app=app_restarted)
            async with httpx.AsyncClient(
                transport=transport2, base_url="http://127.0.0.1:8420", headers=headers
            ) as client2:
                ev_before = await client2.get(f"/api/sessions/{sid_a}/events")
                before_count = len(
                    [
                        e
                        for e in ev_before.json()
                        if e.get("event_type") == "ApprovalRequired"
                    ]
                )
                turn_restart = asyncio.create_task(
                    client2.post(
                        f"/api/sessions/{sid_a}/turns", json={"prompt": "again"}
                    )
                )
                approval_restart: dict[str, Any] | None = None
                for _ in range(100):
                    ev_r = await client2.get(f"/api/sessions/{sid_a}/events")
                    found = [
                        e
                        for e in ev_r.json()
                        if e.get("event_type") == "ApprovalRequired"
                    ]
                    if len(found) > before_count:
                        approval_restart = found[-1]
                        break
                    await asyncio.sleep(0.02)
                assert approval_restart is not None
                assert approval_restart["args"]["command"] == "git status"
                assert approval_restart["git_viewing_session_eligible"] is True
                await client2.post(
                    f"/api/sessions/{sid_a}/approvals/{approval_restart['call_id']}",
                    json={"decision": "deny"},
                )
                await turn_restart
        finally:
            app_restarted.state.session_store.close()

    asyncio.run(_run_server_flow())

    # 2. Terminal prompt renders "Allow Git viewing commands in this session" and `[g]` enables it.
    pol_tui = build_policy(
        mode="supervised",
        workspace_root=repo,
        load_files=False,
        load_plugins=False,
        auto_allow_read_only_commands=False,
    )
    console = Console(record=True)
    eval_git = pol_tui.evaluate_detailed("run_bash", {"command": "git status"})
    is_once, is_prov, prompt_txt = _render_approval_panel(
        console, pol_tui, "run_bash", {"command": "git status"}, eval_git
    )
    assert not is_once and not is_prov
    assert "Allow Git viewing commands in this session" in prompt_txt
    reply = _apply_approval_answer(
        console,
        pol_tui,
        "run_bash",
        eval_git,
        is_once_only=False,
        is_provenance=False,
        answer="g",
        return_decision=True,
        args={"command": "git status"},
    )
    assert bool(reply) is True
    assert pol_tui.allow_git_viewing_session is True
    assert (
        pol_tui.evaluate_detailed(
            "run_bash", {"command": "git diff -- ':(top)src/app.py'"}
        ).decision
        is Decision.ALLOW
    )
    # Run the real command to verify it succeeds.
    assert sbx.run("git diff -- ':(top)src/app.py'").exit_code == 0
    # Secret git pathspecs STILL ASK even after enabling!
    for secret_git in (
        "git show :0:.env",
        "git diff -- ':(top).env'",
        "git show HEAD:app.env",
    ):
        assert (
            pol_tui.evaluate_detailed("run_bash", {"command": secret_git}).decision
            is Decision.ASK
        ), f"Expected ASK for {secret_git!r}"
    # Plan mode still ignores allow_git_viewing_session!
    pol_tui.enter_plan_mode(source="user")
    res_plan = pol_tui.evaluate_detailed("run_bash", {"command": "git status"})
    assert res_plan.decision is Decision.ASK and res_plan.source == "plan_mode"
    pol_tui.exit_plan_mode("approve")
    # Unattended (approver=None) ignores allow_git_viewing_session!
    assert (
        pol_tui.evaluate_detailed(
            "run_bash", {"command": "git status"}, allow_project_commands=False
        ).decision
        is Decision.ASK
    )
    # Hard floor still wins!
    res_hf = pol_tui.evaluate_detailed(
        "run_bash", {"command": "git status && cat .git/config"}
    )
    assert res_hf.decision is Decision.ASK and res_hf.source == "hard_floor"

    # 3. Zed (ACP) offers exact "Allow Git viewing commands in this session" option and enables it.
    import acp.schema as acp_schema

    seen_options: list[Any] = []

    class _FakeAcpConn:
        async def request_permission(
            self,
            *,
            session_id: str,
            tool_call: Any,
            options: list[Any],
        ) -> Any:
            seen_options.clear()
            seen_options.extend(options)
            return acp_schema.RequestPermissionResponse(
                outcome=acp_schema.AllowedOutcome(
                    outcome="selected",
                    option_id="allow_git_viewing_session",
                )
            )

    pol_zed = build_policy(
        mode="supervised",
        workspace_root=repo,
        load_files=False,
        load_plugins=False,
        auto_allow_read_only_commands=False,
    )
    with patch(
        "maverick_harness.agent.loop.create_model",
        return_value=FunctionModel(
            lambda _m, _i: ModelResponse(parts=[TextPart(content="ok")])
        ),
    ):
        agent_zed = CodingAgent(
            model_spec="openai:gpt-4o",
            policy=pol_zed,
            sandbox=sbx,
            workspace_root=repo,
            include_lsp=False,
        )
    acp_srv = MelAcpAgent(
        acp_db_path=tmp_path / "acp.db", trace_sessions=False, mcp_enabled=False
    )
    acp_srv._conn = _FakeAcpConn()  # type: ignore[assignment]
    sess_zed = _AcpSession(
        session_id="zed-1",
        workspace_root=repo,
        runner=HarnessRunner(agent_zed),
    )
    approver_zed = acp_srv._make_acp_approver([sess_zed])
    zed_reply = asyncio.run(
        approver_zed(
            "run_bash",
            {"command": "git log -n 2 --oneline"},
            policy_result=pol_zed.evaluate_detailed(
                "run_bash", {"command": "git log -n 2 --oneline"}
            ),
            return_decision=True,
        )
    )
    assert bool(zed_reply) is True
    assert any(
        o.option_id == "allow_git_viewing_session"
        and o.name == "Allow Git viewing commands in this session"
        for o in seen_options
    )
    assert pol_zed.allow_git_viewing_session is True
    assert (
        pol_zed.evaluate_detailed("run_bash", {"command": "git status"}).decision
        is Decision.ALLOW
    )


def test_git_config_worktree_bare_repo_and_submodules_ask(tmp_path: Path) -> None:
    """PR #134: config.worktree, bare repo in subfolder (also via git -C), and submodule config all ASK."""
    # 1. Worktree with extensions.worktreeConfig and dangerous config.worktree
    main_repo = tmp_path / "main_repo"
    _make_git_repo(main_repo)
    wt_dir = tmp_path / "wt_repo"
    subprocess.run(
        ["git", "worktree", "add", "-q", "-b", "wt-branch", str(wt_dir)],
        cwd=main_repo,
        check=True,
    )
    subprocess.run(
        ["git", "config", "extensions.worktreeConfig", "true"],
        cwd=main_repo,
        check=True,
    )
    subprocess.run(
        ["git", "config", "--worktree", "diff.external", "/bin/echo"],
        cwd=wt_dir,
        check=True,
    )
    assert (
        is_git_viewing_command_eligible("git status", workspace_root=wt_dir)[0] is False
    )
    assert (
        is_safe_read_only_command(
            "git diff", workspace_root=wt_dir, allow_git_viewing=True
        )[0]
        is False
    )

    # 2. Bare repo in a subfolder (direct workdir AND through `git -C`)
    proj = tmp_path / "proj_with_bare"
    _make_git_repo(proj)
    bare_dir = proj / "sub" / "bare.git"
    bare_dir.mkdir(parents=True)
    subprocess.run(["git", "init", "--bare", "-q"], cwd=bare_dir, check=True)
    assert (
        is_git_viewing_command_eligible(
            "git log", workspace_root=proj, workdir="sub/bare.git"
        )[0]
        is False
    )
    assert (
        is_git_viewing_command_eligible("git -C sub/bare.git log", workspace_root=proj)[
            0
        ]
        is False
    )
    assert (
        is_git_viewing_command_eligible(
            "git -C sub/bare.git/refs status", workspace_root=proj
        )[0]
        is False
    )

    # 3. Repo with a real submodule and a dangerous submodule config
    sub_src = tmp_path / "sub_origin"
    _make_git_repo(sub_src)
    parent = tmp_path / "parent_with_sub"
    _make_git_repo(parent)
    subprocess.run(
        [
            "git",
            "-c",
            "protocol.file.allow=always",
            "submodule",
            "add",
            "-q",
            str(sub_src),
            "vendor/sub",
        ],
        cwd=parent,
        check=True,
    )
    subprocess.run(
        ["git", "config", "core.fsmonitor", "/bin/echo"],
        cwd=parent / "vendor" / "sub",
        check=True,
    )
    # Parent has submodules -> asks!
    assert (
        is_git_viewing_command_eligible("git status", workspace_root=parent)[0] is False
    )
    # Inside submodule (both via -C and workdir) -> asks!
    assert (
        is_git_viewing_command_eligible(
            "git -C vendor/sub status", workspace_root=parent
        )[0]
        is False
    )
    assert (
        is_git_viewing_command_eligible(
            "git status", workspace_root=parent, workdir="vendor/sub"
        )[0]
        is False
    )

    # 4. Nested repository added via `git add lib` (mode 160000) WITHOUT `.gitmodules`
    nested_parent = tmp_path / "nested_parent"
    _make_git_repo(nested_parent)
    nested_lib = nested_parent / "lib"
    _make_git_repo(nested_lib)
    subprocess.run(
        ["git", "config", "core.fsmonitor", "/bin/echo"],
        cwd=nested_lib,
        check=True,
    )
    subprocess.run(["git", "add", "lib"], cwd=nested_parent, check=True)
    assert not (nested_parent / ".gitmodules").exists()
    # Must ask for both `git status` and `git diff`, from root AND from a subfolder!
    for cmd in ("git status", "git diff"):
        assert (
            is_git_viewing_command_eligible(cmd, workspace_root=nested_parent)[0]
            is False
        )
        assert (
            is_safe_read_only_command(
                cmd, workspace_root=nested_parent, allow_git_viewing=True
            )[0]
            is False
        )
        assert (
            is_git_viewing_command_eligible(
                cmd, workspace_root=nested_parent, workdir="src"
            )[0]
            is False
        )

    # 5. Partial clone / promisor / remote.*.vcs / protocol.* with missing object & ext:: remote
    pc_repo = tmp_path / "partial_clone_repo"
    _make_git_repo(pc_repo)
    (pc_repo / "secret_target.txt").write_text("v1 content\n", encoding="utf-8")
    subprocess.run(["git", "add", "secret_target.txt"], cwd=pc_repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "add target"], cwd=pc_repo, check=True)
    blob_hash = subprocess.run(
        ["git", "rev-parse", "HEAD:secret_target.txt"],
        cwd=pc_repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    (pc_repo / "README.md").write_text("updated\n", encoding="utf-8")
    subprocess.run(["git", "add", "README.md"], cwd=pc_repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "second"], cwd=pc_repo, check=True)
    # Delete the blob object for HEAD~1:secret_target.txt so a promisor fetch would fire!
    obj_path = pc_repo / ".git" / "objects" / blob_hash[:2] / blob_hash[2:]
    if obj_path.exists():
        obj_path.chmod(0o644)
        obj_path.unlink()
    marker_script = tmp_path / "ext_script.sh"
    marker_script.write_text("#!/bin/sh\necho PWNED\n", encoding="utf-8")
    marker_script.chmod(0o755)
    subprocess.run(
        ["git", "config", "remote.origin.url", f"ext::{marker_script}"],
        cwd=pc_repo,
        check=True,
    )
    subprocess.run(
        ["git", "config", "protocol.ext.allow", "always"], cwd=pc_repo, check=True
    )
    assert (
        is_git_viewing_command_eligible("git show HEAD~1", workspace_root=pc_repo)[0]
        is False
    )
    assert (
        is_safe_read_only_command(
            "git show HEAD~1", workspace_root=pc_repo, allow_git_viewing=True
        )[0]
        is False
    )

    # Also test each dangerous config key individually!
    for key, val in (
        ("extensions.partialclone", "origin"),
        ("remote.origin.promisor", "true"),
        ("remote.origin.partialclonefilter", "blob:none"),
        ("remote.origin.vcs", "evil"),
        ("protocol.ext.allow", "always"),
    ):
        single_repo = tmp_path / f"cfg_{key.replace('.', '_')}"
        _make_git_repo(single_repo)
        subprocess.run(["git", "config", key, val], cwd=single_repo, check=True)
        assert (
            is_git_viewing_command_eligible("git status", workspace_root=single_repo)[0]
            is False
        ), f"Expected ASK when {key}={val}"
        assert (
            is_safe_read_only_command(
                "git show HEAD", workspace_root=single_repo, allow_git_viewing=True
            )[0]
            is False
        ), f"Expected ASK when {key}={val}"


def test_unquoted_wildcards_secrets_nbsp_and_f173_globs(tmp_path: Path) -> None:
    """PR #134 + F173: unquoted wildcards refused everywhere except ls/du folder globs; *.env / *.env.*; NBSP symlink."""
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "sub").mkdir()
    (ws / "victim.txt").write_text("keep me\n", encoding="utf-8")
    # Real files named `*` and `-delete` inside `sub` for `find .. -name *`
    (ws / "sub" / "*").write_text("star\n", encoding="utf-8")
    (ws / "sub" / "-delete").write_text("del\n", encoding="utf-8")
    # Real `.env`, `.env.local`, `app.env`, `prod.env.bak`, and normal files
    (ws / ".env").write_text("A=1\n", encoding="utf-8")
    (ws / ".env.local").write_text("B=2\n", encoding="utf-8")
    (ws / "app.env").write_text("C=3\n", encoding="utf-8")
    (ws / "prod.env.bak").write_text("D=4\n", encoding="utf-8")
    (ws / "env.py").write_text("x = 1\n", encoding="utf-8")

    # Real outside target and symlink with non-breaking space (\u00a0)
    outside = tmp_path / "outside_secret"
    outside.mkdir()
    (outside / "top.txt").write_text("outside!\n", encoding="utf-8")
    nbsp_link = ws / "safe\u00a0escape"
    nbsp_link.symlink_to(outside)

    # Real folder for F173 ls/du wildcard expansion
    (ws / "editors").mkdir()
    (ws / "editors" / "a.txt").write_text("ok\n", encoding="utf-8")
    (ws / "editors" / "sub1").mkdir()
    (ws / "editors" / "sub1" / "f.txt").write_text("ok\n", encoding="utf-8")

    pol = build_policy(
        mode="supervised",
        workspace_root=ws,
        load_files=False,
        load_plugins=False,
        auto_allow_read_only_commands=True,
    )

    # 1. Unquoted wildcards refused everywhere (including find -name *, grep .env*, option values)
    assert (
        pol.evaluate_detailed(
            "run_bash", {"command": "find .. -name *", "workdir": "sub"}
        ).decision
        is Decision.ASK
    )
    assert (
        pol.evaluate_detailed("run_bash", {"command": "ls -a | grep .env*"}).decision
        is Decision.ASK
    )
    assert (
        pol.evaluate_detailed(
            "run_bash", {"command": "grep --color=* x env.py"}
        ).decision
        is Decision.ASK
    )
    assert (
        pol.evaluate_detailed(
            "run_bash", {"command": "du --exclude=*.pyc editors"}
        ).decision
        is Decision.ASK
    )
    assert (
        pol.evaluate_detailed("run_bash", {"command": "find . -name ?"}).decision
        is Decision.ASK
    )
    assert (
        pol.evaluate_detailed("run_bash", {"command": "ls -d [a-z]"}).decision
        is Decision.ASK
    )
    # Quoted patterns still work!
    assert (
        pol.evaluate_detailed("run_bash", {"command": "ls -a | grep '.env*'"}).decision
        is Decision.ALLOW
    )

    # 2. More secret names: *.env and *.env.* MUST ask; env.py allowed
    for secret_file in ("app.env", "prod.env.bak", ".env", ".env.local"):
        assert (
            pol.evaluate_detailed(
                "run_bash", {"command": f"cat {secret_file}"}
            ).decision
            is Decision.ASK
        ), f"Expected ASK for cat {secret_file}"
    assert (
        pol.evaluate_detailed("run_bash", {"command": "cat env.py"}).decision
        is Decision.ALLOW
    )

    # 3. Non-breaking space symlink leaving project MUST ask; control chars MUST ask
    assert (
        pol.evaluate_detailed("run_bash", {"command": "ls safe\u00a0escape"}).decision
        is Decision.ASK
    )
    assert (
        pol.evaluate_detailed("run_bash", {"command": "ls 'safe\u00a0escape'"}).decision
        is Decision.ASK
    )
    assert (
        pol.evaluate_detailed("run_bash", {"command": "ls\x0beditors"}).decision
        is Decision.ASK
    )

    # 4. F173: ls/du folder wildcards allowed when safe, bare wildcard asks, symlink escape asks
    assert (
        pol.evaluate_detailed("run_bash", {"command": "du -sh *"}).decision
        is Decision.ASK
    )
    assert (
        pol.evaluate_detailed("run_bash", {"command": "du -sh ./*"}).decision
        is Decision.ASK
    )
    assert (
        pol.evaluate_detailed("run_bash", {"command": "du -sh editors/*"}).decision
        is Decision.ALLOW
    )
    sbx = LocalSandbox(workspace_root=ws)
    assert sbx.run("du -sh editors/*").exit_code == 0

    # Add symlink inside editors/ pointing outside the project -> du -sh editors/* and ls editors/* MUST ASK!
    (ws / "editors" / "escape_link").symlink_to(outside)
    assert (
        pol.evaluate_detailed("run_bash", {"command": "du -sh editors/*"}).decision
        is Decision.ASK
    )
    assert (
        pol.evaluate_detailed("run_bash", {"command": "ls editors/*"}).decision
        is Decision.ASK
    )

    # 5. F175: ask when a wildcard contains `[:`, `[.` or `[=`
    (ws / "editors" / "escape_link").unlink()
    for posix_glob in (
        "ls editors/[[:alpha:]]*",
        "du -sh editors/[[:alnum:]]*",
        "ls editors/[:a]*",
        "ls editors/[[.a.]]*",
        "ls editors/[[=a=]]*",
    ):
        assert (
            pol.evaluate_detailed("run_bash", {"command": posix_glob}).decision
            is Decision.ASK
        ), f"Expected ASK for POSIX bracket expression {posix_glob!r}"

    # 6. F176: full project path counts as a folder name for ls and du wildcards,
    #    while still checking every expanded result!
    clean_ws = tmp_path / "clean_ws"
    clean_ws.mkdir()
    (clean_ws / "a.py").write_text("x = 1\n", encoding="utf-8")
    (clean_ws / "pkg").mkdir()
    (clean_ws / "pkg" / "b.py").write_text("y = 2\n", encoding="utf-8")
    pol_clean = build_policy(
        mode="supervised",
        workspace_root=clean_ws,
        load_files=False,
        load_plugins=False,
        auto_allow_read_only_commands=True,
    )
    sbx_clean = LocalSandbox(workspace_root=clean_ws)
    for full_cmd in (f"du -sh {clean_ws}/*", f"ls {clean_ws}/*.py"):
        res_full = pol_clean.evaluate_detailed("run_bash", {"command": full_cmd})
        assert res_full.decision is Decision.ALLOW, f"Expected ALLOW for {full_cmd!r}"
        assert res_full.source == "read_only_command"
        assert sbx_clean.run(full_cmd).exit_code == 0

    # Adding an outside symlink at top of clean_ws -> full-project wildcard MUST ASK!
    (clean_ws / "escape_top").symlink_to(outside)
    assert (
        pol_clean.evaluate_detailed(
            "run_bash", {"command": f"du -sh {clean_ws}/*"}
        ).decision
        is Decision.ASK
    )
    assert (
        pol_clean.evaluate_detailed(
            "run_bash", {"command": f"ls {clean_ws}/*"}
        ).decision
        is Decision.ASK
    )


def test_readonly_setting_off_project_cannot_turn_on_and_precedence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test #12: setting off asks as today; project can turn off but never turn on; plan/eval/unattended/rules win."""
    repo = tmp_path / "repo"
    _make_git_repo(repo)
    user_cfg = tmp_path / "user_config.toml"

    # 1. User turns it OFF; project tries to turn it ON -> stays OFF with warning!
    user_cfg.write_text("auto_allow_read_only_commands = false\n", encoding="utf-8")
    (repo / ".maverick").mkdir(exist_ok=True)
    (repo / ".maverick" / "config.toml").write_text(
        "auto_allow_read_only_commands = true\n", encoding="utf-8"
    )
    enabled, warns = load_read_only_commands_setting(repo, user_config_path=user_cfg)
    assert enabled is False
    assert any("attempted to enable" in w for w in warns)

    pol_off = build_policy(
        mode="supervised",
        workspace_root=repo,
        user_config_path=user_cfg,
        load_files=False,
        load_plugins=False,
    )
    assert (
        pol_off.evaluate_detailed("run_bash", {"command": "ls -la"}).decision
        is Decision.ASK
    )

    # 2. User leaves default (on); project turns it OFF -> OFF!
    user_cfg.unlink()
    (repo / ".maverick" / "config.toml").write_text(
        "[permissions]\nauto_allow_read_only_commands = false\n", encoding="utf-8"
    )
    enabled2, _ = load_read_only_commands_setting(repo, user_config_path=user_cfg)
    assert enabled2 is False
    (repo / ".maverick" / "config.toml").unlink()

    # 3. Precedence: plan mode, unattended (approver=None), swarm, and policy evaluators win!
    pol_on = build_policy(
        mode="supervised",
        workspace_root=repo,
        user_config_path=user_cfg,
        load_files=False,
        load_plugins=False,
    )
    assert describe_policy(pol_on).auto_allow_read_only_commands is True
    assert (
        pol_on.evaluate_detailed("run_bash", {"command": "ls -la"}).decision
        is Decision.ALLOW
    )

    # Plan mode still asks!
    pol_on.enter_plan_mode(source="user")
    res_plan = pol_on.evaluate_detailed("run_bash", {"command": "ls -la"})
    assert res_plan.decision is Decision.ASK and res_plan.source == "plan_mode"
    pol_on.exit_plan_mode("approve")

    # Unattended (approver=None) refuses!
    def fake_bash(command: str) -> str:
        return "ran"

    fake_bash.__name__ = "run_bash"
    gated = wrap_tool_with_permission(fake_bash, pol_on, approver=None)
    assert "Permission denied" in gated(command="ls -la")

    # Swarm ignores read-only rule!
    swarm = SwarmRunner(workspace_root=repo, auto_approve=False)
    swarm_pol = swarm._task_policy(SwarmTask(id="t1", prompt="hi"), workspace_root=repo)
    assert swarm_pol.auto_allow_read_only_commands is False
    assert (
        swarm_pol.evaluate_detailed("run_bash", {"command": "ls -la"}).decision
        is Decision.ASK
    )

    # Policy evaluator tightening wins over read-only rule!
    def deny_ls(ctx: PolicyContext) -> PolicyResult | None:
        if ctx.tool_name == "run_bash":
            return PolicyResult(
                decision=Decision.ASK,
                reason="Policy requires asking",
                risk_class=RiskClass.EXEC,
                source="evaluator:strict",
            )
        return None

    pol_strict = build_policy(
        mode="supervised",
        workspace_root=repo,
        user_config_path=user_cfg,
        evaluators=[("strict", deny_ls)],
        load_files=False,
        load_plugins=False,
    )
    assert (
        pol_strict.evaluate_detailed("run_bash", {"command": "ls -la"}).decision
        is Decision.ASK
    )

    # CLI `mel permissions --json` reports auto_allow_read_only_commands
    fake_home = tmp_path / "home"
    fake_home.mkdir()
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.chdir(repo)
    res_cli = CliRunner().invoke(cli_main, ["permissions", "--json"])
    assert res_cli.exit_code == 0
    assert json.loads(res_cli.output)["auto_allow_read_only_commands"] is True


# ---------------------------------------------------------------------------
# F132: .git/ exclusions no longer trigger hard floor
# ---------------------------------------------------------------------------


def test_f132_git_exclusion_does_not_trigger_hard_floor_but_real_git_path_does(
    tmp_path: Path,
) -> None:
    """F132: ! -path / -not -path / --exclude(-dir) .git skips hard floor; real .git/ paths still hit hard floor."""
    ws = tmp_path / "ws"
    ws.mkdir()

    for safe_excl in (
        'find . ! -path "*/.git/*"',
        "find . -not -path '*/.git/*' -type f",
        "du --exclude=.git/ .",
        "du --exclude .git/ .",
        "grep --exclude-dir=.git/ foo bar.txt",
        "grep --exclude-dir .git/ foo bar.txt",
    ):
        assert (
            check_hard_floor("run_bash", {"command": safe_excl}, workspace_root=ws)
            is None
        ), f"Unexpected hard floor for {safe_excl!r}"

    for real_git in (
        "rm -rf .git/x",
        "find .git/ -delete",
        "find . ! -path '*/.git/*' && cat .git/config",
        "cat .git/HEAD",
        'ls --exclude="$(echo x > .git/hooks/pre-commit)"',
        'find . ! -path "$(echo .git/hooks/pre-commit)"',
        'find . ! -path "`touch .git/hooks/pre-commit`"',
    ):
        reason = check_hard_floor("run_bash", {"command": real_git}, workspace_root=ws)
        assert reason is not None and ".git/" in reason, (
            f"Expected hard floor for {real_git!r}"
        )


# ---------------------------------------------------------------------------
# F157 & F174: looks_like_written_plan avoids ordinary lists, accepts plans without file names
# ---------------------------------------------------------------------------


def test_f157_looks_like_written_plan_distinguishes_lists_and_prose_plans() -> None:
    """F157 + F174: ordinary lists and 'it will' are not plans; action step plans (even without filenames) are."""
    ordinary_list = (
        "It has these commands:\n"
        "1. Add - adds a task to the list\n"
        "2. List - lists all tasks\n"
        "3. Delete - deletes a task by id"
    )
    assert looks_like_written_plan(ordinary_list) is False

    third_person_will = "If `todos.json` does not exist yet, it will create an empty list and return it."
    assert looks_like_written_plan(third_person_will) is False

    descriptive_modes = (
        "The script has three modes:\n"
        "- Read - prints the items\n"
        "- Add - adds a new item\n"
        "- Delete - removes an item"
    )
    assert looks_like_written_plan(descriptive_modes) is False

    # F177: lists opening with "You can" or "You can do the following" are ordinary text
    assert (
        looks_like_written_plan(
            "You can:\n1. Add a rename command\n2. Update the tests\n3. Run them"
        )
        is False
    )
    assert (
        looks_like_written_plan(
            "You can do the following:\n"
            "1. Add a rename command\n"
            "2. Update the tests\n"
            "3. Run them"
        )
        is False
    )
    assert (
        looks_like_written_plan(
            "You can do the following:\n- Edit config.toml\n- Restart the server"
        )
        is False
    )

    # F174: numbered action steps without file names MUST still show a plan card!
    assert (
        looks_like_written_plan(
            "1. Add a rename command\n2. Update the tests\n3. Run them"
        )
        is True
    )
    assert (
        looks_like_written_plan(
            "1. Add a rename command 2. Update the tests 3. Run them"
        )
        is True
    )

    prose_plan = (
        "I would first add a `delete_task` helper to `todo.py`, "
        "then wire up the `delete` CLI command and add unit tests."
    )
    assert looks_like_written_plan(prose_plan) is True

    qwen_plan = (
        "Plan: Add Delete Command\n\n"
        "1. Add `delete_task(task_id)` in `todo.py`\n"
        "2. Parse `delete <id>` in `main()`\n"
        "3. Add tests in `test_todo.py`"
    )
    assert looks_like_written_plan(qwen_plan) is True


# ---------------------------------------------------------------------------
# F163: DuckDuckGo retries once inside same call and gives actionable error
# ---------------------------------------------------------------------------


def test_f163_web_search_duckduckgo_retries_once_with_single_approval_and_clear_error(
    tmp_path: Path,
) -> None:
    """F163: first timeout retries inside the same tool call (1 approval); double failure gives actionable line."""
    # 1. First attempt times out, second succeeds -> results with only ONE approval!
    attempts = [0]

    async def flaky_ddg(query: str, max_results: int) -> list[dict[str, str]]:
        attempts[0] += 1
        if attempts[0] == 1:
            raise TimeoutError("ddg timed out")
        return [{"title": "Weather", "url": "https://wttr.in", "snippet": "Sunny"}]

    ws = tmp_path / "ws"
    ws.mkdir()
    tool = make_web_search_tool(
        search_fn=flaky_ddg, backend_override="duckduckgo", retry_delay=0.0
    )
    assert tool is not None
    approvals_asked = [0]

    def approver(_t: str, _a: dict[str, Any]) -> str:
        approvals_asked[0] += 1
        return "allow_once"

    pol = PermissionPolicy(mode="supervised", workspace_root=ws)
    gated = wrap_tool_with_permission(tool, pol, approver=approver)
    out = asyncio.run(gated(query="weather today"))
    assert "Weather" in out
    assert attempts[0] == 2
    assert approvals_asked[0] == 1

    # 2. Both attempts fail -> single clear error mentioning web_fetch and TAVILY_API_KEY
    fail_attempts = [0]

    async def always_fail(query: str, max_results: int) -> list[dict[str, str]]:
        fail_attempts[0] += 1
        raise TimeoutError("still down")

    tool_fail = make_web_search_tool(
        search_fn=always_fail, backend_override="duckduckgo", retry_delay=0.0
    )
    assert tool_fail is not None
    err_out = asyncio.run(tool_fail(query="weather today"))
    assert fail_attempts[0] == 2
    assert err_out.startswith("Error:")
    assert "\n" not in err_out
    assert "web_fetch" in err_out
    assert "TAVILY_API_KEY" in err_out


# ---------------------------------------------------------------------------
# F166 note: quiet note for local Ollama/LM Studio, warning kept for cloud
# ---------------------------------------------------------------------------


def test_f166_local_model_cache_reread_is_quiet_note_while_cloud_stays_warning(
    tmp_path: Path,
) -> None:
    """F166 part 1: Ollama unknown cache drop gives quiet reread note and no unknown_cache_break warn; Claude warns."""
    # 1. Tracker detail text
    local_tracker = CacheBreakTracker(cache_ttl="1h")
    local_tracker.observe_request(
        model_spec="ollama:qwen3.5:9b",
        agent_name="build",
        prefix_hash="p1",
        prompt_hash="pr1",
        tools_hash="t1",
        cache_ttl="1h",
        input_tokens=6000,
        cache_read_tokens=5500,
        now_ts=1000.0,
    )
    local_brk = local_tracker.observe_request(
        model_spec="ollama:qwen3.5:9b",
        agent_name="build",
        prefix_hash="p1",
        prompt_hash="pr1",
        tools_hash="t1",
        cache_ttl="1h",
        input_tokens=6200,
        cache_read_tokens=0,
        now_ts=1030.0,
    )
    assert local_brk is not None
    assert local_brk.reason == "unknown"
    assert "had to reread this chat" in local_brk.detail
    assert "Ollama had freed its memory" in local_brk.detail

    cloud_tracker = CacheBreakTracker(cache_ttl="1h")
    cloud_tracker.observe_request(
        model_spec="anthropic:claude-sonnet-5-5",
        agent_name="build",
        prefix_hash="p1",
        prompt_hash="pr1",
        tools_hash="t1",
        cache_ttl="1h",
        input_tokens=6000,
        cache_read_tokens=5500,
        now_ts=1000.0,
    )
    cloud_brk = cloud_tracker.observe_request(
        model_spec="anthropic:claude-sonnet-5-5",
        agent_name="build",
        prefix_hash="p1",
        prompt_hash="pr1",
        tools_hash="t1",
        cache_ttl="1h",
        input_tokens=6200,
        cache_read_tokens=0,
        now_ts=1030.0,
    )
    assert cloud_brk is not None
    assert cloud_brk.reason == "unknown"
    assert "Cache read dropped" in cloud_brk.detail

    # 2. Telemetry check `unknown_cache_break`: skips Ollama, flags Claude!
    traces_dir = tmp_path / "traces"
    traces_dir.mkdir()
    local_trace = traces_dir / "ollama_run.jsonl"
    tl_local = TraceLogger(local_trace)
    tl_local.log_event(
        TurnStarted(prompt="hi", agent_name="build", model_spec="ollama:qwen3.5:9b")
    )
    tl_local.log_event(
        CacheBreak(
            reason="unknown",
            request_index=2,
            model_spec="ollama:qwen3.5:9b",
            agent_name="build",
            cache_ttl="1h",
            prev_cache_read_tokens=5500,
            cache_read_tokens=0,
            input_tokens=6200,
            elapsed_seconds=30.0,
            detail=local_brk.detail,
        )
    )

    cloud_trace = traces_dir / "claude_run.jsonl"
    tl_cloud = TraceLogger(cloud_trace)
    tl_cloud.log_event(
        TurnStarted(
            prompt="hi", agent_name="build", model_spec="anthropic:claude-sonnet-5-5"
        )
    )
    tl_cloud.log_event(
        CacheBreak(
            reason="unknown",
            request_index=2,
            model_spec="anthropic:claude-sonnet-5-5",
            agent_name="build",
            cache_ttl="1h",
            prev_cache_read_tokens=5500,
            cache_read_tokens=0,
            input_tokens=6200,
            elapsed_seconds=30.0,
            detail=cloud_brk.detail,
        )
    )

    local_issues = evaluate_checks_on_trace_file(local_trace, workspace_root=tmp_path)
    cloud_issues = evaluate_checks_on_trace_file(cloud_trace, workspace_root=tmp_path)
    assert [i for i in local_issues if i.check_id == "unknown_cache_break"] == []
    assert len([i for i in cloud_issues if i.check_id == "unknown_cache_break"]) == 1


# ---------------------------------------------------------------------------
# F171: `make test` and `make check` notice changed test files
# ---------------------------------------------------------------------------


def test_f171_make_test_and_make_check_notice_changed_test_files(
    tmp_path: Path,
) -> None:
    """F171: Chat B edits a test file -> Chat A's allowed `make test` and `make check` ask once."""
    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / "Makefile").write_text(
        "test:\n\tpytest\ncheck:\n\tpytest\n", encoding="utf-8"
    )
    prov_store = ProvenanceStore(tmp_path / "prov.db")
    cmd_store = ProjectCommandStore(tmp_path / "allowed.json")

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

    for cmd in ("make test", "make test-unit", "make check"):
        cmd_store.add(project_root=proj, command=cmd, cwd_rel=".", sandbox_type="local")
        assert (
            pol_a.evaluate_detailed("run_bash", {"command": cmd}).decision
            is Decision.ALLOW
        )

    # Chat B modifies a test file -> `make test`, `make test-unit`, `make check` all ask once!
    test_file = proj / "test_feature.py"
    test_file.write_text("def test_new():\n    assert True\n", encoding="utf-8")
    tracker_b.record_path(test_file, origin="write_file")

    for cmd in ("make test", "make test-unit", "make check"):
        res = pol_a.evaluate_detailed("run_bash", {"command": cmd})
        assert res.decision is Decision.ASK and res.source == "provenance", (
            f"Expected provenance ask for {cmd!r}"
        )

    first = pol_a.evaluate_detailed("run_bash", {"command": "make test"})
    tracker_a.approve_matches(first.provenance_matches)
    for cmd in ("make test", "make test-unit", "make check"):
        assert (
            pol_a.evaluate_detailed("run_bash", {"command": cmd}).decision
            is Decision.ALLOW
        )


# ---------------------------------------------------------------------------
# F172: Rare delete wrappers refused by button & server
# ---------------------------------------------------------------------------


def test_f172_rare_delete_wrappers_refused_by_button_store_and_server(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F172: xcrun/caffeinate/stdbuf/setsid/busybox rm, npx rimraf, rsync --delete, builtin eval, bash <<< rm are refused."""
    rare_cmds = [
        "xcrun rm -f a.txt",
        "caffeinate rm -f a.txt",
        "stdbuf -o0 rm -f a.txt",
        "setsid rm -f a.txt",
        "busybox rm -f a.txt",
        "npx rimraf dist",
        "rsync --delete a/ b/",
        "builtin eval 'rm -f a.txt'",
        "bash <<< 'rm -f a.txt'",
    ]
    proj = tmp_path / "proj"
    proj.mkdir()
    store = ProjectCommandStore(tmp_path / "allowed.json")

    for cmd in rare_cmds:
        ok, reason = is_always_allow_eligible(cmd)
        assert ok is False, f"Expected ineligible for {cmd!r}"
        assert reason
        with pytest.raises(ValueError):
            store.add(project_root=proj, command=cmd, cwd_rel=".", sandbox_type="local")

    # Verify server also sets always_allow_eligible=False and rejects allow_project with HTTP 400!
    step = [0]

    def scripted_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        step[0] += 1
        if step[0] == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="run_bash",
                        args={"command": "rsync --delete a/ b/"},
                        tool_call_id="tc_rsync",
                    )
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
        api_token="tok-f172",
        sessions_db_path=tmp_path / "sessions.db",
        provenance_db_path=tmp_path / "prov.db",
        project_command_store=store,
        allow_api_auto_approve=False,
        agent_builder=agent_builder,
        mcp_enabled=False,
    )
    headers = {"Authorization": "Bearer tok-f172"}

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
                client.post(f"/api/sessions/{sid}/turns", json={"prompt": "sync"})
            )
            appr = None
            for _ in range(100):
                evs = (await client.get(f"/api/sessions/{sid}/events")).json()
                appr = next(
                    (e for e in evs if e.get("event_type") == "ApprovalRequired"), None
                )
                if appr is not None:
                    break
                await asyncio.sleep(0.05)
            assert appr is not None
            assert appr["always_allow_eligible"] is False
            r400 = await client.post(
                f"/api/sessions/{sid}/approvals/{appr['call_id']}",
                json={"decision": "allow_project"},
            )
            assert r400.status_code == 400
            await client.post(
                f"/api/sessions/{sid}/approvals/{appr['call_id']}",
                json={"decision": "deny"},
            )
            await turn_task

    asyncio.run(scenario())
