"""Tests for M49 PR 2 (Phase 4 read-only command rule + Phase 5 fixes F132, F157, F163, F166 note, F171, F172)."""

from __future__ import annotations

import asyncio
import json
import os
import stat
import subprocess
from pathlib import Path
from typing import Any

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

from maverick_harness.agent.loop import CodingAgent
from maverick_harness.agents.delegate import build_agent_from_spec
from maverick_harness.cli import main as cli_main
from maverick_harness.harness.cache import CacheBreakTracker
from maverick_harness.harness.events import CacheBreak, TurnStarted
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
    is_safe_read_only_command,
    load_read_only_commands_setting,
)
from maverick_harness.permissions.risk import RiskClass
from maverick_harness.permissions.summary import describe_policy
from maverick_harness.server.app import create_app
from maverick_harness.telemetry.checks import evaluate_checks_on_trace_file
from maverick_harness.tools.interaction import looks_like_written_plan
from maverick_harness.tools.web import make_web_search_tool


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
    """Test #10: real du, ls, find | sort | tail, cat/grep on named files, and git status/diff/log/show run without asking."""
    repo = tmp_path / "repo"
    _make_git_repo(repo)
    pol = build_policy(
        mode="supervised",
        workspace_root=repo,
        load_files=False,
        load_plugins=False,
        auto_allow_read_only_commands=True,
    )

    safe_cmds = [
        "pwd",
        "ls",
        "ls -la",
        "ls -lh src",
        "du -sh .",
        "du -h -d 1 . 2>/dev/null | sort -h",
        "du --max-depth=1 -h src",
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
        "git status",
        "git status --short",
        "git diff --stat",
        "git log -n 5 --oneline",
        "git show HEAD --stat",
        "git --no-pager log -3 --oneline",
        "ls src && pwd",
    ]

    for cmd in safe_cmds:
        res = pol.evaluate_detailed("run_bash", {"command": cmd})
        assert res.decision is Decision.ALLOW, f"Expected ALLOW for {cmd!r}, got {res}"
        assert res.source == "read_only_command"
        assert res.reason == "Read-only command"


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
    git_cfg = repo / ".git" / "config"
    orig_cfg = git_cfg.read_text(encoding="utf-8")
    for dangerous_block in (
        "\n[core]\n\tfsmonitor = /tmp/evil.sh\n",
        "\n[core]\n\tpager = /tmp/evil.sh\n",
        "\n[diff]\n\texternal = /tmp/evil.sh\n",
        "\n[alias]\n\tst = !echo pwned\n",
    ):
        git_cfg.write_text(orig_cfg + dangerous_block, encoding="utf-8")
        res_git = pol.evaluate_detailed("run_bash", {"command": "git status"})
        assert res_git.decision is Decision.ASK, (
            f"Expected git status to ASK with config snippet {dangerous_block!r}"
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
    ):
        reason = check_hard_floor("run_bash", {"command": real_git}, workspace_root=ws)
        assert reason is not None and ".git/" in reason, (
            f"Expected hard floor for {real_git!r}"
        )


# ---------------------------------------------------------------------------
# F157: looks_like_written_plan avoids ordinary lists and 'it will', accepts prose plan
# ---------------------------------------------------------------------------


def test_f157_looks_like_written_plan_distinguishes_lists_and_prose_plans() -> None:
    """F157: ordinary lists and 'it will' are not plans; 'I would first..., then...' and 'Plan: ...' are."""
    ordinary_list = (
        "It has these commands:\n"
        "1. Add - adds a task to the list\n"
        "2. List - lists all tasks\n"
        "3. Delete - deletes a task by id"
    )
    assert looks_like_written_plan(ordinary_list) is False

    third_person_will = "If `todos.json` does not exist yet, it will create an empty list and return it."
    assert looks_like_written_plan(third_person_will) is False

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
