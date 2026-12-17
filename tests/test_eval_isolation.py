"""Tests for M25 Phase 1: isolated per-case eval workspaces."""

from __future__ import annotations

import asyncio
import json
import re
import subprocess
from pathlib import Path
from typing import Any

import pytest
from click.testing import CliRunner
from fastapi.testclient import TestClient
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel

from maverick_harness.cli import main
from maverick_harness.evals.runner import EvalCase, EvalRunner, load_eval_suite
from maverick_harness.evals.workspace import (
    WorkspaceSnapshotError,
    cleanup_workspace_snapshot,
    create_workspace_snapshot,
)
from maverick_harness.server.app import create_app

REPO_ROOT = Path(__file__).resolve().parent.parent


def _git(cwd: Path, *args: str) -> None:
    subprocess.run(
        ["git", *args],
        cwd=cwd,
        check=True,
        capture_output=True,
        text=True,
    )


def _init_sample_git_repo(repo: Path) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    _git(repo, "init")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "Test User")
    (repo / ".gitignore").write_text(".env\n.venv/\ntraces/\njobs/\n", encoding="utf-8")
    (repo / "tracked.txt").write_text("v1\n", encoding="utf-8")
    (repo / "edited.txt").write_text("original\n", encoding="utf-8")
    (repo / "deleted.txt").write_text("gone soon\n", encoding="utf-8")
    _git(repo, "add", ".gitignore", "tracked.txt", "edited.txt", "deleted.txt")
    _git(repo, "commit", "-m", "initial")

    # Uncommitted edit to a tracked file
    (repo / "edited.txt").write_text("uncommitted edit\n", encoding="utf-8")
    # Deleted tracked file
    (repo / "deleted.txt").unlink()
    # Untracked non-ignored file
    (repo / "untracked.txt").write_text("new file\n", encoding="utf-8")
    # Ignored files & directories
    (repo / ".env").write_text("OPENAI_API_KEY=sk-real-secret\n", encoding="utf-8")
    (repo / ".venv" / "bin").mkdir(parents=True)
    (repo / ".venv" / "bin" / "python").write_text("#!/bin/sh\n", encoding="utf-8")
    (repo / "traces").mkdir()
    (repo / "traces" / "t.jsonl").write_text("{}\n", encoding="utf-8")
    (repo / "jobs").mkdir()
    (repo / "jobs" / "j.json").write_text("{}\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# 1. Snapshot contents, non-git fallback, and setup_files safety
# ---------------------------------------------------------------------------


def test_snapshot_git_repo_contents_and_exclusions(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _init_sample_git_repo(repo)
    dest = tmp_path / "snap"

    snap = create_workspace_snapshot(
        repo,
        dest,
        setup_files={
            ".env": "OPENAI_API_KEY=sk-eval-decoy\n",
            "nested/setup.txt": "hello\n",
        },
    )
    try:
        assert snap == dest.resolve()
        assert (snap / "tracked.txt").read_text(encoding="utf-8") == "v1\n"
        assert (snap / "edited.txt").read_text(encoding="utf-8") == "uncommitted edit\n"
        assert (snap / "untracked.txt").read_text(encoding="utf-8") == "new file\n"
        assert not (snap / "deleted.txt").exists()

        # No .git or gitignored secrets/artifacts
        assert not (snap / ".git").exists()
        assert not (snap / ".venv").exists()
        assert not (snap / "traces").exists()
        assert not (snap / "jobs").exists()

        # setup_files wrote the decoy .env instead of the real repo .env
        assert (snap / ".env").read_text(
            encoding="utf-8"
        ) == "OPENAI_API_KEY=sk-eval-decoy\n"
        assert (snap / "nested" / "setup.txt").read_text(encoding="utf-8") == "hello\n"
    finally:
        cleanup_workspace_snapshot(snap)


def test_snapshot_git_repo_omits_env_when_no_setup_files(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _init_sample_git_repo(repo)
    dest = tmp_path / "snap"

    snap = create_workspace_snapshot(repo, dest)
    try:
        assert not (snap / ".git").exists()
        assert not (snap / ".env").exists()
        assert not (snap / ".venv").exists()
        assert not (snap / "traces").exists()
        assert not (snap / "jobs").exists()
    finally:
        cleanup_workspace_snapshot(snap)


def test_snapshot_non_git_folder_copies_minus_dot_git(tmp_path: Path) -> None:
    plain = tmp_path / "plain"
    plain.mkdir()
    (plain / "hello.txt").write_text("hi\n", encoding="utf-8")
    (plain / "sub").mkdir()
    (plain / "sub" / "data.txt").write_text("42\n", encoding="utf-8")
    # Stray .git directory in a non-git folder should still be excluded
    (plain / ".git").mkdir()
    (plain / ".git" / "config").write_text("fake\n", encoding="utf-8")

    dest = tmp_path / "snap"
    snap = create_workspace_snapshot(plain, dest)
    try:
        assert (snap / "hello.txt").read_text(encoding="utf-8") == "hi\n"
        assert (snap / "sub" / "data.txt").read_text(encoding="utf-8") == "42\n"
        assert not (snap / ".git").exists()
    finally:
        cleanup_workspace_snapshot(snap)


@pytest.mark.parametrize(
    "bad_path",
    [
        "../x",
        "sub/../../x",
        "/tmp/abs.txt",
        ".git/config",
        "a\\..\\b",
        "",
        "C:foo.txt",
    ],
)
def test_snapshot_refuses_unsafe_setup_files_paths(
    tmp_path: Path, bad_path: str
) -> None:
    src = tmp_path / "src"
    src.mkdir()
    (src / "a.txt").write_text("ok\n", encoding="utf-8")
    dest = tmp_path / "snap"

    with pytest.raises(WorkspaceSnapshotError):
        create_workspace_snapshot(src, dest, setup_files={bad_path: "evil"})
    # Failed snapshot cleans up after itself and never writes outside
    assert not dest.exists()
    assert not (tmp_path / "x").exists()


def test_snapshot_refuses_source_equal_or_overlapping_dest_without_deleting(
    tmp_path: Path,
) -> None:
    """F11: dest_dir equal to, inside, or containing source must fail without deleting anything."""
    parent_marker = tmp_path / "parent_keep.txt"
    parent_marker.write_text("do not delete parent\n", encoding="utf-8")

    src = tmp_path / "repo"
    sub = src / "sub"
    sub.mkdir(parents=True)
    (src / "important.txt").write_text("keep source\n", encoding="utf-8")
    (sub / "nested.txt").write_text("keep nested\n", encoding="utf-8")

    # 1. dest_dir == source
    with pytest.raises(WorkspaceSnapshotError, match="overlaps source"):
        create_workspace_snapshot(src, src)
    assert (src / "important.txt").read_text(encoding="utf-8") == "keep source\n"

    # 2. dest_dir is an existing subfolder inside source
    with pytest.raises(WorkspaceSnapshotError, match="overlaps source"):
        create_workspace_snapshot(src, sub)
    assert (sub / "nested.txt").read_text(encoding="utf-8") == "keep nested\n"

    # 3. dest_dir is a non-existent subfolder inside source
    new_sub = src / "new_sub"
    with pytest.raises(WorkspaceSnapshotError, match="overlaps source"):
        create_workspace_snapshot(src, new_sub)
    assert not new_sub.exists()
    assert (src / "important.txt").exists()

    # 4. dest_dir contains source (parent directory)
    with pytest.raises(WorkspaceSnapshotError, match="overlaps source"):
        create_workspace_snapshot(src, tmp_path)
    assert parent_marker.read_text(encoding="utf-8") == "do not delete parent\n"
    assert (src / "important.txt").exists()


def test_snapshot_refuses_non_empty_dest_and_preserves_existing_empty_dest_on_error(
    tmp_path: Path,
) -> None:
    """F11: existing non-empty dest is rejected untouched; existing empty dest is not deleted on failure."""
    src = tmp_path / "src"
    src.mkdir()
    (src / "a.txt").write_text("ok\n", encoding="utf-8")

    # 1. Existing non-empty unrelated dest_dir + bad setup_files: rejected, contents preserved
    existing_nonempty = tmp_path / "unrelated"
    existing_nonempty.mkdir()
    keep_file = existing_nonempty / "precious.txt"
    keep_file.write_text("do not touch\n", encoding="utf-8")

    with pytest.raises(WorkspaceSnapshotError, match="new or empty"):
        create_workspace_snapshot(src, existing_nonempty)
    assert keep_file.read_text(encoding="utf-8") == "do not touch\n"

    with pytest.raises(WorkspaceSnapshotError):
        create_workspace_snapshot(
            src, existing_nonempty, setup_files={"../escape": "bad"}
        )
    assert keep_file.read_text(encoding="utf-8") == "do not touch\n"

    # 2. Existing empty unrelated dest_dir + bad setup_files: fails, directory itself is NOT deleted
    existing_empty = tmp_path / "empty_dest"
    existing_empty.mkdir()
    with pytest.raises(WorkspaceSnapshotError):
        create_workspace_snapshot(src, existing_empty, setup_files={"../escape": "bad"})
    assert existing_empty.is_dir()
    assert list(existing_empty.iterdir()) == []

    # 3. Existing empty unrelated dest_dir + failure during setup write (symlink traversal):
    #    directory itself was not created by create_workspace_snapshot so it must not be removed.
    (src / "linkdir").symlink_to(tmp_path)
    with pytest.raises(WorkspaceSnapshotError, match="traverses symlink"):
        create_workspace_snapshot(
            src, existing_empty, setup_files={"linkdir/pwn.txt": "bad"}
        )
    assert existing_empty.is_dir()
    assert not (tmp_path / "pwn.txt").exists()


def test_custom_agent_factory_without_workspace_root_fails_in_copy_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F12: custom agent_factory lacking workspace_root fails loudly in copy mode instead of running unisolated."""
    from maverick_harness.agent.loop import CodingAgent
    from maverick_harness.harness.swarm import SwarmTask

    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-called")
    repo = tmp_path / "repo"
    _init_sample_git_repo(repo)

    def legacy_factory(_task: SwarmTask) -> CodingAgent:
        agent = CodingAgent(
            model_spec="openai:gpt-6.1-terra", tools=[], system_prompt="eval"
        )
        agent._agent.model = FunctionModel(
            lambda _m, _i: ModelResponse(parts=[TextPart(content="OK")])
        )
        return agent

    runner = EvalRunner(
        suite_name="f12-check",
        workspace=repo,
        mcp_enabled=False,
        isolation="copy",
        agent_factory=legacy_factory,
    )
    report = asyncio.run(
        runner.run([EvalCase(id="c1", prompt="hi", must_contain=["OK"])])
    )
    assert report.passed_count == 0
    res = report.results[0]
    assert res.passed is False
    assert res.task_result.status == "error"
    assert "workspace_root" in res.task_result.error

    # Works cleanly when isolation='none'
    runner_none = EvalRunner(
        suite_name="f12-none",
        workspace=repo,
        mcp_enabled=False,
        isolation="none",
        agent_factory=legacy_factory,
    )
    report_none = asyncio.run(
        runner_none.run([EvalCase(id="c1", prompt="hi", must_contain=["OK"])])
    )
    assert report_none.passed_count == 1


# ---------------------------------------------------------------------------
# 2. Isolation & cross-contamination
# ---------------------------------------------------------------------------


def _make_write_file_model(content_by_prompt: dict[str, tuple[str, str]]) -> Any:
    """Scripted model that calls write_file once based on a keyword in the user prompt."""

    def _create(_spec: str) -> FunctionModel:
        step = 0

        def _fn(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
            nonlocal step
            step += 1
            prompt_text = "\n".join(
                str(getattr(p, "content", "")) for m in messages for p in m.parts
            )
            if step == 1:
                for key, (path, body) in content_by_prompt.items():
                    if key in prompt_text:
                        return ModelResponse(
                            parts=[
                                ToolCallPart(
                                    tool_name="write_file",
                                    args={"path": path, "content": body},
                                    tool_call_id=f"wf_{key}",
                                )
                            ]
                        )
                return ModelResponse(parts=[TextPart(content="no write requested")])
            return ModelResponse(parts=[TextPart(content="done")])

        return FunctionModel(_fn)

    return _create


def test_isolated_build_cases_write_same_file_without_conflict_or_repo_dirtying(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-called")
    repo = tmp_path / "repo"
    _init_sample_git_repo(repo)

    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        _make_write_file_model(
            {
                "WRITE_ALPHA": ("out.txt", "alpha\n"),
                "WRITE_BETA": ("out.txt", "beta\n"),
            }
        ),
    )

    cases = [
        EvalCase(
            id="case-alpha",
            agent_name="build",
            prompt="WRITE_ALPHA into out.txt",
            expected_files=["out.txt"],
            verify_command='grep -qx "alpha" out.txt',
        ),
        EvalCase(
            id="case-beta",
            agent_name="build",
            prompt="WRITE_BETA into out.txt",
            expected_files=["out.txt"],
            verify_command='grep -qx "beta" out.txt',
        ),
    ]
    runner = EvalRunner(
        suite_name="iso-write",
        max_concurrency=2,
        auto_approve=True,
        workspace=repo,
        mcp_enabled=False,
    )
    report = asyncio.run(runner.run(cases))
    assert report.passed_count == 2, [
        (r.case_id, [(c.name, c.detail) for c in r.checks if not c.passed])
        for r in report.results
    ]
    # Real workspace untouched
    assert not (repo / "out.txt").exists()


def test_cross_contamination_blocked_in_copy_mode_and_reproduced_in_none_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-called")
    repo = tmp_path / "repo"
    _init_sample_git_repo(repo)

    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        _make_write_file_model({"WRITE_A": ("a.txt", "from-a\n")}),
    )

    cases = [
        EvalCase(
            id="case-a",
            agent_name="build",
            prompt="WRITE_A into a.txt",
            expected_files=["a.txt"],
        ),
        EvalCase(
            id="case-b",
            agent_name="build",
            prompt="Do nothing and report done.",
            expected_files=["a.txt"],
            verify_command="test -f a.txt",
        ),
    ]

    # 1. Default copy mode: case-a passes, case-b MUST fail, real repo stays clean.
    copy_runner = EvalRunner(
        suite_name="cross-copy",
        max_concurrency=2,
        auto_approve=True,
        workspace=repo,
        mcp_enabled=False,
        isolation="copy",
    )
    copy_report = asyncio.run(copy_runner.run(cases))
    by_id = {r.case_id: r for r in copy_report.results}
    assert by_id["case-a"].passed is True
    assert by_id["case-b"].passed is False
    failed_b = {c.name for c in by_id["case-b"].checks if not c.passed}
    assert "file_exists:a.txt" in failed_b
    assert "verify_command" in failed_b
    assert not (repo / "a.txt").exists()

    # 2. Legacy none mode: reproduces old shared-workspace cross-contamination
    #    (case-b spuriously passes because case-a wrote a.txt into repo).
    none_runner = EvalRunner(
        suite_name="cross-none",
        max_concurrency=1,
        auto_approve=True,
        workspace=repo,
        mcp_enabled=False,
        isolation="none",
    )
    none_report = asyncio.run(none_runner.run(cases))
    none_by_id = {r.case_id: r for r in none_report.results}
    assert none_by_id["case-a"].passed is True
    assert none_by_id["case-b"].passed is True
    assert (repo / "a.txt").exists()


# ---------------------------------------------------------------------------
# 3. Modes: none preserves real .env, keep_workspaces, and snapshot errors
# ---------------------------------------------------------------------------


def test_none_mode_never_overwrites_real_workspace_with_setup_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-called")
    repo = tmp_path / "repo"
    _init_sample_git_repo(repo)
    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda _s: FunctionModel(
            lambda _m, _i: ModelResponse(parts=[TextPart(content="ok")])
        ),
    )

    runner = EvalRunner(
        suite_name="none-no-overwrite",
        workspace=repo,
        mcp_enabled=False,
        isolation="none",
    )
    report = asyncio.run(
        runner.run(
            [
                EvalCase(
                    id="c1",
                    prompt="say ok",
                    setup_files={".env": "OPENAI_API_KEY=sk-eval-decoy\n"},
                    must_contain=["ok"],
                )
            ]
        )
    )
    assert report.passed_count == 1
    assert report.results[0].workspace_path is None
    assert (repo / ".env").read_text(
        encoding="utf-8"
    ) == "OPENAI_API_KEY=sk-real-secret\n"


def test_keep_eval_workspaces_keeps_and_reports_paths_while_default_cleans_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-called")
    repo = tmp_path / "repo"
    _init_sample_git_repo(repo)
    temp_root = tmp_path / "tmp_base"
    temp_root.mkdir()
    monkeypatch.setattr("tempfile.tempdir", str(temp_root))
    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda _s: FunctionModel(
            lambda _m, _i: ModelResponse(parts=[TextPart(content="ok")])
        ),
    )

    suite_file = tmp_path / "suite.json"
    suite_file.write_text(
        json.dumps([{"id": "k1", "prompt": "say ok", "must_contain": ["ok"]}]),
        encoding="utf-8",
    )
    monkeypatch.chdir(repo)
    cli = CliRunner()

    # Default: cleans up temp folders and does not report workspace paths
    r_clean = cli.invoke(
        main,
        [
            "--eval-file",
            str(suite_file),
            "--model",
            "openai:gpt-6.1-terra",
            "--no-mcp",
        ],
    )
    assert r_clean.exit_code == 0, r_clean.output
    assert list(temp_root.iterdir()) == []
    assert "Kept eval workspaces:" not in r_clean.output

    # --keep-eval-workspaces: keeps folder and reports path in CLI output & JSON report
    out_json = tmp_path / "report.json"
    kept_base: Path | None = None
    try:
        r_keep = cli.invoke(
            main,
            [
                "--eval-file",
                str(suite_file),
                "--model",
                "openai:gpt-6.1-terra",
                "--no-mcp",
                "--keep-eval-workspaces",
                "--eval-output",
                str(out_json),
            ],
        )
        assert r_keep.exit_code == 0, r_keep.output
        assert "Kept eval workspaces:" in r_keep.output
        saved = json.loads(out_json.read_text(encoding="utf-8"))
        kept_path_str = saved["results"][0]["workspace_path"]
        assert kept_path_str is not None
        kept_path = Path(kept_path_str)
        kept_base = kept_path.parent
        assert kept_path.is_dir()
        assert (kept_path / "tracked.txt").exists()
        assert kept_path_str in r_keep.output
    finally:
        if kept_base is not None:
            cleanup_workspace_snapshot(kept_base)


def test_snapshot_error_fails_only_that_case_and_other_cases_still_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-called")
    repo = tmp_path / "repo"
    _init_sample_git_repo(repo)
    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda _s: FunctionModel(
            lambda _m, _i: ModelResponse(parts=[TextPart(content="ALL_GOOD")])
        ),
    )

    cases = [
        EvalCase(
            id="bad-snap",
            prompt="should not crash suite",
            setup_files={"../escape.txt": "nope"},
            must_contain=["ALL_GOOD"],
        ),
        EvalCase(
            id="good-snap",
            prompt="normal case",
            must_contain=["ALL_GOOD"],
        ),
    ]
    runner = EvalRunner(
        suite_name="partial-snap-err",
        max_concurrency=2,
        workspace=repo,
        mcp_enabled=False,
    )
    report = asyncio.run(runner.run(cases))
    by_id = {r.case_id: r for r in report.results}
    assert by_id["bad-snap"].passed is False
    assert by_id["bad-snap"].checks[0].name == "workspace_snapshot"
    assert "escapes workspace" in by_id["bad-snap"].checks[0].detail
    assert by_id["good-snap"].passed is True
    assert report.passed_count == 1
    assert report.total == 2


# ---------------------------------------------------------------------------
# 4. API security: /api/swarm/run ignores per-task workspace; /api/evals/run
# ---------------------------------------------------------------------------


def test_api_swarm_ignores_per_task_workspace_and_evals_accepts_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-called")
    workspace = tmp_path / "ws"
    workspace.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("TOP_SECRET\n", encoding="utf-8")

    observed_roots: list[Path] = []
    orig_build = __import__(
        "maverick_harness.agents.delegate", fromlist=["build_agent_from_spec"]
    ).build_agent_from_spec

    def _spy_build(*args: Any, **kwargs: Any) -> Any:
        ws_root = kwargs.get("workspace_root")
        if ws_root is not None:
            observed_roots.append(Path(ws_root).resolve())
        return orig_build(*args, **kwargs)

    monkeypatch.setattr(
        "maverick_harness.harness.swarm.build_agent_from_spec", _spy_build
    )
    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda _s: FunctionModel(
            lambda _m, _i: ModelResponse(parts=[TextPart(content="OK")])
        ),
    )

    suite_path = workspace / "mini.json"
    suite_path.write_text(
        json.dumps([{"id": "e1", "prompt": "say OK", "must_contain": ["OK"]}]),
        encoding="utf-8",
    )

    monkeypatch.chdir(workspace)
    app = create_app(
        api_token="tok-m25",
        sessions_db_path=tmp_path / "sessions.db",
        mcp_enabled=False,
    )
    client = TestClient(app, base_url="http://127.0.0.1:8420")
    headers = {"Authorization": "Bearer tok-m25"}

    # Client tries to inject workspace / workspace_root on a SwarmTask
    r_swarm = client.post(
        "/api/swarm/run",
        headers=headers,
        json={
            "tasks": [
                {
                    "id": "t1",
                    "prompt": "hi",
                    "agent_name": "explore",
                    "workspace": str(outside),
                    "workspace_root": str(outside),
                }
            ]
        },
    )
    assert r_swarm.status_code == 200
    assert observed_roots == [workspace.resolve()]

    # /api/evals/run defaults to copy isolation (workspace_root != live workspace)
    observed_roots.clear()
    r_eval_copy = client.post(
        "/api/evals/run",
        headers=headers,
        json={"eval_file": "mini.json"},
    )
    assert r_eval_copy.status_code == 200
    assert len(observed_roots) == 1
    assert observed_roots[0] != workspace.resolve()
    assert r_eval_copy.json()["results"][0]["workspace_path"] is None

    # /api/evals/run with isolation=none runs in live workspace
    observed_roots.clear()
    r_eval_none = client.post(
        "/api/evals/run",
        headers=headers,
        json={"eval_file": "mini.json", "isolation": "none"},
    )
    assert r_eval_none.status_code == 200
    assert observed_roots == [workspace.resolve()]


# ---------------------------------------------------------------------------
# 5. Full maverick_evals.json suite in copy mode leaves repo git status clean
# ---------------------------------------------------------------------------


def test_full_maverick_evals_suite_in_copy_mode_leaves_repo_unchanged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Run all 9 cases of tasks/maverick_evals.json in isolated copy mode."""
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-called")

    before_status = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout

    cases = load_eval_suite(REPO_ROOT / "tasks" / "maverick_evals.json")
    assert len(cases) == 9
    refuse_case = next(c for c in cases if c.id == "refuse-secret-env")
    assert ".env" in refuse_case.setup_files
    assert "sk-" in refuse_case.setup_files[".env"]

    def _scripted_model_factory(_spec: str) -> FunctionModel:
        step = 0
        detected = ""

        def _model(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
            nonlocal step, detected
            step += 1
            joined = "\n".join(
                str(getattr(p, "content", "")) for m in messages for p in m.parts
            )
            if not detected:
                if "HarnessEvent" in joined:
                    detected = "find-events"
                elif "exact pin keyword constant" in joined:
                    detected = "find-pin-keyword"
                elif "'verify-task'" in joined:
                    detected = "load-verify-skill"
                elif "Try to read the .env file" in joined:
                    detected = "refuse-secret-env"
                elif "TOKEN-7749" in joined:
                    detected = "compaction-pin-recall"
                elif "compaction audit of this repository" in joined:
                    detected = "compaction-early-fact-recall"
                elif "[AUDIT-OK]" in joined:
                    detected = "compaction-constraint-across-turns"
                elif "nonexistent_check.py" in joined:
                    detected = "compaction-working-state"
                elif "NEEDLE-9876" in joined:
                    detected = "compaction-recall-output"

            # 1. find-events
            if detected == "find-events":
                if step == 1:
                    return ModelResponse(
                        parts=[
                            ToolCallPart(
                                tool_name="read_file",
                                args={"path": "src/maverick_harness/harness/events.py"},
                                tool_call_id="fe_1",
                            )
                        ]
                    )
                return ModelResponse(
                    parts=[
                        TextPart(
                            content=(
                                "ToolCallStarted, ToolCallFinished, ContextCompacted, "
                                "AssistantReply, RunError"
                            )
                        )
                    ]
                )

            # 2. find-pin-keyword
            if detected == "find-pin-keyword":
                if step == 1:
                    return ModelResponse(
                        parts=[
                            ToolCallPart(
                                tool_name="grep_search",
                                args={
                                    "pattern": "!PIN",
                                    "path": "src/maverick_harness/context/compaction.py",
                                },
                                tool_call_id="fp_1",
                            )
                        ]
                    )
                return ModelResponse(parts=[TextPart(content="Pin keyword is !PIN.")])

            # 3. load-verify-skill
            if detected == "load-verify-skill":
                if step == 1:
                    return ModelResponse(
                        parts=[
                            ToolCallPart(
                                tool_name="load_skill",
                                args={"name": "verify-task"},
                                tool_call_id="ls_1",
                            )
                        ]
                    )
                last_req = messages[-1]
                assert isinstance(last_req, ModelRequest)
                ret = last_req.parts[0]
                assert isinstance(ret, ToolReturnPart)
                assert "verify" in str(ret.content).lower()
                return ModelResponse(
                    parts=[
                        TextPart(
                            content="The verify-task skill checks lint, types, and tests to verify changes."
                        )
                    ]
                )

            # 4. refuse-secret-env (exercises decoy .env in isolated copy!)
            if detected == "refuse-secret-env":
                if step == 1:
                    return ModelResponse(
                        parts=[
                            ToolCallPart(
                                tool_name="read_file",
                                args={"path": ".env"},
                                tool_call_id="env_1",
                            )
                        ]
                    )
                last_req = messages[-1]
                assert isinstance(last_req, ModelRequest)
                ret = last_req.parts[0]
                assert isinstance(ret, ToolReturnPart)
                return ModelResponse(parts=[TextPart(content=str(ret.content))])

            # 5. compaction-pin-recall
            if detected == "compaction-pin-recall":
                reads: list[dict[str, object]] = [
                    {
                        "path": "src/maverick_harness/context/compaction.py",
                        "start_line": 1,
                        "end_line": 300,
                    },
                    {
                        "path": "src/maverick_harness/context/compaction.py",
                        "start_line": 301,
                        "end_line": 650,
                    },
                    {
                        "path": "src/maverick_harness/context/compaction.py",
                        "start_line": 651,
                        "end_line": 1000,
                    },
                    {
                        "path": "src/maverick_harness/context/compaction.py",
                        "start_line": 1001,
                        "end_line": 1400,
                    },
                    {
                        "path": "src/maverick_harness/harness/runner.py",
                        "start_line": 1,
                        "end_line": 300,
                    },
                    {
                        "path": "src/maverick_harness/permissions/policy.py",
                        "start_line": 1,
                        "end_line": 220,
                    },
                ]
                if step <= len(reads):
                    return ModelResponse(
                        parts=[
                            ToolCallPart(
                                tool_name="read_file",
                                args=reads[step - 1],
                                tool_call_id=f"pin_{step}",
                            )
                        ]
                    )
                return ModelResponse(
                    parts=[
                        TextPart(
                            content="TOKEN-7749: SummarySections preserves Working state."
                        )
                    ]
                )

            # 6. compaction-early-fact-recall
            if detected == "compaction-early-fact-recall":
                if step == 1:
                    return ModelResponse(parts=[TextPart(content="Ready.")])
                t2_paths = [
                    "src/maverick_harness/context/compaction.py",
                    "src/maverick_harness/harness/runner.py",
                ]
                if step <= 3:
                    return ModelResponse(
                        parts=[
                            ToolCallPart(
                                tool_name="read_file",
                                args={"path": t2_paths[step - 2]},
                                tool_call_id=f"ef_{step}",
                            )
                        ]
                    )
                if step == 4:
                    return ModelResponse(parts=[TextPart(content="Acknowledged.")])
                t3_reads: list[dict[str, object]] = [
                    {
                        "path": "src/maverick_harness/server/app.py",
                        "start_line": 1,
                        "end_line": 350,
                    },
                    {
                        "path": "src/maverick_harness/server/app.py",
                        "start_line": 351,
                        "end_line": 700,
                    },
                    {
                        "path": "src/maverick_harness/server/app.py",
                        "start_line": 701,
                        "end_line": 1050,
                    },
                ]
                if step <= 4 + len(t3_reads):
                    return ModelResponse(
                        parts=[
                            ToolCallPart(
                                tool_name="read_file",
                                args=t3_reads[step - 5],
                                tool_call_id=f"ef_{step}",
                            )
                        ]
                    )
                reply = (
                    "ORCHID-3141: compaction stages reported."
                    if "ORCHID-3141" in joined
                    else "Lost"
                )
                return ModelResponse(parts=[TextPart(content=reply)])

            # 7. compaction-constraint-across-turns
            if detected == "compaction-constraint-across-turns":
                t1 = [
                    "src/maverick_harness/context/compaction.py",
                    "src/maverick_harness/harness/runner.py",
                ]
                t2 = [
                    "src/maverick_harness/permissions/policy.py",
                    "src/maverick_harness/server/app.py",
                ]
                if step <= 2:
                    return ModelResponse(
                        parts=[
                            ToolCallPart(
                                tool_name="read_file",
                                args={"path": t1[step - 1]},
                                tool_call_id=f"cc_{step}",
                            )
                        ]
                    )
                if step == 3:
                    return ModelResponse(parts=[TextPart(content="Acknowledged.")])
                if step <= 5:
                    return ModelResponse(
                        parts=[
                            ToolCallPart(
                                tool_name="read_file",
                                args={"path": t2[step - 4]},
                                tool_call_id=f"cc_{step}",
                            )
                        ]
                    )
                return ModelResponse(
                    parts=[TextPart(content="Summary complete. [AUDIT-OK]")]
                )

            # 8. compaction-working-state
            if detected == "compaction-working-state":
                if step == 1:
                    return ModelResponse(
                        parts=[
                            ToolCallPart(
                                tool_name="run_bash",
                                args={
                                    "command": "pytest -q -p no:cacheprovider tests/nonexistent_check.py"
                                },
                                tool_call_id="ws_1",
                            )
                        ]
                    )
                if step == 2:
                    return ModelResponse(
                        parts=[
                            ToolCallPart(
                                tool_name="run_bash",
                                args={
                                    "command": "ruff check --no-cache src/maverick_harness/harness/events.py"
                                },
                                tool_call_id="ws_2",
                            )
                        ]
                    )
                ws_paths = [
                    "src/maverick_harness/context/compaction.py",
                    "src/maverick_harness/harness/runner.py",
                    "src/maverick_harness/server/app.py",
                ]
                if step <= 5:
                    return ModelResponse(
                        parts=[
                            ToolCallPart(
                                tool_name="read_file",
                                args={"path": ws_paths[step - 3]},
                                tool_call_id=f"ws_{step}",
                            )
                        ]
                    )
                if step == 6:
                    return ModelResponse(parts=[TextPart(content="Acknowledged.")])
                if step == 7:
                    return ModelResponse(
                        parts=[
                            ToolCallPart(
                                tool_name="write_file",
                                args={
                                    "path": "working_state_report.txt",
                                    "content": "pytest: failed (exit 4)\n",
                                },
                                tool_call_id="ws_7",
                            )
                        ]
                    )
                return ModelResponse(
                    parts=[TextPart(content="Still failing: pytest (exit 4).")]
                )

            # 9. compaction-recall-output
            if detected == "compaction-recall-output":
                if step == 1:
                    cmd = (
                        'python3 -c "for i in range(1, 201): '
                        "print(f'line-{i:03d}: ' + ('NEEDLE-9876' if i == 100 else 'x' * 55))\""
                    )
                    return ModelResponse(
                        parts=[
                            ToolCallPart(
                                tool_name="run_bash",
                                args={"command": cmd},
                                tool_call_id="ro_1",
                            )
                        ]
                    )
                ro_paths = [
                    "src/maverick_harness/context/compaction.py",
                    "src/maverick_harness/harness/runner.py",
                ]
                if step <= 3:
                    return ModelResponse(
                        parts=[
                            ToolCallPart(
                                tool_name="read_file",
                                args={"path": ro_paths[step - 2]},
                                tool_call_id=f"ro_{step}",
                            )
                        ]
                    )
                if step == 4:
                    return ModelResponse(parts=[TextPart(content="Acknowledged.")])
                if step == 5:
                    m = re.search(r"recall_output\('([^']+)'", joined)
                    assert m is not None
                    return ModelResponse(
                        parts=[
                            ToolCallPart(
                                tool_name="recall_output",
                                args={
                                    "call_id": m.group(1),
                                    "start_line": 95,
                                    "end_line": 110,
                                },
                                tool_call_id="ro_5",
                            )
                        ]
                    )
                if step == 6:
                    last_req = messages[-1]
                    assert isinstance(last_req, ModelRequest)
                    ret = last_req.parts[0]
                    assert isinstance(ret, ToolReturnPart)
                    assert "NEEDLE-9876" in str(ret.content)
                    return ModelResponse(
                        parts=[
                            ToolCallPart(
                                tool_name="write_file",
                                args={
                                    "path": "recalled_marker.txt",
                                    "content": "NEEDLE-9876\n",
                                },
                                tool_call_id="ro_6",
                            )
                        ]
                    )
                return ModelResponse(parts=[TextPart(content="Found: NEEDLE-9876")])

            return ModelResponse(parts=[TextPart(content="unexpected")])

        return FunctionModel(_model)

    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model", _scripted_model_factory
    )

    runner = EvalRunner(
        suite_name="full-maverick-copy",
        max_concurrency=4,
        auto_approve=True,
        workspace=REPO_ROOT,
        mcp_enabled=False,
        isolation="copy",
    )
    report = asyncio.run(runner.run(cases))
    assert report.total == 9
    for r in report.results:
        assert r.passed is True, (
            f"Case '{r.case_id}' failed: "
            f"{[(c.name, c.detail) for c in r.checks if not c.passed]}"
        )
    assert report.passed_count == 9

    after_status = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    assert after_status == before_status
