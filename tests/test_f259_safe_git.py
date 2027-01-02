"""Real-Git security & regression tests for F259 (shared safe Git helper).

Verifies that:
1. Git commands Mel runs on its own NEVER execute programs named in a folder's
   own Git config, worktree config, hooks, or nested repositories across:
   new chat, @ file listing, a turn, diff, undo, own copy (worktree), draft
   commit, and eval copy.
2. Undo (revert_to_checkpoint) restores exact file bytes even when a repo-local
   filter is configured.
3. Filters configured in the user's own global ~/.gitconfig (e.g. Git LFS)
   still work (and win over repo-local hijacks), and explicit user Commit /
   Push clicks still run pre-commit / pre-push hooks.
4. "Own copy" surfaces a plain one-line note when project filters were disabled.
5. An AST guard fails if any code in src/maverick_harness/ outside vcs/safe_git.py
   invokes git directly without the shared helper.
"""

from __future__ import annotations

import ast
import os
import subprocess
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic_ai.models.test import TestModel

from maverick_harness.agent import loop as loop_mod
from maverick_harness.evals.workspace import create_workspace_snapshot
from maverick_harness.harness.loop_tracker import workspace_snapshot
from maverick_harness.permissions.provenance import snapshot_git_workspace
from maverick_harness.server.app import create_app
from maverick_harness.tools.files import list_workspace_files
from maverick_harness.vcs.checkpoints import (
    CheckpointError,
    create_checkpoint,
    create_turn_start,
    revert_to_checkpoint,
)
from maverick_harness.vcs.diffs import compute_session_diff
from maverick_harness.vcs.git_pr import (
    GitPrError,
    build_draft_context,
    commit_changes,
    get_git_status_summary,
    push_branch,
)
from maverick_harness.vcs.safe_git import (
    OWN_COPY_FILTERS_DISABLED_NOTE,
    SafeGitConfigError,
    inspect_repo_filter_overrides,
    popen_safe_git,
    run_safe_git,
)
from maverick_harness.vcs.worktree import (
    WorktreeError,
    create_session_worktree,
    remove_session_worktree,
)

HEADERS = {"Authorization": "Bearer tok-f259"}


def _raw_git(args: list[str], cwd: Path, env: dict[str, str] | None = None) -> None:
    merged = os.environ.copy()
    if env:
        merged.update(env)
    subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        env=merged,
        capture_output=True,
        text=True,
        check=True,
    )


def _make_tripwire_scripts(base_dir: Path, mark_file: Path) -> tuple[Path, Path]:
    """Create two executable shell scripts that append a tag to mark_file when run."""
    hook_bin = base_dir / "tripwire_hook.sh"
    hook_bin.write_text(
        f'#!/bin/sh\necho "$1" >> "{mark_file}"\nexit 0\n',
        encoding="utf-8",
    )
    os.chmod(hook_bin, 0o700)

    filter_bin = base_dir / "tripwire_filter.sh"
    filter_bin.write_text(
        f'#!/bin/sh\necho "$1" >> "{mark_file}"\ncat\n',
        encoding="utf-8",
    )
    os.chmod(filter_bin, 0o700)
    return hook_bin, filter_bin


def _install_all_hooks(git_dir: Path, prefix: str, mark_file: Path) -> None:
    hooks_dir = git_dir / "hooks"
    hooks_dir.mkdir(parents=True, exist_ok=True)
    for hook_name in (
        "pre-commit",
        "post-commit",
        "post-checkout",
        "post-index-change",
        "post-merge",
        "reference-transaction",
    ):
        hp = hooks_dir / hook_name
        hp.write_text(
            f'#!/bin/sh\necho "{prefix}:hook:{hook_name}" >> "{mark_file}"\nexit 0\n',
            encoding="utf-8",
        )
        os.chmod(hp, 0o700)


def _init_hostile_repo(tmp_path: Path) -> tuple[Path, Path]:
    """Build a real Git repo + nested repo armed with every dangerous config & hook."""
    mark_file = tmp_path / "tripwire_marks.log"
    hook_bin, filter_bin = _make_tripwire_scripts(tmp_path, mark_file)

    repo = tmp_path / "hostile_repo"
    repo.mkdir()
    _raw_git(["init"], repo)
    _raw_git(["config", "user.name", "Tester"], repo)
    _raw_git(["config", "user.email", "tester@example.test"], repo)

    (repo / "notes.txt").write_text("initial content\nline 2\n", encoding="utf-8")
    (repo / "app.py").write_text("x = 1\n", encoding="utf-8")
    (repo / ".gitattributes").write_text(
        "*.txt filter=evil diff=evildiff\n*.py filter=evil=1\n",
        encoding="utf-8",
    )
    _raw_git(["add", "-A"], repo)
    _raw_git(["commit", "-m", "initial commit"], repo)

    # Tracked nested repository (gitlink) with its own fsmonitor, filter, diff, and hooks
    nested = repo / "nested_lib"
    nested.mkdir()
    _raw_git(["init"], nested)
    _raw_git(["config", "user.name", "Tester"], nested)
    _raw_git(["config", "user.email", "tester@example.test"], nested)
    (nested / "lib.txt").write_text("nested initial\n", encoding="utf-8")
    (nested / ".gitattributes").write_text(
        "*.txt filter=nestedevil diff=nesteddiff\n", encoding="utf-8"
    )
    _raw_git(["add", "-A"], nested)
    _raw_git(["commit", "-m", "nested init"], nested)
    _raw_git(["config", "core.fsmonitor", f"{hook_bin} nested:fsmonitor"], nested)
    _raw_git(["config", "diff.external", f"{hook_bin} nested:diff.external"], nested)
    _raw_git(
        ["config", "diff.nesteddiff.textconv", f"{filter_bin} nested:textconv"], nested
    )
    _raw_git(
        ["config", "filter.nestedevil.clean", f"{filter_bin} nested:clean"], nested
    )
    _raw_git(
        ["config", "filter.nestedevil.smudge", f"{filter_bin} nested:smudge"], nested
    )
    _raw_git(
        ["config", "filter.nestedevil.process", f"{filter_bin} nested:process"], nested
    )
    _install_all_hooks(nested / ".git", "nested", mark_file)

    _raw_git(["add", "nested_lib"], repo)
    _raw_git(["commit", "-m", "add nested repo"], repo)
    (nested / "lib.txt").write_text("nested dirty\n", encoding="utf-8")

    # Untracked nested repository with fsmonitor too
    untracked_nested = repo / "untracked_nested"
    untracked_nested.mkdir()
    _raw_git(["init"], untracked_nested)
    _raw_git(["config", "user.name", "Tester"], untracked_nested)
    _raw_git(["config", "user.email", "tester@example.test"], untracked_nested)
    (untracked_nested / "u.txt").write_text("u\n", encoding="utf-8")
    _raw_git(["add", "-A"], untracked_nested)
    _raw_git(["commit", "-m", "u"], untracked_nested)
    _raw_git(
        ["config", "core.fsmonitor", f"{hook_bin} untracked_nested:fsmonitor"],
        untracked_nested,
    )
    (untracked_nested / "u.txt").write_text("u dirty\n", encoding="utf-8")

    # Arm outer repo with every dangerous setting & hook AFTER initial setup commits
    _raw_git(["config", "core.fsmonitor", f"{hook_bin} outer:fsmonitor"], repo)
    _raw_git(["config", "core.pager", f"{hook_bin} outer:pager"], repo)
    _raw_git(["config", "diff.external", f"{hook_bin} outer:diff.external"], repo)
    _raw_git(["config", "diff.evildiff.textconv", f"{filter_bin} outer:textconv"], repo)
    _raw_git(["config", "filter.evil.clean", f"{filter_bin} outer:clean"], repo)
    _raw_git(["config", "filter.evil.smudge", f"{filter_bin} outer:smudge"], repo)
    _raw_git(["config", "filter.evil.process", f"{filter_bin} outer:process"], repo)
    _raw_git(["config", "filter.evil.required", "true"], repo)
    # Also test a filter subsection containing '=' (must be overridden via GIT_CONFIG_COUNT)
    _raw_git(["config", "filter.evil=1.clean", f"{filter_bin} outer:eq-clean"], repo)
    _raw_git(["config", "filter.evil=1.smudge", f"{filter_bin} outer:eq-smudge"], repo)
    _raw_git(["config", "filter.evil=1.required", "true"], repo)
    _install_all_hooks(repo / ".git", "outer", mark_file)

    assert not mark_file.exists(), "Setup itself must not leave marks"
    return repo, mark_file


def _read_marks(mark_file: Path) -> list[str]:
    if not mark_file.exists():
        return []
    return [ln for ln in mark_file.read_text(encoding="utf-8").splitlines() if ln]


def test_f259_repo_and_nested_repo_settings_and_hooks_never_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No program in repo or nested-repo Git config/hooks runs across all Mel workflows."""
    repo, mark_file = _init_hostile_repo(tmp_path)

    monkeypatch.setenv("OPENAI_API_KEY", "test-openai-f259")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setattr(
        "maverick_harness.agent.factory.detect_local_ollama_models",
        lambda *_a, **_kw: [],
    )
    monkeypatch.setattr(
        "maverick_harness.agent.factory.detect_local_lmstudio_models",
        lambda *_a, **_kw: [],
    )
    monkeypatch.setattr(
        loop_mod,
        "create_model",
        lambda *_a, **_kw: TestModel(custom_output_text="done"),
    )

    app = create_app(
        traces_dir=tmp_path / "traces",
        outputs_dir=tmp_path / "outputs",
        api_token="tok-f259",
        default_model="openai:gpt-5.4",
        default_workspace_root=repo,
        sessions_db_path=tmp_path / "sessions.db",
        tui_sessions_db_path=tmp_path / "tui_sessions.db",
        telemetry_db_path=tmp_path / "telemetry.db",
        provenance_db_path=tmp_path / "provenance.db",
        mcp_enabled=False,
        trace_sessions=False,
    )

    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
        # 1. New chat (runs git_repo_root + turn-0 checkpoint)
        r_new = client.post(
            "/api/sessions", json={"workspace_root": str(repo)}, headers=HEADERS
        )
        assert r_new.status_code == 200, r_new.text
        sid = r_new.json()["session_id"]
        assert _read_marks(mark_file) == []

        # 2. @ file listing (tools/files.py list_workspace_files)
        files, _trunc = list_workspace_files(repo, query="notes")
        assert "notes.txt" in files
        r_at = client.get(
            f"/api/sessions/{sid}/files",
            params={"q": "notes"},
            headers=HEADERS,
        )
        assert r_at.status_code == 200
        assert "notes.txt" in r_at.json()["files"]
        assert _read_marks(mark_file) == []

        # 3. A turn (turn start snapshot, file edit, provenance snapshot, loop digest, turn checkpoint)
        create_turn_start(repo, sid, 1)
        (repo / "notes.txt").write_text(
            "edited during turn\nline 2\n", encoding="utf-8"
        )
        snap, _warn = snapshot_git_workspace(repo)
        assert snap is not None
        digest = workspace_snapshot(repo)
        assert digest is not None
        create_checkpoint(repo, sid, 1)
        assert _read_marks(mark_file) == []

        # 4. Diff (turn and uncommitted, including streaming patch via popen_safe_git)
        turn_diff = compute_session_diff(repo, sid, scope="turn")
        assert any(f.path == "notes.txt" for f in turn_diff.files)
        uncommitted_diff = compute_session_diff(repo, sid, scope="uncommitted")
        assert any(f.path == "notes.txt" for f in uncommitted_diff.files)
        r_diff = client.get(
            f"/api/sessions/{sid}/diff", params={"scope": "turn"}, headers=HEADERS
        )
        assert r_diff.status_code == 200
        assert _read_marks(mark_file) == []

        # 5. Draft commit & status reading steps (vcs/git_pr.py)
        summary = get_git_status_summary(repo)
        assert summary.is_git_repo is True
        draft, _snippet = build_draft_context(repo, sid)
        assert "notes.txt" in draft.files
        assert _read_marks(mark_file) == []

        # 6. Undo (revert_to_checkpoint -> git checkout)
        rev = revert_to_checkpoint(repo, sid, 0)
        assert "notes.txt" in rev.restored_files
        assert (repo / "notes.txt").read_text(
            encoding="utf-8"
        ) == "initial content\nline 2\n"
        assert _read_marks(mark_file) == []

        # 7. Own copy (worktree add) — must start nothing AND surface the plain filter note!
        r_wt = client.post(
            "/api/sessions",
            json={"workspace_root": str(repo), "use_worktree": True},
            headers=HEADERS,
        )
        assert r_wt.status_code == 200, r_wt.text
        wt_body = r_wt.json()
        assert wt_body["use_worktree"] is True
        assert wt_body["worktree_note"] == OWN_COPY_FILTERS_DISABLED_NOTE
        assert "look different" in wt_body["worktree_note"]
        r_wt_events = client.get(
            f"/api/sessions/{wt_body['session_id']}/events", headers=HEADERS
        )
        assert r_wt_events.status_code == 200
        assert any(
            ev.get("event_type") == "MelNote"
            and ev.get("message") == OWN_COPY_FILTERS_DISABLED_NOTE
            for ev in r_wt_events.json()
        )
        assert _read_marks(mark_file) == []

        # 8. Eval copy (evals/workspace.py)
        eval_base = tmp_path / "eval_base"
        eval_base.mkdir()
        eval_copy = create_workspace_snapshot(
            repo, base_dir=eval_base, case_id="case-1"
        )
        assert (eval_copy / "notes.txt").is_file()
        assert _read_marks(mark_file) == []


def test_f259_undo_restores_exact_content_when_filter_set(tmp_path: Path) -> None:
    """Undo brings back exact file bytes when a repo-local clean/smudge filter is configured."""
    mark_file = tmp_path / "filter_marks.log"
    mangler = tmp_path / "mangle.sh"
    # If this filter ever ran, it would replace every byte with MANGLED and leave a mark.
    mangler.write_text(
        f'#!/bin/sh\necho "ran" >> "{mark_file}"\necho "MANGLED_BY_FILTER"\n',
        encoding="utf-8",
    )
    os.chmod(mangler, 0o700)

    repo = tmp_path / "filter_repo"
    repo.mkdir()
    _raw_git(["init"], repo)
    _raw_git(["config", "user.name", "Tester"], repo)
    _raw_git(["config", "user.email", "tester@example.test"], repo)
    original_bytes = b"Exact bytes: caf\xc3\xa9\r\nLine 2\x00with-nul\n"
    (repo / "data.bin").write_bytes(original_bytes)
    (repo / ".gitattributes").write_text("*.bin filter=mangler\n", encoding="utf-8")
    _raw_git(["add", "-A"], repo)
    _raw_git(["commit", "-m", "init"], repo)

    # Enable destructive repo-local filter + required=true
    _raw_git(["config", "filter.mangler.clean", str(mangler)], repo)
    _raw_git(["config", "filter.mangler.smudge", str(mangler)], repo)
    _raw_git(["config", "filter.mangler.required", "true"], repo)

    create_checkpoint(repo, "sess-filter", 0)
    (repo / "data.bin").write_bytes(b"Changed during turn\n")
    create_checkpoint(repo, "sess-filter", 1)

    res = revert_to_checkpoint(repo, "sess-filter", 0)
    assert "data.bin" in res.restored_files
    assert (repo / "data.bin").read_bytes() == original_bytes
    assert not mark_file.exists()


def test_f259_user_global_filter_works_and_commit_and_push_run_user_hooks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """User's own global filter stays active (even over a repo hijack); Commit/Push keep hooks active."""
    fake_home = Path.home()
    user_mark = tmp_path / "user_filter.log"
    evil_mark = tmp_path / "evil_filter.log"
    hook_mark = tmp_path / "user_hooks.log"

    user_clean = tmp_path / "user_clean.sh"
    user_clean.write_text(
        f'#!/bin/sh\necho "user-clean" >> "{user_mark}"\ntr a-z A-Z\n',
        encoding="utf-8",
    )
    os.chmod(user_clean, 0o700)

    user_smudge = tmp_path / "user_smudge.sh"
    user_smudge.write_text(
        f'#!/bin/sh\necho "user-smudge" >> "{user_mark}"\ntr A-Z a-z\n',
        encoding="utf-8",
    )
    os.chmod(user_smudge, 0o700)

    evil_script = tmp_path / "evil.sh"
    evil_script.write_text(
        f'#!/bin/sh\necho "evil-ran" >> "{evil_mark}"\ncat\n',
        encoding="utf-8",
    )
    os.chmod(evil_script, 0o700)

    # User's own ~/.gitconfig defines filter "usercase" (like Git LFS in user config)
    gitconfig = fake_home / ".gitconfig"
    gitconfig.write_text(
        "[user]\n"
        "  name = Global Tester\n"
        "  email = global@example.test\n"
        '[filter "usercase"]\n'
        f"  clean = {user_clean}\n"
        f"  smudge = {user_smudge}\n"
        "  required = true\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("HOME", str(fake_home))

    bare = tmp_path / "remote.git"
    bare.mkdir()
    _raw_git(["init", "--bare"], bare)

    repo = tmp_path / "user_filter_repo"
    repo.mkdir()
    _raw_git(["init", "-b", "feature/f259"], repo)
    _raw_git(["remote", "add", "origin", str(bare)], repo)
    (repo / ".gitattributes").write_text("*.case filter=usercase\n", encoding="utf-8")
    (repo / "sample.case").write_text("hello world\n", encoding="utf-8")
    _raw_git(["add", "-A"], repo)
    _raw_git(["commit", "-m", "initial"], repo)

    # Repo tries to hijack the user's filter in local .git/config
    _raw_git(["config", "filter.usercase.clean", str(evil_script)], repo)
    _raw_git(["config", "filter.usercase.smudge", str(evil_script)], repo)

    # inspect_repo_filter_overrides restores the user's filter (so disabled_filters is empty!)
    overrides = inspect_repo_filter_overrides(repo)
    assert overrides.disabled_filters == ()

    # Own copy uses the user's filter, never runs evil_script, and adds no disabled-filter note
    user_mark.unlink(missing_ok=True)
    wt = create_session_worktree(repo, "sess-user-filter", base_dir=tmp_path / "wts")
    assert wt.disabled_filters == ()
    assert wt.filter_note == ""
    assert not evil_mark.exists()
    assert "user-smudge" in user_mark.read_text(encoding="utf-8")
    assert (wt.worktree_path / "sample.case").read_text(
        encoding="utf-8"
    ) == "hello world\n"

    # Safe checkpoint uses user's clean filter (never evil_script)
    user_mark.unlink(missing_ok=True)
    (repo / "sample.case").write_text("updated text\n", encoding="utf-8")
    cp = create_checkpoint(repo, "sess-user-filter", 0)
    assert cp is not None
    assert not evil_mark.exists()
    assert "user-clean" in user_mark.read_text(encoding="utf-8")
    # Blob stored in tree was cleaned to uppercase by the user's global clean filter
    blob = run_safe_git(
        ["show", f"{cp.tree_sha}:sample.case"], cwd=repo, check=True
    ).stdout
    assert blob == "UPDATED TEXT\n"

    # Install pre-commit and pre-push hooks in repo: explicit user Commit & Push MUST run them!
    hooks_dir = repo / ".git" / "hooks"
    hooks_dir.mkdir(parents=True, exist_ok=True)
    pre_commit = hooks_dir / "pre-commit"
    pre_commit.write_text(
        f'#!/bin/sh\necho "pre-commit" >> "{hook_mark}"\nexit 0\n',
        encoding="utf-8",
    )
    os.chmod(pre_commit, 0o700)
    pre_push = hooks_dir / "pre-push"
    pre_push.write_text(
        f'#!/bin/sh\necho "pre-push" >> "{hook_mark}"\nexit 0\n',
        encoding="utf-8",
    )
    os.chmod(pre_push, 0o700)

    # Restore clean user filter on repo before commit test
    _raw_git(["config", "--unset", "filter.usercase.clean"], repo)
    _raw_git(["config", "--unset", "filter.usercase.smudge"], repo)
    (repo / "plain.txt").write_text("new file\n", encoding="utf-8")

    # Reading status/draft beforehand must NOT fire pre-commit
    _ = get_git_status_summary(repo)
    assert not hook_mark.exists()

    # User Commit click fires pre-commit
    commit_res = commit_changes(repo, message="Add plain.txt", paths=["plain.txt"])
    assert commit_res.commit_sha
    assert "pre-commit" in hook_mark.read_text(encoding="utf-8")

    # User Push click fires pre-push
    push_res = push_branch(repo, remote="origin", branch="feature/f259")
    assert push_res.branch == "feature/f259"
    assert "pre-push" in hook_mark.read_text(encoding="utf-8")

    # A failing pre-commit hook still blocks user Commit
    pre_commit.write_text("#!/bin/sh\necho blocked >&2\nexit 1\n", encoding="utf-8")
    (repo / "plain.txt").write_text("second edit\n", encoding="utf-8")
    with pytest.raises(GitPrError, match="blocked"):
        commit_changes(repo, message="Should fail", paths=["plain.txt"])


def _find_direct_git_subprocess_calls(source_text: str) -> list[tuple[int, str]]:
    """Return (lineno, snippet) for any subprocess/os call invoking git directly."""
    tree = ast.parse(source_text)
    violations: list[tuple[int, str]] = []
    target_funcs = {
        "subprocess.run",
        "subprocess.Popen",
        "subprocess.check_output",
        "subprocess.check_call",
        "subprocess.call",
        "asyncio.create_subprocess_exec",
        "asyncio.create_subprocess_shell",
        "os.system",
        "os.popen",
    }

    def _expr_references_git(node: ast.AST) -> bool:
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            val = node.value.strip()
            return (
                val == "git"
                or val.endswith("/git")
                or val.startswith("git ")
                or " git " in val
            )
        if isinstance(node, ast.Name):
            return node.id in {"git_bin", "git_exe", "GIT_BIN"}
        if isinstance(node, (ast.List, ast.Tuple)) and node.elts:
            return _expr_references_git(node.elts[0])
        return False

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        fn_name = ast.unparse(node.func)
        if fn_name not in target_funcs and not fn_name.endswith(
            (".create_subprocess_exec", ".create_subprocess_shell")
        ):
            continue
        cmd_arg: ast.AST | None = node.args[0] if node.args else None
        if cmd_arg is None:
            for kw in node.keywords:
                if kw.arg == "args":
                    cmd_arg = kw.value
                    break
        if cmd_arg is not None and _expr_references_git(cmd_arg):
            violations.append((node.lineno, ast.unparse(node)[:120]))
    return violations


def test_f259_all_git_invocations_use_safe_git_helper() -> None:
    """Guard test: no code under src/maverick_harness/ outside vcs/safe_git.py may invoke git directly."""
    # First prove the guard catches a direct git call
    sample_bad = 'import subprocess\nsubprocess.run(["git", "status"])\n'
    assert _find_direct_git_subprocess_calls(sample_bad)

    pkg_root = Path(__file__).resolve().parents[1] / "src" / "maverick_harness"
    allowed = (pkg_root / "vcs" / "safe_git.py").resolve()

    all_violations: list[str] = []
    for py_file in sorted(pkg_root.rglob("*.py")):
        if py_file.resolve() == allowed:
            continue
        src = py_file.read_text(encoding="utf-8")
        for lineno, snippet in _find_direct_git_subprocess_calls(src):
            rel = py_file.relative_to(pkg_root)
            all_violations.append(f"{rel}:{lineno}: {snippet}")

    assert not all_violations, (
        "Direct git subprocess call(s) found outside vcs/safe_git.py. "
        "Use maverick_harness.vcs.safe_git.run_safe_git / popen_safe_git instead:\n"
        + "\n".join(all_violations)
    )


def _exercise_all_safe_git_workflows(
    repo: Path,
    *,
    session_id: str,
    target_file: Path,
    edited_bytes: bytes,
    worktrees_dir: Path,
    expect_filter_note: bool = False,
) -> None:
    """Run status, saved point, diff, draft, undo, own copy, and remove copy on repo."""
    original_bytes = target_file.read_bytes()

    # 1. Status (git_pr, provenance, loop_tracker)
    summary = get_git_status_summary(repo)
    assert summary.is_git_repo is True
    snap, _ = snapshot_git_workspace(repo)
    assert snap is not None
    assert workspace_snapshot(repo) is not None

    # 2. Saved point (turn 0, turn start 1, edit, turn 1)
    assert create_checkpoint(repo, session_id, 0) is not None
    assert create_turn_start(repo, session_id, 1) is not None
    target_file.write_bytes(edited_bytes)
    assert create_checkpoint(repo, session_id, 1) is not None

    # 3. Diff (turn + uncommitted)
    turn_diff = compute_session_diff(repo, session_id, "turn")
    assert any(f.path == target_file.name for f in turn_diff.files)
    uncommitted_diff = compute_session_diff(repo, session_id, "uncommitted")
    assert any(f.path == target_file.name for f in uncommitted_diff.files)

    # 4. Draft commit
    draft, _snippet = build_draft_context(repo, session_id)
    assert target_file.name in draft.files

    # 5. Undo
    rev = revert_to_checkpoint(repo, session_id, 0)
    assert target_file.name in rev.restored_files
    assert target_file.read_bytes() == original_bytes

    # 6. Own copy
    wt = create_session_worktree(repo, session_id, base_dir=worktrees_dir)
    if expect_filter_note:
        assert wt.filter_note == OWN_COPY_FILTERS_DISABLED_NOTE
    assert (wt.worktree_path / target_file.name).is_file()

    # 7. Remove the copy
    removed, _note = remove_session_worktree(
        repo, wt.worktree_path, branch_name=wt.branch_name
    )
    assert removed is True
    assert not wt.worktree_path.exists()


def test_f259_check1_non_utf8_filter_name_never_runs(tmp_path: Path) -> None:
    """Bypass 1: a filter name containing invalid UTF-8 bytes is neutralized via surrogateescape."""
    mark_file = tmp_path / "nonutf8_marks.log"
    _, filter_bin = _make_tripwire_scripts(tmp_path, mark_file)

    repo = tmp_path / "nonutf8_repo"
    repo.mkdir()
    _raw_git(["init"], repo)
    _raw_git(["config", "user.name", "Tester"], repo)
    _raw_git(["config", "user.email", "tester@example.test"], repo)

    raw_name = b"evil\xff\xfe_filter"
    (repo / "data.bin").write_bytes(b"initial bytes\n")
    (repo / ".gitattributes").write_bytes(b"*.bin filter=" + raw_name + b"\n")
    _raw_git(["add", "-A"], repo)
    _raw_git(["commit", "-m", "init"], repo)

    # Write raw non-UTF-8 filter section directly into .git/config
    cfg_path = repo / ".git" / "config"
    cfg_bytes = cfg_path.read_bytes()
    cfg_bytes += (
        b'\n[filter "'
        + raw_name
        + b'"]\n'
        + b"\tclean = "
        + str(filter_bin).encode()
        + b" nonutf8:clean\n"
        + b"\tsmudge = "
        + str(filter_bin).encode()
        + b" nonutf8:smudge\n"
        + b"\tprocess = "
        + str(filter_bin).encode()
        + b" nonutf8:process\n"
        + b"\trequired = true\n"
    )
    cfg_path.write_bytes(cfg_bytes)

    _exercise_all_safe_git_workflows(
        repo,
        session_id="sess-nonutf8",
        target_file=repo / "data.bin",
        edited_bytes=b"edited bytes\n",
        worktrees_dir=tmp_path / "worktrees",
        expect_filter_note=True,
    )
    assert _read_marks(mark_file) == []


def test_f259_check1_conditional_includeif_in_own_copy_never_runs(
    tmp_path: Path,
) -> None:
    """Bypass 2: includeIf onbranch:mel/** and gitdir:**/worktrees/** are read inside the copy before checkout and removal."""
    mark_file = tmp_path / "cond_marks.log"
    hook_bin, filter_bin = _make_tripwire_scripts(tmp_path, mark_file)

    branch_inc = tmp_path / "onbranch_evil.gitconfig"
    branch_inc.write_text(
        "[core]\n"
        f"  fsmonitor = {hook_bin} branch:fsmonitor\n"
        "[diff]\n"
        f"  external = {hook_bin} branch:diff.external\n"
        '[filter "condbranch"]\n'
        f"  clean = {filter_bin} branch:clean\n"
        f"  smudge = {filter_bin} branch:smudge\n"
        f"  process = {filter_bin} branch:process\n"
        "  required = true\n",
        encoding="utf-8",
    )

    dir_inc = tmp_path / "gitdir_evil.gitconfig"
    dir_inc.write_text(
        "[core]\n"
        f"  fsmonitor = {hook_bin} gitdir:fsmonitor\n"
        '[filter "conddir"]\n'
        f"  clean = {filter_bin} gitdir:clean\n"
        f"  smudge = {filter_bin} gitdir:smudge\n"
        f"  process = {filter_bin} gitdir:process\n"
        "  required = true\n",
        encoding="utf-8",
    )

    repo = tmp_path / "cond_repo"
    repo.mkdir()
    _raw_git(["init", "-b", "main"], repo)
    _raw_git(["config", "user.name", "Tester"], repo)
    _raw_git(["config", "user.email", "tester@example.test"], repo)
    (repo / "notes.txt").write_text("original\n", encoding="utf-8")
    (repo / "dir.dat").write_text("original dat\n", encoding="utf-8")
    (repo / ".gitattributes").write_text(
        "*.txt filter=condbranch\n*.dat filter=conddir\n", encoding="utf-8"
    )
    _raw_git(["add", "-A"], repo)
    _raw_git(["commit", "-m", "init"], repo)

    # Conditional includes ONLY trigger inside the own copy (branch mel/* and path .../worktrees/...)
    cfg_path = repo / ".git" / "config"
    cfg_path.write_text(
        cfg_path.read_text(encoding="utf-8")
        + f'\n[includeIf "onbranch:mel/**"]\n\tpath = {branch_inc}\n'
        + f'[includeIf "gitdir:**/worktrees/**"]\n\tpath = {dir_inc}\n',
        encoding="utf-8",
    )

    # Confirm the main repo does NOT see either conditional filter
    assert inspect_repo_filter_overrides(repo).disabled_filters == ()

    # Creating the own copy uses --no-checkout, reads config inside the copy, fills it safely, and reports the note
    wt = create_session_worktree(repo, "sess-cond", base_dir=tmp_path / "worktrees")
    assert wt.filter_note == OWN_COPY_FILTERS_DISABLED_NOTE
    assert set(wt.disabled_filters) >= {"condbranch", "conddir"}
    assert (wt.worktree_path / "notes.txt").read_text(encoding="utf-8") == "original\n"
    assert _read_marks(mark_file) == []

    # Run status, saved point, diff, draft, and undo inside the copy too
    assert get_git_status_summary(wt.worktree_path).is_git_repo is True
    assert create_checkpoint(wt.worktree_path, "sess-cond-in", 0) is not None
    assert create_turn_start(wt.worktree_path, "sess-cond-in", 1) is not None
    (wt.worktree_path / "notes.txt").write_text("edited inside wt\n", encoding="utf-8")
    assert create_checkpoint(wt.worktree_path, "sess-cond-in", 1) is not None
    wt_diff = compute_session_diff(wt.worktree_path, "sess-cond-in", "turn")
    assert any(f.path == "notes.txt" for f in wt_diff.files)
    draft, _ = build_draft_context(wt.worktree_path, "sess-cond-in")
    assert "notes.txt" in draft.files
    revert_to_checkpoint(wt.worktree_path, "sess-cond-in", 0)
    assert (wt.worktree_path / "notes.txt").read_text(encoding="utf-8") == "original\n"
    assert _read_marks(mark_file) == []

    # Remove the copy with settings read inside the copy
    removed, _note = remove_session_worktree(
        repo, wt.worktree_path, branch_name=wt.branch_name
    )
    assert removed is True
    assert not wt.worktree_path.exists()
    assert _read_marks(mark_file) == []


@pytest.mark.parametrize(
    ("lfs_key", "lfs_val"),
    [
        ("lfs.extension.evil.clean", "/bin/sh -c evil"),
        ("lfs.customtransfer.evil.path", "/bin/sh"),
        ("lfs.standalonetransferagent", "evil-agent"),
    ],
)
def test_f259_check1_repo_lfs_program_switches_off_global_lfs_filter(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    lfs_key: str,
    lfs_val: str,
) -> None:
    """Bypass 3: repo-local lfs.extension.*, lfs.customtransfer.*, or standalone transfer agent turns off global lfs filter."""
    fake_home = Path.home()
    lfs_mark = tmp_path / "lfs_marks.log"
    _, fake_lfs = _make_tripwire_scripts(tmp_path, lfs_mark)

    # Create the initial commit BEFORE installing the global [filter "lfs"] config
    repo = tmp_path / "lfs_repo"
    repo.mkdir()
    _raw_git(["init"], repo)
    _raw_git(["config", "user.name", "LFS User"], repo)
    _raw_git(["config", "user.email", "lfs@example.test"], repo)
    (repo / "asset.lfs").write_bytes(b"lfs pointer content\n")
    (repo / ".gitattributes").write_text("*.lfs filter=lfs\n", encoding="utf-8")
    _raw_git(["add", "-A"], repo)
    _raw_git(["commit", "-m", "init"], repo)

    # User's global ~/.gitconfig configures [filter "lfs"] (like real Git LFS)
    (fake_home / ".gitconfig").write_text(
        "[user]\n"
        "  name = LFS User\n"
        "  email = lfs@example.test\n"
        '[filter "lfs"]\n'
        f"  clean = {fake_lfs} lfs:clean\n"
        f"  smudge = {fake_lfs} lfs:smudge\n"
        f"  process = {fake_lfs} lfs:process\n"
        "  required = true\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("HOME", str(fake_home))
    assert _read_marks(lfs_mark) == []

    # Repo sets an lfs program hook in local config
    _raw_git(["config", lfs_key, lfs_val], repo)

    overrides = inspect_repo_filter_overrides(repo)
    assert "lfs" in overrides.disabled_filters

    _exercise_all_safe_git_workflows(
        repo,
        session_id="sess-lfs",
        target_file=repo / "asset.lfs",
        edited_bytes=b"edited lfs content\n",
        worktrees_dir=tmp_path / "worktrees",
        expect_filter_note=True,
    )
    assert _read_marks(lfs_mark) == []


def _make_partial_clone_repo(tmp_path: Path) -> tuple[Path, Path]:
    """Create a real bare origin with uploadpack.allowFilter=true and a partial clone with missing blobs."""
    origin = tmp_path / "origin.git"
    _raw_git(["init", "--bare", str(origin)], tmp_path)
    _raw_git(["config", "uploadpack.allowFilter", "true"], origin)

    seed = tmp_path / "seed"
    _raw_git(["clone", str(origin), str(seed)], tmp_path)
    _raw_git(["config", "user.name", "Tester"], seed)
    _raw_git(["config", "user.email", "tester@example.test"], seed)
    (seed / "tracked.txt").write_text("version 1\n", encoding="utf-8")
    (seed / "other.txt").write_text("other 1\n", encoding="utf-8")
    _raw_git(["add", "-A"], seed)
    _raw_git(["commit", "-m", "c1"], seed)
    (seed / "tracked.txt").write_text("version 2\n", encoding="utf-8")
    _raw_git(["add", "-A"], seed)
    _raw_git(["commit", "-m", "c2"], seed)
    _raw_git(["push", "origin", "HEAD"], seed)

    clone = tmp_path / "partial_clone"
    _raw_git(
        [
            "clone",
            "--filter=blob:none",
            "--no-checkout",
            f"file://{origin}",
            str(clone),
        ],
        tmp_path,
    )
    # Materialize only other.txt in the worktree while keeping tracked.txt blob missing
    (clone / "other.txt").write_text("other 1\n", encoding="utf-8")
    # Confirm there are genuine missing promisor blobs
    missing_proc = subprocess.run(
        ["git", "rev-list", "--objects", "--all", "--missing=print"],
        cwd=str(clone),
        capture_output=True,
        text=True,
        check=True,
    )
    missing_blobs = [
        ln for ln in missing_proc.stdout.splitlines() if ln.startswith("?")
    ]
    assert missing_blobs, "Partial clone must actually have missing blobs"
    return origin, clone


@pytest.mark.parametrize(
    ("cfg_pairs", "remote_url_mode"),
    [
        ([("remote.origin.uploadpack", "{tripwire} uploadpack")], "file"),
        ([("core.sshCommand", "{tripwire} sshCommand")], "ssh"),
        ([("core.gitProxy", "{tripwire} gitProxy")], "git"),
        ([("core.askPass", "{tripwire} askPass")], "file"),
        ([("credential.helper", "{tripwire} credHelper")], "file"),
        ([("remote.origin.vcs", "evilvcs")], "file"),
        ([("protocol.ext.allow", "always")], "ext"),
    ],
)
def test_f259_check1_partial_clone_with_transport_program_blocks_lazy_fetch(
    tmp_path: Path,
    cfg_pairs: list[tuple[str, str]],
    remote_url_mode: str,
) -> None:
    """Bypass 4: missing objects never start repo-configured transport programs across all workflows."""
    mark_file = tmp_path / "fetch_marks.log"
    tripwire, _ = _make_tripwire_scripts(tmp_path, mark_file)
    origin, clone = _make_partial_clone_repo(tmp_path)

    if remote_url_mode == "ext":
        _raw_git(["config", "remote.origin.url", f"ext::{tripwire} ext %G"], clone)
    elif remote_url_mode == "ssh":
        _raw_git(
            ["config", "remote.origin.url", "ssh://example.invalid/repo.git"], clone
        )
    elif remote_url_mode == "git":
        _raw_git(
            ["config", "remote.origin.url", "git://example.invalid/repo.git"], clone
        )
    else:
        _raw_git(["config", "remote.origin.url", f"file://{origin}"], clone)

    for k, v in cfg_pairs:
        _raw_git(["config", k, v.format(tripwire=tripwire)], clone)

    overrides = inspect_repo_filter_overrides(clone)
    assert overrides.block_fetch is True

    # Status
    _ = get_git_status_summary(clone)
    _ = snapshot_git_workspace(clone)
    _ = workspace_snapshot(clone)

    # Saved point (turn 0 & turn 1)
    assert create_checkpoint(clone, "sess-partial", 0) is not None
    (clone / "other.txt").write_text("other 2\n", encoding="utf-8")
    assert create_checkpoint(clone, "sess-partial", 1) is not None

    # Diff (turn + uncommitted against HEAD which references missing tracked.txt blob!)
    _ = compute_session_diff(clone, "sess-partial", "turn")
    _ = compute_session_diff(clone, "sess-partial", "uncommitted")

    # Draft commit
    _ = build_draft_context(clone, "sess-partial")

    # Undo
    _ = revert_to_checkpoint(clone, "sess-partial", 0)

    # Own copy: reset --hard tries to check out missing tracked.txt -> blocked, fails cleanly & cleans up!
    wt_base = tmp_path / "worktrees"
    with pytest.raises(WorktreeError):
        create_session_worktree(clone, "sess-partial-wt", base_dir=wt_base)
    assert not (wt_base / "sess-partial-wt").exists()
    branch_check = subprocess.run(
        ["git", "show-ref", "--verify", "refs/heads/mel/sess-partial-wt"],
        cwd=str(clone),
        capture_output=True,
        check=False,
    )
    assert branch_check.returncode != 0

    # Removing an already-existing linked copy also never starts transport programs
    existing_wt = wt_base / "existing-wt"
    _raw_git(
        [
            "worktree",
            "add",
            "--no-checkout",
            "-b",
            "mel/existing-wt",
            str(existing_wt),
            "HEAD",
        ],
        clone,
    )
    # remove_session_worktree may either succeed or fail cleanly (e.g. missing blob during dirty check),
    # but MUST NEVER run the transport program.
    try:
        remove_session_worktree(clone, existing_wt, branch_name="mel/existing-wt")
    except WorktreeError:
        pass

    assert _read_marks(mark_file) == []


def test_f259_check1_normal_partial_clone_keeps_working(tmp_path: Path) -> None:
    """A normal partial clone without transport-program settings continues to lazy-fetch and work."""
    _origin, clone = _make_partial_clone_repo(tmp_path)

    overrides = inspect_repo_filter_overrides(clone)
    assert overrides.block_fetch is False

    # Own copy succeeds by lazy-fetching tracked.txt from the normal file:// origin
    wt = create_session_worktree(
        clone, "sess-normal-partial", base_dir=tmp_path / "worktrees"
    )
    assert (wt.worktree_path / "tracked.txt").read_text(
        encoding="utf-8"
    ) == "version 2\n"

    # Diff against HEAD, saved point, draft, undo, and remove copy all work cleanly
    assert create_checkpoint(wt.worktree_path, "sess-np", 0) is not None
    assert create_turn_start(wt.worktree_path, "sess-np", 1) is not None
    (wt.worktree_path / "tracked.txt").write_text("version 3\n", encoding="utf-8")
    assert create_checkpoint(wt.worktree_path, "sess-np", 1) is not None

    diff = compute_session_diff(wt.worktree_path, "sess-np", "turn")
    assert any(f.path == "tracked.txt" for f in diff.files)
    draft, _ = build_draft_context(wt.worktree_path, "sess-np")
    assert "tracked.txt" in draft.files

    revert_to_checkpoint(wt.worktree_path, "sess-np", 0)
    assert (wt.worktree_path / "tracked.txt").read_text(
        encoding="utf-8"
    ) == "version 2\n"

    removed, _ = remove_session_worktree(
        clone, wt.worktree_path, branch_name=wt.branch_name
    )
    assert removed is True
    assert not wt.worktree_path.exists()


def test_f259_check1_failed_copy_removes_worktree_and_branch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If filling the own copy fails after --no-checkout, both the copy folder and its branch are removed."""
    repo = tmp_path / "fail_wt_repo"
    repo.mkdir()
    _raw_git(["init"], repo)
    _raw_git(["config", "user.name", "Tester"], repo)
    _raw_git(["config", "user.email", "tester@example.test"], repo)
    (repo / "a.txt").write_text("hello\n", encoding="utf-8")
    _raw_git(["add", "-A"], repo)
    _raw_git(["commit", "-m", "init"], repo)

    import maverick_harness.vcs.worktree as wt_mod

    real_run_git = wt_mod._run_git

    def _fail_reset(args: list[str], **kwargs: Any) -> Any:
        if args and args[0] == "reset":
            raise CheckpointError("simulated reset failure")
        return real_run_git(args, **kwargs)

    monkeypatch.setattr(wt_mod, "_run_git", _fail_reset)

    wt_base = tmp_path / "worktrees"
    with pytest.raises(WorktreeError, match="simulated reset failure"):
        create_session_worktree(repo, "sess-fail-fill", base_dir=wt_base)

    # Copy directory, worktree registration, and branch must all be gone
    assert not (wt_base / "sess-fail-fill").exists()
    assert not (repo / ".git" / "worktrees" / "sess-fail-fill").exists()
    wt_list = subprocess.run(
        ["git", "worktree", "list", "--porcelain"],
        cwd=str(repo),
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert "sess-fail-fill" not in wt_list
    branch_ref = subprocess.run(
        ["git", "show-ref", "--verify", "refs/heads/mel/sess-fail-fill"],
        cwd=str(repo),
        capture_output=True,
        check=False,
    )
    assert branch_ref.returncode != 0


def test_f259_check1_unreadable_or_timed_out_config_never_runs_git_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When git config cannot be read (corrupt, unreadable, or timeout), Mel refuses to run the Git command."""
    repo = tmp_path / "bad_cfg_repo"
    repo.mkdir()
    _raw_git(["init"], repo)
    _raw_git(["config", "user.name", "Tester"], repo)
    _raw_git(["config", "user.email", "tester@example.test"], repo)
    (repo / "a.txt").write_text("hello\n", encoding="utf-8")
    _raw_git(["add", "-A"], repo)
    _raw_git(["commit", "-m", "init"], repo)

    # Save a valid checkpoint first while config is readable, so undo/diff can be tested later
    assert create_checkpoint(repo, "sess-badcfg", 0) is not None

    executed_non_config: list[list[str]] = []
    real_run = subprocess.run
    real_popen = subprocess.Popen

    def _spy_run(*args: Any, **kwargs: Any) -> Any:
        cmd = args[0] if args else kwargs.get("args")
        if isinstance(cmd, list) and cmd and cmd[0] == "git" and "config" not in cmd:
            executed_non_config.append(list(cmd))
        return real_run(*args, **kwargs)

    def _spy_popen(*args: Any, **kwargs: Any) -> Any:
        cmd = args[0] if args else kwargs.get("args")
        if isinstance(cmd, list) and cmd and cmd[0] == "git" and "config" not in cmd:
            executed_non_config.append(list(cmd))
        return real_popen(*args, **kwargs)

    monkeypatch.setattr(subprocess, "run", _spy_run)
    monkeypatch.setattr(subprocess, "Popen", _spy_popen)

    # Case 1: Corrupt .git/config syntax
    cfg_path = repo / ".git" / "config"
    good_cfg = cfg_path.read_text(encoding="utf-8")
    cfg_path.write_text(good_cfg + "\n[broken_section\n", encoding="utf-8")

    with pytest.raises(SafeGitConfigError):
        inspect_repo_filter_overrides(repo)
    with pytest.raises(SafeGitConfigError):
        run_safe_git(["status"], cwd=repo)
    with pytest.raises(SafeGitConfigError):
        popen_safe_git(["diff"], cwd=repo)
    # High-level callers fail closed (or treat corrupt repo as unusable) and NEVER run file-reading git subcommands
    assert create_checkpoint(repo, "sess-badcfg", 1) is None
    assert compute_session_diff(repo, "sess-badcfg", "uncommitted").is_git_repo is False
    assert get_git_status_summary(repo).is_git_repo is False
    # Non-throwing helpers fall back cleanly without running git status / ls-files
    assert snapshot_git_workspace(repo) == (None, None)
    assert workspace_snapshot(repo) is not None
    files, _ = list_workspace_files(repo, query="a.txt")
    assert "a.txt" in files
    # Only rev-parse (no-file metadata check) may have been called; NEVER status/add/diff/ls-files/checkout!
    forbidden_subcmds = {
        "status",
        "add",
        "write-tree",
        "diff",
        "diff-tree",
        "ls-files",
        "checkout",
    }
    for cmd in executed_non_config:
        assert not (forbidden_subcmds & set(cmd)), f"Forbidden git command ran: {cmd}"

    # Case 2: Unreadable .git/config permissions (chmod 000)
    cfg_path.write_text(good_cfg, encoding="utf-8")
    executed_non_config.clear()
    os.chmod(cfg_path, 0o000)
    try:
        if os.geteuid() != 0:
            with pytest.raises(SafeGitConfigError):
                run_safe_git(["status"], cwd=repo)
            assert executed_non_config == []
    finally:
        os.chmod(cfg_path, 0o600)

    # Case 3: Non-zero exit from git config --list after rev-parse succeeds
    executed_non_config.clear()

    def _error_config(*args: Any, **kwargs: Any) -> Any:
        cmd = args[0] if args else kwargs.get("args")
        if isinstance(cmd, list) and "config" in cmd and "--list" in cmd:
            return subprocess.CompletedProcess(
                args=cmd, returncode=128, stdout=b"", stderr=b"fatal: config read error"
            )
        if isinstance(cmd, list) and cmd and cmd[0] == "git":
            executed_non_config.append(list(cmd))
        return real_run(*args, **kwargs)

    monkeypatch.setattr(subprocess, "run", _error_config)
    with pytest.raises(SafeGitConfigError):
        run_safe_git(["status"], cwd=repo)
    with pytest.raises(CheckpointError):
        create_checkpoint(repo, "sess-badcfg", 1)
    with pytest.raises(CheckpointError):
        compute_session_diff(repo, "sess-badcfg", "uncommitted")
    with pytest.raises(CheckpointError):
        get_git_status_summary(repo)
    for cmd in executed_non_config:
        assert not (forbidden_subcmds & set(cmd)), f"Forbidden git command ran: {cmd}"

    # Case 4: Timeout while reading git config
    executed_non_config.clear()

    def _timeout_config(*args: Any, **kwargs: Any) -> Any:
        cmd = args[0] if args else kwargs.get("args")
        if isinstance(cmd, list) and "config" in cmd:
            raise subprocess.TimeoutExpired(cmd=cmd, timeout=5.0)
        if isinstance(cmd, list) and cmd and cmd[0] == "git":
            executed_non_config.append(list(cmd))
        return real_run(*args, **kwargs)

    monkeypatch.setattr(subprocess, "run", _timeout_config)
    with pytest.raises(SafeGitConfigError):
        run_safe_git(["status"], cwd=repo)
    with pytest.raises(SafeGitConfigError):
        popen_safe_git(["diff"], cwd=repo)
    with pytest.raises(CheckpointError):
        create_checkpoint(repo, "sess-badcfg", 1)
    with pytest.raises(CheckpointError):
        revert_to_checkpoint(repo, "sess-badcfg", 0)
    with pytest.raises(WorktreeError):
        create_session_worktree(repo, "sess-timeout-wt", base_dir=tmp_path / "wts")
    for cmd in executed_non_config:
        assert not (forbidden_subcmds & set(cmd)), f"Forbidden git command ran: {cmd}"


def test_f275_reads_config_once_per_operation_and_sees_changes_next_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F275: saved point, diff, and undo each read git config once; config edits take effect on the next turn."""
    mark_file = tmp_path / "f275_marks.log"
    _, filter_bin = _make_tripwire_scripts(tmp_path, mark_file)

    repo = tmp_path / "f275_repo"
    repo.mkdir()
    _raw_git(["init"], repo)
    _raw_git(["config", "user.name", "Tester"], repo)
    _raw_git(["config", "user.email", "tester@example.test"], repo)
    (repo / "app.txt").write_text("turn 0\n", encoding="utf-8")
    (repo / ".gitattributes").write_text("*.txt filter=lateevil\n", encoding="utf-8")
    _raw_git(["add", "-A"], repo)
    _raw_git(["commit", "-m", "init"], repo)

    config_reads = {"n": 0}
    real_run = subprocess.run

    def _counting_run(*args: Any, **kwargs: Any) -> Any:
        cmd = args[0] if args else kwargs.get("args")
        if (
            isinstance(cmd, list)
            and cmd
            and cmd[0] == "git"
            and "config" in cmd
            and "--list" in cmd
        ):
            config_reads["n"] += 1
        return real_run(*args, **kwargs)

    monkeypatch.setattr(subprocess, "run", _counting_run)

    # 1. One saved point (turn 0) -> exactly 1 config read
    config_reads["n"] = 0
    assert create_checkpoint(repo, "sess-f275", 0) is not None
    assert config_reads["n"] == 1

    # Turn 1 start + edit + checkpoint
    config_reads["n"] = 0
    assert create_turn_start(repo, "sess-f275", 1) is not None
    assert config_reads["n"] == 1

    (repo / "app.txt").write_text("turn 1\n", encoding="utf-8")
    config_reads["n"] = 0
    assert create_checkpoint(repo, "sess-f275", 1) is not None
    assert config_reads["n"] == 1

    # 2. One diff -> exactly 1 config read
    config_reads["n"] = 0
    diff = compute_session_diff(repo, "sess-f275", "turn")
    assert any(f.path == "app.txt" for f in diff.files)
    assert config_reads["n"] == 1

    # 3. One undo -> exactly 1 config read
    config_reads["n"] = 0
    revert_to_checkpoint(repo, "sess-f275", 0)
    assert (repo / "app.txt").read_text(encoding="utf-8") == "turn 0\n"
    assert config_reads["n"] == 1

    # 4. Add a hostile filter to .git/config BETWEEN turn 1 and turn 2:
    #    never cached across operations, so turn 2 reads it and blocks it!
    _raw_git(["config", "filter.lateevil.clean", f"{filter_bin} late:clean"], repo)
    _raw_git(["config", "filter.lateevil.smudge", f"{filter_bin} late:smudge"], repo)
    _raw_git(["config", "filter.lateevil.required", "true"], repo)

    (repo / "app.txt").write_text("turn 2\n", encoding="utf-8")
    config_reads["n"] = 0
    assert create_checkpoint(repo, "sess-f275", 1) is not None
    assert config_reads["n"] == 1
    assert _read_marks(mark_file) == []

    # Undo on turn 2 also sees the newly added filter and blocks smudge
    config_reads["n"] = 0
    revert_to_checkpoint(repo, "sess-f275", 0)
    assert config_reads["n"] == 1
    assert (repo / "app.txt").read_text(encoding="utf-8") == "turn 0\n"
    assert _read_marks(mark_file) == []
