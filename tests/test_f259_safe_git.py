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
    inspect_repo_filter_overrides,
    run_safe_git,
)
from maverick_harness.vcs.worktree import create_session_worktree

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
