"""Hidden git checkpoints and safe diff-based rollback for Mel Harness sessions.

Snapshots are written to hidden refs (``refs/mel/checkpoints/<session_id>/<turn>``)
using a temporary ``GIT_INDEX_FILE`` so the user's real ``.git/index``, ``HEAD``,
and branch ``git log`` are never modified.

Rollback diffs the current worktree against the target snapshot, deleting only
files introduced after the target turn and restoring modified/deleted files from
the target commit via a temporary index. ``git clean`` is never invoked, so
ignored files such as ``.env`` and ``node_modules`` always survive.
"""

from __future__ import annotations

import os
import re
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

from maverick_harness.vcs.safe_git import (
    FilterOverrides,
    SafeGitConfigError,
    inspect_repo_filter_overrides,
    run_safe_git,
)

CHECKPOINT_REF_PREFIX = "refs/mel/checkpoints"
TURN_START_REF_PREFIX = "refs/mel/turn-starts"
PRE_REVERT_REF_PREFIX = "refs/mel/pre-revert"
_SESSION_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_GIT_TIMEOUT_SECONDS = 30


class CheckpointError(RuntimeError):
    """Base error for checkpoint operations."""


class CheckpointNotFoundError(CheckpointError):
    """Raised when a requested session checkpoint turn does not exist."""


class OutsideChangesError(CheckpointError):
    """Raised when workspace files were modified outside Mel since the latest checkpoint."""

    def __init__(self, changed_files: list[str]) -> None:
        self.changed_files = changed_files
        preview = ", ".join(changed_files[:10])
        suffix = (
            f" (+{len(changed_files) - 10} more)" if len(changed_files) > 10 else ""
        )
        super().__init__(
            f"Files changed outside Mel since the latest checkpoint: {preview}{suffix}. "
            "Pass force=true to revert anyway."
        )


@dataclass(frozen=True)
class CheckpointInfo:
    session_id: str
    turn: int
    ref: str
    commit_sha: str
    tree_sha: str


@dataclass(frozen=True)
class RevertResult:
    session_id: str
    target_turn: int
    deleted_files: list[str]
    restored_files: list[str]
    removed_refs: int
    pre_revert_ref: str = ""


def _validate_session_id(session_id: str) -> str:
    if not _SESSION_ID_RE.match(session_id) or ".." in session_id:
        raise ValueError(f"Invalid session_id for git checkpoint ref: {session_id!r}")
    return session_id


def _validate_turn(turn: int) -> int:
    if isinstance(turn, bool) or not isinstance(turn, int) or turn < 0:
        raise ValueError(f"Checkpoint turn must be a non-negative int, got {turn!r}")
    return turn


def _checkpoint_ref(session_id: str, turn: int) -> str:
    sid = _validate_session_id(session_id)
    t = _validate_turn(turn)
    return f"{CHECKPOINT_REF_PREFIX}/{sid}/{t}"


def _turn_start_ref(session_id: str, turn: int) -> str:
    sid = _validate_session_id(session_id)
    t = _validate_turn(turn)
    if t < 1:
        raise ValueError(f"Turn-start turn must be a positive int, got {turn!r}")
    return f"{TURN_START_REF_PREFIX}/{sid}/{t}"


def _run_git(
    args: list[str],
    *,
    cwd: Path,
    env: dict[str, str] | None = None,
    check: bool = True,
    overrides: FilterOverrides | None = None,
) -> subprocess.CompletedProcess[str]:
    try:
        proc = run_safe_git(
            args,
            cwd=cwd,
            env=env,
            timeout=_GIT_TIMEOUT_SECONDS,
            text=True,
            check=False,
            overrides=overrides,
        )
    except SafeGitConfigError as e:
        raise CheckpointError(f"Refusing to run git {' '.join(args[:3])}: {e}") from e
    if check and proc.returncode != 0:
        detail = proc.stderr.strip() or proc.stdout.strip() or f"exit {proc.returncode}"
        raise CheckpointError(f"git {' '.join(args[:3])} failed: {detail}")
    return proc


def git_repo_root(workspace_root: Path) -> Path | None:
    """Return the resolved git top-level directory for workspace_root, or None."""
    try:
        proc = _run_git(
            ["--no-optional-locks", "rev-parse", "--show-toplevel"],
            cwd=workspace_root,
            check=False,
        )
    except (OSError, subprocess.SubprocessError, CheckpointError):
        return None
    if proc.returncode != 0:
        return None
    raw = proc.stdout.strip()
    return Path(raw).resolve() if raw else None


def is_git_repo(workspace_root: Path) -> bool:
    """Return True if workspace_root is inside a git repository."""
    return git_repo_root(workspace_root) is not None


def _read_overrides_for_work(repo_root: Path) -> FilterOverrides:
    """Read repo Git config once for a single unit of work (F275)."""
    try:
        return inspect_repo_filter_overrides(repo_root)
    except SafeGitConfigError as e:
        raise CheckpointError(f"Refusing to run git in '{repo_root}': {e}") from e


def _snapshot_worktree_tree_sha(
    repo_root: Path,
    *,
    overrides: FilterOverrides | None = None,
) -> str:
    """Index the entire non-ignored worktree into a temporary GIT_INDEX_FILE and return its tree SHA."""
    eff_overrides = (
        overrides if overrides is not None else _read_overrides_for_work(repo_root)
    )
    with tempfile.TemporaryDirectory(prefix="mel_git_idx_") as tmpdir:
        tmp_index = str(Path(tmpdir) / "index")
        idx_env = {"GIT_INDEX_FILE": tmp_index}
        _run_git(["add", "-A"], cwd=repo_root, env=idx_env, overrides=eff_overrides)
        tree_proc = _run_git(
            ["write-tree"], cwd=repo_root, env=idx_env, overrides=eff_overrides
        )
        return tree_proc.stdout.strip()


def _resolve_ref(repo_root: Path, ref: str) -> str | None:
    proc = _run_git(
        ["--no-optional-locks", "rev-parse", "--verify", "--quiet", ref],
        cwd=repo_root,
        check=False,
    )
    if proc.returncode != 0:
        return None
    sha = proc.stdout.strip()
    return sha or None


def create_checkpoint(
    workspace_root: Path,
    session_id: str,
    turn: int,
) -> CheckpointInfo | None:
    """Snapshot workspace_root to refs/mel/checkpoints/<session_id>/<turn>.

    Returns None gracefully when workspace_root is not inside a git repository.
    Never modifies .git/index, HEAD, or any user branch.
    """
    ref = _checkpoint_ref(session_id, turn)
    repo_root = git_repo_root(workspace_root)
    if repo_root is None:
        return None

    tree_sha = _snapshot_worktree_tree_sha(repo_root)
    commit_args = ["commit-tree", tree_sha]
    if turn > 0:
        prev_sha = _resolve_ref(repo_root, _checkpoint_ref(session_id, turn - 1))
        if prev_sha:
            commit_args.extend(["-p", prev_sha])
    commit_args.extend(["-m", f"mel checkpoint {session_id} turn {turn}"])

    identity_env = {
        "GIT_AUTHOR_NAME": os.environ.get("GIT_AUTHOR_NAME", "Mel Harness"),
        "GIT_AUTHOR_EMAIL": os.environ.get("GIT_AUTHOR_EMAIL", "mel@local"),
        "GIT_COMMITTER_NAME": os.environ.get("GIT_COMMITTER_NAME", "Mel Harness"),
        "GIT_COMMITTER_EMAIL": os.environ.get("GIT_COMMITTER_EMAIL", "mel@local"),
    }
    commit_sha = _run_git(commit_args, cwd=repo_root, env=identity_env).stdout.strip()
    _run_git(["update-ref", ref, commit_sha], cwd=repo_root)
    return CheckpointInfo(
        session_id=session_id,
        turn=turn,
        ref=ref,
        commit_sha=commit_sha,
        tree_sha=tree_sha,
    )


def list_checkpoints(workspace_root: Path, session_id: str) -> list[CheckpointInfo]:
    """List existing git checkpoint refs for a session ordered by turn ascending."""
    sid = _validate_session_id(session_id)
    repo_root = git_repo_root(workspace_root)
    if repo_root is None:
        return []

    prefix = f"{CHECKPOINT_REF_PREFIX}/{sid}/"
    proc = _run_git(
        [
            "--no-optional-locks",
            "for-each-ref",
            "--format=%(refname) %(objectname) %(tree)",
            prefix,
        ],
        cwd=repo_root,
        check=False,
    )
    if proc.returncode != 0:
        return []

    items: list[CheckpointInfo] = []
    for line in proc.stdout.splitlines():
        parts = line.strip().split()
        if len(parts) < 3:
            continue
        ref_name, commit_sha, tree_sha = parts[0], parts[1], parts[2]
        turn_str = ref_name.removeprefix(prefix)
        if not turn_str.isdigit():
            continue
        items.append(
            CheckpointInfo(
                session_id=sid,
                turn=int(turn_str),
                ref=ref_name,
                commit_sha=commit_sha,
                tree_sha=tree_sha,
            )
        )
    items.sort(key=lambda c: c.turn)
    return items


def create_turn_start(
    workspace_root: Path,
    session_id: str,
    turn: int,
) -> CheckpointInfo | None:
    """Snapshot workspace_root to refs/mel/turn-starts/<session_id>/<turn> before a turn runs.

    Stored separately from ``refs/mel/checkpoints`` so Revert and outside-change
    detection continue to compare only against completed turn checkpoints.
    Returns None gracefully when workspace_root is not inside a git repository.
    """
    ref = _turn_start_ref(session_id, turn)
    repo_root = git_repo_root(workspace_root)
    if repo_root is None:
        return None

    tree_sha = _snapshot_worktree_tree_sha(repo_root)
    identity_env = {
        "GIT_AUTHOR_NAME": os.environ.get("GIT_AUTHOR_NAME", "Mel Harness"),
        "GIT_AUTHOR_EMAIL": os.environ.get("GIT_AUTHOR_EMAIL", "mel@local"),
        "GIT_COMMITTER_NAME": os.environ.get("GIT_COMMITTER_NAME", "Mel Harness"),
        "GIT_COMMITTER_EMAIL": os.environ.get("GIT_COMMITTER_EMAIL", "mel@local"),
    }
    commit_sha = _run_git(
        ["commit-tree", tree_sha, "-m", f"mel turn start {session_id} turn {turn}"],
        cwd=repo_root,
        env=identity_env,
    ).stdout.strip()
    _run_git(["update-ref", ref, commit_sha], cwd=repo_root)
    return CheckpointInfo(
        session_id=session_id,
        turn=turn,
        ref=ref,
        commit_sha=commit_sha,
        tree_sha=tree_sha,
    )


def list_turn_starts(workspace_root: Path, session_id: str) -> list[CheckpointInfo]:
    """List existing git turn-start refs for a session ordered by turn ascending."""
    sid = _validate_session_id(session_id)
    repo_root = git_repo_root(workspace_root)
    if repo_root is None:
        return []

    prefix = f"{TURN_START_REF_PREFIX}/{sid}/"
    proc = _run_git(
        [
            "--no-optional-locks",
            "for-each-ref",
            "--format=%(refname) %(objectname) %(tree)",
            prefix,
        ],
        cwd=repo_root,
        check=False,
    )
    if proc.returncode != 0:
        return []

    items: list[CheckpointInfo] = []
    for line in proc.stdout.splitlines():
        parts = line.strip().split()
        if len(parts) < 3:
            continue
        ref_name, commit_sha, tree_sha = parts[0], parts[1], parts[2]
        turn_str = ref_name.removeprefix(prefix)
        if not turn_str.isdigit():
            continue
        items.append(
            CheckpointInfo(
                session_id=sid,
                turn=int(turn_str),
                ref=ref_name,
                commit_sha=commit_sha,
                tree_sha=tree_sha,
            )
        )
    items.sort(key=lambda c: c.turn)
    return items


def delete_turn_start(workspace_root: Path, session_id: str, turn: int) -> bool:
    """Delete refs/mel/turn-starts/<session_id>/<turn> if it exists."""
    ref = _turn_start_ref(session_id, turn)
    repo_root = git_repo_root(workspace_root)
    if repo_root is None:
        return False
    proc = _run_git(["update-ref", "-d", ref], cwd=repo_root, check=False)
    return proc.returncode == 0


def _parse_diff_tree_name_status_z(raw: str) -> list[tuple[str, str]]:
    """Parse ``git diff-tree -r --name-status -z --no-commit-id --no-renames`` output."""
    tokens = [tok for tok in raw.split("\0") if tok]
    pairs: list[tuple[str, str]] = []
    idx = 0
    while idx + 1 < len(tokens):
        status = tokens[idx]
        rel_path = tokens[idx + 1]
        pairs.append((status, rel_path))
        idx += 2
    return pairs


def _workspace_pathspec(workspace_root: Path, repo_root: Path) -> str:
    """Return a repo-relative git pathspec limiting diffs/reverts to workspace_root."""
    rel = workspace_root.resolve().relative_to(repo_root.resolve())
    rel_posix = rel.as_posix()
    return "." if rel_posix in {"", "."} else rel_posix


def _save_pre_revert_snapshot(repo_root: Path, session_id: str, tree_sha: str) -> str:
    """Save current tree to refs/mel/pre-revert/<session_id>/<n> and return the ref name."""
    prefix = f"{PRE_REVERT_REF_PREFIX}/{session_id}/"
    proc = _run_git(
        ["--no-optional-locks", "for-each-ref", "--format=%(refname)", prefix],
        cwd=repo_root,
        check=False,
    )
    max_num = 0
    if proc.returncode == 0:
        for line in proc.stdout.splitlines():
            suffix = line.strip().removeprefix(prefix)
            if suffix.isdigit():
                max_num = max(max_num, int(suffix))
    next_num = max_num + 1
    ref = f"{prefix}{next_num}"
    identity_env = {
        "GIT_AUTHOR_NAME": os.environ.get("GIT_AUTHOR_NAME", "Mel Harness"),
        "GIT_AUTHOR_EMAIL": os.environ.get("GIT_AUTHOR_EMAIL", "mel@local"),
        "GIT_COMMITTER_NAME": os.environ.get("GIT_COMMITTER_NAME", "Mel Harness"),
        "GIT_COMMITTER_EMAIL": os.environ.get("GIT_COMMITTER_EMAIL", "mel@local"),
    }
    commit_sha = _run_git(
        [
            "commit-tree",
            tree_sha,
            "-m",
            f"mel pre-revert snapshot {session_id} #{next_num}",
        ],
        cwd=repo_root,
        env=identity_env,
    ).stdout.strip()
    _run_git(["update-ref", ref, commit_sha], cwd=repo_root)
    return ref


def has_outside_changes(
    workspace_root: Path, session_id: str
) -> tuple[bool, list[str]]:
    """Return (changed, paths) comparing the current worktree to the session's latest checkpoint."""
    repo_root = git_repo_root(workspace_root)
    if repo_root is None:
        return False, []
    existing = list_checkpoints(repo_root, session_id)
    if not existing:
        return False, []
    latest = existing[-1]
    overrides = _read_overrides_for_work(repo_root)
    current_tree = _snapshot_worktree_tree_sha(repo_root, overrides=overrides)
    if current_tree == latest.tree_sha:
        return False, []
    pathspec = _workspace_pathspec(workspace_root, repo_root)
    proc = _run_git(
        [
            "--no-optional-locks",
            "diff-tree",
            "-r",
            "--name-only",
            "-z",
            "--no-commit-id",
            latest.tree_sha,
            current_tree,
            "--",
            pathspec,
        ],
        cwd=repo_root,
        overrides=overrides,
    )
    changed = [p for p in proc.stdout.split("\0") if p]
    return bool(changed), changed


def _prune_empty_parents(path: Path, stop_at: Path) -> None:
    parent = path.parent
    while parent != stop_at and parent.is_relative_to(stop_at):
        try:
            parent.rmdir()
        except OSError:
            break
        parent = parent.parent


def _safe_worktree_path(repo_root: Path, rel_path: str) -> Path:
    """Validate rel_path stays inside repo_root without following a leaf symlink."""
    rel = Path(rel_path)
    if not rel_path or rel.is_absolute() or ".." in rel.parts:
        raise CheckpointError(
            f"Refusing to touch path outside repository root: {rel_path}"
        )
    # Reject any symlinked parent directory along the path
    cur = repo_root
    for part in rel.parts[:-1]:
        cur = cur / part
        if cur.is_symlink():
            raise CheckpointError(
                f"Refusing to traverse symlinked parent directory: {rel_path}"
            )
    candidate = repo_root / rel
    if not candidate.parent.resolve().is_relative_to(repo_root):
        raise CheckpointError(
            f"Refusing to touch path outside repository root: {rel_path}"
        )
    return candidate


def revert_to_checkpoint(
    workspace_root: Path,
    session_id: str,
    target_turn: int,
    *,
    force: bool = False,
) -> RevertResult:
    """Safely restore workspace_root to the state captured at target_turn.

    - Refuses with ``OutsideChangesError`` if files changed outside Mel since the
      latest checkpoint (unless ``force=True``).
    - Deletes only files added after ``target_turn``; never runs ``git clean``.
    - Restores modified/deleted files using a temporary ``GIT_INDEX_FILE`` so
      the user's ``.git/index`` is untouched.
    - Removes checkpoint refs for turns strictly greater than ``target_turn``.
    """
    sid = _validate_session_id(session_id)
    turn = _validate_turn(target_turn)
    repo_root = git_repo_root(workspace_root)
    if repo_root is None:
        raise CheckpointNotFoundError(
            f"Workspace '{workspace_root}' is not a git repository."
        )

    existing = list_checkpoints(repo_root, sid)
    target = next((c for c in existing if c.turn == turn), None)
    if target is None:
        raise CheckpointNotFoundError(
            f"No checkpoint found for session '{sid}' at turn {turn}."
        )

    latest = existing[-1]
    overrides = _read_overrides_for_work(repo_root)
    current_tree = _snapshot_worktree_tree_sha(repo_root, overrides=overrides)
    pathspec = _workspace_pathspec(workspace_root, repo_root)
    if not force and current_tree != latest.tree_sha:
        diff_out = _run_git(
            [
                "--no-optional-locks",
                "diff-tree",
                "-r",
                "--name-only",
                "-z",
                "--no-commit-id",
                latest.tree_sha,
                current_tree,
                "--",
                pathspec,
            ],
            cwd=repo_root,
            overrides=overrides,
        ).stdout
        outside = [p for p in diff_out.split("\0") if p]
        if outside:
            raise OutsideChangesError(outside)

    pre_revert_ref = _save_pre_revert_snapshot(repo_root, sid, current_tree)
    deleted_files: list[str] = []
    restored_files: list[str] = []

    if current_tree != target.tree_sha:
        diff_raw = _run_git(
            [
                "--no-optional-locks",
                "diff-tree",
                "-r",
                "--name-status",
                "-z",
                "--no-commit-id",
                "--no-renames",
                target.tree_sha,
                current_tree,
                "--",
                pathspec,
            ],
            cwd=repo_root,
            overrides=overrides,
        ).stdout
        # Validate every diff path up front before mutating anything on disk.
        to_delete: list[tuple[str, Path]] = []
        to_restore: list[str] = []
        for status, rel_path in _parse_diff_tree_name_status_z(diff_raw):
            candidate = _safe_worktree_path(repo_root, rel_path)
            if status == "A":
                to_delete.append((rel_path, candidate))
            else:
                to_restore.append(rel_path)

        prune_stop = workspace_root.resolve()
        for rel_path, candidate in to_delete:
            # File or symlink did not exist at target_turn -> remove it itself (never follow symlink)
            if candidate.is_symlink() or candidate.is_file():
                candidate.unlink(missing_ok=True)
                _prune_empty_parents(candidate, prune_stop)
            deleted_files.append(rel_path)

        restored_files.extend(to_restore)
        if restored_files:
            with tempfile.TemporaryDirectory(prefix="mel_git_restore_") as tmpdir:
                tmp_index = str(Path(tmpdir) / "index")
                idx_env = {"GIT_INDEX_FILE": tmp_index}
                batch_size = 200
                for start in range(0, len(restored_files), batch_size):
                    batch = restored_files[start : start + batch_size]
                    _run_git(
                        ["checkout", target.commit_sha, "--", *batch],
                        cwd=repo_root,
                        env=idx_env,
                        overrides=overrides,
                    )

    removed_refs = 0
    for cp in existing:
        if cp.turn > turn:
            _run_git(["update-ref", "-d", cp.ref], cwd=repo_root)
            removed_refs += 1
    for ts_cp in list_turn_starts(repo_root, sid):
        if ts_cp.turn > turn:
            _run_git(["update-ref", "-d", ts_cp.ref], cwd=repo_root, check=False)

    return RevertResult(
        session_id=sid,
        target_turn=turn,
        deleted_files=deleted_files,
        restored_files=restored_files,
        removed_refs=removed_refs,
        pre_revert_ref=pre_revert_ref,
    )


def delete_session_checkpoints(workspace_root: Path, session_id: str) -> int:
    """Delete all refs/mel/checkpoints, refs/mel/turn-starts, and refs/mel/pre-revert refs for a session."""
    sid = _validate_session_id(session_id)
    repo_root = git_repo_root(workspace_root)
    if repo_root is None:
        return 0
    existing = list_checkpoints(repo_root, sid)
    deleted = 0
    for cp in existing:
        proc = _run_git(["update-ref", "-d", cp.ref], cwd=repo_root, check=False)
        if proc.returncode == 0:
            deleted += 1
    for ts_cp in list_turn_starts(repo_root, sid):
        proc = _run_git(["update-ref", "-d", ts_cp.ref], cwd=repo_root, check=False)
        if proc.returncode == 0:
            deleted += 1
    pre_prefix = f"{PRE_REVERT_REF_PREFIX}/{sid}/"
    pre_proc = _run_git(
        ["--no-optional-locks", "for-each-ref", "--format=%(refname)", pre_prefix],
        cwd=repo_root,
        check=False,
    )
    if pre_proc.returncode == 0:
        for line in pre_proc.stdout.splitlines():
            ref = line.strip()
            if ref:
                proc = _run_git(["update-ref", "-d", ref], cwd=repo_root, check=False)
                if proc.returncode == 0:
                    deleted += 1
    return deleted
