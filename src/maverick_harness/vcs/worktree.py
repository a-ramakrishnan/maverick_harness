"""Optional per-session git worktree isolation for Mel Harness threads.

Creates isolated linked worktrees under ``~/.maverick/worktrees/<session_id>``
on dedicated branches (``mel/<session_id>``) so parallel threads can edit the
same files simultaneously without overwriting each other or touching the main
checkout.

Git records linked worktrees in the main repository's ``.git/worktrees/``
directory. Removal strictly refuses dirty worktrees and never passes
``--force`` to ``git worktree remove``.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from maverick_harness.vcs.checkpoints import (
    CheckpointError,
    _resolve_ref,
    _run_git,
    _validate_session_id,
    git_repo_root,
)
from maverick_harness.vcs.safe_git import (
    OWN_COPY_FILTERS_DISABLED_NOTE,
    FilterOverrides,
    SafeGitConfigError,
    inspect_repo_filter_overrides,
    run_safe_git,
)

_BRANCH_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/-]{0,127}$")


class WorktreeError(RuntimeError):
    """Base error for git worktree management."""


class DirtyWorktreeError(WorktreeError):
    """Raised when refusing to delete a worktree with uncommitted or untracked changes."""

    def __init__(self, worktree_path: Path, dirty_entries: list[str]) -> None:
        self.worktree_path = worktree_path
        self.dirty_entries = dirty_entries
        preview = ", ".join(dirty_entries[:8])
        suffix = f" (+{len(dirty_entries) - 8} more)" if len(dirty_entries) > 8 else ""
        super().__init__(
            f"Refusing to remove dirty worktree '{worktree_path}': {preview}{suffix}. "
            "Commit, stash, or revert changes before deleting this session."
        )


@dataclass(frozen=True)
class WorktreeInfo:
    session_id: str
    repo_root: Path
    worktree_path: Path
    branch_name: str
    disabled_filters: tuple[str, ...] = ()
    filter_note: str = ""


def default_worktrees_dir() -> Path:
    """Return the default per-user worktree base directory (~/.maverick/worktrees)."""
    return Path.home() / ".maverick" / "worktrees"


def validate_branch_name(branch_name: str) -> str:
    """Validate a git branch name against shell metacharacters and invalid ref syntax."""
    if (
        not branch_name
        or not _BRANCH_NAME_RE.match(branch_name)
        or ".." in branch_name
        or "//" in branch_name
        or branch_name.endswith(("/", ".", ".lock"))
        or "@{" in branch_name
    ):
        raise ValueError(f"Invalid git branch name: {branch_name!r}")
    return branch_name


def _ensure_secure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    if os.name == "posix":
        if path.parent.name == ".maverick":
            os.chmod(path.parent, 0o700)
        os.chmod(path, 0o700)


def _cleanup_failed_worktree(repo_root: Path, target: Path, branch: str) -> None:
    """Best-effort cleanup of a newly created worktree and branch after checkout failure."""
    shutil.rmtree(target, ignore_errors=True)
    for cleanup_args in (
        ["worktree", "prune"],
        ["update-ref", "-d", f"refs/heads/{branch}"],
    ):
        try:
            run_safe_git(
                cleanup_args,
                cwd=repo_root,
                inspect_filters=False,
                check=False,
            )
        except (OSError, subprocess.SubprocessError, SafeGitConfigError):
            pass


def create_session_worktree(
    repo_path: Path,
    session_id: str,
    *,
    base_dir: Path | None = None,
    branch_name: str | None = None,
) -> WorktreeInfo:
    """Create a linked git worktree at ``<base_dir>/<session_id>`` off current HEAD."""
    sid = _validate_session_id(session_id)
    repo_root = git_repo_root(repo_path)
    if repo_root is None:
        raise WorktreeError(
            f"Cannot create worktree: '{repo_path}' is not inside a git repository."
        )
    if _resolve_ref(repo_root, "HEAD") is None:
        raise WorktreeError(
            f"Cannot create worktree: repository '{repo_root}' has no commits yet."
        )

    root_dir = (base_dir or default_worktrees_dir()).expanduser().resolve()
    _ensure_secure_dir(root_dir)

    target = (root_dir / sid).resolve()
    if not target.is_relative_to(root_dir) or target == root_dir:
        raise WorktreeError(f"Invalid worktree destination for session '{sid}'.")
    if target.exists():
        raise WorktreeError(f"Worktree directory already exists: '{target}'.")

    branch = validate_branch_name(branch_name or f"mel/{sid}")
    worktree_created = False
    try:
        # Create the copy without checking out files first so conditional settings
        # (includeIf "onbranch:mel/**" or "gitdir:**/worktrees/**") are read inside
        # the copy before any file is written.
        _run_git(
            ["worktree", "add", "--no-checkout", "-b", branch, str(target), "HEAD"],
            cwd=repo_root,
        )
        worktree_created = True
        target_overrides = inspect_repo_filter_overrides(target)
        _run_git(
            ["reset", "--hard", "-q"],
            cwd=target,
            overrides=target_overrides,
        )
    except (
        CheckpointError,
        SafeGitConfigError,
        OSError,
        subprocess.SubprocessError,
    ) as e:
        if worktree_created:
            _cleanup_failed_worktree(repo_root, target, branch)
        raise WorktreeError(f"Failed to create git worktree: {e}") from e

    filter_note = (
        OWN_COPY_FILTERS_DISABLED_NOTE if target_overrides.disabled_filters else ""
    )
    return WorktreeInfo(
        session_id=sid,
        repo_root=repo_root,
        worktree_path=target,
        branch_name=branch,
        disabled_filters=target_overrides.disabled_filters,
        filter_note=filter_note,
    )


def is_worktree_dirty(
    worktree_path: Path,
    *,
    overrides: FilterOverrides | None = None,
) -> tuple[bool, list[str]]:
    """Return (dirty, status_lines) for a git worktree without touching .git/index."""
    if not worktree_path.is_dir():
        return False, []
    try:
        proc = _run_git(
            ["--no-optional-locks", "status", "--porcelain"],
            cwd=worktree_path,
            check=False,
            overrides=overrides,
        )
    except CheckpointError as e:
        raise WorktreeError(
            f"Unable to inspect worktree status for '{worktree_path}': {e}"
        ) from e
    if proc.returncode != 0:
        raise WorktreeError(
            f"Unable to inspect worktree status for '{worktree_path}': {proc.stderr.strip()}"
        )
    entries = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    return bool(entries), entries


def remove_session_worktree(
    repo_root: Path,
    worktree_path: Path,
    *,
    branch_name: str | None = None,
) -> tuple[bool, str]:
    """Safely remove a clean session worktree (refuses if dirty; never passes --force).

    If the worktree folder was already deleted externally, prunes stale worktree
    metadata from ``.git/worktrees/`` and attempts safe branch cleanup (``branch -d``).
    Returns ``(removed_dir, note)``.
    """
    git_root = git_repo_root(repo_root) or repo_root
    removed = False
    if worktree_path.exists():
        try:
            wt_overrides = inspect_repo_filter_overrides(worktree_path)
        except SafeGitConfigError as e:
            raise WorktreeError(
                f"Failed to remove git worktree '{worktree_path}': {e}"
            ) from e
        dirty, entries = is_worktree_dirty(worktree_path, overrides=wt_overrides)
        if dirty:
            raise DirtyWorktreeError(worktree_path, entries)
        try:
            # Deliberately NEVER pass --force; run with settings read inside the copy.
            _run_git(
                ["worktree", "remove", str(worktree_path)],
                cwd=worktree_path,
                overrides=wt_overrides,
            )
        except CheckpointError as e:
            raise WorktreeError(
                f"Failed to remove git worktree '{worktree_path}': {e}"
            ) from e
        removed = True
    else:
        _run_git(["worktree", "prune"], cwd=git_root, check=False)

    note = ""
    # Clean up the temporary session branch only if safely merged (-d, never -D)
    if branch_name and branch_name.startswith("mel/"):
        try:
            safe_branch = validate_branch_name(branch_name)
            proc = _run_git(["branch", "-d", safe_branch], cwd=git_root, check=False)
            if proc.returncode != 0 and _resolve_ref(
                git_root, f"refs/heads/{safe_branch}"
            ):
                note = f"Kept branch {safe_branch}: it has commits that aren't merged."
        except ValueError:
            pass
    return removed, note
