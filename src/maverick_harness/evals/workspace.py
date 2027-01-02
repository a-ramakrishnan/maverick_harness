"""Isolated per-case workspace snapshot helpers for EvalRunner (M25 Phase 1)."""

from __future__ import annotations

import os
import re
import shutil
import stat
import subprocess
import tempfile
from collections.abc import Mapping
from pathlib import Path, PurePosixPath
from typing import Any, Literal, cast

from maverick_harness.vcs.safe_git import SafeGitConfigError, run_safe_git

EvalIsolation = Literal["copy", "none"]
VALID_EVAL_ISOLATIONS: frozenset[str] = frozenset({"copy", "none"})

_SAFE_PREFIX_RE = re.compile(r"[^A-Za-z0-9._-]+")


class WorkspaceSnapshotError(ValueError):
    """Raised when an eval workspace snapshot cannot be prepared safely."""


def normalize_eval_isolation(value: str | None) -> EvalIsolation:
    """Validate and return an EvalIsolation mode (defaults to 'copy')."""
    if value is None:
        return "copy"
    if value in VALID_EVAL_ISOLATIONS:
        return cast(EvalIsolation, value)
    raise ValueError(
        f"Unknown eval isolation mode '{value}'. Expected one of: copy, none."
    )


def create_eval_base_dir(suite_name: str = "eval") -> Path:
    """Create a temporary base directory to hold per-case eval workspace snapshots."""
    safe = _SAFE_PREFIX_RE.sub("-", suite_name).strip("-")[:32] or "eval"
    return Path(tempfile.mkdtemp(prefix=f"mel-eval-{safe}-"))


def _is_git_worktree(source_root: Path) -> bool:
    try:
        proc = run_safe_git(
            ["rev-parse", "--is-inside-work-tree"],
            cwd=source_root,
            timeout=15,
            text=True,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return proc.returncode == 0 and proc.stdout.strip() == "true"


def _list_git_snapshot_files(source_root: Path) -> list[str]:
    try:
        proc = run_safe_git(
            ["ls-files", "-co", "--exclude-standard", "-z"],
            cwd=source_root,
            timeout=30,
            text=False,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired, SafeGitConfigError) as e:
        raise WorkspaceSnapshotError(
            f"Failed to list git files in '{source_root}': {e}"
        ) from e
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise WorkspaceSnapshotError(
            f"git ls-files failed in '{source_root}' (exit {proc.returncode}): {err}"
        )
    if not proc.stdout:
        return []
    return [
        entry.decode("utf-8", errors="surrogateescape")
        for entry in proc.stdout.split(b"\x00")
        if entry
    ]


def _validate_setup_rel_path(rel_path: str) -> PurePosixPath:
    if not rel_path or "\x00" in rel_path:
        raise WorkspaceSnapshotError(f"Invalid setup_files path: {rel_path!r}")
    if "\\" in rel_path:
        raise WorkspaceSnapshotError(
            f"setup_files path must use '/' separators and stay inside workspace: {rel_path!r}"
        )
    pure = PurePosixPath(rel_path)
    if pure.is_absolute() or any(part in {"", ".", ".."} for part in pure.parts):
        raise WorkspaceSnapshotError(
            f"setup_files path escapes workspace: {rel_path!r}"
        )
    if ".git" in pure.parts:
        raise WorkspaceSnapshotError(
            f"setup_files path cannot write into .git: {rel_path!r}"
        )
    if len(pure.parts[0]) >= 2 and pure.parts[0][1] == ":":
        raise WorkspaceSnapshotError(
            f"setup_files path cannot use a drive prefix: {rel_path!r}"
        )
    return pure


def _write_setup_files(dest_root: Path, setup_files: Mapping[str, str]) -> None:
    resolved_root = dest_root.resolve()
    for rel_path, content in setup_files.items():
        pure = _validate_setup_rel_path(rel_path)
        cursor = resolved_root
        for part in pure.parts[:-1]:
            cursor = cursor / part
            if cursor.is_symlink():
                raise WorkspaceSnapshotError(
                    f"setup_files path traverses symlink: {rel_path!r}"
                )
            if cursor.exists() and not cursor.is_dir():
                raise WorkspaceSnapshotError(
                    f"setup_files parent is not a directory: {rel_path!r}"
                )
        target = cursor / pure.parts[-1]
        if target.is_symlink():
            raise WorkspaceSnapshotError(
                f"setup_files target is a symlink: {rel_path!r}"
            )
        if target.exists() and target.is_dir():
            raise WorkspaceSnapshotError(
                f"setup_files target is a directory: {rel_path!r}"
            )
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.parent.resolve().is_relative_to(resolved_root):
            raise WorkspaceSnapshotError(
                f"setup_files path escapes workspace: {rel_path!r}"
            )
        target.write_text(content, encoding="utf-8")


def _copy_git_files(source_root: Path, dest_root: Path) -> None:
    rel_paths = _list_git_snapshot_files(source_root)
    resolved_src = source_root.resolve()
    resolved_dst = dest_root.resolve()
    seen: set[str] = set()
    for rel in rel_paths:
        if rel in seen:
            continue
        seen.add(rel)
        parts = Path(rel).parts
        if not parts or ".git" in parts or ".." in parts:
            continue
        src = resolved_src / rel
        if not src.exists() and not src.is_symlink():
            # Tracked file deleted in the working tree: skip cleanly.
            continue
        if src.is_dir() and not src.is_symlink():
            # Submodule gitlink directory entry: skip rather than failing copy2.
            continue
        dst = resolved_dst / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.is_symlink():
            if dst.exists() or dst.is_symlink():
                dst.unlink()
            os.symlink(os.readlink(src), dst)
        else:
            shutil.copy2(src, dst)


def create_workspace_snapshot(
    source_root: Path,
    dest_dir: Path | None = None,
    *,
    base_dir: Path | None = None,
    case_id: str | None = None,
    setup_files: Mapping[str, str] | None = None,
) -> Path:
    """Create a clean isolated copy of ``source_root`` and write any ``setup_files``.

    In a git repository, copies tracked files (including uncommitted edits) plus
    untracked non-ignored files via ``git ls-files -co --exclude-standard``.
    Outside a git repository, copies the directory tree minus ``.git``.
    """
    src = source_root.resolve()
    if not src.is_dir():
        raise WorkspaceSnapshotError(
            f"Source workspace does not exist or is not a directory: {src}"
        )

    if setup_files:
        for rel_path in setup_files:
            _validate_setup_rel_path(rel_path)

    created_target = False
    if dest_dir is not None or base_dir is not None:
        if dest_dir is not None:
            target = dest_dir
        else:
            assert base_dir is not None
            leaf = _SAFE_PREFIX_RE.sub("-", case_id or "case").strip("-") or "case"
            target = base_dir / leaf
        resolved_target = target.resolve()
        if (
            resolved_target == src
            or resolved_target.is_relative_to(src)
            or src.is_relative_to(resolved_target)
        ):
            raise WorkspaceSnapshotError(
                f"Snapshot destination '{resolved_target}' overlaps source workspace '{src}'."
            )
        if target.is_symlink():
            raise WorkspaceSnapshotError(
                f"Snapshot destination '{target}' cannot be a symlink."
            )
        if target.exists():
            if not target.is_dir():
                raise WorkspaceSnapshotError(
                    f"Snapshot destination '{target}' exists and is not a directory."
                )
            if any(target.iterdir()):
                raise WorkspaceSnapshotError(
                    f"Snapshot destination '{target}' must be new or empty."
                )
        else:
            target.mkdir(parents=True, exist_ok=False)
            created_target = True
    else:
        leaf = _SAFE_PREFIX_RE.sub("-", case_id or "case").strip("-") or "case"
        target = Path(tempfile.mkdtemp(prefix=f"mel-eval-{leaf}-"))
        created_target = True
        resolved_target = target.resolve()
        if (
            resolved_target == src
            or resolved_target.is_relative_to(src)
            or src.is_relative_to(resolved_target)
        ):
            cleanup_workspace_snapshot(resolved_target)
            raise WorkspaceSnapshotError(
                f"Snapshot destination '{resolved_target}' overlaps source workspace '{src}'."
            )

    try:
        if _is_git_worktree(src):
            _copy_git_files(src, resolved_target)
        else:
            shutil.copytree(
                src,
                resolved_target,
                symlinks=True,
                ignore=shutil.ignore_patterns(".git"),
                dirs_exist_ok=True,
            )
        if setup_files:
            _write_setup_files(resolved_target, setup_files)
    except WorkspaceSnapshotError:
        if created_target:
            cleanup_workspace_snapshot(resolved_target)
        raise
    except OSError as e:
        if created_target:
            cleanup_workspace_snapshot(resolved_target)
        raise WorkspaceSnapshotError(
            f"Failed to create workspace snapshot from '{src}': {e}"
        ) from e

    return resolved_target


def _handle_remove_readonly(func: Any, path: str, _exc: BaseException) -> None:
    try:
        os.chmod(path, stat.S_IRWXU)
    except OSError:
        return
    func(path)


def cleanup_workspace_snapshot(path: Path) -> None:
    """Best-effort removal of a temporary snapshot directory."""
    if not path.exists() and not path.is_symlink():
        return
    shutil.rmtree(path, onexc=_handle_remove_readonly)
