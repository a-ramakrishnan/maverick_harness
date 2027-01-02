"""Safe git commit, push, and GitHub PR helpers using argument lists (never a shell).

Every branch and remote name is validated before execution to prevent shell or
option injection. Nothing commits, pushes, or opens a PR unless explicitly
invoked by the caller after user confirmation.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from maverick_harness.tools.files import _is_secret_path
from maverick_harness.vcs.checkpoints import (
    CheckpointError,
    _read_overrides_for_work,
    _resolve_ref,
    _run_git,
    _safe_worktree_path,
    _snapshot_worktree_tree_sha,
    git_repo_root,
    list_checkpoints,
)
from maverick_harness.vcs.diffs import (
    FileDiff,
    compute_session_diff,
    resolve_branch_base,
)
from maverick_harness.vcs.safe_git import FilterOverrides, run_user_git
from maverick_harness.vcs.worktree import validate_branch_name

_REMOTE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_GH_TIMEOUT_SECONDS = 60
_PROTECTED_DEFAULT_BRANCHES = frozenset({"main", "master"})


class GitPrError(RuntimeError):
    """Raised when a git commit, push, or gh PR action fails or is invalid."""


class ProtectedBranchError(GitPrError):
    """Raised when attempting to push directly to a protected base branch."""


@dataclass
class DraftFileEntry:
    path: str
    status: str
    selected: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class GitStatusSummary:
    is_git_repo: bool
    branch: str = ""
    base_branch: str = ""
    has_changes: bool = False
    changed_files: list[str] = field(default_factory=list)
    ahead_commits: int = 0
    gh_available: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CommitDraft:
    message: str
    pr_title: str
    pr_body: str
    branch: str
    base_branch: str
    current_branch: str = ""
    files: list[str] = field(default_factory=list)
    file_entries: list[DraftFileEntry] = field(default_factory=list)
    excluded_secrets: list[str] = field(default_factory=list)
    source: str = "heuristic"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CommitResult:
    commit_sha: str
    branch: str
    message: str
    files_committed: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PushResult:
    remote: str
    branch: str
    output: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PullRequestResult:
    url: str
    title: str
    base: str
    head: str
    output: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def validate_remote_name(remote: str) -> str:
    """Validate a git remote name against option/shell injection."""
    if not remote or not _REMOTE_NAME_RE.match(remote) or ".." in remote:
        raise ValueError(f"Invalid git remote name: {remote!r}")
    return remote


def _current_branch(repo_root: Path) -> str:
    proc = _run_git(
        ["--no-optional-locks", "rev-parse", "--abbrev-ref", "HEAD"],
        cwd=repo_root,
        check=False,
    )
    if proc.returncode != 0:
        return ""
    return proc.stdout.strip()


def _strip_remote_prefix(base_ref: str | None) -> str:
    if not base_ref:
        return "main"
    if base_ref.startswith("origin/"):
        return base_ref[len("origin/") :]
    return base_ref


def get_git_status_summary(
    workspace_root: Path,
    *,
    overrides: FilterOverrides | None = None,
) -> GitStatusSummary:
    """Inspect current git branch, dirty files, ahead commit count, and gh availability."""
    repo_root = git_repo_root(workspace_root)
    if repo_root is None:
        return GitStatusSummary(
            is_git_repo=False,
            gh_available=shutil.which("gh") is not None,
        )

    eff_overrides = (
        overrides if overrides is not None else _read_overrides_for_work(repo_root)
    )
    branch = _current_branch(repo_root)
    raw_base = resolve_branch_base(repo_root)
    base_branch = _strip_remote_prefix(raw_base)

    status_proc = _run_git(
        ["--no-optional-locks", "status", "--porcelain"],
        cwd=repo_root,
        check=False,
        overrides=eff_overrides,
    )
    changed = [line.strip() for line in status_proc.stdout.splitlines() if line.strip()]

    ahead = 0
    if raw_base and _resolve_ref(repo_root, "HEAD") is not None:
        cnt_proc = _run_git(
            ["--no-optional-locks", "rev-list", "--count", f"{raw_base}..HEAD"],
            cwd=repo_root,
            check=False,
            overrides=eff_overrides,
        )
        if cnt_proc.returncode == 0 and cnt_proc.stdout.strip().isdigit():
            ahead = int(cnt_proc.stdout.strip())

    return GitStatusSummary(
        is_git_repo=True,
        branch=branch,
        base_branch=base_branch,
        has_changes=bool(changed),
        changed_files=changed,
        ahead_commits=ahead,
        gh_available=shutil.which("gh") is not None,
    )


def _is_secret_file_diff(fd: FileDiff) -> bool:
    return _is_secret_path(Path(fd.path)) or (
        bool(fd.old_path) and _is_secret_path(Path(fd.old_path))
    )


def _is_protected_base_branch(branch: str, base_branch: str) -> bool:
    protected = set(_PROTECTED_DEFAULT_BRANCHES)
    if base_branch:
        protected.add(base_branch)
    return branch in protected


def _suggest_branch_name(session_id: str, files: list[str]) -> str:
    sid_clean = re.sub(r"[^A-Za-z0-9._-]+", "-", session_id).strip(".-")[:16]
    if not sid_clean or not sid_clean[0].isalnum():
        sid_clean = "session"
    slug = ""
    if files:
        stem = Path(files[0]).stem.lower()
        slug = re.sub(r"[^a-z0-9]+", "-", stem).strip("-")[:24]
    candidate = f"mel/{sid_clean}-{slug}" if slug else f"mel/{sid_clean}"
    try:
        return validate_branch_name(candidate)
    except ValueError:
        return validate_branch_name(f"mel/{sid_clean}")


def _session_changed_paths(
    repo_root: Path,
    session_id: str,
    *,
    overrides: FilterOverrides | None = None,
) -> set[str] | None:
    """Return paths changed since this session's turn-0 checkpoint, or None if unavailable."""
    try:
        checkpoints = list_checkpoints(repo_root, session_id)
    except (CheckpointError, ValueError):
        return None
    cp0 = next((c for c in checkpoints if c.turn == 0), None)
    if cp0 is None:
        return None
    try:
        current_tree = _snapshot_worktree_tree_sha(repo_root, overrides=overrides)
    except CheckpointError:
        return None
    proc = _run_git(
        [
            "--no-optional-locks",
            "diff-tree",
            "-r",
            "--name-only",
            "-z",
            "--no-commit-id",
            "--no-renames",
            cp0.tree_sha,
            current_tree,
        ],
        cwd=repo_root,
        check=False,
        overrides=overrides,
    )
    if proc.returncode != 0:
        return None
    return {tok for tok in proc.stdout.split("\0") if tok}


def build_safe_draft_diff_snippet(
    file_diffs: list[FileDiff], *, max_chars: int = 6_000
) -> str:
    """Format a compact, secret-free diff snippet suitable for an LLM commit-message prompt."""
    chunks: list[str] = []
    total = 0
    for fd in file_diffs:
        if _is_secret_file_diff(fd):
            continue
        lines = [f"--- {fd.status}: {fd.path} (+{fd.additions}/-{fd.deletions})"]
        if fd.binary:
            lines.append("[binary file]")
        elif fd.too_large or fd.generated:
            lines.append("[large/generated file omitted]")
        else:
            for hunk in fd.hunks:
                lines.append(hunk.header)
                for dl in hunk.lines:
                    prefix = (
                        "+" if dl.kind == "add" else "-" if dl.kind == "del" else " "
                    )
                    lines.append(f"{prefix}{dl.text}")
        block = "\n".join(lines) + "\n"
        remaining = max_chars - total
        if remaining <= 0:
            break
        if len(block) > remaining:
            chunks.append(block[:remaining])
            break
        chunks.append(block)
        total += len(block)
    return "\n".join(chunks).strip()


def build_draft_context(
    workspace_root: Path,
    session_id: str,
    *,
    agent_paths: set[str] | None = None,
) -> tuple[CommitDraft, str]:
    """Build a deterministic secret-free CommitDraft alongside a safe diff snippet for model drafting."""
    repo_root = git_repo_root(workspace_root)
    if repo_root is None:
        raise GitPrError(f"Workspace '{workspace_root}' is not a git repository.")
    overrides = _read_overrides_for_work(repo_root)
    summary = get_git_status_summary(workspace_root, overrides=overrides)
    if not summary.is_git_repo:
        raise GitPrError(f"Workspace '{workspace_root}' is not a git repository.")

    uncommitted = compute_session_diff(
        workspace_root, session_id, "uncommitted", overrides=overrides
    )
    excluded_secrets = sorted(
        {f.path for f in uncommitted.files if _is_secret_file_diff(f)}
    )
    safe_uncommitted = [f for f in uncommitted.files if not _is_secret_file_diff(f)]

    session_changed = (
        None
        if agent_paths is not None
        else _session_changed_paths(repo_root, session_id, overrides=overrides)
    )
    file_entries: list[DraftFileEntry] = [
        DraftFileEntry(
            path=f.path,
            status=f.status,
            selected=(
                f.path in agent_paths
                if agent_paths is not None
                else (True if session_changed is None else f.path in session_changed)
            ),
        )
        for f in safe_uncommitted
    ]

    if safe_uncommitted:
        selected_paths = {e.path for e in file_entries if e.selected}
        summary_diffs = (
            [f for f in safe_uncommitted if f.path in selected_paths]
            if selected_paths
            else safe_uncommitted
        )
        all_non_secret_paths = [f.path for f in safe_uncommitted]
    else:
        branch_diff = compute_session_diff(
            workspace_root, session_id, "branch", overrides=overrides
        )
        safe_branch = [f for f in branch_diff.files if not _is_secret_file_diff(f)]
        summary_diffs = safe_branch
        all_non_secret_paths = [f.path for f in safe_branch]

    summary_paths = [f.path for f in summary_diffs]
    if not summary_paths:
        subject = "chore: update workspace"
        pr_body = "## Summary\n\n- Workspace changes prepared via Mel Harness.\n"
    elif len(summary_paths) == 1:
        f0 = summary_diffs[0]
        verb = (
            "add"
            if f0.status == "added"
            else "remove"
            if f0.status == "deleted"
            else "update"
        )
        subject = f"chore: {verb} {f0.path}"
        pr_body = (
            "## Summary\n\n"
            f"- {f0.status.capitalize()} `{f0.path}` (+{f0.additions} / -{f0.deletions})\n"
        )
    else:
        preview = ", ".join(Path(p).name for p in summary_paths[:3])
        extra = f" (+{len(summary_paths) - 3} more)" if len(summary_paths) > 3 else ""
        subject = f"chore: update {preview}{extra}"
        bullets = "\n".join(
            f"- {f.status.capitalize()} `{f.path}` (+{f.additions} / -{f.deletions})"
            for f in summary_diffs[:12]
        )
        if len(summary_diffs) > 12:
            bullets += f"\n- ... and {len(summary_diffs) - 12} more files"
        pr_body = f"## Summary\n\n{bullets}\n"

    suggested_branch = summary.branch
    if (
        not suggested_branch
        or suggested_branch == "HEAD"
        or _is_protected_base_branch(suggested_branch, summary.base_branch)
    ):
        suggested_branch = _suggest_branch_name(session_id, summary_paths)

    draft = CommitDraft(
        message=subject,
        pr_title=subject,
        pr_body=pr_body,
        branch=suggested_branch,
        base_branch=summary.base_branch,
        current_branch=summary.branch,
        files=all_non_secret_paths,
        file_entries=file_entries,
        excluded_secrets=excluded_secrets,
        source="heuristic",
    )
    safe_snippet = build_safe_draft_diff_snippet(summary_diffs)
    return draft, safe_snippet


def build_heuristic_commit_draft(
    workspace_root: Path,
    session_id: str,
    *,
    agent_paths: set[str] | None = None,
) -> CommitDraft:
    """Build a deterministic, secret-free commit message and PR title/body from the workspace diff."""
    draft, _ = build_draft_context(workspace_root, session_id, agent_paths=agent_paths)
    return draft


def commit_changes(
    workspace_root: Path,
    message: str,
    *,
    paths: list[str] | None = None,
    branch: str | None = None,
) -> CommitResult:
    """Stage and commit explicitly selected workspace file paths via git argument lists."""
    clean_msg = message.strip()
    if not clean_msg:
        raise GitPrError("Commit message must not be empty.")

    repo_root = git_repo_root(workspace_root)
    if repo_root is None:
        raise GitPrError(f"Workspace '{workspace_root}' is not a git repository.")

    clean_paths = list(dict.fromkeys(p.strip() for p in (paths or []) if p.strip()))
    if not clean_paths:
        raise GitPrError("Select at least one file to commit.")

    # Pre-validate branch name and every file path BEFORE mutating git state.
    target_branch: str | None = None
    if branch is not None and branch.strip():
        target_branch = validate_branch_name(branch.strip())

    for p in clean_paths:
        candidate = _safe_worktree_path(repo_root, p)
        if _is_secret_path(Path(p)) or _is_secret_path(candidate):
            raise GitPrError(
                f"Refusing to commit sensitive file '{p}'. Secret files are blocked."
            )
        if candidate.is_dir():
            raise GitPrError(
                f"Refusing to stage directory '{p}'; specify individual file paths."
            )

    if target_branch is not None:
        cur = _current_branch(repo_root)
        if target_branch != cur:
            exists = _resolve_ref(repo_root, f"refs/heads/{target_branch}") is not None
            checkout_args = (
                ["checkout", target_branch]
                if exists
                else ["checkout", "-b", target_branch]
            )
            proc_co = run_user_git(checkout_args, cwd=repo_root)
            if proc_co.returncode != 0:
                detail = (
                    proc_co.stderr.strip()
                    or proc_co.stdout.strip()
                    or f"exit {proc_co.returncode}"
                )
                raise GitPrError(f"Failed to switch branch '{target_branch}': {detail}")

    proc_add = run_user_git(["add", "--", *clean_paths], cwd=repo_root)
    if proc_add.returncode != 0:
        detail = (
            proc_add.stderr.strip()
            or proc_add.stdout.strip()
            or f"exit {proc_add.returncode}"
        )
        raise GitPrError(f"Failed to stage files: {detail}")

    # Verify changes exist in the selected paths and double-check none are secrets
    staged_proc = _run_git(
        ["--no-optional-locks", "diff", "--cached", "--name-only", "--", *clean_paths],
        cwd=repo_root,
        check=False,
    )
    staged_files = [ln.strip() for ln in staged_proc.stdout.splitlines() if ln.strip()]
    secret_staged = [sp for sp in staged_files if _is_secret_path(Path(sp))]
    if secret_staged:
        run_user_git(
            ["reset", "HEAD", "--", *secret_staged],
            cwd=repo_root,
        )
        raise GitPrError(
            f"Refusing to commit sensitive file(s): {', '.join(secret_staged)}."
        )
    if not staged_files:
        raise GitPrError("No changes to commit in the selected files.")

    # Explicit user click: keep git hooks (pre-commit, commit-msg), signing, and user identity active.
    proc_commit = run_user_git(
        ["commit", "-m", clean_msg, "--", *clean_paths], cwd=repo_root
    )
    if proc_commit.returncode != 0:
        detail = (
            proc_commit.stderr.strip()
            or proc_commit.stdout.strip()
            or f"exit {proc_commit.returncode}"
        )
        raise GitPrError(f"git commit failed: {detail}")

    sha = _run_git(["rev-parse", "HEAD"], cwd=repo_root).stdout.strip()
    active_branch = _current_branch(repo_root)
    return CommitResult(
        commit_sha=sha,
        branch=active_branch,
        message=clean_msg,
        files_committed=staged_files,
    )


def push_branch(
    workspace_root: Path,
    *,
    remote: str = "origin",
    branch: str | None = None,
    allow_base_push: bool = False,
) -> PushResult:
    """Push the validated branch to the validated remote (never --force)."""
    clean_remote = validate_remote_name(remote.strip())
    repo_root = git_repo_root(workspace_root)
    if repo_root is None:
        raise GitPrError(f"Workspace '{workspace_root}' is not a git repository.")

    raw_branch = (
        branch.strip() if branch and branch.strip() else _current_branch(repo_root)
    )
    if not raw_branch or raw_branch == "HEAD":
        raise GitPrError(
            "Cannot push from a detached HEAD; specify a valid branch name."
        )
    target_branch = validate_branch_name(raw_branch)
    base_branch = _strip_remote_prefix(resolve_branch_base(repo_root))
    if not allow_base_push and _is_protected_base_branch(target_branch, base_branch):
        raise ProtectedBranchError(
            f"Refusing to push directly to protected base branch '{target_branch}'. "
            "Switch to a feature branch, or pass allow_base_push=true to override."
        )

    # Explicit user click: keep pre-push hooks, signing, and credential/SSH helpers active.
    proc = run_user_git(
        ["push", "-u", clean_remote, target_branch],
        cwd=repo_root,
    )
    if proc.returncode != 0:
        detail = proc.stderr.strip() or proc.stdout.strip() or f"exit {proc.returncode}"
        raise GitPrError(f"git push failed: {detail}")

    output = (proc.stdout + "\n" + proc.stderr).strip()
    return PushResult(remote=clean_remote, branch=target_branch, output=output)


def create_pull_request(
    workspace_root: Path,
    *,
    title: str,
    body: str = "",
    base: str | None = None,
    head: str | None = None,
    draft: bool = False,
) -> PullRequestResult:
    """Create a GitHub pull request using the ``gh`` CLI via argument lists."""
    clean_title = title.strip().replace("\r", " ").replace("\n", " ")
    if not clean_title or "\x00" in clean_title:
        raise GitPrError("Pull request title must not be empty.")
    if "\x00" in body:
        raise GitPrError("Pull request body contains invalid NUL bytes.")

    repo_root = git_repo_root(workspace_root)
    if repo_root is None:
        raise GitPrError(f"Workspace '{workspace_root}' is not a git repository.")

    if shutil.which("gh") is None:
        raise GitPrError("GitHub CLI 'gh' is not installed or not on PATH.")

    gh_args: list[str] = ["pr", "create", "--title", clean_title, "--body", body]
    clean_base = ""
    if base is not None and base.strip():
        clean_base = validate_branch_name(base.strip())
        gh_args.extend(["--base", clean_base])
    clean_head = ""
    if head is not None and head.strip():
        clean_head = validate_branch_name(head.strip())
        gh_args.extend(["--head", clean_head])
    if draft:
        gh_args.append("--draft")

    proc = subprocess.run(
        ["gh", *gh_args],
        cwd=str(repo_root),
        env=os.environ.copy(),
        capture_output=True,
        text=True,
        timeout=_GH_TIMEOUT_SECONDS,
        shell=False,
        check=False,
    )
    if proc.returncode != 0:
        detail = proc.stderr.strip() or proc.stdout.strip() or f"exit {proc.returncode}"
        raise GitPrError(f"gh pr create failed: {detail}")

    combined = (proc.stdout + "\n" + proc.stderr).strip()
    url = ""
    for line in proc.stdout.splitlines():
        stripped = line.strip()
        if stripped.startswith(("http://", "https://")):
            url = stripped
            break
    if not url and proc.stdout.strip():
        url = proc.stdout.strip().splitlines()[-1].strip()

    return PullRequestResult(
        url=url,
        title=clean_title,
        base=clean_base or _strip_remote_prefix(resolve_branch_base(repo_root)),
        head=clean_head or _current_branch(repo_root),
        output=combined,
    )
