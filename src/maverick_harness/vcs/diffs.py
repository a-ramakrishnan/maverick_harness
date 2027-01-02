"""Structured git diff computation for Mel Harness sessions (turn / uncommitted / branch).

Always invokes ``git`` with argument lists (never a shell) and ``--no-optional-locks``.
Snapshots the current working tree via a temporary ``GIT_INDEX_FILE`` so newly created
untracked (non-ignored) files appear cleanly in unified diffs without touching the
user's real ``.git/index``.

Computes the full file inventory first via ``--name-status -z`` and ``--numstat -z`` so
every changed file always appears with accurate ``+/-`` counts even when individual
large/generated files (e.g. minified bundles or lockfiles) exceed the per-file or
overall hunk budget.
"""

from __future__ import annotations

import re
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

from maverick_harness.tools.files import _is_secret_path
from maverick_harness.vcs.checkpoints import (
    _GIT_TIMEOUT_SECONDS,
    CheckpointError,
    _read_overrides_for_work,
    _resolve_ref,
    _run_git,
    _snapshot_worktree_tree_sha,
    git_repo_root,
    list_checkpoints,
    list_turn_starts,
)
from maverick_harness.vcs.safe_git import (
    FilterOverrides,
    SafeGitConfigError,
    popen_safe_git,
)

DiffScope = Literal["turn", "uncommitted", "branch"]
VALID_DIFF_SCOPES: frozenset[str] = frozenset({"turn", "uncommitted", "branch"})
EMPTY_TREE_SHA = "4b825dc642cb6eb9a060e54bf8d69288fbee4904"

MAX_FILE_DIFF_CHARS = 64_000
MAX_FILE_DIFF_LINES = 2_000
MAX_TOTAL_HUNK_CHARS = 256_000

_DIFF_HEADER_RE = re.compile(
    r'^diff --git ("a/(?:[^"\\]|\\.)*"|a/.*?) ("b/(?:[^"\\]|\\.)*"|b/.*)$'
)
_HUNK_HEADER_RE = re.compile(r"^@@ -(\d+)(?:,\d+)? \+(\d+)(?:,\d+)? @@")
_C_ESCAPES: dict[str, int] = {
    "a": 7,
    "b": 8,
    "t": 9,
    "n": 10,
    "v": 11,
    "f": 12,
    "r": 13,
    '"': 34,
    "\\": 92,
}

_GENERATED_BASENAMES: frozenset[str] = frozenset(
    {
        "package-lock.json",
        "pnpm-lock.yaml",
        "yarn.lock",
        "uv.lock",
        "poetry.lock",
        "cargo.lock",
        "composer.lock",
    }
)


def is_generated_path(rel_path: str) -> bool:
    """Return True for minified bundles, static build assets, source maps, and lockfiles."""
    norm = rel_path.replace("\\", "/").lower()
    base = norm.rsplit("/", 1)[-1]
    if base in _GENERATED_BASENAMES:
        return True
    if base.endswith((".min.js", ".min.css", ".js.map", ".css.map")):
        return True
    return "server/static/assets/" in norm or "/dist/assets/" in norm


@dataclass
class DiffLine:
    kind: Literal["context", "add", "del"]
    old_line: int | None
    new_line: int | None
    text: str


@dataclass
class DiffHunk:
    header: str
    old_start: int
    new_start: int
    lines: list[DiffLine] = field(default_factory=list)


@dataclass
class FileDiff:
    path: str
    old_path: str
    status: Literal["added", "modified", "deleted", "renamed"]
    binary: bool = False
    too_large: bool = False
    generated: bool = False
    secret: bool = False
    additions: int = 0
    deletions: int = 0
    hunks: list[DiffHunk] = field(default_factory=list)


@dataclass
class SessionDiff:
    scope: DiffScope
    is_git_repo: bool
    base_ref: str
    base_object: str = ""
    head_object: str = ""
    repo_root: str = ""
    truncated: bool = False
    files: list[FileDiff] = field(default_factory=list)
    raw_diff: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _strip_git_quotes(raw: str) -> str:
    if not (len(raw) >= 2 and raw[0] == '"' and raw[-1] == '"'):
        return raw
    body, out, i = raw[1:-1], bytearray(), 0
    while i < len(body):
        if body[i] == "\\" and i + 1 < len(body):
            octal = body[i + 1 : i + 4]
            if len(octal) == 3 and all(c in "01234567" for c in octal):
                out.append(int(octal, 8))
                i += 4
                continue
            if body[i + 1] in _C_ESCAPES:
                out.append(_C_ESCAPES[body[i + 1]])
                i += 2
                continue
        out += body[i].encode("utf-8")
        i += 1
    return out.decode("utf-8", errors="replace")


def _extract_diff_header_path(token: str, prefix: str) -> str:
    decoded = _strip_git_quotes(token)
    return decoded.removeprefix(prefix)


def parse_unified_diff(raw_diff: str) -> list[FileDiff]:
    """Parse standard ``git diff --unified=3 --no-color`` output into structured FileDiffs."""
    if not raw_diff.strip():
        return []

    files: list[FileDiff] = []
    current_file: FileDiff | None = None
    current_hunk: DiffHunk | None = None
    old_lineno = 0
    new_lineno = 0

    lines = raw_diff.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    for line in lines:
        line = line.removesuffix("\r")
        if line.startswith("diff --git "):
            m = _DIFF_HEADER_RE.match(line)
            if m:
                old_p = _extract_diff_header_path(m.group(1), "a/")
                new_p = _extract_diff_header_path(m.group(2), "b/")
            else:
                parts = line.split(" ")
                old_p = parts[2][2:] if len(parts) > 2 else ""
                new_p = parts[3][2:] if len(parts) > 3 else old_p
            current_file = FileDiff(
                path=new_p,
                old_path=old_p,
                status="modified",
                generated=is_generated_path(new_p),
            )
            files.append(current_file)
            current_hunk = None
            continue

        if current_file is None:
            continue

        if current_hunk is None:
            if line.startswith("new file mode "):
                current_file.status = "added"
                continue
            if line.startswith("deleted file mode "):
                current_file.status = "deleted"
                continue
            if line.startswith("rename from "):
                current_file.status = "renamed"
                current_file.old_path = _strip_git_quotes(line[len("rename from ") :])
                continue
            if line.startswith("rename to "):
                current_file.status = "renamed"
                current_file.path = _strip_git_quotes(line[len("rename to ") :])
                current_file.generated = is_generated_path(current_file.path)
                continue
            if line.startswith("Binary files ") or line == "GIT binary patch":
                current_file.binary = True
                continue
            if line.startswith(("--- ", "+++ ")):
                continue

        if line.startswith("@@ "):
            hm = _HUNK_HEADER_RE.match(line)
            if hm:
                old_lineno = int(hm.group(1))
                new_lineno = int(hm.group(2))
                current_hunk = DiffHunk(
                    header=line, old_start=old_lineno, new_start=new_lineno
                )
                current_file.hunks.append(current_hunk)
            continue

        if current_hunk is None:
            continue

        if line.startswith("\\ No newline at end of file"):
            continue
        if line.startswith("+"):
            current_hunk.lines.append(
                DiffLine(
                    kind="add",
                    old_line=None,
                    new_line=new_lineno,
                    text=line[1:],
                )
            )
            current_file.additions += 1
            new_lineno += 1
        elif line.startswith("-"):
            current_hunk.lines.append(
                DiffLine(
                    kind="del",
                    old_line=old_lineno,
                    new_line=None,
                    text=line[1:],
                )
            )
            current_file.deletions += 1
            old_lineno += 1
        elif line.startswith(" "):
            current_hunk.lines.append(
                DiffLine(
                    kind="context",
                    old_line=old_lineno,
                    new_line=new_lineno,
                    text=line[1:],
                )
            )
            old_lineno += 1
            new_lineno += 1

    return files


def resolve_branch_base(repo_root: Path) -> str | None:
    """Resolve the default branch base from origin/HEAD, falling back to main or master."""
    sym = _run_git(
        ["--no-optional-locks", "symbolic-ref", "--quiet", "refs/remotes/origin/HEAD"],
        cwd=repo_root,
        check=False,
    )
    if sym.returncode == 0:
        ref = sym.stdout.strip()
        if ref.startswith("refs/remotes/"):
            candidate = ref[len("refs/remotes/") :]
            if _resolve_ref(repo_root, candidate) is not None:
                return candidate
    for fallback in ("main", "master"):
        if _resolve_ref(repo_root, fallback) is not None:
            return fallback
    return None


def _collect_file_inventory(
    repo_root: Path,
    left: str,
    right: str,
    *,
    overrides: FilterOverrides | None = None,
) -> list[FileDiff]:
    """Build the complete FileDiff inventory (every file + accurate +/- counts) via git --name-status & --numstat."""
    if left == right:
        return []

    ns_proc = _run_git(
        [
            "-c",
            "core.quotePath=false",
            "--no-optional-locks",
            "diff",
            "--name-status",
            "-z",
            "--find-renames",
            left,
            right,
        ],
        cwd=repo_root,
        check=False,
        overrides=overrides,
    )
    if ns_proc.returncode != 0 or not ns_proc.stdout:
        return []

    files: list[FileDiff] = []
    by_path: dict[str, FileDiff] = {}

    ns_tokens = ns_proc.stdout.split("\0")
    idx = 0
    while idx < len(ns_tokens):
        code = ns_tokens[idx]
        if not code:
            idx += 1
            continue
        if code.startswith(("R", "C")) and idx + 2 < len(ns_tokens):
            old_p = ns_tokens[idx + 1]
            new_p = ns_tokens[idx + 2]
            idx += 3
            status: Literal["added", "modified", "deleted", "renamed"] = (
                "renamed" if code.startswith("R") else "added"
            )
        elif idx + 1 < len(ns_tokens):
            old_p = ns_tokens[idx + 1]
            new_p = old_p
            idx += 2
            if code == "A":
                status = "added"
            elif code == "D":
                status = "deleted"
            else:
                status = "modified"
        else:
            break

        entry = FileDiff(
            path=new_p,
            old_path=old_p,
            status=status,
            generated=is_generated_path(new_p),
        )
        files.append(entry)
        by_path[new_p] = entry

    num_proc = _run_git(
        [
            "-c",
            "core.quotePath=false",
            "--no-optional-locks",
            "diff",
            "--numstat",
            "-z",
            "--find-renames",
            left,
            right,
        ],
        cwd=repo_root,
        check=False,
        overrides=overrides,
    )
    if num_proc.returncode == 0 and num_proc.stdout:
        num_tokens = num_proc.stdout.split("\0")
        j = 0
        while j < len(num_tokens):
            tok = num_tokens[j]
            if not tok:
                j += 1
                continue
            parts = tok.split("\t", 2)
            if len(parts) < 3:
                j += 1
                continue
            add_s, del_s, path_field = parts[0], parts[1], parts[2]
            if path_field == "" and j + 2 < len(num_tokens):
                # Rename entry in --numstat -z: "add\tdel\t\0old_path\0new_path\0"
                target_path = num_tokens[j + 2]
                j += 3
            else:
                target_path = path_field
                j += 1
            entry = by_path.get(target_path)
            if entry is None:
                continue
            if add_s == "-" or del_s == "-":
                entry.binary = True
            else:
                try:
                    entry.additions = int(add_s)
                    entry.deletions = int(del_s)
                except ValueError:
                    pass

    return files


def _stream_patch_for_paths(
    repo_root: Path,
    left: str,
    right: str,
    targets: list[FileDiff],
    *,
    remaining_budget: int,
    max_file_chars: int = MAX_FILE_DIFF_CHARS,
    max_file_lines: int = MAX_FILE_DIFF_LINES,
    overrides: FilterOverrides | None = None,
) -> tuple[list[str], int, bool]:
    """Stream git diff for a batch of files, capping per-file and total hunk bytes without dropping files."""
    if not targets:
        return [], remaining_budget, False

    by_path: dict[str, FileDiff] = {}
    path_args: list[str] = []
    for f in targets:
        if _is_secret_path(Path(f.path)) or (
            bool(f.old_path) and _is_secret_path(Path(f.old_path))
        ):
            f.secret = True
            continue  # never diff secret files; keep hunks empty and omit from raw_diff
        by_path[f.path] = f
        path_args.append(f.path)
        if f.old_path != f.path:
            path_args.append(f.old_path)

    if not path_args:
        return [], remaining_budget, False

    try:
        proc = popen_safe_git(
            [
                "-c",
                "core.quotePath=false",
                "--no-optional-locks",
                "diff",
                "--unified=3",
                "--no-color",
                "--no-ext-diff",
                "--no-textconv",
                "--find-renames",
                left,
                right,
                "--",
                *path_args,
            ],
            cwd=repo_root,
            overrides=overrides,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
    except SafeGitConfigError as e:
        raise CheckpointError(f"Refusing to run git diff: {e}") from e
    assert proc.stdout is not None

    kept_patches: list[str] = []
    budget_hit = False

    cur_entry: FileDiff | None = None
    cur_lines: list[str] = []
    cur_chars = 0
    cur_overflow = False

    def _flush_current() -> None:
        nonlocal remaining_budget, budget_hit
        if cur_entry is None:
            return
        if cur_overflow:
            cur_entry.too_large = True
            return
        if cur_chars > remaining_budget:
            cur_entry.too_large = True
            budget_hit = True
            return
        patch_text = "".join(cur_lines)
        parsed = parse_unified_diff(patch_text)
        if parsed:
            cur_entry.hunks = parsed[0].hunks
            if parsed[0].binary:
                cur_entry.binary = True
        remaining_budget -= cur_chars
        kept_patches.append(patch_text)

    try:
        for raw in proc.stdout:  # bytes; splits strictly on \n (preserves \r and \x0c)
            line = raw.decode("utf-8", errors="replace")
            if line.startswith("diff --git "):
                _flush_current()
                m = _DIFF_HEADER_RE.match(line.rstrip("\r\n"))
                new_p = _extract_diff_header_path(m.group(2), "b/") if m else ""
                cur_entry = by_path.get(new_p)
                cur_lines = [line]
                cur_chars = len(line)
                cur_overflow = cur_entry is None
                continue

            if cur_entry is None or cur_overflow:
                continue

            if line.startswith("rename to "):
                renamed_p = _strip_git_quotes(line[len("rename to ") :].rstrip("\r\n"))
                if renamed_p in by_path:
                    cur_entry = by_path[renamed_p]

            cur_chars += len(line)
            if cur_chars > max_file_chars or len(cur_lines) >= max_file_lines:
                cur_overflow = True
                cur_lines.clear()
                continue
            cur_lines.append(line)

        _flush_current()
    finally:
        proc.stdout.close()
        if proc.stderr is not None:
            proc.stderr.close()
        try:
            proc.wait(timeout=_GIT_TIMEOUT_SECONDS)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()

    return kept_patches, remaining_budget, budget_hit


def _populate_file_hunks(
    repo_root: Path,
    left: str,
    right: str,
    files: list[FileDiff],
    *,
    max_file_chars: int = MAX_FILE_DIFF_CHARS,
    max_file_lines: int = MAX_FILE_DIFF_LINES,
    max_total_chars: int = MAX_TOTAL_HUNK_CHARS,
    overrides: FilterOverrides | None = None,
) -> tuple[str, bool]:
    """Populate hunks for all eligible files: normal source files first, then generated files."""
    normal_eligible: list[FileDiff] = []
    generated_eligible: list[FileDiff] = []
    any_truncated = False

    for f in files:
        if _is_secret_path(Path(f.path)) or (
            bool(f.old_path) and _is_secret_path(Path(f.old_path))
        ):
            f.secret = True
            continue
        if f.binary:
            continue
        if f.additions + f.deletions > max_file_lines:
            f.too_large = True
            any_truncated = True
            continue
        if f.generated:
            generated_eligible.append(f)
        else:
            normal_eligible.append(f)

    remaining = max_total_chars
    patches: list[str] = []

    for batch in (normal_eligible, generated_eligible):
        # Chunk pathspec arguments so huge file counts never exceed OS argv limits
        for start in range(0, len(batch), 100):
            sub = batch[start : start + 100]
            if remaining <= 0:
                for f in sub:
                    f.too_large = True
                any_truncated = True
                continue
            sub_patches, remaining, hit = _stream_patch_for_paths(
                repo_root,
                left,
                right,
                sub,
                remaining_budget=remaining,
                max_file_chars=max_file_chars,
                max_file_lines=max_file_lines,
                overrides=overrides,
            )
            patches.extend(sub_patches)
            if hit:
                any_truncated = True

    if any(f.too_large for f in files):
        any_truncated = True

    return "".join(patches), any_truncated


def compute_session_diff(
    workspace_root: Path,
    session_id: str,
    scope: DiffScope,
    *,
    turn_active: bool = False,
    max_file_chars: int = MAX_FILE_DIFF_CHARS,
    max_file_lines: int = MAX_FILE_DIFF_LINES,
    max_total_chars: int = MAX_TOTAL_HUNK_CHARS,
    overrides: FilterOverrides | None = None,
) -> SessionDiff:
    """Compute a structured git diff for a session under scope 'turn', 'uncommitted', or 'branch'."""
    if scope not in VALID_DIFF_SCOPES:
        raise ValueError(f"Unsupported diff scope: {scope!r}")

    repo_root = git_repo_root(workspace_root)
    if repo_root is None:
        return SessionDiff(scope=scope, is_git_repo=False, base_ref="")

    eff_overrides = (
        overrides if overrides is not None else _read_overrides_for_work(repo_root)
    )
    head_object = ""

    if scope == "turn":
        cps = list_checkpoints(repo_root, session_id)
        starts = list_turn_starts(repo_root, session_id)
        starts_by_turn = {s.turn: s for s in starts}
        latest_cp = cps[-1] if cps else None
        latest_cp_turn = latest_cp.turn if latest_cp is not None else 0
        latest_start = starts[-1] if starts else None

        if (
            turn_active
            and latest_start is not None
            and latest_start.turn > latest_cp_turn
        ):
            current_tree = _snapshot_worktree_tree_sha(
                repo_root, overrides=eff_overrides
            )
            left = latest_start.tree_sha
            right = current_tree
            base_ref = latest_start.ref
            head_object = ""
        else:
            if latest_cp is None or latest_cp.turn == 0:
                return SessionDiff(
                    scope=scope,
                    is_git_repo=True,
                    base_ref="",
                    base_object="",
                    head_object="",
                    repo_root=str(repo_root),
                )
            start_cp = starts_by_turn.get(latest_cp.turn)
            if start_cp is not None:
                left = start_cp.tree_sha
                right = latest_cp.tree_sha
                base_ref = start_cp.ref
                head_object = latest_cp.tree_sha
            else:
                # Legacy turns without a start copy keep the previous checkpoint comparison.
                current_tree = _snapshot_worktree_tree_sha(
                    repo_root, overrides=eff_overrides
                )
                if current_tree != latest_cp.tree_sha:
                    left = latest_cp.tree_sha
                    right = current_tree
                    base_ref = f"checkpoint:{latest_cp.turn}"
                    head_object = ""
                elif len(cps) >= 2:
                    prev = cps[-2]
                    left = prev.tree_sha
                    right = latest_cp.tree_sha
                    base_ref = f"checkpoint:{prev.turn}"
                    head_object = latest_cp.tree_sha
                else:
                    return SessionDiff(
                        scope=scope,
                        is_git_repo=True,
                        base_ref=f"checkpoint:{latest_cp.turn}",
                        base_object=latest_cp.tree_sha,
                        head_object=latest_cp.tree_sha,
                        repo_root=str(repo_root),
                    )
    elif scope == "uncommitted":
        current_tree = _snapshot_worktree_tree_sha(repo_root, overrides=eff_overrides)
        head_sha = _resolve_ref(repo_root, "HEAD")
        if head_sha is not None:
            left = head_sha
            base_ref = "HEAD"
        else:
            left = EMPTY_TREE_SHA
            base_ref = "(empty)"
        right = current_tree
    else:  # scope == "branch"
        current_tree = _snapshot_worktree_tree_sha(repo_root, overrides=eff_overrides)
        head_sha = _resolve_ref(repo_root, "HEAD")
        branch_base = resolve_branch_base(repo_root)
        if branch_base is not None and head_sha is not None:
            mb = _run_git(
                ["--no-optional-locks", "merge-base", branch_base, head_sha],
                cwd=repo_root,
                check=False,
                overrides=eff_overrides,
            )
            left = (
                mb.stdout.strip()
                if mb.returncode == 0 and mb.stdout.strip()
                else branch_base
            )
            base_ref = branch_base
        elif head_sha is not None:
            left = head_sha
            base_ref = "HEAD"
        else:
            left = EMPTY_TREE_SHA
            base_ref = "(empty)"
        right = current_tree

    files = _collect_file_inventory(repo_root, left, right, overrides=eff_overrides)
    raw_diff, truncated = _populate_file_hunks(
        repo_root,
        left,
        right,
        files,
        max_file_chars=max_file_chars,
        max_file_lines=max_file_lines,
        max_total_chars=max_total_chars,
        overrides=eff_overrides,
    )
    return SessionDiff(
        scope=scope,
        is_git_repo=True,
        base_ref=base_ref,
        base_object=left,
        head_object=head_object,
        repo_root=str(repo_root),
        truncated=truncated,
        files=files,
        raw_diff=raw_diff,
    )
