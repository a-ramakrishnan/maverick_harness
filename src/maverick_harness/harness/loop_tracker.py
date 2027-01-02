"""Standalone repeat-call tracker and cheap workspace-change detector (M4).

Zero dependencies on the rest of Mel so it can be unit-tested in isolation and
reused by both the main agent loop and delegated subagents.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from maverick_harness.vcs.safe_git import SafeGitConfigError, run_safe_git

# Fixed loop-detection thresholds (single source of truth; M8 can expose them later).
REPEAT_NOTE_THRESHOLD = 3
REPEAT_STOP_THRESHOLD = 4
FAILED_EDIT_NOTE_THRESHOLD = 3
FAILED_EDIT_STOP_THRESHOLD = 5

MUTATING_FILE_TOOLS: frozenset[str] = frozenset({"write_file", "edit_file"})

_ERROR_PREFIXES: tuple[str, ...] = (
    "Error:",
    "Permission denied",
    "Denied:",
    "Blocked:",
    "Command timed out",
    "Command blocked",
)
_EXIT_CODE_RE = re.compile(r"(?m)^exit_code:\s*(-?\d+)\b")

_SNAPSHOT_SKIP_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "node_modules",
        "__pycache__",
        ".pytest_cache",
        ".ruff_cache",
    }
)
_SNAPSHOT_MAX_ENTRIES = 5_000
_GIT_SNAPSHOT_TIMEOUT_SECONDS = 2

_SHELL_WRITE_OPERATORS: tuple[str, ...] = (">", ">>", "1>", "2>", "&>", "| tee", "|tee")
_READONLY_FIRST_WORDS: frozenset[str] = frozenset(
    {
        "ls",
        "ll",
        "la",
        "pwd",
        "cat",
        "head",
        "tail",
        "less",
        "more",
        "wc",
        "grep",
        "egrep",
        "fgrep",
        "rg",
        "find",
        "fd",
        "tree",
        "stat",
        "file",
        "which",
        "whereis",
        "type",
        "echo",
        "printf",
        "env",
        "printenv",
        "uname",
        "whoami",
        "id",
        "date",
        "diff",
        "cmp",
        "md5",
        "md5sum",
        "shasum",
        "sha256sum",
        "pytest",
        "ruff",
        "mypy",
        "pyright",
        "flake8",
        "pylint",
        "eslint",
        "tsc",
        "vitest",
        "jest",
    }
)
_READONLY_GIT_SUBCOMMANDS: frozenset[str] = frozenset(
    {"status", "diff", "log", "show", "branch", "tag", "rev-parse", "ls-files", "blame"}
)

RepeatAction = Literal["none", "note", "stop"]
RepeatReason = Literal["identical_call", "consecutive_sleep", "failed_edits"]


@dataclass(frozen=True)
class RepeatDecision:
    """Outcome of recording one tool call or failed edit in RepeatTracker."""

    action: RepeatAction
    tool_name: str
    args_json: str
    count: int
    note: str = ""
    reason: RepeatReason = "identical_call"
    target_path: str = ""


def _extract_edit_path(args: str | dict[str, Any] | None) -> str | None:
    """Extract and normalize the target ``path`` from ``edit_file`` / ``write_file`` args."""
    if args is None:
        return None
    parsed: Any = args
    if isinstance(args, str):
        raw = args.strip()
        if not raw:
            return None
        try:
            parsed = json.loads(raw)
        except ValueError:
            return None
    if not isinstance(parsed, dict):
        return None
    raw_path = parsed.get("path")
    if not isinstance(raw_path, str):
        return None
    cleaned = raw_path.strip()
    if not cleaned:
        return None
    return os.path.normpath(cleaned.replace("\\", "/"))


def canonicalize_tool_args(args: str | dict[str, Any] | None) -> str:
    """Normalize tool arguments so key ordering and whitespace do not hide repeats."""
    if args is None:
        return "{}"
    if isinstance(args, dict):
        try:
            return json.dumps(
                args, sort_keys=True, separators=(",", ":"), ensure_ascii=False
            )
        except TypeError:
            return str(args)
    raw = str(args).strip()
    if not raw:
        return "{}"
    try:
        parsed = json.loads(raw)
    except ValueError:
        return raw
    if isinstance(parsed, (dict, list)):
        return json.dumps(
            parsed, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        )
    return raw


_PERMISSION_DENIAL_PREFIXES: tuple[str, ...] = (
    "Permission denied",
    "Denied:",
)


def is_permission_denial_result(content: str) -> bool:
    """Return True when a tool result indicates a permission denial/rejection (F151)."""
    return content.lstrip().startswith(_PERMISSION_DENIAL_PREFIXES)


def is_tool_error_result(content: str) -> bool:
    """Return True when a tool result string indicates a failure or non-zero shell exit."""
    stripped = content.lstrip()
    if stripped.startswith(_ERROR_PREFIXES):
        return True
    match = _EXIT_CODE_RE.match(stripped)
    if match is not None:
        try:
            return int(match.group(1)) != 0
        except ValueError:
            return False
    return False


def is_readonly_shell_command(command: str) -> bool:
    """Best-effort fallback classifier used only when workspace snapshots are unavailable."""
    cmd = command.strip()
    if not cmd:
        return True
    if any(op in cmd for op in _SHELL_WRITE_OPERATORS):
        return False
    # Split simple chained commands (`&&`, `;`, `|`) and require every segment to look read-only.
    segments = [seg.strip() for seg in re.split(r"&&|\|\||;|\|", cmd) if seg.strip()]
    if not segments:
        return True
    for seg in segments:
        try:
            tokens = shlex.split(seg)
        except ValueError:
            return False
        if not tokens:
            continue
        # Skip leading VAR=val assignments
        idx = 0
        while (
            idx < len(tokens) and "=" in tokens[idx] and not tokens[idx].startswith("-")
        ):
            idx += 1
        if idx >= len(tokens):
            continue
        prog = Path(tokens[idx]).name.lower()
        rest = tokens[idx + 1 :]
        if prog in {"uv", "npx", "pnpm", "yarn", "npm"}:
            # Handle `uv run [--flags] <cmd> ...`, `npx [--flags] <cmd> ...`, `npm test`
            if prog == "uv" and rest and rest[0] == "run":
                sub_idx = 1
                while sub_idx < len(rest) and rest[sub_idx].startswith("-"):
                    sub_idx += 1
                if sub_idx >= len(rest):
                    return False
                prog = Path(rest[sub_idx]).name.lower()
                rest = rest[sub_idx + 1 :]
            elif prog == "npx" and rest:
                sub_idx = 0
                while sub_idx < len(rest) and rest[sub_idx].startswith("-"):
                    sub_idx += 1
                if sub_idx >= len(rest):
                    return False
                prog = Path(rest[sub_idx]).name.lower()
                rest = rest[sub_idx + 1 :]
            elif (
                prog in {"npm", "pnpm", "yarn"} and rest and rest[0] in {"test", "run"}
            ):
                if rest[0] == "test":
                    continue
                if len(rest) >= 2 and rest[1] in {"test", "lint", "typecheck"}:
                    continue
                return False
            else:
                return False
        if prog == "git":
            sub = next((t for t in rest if not t.startswith("-")), "")
            if sub not in _READONLY_GIT_SUBCOMMANDS:
                return False
            continue
        if prog == "ruff" and any(flag in rest for flag in ("--fix", "format")):
            return False
        if prog == "sed" and any(t == "-i" or t.startswith("-i") for t in rest):
            return False
        if prog in _READONLY_FIRST_WORDS:
            continue
        return False
    return True


def _stat_digest_for_paths(root: Path, rel_paths: list[str]) -> str:
    hasher = hashlib.sha256()
    for rel in sorted(set(rel_paths)):
        target = root / rel
        try:
            st = target.lstat()
            hasher.update(
                f"{rel}\0{st.st_mtime_ns}\0{st.st_size}\n".encode(
                    "utf-8", errors="surrogateescape"
                )
            )
        except OSError:
            hasher.update(f"{rel}\0missing\n".encode("utf-8", errors="surrogateescape"))
    return hasher.hexdigest()


def workspace_snapshot(workspace_root: Path | None) -> str | None:
    """Return a cheap digest of workspace state (git status + mtimes, or directory walk), or None."""
    if workspace_root is None:
        return None
    try:
        root = workspace_root.resolve()
    except OSError:
        return None
    if not root.is_dir():
        return None

    # Fast path for git repos: git status --porcelain + mtimes of dirty/untracked files.
    if (root / ".git").exists():
        try:
            proc = run_safe_git(
                [
                    "--no-optional-locks",
                    "status",
                    "--porcelain=v1",
                    "--untracked-files=all",
                ],
                cwd=root,
                timeout=_GIT_SNAPSHOT_TIMEOUT_SECONDS,
                text=True,
                check=False,
            )
            if proc.returncode == 0:
                porcelain = proc.stdout
                rel_paths: list[str] = []
                for line in porcelain.splitlines():
                    if len(line) < 4:
                        continue
                    path_part = line[3:]
                    if " -> " in path_part:
                        path_part = path_part.split(" -> ", 1)[1]
                    rel_paths.append(path_part.strip('"'))
                hasher = hashlib.sha256()
                hasher.update(porcelain.encode("utf-8", errors="surrogateescape"))
                hasher.update(b"\n--stats--\n")
                hasher.update(_stat_digest_for_paths(root, rel_paths).encode("ascii"))
                return hasher.hexdigest()
        except (OSError, subprocess.TimeoutExpired, SafeGitConfigError):
            pass

    # Fallback for non-git workspaces (e.g., isolated eval copies): bounded stat walk.
    hasher = hashlib.sha256()
    seen = 0
    try:
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = sorted(d for d in dirnames if d not in _SNAPSHOT_SKIP_DIRS)
            rel_dir = Path(dirpath).relative_to(root)
            for fname in sorted(filenames):
                seen += 1
                if seen > _SNAPSHOT_MAX_ENTRIES:
                    return None
                rel = (rel_dir / fname).as_posix() if str(rel_dir) != "." else fname
                full = Path(dirpath) / fname
                try:
                    st = full.lstat()
                    hasher.update(
                        f"{rel}\0{st.st_mtime_ns}\0{st.st_size}\n".encode(
                            "utf-8", errors="surrogateescape"
                        )
                    )
                except OSError:
                    continue
        return hasher.hexdigest()
    except OSError:
        return None


class RepeatTracker:
    """Tracks identical (tool, args) calls and consecutive failed edits per file within one turn."""

    def __init__(
        self,
        *,
        note_threshold: int = REPEAT_NOTE_THRESHOLD,
        stop_threshold: int = REPEAT_STOP_THRESHOLD,
        failed_edit_note_threshold: int = FAILED_EDIT_NOTE_THRESHOLD,
        failed_edit_stop_threshold: int = FAILED_EDIT_STOP_THRESHOLD,
    ) -> None:
        if note_threshold < 2 or stop_threshold <= note_threshold:
            raise ValueError(
                "Thresholds must satisfy 2 <= note_threshold < stop_threshold."
            )
        if (
            failed_edit_note_threshold < 2
            or failed_edit_stop_threshold <= failed_edit_note_threshold
        ):
            raise ValueError(
                "Failed-edit thresholds must satisfy "
                "2 <= failed_edit_note_threshold < failed_edit_stop_threshold."
            )
        self.note_threshold = note_threshold
        self.stop_threshold = stop_threshold
        self.failed_edit_note_threshold = failed_edit_note_threshold
        self.failed_edit_stop_threshold = failed_edit_stop_threshold
        self._counts: dict[tuple[str, str], int] = {}
        self._failed_edit_counts: dict[str, int] = {}
        self._last_tool_name: str | None = None
        self._consecutive_sleeps: int = 0
        self._last_result_decision: RepeatDecision | None = None

    @property
    def last_result_decision(self) -> RepeatDecision | None:
        """Most recent decision produced by ``record_tool_result`` (e.g. F150 failed edits)."""
        return self._last_result_decision

    def reset(self) -> None:
        """Clear all per-call and per-file counts (called on new user turn or steer)."""
        self._counts.clear()
        self._failed_edit_counts.clear()
        self._consecutive_sleeps = 0
        self._last_tool_name = None
        self._last_result_decision = None

    def count_for(self, tool_name: str, args: str | dict[str, Any] | None) -> int:
        """Return the current repeat count for a specific (tool_name, args) pair."""
        return self._counts.get((tool_name, canonicalize_tool_args(args)), 0)

    def failed_edit_count_for(self, path: str) -> int:
        """Return the current consecutive failed ``edit_file`` count for ``path`` (F150)."""
        norm = _extract_edit_path({"path": path})
        return self._failed_edit_counts.get(norm, 0) if norm is not None else 0

    def record_call(
        self, tool_name: str, args: str | dict[str, Any] | None
    ) -> RepeatDecision:
        """Record one tool call and return whether to do nothing, add a note, or stop.

        Polling patterns like ``sleep → check → sleep → check`` are exempt from
        stuck-loop stops (even if the check returns identical output), while
        several consecutive ``sleep`` calls with nothing between them still count.
        """
        canonical = canonicalize_tool_args(args)
        if tool_name == "sleep":
            if self._last_tool_name == "sleep":
                self._consecutive_sleeps += 1
            else:
                # A real check happened before this sleep: reset check repeat counts
                # so polling loops don't trip loop detection.
                if self._last_tool_name is not None:
                    self._counts.clear()
                self._consecutive_sleeps = 1
            self._last_tool_name = "sleep"
            count = self._consecutive_sleeps
            if count >= self.stop_threshold:
                return RepeatDecision(
                    action="stop",
                    tool_name=tool_name,
                    args_json=canonical,
                    count=count,
                    reason="consecutive_sleep",
                )
            if count == self.note_threshold:
                note = (
                    f"\n\n[Mel note: you've called sleep {count} times in a row "
                    "without checking anything in between; inspect the status or stop waiting.]"
                )
                return RepeatDecision(
                    action="note",
                    tool_name=tool_name,
                    args_json=canonical,
                    count=count,
                    note=note,
                    reason="consecutive_sleep",
                )
            return RepeatDecision(
                action="none",
                tool_name=tool_name,
                args_json=canonical,
                count=count,
            )

        self._consecutive_sleeps = 0
        self._last_tool_name = tool_name
        sig = (tool_name, canonical)
        count = self._counts.get(sig, 0) + 1
        self._counts[sig] = count

        if count >= self.stop_threshold:
            return RepeatDecision(
                action="stop",
                tool_name=tool_name,
                args_json=canonical,
                count=count,
            )
        if count == self.note_threshold:
            note = (
                f"\n\n[Mel note: you've made this exact call {count} times "
                f"({tool_name}); use the earlier result or try a different approach.]"
            )
            return RepeatDecision(
                action="note",
                tool_name=tool_name,
                args_json=canonical,
                count=count,
                note=note,
            )
        return RepeatDecision(
            action="none",
            tool_name=tool_name,
            args_json=canonical,
            count=count,
        )

    def _reset_others(self, keep_sig: tuple[str, str] | None) -> None:
        if keep_sig is None:
            self._counts.clear()
            return
        kept = self._counts.get(keep_sig)
        self._counts.clear()
        if kept is not None:
            self._counts[keep_sig] = kept

    def record_tool_result(
        self,
        tool_name: str,
        *,
        succeeded: bool,
        workspace_changed: bool | None = None,
        command: str | None = None,
        args: str | dict[str, Any] | None = None,
        permission_denied: bool = False,
    ) -> bool:
        """Update repeat & per-file failed-edit counters from a tool's outcome.

        - Resets identical-call repeat counts when a tool call successfully
          modifies the workspace (keeping the mutating call's own signature so
          repeating the exact same write/command 4 times is still caught).
        - Tracks consecutive failed ``edit_file`` calls per file (F150), even
          when ``old_text``/``new_text`` differ:
          * After 3 in a row on the same file -> ``last_result_decision.action == "note"``
            suggesting a smaller edit or rewriting the file.
          * After 5 in a row on the same file -> ``last_result_decision.action == "stop"``.
          * A successful edit (or write) to that file resets its count; reading
            files does not reset it, and failures on different files are tracked
            independently.
          * Permission denials/rejections (``permission_denied=True``) are not
            counted as failed edits (F151).

        Returns True when identical-call counts were reset, False otherwise.
        """
        canonical = canonicalize_tool_args(args)
        edit_path = (
            _extract_edit_path(args) if tool_name in MUTATING_FILE_TOOLS else None
        )
        self._last_result_decision = RepeatDecision(
            action="none",
            tool_name=tool_name,
            args_json=canonical,
            count=0,
            reason="failed_edits",
            target_path=edit_path or "",
        )

        if not succeeded:
            if (
                tool_name == "edit_file"
                and edit_path is not None
                and not permission_denied
            ):
                count = self._failed_edit_counts.get(edit_path, 0) + 1
                self._failed_edit_counts[edit_path] = count
                if count >= self.failed_edit_stop_threshold:
                    self._last_result_decision = RepeatDecision(
                        action="stop",
                        tool_name=tool_name,
                        args_json=canonical,
                        count=count,
                        reason="failed_edits",
                        target_path=edit_path,
                    )
                elif count == self.failed_edit_note_threshold:
                    note = (
                        f"\n\n[Mel note: edit_file has failed {count} times in a row "
                        f"on '{edit_path}'. Inspect the exact lines with read_file and "
                        "make a small, targeted edit, or rewrite the file with write_file.]"
                    )
                    self._last_result_decision = RepeatDecision(
                        action="note",
                        tool_name=tool_name,
                        args_json=canonical,
                        count=count,
                        note=note,
                        reason="failed_edits",
                        target_path=edit_path,
                    )
                else:
                    self._last_result_decision = RepeatDecision(
                        action="none",
                        tool_name=tool_name,
                        args_json=canonical,
                        count=count,
                        reason="failed_edits",
                        target_path=edit_path,
                    )
            return False

        keep_sig = (tool_name, canonical) if args is not None else None
        if tool_name in MUTATING_FILE_TOOLS:
            if edit_path is not None:
                self._failed_edit_counts.pop(edit_path, None)
            self._reset_others(keep_sig)
            return True
        if tool_name == "run_bash":
            if workspace_changed is True:
                self._reset_others(keep_sig)
                return True
            if workspace_changed is False:
                return False
            # Snapshot unavailable: treat non-read-only successful shell commands as a change.
            if command is not None and not is_readonly_shell_command(command):
                self._reset_others(keep_sig)
                return True
            return False
        return False
