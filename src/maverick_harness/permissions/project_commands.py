"""Per-project allowed shell commands store and eligibility rules (M49 PR 1).

Stores user-approved exact shell commands exclusively in ``~/.maverick/allowed_commands.json``
(never inside a project repository) with ``0700`` directory and ``0600`` file permissions
and ``fcntl.flock`` locking so concurrent chats safely update the list without losing entries.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shlex
import stat
import uuid
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

try:
    import fcntl as _fcntl
except ImportError:  # pragma: no cover - Windows
    _fcntl = None

logger = logging.getLogger(__name__)

SandboxKind = Literal["local", "docker"]

_SHELL_SEG_SPLIT_RE = re.compile(r"(?:&&|\|\||[;\n|])")
_ENV_ASSIGN_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=.*$")
_TRANSPARENT_WRAPPERS: frozenset[str] = frozenset(
    {"env", "command", "nohup", "time", "nice"}
)
_WRAPPERS_WITH_ARG: dict[str, frozenset[str]] = {
    "env": frozenset({"-u", "--unset", "-C", "--chdir", "-S", "--split-string"}),
    "nice": frozenset({"-n"}),
}

# Commands that delete, stop other processes, escalate privileges, or alter permissions.
_INELIGIBLE_BINARIES: dict[str, str] = {
    "rm": "deletes files",
    "rmdir": "deletes directories",
    "unlink": "deletes files",
    "shred": "deletes files",
    "truncate": "truncates files",
    "kill": "stops other programs",
    "killall": "stops other programs",
    "pkill": "stops other programs",
    "shutdown": "shuts down the system",
    "reboot": "reboots the system",
    "halt": "halts the system",
    "poweroff": "powers off the system",
    "sudo": "uses sudo",
    "su": "switches user privileges",
    "doas": "escalates privileges",
    "chmod": "changes file permissions",
    "chown": "changes file ownership",
    "eval": "evaluates arbitrary shell code",
    "exec": "replaces the shell process",
    "mkfs": "formats filesystems",
    "dd": "writes raw device/file blocks",
}

_DOWNLOAD_PROGS: frozenset[str] = frozenset({"curl", "wget"})
_SCRIPT_INTERPRETERS: frozenset[str] = frozenset(
    {
        "sh",
        "bash",
        "zsh",
        "dash",
        "ksh",
        "ash",
        "python",
        "python3",
        "node",
        "nodejs",
        "perl",
        "ruby",
        "php",
    }
)
_PROCESS_SUB_DOWNLOAD_RE = re.compile(
    r"<\(\s*(?:curl|wget)\b|\$\(\s*(?:curl|wget)\b|`\s*(?:curl|wget)\b",
    re.IGNORECASE,
)


def default_allowed_commands_path() -> Path:
    """Return the user-private allowed commands file (~/.maverick/allowed_commands.json)."""
    return Path.home() / ".maverick" / "allowed_commands.json"


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def resolve_project_root(workspace_root: Path) -> Path:
    """Return the canonical project root, collapsing git worktrees to their main repo root."""
    resolved = workspace_root.expanduser().resolve()
    git_entry = resolved / ".git"
    if git_entry.is_file():
        try:
            text = git_entry.read_text(encoding="utf-8", errors="ignore").strip()
            if text.lower().startswith("gitdir:"):
                raw_gitdir = text.split(":", 1)[1].strip()
                gitdir = Path(raw_gitdir)
                if not gitdir.is_absolute():
                    gitdir = (resolved / gitdir).resolve()
                else:
                    gitdir = gitdir.resolve()
                # Linked worktree gitdirs live at <main_repo>/.git/worktrees/<name>
                commondir_file = gitdir / "commondir"
                if commondir_file.is_file():
                    raw_common = commondir_file.read_text(
                        encoding="utf-8", errors="ignore"
                    ).strip()
                    common_git = Path(raw_common)
                    if not common_git.is_absolute():
                        common_git = (gitdir / common_git).resolve()
                    else:
                        common_git = common_git.resolve()
                    if common_git.name == ".git" and common_git.parent.is_dir():
                        return common_git.parent.resolve()
                if (
                    gitdir.parent.name == "worktrees"
                    and gitdir.parent.parent.name == ".git"
                ):
                    main_root = gitdir.parent.parent.parent.resolve()
                    if main_root.is_dir():
                        return main_root
        except OSError:
            pass
    return resolved


def normalize_cwd_rel(workspace_root: Path, workdir: str = ".") -> str | None:
    """Resolve ``workdir`` relative to ``workspace_root`` as a POSIX relpath, or None if outside."""
    ws = workspace_root.expanduser().resolve()
    raw = (workdir or ".").strip() or "."
    candidate = Path(raw).expanduser()
    if not candidate.is_absolute():
        candidate = ws / candidate
    try:
        resolved = candidate.resolve()
    except OSError:
        return None
    try:
        rel = resolved.relative_to(ws)
    except ValueError:
        return None
    posix = rel.as_posix()
    return "." if posix in {"", "."} else posix


def _extract_command_and_args(segment: str) -> tuple[str, list[str]] | None:
    """Return ``(basename, args)`` for a single shell segment, skipping leading env/wrappers."""
    try:
        tokens = shlex.split(segment)
    except ValueError:
        tokens = segment.split()
    if not tokens:
        return None
    idx = 0
    while idx < len(tokens):
        tok = tokens[idx]
        if _ENV_ASSIGN_RE.match(tok):
            idx += 1
            continue
        base = tok.rsplit("/", 1)[-1]
        if base in _TRANSPARENT_WRAPPERS:
            idx += 1
            val_flags = _WRAPPERS_WITH_ARG.get(base, frozenset())
            while idx < len(tokens) and tokens[idx].startswith("-"):
                flag = tokens[idx]
                idx += 1
                if flag in val_flags and idx < len(tokens):
                    idx += 1
            continue
        return base, tokens[idx + 1 :]
    return None


def _check_segment_eligibility(prog: str, args: list[str]) -> str | None:
    """Return a human-readable refusal reason if ``(prog, args)`` is not eligible."""
    low = prog.lower()
    if low in _INELIGIBLE_BINARIES:
        return f"not offered for '{prog}' ({_INELIGIBLE_BINARIES[low]})"
    if low.startswith("mkfs."):
        return f"not offered for '{prog}' (formats filesystems)"

    # Destructive find flags (`find ... -delete` or `-exec rm ...`)
    if low == "find":
        for i, tok in enumerate(args):
            if tok == "-delete":
                return "not offered for 'find -delete' (deletes files)"
            if tok in {"-exec", "-execdir", "-ok", "-okdir"} and i + 1 < len(args):
                exec_prog = args[i + 1].rsplit("/", 1)[-1].lower()
                if exec_prog in _INELIGIBLE_BINARIES:
                    return f"not offered for 'find {tok} {exec_prog}'"

    # xargs invoking an ineligible target command (`xargs rm`, `xargs kill`, etc.)
    if low == "xargs":
        i = 0
        xargs_val_flags = {"-n", "-I", "-L", "-P", "-d", "-E", "-s", "-a", "-R"}
        while i < len(args):
            tok = args[i]
            if tok == "--":
                i += 1
                break
            if tok in xargs_val_flags:
                i += 2
                continue
            if tok.startswith("-"):
                i += 1
                continue
            target_prog = tok.rsplit("/", 1)[-1]
            return _check_segment_eligibility(target_prog, args[i + 1 :])
        return None

    # Git destructive / publishing subcommands
    if low == "git":
        sub = ""
        sub_idx = -1
        i = 0
        while i < len(args):
            tok = args[i]
            if tok in {"-C", "-c", "--git-dir", "--work-tree", "--namespace"}:
                i += 2
                continue
            if tok.startswith("-"):
                i += 1
                continue
            sub = tok.lower()
            sub_idx = i
            break
        sub_args = args[sub_idx + 1 :] if sub_idx >= 0 else []
        if sub == "push":
            return "not offered for 'git push' (publishes changes)"
        if sub == "clean":
            return "not offered for 'git clean' (deletes untracked files)"
        if sub == "reset" and any(a == "--hard" for a in sub_args):
            return "not offered for 'git reset --hard' (discards changes)"
        if sub == "checkout" and "--" in sub_args:
            return "not offered for 'git checkout --' (discards changes)"
        if sub == "branch" and any(a in {"-D", "-d", "--delete"} for a in sub_args):
            return "not offered for 'git branch -D' (deletes branches)"
        if sub == "tag" and any(a in {"-d", "--delete"} for a in sub_args):
            return "not offered for 'git tag -d' (deletes tags)"

    # Publishing commands across ecosystems
    if low in {"npm", "pnpm", "yarn", "uv", "cargo"}:
        first_sub = next((a.lower() for a in args if not a.startswith("-")), "")
        if first_sub == "publish":
            return f"not offered for '{prog} publish' (publishes package)"
    if low == "twine":
        first_sub = next((a.lower() for a in args if not a.startswith("-")), "")
        if first_sub == "upload":
            return "not offered for 'twine upload' (publishes package)"
    if low == "gem":
        first_sub = next((a.lower() for a in args if not a.startswith("-")), "")
        if first_sub == "push":
            return "not offered for 'gem push' (publishes package)"
    if low == "docker":
        first_sub = next((a.lower() for a in args if not a.startswith("-")), "")
        if first_sub in {"push", "rm", "rmi", "kill"}:
            return f"not offered for 'docker {first_sub}'"
    if low == "gh":
        subs = [a.lower() for a in args if not a.startswith("-")]
        if subs and subs[0] == "release":
            return "not offered for 'gh release' (publishes release)"
        if len(subs) >= 2 and subs[0] == "pr" and subs[1] == "merge":
            return "not offered for 'gh pr merge' (merges pull request)"
    if low == "launchctl":
        first_sub = next((a.lower() for a in args if not a.startswith("-")), "")
        if first_sub in {"unload", "bootout", "remove", "kill"}:
            return f"not offered for 'launchctl {first_sub}' (stops services)"

    # Shell -c inner command inspection (`sh -c "rm -rf foo"`)
    if low in {"sh", "bash", "zsh", "dash", "ksh", "ash"}:
        for i, tok in enumerate(args):
            if tok == "-c" and i + 1 < len(args):
                inner_ok, inner_reason = is_always_allow_eligible(args[i + 1])
                if not inner_ok:
                    return inner_reason
    return None


def is_always_allow_eligible(command: str) -> tuple[bool, str | None]:
    """Return ``(eligible, reason_if_not)`` for 'Always allow this command in this project'.

    Refuses commands that delete files, publish/push, stop other programs, use sudo,
    or download and execute remote code.
    """
    text = (command or "").strip()
    if not text:
        return False, "empty command"
    if _PROCESS_SUB_DOWNLOAD_RE.search(text):
        return False, "not offered for commands that download and run code"

    # Check pipe chains for download-and-execute (e.g. `curl ... | sh` or `wget ... | python`)
    for clause in re.split(r"(?:&&|\|\||[;\n])", text):
        pipe_parts = [p.strip() for p in clause.split("|") if p.strip()]
        saw_download = False
        for part in pipe_parts:
            parsed = _extract_command_and_args(part)
            if parsed is None:
                continue
            prog, args = parsed
            low = prog.lower()
            if saw_download and low in _SCRIPT_INTERPRETERS:
                return False, "not offered for commands that download and run code"
            if low in _DOWNLOAD_PROGS:
                saw_download = True
            reason = _check_segment_eligibility(prog, args)
            if reason is not None:
                return False, reason

    return True, None


@dataclass(frozen=True)
class AllowedCommandEntry:
    """One persisted 'Always allow this command in this project' entry."""

    id: str
    project_root: str
    command: str
    cwd_rel: str
    sandbox_type: SandboxKind
    created_at: str
    session_id: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "project_root": self.project_root,
            "command": self.command,
            "cwd_rel": self.cwd_rel,
            "sandbox_type": self.sandbox_type,
            "created_at": self.created_at,
            "session_id": self.session_id,
        }

    @classmethod
    def from_dict(cls, raw: Any) -> AllowedCommandEntry | None:
        if not isinstance(raw, dict):
            return None
        entry_id = raw.get("id")
        project_root = raw.get("project_root")
        command = raw.get("command")
        cwd_rel = raw.get("cwd_rel")
        sandbox_type = raw.get("sandbox_type")
        created_at = raw.get("created_at")
        session_id = raw.get("session_id", "")
        if (
            not isinstance(entry_id, str)
            or not entry_id.strip()
            or not isinstance(project_root, str)
            or not project_root.strip()
            or not isinstance(command, str)
            or not command.strip()
            or not isinstance(cwd_rel, str)
            or not cwd_rel.strip()
            or sandbox_type not in {"local", "docker"}
            or not isinstance(created_at, str)
        ):
            return None
        return cls(
            id=entry_id,
            project_root=project_root,
            command=command,
            cwd_rel=cwd_rel,
            sandbox_type=sandbox_type,
            created_at=created_at,
            session_id=str(session_id) if isinstance(session_id, str) else "",
        )


def _ensure_private_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    if os.name == "posix":
        with suppress(OSError):
            os.chmod(path, stat.S_IRWXU)


class ProjectCommandStore:
    """Concurrency-safe store for per-project allowed shell commands in ``~/.maverick``."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = (path or default_allowed_commands_path()).expanduser().resolve()

    @property
    def lock_path(self) -> Path:
        return Path(f"{self.path}.lock")

    @contextmanager
    def _file_lock(self, *, exclusive: bool) -> Iterator[None]:
        if _fcntl is None:  # pragma: no cover - Windows
            yield
            return
        _ensure_private_dir(self.path.parent)
        fd = os.open(str(self.lock_path), os.O_CREAT | os.O_RDWR, 0o600)
        if os.name == "posix":
            with suppress(OSError):
                os.chmod(self.lock_path, 0o600)
        try:
            mode = _fcntl.LOCK_EX if exclusive else _fcntl.LOCK_SH
            _fcntl.flock(fd, mode)
            try:
                yield
            finally:
                with suppress(OSError):
                    _fcntl.flock(fd, _fcntl.LOCK_UN)
        finally:
            with suppress(OSError):
                os.close(fd)

    def _read_unlocked(self) -> tuple[list[AllowedCommandEntry], str | None]:
        if not self.path.exists():
            return [], None
        try:
            raw_text = self.path.read_text(encoding="utf-8")
            parsed = json.loads(raw_text)
        except (OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
            warning = (
                f"Could not read allowed commands list ({self.path}): {exc}. "
                "Asking for approval as usual."
            )
            logger.warning(warning)
            return [], warning
        if not isinstance(parsed, dict) or not isinstance(parsed.get("entries"), list):
            warning = (
                f"Allowed commands list ({self.path}) is damaged or has an unexpected format. "
                "Asking for approval as usual."
            )
            logger.warning(warning)
            return [], warning
        entries: list[AllowedCommandEntry] = []
        skipped = 0
        for item in parsed["entries"]:
            entry = AllowedCommandEntry.from_dict(item)
            if entry is None:
                skipped += 1
            else:
                entries.append(entry)
        if skipped:
            warning = (
                f"Ignored {skipped} damaged entr{'y' if skipped == 1 else 'ies'} in "
                f"allowed commands list ({self.path})."
            )
            logger.warning(warning)
            return entries, warning
        return entries, None

    def _write_unlocked(self, entries: list[AllowedCommandEntry]) -> None:
        _ensure_private_dir(self.path.parent)
        payload = {
            "version": 1,
            "entries": [e.to_dict() for e in entries],
        }
        data = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
        tmp_path = (
            self.path.parent
            / f".{self.path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
        )
        fd = os.open(str(tmp_path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(data)
                fh.flush()
                os.fsync(fh.fileno())
            if os.name == "posix":
                with suppress(OSError):
                    os.chmod(tmp_path, 0o600)
            os.replace(tmp_path, self.path)
            if os.name == "posix":
                with suppress(OSError):
                    os.chmod(self.path, 0o600)
        except Exception:
            with suppress(OSError):
                tmp_path.unlink()
            raise

    def list_entries(
        self,
        *,
        project_root: Path | None = None,
        sandbox_type: SandboxKind | None = None,
    ) -> tuple[list[AllowedCommandEntry], str | None]:
        """Return ``(entries, warning_or_none)``, optionally filtered by project and sandbox."""
        canon_project = (
            str(resolve_project_root(project_root))
            if project_root is not None
            else None
        )
        with self._file_lock(exclusive=False):
            entries, warning = self._read_unlocked()
        if canon_project is not None:
            entries = [e for e in entries if e.project_root == canon_project]
        if sandbox_type is not None:
            entries = [e for e in entries if e.sandbox_type == sandbox_type]
        return entries, warning

    def find_match(
        self,
        *,
        project_root: Path,
        command: str,
        cwd_rel: str,
        sandbox_type: SandboxKind,
    ) -> tuple[AllowedCommandEntry | None, str | None]:
        """Return ``(matching_entry_or_none, warning_or_none)`` for exact command + folder + sandbox."""
        canon_project = str(resolve_project_root(project_root))
        with self._file_lock(exclusive=False):
            entries, warning = self._read_unlocked()
        for entry in entries:
            if (
                entry.project_root == canon_project
                and entry.command == command
                and entry.cwd_rel == cwd_rel
                and entry.sandbox_type == sandbox_type
            ):
                return entry, warning
        return None, warning

    def add(
        self,
        *,
        project_root: Path,
        command: str,
        cwd_rel: str,
        sandbox_type: SandboxKind,
        session_id: str = "",
    ) -> AllowedCommandEntry:
        """Persist an eligible exact command for ``(project_root, cwd_rel, sandbox_type)``."""
        eligible, reason = is_always_allow_eligible(command)
        if not eligible:
            raise ValueError(
                f"Cannot always-allow this command ({reason or 'not eligible'})."
            )
        canon_project = str(resolve_project_root(project_root))
        clean_cwd = "." if cwd_rel.strip() in {"", "."} else cwd_rel.strip()
        with self._file_lock(exclusive=True):
            entries, _warning = self._read_unlocked()
            for existing in entries:
                if (
                    existing.project_root == canon_project
                    and existing.command == command
                    and existing.cwd_rel == clean_cwd
                    and existing.sandbox_type == sandbox_type
                ):
                    return existing
            new_entry = AllowedCommandEntry(
                id=f"cmd_{uuid.uuid4().hex[:12]}",
                project_root=canon_project,
                command=command,
                cwd_rel=clean_cwd,
                sandbox_type=sandbox_type,
                created_at=_utc_now(),
                session_id=session_id,
            )
            entries.append(new_entry)
            self._write_unlocked(entries)
            return new_entry

    def remove(self, entry_id: str) -> bool:
        """Remove a single allowed command by ID. Returns True if removed."""
        clean_id = entry_id.strip()
        if not clean_id:
            return False
        with self._file_lock(exclusive=True):
            entries, _warning = self._read_unlocked()
            kept = [e for e in entries if e.id != clean_id]
            if len(kept) == len(entries):
                return False
            self._write_unlocked(kept)
            return True

    def clear(self, *, project_root: Path | None = None) -> int:
        """Remove all allowed commands (or all for ``project_root``). Returns count removed."""
        canon_project = (
            str(resolve_project_root(project_root))
            if project_root is not None
            else None
        )
        with self._file_lock(exclusive=True):
            entries, _warning = self._read_unlocked()
            if canon_project is None:
                removed = len(entries)
                if removed > 0 or self.path.exists():
                    self._write_unlocked([])
                return removed
            kept = [e for e in entries if e.project_root != canon_project]
            removed = len(entries) - len(kept)
            if removed > 0:
                self._write_unlocked(kept)
            return removed
