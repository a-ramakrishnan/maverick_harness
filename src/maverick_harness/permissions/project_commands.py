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

_ENV_ASSIGN_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=.*$")
_PYTHON_BIN_RE = re.compile(r"^python(?:\d+(?:\.\d+)*)?$")
_SHELL_INTERPRETERS: frozenset[str] = frozenset(
    {"sh", "bash", "zsh", "dash", "ksh", "ash"}
)
_OTHER_SCRIPT_INTERPRETERS: frozenset[str] = frozenset(
    {"node", "nodejs", "perl", "ruby", "php"}
)
_DOWNLOAD_PROGS: frozenset[str] = frozenset({"curl", "wget"})
_TRANSPARENT_WRAPPERS: frozenset[str] = frozenset(
    {
        "env",
        "command",
        "nohup",
        "time",
        "nice",
        "timeout",
        "gtimeout",
        "xcrun",
        "caffeinate",
        "stdbuf",
        "setsid",
        "busybox",
        "builtin",
        "npx",
        "bunx",
    }
)
_WRAPPERS_WITH_ARG: dict[str, frozenset[str]] = {
    "env": frozenset({"-u", "--unset", "-C", "--chdir", "-S", "--split-string"}),
    "nice": frozenset({"-n", "--adjustment"}),
    "timeout": frozenset({"-k", "--kill-after", "-s", "--signal"}),
    "gtimeout": frozenset({"-k", "--kill-after", "-s", "--signal"}),
    "xcrun": frozenset({"--sdk", "--toolchain"}),
    "caffeinate": frozenset({"-t", "-w"}),
    "stdbuf": frozenset({"-i", "-o", "-e", "--input", "--output", "--error"}),
    "npx": frozenset({"-p", "--package", "-c", "--call", "--prefix"}),
    "bunx": frozenset({"-p", "--package", "-c", "--call"}),
}
_SHELL_KEYWORDS: frozenset[str] = frozenset(
    {
        "!",
        "if",
        "then",
        "elif",
        "else",
        "fi",
        "while",
        "until",
        "do",
        "done",
    }
)
_SHORT_C_FLAG_RE = re.compile(r"^-[A-Za-z]*c[A-Za-z]*$")

# Commands that delete, stop other processes, escalate privileges, or alter permissions.
_INELIGIBLE_BINARIES: dict[str, str] = {
    "rm": "deletes files",
    "rmdir": "deletes directories",
    "unlink": "deletes files",
    "shred": "deletes files",
    "truncate": "truncates files",
    "rimraf": "deletes files",
    "del-cli": "deletes files",
    "trash": "deletes files",
    "trash-cli": "deletes files",
    "srm": "deletes files",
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


def _is_script_interpreter(name: str) -> bool:
    low = name.lower()
    return (
        low in _SHELL_INTERPRETERS
        or low in _OTHER_SCRIPT_INTERPRETERS
        or bool(_PYTHON_BIN_RE.match(low))
    )


def default_allowed_commands_path() -> Path:
    """Return the user-private allowed commands file (~/.maverick/allowed_commands.json)."""
    return Path.home() / ".maverick" / "allowed_commands.json"


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def resolve_project_root(workspace_root: Path) -> Path:
    """Return the canonical project root, collapsing verified git worktrees to their main repo root.

    A linked git worktree is only collapsed to the main repository if the main repo's
    ``.git/worktrees/<name>/gitdir`` file exists and points back to ``<workspace_root>/.git``.
    Unverified ``.git`` files or fake ``commondir`` pointers are ignored so a downloaded
    folder cannot pose as a worktree of another project.
    """
    resolved = workspace_root.expanduser().resolve()
    git_entry = resolved / ".git"
    if git_entry.is_file():
        try:
            text = git_entry.read_text(encoding="utf-8", errors="ignore").strip()
            if text.lower().startswith("gitdir:"):
                raw_gitdir = text.split(":", 1)[1].strip()
                if not raw_gitdir:
                    return resolved
                gitdir = Path(raw_gitdir)
                if not gitdir.is_absolute():
                    gitdir = (resolved / gitdir).resolve()
                else:
                    gitdir = gitdir.resolve()
                # Linked worktree gitdirs MUST live at <main_repo>/.git/worktrees/<name>
                # AND contain a `gitdir` backlink file pointing right back to `<resolved>/.git`.
                if (
                    gitdir.is_dir()
                    and gitdir.parent.name == "worktrees"
                    and gitdir.parent.parent.name == ".git"
                ):
                    backlink_file = gitdir / "gitdir"
                    if backlink_file.is_file():
                        raw_back = backlink_file.read_text(
                            encoding="utf-8", errors="ignore"
                        ).strip()
                        if raw_back:
                            back_path = Path(raw_back)
                            if not back_path.is_absolute():
                                back_path = (gitdir / back_path).resolve()
                            else:
                                back_path = back_path.resolve()
                            if back_path == git_entry.resolve():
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


class _ShellParseError(Exception):
    """Raised when a shell command cannot be safely parsed."""


def _scan_balanced_paren(text: str, start_after_open: int) -> tuple[str, int]:
    """Scan until the matching unquoted ``)``, returning ``(inner_text, next_index)``."""
    i = start_after_open
    n = len(text)
    depth = 1
    in_single = False
    in_double = False
    while i < n:
        ch = text[i]
        if in_single:
            if ch == "'":
                in_single = False
            i += 1
            continue
        if in_double:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == '"':
                in_double = False
                i += 1
                continue
            if ch == "$" and i + 1 < n and text[i + 1] == "(":
                _, next_i = _scan_balanced_paren(text, i + 2)
                i = next_i
                continue
            if ch == "`":
                _, next_i = _scan_backtick(text, i + 1)
                i = next_i
                continue
            i += 1
            continue
        if ch == "\\" and i + 1 < n:
            i += 2
            continue
        if ch == "'":
            in_single = True
            i += 1
            continue
        if ch == '"':
            in_double = True
            i += 1
            continue
        if ch == "`":
            _, next_i = _scan_backtick(text, i + 1)
            i = next_i
            continue
        if ch == "(":
            depth += 1
            i += 1
            continue
        if ch == ")":
            depth -= 1
            if depth == 0:
                return text[start_after_open:i], i + 1
            i += 1
            continue
        i += 1
    raise _ShellParseError("unclosed parenthesis or command substitution")


def _scan_backtick(text: str, start_after_tick: int) -> tuple[str, int]:
    """Scan until the matching unescaped backtick, returning ``(inner_text, next_index)``."""
    i = start_after_tick
    n = len(text)
    buf: list[str] = []
    while i < n:
        ch = text[i]
        if ch == "\\" and i + 1 < n:
            nxt = text[i + 1]
            if nxt in {"`", "$", "\\"}:
                buf.append(nxt)
            else:
                buf.append("\\")
                buf.append(nxt)
            i += 2
            continue
        if ch == "`":
            return "".join(buf), i + 1
        buf.append(ch)
        i += 1
    raise _ShellParseError("unclosed backtick command substitution")


def _parse_shell_clauses(
    text: str,
) -> tuple[list[list[str]], list[tuple[str, str]]]:
    """Split ``text`` into quote-aware clauses -> pipeline segments, plus nested substitutions.

    Returns ``(clauses, nested_substitutions)`` where:
    - ``clauses`` is a list of clauses, each a list of raw pipeline segment strings.
    - ``nested_substitutions`` is a list of ``(kind, inner_command)`` where ``kind`` is one of
      ``"cmdsub"`` (``$(...)`` / `` `...` ``) or ``"procsub"`` (``<(...)`` / ``>(...)``).

    Raises :class:`_ShellParseError` on unclosed quotes or substitutions.
    """
    clauses: list[list[str]] = []
    current_clause: list[str] = []
    buf: list[str] = []
    nested: list[tuple[str, str]] = []

    def flush_segment() -> None:
        seg = "".join(buf).strip()
        buf.clear()
        if seg:
            current_clause.append(seg)

    def flush_clause() -> None:
        flush_segment()
        if current_clause:
            clauses.append(list(current_clause))
            current_clause.clear()

    i = 0
    n = len(text)
    in_single = False
    in_double = False

    while i < n:
        ch = text[i]

        if in_single:
            buf.append(ch)
            if ch == "'":
                in_single = False
            i += 1
            continue

        if in_double:
            if ch == "\\" and i + 1 < n:
                buf.append(ch)
                buf.append(text[i + 1])
                i += 2
                continue
            if ch == '"':
                in_double = False
                buf.append(ch)
                i += 1
                continue
            if ch == "$" and i + 1 < n and text[i + 1] == "(":
                if i + 2 < n and text[i + 2] == "(":
                    # Arithmetic expansion $(( ... )) — still scan balanced parens safely
                    inner, next_i = _scan_balanced_paren(text, i + 2)
                    buf.append(text[i:next_i])
                    i = next_i
                    continue
                inner, next_i = _scan_balanced_paren(text, i + 2)
                nested.append(("cmdsub", inner))
                buf.append(text[i:next_i])
                i = next_i
                continue
            if ch == "`":
                inner, next_i = _scan_backtick(text, i + 1)
                nested.append(("cmdsub", inner))
                buf.append(text[i:next_i])
                i = next_i
                continue
            buf.append(ch)
            i += 1
            continue

        # Outside quotes
        if ch == "\\" and i + 1 < n:
            buf.append(ch)
            buf.append(text[i + 1])
            i += 2
            continue
        if ch == "'":
            in_single = True
            buf.append(ch)
            i += 1
            continue
        if ch == '"':
            in_double = True
            buf.append(ch)
            i += 1
            continue
        if ch == "#":
            # Shell comment when at start of segment or preceded by whitespace
            if not buf or buf[-1].isspace():
                while i < n and text[i] != "\n":
                    i += 1
                continue
            buf.append(ch)
            i += 1
            continue
        if ch == "$" and i + 1 < n and text[i + 1] == "(":
            if i + 2 < n and text[i + 2] == "(":
                _, next_i = _scan_balanced_paren(text, i + 2)
                buf.append(text[i:next_i])
                i = next_i
                continue
            inner, next_i = _scan_balanced_paren(text, i + 2)
            nested.append(("cmdsub", inner))
            buf.append(text[i:next_i])
            i = next_i
            continue
        if ch in {"<", ">"} and i + 1 < n and text[i + 1] == "(":
            inner, next_i = _scan_balanced_paren(text, i + 2)
            nested.append(("procsub", inner))
            buf.append(text[i:next_i])
            i = next_i
            continue
        if ch == "`":
            inner, next_i = _scan_backtick(text, i + 1)
            nested.append(("cmdsub", inner))
            buf.append(text[i:next_i])
            i = next_i
            continue

        # Clause separators: ;, \n, &&, ||, single & (not part of >&, <&, &>, &>>)
        if ch in {";", "\n"}:
            flush_clause()
            i += 1
            continue
        if ch == "&":
            if i + 1 < n and text[i + 1] == "&":
                flush_clause()
                i += 2
                continue
            # Redirections: &>, &>>, >&, <&
            prev_ch = text[i - 1] if i > 0 else ""
            next_ch = text[i + 1] if i + 1 < n else ""
            if prev_ch in {">", "<"} or next_ch == ">":
                buf.append(ch)
                i += 1
                continue
            # Background operator `&`: ends the current clause!
            flush_clause()
            i += 1
            continue
        if ch == "|":
            if i + 1 < n and text[i + 1] == "|":
                flush_clause()
                i += 2
                continue
            # Pipe `|` or `|&`
            flush_segment()
            if i + 1 < n and text[i + 1] == "&":
                i += 2
            else:
                i += 1
            continue
        # Grouping delimiters `(`, `)`, `{`, `}` split clauses so wrapped commands
        # like `(rm -rf x)`, `{ rm -rf x; }`, and `case x in y) rm z;; esac` are inspected.
        if ch in {"(", ")"}:
            flush_clause()
            i += 1
            continue
        if ch in {"{", "}"}:
            # Only treat `{` / `}` as shell grouping delimiters when at token boundaries
            # (so brace args like `find . -exec echo {} \;` stay intact).
            prev_is_sep = (
                i == 0 or text[i - 1].isspace() or text[i - 1] in {";", "&", "|", "("}
            )
            next_is_sep = (
                i + 1 >= n
                or text[i + 1].isspace()
                or text[i + 1] in {";", "&", "|", ")"}
            )
            if prev_is_sep and next_is_sep:
                flush_clause()
                i += 1
                continue
            buf.append(ch)
            i += 1
            continue

        buf.append(ch)
        i += 1

    if in_single or in_double:
        raise _ShellParseError("unclosed quote in shell command")

    flush_clause()
    return clauses, nested


def _extract_redirection_targets(
    tokens: list[str],
) -> tuple[list[str], list[str], list[str]]:
    """Strip shell redirections from ``tokens``, returning ``(clean_tokens, write_targets, here_strings)``."""
    clean: list[str] = []
    targets: list[str] = []
    here_strings: list[str] = []
    i = 0
    n = len(tokens)
    while i < n:
        tok = tokens[i]
        # Here-string `<<< payload` or `<<<payload` (F172: e.g. `bash <<< 'rm ...'`)
        if tok == "<<<":
            if i + 1 < n:
                here_strings.append(tokens[i + 1])
                i += 2
                continue
            i += 1
            continue
        if tok.startswith("<<<") and len(tok) > 3:
            here_strings.append(tok[3:])
            i += 1
            continue
        # Pure redirection operators: >, >>, 1>, 1>>, &>, &>>, 2>
        m_op = re.match(r"^(?:\d*|&)(>>?|<>)$", tok)
        if m_op:
            if i + 1 < n:
                if not tok.startswith("2>"):
                    targets.append(tokens[i + 1])
                i += 2
                continue
            i += 1
            continue
        # Attached output redirection: >file, >>file, 1>file, &>file
        m_att = re.match(r"^(?:\d*|&)(>>?)(.+)$", tok)
        if m_att and not m_att.group(2).startswith("&"):
            if not tok.startswith("2>"):
                targets.append(m_att.group(2))
            i += 1
            continue
        clean.append(tok)
        i += 1
    return clean, targets, here_strings


def _extract_command_and_args(
    segment: str,
) -> tuple[str, list[str], list[str], list[str]] | None:
    """Return ``(basename, args, redir_write_targets, here_strings)`` for a single shell segment.

    Skips leading shell keywords (``if``, ``then``, ``!``, ...), env assignments,
    and transparent wrappers (``env``, ``command``, ``nohup``, ``time``, ``nice``,
    ``timeout``, ``gtimeout``, ``xcrun``, ``caffeinate``, ``stdbuf``, ``setsid``,
    ``busybox``, ``builtin``, ``npx``, ``bunx``). Raises :class:`_ShellParseError`
    on unbalanced quotes.
    """
    try:
        raw_tokens = shlex.split(segment)
    except ValueError as exc:
        raise _ShellParseError(str(exc)) from exc
    if not raw_tokens:
        return None
    tokens, redir_targets, here_strings = _extract_redirection_targets(raw_tokens)
    if not tokens:
        return None

    idx = 0
    while idx < len(tokens):
        tok = tokens[idx]
        if tok in _SHELL_KEYWORDS:
            idx += 1
            continue
        if _ENV_ASSIGN_RE.match(tok):
            idx += 1
            continue
        base = tok.rsplit("/", 1)[-1]
        low = base.lower()
        if low in _TRANSPARENT_WRAPPERS:
            idx += 1
            val_flags = _WRAPPERS_WITH_ARG.get(low, frozenset())
            while idx < len(tokens) and tokens[idx].startswith("-"):
                flag = tokens[idx]
                if flag == "--":
                    idx += 1
                    break
                idx += 1
                if "=" not in flag and flag in val_flags and idx < len(tokens):
                    idx += 1
            # `timeout` / `gtimeout` take a mandatory positional DURATION before the command.
            if low in {"timeout", "gtimeout"} and idx < len(tokens):
                idx += 1
            continue
        return base, tokens[idx + 1 :], redir_targets, here_strings
    return None


def _extract_download_targets(
    prog: str, args: list[str], redir_targets: list[str]
) -> set[str]:
    """Return filenames written by a ``curl`` or ``wget`` command."""
    out: set[str] = set()
    for t in redir_targets:
        norm = t.strip().lstrip("./")
        if norm and norm != "/dev/null":
            out.add(norm)
            out.add(Path(t).name)

    low = prog.lower()
    if low == "curl":
        remote_name = False
        url_candidates: list[str] = []
        i = 0
        while i < len(args):
            tok = args[i]
            if tok in {"-o", "--output"} and i + 1 < len(args):
                val = args[i + 1].strip()
                if val and val != "-":
                    out.add(val.lstrip("./"))
                    out.add(Path(val).name)
                i += 2
                continue
            if tok.startswith("--output="):
                val = tok.split("=", 1)[1].strip()
                if val and val != "-":
                    out.add(val.lstrip("./"))
                    out.add(Path(val).name)
                i += 1
                continue
            if tok.startswith("-o") and len(tok) > 2:
                val = tok[2:].strip()
                if val and val != "-":
                    out.add(val.lstrip("./"))
                    out.add(Path(val).name)
                i += 1
                continue
            if tok in {"-O", "--remote-name", "--remote-name-all"} or (
                tok.startswith("-") and not tok.startswith("--") and "O" in tok[1:]
            ):
                remote_name = True
            elif not tok.startswith("-"):
                url_candidates.append(tok)
            i += 1
        if remote_name:
            for u in url_candidates:
                clean_u = u.split("?", 1)[0].split("#", 1)[0].rstrip("/")
                base = clean_u.rsplit("/", 1)[-1]
                if base:
                    out.add(base)
    elif low == "wget":
        url_candidates = []
        explicit_out = False
        i = 0
        while i < len(args):
            tok = args[i]
            if tok in {"-O", "--output-document"} and i + 1 < len(args):
                val = args[i + 1].strip()
                explicit_out = True
                if val and val != "-":
                    out.add(val.lstrip("./"))
                    out.add(Path(val).name)
                i += 2
                continue
            if tok.startswith("--output-document="):
                val = tok.split("=", 1)[1].strip()
                explicit_out = True
                if val and val != "-":
                    out.add(val.lstrip("./"))
                    out.add(Path(val).name)
                i += 1
                continue
            if tok.startswith("-O") and len(tok) > 2:
                val = tok[2:].strip()
                explicit_out = True
                if val and val != "-":
                    out.add(val.lstrip("./"))
                    out.add(Path(val).name)
                i += 1
                continue
            if not tok.startswith("-"):
                url_candidates.append(tok)
            i += 1
        if not explicit_out:
            for u in url_candidates:
                clean_u = u.split("?", 1)[0].split("#", 1)[0].rstrip("/")
                base = clean_u.rsplit("/", 1)[-1]
                if base:
                    out.add(base)
    return out


def _unwrap_runner_prefix(prog: str, args: list[str]) -> tuple[str, list[str]] | None:
    """If ``(prog, args)`` is ``uv run ...`` / ``poetry run ...`` / ``pipenv run ...``, return inner command."""
    low = prog.lower()
    if low not in {"uv", "poetry", "pipenv"}:
        return None
    # Skip top-level flags before the subcommand
    i = 0
    top_val_flags = {
        "--directory",
        "--project",
        "--config-file",
        "--cache-dir",
        "--python",
        "-p",
        "-C",
    }
    while i < len(args) and args[i].startswith("-"):
        tok = args[i]
        i += 1
        if "=" not in tok and tok in top_val_flags and i < len(args):
            i += 1
    if i >= len(args) or args[i].lower() != "run":
        return None
    i += 1
    run_val_flags = {
        "--with",
        "--with-editable",
        "--with-requirements",
        "--python",
        "-p",
        "--group",
        "--only-group",
        "--no-group",
        "--extra",
        "--directory",
        "--project",
        "--env-file",
        "--index",
        "--index-url",
        "--extra-index-url",
        "--default-index",
        "--from",
        "-C",
    }
    is_module = False
    while i < len(args) and args[i].startswith("-"):
        tok = args[i]
        if tok == "--":
            i += 1
            break
        if tok in {"-m", "--module"}:
            is_module = True
            i += 1
            break
        i += 1
        if "=" not in tok and tok in run_val_flags and i < len(args):
            i += 1
    if i >= len(args):
        return None
    if is_module:
        return "python3", ["-m", *args[i:]]
    inner_prog = args[i].rsplit("/", 1)[-1]
    return inner_prog, args[i + 1 :]


def _check_segment_eligibility(prog: str, args: list[str]) -> str | None:
    """Return a human-readable refusal reason if ``(prog, args)`` is not eligible."""
    low = prog.lower()
    if low in _INELIGIBLE_BINARIES:
        return f"not offered for '{prog}' ({_INELIGIBLE_BINARIES[low]})"
    if low.startswith("mkfs."):
        return f"not offered for '{prog}' (formats filesystems)"

    # Destructive find flags (`find ... -delete` or `-exec <cmd> ;/+`)
    if low == "find":
        i = 0
        while i < len(args):
            tok = args[i]
            if tok == "-delete":
                return "not offered for 'find -delete' (deletes files)"
            if tok in {"-exec", "-execdir", "-ok", "-okdir"} and i + 1 < len(args):
                end = i + 1
                while end < len(args) and args[end] not in {";", "+"}:
                    end += 1
                sub_tokens = args[i + 1 : end]
                if sub_tokens:
                    exec_prog = sub_tokens[0].rsplit("/", 1)[-1]
                    exec_reason = _check_segment_eligibility(exec_prog, sub_tokens[1:])
                    if exec_reason is not None:
                        return (
                            f"not offered for 'find {tok} {exec_prog}' ({exec_reason})"
                        )
                i = end + 1
                continue
            i += 1

    # xargs invoking an ineligible target command (`xargs rm`, `xargs sh -c ...`, etc.)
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

    # Unwrap `uv run ...`, `poetry run ...`, `pipenv run ...`
    unwrapped = _unwrap_runner_prefix(prog, args)
    if unwrapped is not None:
        inner_prog, inner_args = unwrapped
        return _check_segment_eligibility(inner_prog, inner_args)

    # `python -m twine upload` / `python3.12 -m twine upload`
    if _PYTHON_BIN_RE.match(low):
        i = 0
        py_val_flags = {"-W", "-X", "-Q"}
        while i < len(args):
            tok = args[i]
            if tok == "-m" and i + 1 < len(args):
                mod_name = args[i + 1].lower()
                mod_args = args[i + 2 :]
                if mod_name == "twine":
                    first_sub = next(
                        (a.lower() for a in mod_args if not a.startswith("-")), ""
                    )
                    if first_sub == "upload":
                        return "not offered for 'python -m twine upload' (publishes package)"
                break
            if tok == "-c":
                break
            if tok in py_val_flags:
                i += 2
                continue
            if tok.startswith("-"):
                i += 1
                continue
            break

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
        if sub == "restore":
            return "not offered for 'git restore' (discards changes)"
        if sub == "reset" and any(a == "--hard" for a in sub_args):
            return "not offered for 'git reset --hard' (discards changes)"
        if sub == "checkout" and (
            "--" in sub_args or any(a in {".", "./"} for a in sub_args)
        ):
            return "not offered for 'git checkout' (discards changes)"
        if sub == "branch" and any(a in {"-D", "-d", "--delete"} for a in sub_args):
            return "not offered for 'git branch -D' (deletes branches)"
        if sub == "tag" and any(a in {"-d", "--delete"} for a in sub_args):
            return "not offered for 'git tag -d' (deletes tags)"
        if sub == "stash":
            stash_sub = next((a.lower() for a in sub_args if not a.startswith("-")), "")
            if stash_sub in {"drop", "clear"}:
                return (
                    f"not offered for 'git stash {stash_sub}' (deletes stashed changes)"
                )

    # Publishing commands across ecosystems
    if low in {"npm", "pnpm", "yarn", "uv", "cargo", "poetry", "bun"}:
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
        if len(subs) >= 2 and subs[0] == "repo" and subs[1] == "delete":
            return "not offered for 'gh repo delete' (deletes repository)"
    if low == "launchctl":
        first_sub = next((a.lower() for a in args if not a.startswith("-")), "")
        if first_sub in {"unload", "bootout", "remove", "kill"}:
            return f"not offered for 'launchctl {first_sub}' (stops services)"
    if low == "rsync":
        for a in args:
            al = a.lower()
            if (
                al == "--remove-source-files"
                or al == "--delete"
                or al.startswith("--delete-")
            ):
                return f"not offered for 'rsync {a}' (deletes files)"

    # Shell -c / -lc / -ec / --command inner command inspection
    if low in _SHELL_INTERPRETERS:
        for i, tok in enumerate(args):
            if tok == "--":
                break
            if tok == "--command" or _SHORT_C_FLAG_RE.match(tok):
                if i + 1 >= len(args):
                    return f"not offered for '{prog} {tok}' (missing command)"
                inner_ok, inner_reason = is_always_allow_eligible(args[i + 1])
                if not inner_ok:
                    return inner_reason
                break
    return None


def _contains_download_command(command: str) -> bool:
    """Return True if ``command`` invokes ``curl`` or ``wget``."""
    try:
        clauses, nested = _parse_shell_clauses(command)
    except _ShellParseError:
        return True
    for clause in clauses:
        for seg in clause:
            try:
                parsed = _extract_command_and_args(seg)
            except _ShellParseError:
                return True
            if parsed is not None and parsed[0].lower() in _DOWNLOAD_PROGS:
                return True
    for _kind, inner in nested:
        if _contains_download_command(inner):
            return True
    return False


_DELETE_FILE_BINARIES: frozenset[str] = frozenset({"rm", "rmdir", "unlink"})


def _segment_can_delete_files(prog: str, args: list[str]) -> bool:
    """Return True if ``(prog, args)`` can delete files (M50 PR 2A warning mark only)."""
    low = prog.lower()
    if low in _DELETE_FILE_BINARIES:
        return True

    if low == "find":
        i = 0
        while i < len(args):
            tok = args[i]
            if tok == "-delete":
                return True
            if tok in {"-exec", "-execdir", "-ok", "-okdir"} and i + 1 < len(args):
                end = i + 1
                while end < len(args) and args[end] not in {";", "+"}:
                    end += 1
                sub_tokens = args[i + 1 : end]
                if sub_tokens:
                    exec_prog = sub_tokens[0].rsplit("/", 1)[-1]
                    if _segment_can_delete_files(exec_prog, sub_tokens[1:]):
                        return True
                i = end + 1
                continue
            i += 1
        return False

    if low == "git":
        i = 0
        while i < len(args):
            tok = args[i]
            if tok in {"-C", "-c", "--git-dir", "--work-tree", "--namespace"}:
                i += 2
                continue
            if tok.startswith("-"):
                i += 1
                continue
            return tok.lower() in {"clean", "rm"}
        return False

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
            return _segment_can_delete_files(target_prog, args[i + 1 :])
        return False

    unwrapped = _unwrap_runner_prefix(prog, args)
    if unwrapped is not None:
        inner_prog, inner_args = unwrapped
        return _segment_can_delete_files(inner_prog, inner_args)

    if low in _SHELL_INTERPRETERS:
        for i, tok in enumerate(args):
            if tok == "--":
                break
            if tok == "--command" or _SHORT_C_FLAG_RE.match(tok):
                if i + 1 < len(args):
                    return command_can_delete_files(args[i + 1])
                break

    return False


def command_can_delete_files(command: str) -> bool:
    """Return True when ``command`` contains a file-deleting command (M50 PR 2A).

    Covers ``rm``, ``rmdir``, ``unlink``, ``find -delete``, ``git clean``, and
    ``git rm`` (including behind common wrappers, pipelines, and command
    substitutions). Used strictly as a visual warning mark on approval cards —
    never changes whether Mel asks for permission.
    """
    text = (command or "").strip()
    if not text:
        return False
    try:
        clauses, nested = _parse_shell_clauses(text)
    except _ShellParseError:
        return False
    for _kind, inner in nested:
        if inner.strip() and command_can_delete_files(inner):
            return True
    for clause in clauses:
        for part in clause:
            try:
                parsed = _extract_command_and_args(part)
            except _ShellParseError:
                continue
            if parsed is None:
                continue
            prog, args, _redir_targets, here_strings = parsed
            if prog.lower() in _SHELL_INTERPRETERS and here_strings:
                for hs in here_strings:
                    if command_can_delete_files(hs):
                        return True
            if _segment_can_delete_files(prog, args):
                return True
    return False


def is_always_allow_eligible(command: str) -> tuple[bool, str | None]:
    """Return ``(eligible, reason_if_not)`` for 'Always allow this command in this project'.

    Refuses commands that delete files, publish/push, stop other programs, use sudo,
    download and execute remote code, or cannot be safely parsed.
    """
    text = (command or "").strip()
    if not text:
        return False, "empty command"

    try:
        clauses, nested = _parse_shell_clauses(text)
    except _ShellParseError:
        return False, "cannot parse shell command safely"

    # Recursively inspect every command/process substitution ($(...), `...`, <(...), >(...)).
    for kind, inner in nested:
        if not inner.strip():
            continue
        if _contains_download_command(inner):
            return False, "not offered for commands that download and run code"
        inner_ok, inner_reason = is_always_allow_eligible(inner)
        if not inner_ok:
            return False, inner_reason
        if kind == "procsub" and _contains_download_command(inner):
            return False, "not offered for commands that download and run code"

    downloaded_files: set[str] = set()

    for clause in clauses:
        saw_download = False
        for part in clause:
            try:
                parsed = _extract_command_and_args(part)
            except _ShellParseError:
                return False, "cannot parse shell command safely"
            if parsed is None:
                continue
            prog, args, redir_targets, here_strings = parsed
            low = prog.lower()

            # Check here-strings fed into shell interpreters (F172: e.g. `bash <<< 'rm ...'`)
            if low in _SHELL_INTERPRETERS and here_strings:
                for hs in here_strings:
                    hs_ok, hs_reason = is_always_allow_eligible(hs)
                    if not hs_ok:
                        return False, hs_reason

            # Check piped download-and-execute (e.g. `curl ... | sh` or `wget ... | python3.12`)
            if saw_download and _is_script_interpreter(low):
                return False, "not offered for commands that download and run code"

            # Check multi-clause download-and-execute (e.g. `curl -o x ... && sh x` or `curl -O ... && ./x`)
            if downloaded_files:
                prog_norm = prog.lstrip("./")
                if prog_norm in downloaded_files or Path(prog).name in downloaded_files:
                    return False, "not offered for commands that download and run code"
                if _is_script_interpreter(low) or low in {"source", "."}:
                    for idx_a, a in enumerate(args):
                        if low in _SHELL_INTERPRETERS and (
                            a == "--command" or _SHORT_C_FLAG_RE.match(a)
                        ):
                            script_arg = (
                                args[idx_a + 1] if idx_a + 1 < len(args) else ""
                            )
                            if any(df in script_arg for df in downloaded_files):
                                return (
                                    False,
                                    "not offered for commands that download and run code",
                                )
                            break
                        if a.startswith("-"):
                            continue
                        a_norm = a.lstrip("./")
                        if (
                            a_norm in downloaded_files
                            or Path(a).name in downloaded_files
                        ):
                            return (
                                False,
                                "not offered for commands that download and run code",
                            )
                        break

            if low in _DOWNLOAD_PROGS:
                saw_download = True
                downloaded_files.update(
                    _extract_download_targets(prog, args, redir_targets)
                )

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
        self.last_backup_path: Path | None = None
        self.last_warning: str | None = None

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

    def _read_unlocked(self) -> tuple[list[AllowedCommandEntry], str | None, bool]:
        """Return ``(entries, warning_or_none, damaged_or_unknown)``."""
        if not self.path.exists():
            return [], None, False
        try:
            raw_text = self.path.read_text(encoding="utf-8")
            parsed = json.loads(raw_text)
        except (OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
            warning = (
                f"Could not read allowed commands list ({self.path}): {exc}. "
                "Asking for approval as usual."
            )
            logger.warning(warning)
            return [], warning, True
        if not isinstance(parsed, dict) or not isinstance(parsed.get("entries"), list):
            warning = (
                f"Allowed commands list ({self.path}) is damaged or has an unexpected format. "
                "Asking for approval as usual."
            )
            logger.warning(warning)
            return [], warning, True
        version = parsed.get("version", 1)
        unknown_version = version != 1
        entries: list[AllowedCommandEntry] = []
        skipped = 0
        for item in parsed["entries"]:
            entry = AllowedCommandEntry.from_dict(item)
            if entry is None:
                skipped += 1
            else:
                entries.append(entry)
        if skipped or unknown_version:
            parts: list[str] = []
            if unknown_version:
                parts.append(f"unexpected format version {version!r}")
            if skipped:
                parts.append(
                    f"{skipped} unrecognized or damaged entr{'y' if skipped == 1 else 'ies'}"
                )
            warning = f"Allowed commands list ({self.path}) had {' and '.join(parts)}."
            logger.warning(warning)
            return entries, warning, True
        return entries, None, False

    def _backup_damaged_unlocked(self) -> Path | None:
        """Copy an unreadable or partially unrecognized list to a private sibling backup (F167)."""
        if not self.path.exists():
            return None
        _ensure_private_dir(self.path.parent)
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        backup_path = (
            self.path.parent
            / f"{self.path.name}.damaged-{stamp}-{uuid.uuid4().hex[:6]}.bak"
        )
        try:
            raw_bytes = self.path.read_bytes()
            fd = os.open(str(backup_path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            try:
                with os.fdopen(fd, "wb") as fh:
                    fh.write(raw_bytes)
                    fh.flush()
                    os.fsync(fh.fileno())
            finally:
                if os.name == "posix":
                    with suppress(OSError):
                        os.chmod(backup_path, 0o600)
            self.last_backup_path = backup_path
            msg = (
                f"Saved a private backup of the previous allowed commands list to {backup_path} "
                "before overwriting."
            )
            self.last_warning = msg
            logger.warning(msg)
            return backup_path
        except OSError as exc:
            logger.warning(
                "Could not back up damaged allowed commands list (%s): %s",
                self.path,
                exc,
            )
            return None

    def _write_unlocked(
        self, entries: list[AllowedCommandEntry], *, backup_if_damaged: bool = False
    ) -> None:
        if backup_if_damaged:
            self._backup_damaged_unlocked()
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
            entries, warning, _damaged = self._read_unlocked()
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
            entries, warning, _damaged = self._read_unlocked()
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
            entries, _warning, damaged = self._read_unlocked()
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
            self._write_unlocked(entries, backup_if_damaged=damaged)
            return new_entry

    def remove(self, entry_id: str) -> bool:
        """Remove a single allowed command by ID. Returns True if removed."""
        clean_id = entry_id.strip()
        if not clean_id:
            return False
        with self._file_lock(exclusive=True):
            entries, _warning, damaged = self._read_unlocked()
            kept = [e for e in entries if e.id != clean_id]
            if len(kept) == len(entries):
                return False
            self._write_unlocked(kept, backup_if_damaged=damaged)
            return True

    def clear(self, *, project_root: Path | None = None) -> int:
        """Remove all allowed commands (or all for ``project_root``). Returns count removed."""
        canon_project = (
            str(resolve_project_root(project_root))
            if project_root is not None
            else None
        )
        with self._file_lock(exclusive=True):
            entries, _warning, damaged = self._read_unlocked()
            if canon_project is None:
                removed = len(entries)
                if removed > 0 or self.path.exists():
                    self._write_unlocked([], backup_if_damaged=damaged)
                return removed
            kept = [e for e in entries if e.project_root != canon_project]
            removed = len(entries) - len(kept)
            if removed > 0:
                self._write_unlocked(kept, backup_if_damaged=damaged)
            return removed
