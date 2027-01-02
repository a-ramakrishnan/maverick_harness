"""Strict, fail-closed read-only shell command allowlist (M49 Phase 4 / F134).

Automatically allows a small, strictly validated set of read-only inspection commands
inside the current project workspace without prompting:

    ls, du, wc, find, stat, file, pwd, sort, uniq, head, tail, cat, grep,
    git status, git diff, git log, git show

Security invariant: **anything the parser or validator is not 100% certain about
returns ``(False, reason)`` so Mel asks the user as usual.**
"""

from __future__ import annotations

import fnmatch
import logging
import os
import re
import shutil
import subprocess
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from maverick_harness.permissions.project_commands import resolve_project_root
from maverick_harness.vcs.safe_git import run_safe_git

logger = logging.getLogger(__name__)

READ_ONLY_NON_GIT_COMMAND_NAMES: frozenset[str] = frozenset(
    {
        "ls",
        "du",
        "wc",
        "find",
        "stat",
        "file",
        "pwd",
        "sort",
        "uniq",
        "head",
        "tail",
        "cat",
        "grep",
    }
)

READ_ONLY_COMMAND_NAMES: frozenset[str] = READ_ONLY_NON_GIT_COMMAND_NAMES

GIT_VIEWING_SUBCOMMANDS: frozenset[str] = frozenset({"status", "diff", "log", "show"})

_UNQUOTED_GLOB_CHARS: frozenset[str] = frozenset({"*", "?", "["})
_GLOB_CHARS: frozenset[str] = frozenset({"*", "?", "[", "]"})

_SECRET_DIR_NAMES: frozenset[str] = frozenset(
    {
        ".git",
        ".maverick",
        ".ssh",
        ".aws",
        ".gnupg",
        ".kube",
        ".docker",
    }
)

_SECRET_EXACT_NAMES: frozenset[str] = frozenset(
    {
        ".env",
        ".npmrc",
        ".pypirc",
        ".netrc",
        ".htpasswd",
        ".pgpass",
        ".secrets",
        "id_rsa",
        "id_dsa",
        "id_ecdsa",
        "id_ed25519",
        "credentials.json",
        "secrets.json",
        "secrets.toml",
        "secrets.yaml",
        "secrets.yml",
    }
)

_SECRET_SUFFIXES: tuple[str, ...] = (
    ".pem",
    ".key",
    ".p12",
    ".pfx",
    ".jks",
    ".keystore",
)

# Git config keys in a project's local/worktree config that can invoke an external program or include another file.
_DANGEROUS_GIT_CONFIG_KEYS: frozenset[str] = frozenset(
    {
        "core.fsmonitor",
        "core.pager",
        "core.sshcommand",
        "core.askpass",
        "core.editor",
        "core.alternateeditor",
        "core.hookspath",
        "core.gitproxy",
        "core.attributesfile",
        "diff.external",
        "extensions.partialclone",
        "gpg.program",
        "gpg.x509.program",
        "gpg.openpgp.program",
        "gpg.ssh.program",
        "gpg.ssh.defaultkeycommand",
        "sequence.editor",
        "include.path",
        "web.browser",
        "help.browser",
        "sendemail.sendmailcmd",
        "uploadpack.packobjectshook",
    }
)

_DANGEROUS_GIT_CONFIG_SECTIONS: frozenset[str] = frozenset(
    {
        "pager",
        "alias",
        "credential",
        "include",
        "includeif",
        "submodule",
        "difftool",
        "mergetool",
        "guitool",
        "man",
        "fsmonitor",
        "protocol",
    }
)


def default_user_config_path() -> Path:
    return Path.home() / ".maverick" / "config.toml"


def _read_readonly_setting_from_toml(path: Path) -> tuple[bool | None, str | None]:
    """Read ``auto_allow_read_only_commands`` (or ``[permissions]`` table) from ``path``."""
    if not path.is_file():
        return None, None
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        return None, f"Ignoring invalid config file '{path}': {exc}"
    if not isinstance(data, dict):
        return None, None
    raw: Any = data.get("auto_allow_read_only_commands")
    if raw is None:
        raw = data.get("read_only_commands")
    if raw is None and isinstance(data.get("permissions"), dict):
        perm_tbl = data["permissions"]
        raw = perm_tbl.get("auto_allow_read_only_commands")
        if raw is None:
            raw = perm_tbl.get("read_only_commands")
    if raw is None:
        return None, None
    if isinstance(raw, bool):
        return raw, None
    return (
        None,
        f"Ignoring non-boolean auto_allow_read_only_commands in '{path}' (got {raw!r}).",
    )


def load_read_only_commands_setting(
    workspace_root: Path | None = None,
    *,
    user_config_path: Path | None = None,
) -> tuple[bool, list[str]]:
    """Resolve effective ``auto_allow_read_only_commands`` setting (default True).

    Security rule (M49): a project's ``.maverick/config.toml`` can ONLY turn the
    read-only rule OFF (``false``); it can NEVER turn it ON when the user turned it off.
    """
    warnings: list[str] = []
    u_path = (
        user_config_path if user_config_path is not None else default_user_config_path()
    )
    user_val, u_warn = _read_readonly_setting_from_toml(u_path)
    if u_warn:
        warnings.append(u_warn)
    effective = True if user_val is None else user_val

    if workspace_root is not None:
        p_path = workspace_root.expanduser().resolve() / ".maverick" / "config.toml"
        proj_val, p_warn = _read_readonly_setting_from_toml(p_path)
        if p_warn:
            warnings.append(p_warn)
        if proj_val is False:
            effective = False
        elif proj_val is True and not effective:
            warnings.append(
                f"Project config '{p_path}' attempted to enable auto_allow_read_only_commands, "
                "which is disabled in user config; keeping it off."
            )

    return effective, warnings


@dataclass(frozen=True)
class _Tok:
    text: str
    quoted: bool
    has_unquoted_glob: bool = False


class _UnsafeSyntaxError(Exception):
    """Raised whenever the command contains syntax the strict parser refuses."""


def _is_word_sep(ch: str) -> bool:
    """Bash word splitting uses ONLY ASCII space and tab; all other whitespace asks."""
    return ch in {" ", "\t"}


def _contains_forbidden_chars(text: str) -> str | None:
    """Return a reason if ``text`` contains variables, backticks, control chars, or non-ASCII whitespace."""
    for ch in text:
        if ch in {"$", "`"}:
            return f"forbidden character {ch!r}"
        code = ord(ch)
        if (code < 0x20 and ch != "\t") or code == 0x7F or (0x80 <= code <= 0x9F):
            return f"control character {ch!r} not allowed"
        if ch.isspace() and ch not in {" ", "\t"}:
            return f"unsupported whitespace {ch!r} not allowed"
    return None


def _tokenize_segment(segment: str) -> list[_Tok]:
    """Strictly tokenize a single pipeline segment, failing closed on any unusual quoting."""
    tokens: list[_Tok] = []
    i = 0
    n = len(segment)
    while i < n:
        while i < n and _is_word_sep(segment[i]):
            i += 1
        if i >= n:
            break
        ch = segment[i]
        if ch in {"'", '"'}:
            quote = ch
            i += 1
            buf: list[str] = []
            closed = False
            while i < n:
                c = segment[i]
                if quote == '"' and c == "\\":
                    if i + 1 >= n:
                        raise _UnsafeSyntaxError("trailing backslash in double quotes")
                    nxt = segment[i + 1]
                    if nxt in {'"', "\\"}:
                        buf.append(nxt)
                        i += 2
                        continue
                    raise _UnsafeSyntaxError(
                        "unusual backslash escape in double quotes"
                    )
                if c == quote:
                    closed = True
                    i += 1
                    break
                buf.append(c)
                i += 1
            if not closed:
                raise _UnsafeSyntaxError("unclosed quote")
            # Reject adjacent mixed quoting (e.g. 'ls'"foo" or 'a'b)
            if i < n and not _is_word_sep(segment[i]):
                raise _UnsafeSyntaxError("unusual adjacent quoting")
            tokens.append(_Tok(text="".join(buf), quoted=True, has_unquoted_glob=False))
            continue

        # Unquoted token
        buf = []
        has_unquoted_glob = False
        while i < n and not _is_word_sep(segment[i]):
            c = segment[i]
            if c in {"'", '"'}:
                # Reject mid-token quotes except safe `--flag="val"` / `--flag='val'`
                if buf and buf[-1] == "=" and "".join(buf).startswith("--"):
                    quote = c
                    i += 1
                    closed = False
                    while i < n:
                        qc = segment[i]
                        if quote == '"' and qc == "\\":
                            raise _UnsafeSyntaxError("escape inside flag value")
                        if qc == quote:
                            closed = True
                            i += 1
                            break
                        buf.append(qc)
                        i += 1
                    if not closed:
                        raise _UnsafeSyntaxError("unclosed quote in flag value")
                    if i < n and not _is_word_sep(segment[i]):
                        raise _UnsafeSyntaxError(
                            "trailing text after quoted flag value"
                        )
                    tokens.append(
                        _Tok(
                            text="".join(buf),
                            quoted=True,
                            has_unquoted_glob=has_unquoted_glob,
                        )
                    )
                    buf = []
                    has_unquoted_glob = False
                    break
                raise _UnsafeSyntaxError("unusual mid-token quoting")
            if c == "\\":
                # Allow ONLY standalone `\;` (find -exec terminator)
                if (
                    not buf
                    and i + 1 < n
                    and segment[i + 1] == ";"
                    and (i + 2 >= n or _is_word_sep(segment[i + 2]))
                ):
                    tokens.append(_Tok(text=";", quoted=False, has_unquoted_glob=False))
                    i += 2
                    buf = []
                    has_unquoted_glob = False
                    break
                raise _UnsafeSyntaxError("unquoted backslash escape")
            if c in _UNQUOTED_GLOB_CHARS:
                has_unquoted_glob = True
            buf.append(c)
            i += 1
        if buf:
            tokens.append(
                _Tok(
                    text="".join(buf),
                    quoted=False,
                    has_unquoted_glob=has_unquoted_glob,
                )
            )
    return tokens


def _split_clauses_and_pipes(command: str) -> list[list[list[_Tok]]]:
    """Split ``command`` on unquoted ``&&``, ``;``, and ``|`` only, rejecting all other shell syntax."""
    if not command or not command.strip(" \t"):
        raise _UnsafeSyntaxError("empty command")
    bad = _contains_forbidden_chars(command)
    if bad is not None:
        raise _UnsafeSyntaxError(bad)

    clauses: list[list[str]] = []
    current_clause: list[str] = []
    buf: list[str] = []

    def flush_seg() -> None:
        seg = "".join(buf).strip(" \t")
        buf.clear()
        if not seg:
            raise _UnsafeSyntaxError("empty pipeline segment")
        current_clause.append(seg)

    def flush_clause() -> None:
        flush_seg()
        clauses.append(list(current_clause))
        current_clause.clear()

    i = 0
    n = len(command)
    in_single = False
    in_double = False

    while i < n:
        ch = command[i]
        if in_single:
            buf.append(ch)
            if ch == "'":
                in_single = False
            i += 1
            continue
        if in_double:
            if ch == "\\":
                if i + 1 >= n:
                    raise _UnsafeSyntaxError("trailing backslash")
                buf.append(ch)
                buf.append(command[i + 1])
                i += 2
                continue
            buf.append(ch)
            if ch == '"':
                in_double = False
            i += 1
            continue

        # Outside quotes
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
        if ch == "\\":
            # Only allow `\;` for find -exec terminator
            if i + 1 < n and command[i + 1] == ";":
                buf.append("\\;")
                i += 2
                continue
            raise _UnsafeSyntaxError("unquoted backslash")
        if ch == ";":
            if i + 1 < n and command[i + 1] == ";":
                raise _UnsafeSyntaxError("unsupported ;; operator")
            flush_clause()
            i += 1
            continue
        if ch in {"<", "(", ")", "`"}:
            raise _UnsafeSyntaxError(f"unsupported shell operator {ch!r}")
        if ch in {"{", "}"}:
            # Allow `{}` ONLY as exact two-char token (for `find -exec ls {} +`)
            if ch == "{" and i + 1 < n and command[i + 1] == "}":
                prev_ok = i == 0 or _is_word_sep(command[i - 1])
                next_ok = i + 2 >= n or _is_word_sep(command[i + 2])
                if prev_ok and next_ok:
                    buf.append("{}")
                    i += 2
                    continue
            raise _UnsafeSyntaxError(f"unsupported brace operator {ch!r}")
        if ch == "#":
            if not buf or _is_word_sep(buf[-1]):
                raise _UnsafeSyntaxError("shell comments not auto-allowed")
            buf.append(ch)
            i += 1
            continue
        if ch == "&":
            if i + 1 < n and command[i + 1] == "&":
                if i + 2 < n and command[i + 2] == "&":
                    raise _UnsafeSyntaxError("invalid &&& operator")
                flush_clause()
                i += 2
                continue
            # Allow exact `2>&1` redirection (F173)
            if (
                len(buf) >= 2
                and buf[-1] == ">"
                and buf[-2] == "2"
                and (len(buf) == 2 or _is_word_sep(buf[-3]))
                and i + 1 < n
                and command[i + 1] == "1"
                and (
                    i + 2 >= n
                    or _is_word_sep(command[i + 2])
                    or command[i + 2] in {"|", ";", "&"}
                )
            ):
                buf.append("&")
                i += 1
                continue
            # Allow `&>/dev/null` only; reject standalone `&` and all other `>&` / `<&`
            if i + 1 < n and command[i + 1] == ">":
                buf.append(ch)
                i += 1
                continue
            raise _UnsafeSyntaxError("background or fd-duplication & operator")
        if ch == "|":
            if i + 1 < n and command[i + 1] in {"|", "&"}:
                raise _UnsafeSyntaxError("|| or |& not allowed")
            flush_seg()
            i += 1
            continue
        buf.append(ch)
        i += 1

    if in_single or in_double:
        raise _UnsafeSyntaxError("unclosed quote")

    flush_clause()

    parsed: list[list[list[_Tok]]] = []
    for clause in clauses:
        segs: list[list[_Tok]] = []
        for seg in clause:
            toks = _tokenize_segment(seg)
            if not toks:
                raise _UnsafeSyntaxError("empty command segment")
            segs.append(toks)
        parsed.append(segs)
    return parsed


def _strip_devnull_redirects(tokens: list[_Tok]) -> list[_Tok]:
    """Allow ONLY output redirection to ``/dev/null`` and ``2>&1``; reject every other ``>``."""
    out: list[_Tok] = []
    i = 0
    n = len(tokens)
    while i < n:
        tok = tokens[i]
        if not tok.quoted and ">" in tok.text:
            if tok.text in {
                ">/dev/null",
                "1>/dev/null",
                "2>/dev/null",
                "&>/dev/null",
                "2>&1",
            }:
                i += 1
                continue
            if (
                tok.text in {">", "1>", "2>", "&>"}
                and i + 1 < n
                and tokens[i + 1].text == "/dev/null"
            ):
                i += 2
                continue
            raise _UnsafeSyntaxError(f"disallowed redirection {tok.text!r}")
        out.append(tok)
        i += 1
    return out


def _is_trusted_system_binary(
    prog: str, *, workspace_root: Path, project_root: Path, base_dir: Path | None = None
) -> bool:
    """Ensure ``prog`` resolves to a system binary and NOT a program inside the project."""
    if not prog or "/" in prog or "\\" in prog:
        return False
    if prog not in READ_ONLY_NON_GIT_COMMAND_NAMES and prog != "git":
        return False

    ws_real = Path(os.path.realpath(str(workspace_root)))
    proj_real = Path(os.path.realpath(str(project_root)))
    base_real = (
        Path(os.path.realpath(str(base_dir))) if base_dir is not None else ws_real
    )

    def _is_inside_project(candidate: Path) -> bool:
        try:
            real_c = Path(os.path.realpath(str(candidate)))
            return real_c.is_relative_to(ws_real) or real_c.is_relative_to(proj_real)
        except OSError:
            return True

    # Check PATH entries for relative entries ('.' / '') or project directories containing `prog`.
    raw_path = os.environ.get("PATH", "")
    for entry in raw_path.split(os.pathsep):
        if entry in {"", "."}:
            # Relative PATH entry could execute a file inside workspace_root or base_dir!
            if (
                (ws_real / prog).exists()
                or (proj_real / prog).exists()
                or (base_real / prog).exists()
            ):
                return False
            continue
        entry_dir = Path(entry)
        if _is_inside_project(entry_dir) and (entry_dir / prog).exists():
            return False

    resolved = shutil.which(prog)
    if resolved is None:
        return False
    return not _is_inside_project(Path(resolved))


def _is_secret_path(raw_path: str, real_path: Path, ws_real: Path) -> bool:
    """Return True if ``raw_path`` or ``real_path`` refers to a secret/protected path."""
    # Check both raw parts and resolved relative parts.
    candidates_parts: list[tuple[str, ...]] = [Path(raw_path).parts]
    try:
        candidates_parts.append(real_path.relative_to(ws_real).parts)
    except ValueError:
        candidates_parts.append(real_path.parts)

    for parts in candidates_parts:
        for part in parts:
            low = part.lower()
            if low in _SECRET_DIR_NAMES:
                return True
        if parts:
            base = parts[-1].lower()
            if base in _SECRET_EXACT_NAMES:
                return True
            if base.startswith(".env") or base.endswith(".env") or ".env." in base:
                return True
            if base.startswith("service-account") and base.endswith(".json"):
                return True
            if any(base.endswith(suf) for suf in _SECRET_SUFFIXES):
                return True
    return False


def _validate_path_arg(
    tok: _Tok,
    *,
    base_dir: Path,
    ws_real: Path,
    must_not_be_secret: bool = False,
    must_be_regular_file: bool = False,
) -> Path | None:
    """Validate that a path argument stays inside the project (following symlinks)."""
    raw = tok.text
    if not raw or raw == "-" or raw.startswith("~"):
        return None
    if not tok.quoted and any(ch in _GLOB_CHARS for ch in raw):
        return None
    # Even inside quotes, refuse glob chars for file-content commands so no hidden expansion occurs.
    if must_not_be_secret and any(ch in _GLOB_CHARS for ch in raw):
        return None

    cand = Path(raw)
    full = cand if cand.is_absolute() else (base_dir / cand)
    try:
        real_full = Path(os.path.realpath(str(full)))
    except OSError:
        return None
    if not real_full.is_relative_to(ws_real):
        return None

    # Also verify lexical normalization does not escape via symlinks on parent dirs
    try:
        if not full.resolve(strict=False).is_relative_to(ws_real):
            return None
    except OSError:
        return None

    if must_not_be_secret and _is_secret_path(raw, real_full, ws_real):
        return None

    if must_be_regular_file:
        if real_full.is_dir():
            return None
        # If it exists, must be a regular file (not fifo/device/socket)
        if real_full.exists() and not real_full.is_file():
            return None

    return real_full


def _check_short_flags(
    flag_str: str,
    *,
    allowed_no_arg: frozenset[str],
    allowed_with_arg: frozenset[str] = frozenset(),
) -> tuple[bool, str | None]:
    """Validate a short-flag cluster like ``-lhS`` or ``-n20`` or ``-n`` (needing next token).

    Returns ``(ok, pending_val_flag_char_or_none)``.
    """
    if len(flag_str) < 2 or not flag_str.startswith("-") or flag_str.startswith("--"):
        return False, None
    chars = flag_str[1:]
    for idx, ch in enumerate(chars):
        if ch in allowed_no_arg:
            continue
        if ch in allowed_with_arg:
            # Either rest of cluster is the attached argument, or next token is the argument.
            if idx + 1 < len(chars):
                return True, None
            return True, ch
        return False, None
    return True, None


def _is_int_arg(val: str, *, allow_sign: bool = False) -> bool:
    if not val:
        return False
    if allow_sign and val[0] in {"+", "-"}:
        return val[1:].isdigit()
    return val.isdigit()


def _validate_pwd(args: list[_Tok]) -> bool:
    for tok in args:
        if tok.text not in {"-L", "-P"}:
            return False
    return True


def _validate_ls_du_glob_arg(
    tok: _Tok,
    *,
    base_dir: Path,
    ws_real: Path,
) -> bool:
    """F173: expand a wildcard argument for ``ls``/``du`` after a folder name and check every result.

    Only allowed when:
    - a real named folder precedes the first wildcard char (e.g. ``editors/*``, ``src/*.py``;
      bare ``*`` or ``./*`` without a folder name asks),
    - there is no ``**`` or ``..`` or ``~``,
    - the folder itself resolves inside ``ws_real``, and
    - EVERY expanded match stays inside ``ws_real`` after following symlinks.
    """
    raw = tok.text
    if not raw or not tok.has_unquoted_glob or raw.startswith(("-", "~")):
        return False
    if "**" in raw:
        return False
    if ".." in raw.split("/"):
        return False

    glob_positions = [raw.index(c) for c in _UNQUOTED_GLOB_CHARS if c in raw]
    if not glob_positions:
        return False
    first_glob = min(glob_positions)
    slash_idx = raw.rfind("/", 0, first_glob)
    if slash_idx == -1:
        return False

    dir_part = raw[:slash_idx]
    pattern_part = raw[slash_idx + 1 :]
    if not dir_part or not pattern_part:
        return False

    # Require a named folder component (not just `.` or `./` or `/`).
    if raw.startswith("/"):
        dir_cand = Path(dir_part)
        full_dir = dir_cand
    else:
        named_parts = [p for p in dir_part.split("/") if p and p != "."]
        if not named_parts:
            return False
        full_dir = base_dir / Path(dir_part)

    try:
        real_dir = Path(os.path.realpath(str(full_dir)))
        resolved_dir = full_dir.resolve(strict=False)
    except OSError:
        return False
    if not real_dir.is_relative_to(ws_real) or not resolved_dir.is_relative_to(ws_real):
        return False
    if not real_dir.is_dir():
        return False

    dir_only = pattern_part.endswith("/")
    if pattern_part.endswith("//"):
        return False
    trimmed_pat = pattern_part[:-1] if dir_only else pattern_part
    if not trimmed_pat:
        return False
    segments = trimmed_pat.split("/")
    if any(not seg or seg in {".", ".."} for seg in segments):
        return False

    current_paths: list[Path] = [real_dir]
    total_checked = 0
    max_entries = 2000

    for seg_idx, seg in enumerate(segments):
        is_last = seg_idx == len(segments) - 1
        next_paths: list[Path] = []
        seg_has_glob = any(c in _UNQUOTED_GLOB_CHARS for c in seg)
        if "[" in seg and (
            "[^" in seg
            or "[:" in seg
            or "[." in seg
            or "[=" in seg
            or "]" not in seg
            or seg.index("]") < seg.index("[")
        ):
            return False
        for parent in current_paths:
            if not parent.is_dir():
                continue
            if seg_has_glob:
                try:
                    with os.scandir(parent) as it:
                        for entry in it:
                            name = entry.name
                            if name.startswith(".") and not seg.startswith("."):
                                continue
                            if not fnmatch.fnmatchcase(name, seg):
                                continue
                            if is_last and dir_only:
                                try:
                                    if not os.path.isdir(entry.path):
                                        continue
                                except OSError:
                                    return False
                            if _contains_forbidden_chars(name) is not None:
                                return False
                            try:
                                real_entry = Path(os.path.realpath(entry.path))
                            except OSError:
                                return False
                            if not real_entry.is_relative_to(ws_real):
                                return False
                            total_checked += 1
                            if total_checked > max_entries:
                                return False
                            next_paths.append(Path(entry.path))
                except OSError:
                    return False
            else:
                child = parent / seg
                if child.exists() or child.is_symlink():
                    try:
                        real_child = Path(os.path.realpath(str(child)))
                    except OSError:
                        return False
                    if not real_child.is_relative_to(ws_real):
                        return False
                    if is_last and dir_only and not real_child.is_dir():
                        continue
                    next_paths.append(child)
        current_paths = next_paths

    return True


def _validate_ls(
    args: list[_Tok],
    *,
    base_dir: Path,
    ws_real: Path,
    allow_find_placeholder: bool = False,
) -> bool:
    allowed_short = frozenset("aAlhStrR1dFpiskmngGocuUvB")
    allowed_long = frozenset(
        {
            "--all",
            "--almost-all",
            "--human-readable",
            "--reverse",
            "--recursive",
            "--directory",
            "--classify",
            "--no-group",
            "--numeric-uid-gid",
            "--size",
            "--color",
            "--color=never",
            "--color=auto",
            "--color=always",
            "--group-directories-first",
            "--full-time",
        }
    )
    end_opts = False
    for tok in args:
        if not end_opts and tok.text == "--":
            end_opts = True
            continue
        if not end_opts and tok.text.startswith("-") and tok.text != "-":
            if tok.has_unquoted_glob:
                return False
            if tok.text.startswith("--"):
                if tok.text not in allowed_long:
                    return False
                continue
            ok, pending = _check_short_flags(tok.text, allowed_no_arg=allowed_short)
            if not ok or pending is not None:
                return False
            continue
        if allow_find_placeholder and tok.text == "{}":
            continue
        if tok.has_unquoted_glob:
            if allow_find_placeholder:
                return False
            if not _validate_ls_du_glob_arg(tok, base_dir=base_dir, ws_real=ws_real):
                return False
            continue
        if _validate_path_arg(tok, base_dir=base_dir, ws_real=ws_real) is None:
            return False
    return True


def _validate_du(args: list[_Tok], *, base_dir: Path, ws_real: Path) -> bool:
    allowed_short = frozenset("shackmgbx0")
    allowed_short_val = frozenset("dI")
    allowed_long = frozenset(
        {
            "--summarize",
            "--human-readable",
            "--all",
            "--total",
            "--bytes",
            "--one-file-system",
            "--apparent-size",
        }
    )
    end_opts = False
    i = 0
    while i < len(args):
        tok = args[i]
        if not end_opts and tok.text == "--":
            end_opts = True
            i += 1
            continue
        if not end_opts and tok.text.startswith("-") and tok.text != "-":
            if tok.has_unquoted_glob:
                return False
            if tok.text.startswith("--"):
                if tok.text in allowed_long:
                    i += 1
                    continue
                if tok.text == "--max-depth":
                    if (
                        i + 1 >= len(args)
                        or args[i + 1].has_unquoted_glob
                        or not _is_int_arg(args[i + 1].text)
                    ):
                        return False
                    i += 2
                    continue
                if tok.text.startswith("--max-depth="):
                    if not _is_int_arg(tok.text.split("=", 1)[1]):
                        return False
                    i += 1
                    continue
                if tok.text == "--exclude":
                    if i + 1 >= len(args) or args[i + 1].has_unquoted_glob:
                        return False
                    i += 2
                    continue
                if tok.text.startswith("--exclude="):
                    i += 1
                    continue
                return False
            ok, pending = _check_short_flags(
                tok.text,
                allowed_no_arg=allowed_short,
                allowed_with_arg=allowed_short_val,
            )
            if not ok:
                return False
            if pending is not None:
                if i + 1 >= len(args) or args[i + 1].has_unquoted_glob:
                    return False
                if pending == "d" and not _is_int_arg(args[i + 1].text):
                    return False
                i += 2
                continue
            # Handle attached -d1
            if "d" in tok.text[1:]:
                d_idx = tok.text.index("d")
                if not _is_int_arg(tok.text[d_idx + 1 :]):
                    return False
            i += 1
            continue
        if tok.has_unquoted_glob:
            if not _validate_ls_du_glob_arg(tok, base_dir=base_dir, ws_real=ws_real):
                return False
            i += 1
            continue
        if _validate_path_arg(tok, base_dir=base_dir, ws_real=ws_real) is None:
            return False
        i += 1
    return True


def _validate_wc(
    args: list[_Tok],
    *,
    base_dir: Path,
    ws_real: Path,
    allow_find_placeholder: bool = False,
) -> bool:
    allowed_short = frozenset("lwcmL")
    allowed_long = frozenset(
        {"--lines", "--words", "--bytes", "--chars", "--max-line-length"}
    )
    end_opts = False
    for tok in args:
        if not end_opts and tok.text == "--":
            end_opts = True
            continue
        if not end_opts and tok.text.startswith("-") and tok.text != "-":
            if tok.text.startswith("--"):
                if tok.text not in allowed_long:
                    return False
                continue
            ok, pending = _check_short_flags(tok.text, allowed_no_arg=allowed_short)
            if not ok or pending is not None:
                return False
            continue
        if allow_find_placeholder and tok.text == "{}":
            continue
        if (
            _validate_path_arg(
                tok,
                base_dir=base_dir,
                ws_real=ws_real,
                must_not_be_secret=True,
                must_be_regular_file=True,
            )
            is None
        ):
            return False
    return True


def _validate_stat(args: list[_Tok], *, base_dir: Path, ws_real: Path) -> bool:
    allowed_short = frozenset("xstr")
    allowed_short_val = frozenset("fc")
    end_opts = False
    path_count = 0
    i = 0
    while i < len(args):
        tok = args[i]
        if not end_opts and tok.text == "--":
            end_opts = True
            i += 1
            continue
        if not end_opts and tok.text.startswith("-") and tok.text != "-":
            if tok.text.startswith("--"):
                if tok.text == "--terse":
                    i += 1
                    continue
                if tok.text.startswith(("--format=", "--printf=")):
                    i += 1
                    continue
                if tok.text in {"--format", "--printf"}:
                    if i + 1 >= len(args):
                        return False
                    i += 2
                    continue
                return False
            ok, pending = _check_short_flags(
                tok.text,
                allowed_no_arg=allowed_short,
                allowed_with_arg=allowed_short_val,
            )
            if not ok:
                return False
            if pending is not None:
                if i + 1 >= len(args):
                    return False
                i += 2
                continue
            i += 1
            continue
        if _validate_path_arg(tok, base_dir=base_dir, ws_real=ws_real) is None:
            return False
        path_count += 1
        i += 1
    return path_count >= 1


def _validate_file(args: list[_Tok], *, base_dir: Path, ws_real: Path) -> bool:
    allowed_short = frozenset("biIp")
    allowed_long = frozenset({"--brief", "--mime", "--mime-type", "--mime-encoding"})
    end_opts = False
    path_count = 0
    for tok in args:
        if not end_opts and tok.text == "--":
            end_opts = True
            continue
        if not end_opts and tok.text.startswith("-") and tok.text != "-":
            if tok.text.startswith("--"):
                if tok.text not in allowed_long:
                    return False
                continue
            ok, pending = _check_short_flags(tok.text, allowed_no_arg=allowed_short)
            if not ok or pending is not None:
                return False
            continue
        if (
            _validate_path_arg(
                tok,
                base_dir=base_dir,
                ws_real=ws_real,
                must_not_be_secret=True,
            )
            is None
        ):
            return False
        path_count += 1
    return path_count >= 1


def _validate_sort(
    args: list[_Tok], *, base_dir: Path, ws_real: Path, has_stdin: bool
) -> bool:
    allowed_short = frozenset("rnhufbdiMVgszcC")
    allowed_short_val = frozenset("kt")
    allowed_long = frozenset(
        {
            "--reverse",
            "--numeric-sort",
            "--human-numeric-sort",
            "--unique",
            "--ignore-case",
            "--ignore-leading-blanks",
            "--version-sort",
            "--stable",
            "--check",
        }
    )
    end_opts = False
    path_count = 0
    i = 0
    while i < len(args):
        tok = args[i]
        if not end_opts and tok.text == "--":
            end_opts = True
            i += 1
            continue
        if not end_opts and tok.text.startswith("-") and tok.text != "-":
            if tok.text.startswith("--"):
                if tok.text in allowed_long:
                    i += 1
                    continue
                if tok.text in {"--key", "--field-separator"}:
                    if i + 1 >= len(args):
                        return False
                    i += 2
                    continue
                if tok.text.startswith(("--key=", "--field-separator=")):
                    i += 1
                    continue
                return False
            ok, pending = _check_short_flags(
                tok.text,
                allowed_no_arg=allowed_short,
                allowed_with_arg=allowed_short_val,
            )
            if not ok:
                return False
            if pending is not None:
                if i + 1 >= len(args):
                    return False
                i += 2
                continue
            i += 1
            continue
        if (
            _validate_path_arg(
                tok,
                base_dir=base_dir,
                ws_real=ws_real,
                must_not_be_secret=True,
                must_be_regular_file=True,
            )
            is None
        ):
            return False
        path_count += 1
        i += 1
    return has_stdin or path_count >= 1


def _validate_uniq(
    args: list[_Tok], *, base_dir: Path, ws_real: Path, has_stdin: bool
) -> bool:
    allowed_short = frozenset("cdDui")
    allowed_short_val = frozenset("fsw")
    allowed_long = frozenset({"--count", "--repeated", "--unique", "--ignore-case"})
    end_opts = False
    path_count = 0
    i = 0
    while i < len(args):
        tok = args[i]
        if not end_opts and tok.text == "--":
            end_opts = True
            i += 1
            continue
        if not end_opts and tok.text.startswith("-") and tok.text != "-":
            if tok.text.startswith("--"):
                if tok.text in allowed_long:
                    i += 1
                    continue
                if tok.text in {"--skip-fields", "--skip-chars", "--check-chars"}:
                    if i + 1 >= len(args) or not _is_int_arg(args[i + 1].text):
                        return False
                    i += 2
                    continue
                if tok.text.startswith(
                    ("--skip-fields=", "--skip-chars=", "--check-chars=")
                ):
                    if not _is_int_arg(tok.text.split("=", 1)[1]):
                        return False
                    i += 1
                    continue
                return False
            ok, pending = _check_short_flags(
                tok.text,
                allowed_no_arg=allowed_short,
                allowed_with_arg=allowed_short_val,
            )
            if not ok:
                return False
            if pending is not None:
                if i + 1 >= len(args) or not _is_int_arg(args[i + 1].text):
                    return False
                i += 2
                continue
            i += 1
            continue
        if (
            _validate_path_arg(
                tok,
                base_dir=base_dir,
                ws_real=ws_real,
                must_not_be_secret=True,
                must_be_regular_file=True,
            )
            is None
        ):
            return False
        path_count += 1
        # A 2nd positional arg to `uniq` is an OUTPUT file! Never allow > 1 positional arg.
        if path_count > 1:
            return False
        i += 1
    return has_stdin or path_count == 1


def _validate_head_or_tail(
    args: list[_Tok], *, base_dir: Path, ws_real: Path, has_stdin: bool
) -> bool:
    allowed_short = frozenset("qv")
    allowed_short_val = frozenset("nc")
    allowed_long = frozenset({"--quiet", "--silent", "--verbose"})
    end_opts = False
    path_count = 0
    i = 0
    while i < len(args):
        tok = args[i]
        if not end_opts and tok.text == "--":
            end_opts = True
            i += 1
            continue
        if not end_opts and tok.text.startswith("-") and tok.text != "-":
            # Legacy numeric count: `-20`, `+20`? (only `-<digits>`)
            if len(tok.text) >= 2 and tok.text[1:].isdigit():
                i += 1
                continue
            if tok.text.startswith("--"):
                if tok.text in allowed_long:
                    i += 1
                    continue
                if tok.text in {"--lines", "--bytes"}:
                    if i + 1 >= len(args) or not _is_int_arg(
                        args[i + 1].text, allow_sign=True
                    ):
                        return False
                    i += 2
                    continue
                if tok.text.startswith(("--lines=", "--bytes=")):
                    if not _is_int_arg(tok.text.split("=", 1)[1], allow_sign=True):
                        return False
                    i += 1
                    continue
                return False
            ok, pending = _check_short_flags(
                tok.text,
                allowed_no_arg=allowed_short,
                allowed_with_arg=allowed_short_val,
            )
            if not ok:
                return False
            if pending is not None:
                if i + 1 >= len(args) or not _is_int_arg(
                    args[i + 1].text, allow_sign=True
                ):
                    return False
                i += 2
                continue
            # Attached `-n20` or `-c100`
            for ch in ("n", "c"):
                if ch in tok.text[1:]:
                    idx_c = tok.text.index(ch)
                    if not _is_int_arg(tok.text[idx_c + 1 :], allow_sign=True):
                        return False
            i += 1
            continue
        if (
            _validate_path_arg(
                tok,
                base_dir=base_dir,
                ws_real=ws_real,
                must_not_be_secret=True,
                must_be_regular_file=True,
            )
            is None
        ):
            return False
        path_count += 1
        i += 1
    return has_stdin or path_count >= 1


def _validate_cat(
    args: list[_Tok], *, base_dir: Path, ws_real: Path, has_stdin: bool
) -> bool:
    allowed_short = frozenset("nbsETAvte")
    allowed_long = frozenset(
        {
            "--number",
            "--number-nonblank",
            "--squeeze-blank",
            "--show-ends",
            "--show-tabs",
            "--show-all",
        }
    )
    end_opts = False
    path_count = 0
    for tok in args:
        if not end_opts and tok.text == "--":
            end_opts = True
            continue
        if not end_opts and tok.text.startswith("-") and tok.text != "-":
            if tok.text.startswith("--"):
                if tok.text not in allowed_long:
                    return False
                continue
            ok, pending = _check_short_flags(tok.text, allowed_no_arg=allowed_short)
            if not ok or pending is not None:
                return False
            continue
        if (
            _validate_path_arg(
                tok,
                base_dir=base_dir,
                ws_real=ws_real,
                must_not_be_secret=True,
                must_be_regular_file=True,
            )
            is None
        ):
            return False
        path_count += 1
    return has_stdin or path_count >= 1


def _validate_grep(
    args: list[_Tok], *, base_dir: Path, ws_real: Path, has_stdin: bool
) -> bool:
    # Recursive/whole-folder flags (-r, -R, --recursive, -d, --directories, -f, --file)
    # are intentionally NOT in the allowlist -> always ask!
    allowed_short = frozenset("ivnclLwxFEoqshHaI")
    allowed_short_val = frozenset("emABC")
    allowed_long = frozenset(
        {
            "--ignore-case",
            "--invert-match",
            "--line-number",
            "--count",
            "--files-with-matches",
            "--files-without-match",
            "--word-regexp",
            "--line-regexp",
            "--fixed-strings",
            "--extended-regexp",
            "--only-matching",
            "--quiet",
            "--silent",
            "--no-messages",
            "--no-filename",
            "--with-filename",
            "--color",
            "--color=never",
            "--color=auto",
            "--color=always",
        }
    )
    end_opts = False
    has_explicit_pattern = False
    positionals: list[_Tok] = []
    i = 0
    while i < len(args):
        tok = args[i]
        if not end_opts and tok.text == "--":
            end_opts = True
            i += 1
            continue
        if not end_opts and tok.text.startswith("-") and tok.text != "-":
            if tok.text.startswith("--"):
                if tok.text in allowed_long:
                    i += 1
                    continue
                if tok.text == "--regexp":
                    if i + 1 >= len(args):
                        return False
                    has_explicit_pattern = True
                    i += 2
                    continue
                if tok.text.startswith("--regexp="):
                    has_explicit_pattern = True
                    i += 1
                    continue
                if tok.text in {
                    "--max-count",
                    "--after-context",
                    "--before-context",
                    "--context",
                }:
                    if i + 1 >= len(args) or not _is_int_arg(args[i + 1].text):
                        return False
                    i += 2
                    continue
                if tok.text.startswith(
                    (
                        "--max-count=",
                        "--after-context=",
                        "--before-context=",
                        "--context=",
                    )
                ):
                    if not _is_int_arg(tok.text.split("=", 1)[1]):
                        return False
                    i += 1
                    continue
                return False
            ok, pending = _check_short_flags(
                tok.text,
                allowed_no_arg=allowed_short,
                allowed_with_arg=allowed_short_val,
            )
            if not ok:
                return False
            if "e" in tok.text[1:]:
                has_explicit_pattern = True
            if pending is not None:
                if i + 1 >= len(args):
                    return False
                if pending in {"m", "A", "B", "C"} and not _is_int_arg(
                    args[i + 1].text
                ):
                    return False
                i += 2
                continue
            for num_ch in ("m", "A", "B", "C"):
                if num_ch in tok.text[1:]:
                    idx_c = tok.text.index(num_ch)
                    if not _is_int_arg(tok.text[idx_c + 1 :]):
                        return False
            i += 1
            continue
        positionals.append(tok)
        i += 1

    if has_explicit_pattern:
        file_args = positionals
    else:
        if not positionals:
            return False
        file_args = positionals[1:]

    if not file_args:
        return has_stdin

    for ftok in file_args:
        if (
            _validate_path_arg(
                ftok,
                base_dir=base_dir,
                ws_real=ws_real,
                must_not_be_secret=True,
                must_be_regular_file=True,
            )
            is None
        ):
            return False
    return True


def _validate_find(
    args: list[_Tok],
    *,
    base_dir: Path,
    ws_real: Path,
    workspace_root: Path,
    project_root: Path,
) -> bool:
    zero_arg_primaries = frozenset(
        {
            "-print",
            "-print0",
            "-ls",
            "-prune",
            "-depth",
            "-mount",
            "-xdev",
            "-empty",
            "-readable",
            "-writable",
            "-executable",
            "-not",
            "!",
            "-a",
            "-and",
            "-o",
            "-or",
            "-true",
            "-false",
        }
    )
    one_arg_primaries = frozenset(
        {
            "-name",
            "-iname",
            "-path",
            "-ipath",
            "-wholename",
            "-iwholename",
            "-regex",
            "-iregex",
            "-type",
            "-maxdepth",
            "-mindepth",
            "-size",
            "-mtime",
            "-mmin",
            "-atime",
            "-amin",
            "-ctime",
            "-cmin",
            "-perm",
            "-links",
            "-printf",
        }
    )

    # 1. Leading search paths (before first `-...` or `!`).
    # Reject symlink-following flags `-L`, `-H` (we don't accept any pre-path flags!).
    i = 0
    while i < len(args) and not args[i].text.startswith("-") and args[i].text != "!":
        if _validate_path_arg(args[i], base_dir=base_dir, ws_real=ws_real) is None:
            return False
        i += 1

    # 2. Predicates / actions
    while i < len(args):
        tok = args[i]
        t = tok.text
        if t in zero_arg_primaries:
            i += 1
            continue
        if t in one_arg_primaries:
            if i + 1 >= len(args):
                return False
            val = args[i + 1].text
            if t in {"-maxdepth", "-mindepth"} and not _is_int_arg(val):
                return False
            i += 2
            continue
        if t == "-newer":
            if i + 1 >= len(args):
                return False
            if (
                _validate_path_arg(args[i + 1], base_dir=base_dir, ws_real=ws_real)
                is None
            ):
                return False
            i += 2
            continue
        if t == "-exec":
            # ONLY allow `-exec ls ... ;/+` or `-exec wc ... ;/+`
            end = i + 1
            while end < len(args) and args[end].text not in {";", "+"}:
                end += 1
            if end >= len(args):
                return False
            exec_toks = args[i + 1 : end]
            if not exec_toks:
                return False
            exec_prog = exec_toks[0].text
            if exec_prog not in {"ls", "wc"}:
                return False
            if not _is_trusted_system_binary(
                exec_prog,
                workspace_root=workspace_root,
                project_root=project_root,
                base_dir=base_dir,
            ):
                return False
            exec_args = exec_toks[1:]
            if exec_prog == "ls":
                if not _validate_ls(
                    exec_args,
                    base_dir=base_dir,
                    ws_real=ws_real,
                    allow_find_placeholder=True,
                ):
                    return False
            else:
                if not _validate_wc(
                    exec_args,
                    base_dir=base_dir,
                    ws_real=ws_real,
                    allow_find_placeholder=True,
                ):
                    return False
            i = end + 1
            continue
        # Anything else (-delete, -execdir, -ok, -fprint, -fprintf, unknown flags) -> ASK!
        return False

    return True


def _is_dangerous_git_config_entry(key: str, val: str) -> bool:
    """Return True if a local/worktree git config key can run a program, include config, or indicate bare/submodules."""
    full = key.strip().lower()
    if not full:
        return True
    segments = full.split(".")
    section = segments[0]
    leaf = segments[-1]
    if full == "core.bare" and val.strip().lower() in {"true", "1", "yes", "on"}:
        return True
    if full in _DANGEROUS_GIT_CONFIG_KEYS:
        return True
    if section in _DANGEROUS_GIT_CONFIG_SECTIONS:
        return True
    if section == "diff" and leaf in {
        "external",
        "textconv",
        "command",
        "cachetextconv",
    }:
        return True
    if section == "filter" and leaf in {"clean", "smudge", "process"}:
        return True
    if section == "merge" and leaf in {"driver", "tool"}:
        return True
    if section == "remote" and leaf in {
        "uploadpack",
        "receivepack",
        "proxy",
        "promisor",
        "partialclonefilter",
        "vcs",
    }:
        return True
    if section == "gpg" and leaf in {"program", "defaultkeycommand"}:
        return True
    return section == "browser" and leaf in {"cmd", "path"}


def _is_safe_git_repo_config(target_dir: Path, ws_real: Path) -> bool:
    """Verify via ``git config --list --show-scope --includes`` that Git won't run external programs.

    Fails closed (returns False) if:
    - ``target_dir`` is not a valid non-bare Git worktree (including bare repos or ``.git/``),
    - the project has submodules or ``target_dir`` is inside a submodule,
    - any ``local`` or ``worktree`` config entry can launch an external program or include files, or
    - invoking ``git`` fails or times out.
    """
    del ws_real
    if not target_dir.is_dir():
        return False
    git_bin = shutil.which("git")
    if not git_bin:
        return False
    env = {
        **os.environ,
        "GIT_PAGER": "cat",
        "GIT_TERMINAL_PROMPT": "0",
    }

    # 1. Inspect repo layout (bare repo, inside .git/, worktree root, common dir).
    try:
        rp = run_safe_git(
            [
                "--no-pager",
                "rev-parse",
                "--is-bare-repository",
                "--is-inside-git-dir",
                "--show-toplevel",
                "--git-common-dir",
            ],
            cwd=target_dir,
            timeout=5.0,
            text=True,
            check=False,
            env=env,
            git_bin=git_bin,
            inspect_filters=False,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    if rp.returncode != 0:
        return False
    rp_lines = [ln.strip() for ln in rp.stdout.splitlines()]
    if len(rp_lines) < 4:
        return False
    if rp_lines[0].lower() != "false" or rp_lines[1].lower() != "false":
        return False

    try:
        toplevel = Path(os.path.realpath(rp_lines[2]))
        raw_common = Path(rp_lines[3])
        common_dir = Path(
            os.path.realpath(
                str(
                    raw_common
                    if raw_common.is_absolute()
                    else (target_dir / raw_common)
                )
            )
        )
    except OSError:
        return False

    # 2. Refuse projects with submodules or running inside a submodule.
    if (toplevel / ".gitmodules").exists():
        return False
    modules_dir = common_dir / "modules"
    try:
        if modules_dir.is_dir() and any(modules_dir.iterdir()):
            return False
    except OSError:
        return False
    try:
        sp = run_safe_git(
            [
                "--no-pager",
                "rev-parse",
                "--show-superproject-working-tree",
            ],
            cwd=target_dir,
            timeout=5.0,
            text=True,
            check=False,
            env=env,
            git_bin=git_bin,
            inspect_filters=False,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    if sp.returncode != 0 or sp.stdout.strip():
        return False

    # 3. Inspect local and worktree config entries using Git's own parser.
    try:
        cfg_res = run_safe_git(
            [
                "--no-pager",
                "config",
                "--list",
                "--show-scope",
                "--includes",
                "-z",
            ],
            cwd=target_dir,
            timeout=5.0,
            text=False,
            check=False,
            env=env,
            git_bin=git_bin,
            inspect_filters=False,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    if cfg_res.returncode != 0:
        return False

    raw_parts = cfg_res.stdout.split(b"\x00")
    if raw_parts and raw_parts[-1] == b"":
        raw_parts = raw_parts[:-1]
    if len(raw_parts) % 2 != 0:
        return False
    for idx in range(0, len(raw_parts), 2):
        scope = raw_parts[idx].decode("utf-8", errors="replace").strip().lower()
        if scope not in {"local", "worktree"}:
            continue
        kv = raw_parts[idx + 1].decode("utf-8", errors="replace")
        if "\n" in kv:
            key, val = kv.split("\n", 1)
        else:
            key, val = kv, ""
        if _is_dangerous_git_config_entry(key, val):
            return False

    # 4. After the config check passes, refuse if the repository contains any nested
    #    gitlink repository (mode 160000) anywhere in the repo, even without .gitmodules.
    try:
        ls_res = run_safe_git(
            ["--no-pager", "ls-files", "--stage", "-z"],
            cwd=toplevel,
            timeout=5.0,
            text=False,
            check=False,
            env=env,
            git_bin=git_bin,
            inspect_filters=False,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    if ls_res.returncode != 0:
        return False
    for entry in ls_res.stdout.split(b"\x00"):
        if entry.startswith(b"160000 "):
            return False

    return True


def _check_git_path_component(
    path_str: str, *, git_dir: Path, ws_real: Path, check_secret: bool
) -> bool:
    """Validate a file path component extracted from a git argument or pathspec."""
    if not path_str or path_str.startswith("~"):
        return False
    if check_secret and any(ch in _GLOB_CHARS for ch in path_str):
        return False
    if ".." in path_str.split("/"):
        return False
    cand = Path(path_str)
    full = cand if cand.is_absolute() else (git_dir / cand)
    try:
        real_full = Path(os.path.realpath(str(full)))
    except OSError:
        return False
    if not real_full.is_relative_to(ws_real):
        return False
    return not (check_secret and _is_secret_path(path_str, real_full, ws_real))


def _is_safe_git_spec(
    tok: _Tok, *, git_dir: Path, ws_real: Path, check_secret: bool
) -> bool:
    """Validate a git ref/pathspec argument (rejects secret files, magic globs, or escapes)."""
    raw = tok.text
    if not raw or raw.startswith("~"):
        return False

    if ":" in raw:
        # 1. Pathspec magic `:(top).env`, `:(icase,top)app.env`, `:(glob)*.env`
        if raw.startswith(":("):
            close_idx = raw.find(")")
            if close_idx == -1:
                return False
            rest = raw[close_idx + 1 :]
            if not rest:
                return False
            return _check_git_path_component(
                rest, git_dir=git_dir, ws_real=ws_real, check_secret=check_secret
            )
        # 2. Index stage syntax `:0:.env`, `:1:path`, `:2:path`, `:3:path`
        stage_m = re.match(r"^:[0-3]:(.*)$", raw)
        if stage_m is not None:
            path_part = stage_m.group(1)
            if not path_part:
                return False
            return _check_git_path_component(
                path_part, git_dir=git_dir, ws_real=ws_real, check_secret=check_secret
            )
        # 3. Short-form pathspec magic or shorthand `:.env`, `:/sub/.env`, `:!.env`, `:^.env`
        if raw.startswith(":"):
            rest = raw[1:].lstrip("/!^")
            if not rest:
                return False
            return _check_git_path_component(
                rest, git_dir=git_dir, ws_real=ws_real, check_secret=check_secret
            )
        # 4. Revision:path or range `rev1:p1..rev2:p2`
        pieces = re.split(r"\.\.\.|\.\.", raw) if ".." in raw else [raw]
        for piece in pieces:
            if ":" in piece:
                path_part = piece.split(":", 1)[1]
                if path_part and not _check_git_path_component(
                    path_part,
                    git_dir=git_dir,
                    ws_real=ws_real,
                    check_secret=check_secret,
                ):
                    return False
        return True

    if ".." in raw.split("/"):
        return False
    if raw.startswith("/"):
        return _check_git_path_component(
            raw, git_dir=git_dir, ws_real=ws_real, check_secret=check_secret
        )
    if check_secret:
        return _check_git_path_component(
            raw, git_dir=git_dir, ws_real=ws_real, check_secret=True
        )
    return True


def _validate_git(args: list[_Tok], *, base_dir: Path, ws_real: Path) -> bool:
    # 1. Global git options: ONLY --no-pager, --no-optional-locks, --literal-pathspecs, -C <safe_dir>
    # NEVER allow -c, --config-env, --exec-path, --git-dir, --work-tree, -p/--paginate!
    git_dir = base_dir
    i = 0
    while i < len(args) and args[i].text.startswith("-"):
        t = args[i].text
        if t in {"--no-pager", "--no-optional-locks", "--literal-pathspecs"}:
            i += 1
            continue
        if t == "-C":
            if i + 1 >= len(args):
                return False
            resolved = _validate_path_arg(
                args[i + 1], base_dir=git_dir, ws_real=ws_real
            )
            if resolved is None:
                return False
            git_dir = resolved
            i += 2
            continue
        return False

    if i >= len(args):
        return False

    # Inspect repo's .git/config before allowing any git subcommand.
    if not _is_safe_git_repo_config(git_dir, ws_real):
        return False

    sub = args[i].text
    sub_args = args[i + 1 :]

    if sub == "status":
        allowed = frozenset(
            {
                "-s",
                "--short",
                "-b",
                "--branch",
                "--porcelain",
                "--porcelain=v1",
                "--porcelain=v2",
                "-u",
                "-uno",
                "-unormal",
                "-uall",
                "--untracked-files",
                "--untracked-files=no",
                "--untracked-files=normal",
                "--untracked-files=all",
                "--ignored",
                "--ignored=traditional",
                "--ignored=no",
                "--ignored=matching",
                "-z",
                "--show-stash",
                "--ahead-behind",
                "--no-ahead-behind",
                "--long",
                "--no-renames",
                "--renames",
                "-v",
                "--verbose",
                "--no-color",
            }
        )
        end_opts = False
        for tok in sub_args:
            if not end_opts and tok.text == "--":
                end_opts = True
                continue
            if not end_opts and tok.text.startswith("-"):
                if tok.text not in allowed:
                    return False
                continue
            if not _is_safe_git_spec(
                tok, git_dir=git_dir, ws_real=ws_real, check_secret=True
            ):
                return False
        return True

    if sub == "diff":
        allowed = frozenset(
            {
                "--stat",
                "--numstat",
                "--shortstat",
                "--summary",
                "--name-only",
                "--name-status",
                "--cached",
                "--staged",
                "--patch",
                "-p",
                "-u",
                "-w",
                "--ignore-all-space",
                "-b",
                "--ignore-space-change",
                "--ignore-blank-lines",
                "--no-color",
                "--color",
                "--color=never",
                "--color=always",
                "--color=auto",
                "--check",
                "--compact-summary",
                "--dirstat",
                "--raw",
                "--no-ext-diff",
                "--no-textconv",
            }
        )
        end_opts = False
        for tok in sub_args:
            if not end_opts and tok.text == "--":
                end_opts = True
                continue
            if not end_opts and tok.text.startswith("-"):
                if tok.text in allowed:
                    continue
                if re.match(r"^(?:-U|--unified=)\d+$", tok.text):
                    continue
                return False
            if not _is_safe_git_spec(
                tok, git_dir=git_dir, ws_real=ws_real, check_secret=True
            ):
                return False
        return True

    if sub == "log":
        allowed_no_arg = frozenset(
            {
                "--oneline",
                "--stat",
                "--numstat",
                "--shortstat",
                "--name-only",
                "--name-status",
                "--graph",
                "--decorate",
                "--decorate=short",
                "--decorate=full",
                "--decorate=no",
                "--all",
                "--branches",
                "--tags",
                "--remotes",
                "--first-parent",
                "--merges",
                "--no-merges",
                "--reverse",
                "--abbrev-commit",
                "--no-abbrev-commit",
                "--patch",
                "-p",
                "--no-patch",
                "-s",
                "--no-color",
                "--color",
                "--color=never",
                "--color=always",
                "--color=auto",
                "--follow",
                "--no-ext-diff",
                "--no-textconv",
            }
        )
        allowed_val_prefixes = (
            "--max-count=",
            "--pretty=",
            "--format=",
            "--date=",
            "--since=",
            "--until=",
            "--after=",
            "--before=",
            "--author=",
            "--grep=",
        )
        allowed_val_next = frozenset(
            {
                "-n",
                "--max-count",
                "--pretty",
                "--format",
                "--date",
                "--since",
                "--until",
                "--after",
                "--before",
                "--author",
                "--grep",
                "-S",
                "-G",
            }
        )
        end_opts = False
        j = 0
        while j < len(sub_args):
            tok = sub_args[j]
            if not end_opts and tok.text == "--":
                end_opts = True
                j += 1
                continue
            if not end_opts and tok.text.startswith("-"):
                t = tok.text
                if t in allowed_no_arg:
                    j += 1
                    continue
                if re.match(r"^-(?:n)?\d+$", t):
                    j += 1
                    continue
                if t in allowed_val_next:
                    if j + 1 >= len(sub_args):
                        return False
                    if t in {"-n", "--max-count"} and not _is_int_arg(
                        sub_args[j + 1].text
                    ):
                        return False
                    j += 2
                    continue
                if any(t.startswith(pref) for pref in allowed_val_prefixes):
                    if t.startswith("--max-count=") and not _is_int_arg(
                        t.split("=", 1)[1]
                    ):
                        return False
                    j += 1
                    continue
                if t.startswith(("-S", "-G")) and len(t) > 2:
                    j += 1
                    continue
                return False
            if not _is_safe_git_spec(
                tok, git_dir=git_dir, ws_real=ws_real, check_secret=True
            ):
                return False
            j += 1
        return True

    if sub == "show":
        allowed_no_arg = frozenset(
            {
                "--stat",
                "--numstat",
                "--shortstat",
                "--name-only",
                "--name-status",
                "--oneline",
                "--no-patch",
                "-s",
                "--patch",
                "-p",
                "--no-color",
                "--color",
                "--color=never",
                "--color=always",
                "--color=auto",
                "--no-ext-diff",
                "--no-textconv",
            }
        )
        end_opts = False
        j = 0
        while j < len(sub_args):
            tok = sub_args[j]
            if not end_opts and tok.text == "--":
                end_opts = True
                j += 1
                continue
            if not end_opts and tok.text.startswith("-"):
                t = tok.text
                if t in allowed_no_arg:
                    j += 1
                    continue
                if re.match(r"^(?:-U|--unified=)\d+$", t):
                    j += 1
                    continue
                if t.startswith(("--pretty=", "--format=")):
                    j += 1
                    continue
                if t in {"--pretty", "--format"}:
                    if j + 1 >= len(sub_args):
                        return False
                    j += 2
                    continue
                return False
            if not _is_safe_git_spec(
                tok, git_dir=git_dir, ws_real=ws_real, check_secret=True
            ):
                return False
            j += 1
        return True

    return False


@dataclass(frozen=True)
class ReadOnlyCommandClassification:
    """Result of classifying a shell command under the strict read-only / Git-viewing rules."""

    allowed: bool
    has_git: bool
    reason: str


def _validate_segment(
    tokens: list[_Tok],
    *,
    base_dir: Path,
    ws_real: Path,
    workspace_root: Path,
    project_root: Path,
    has_stdin: bool,
) -> tuple[bool, bool, str]:
    """Validate one pipeline segment. Returns ``(ok, is_git, reason)``."""
    try:
        clean = _strip_devnull_redirects(tokens)
    except _UnsafeSyntaxError as exc:
        return False, False, str(exc)
    if not clean:
        return False, False, "empty command after redirection"

    prog_tok = clean[0]
    if prog_tok.quoted or prog_tok.has_unquoted_glob:
        return False, False, "quoted or globbed command name"
    prog = prog_tok.text
    is_git = prog == "git"
    if not is_git and prog not in READ_ONLY_NON_GIT_COMMAND_NAMES:
        return False, False, f"command '{prog}' is not on the read-only list"

    # Refuse unquoted wildcards (*, ?, [) everywhere EXCEPT F173 ls/du folder globs.
    if prog not in {"ls", "du"} and any(t.has_unquoted_glob for t in clean):
        return False, is_git, "unquoted wildcard not allowed"

    if not _is_trusted_system_binary(
        prog,
        workspace_root=workspace_root,
        project_root=project_root,
        base_dir=base_dir,
    ):
        return (
            False,
            is_git,
            f"command '{prog}' did not resolve to a trusted system binary",
        )

    args = clean[1:]
    ok = False
    if prog == "pwd":
        ok = _validate_pwd(args)
    elif prog == "ls":
        ok = _validate_ls(args, base_dir=base_dir, ws_real=ws_real)
    elif prog == "du":
        ok = _validate_du(args, base_dir=base_dir, ws_real=ws_real)
    elif prog == "wc":
        ok = _validate_wc(args, base_dir=base_dir, ws_real=ws_real)
    elif prog == "stat":
        ok = _validate_stat(args, base_dir=base_dir, ws_real=ws_real)
    elif prog == "file":
        ok = _validate_file(args, base_dir=base_dir, ws_real=ws_real)
    elif prog == "sort":
        ok = _validate_sort(
            args, base_dir=base_dir, ws_real=ws_real, has_stdin=has_stdin
        )
    elif prog == "uniq":
        ok = _validate_uniq(
            args, base_dir=base_dir, ws_real=ws_real, has_stdin=has_stdin
        )
    elif prog in {"head", "tail"}:
        ok = _validate_head_or_tail(
            args, base_dir=base_dir, ws_real=ws_real, has_stdin=has_stdin
        )
    elif prog == "cat":
        ok = _validate_cat(
            args, base_dir=base_dir, ws_real=ws_real, has_stdin=has_stdin
        )
    elif prog == "grep":
        ok = _validate_grep(
            args, base_dir=base_dir, ws_real=ws_real, has_stdin=has_stdin
        )
    elif prog == "find":
        ok = _validate_find(
            args,
            base_dir=base_dir,
            ws_real=ws_real,
            workspace_root=workspace_root,
            project_root=project_root,
        )
    elif prog == "git":
        ok = _validate_git(args, base_dir=base_dir, ws_real=ws_real)

    if not ok:
        return (
            False,
            is_git,
            f"arguments for '{prog}' are not on the read-only allowlist",
        )
    return True, is_git, "ok"


def classify_read_only_command(
    command: str,
    *,
    workspace_root: Path,
    workdir: str = ".",
) -> ReadOnlyCommandClassification:
    """Strictly classify ``command`` into non-git read-only, git-viewing, or disallowed.

    Fails closed (``allowed=False``) on any unknown option, shell construct, unquoted
    wildcard (outside F173 ``ls``/``du`` folder globs), secret path, symlink escape,
    unsafe git config / bare repo / submodules, or project-local binary.
    """
    ws_resolved = workspace_root.expanduser().resolve()
    ws_real = Path(os.path.realpath(str(ws_resolved)))
    project_root = resolve_project_root(ws_resolved)

    raw_wd = (workdir or ".").strip() or "."
    if _contains_forbidden_chars(raw_wd) is not None:
        return ReadOnlyCommandClassification(
            allowed=False, has_git=False, reason="invalid working directory"
        )
    wd_path = Path(raw_wd).expanduser()
    full_wd = wd_path if wd_path.is_absolute() else (ws_resolved / wd_path)
    try:
        base_real = Path(os.path.realpath(str(full_wd)))
    except OSError:
        return ReadOnlyCommandClassification(
            allowed=False, has_git=False, reason="unresolvable working directory"
        )
    if not base_real.is_relative_to(ws_real):
        return ReadOnlyCommandClassification(
            allowed=False, has_git=False, reason="working directory outside workspace"
        )

    try:
        clauses = _split_clauses_and_pipes(command)
    except _UnsafeSyntaxError as exc:
        return ReadOnlyCommandClassification(
            allowed=False, has_git=False, reason=str(exc)
        )

    any_git = False
    for clause in clauses:
        for seg_idx, tokens in enumerate(clause):
            ok, is_git, reason = _validate_segment(
                tokens,
                base_dir=base_real,
                ws_real=ws_real,
                workspace_root=ws_resolved,
                project_root=project_root,
                has_stdin=(seg_idx > 0),
            )
            if is_git:
                any_git = True
            if not ok:
                return ReadOnlyCommandClassification(
                    allowed=False, has_git=any_git, reason=reason
                )

    return ReadOnlyCommandClassification(
        allowed=True,
        has_git=any_git,
        reason="Git viewing command" if any_git else "Read-only command",
    )


def is_safe_read_only_command(
    command: str,
    *,
    workspace_root: Path,
    workdir: str = ".",
    allow_git_viewing: bool = False,
) -> tuple[bool, str]:
    """Return ``(True, reason)`` iff ``command`` is strictly verified read-only.

    By default ``git`` commands return ``(False, ...)`` unless ``allow_git_viewing=True``
    (set only after the user clicks "Allow Git viewing commands in this session").
    """
    res = classify_read_only_command(
        command, workspace_root=workspace_root, workdir=workdir
    )
    if not res.allowed:
        return False, res.reason
    if res.has_git and not allow_git_viewing:
        return False, "git viewing commands require session approval"
    return True, res.reason


def is_git_viewing_command_eligible(
    command: str,
    *,
    workspace_root: Path,
    workdir: str = ".",
) -> tuple[bool, str]:
    """Return ``(True, 'Git viewing command')`` iff ``command`` qualifies for the Git viewing session button."""
    res = classify_read_only_command(
        command, workspace_root=workspace_root, workdir=workdir
    )
    if res.allowed and res.has_git:
        return True, "Git viewing command"
    return False, res.reason if not res.allowed else "not a git viewing command"
