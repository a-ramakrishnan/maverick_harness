"""Strict, fail-closed read-only shell command allowlist (M49 Phase 4 / F134).

Automatically allows a small, strictly validated set of read-only inspection commands
inside the current project workspace without prompting:

    ls, du, wc, find, stat, file, pwd, sort, uniq, head, tail, cat, grep,
    git status, git diff, git log, git show

Security invariant: **anything the parser or validator is not 100% certain about
returns ``(False, reason)`` so Mel asks the user as usual.**
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from maverick_harness.permissions.project_commands import resolve_project_root

logger = logging.getLogger(__name__)

READ_ONLY_COMMAND_NAMES: frozenset[str] = frozenset(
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
        "git",
    }
)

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

# Git config keys in a project's .git/config that can invoke an external program or include another file.
_DANGEROUS_GIT_CONFIG_KEYS: frozenset[str] = frozenset(
    {
        "core.fsmonitor",
        "core.pager",
        "core.sshcommand",
        "core.askpass",
        "core.editor",
        "core.hookspath",
        "core.gitproxy",
        "core.attributesfile",
        "diff.external",
        "gpg.program",
        "sequence.editor",
        "include.path",
    }
)

_DANGEROUS_GIT_CONFIG_SECTIONS: frozenset[str] = frozenset(
    {
        "pager",
        "alias",
        "credential",
        "include",
        "includeif",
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
    except (OSError, tomllib.TOMLDecodeError) as exc:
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


class _UnsafeSyntaxError(Exception):
    """Raised whenever the command contains syntax the strict parser refuses."""


def _tokenize_segment(segment: str) -> list[_Tok]:
    """Strictly tokenize a single pipeline segment, failing closed on any unusual quoting."""
    tokens: list[_Tok] = []
    i = 0
    n = len(segment)
    while i < n:
        while i < n and segment[i].isspace():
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
            if i < n and not segment[i].isspace():
                raise _UnsafeSyntaxError("unusual adjacent quoting")
            tokens.append(_Tok(text="".join(buf), quoted=True))
            continue

        # Unquoted token
        buf = []
        while i < n and not segment[i].isspace():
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
                    if i < n and not segment[i].isspace():
                        raise _UnsafeSyntaxError(
                            "trailing text after quoted flag value"
                        )
                    tokens.append(_Tok(text="".join(buf), quoted=True))
                    buf = []
                    break
                raise _UnsafeSyntaxError("unusual mid-token quoting")
            if c == "\\":
                # Allow ONLY standalone `\;` (find -exec terminator)
                if (
                    not buf
                    and i + 1 < n
                    and segment[i + 1] == ";"
                    and (i + 2 >= n or segment[i + 2].isspace())
                ):
                    tokens.append(_Tok(text=";", quoted=False))
                    i += 2
                    buf = []
                    break
                raise _UnsafeSyntaxError("unquoted backslash escape")
            buf.append(c)
            i += 1
        if buf:
            tokens.append(_Tok(text="".join(buf), quoted=False))
    return tokens


def _split_clauses_and_pipes(command: str) -> list[list[list[_Tok]]]:
    """Split ``command`` on unquoted ``&&`` and ``|`` only, rejecting all other shell syntax."""
    if not command or not command.strip():
        raise _UnsafeSyntaxError("empty command")
    # Reject control chars, variables, command substitutions, backticks everywhere.
    for forbidden in ("$", "`", "\n", "\r", "\0"):
        if forbidden in command:
            raise _UnsafeSyntaxError(f"forbidden character {forbidden!r}")

    clauses: list[list[str]] = []
    current_clause: list[str] = []
    buf: list[str] = []

    def flush_seg() -> None:
        seg = "".join(buf).strip()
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
        if ch in {";", "<", "(", ")", "`"}:
            raise _UnsafeSyntaxError(f"unsupported shell operator {ch!r}")
        if ch in {"{", "}"}:
            # Allow `{}` ONLY as exact two-char token (for `find -exec ls {} +`)
            if ch == "{" and i + 1 < n and command[i + 1] == "}":
                prev_ok = i == 0 or command[i - 1].isspace()
                next_ok = i + 2 >= n or command[i + 2].isspace()
                if prev_ok and next_ok:
                    buf.append("{}")
                    i += 2
                    continue
            raise _UnsafeSyntaxError(f"unsupported brace operator {ch!r}")
        if ch == "#":
            if not buf or buf[-1].isspace():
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
            # Allow `&>/dev/null` only; reject standalone `&` and `>&` / `<&`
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
    """Allow ONLY output redirection to ``/dev/null``; reject every other ``>``."""
    out: list[_Tok] = []
    i = 0
    n = len(tokens)
    while i < n:
        tok = tokens[i]
        if not tok.quoted and ">" in tok.text:
            if tok.text in {">/dev/null", "1>/dev/null", "2>/dev/null", "&>/dev/null"}:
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
    if prog not in READ_ONLY_COMMAND_NAMES:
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
            if base.startswith(".env"):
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
            if tok.text.startswith("--"):
                if tok.text in allowed_long:
                    i += 1
                    continue
                if tok.text == "--max-depth":
                    if i + 1 >= len(args) or not _is_int_arg(args[i + 1].text):
                        return False
                    i += 2
                    continue
                if tok.text.startswith("--max-depth="):
                    if not _is_int_arg(tok.text.split("=", 1)[1]):
                        return False
                    i += 1
                    continue
                if tok.text == "--exclude":
                    if i + 1 >= len(args):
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
                if i + 1 >= len(args):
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


def _git_config_files_for_repo(target_dir: Path, ws_real: Path) -> list[Path] | None:
    """Locate project git config files for ``target_dir``. Returns None if unreadable."""
    del ws_real
    cur = target_dir
    git_entry: Path | None = None
    while True:
        candidate = cur / ".git"
        if candidate.exists():
            git_entry = candidate
            break
        if cur.parent == cur:
            break
        cur = cur.parent
    if git_entry is None:
        return []

    config_files: list[Path] = []
    if git_entry.is_dir():
        cfg = git_entry / "config"
        if cfg.exists():
            config_files.append(cfg)
        return config_files

    if git_entry.is_file():
        try:
            text = git_entry.read_text(encoding="utf-8", errors="ignore").strip()
        except OSError:
            return None
        if not text.lower().startswith("gitdir:"):
            return None
        raw_gd = text.split(":", 1)[1].strip()
        gd = Path(raw_gd)
        if not gd.is_absolute():
            gd = (git_entry.parent / gd).resolve()
        else:
            gd = gd.resolve()
        if not gd.is_dir():
            return None
        for name in ("config", "config.worktree"):
            p = gd / name
            if p.exists():
                config_files.append(p)
        # Also check commondir config (e.g. <main_repo>/.git/config for worktrees)
        common_file = gd / "commondir"
        if common_file.is_file():
            try:
                raw_common = common_file.read_text(
                    encoding="utf-8", errors="ignore"
                ).strip()
            except OSError:
                return None
            common_dir = Path(raw_common)
            if not common_dir.is_absolute():
                common_dir = (gd / common_dir).resolve()
            else:
                common_dir = common_dir.resolve()
            common_cfg = common_dir / "config"
            if common_cfg.exists() and common_cfg not in config_files:
                config_files.append(common_cfg)
        return config_files

    return None


def _is_safe_git_repo_config(target_dir: Path, ws_real: Path) -> bool:
    """Return False if the repo's .git/config could start another program or cannot be read."""
    cfg_files = _git_config_files_for_repo(target_dir, ws_real)
    if cfg_files is None:
        return False

    section_re = re.compile(r'^\[\s*([A-Za-z0-9-]+)(?:\s+"([^"]*)")?\s*\]$')
    for cfg in cfg_files:
        try:
            text = cfg.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            return False
        current_section = ""
        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line or line.startswith(("#", ";")):
                continue
            m_sec = section_re.match(line)
            if m_sec:
                current_section = m_sec.group(1).lower()
                if current_section in _DANGEROUS_GIT_CONFIG_SECTIONS:
                    return False
                continue
            if "=" in line:
                key = line.split("=", 1)[0].strip().lower()
            else:
                key = line.strip().lower()
            if not current_section:
                return False
            full_key = f"{current_section}.{key}"
            if full_key in _DANGEROUS_GIT_CONFIG_KEYS:
                return False
            if current_section == "diff" and key in {
                "external",
                "textconv",
                "command",
                "cachetextconv",
            }:
                return False
            if current_section == "filter" and key in {"clean", "smudge", "process"}:
                return False
            if current_section == "merge" and key == "driver":
                return False
    return True


def _is_safe_git_spec(
    tok: _Tok, *, git_dir: Path, ws_real: Path, check_secret: bool
) -> bool:
    """Validate a git ref/pathspec argument (rejects secret files or paths escaping project)."""
    raw = tok.text
    if not raw or raw.startswith("~"):
        return False
    # Check revision:path syntax (e.g. HEAD:.env, :.env, main:config/secrets.json)
    if ":" in raw:
        path_part = raw.split(":", 1)[1]
        if path_part:
            fake_tok = _Tok(text=path_part, quoted=tok.quoted)
            if (
                _validate_path_arg(
                    fake_tok,
                    base_dir=git_dir,
                    ws_real=ws_real,
                    must_not_be_secret=check_secret,
                )
                is None
            ):
                return False
        return True
    # Check if it looks like a path traversal or secret file
    if ".." in raw.split("/") and (
        raw.startswith("..") or "/../" in raw or raw.endswith("/..")
    ):
        return False
    if raw.startswith("/"):
        return (
            _validate_path_arg(
                tok,
                base_dir=git_dir,
                ws_real=ws_real,
                must_not_be_secret=check_secret,
            )
            is not None
        )
    if check_secret:
        full = git_dir / raw
        try:
            real_full = Path(os.path.realpath(str(full)))
        except OSError:
            return False
        if not real_full.is_relative_to(ws_real):
            return False
        if _is_secret_path(raw, real_full, ws_real):
            return False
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
            if _validate_path_arg(tok, base_dir=git_dir, ws_real=ws_real) is None:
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


def _validate_segment(
    tokens: list[_Tok],
    *,
    base_dir: Path,
    ws_real: Path,
    workspace_root: Path,
    project_root: Path,
    has_stdin: bool,
) -> tuple[bool, str]:
    try:
        clean = _strip_devnull_redirects(tokens)
    except _UnsafeSyntaxError as exc:
        return False, str(exc)
    if not clean:
        return False, "empty command after redirection"

    prog_tok = clean[0]
    if prog_tok.quoted:
        return False, "quoted command name"
    prog = prog_tok.text
    if prog not in READ_ONLY_COMMAND_NAMES:
        return False, f"command '{prog}' is not on the read-only list"
    if not _is_trusted_system_binary(
        prog,
        workspace_root=workspace_root,
        project_root=project_root,
        base_dir=base_dir,
    ):
        return False, f"command '{prog}' did not resolve to a trusted system binary"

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
        return False, f"arguments for '{prog}' are not on the read-only allowlist"
    return True, "ok"


def is_safe_read_only_command(
    command: str,
    *,
    workspace_root: Path,
    workdir: str = ".",
) -> tuple[bool, str]:
    """Return ``(True, 'Read-only command')`` iff ``command`` is strictly verified read-only.

    Fails closed (returns ``(False, reason)``) on any unknown option, shell construct,
    secret path, wildcard, symlink escape, unsafe git config, or project-local binary.
    """
    ws_resolved = workspace_root.expanduser().resolve()
    ws_real = Path(os.path.realpath(str(ws_resolved)))
    project_root = resolve_project_root(ws_resolved)

    raw_wd = (workdir or ".").strip() or "."
    wd_path = Path(raw_wd).expanduser()
    full_wd = wd_path if wd_path.is_absolute() else (ws_resolved / wd_path)
    try:
        base_real = Path(os.path.realpath(str(full_wd)))
    except OSError:
        return False, "unresolvable working directory"
    if not base_real.is_relative_to(ws_real):
        return False, "working directory outside workspace"

    try:
        clauses = _split_clauses_and_pipes(command)
    except _UnsafeSyntaxError as exc:
        return False, str(exc)

    for clause in clauses:
        for seg_idx, tokens in enumerate(clause):
            ok, reason = _validate_segment(
                tokens,
                base_dir=base_real,
                ws_real=ws_real,
                workspace_root=ws_resolved,
                project_root=project_root,
                has_stdin=(seg_idx > 0),
            )
            if not ok:
                return False, reason

    return True, "Read-only command"
