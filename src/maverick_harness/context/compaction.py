import dataclasses
import hashlib
import json
import os
import re
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any

from maverick_harness.context.output_store import OutputStore
from maverick_harness.context.transcript import (
    OpaqueItem,
    TextItem,
    ToolCallItem,
    ToolResultItem,
    TranscriptMessage,
)
from maverick_harness.harness.interaction import (
    APPROVED_PLAN_END,
    APPROVED_PLAN_START,
    extract_approved_plan_from_transcript,
)
from maverick_harness.tools.todo import (
    TODO_CARRYOVER_HEADER,
    TODO_CLEARED_NOTE,
    TODO_SECTION_HEADER,
    TodoItem,
    parse_todo_summary_lines,
    render_todo_summary_lines,
    validate_todo_items,
)

CHARS_PER_TOKEN = 4
DEFAULT_MAX_TOKENS = 120_000
DEFAULT_OVERHEAD_TOKENS = 4_000  # Reserve for system prompt + tool schemas
DEFAULT_COMPACTION_RATIO = 0.75
DEFAULT_COMPACTION_TARGET_RATIO = 0.45
DEFAULT_EXPLICIT_TARGET_RATIO = 0.45
DEFAULT_KEEP_RECENT = 8
MAX_DIGEST_CHARS = 6_000
MAX_SUMMARY_TRACE_CHARS = 16_000
MAX_FILES_CHANGED_DISPLAY = 50
MAX_EARLIER_REQUEST_CHARS = 1_000
MAX_EARLIER_REQUESTS_TOTAL_CHARS = 4_000

OLDER_TOOL_RESULT_MAX_CHARS = 8_000  # ~2k tokens
LATEST_TOOL_RESULT_MAX_CHARS = 32_000  # ~8k tokens
ADAPTIVE_TOOL_RESULT_CAPS = (4_000, 2_000, 1_200)  # chars per kept tool result
TIGHT_CONTEXT_NOTE = (
    "- [note] Context is too small for the latest tool output, so it was cut. "
    "Don't re-read files already listed above; use recall_output('<id>') for one "
    "result at a time, and answer from this summary when you can."
)
MIN_COMPACTION_REDUCTION_RATIO = 0.10
MAX_TOKEN_SCALE = 3.0

PIN_KEYWORD = "!PIN"
MAX_PINNED_RULES = 20
MAX_PIN_LENGTH = 300
MEL_NOTE_PREFIX = "[Mel note:"
DATE_NOTE_PREFIX = "[Current date:"


def is_mel_note(text: str) -> bool:
    """Return True if ``text`` is an internal Mel harness note stored in history."""
    return text.lstrip().startswith(MEL_NOTE_PREFIX)


def format_date_note(today: date | None = None) -> str:
    """Format a short local-date note attached to each new user message (F233)."""
    d = today if today is not None else datetime.now().astimezone().date()
    return f"{DATE_NOTE_PREFIX} {d.isoformat()}]"


def is_date_note(text: str) -> bool:
    """Return True if ``text`` is a Mel per-message local-date note (F233)."""
    s = text.strip()
    return s.startswith(DATE_NOTE_PREFIX) and s.endswith("]") and len(s) <= 40


PINNED_HEADER = "[PINNED MEMORY — NEVER COMPACT — READ BEFORE ANY ACTION]"
SUMMARY_MARKER = "<!-- maverick:summary:v1 -->"
COMPACT_HEADER = "[Context compacted —"
LEGACY_COMPACT_RE = re.compile(
    r"^\[Context compacted — summary of \d+ earlier messages\]", re.MULTILINE
)
OMITTED_RO_RE = re.compile(r"^\.\.\. \[(\d+) earlier read-only steps omitted\] \.\.\.$")
OMITTED_ASST_RE = re.compile(
    r"^\.\.\. \[(\d+) earlier assistant notes omitted\] \.\.\.$"
)
OMITTED_OTHER_RE = re.compile(r"^\.\.\. \[(\d+) earlier steps omitted\] \.\.\.$")

SECTION_TODO = TODO_SECTION_HEADER
SECTION_APPROVED_PLAN = "## Approved plan"
SECTION_GOAL = "## Original goal"
SECTION_CURRENT = "## Current task"
SECTION_EARLIER = "## Earlier user requests"
SECTION_STATE = "## Working state"
SECTION_HISTORY = "## History summary"

READ_ONLY_TOOLS = frozenset(
    {
        "read_file",
        "glob_files",
        "grep_search",
        "load_skill",
        "recall_output",
        "todo_write",
        "ask_user",
        "enter_plan_mode",
        "exit_plan_mode",
        "sleep",
        "lsp",
    }
)
FILE_MUTATION_TOOLS = frozenset({"write_file", "edit_file"})
CHECK_TOOL_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("pytest", re.compile(r"\bpytest\b", re.IGNORECASE)),
    ("vitest", re.compile(r"\bvitest\b", re.IGNORECASE)),
    ("npm test", re.compile(r"\bnpm\s+test\b", re.IGNORECASE)),
    ("ruff", re.compile(r"\bruff\b", re.IGNORECASE)),
    ("tsc", re.compile(r"\btsc\b", re.IGNORECASE)),
    ("eslint", re.compile(r"\beslint\b", re.IGNORECASE)),
    ("cargo test", re.compile(r"\bcargo\s+test\b", re.IGNORECASE)),
    ("go test", re.compile(r"\bgo\s+test\b", re.IGNORECASE)),
)
EXIT_CODE_RE = re.compile(r"exit_code:\s*(-?\d+)")


ERROR_TOOLS_RE = re.compile(r"^\[tool:([a-z0-9_ ,+-]+)\]\s*")


def _detect_check_tools(command: str) -> list[str]:
    """Return all canonical check/test tool names present in a command string."""
    found: list[str] = []
    for name, pattern in CHECK_TOOL_PATTERNS:
        if pattern.search(command):
            found.append(name)
    return found


def _format_error_with_tools(tools: list[str], body: str) -> str:
    if not tools:
        return body
    return f"[tool:{','.join(tools)}] {body}"


def _extract_error_tools(entry: str) -> list[str]:
    """Read stored tool tag from an error entry (never inspects error text)."""
    cleaned = entry.removeprefix("[may be stale] ")
    m = ERROR_TOOLS_RE.match(cleaned)
    if not m:
        return []
    return [t.strip() for t in m.group(1).split(",") if t.strip()]


def _strip_error_prefixes(entry: str) -> str:
    cleaned = entry.removeprefix("[may be stale] ")
    return ERROR_TOOLS_RE.sub("", cleaned, count=1)


# Matches lines like: "!PIN -> NEVER WRITE TO THE FOLDER" (optional leading "- ")
PIN_LINE_RE = re.compile(rf"(?i)^\s*(?:-\s*)?{re.escape(PIN_KEYWORD)}\s*->\s*(.+)$")


@dataclass
class SummarySections:
    """Structured representation of the compacted summary block (format-agnostic)."""

    pinned_rules: list[str] = field(default_factory=list)
    todos: list[TodoItem] = field(default_factory=list)
    approved_plan: str = ""
    original_goal: str = ""
    current_task: str = ""
    earlier_requests: list[str] = field(default_factory=list)
    files_changed: list[str] = field(default_factory=list)
    files_changed_source: str = "tools"
    commands_run: list[str] = field(default_factory=list)
    check_results: dict[str, str] = field(default_factory=dict)
    open_errors: list[str] = field(default_factory=list)
    history_entries: list[str] = field(default_factory=list)

    @property
    def last_test_result(self) -> str:
        """Compact summary of per-tool check/test results."""
        return "; ".join(f"{k}: {v}" for k, v in self.check_results.items())


_PEM_BEGIN_PRIVATE_RE = re.compile(
    r"-----BEGIN (?:[A-Z0-9]{1,20} ){0,4}PRIVATE KEY(?: BLOCK)?-----"
)
_PEM_END_PRIVATE_RE = re.compile(
    r"-----END (?:[A-Z0-9]{1,20} ){0,4}PRIVATE KEY(?: BLOCK)?-----"
)
_PEM_NEXT_RE = re.compile(
    r"-----END (?:[A-Z0-9]{1,20} ){0,4}PRIVATE KEY(?: BLOCK)?-----|[A-Za-z0-9+/]{40,}={0,2}"
)
_PEM_TAIL_RE = re.compile(
    r"(?:[^A-Za-z]|\\n){1,24}?([A-Za-z0-9+/]{4,39}={0,2})(?![A-Za-z0-9+/=])"
)
_PEM_TAIL_SIGNAL_RE = re.compile(r"[0-9+/=]|[a-z][A-Z]")
_PEM_GAP = 160
# Max length of a valid BEGIN or END marker (11 + 4*21 + 22 = 117 chars).
_PEM_MARKER_MAX_LEN = 120
# Max window after `last` needed to decide whether another key run or END marker starts within GAP.
_PEM_STREAM_HOLD_WINDOW = _PEM_GAP + _PEM_MARKER_MAX_LEN


def _find_private_key_block_end(
    text: str, begin_end: int, *, eof: bool
) -> tuple[int, bool]:
    """After BEGIN, follow key runs / END that start within ``_PEM_GAP`` chars of the previous one.

    Returns ``(end_idx, is_complete)``. When ``eof`` is False and a future chunk could still
    extend the current base64 run, add another run/END within ``_PEM_GAP``, or complete the
    trailing key tail, returns ``(last, False)`` so ``StreamingSecretRedactor`` keeps buffering.
    """
    n = len(text)
    last = begin_end
    seen = False
    while True:
        limit = min(n, last + _PEM_GAP + 4000)
        m = _PEM_NEXT_RE.search(text, last, limit)
        if m is not None and m.start() - last <= _PEM_GAP:
            if m.group().startswith("-----END"):
                return (m.end() if seen else last), True
            # If the matched base64 run reaches the end of the current streaming buffer,
            # wait for more input so a long key line isn't split prematurely.
            if not eof and m.end() == n:
                return last, False
            seen = True
            last = m.end()
            continue
        if not eof and n <= last + _PEM_STREAM_HOLD_WINDOW:
            return last, False
        break

    if seen:
        if not eof and n <= last + 70:
            return last, False
        m_tail = _PEM_TAIL_RE.match(text, last)
        if m_tail is not None and _PEM_TAIL_SIGNAL_RE.search(m_tail.group(1)):
            last = m_tail.end()
    return last, True


def _redact_private_key_blocks(text: str) -> str:
    """Redact complete or truncated PEM/OpenSSH/PGP private key blocks while keeping prose."""
    if "-----BEGIN" not in text:
        return text
    parts: list[str] = []
    pos = 0
    m = _PEM_BEGIN_PRIVATE_RE.search(text)
    while m is not None:
        parts.append(text[pos : m.start()])
        parts.append("[REDACTED]")
        pos, _ = _find_private_key_block_end(text, m.end(), eof=True)
        m = _PEM_BEGIN_PRIVATE_RE.search(text, pos)
    parts.append(text[pos:])
    return "".join(parts)


def mask_private_key_blocks_for_compare(text: str) -> str:
    """Replace private key blocks with a single-line content digest for internal diff checks.

    Keeps exact line-for-line alignment with ``redact_secrets(text)`` without ever
    emitting the key data. Only for internal equality comparisons (F257).
    """
    if "-----BEGIN" not in text:
        return text
    parts: list[str] = []
    pos = 0
    m = _PEM_BEGIN_PRIVATE_RE.search(text)
    while m is not None:
        parts.append(text[pos : m.start()])
        end, _ = _find_private_key_block_end(text, m.end(), eof=True)
        digest = hashlib.sha256(text[m.start() : end].encode("utf-8")).hexdigest()[:16]
        parts.append(f"[REDACTED_PEM_{digest}]")
        pos = end
        m = _PEM_BEGIN_PRIVATE_RE.search(text, pos)
    parts.append(text[pos:])
    return "".join(parts)


_TOKEN_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"(?<![A-DG-WYZa-rt-wyz0-9_])sk-(?:ant-|or-|proj-)?[A-Za-z0-9_-]{16,}\b"
    ),
    re.compile(r"(?<![A-DG-WYZa-rt-wyz0-9_])(?:ghp_|github_pat_)[A-Za-z0-9_]{20,}\b"),
    re.compile(r"(?<![A-DG-WYZa-rt-wyz0-9_])AKIA[0-9A-Z]{16}\b"),
    re.compile(
        r"(?<![A-DG-WYZa-rt-wyz0-9_])eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b"
    ),
)

_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(
            r"(?i)\b(Proxy-Authorization|Authorization)[ \t]{0,4}:[ \t]{0,4}(Bearer|Basic|Token|Digest|ApiKey)[ \t]{1,4}[^\s'\"`,;]+"
        ),
        r"\1: \2 [REDACTED]",
    ),
    (
        re.compile(r"(?i)\b(Bearer)[ \t]{1,4}[A-Za-z0-9._~+/=-]{16,}"),
        r"\1 [REDACTED]",
    ),
)

_URL_CRED_RE = re.compile(
    r"([a-zA-Z][a-zA-Z0-9+.-]{0,31}://)([^/\s:@'\"`<>]*):([^/\s@'\"`<>]+)@"
)

_QUERY_PARAM_RE = re.compile(
    r"([?&])([A-Za-z_][A-Za-z0-9_.-]{0,63})(=)([^&#\s'\"`<>)]+)"
)

# Allow matching after pytest progress marks (`.`, `F`, `E`, `s`, `x`, `X`) at the
# start of a line; `_has_valid_assign_boundary` rejects all other prefixes (e.g. `config.`).
_ENV_ASSIGN_RE = re.compile(
    r"""(?<![A-DG-WYZa-rt-wyz0-9_/-])([A-Za-z_][A-Za-z0-9_-]{0,63})([ \t]{0,8}=[ \t]{0,8})(?:"([^"\n]+)"|'([^'\n]+)'|([^\s'"`,;&|<>()]+(?:(?<=[=:])(?:"[^"\n]*"|'[^'\n]*'))?))"""
)

_COLON_ASSIGN_RE = re.compile(
    r"""(?<![A-DG-WYZa-rt-wyz0-9_/-])(["']?)([A-Za-z_][A-Za-z0-9_-]{0,63})\1([ \t]{0,8}:[ \t]{0,8})(?:"([^"\n]+)"|'([^'\n]+)'|(\[(?:[^\[\]"\n]|"[^"\n]*")*\])|([^\s'"`,;&|<>(){}]+(?:(?<=[=:])(?:"[^"\n]*"|'[^'\n]*'))?))"""
)

_INNER_ASSIGN_RE = re.compile(
    r"""^(["']?)([A-Za-z_][A-Za-z0-9_-]{0,63})\1([ \t]{0,8}[:=][ \t]{0,8})(.+)$"""
)

_PROGRESS_MARK_CHARS: frozenset[str] = frozenset({".", "F", "E", "s", "x", "X"})
_PROGRESS_MARK_LETTER_CHARS: frozenset[str] = frozenset({"F", "E", "s", "x", "X"})
_ASSIGN_BOUNDARY_BLOCKED_CHARS: frozenset[str] = frozenset(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_./-"
)
_URL_SCHEME_CHARS: frozenset[str] = frozenset(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789+.-"
)

# Type names and language literals that appear after `:` / `=` in ordinary source code (F30).
_CODE_TYPE_OR_LITERAL_VALUES: frozenset[str] = frozenset(
    {
        "str",
        "int",
        "float",
        "bool",
        "bytes",
        "bytearray",
        "object",
        "none",
        "null",
        "nil",
        "undefined",
        "true",
        "false",
        "any",
        "unknown",
        "never",
        "void",
        "string",
        "number",
        "boolean",
        "dict",
        "list",
        "set",
        "tuple",
        "optional",
        "union",
        "mapping",
        "sequence",
        "callable",
        "iterable",
        "literal",
        "final",
        "classvar",
        "annotated",
        "self",
    }
)


_LINE_START_CLAUSE_KEYWORDS: frozenset[str] = frozenset(
    {"if", "elif", "while", "assert", "case"}
)

_CODE_CLAUSE_PREFIX_KEYWORDS: frozenset[str] = frozenset(
    {"if", "elif", "while", "lambda", "not", "and", "or", "assert", "case"}
)

_CODE_COLON_BODY_KEYWORDS: frozenset[str] = frozenset(
    {"return", "pass", "break", "continue", "raise", "yield", "await", "del"}
)


_LINE_PREFIX_LOOKBACK_CHARS = 512


def _line_prefix_before(text: str, start: int) -> tuple[str, bool]:
    """Return `(prefix, at_line_start)` when a line start lies within 512 chars of `start`.

    If no newline appears within 512 characters (and `start > 512`), returns `("", False)`
    so callers treat very long unbroken lines as non-code and stay linear-time.
    """
    lo = max(0, start - _LINE_PREFIX_LOOKBACK_CHARS)
    nl = text.rfind("\n", lo, start)
    if nl != -1:
        return text[nl + 1 : start], True
    if lo == 0:
        return text[:start], True
    return "", False


def _first_word(s: str) -> str:
    stripped = s.lstrip(" \t")
    i = 0
    while i < len(stripped) and (stripped[i].isalnum() or stripped[i] == "_"):
        i += 1
    return stripped[:i]


def _last_word_before(text: str, start: int) -> str:
    """Return the identifier word immediately preceding `start` on the same line."""
    end = start
    while end > 0 and text[end - 1] in " \t(":
        end -= 1
    begin = end
    while begin > 0 and (text[begin - 1].isalnum() or text[begin - 1] == "_"):
        begin -= 1
    return text[begin:end]


def _preceded_by_code_clause_keyword(text: str, start: int) -> bool:
    """Return True when the token right before ``start`` introduces a code clause (e.g. `if token:`)."""
    last = _last_word_before(text, start)
    if not last or last not in _CODE_CLAUSE_PREFIX_KEYWORDS:
        return False
    prefix, at_line_start = _line_prefix_before(text, start)
    if not at_line_start:
        return False
    if last == "lambda":
        return True
    # Only treat statement-clause keywords (if/elif/while/assert/case, optionally
    # followed by not/and/or) as code when the statement itself starts at the
    # beginning of the line (or right after `;`). Mid-line `x if token: abc` is NOT a clause.
    stmt = prefix.rsplit(";", 1)[-1]
    return _first_word(stmt) in _LINE_START_CLAUSE_KEYWORDS


def _line_has_code_clause_context(text: str, start: int) -> bool:
    """Return True when the current line already has clause context (`if ...` or an earlier `:`)."""
    prefix, at_line_start = _line_prefix_before(text, start)
    if not at_line_start:
        return False
    stmt = prefix.rsplit(";", 1)[-1]
    if ":" in stmt.rsplit("{", 1)[-1]:
        return True
    if _first_word(stmt) in _LINE_START_CLAUSE_KEYWORDS:
        return True
    return _last_word_before(text, start) == "lambda"


def _is_code_like_bare_value(
    bare_val: str, next_char: str, *, allow_dotted: bool
) -> bool:
    """Return True when an unquoted value looks like source-code syntax rather than a secret."""
    if next_char in {"(", "[", "."}:
        return True
    if bare_val.lower() in _CODE_TYPE_OR_LITERAL_VALUES:
        return True
    if "[" in bare_val:
        head = bare_val.split("[", 1)[0]
        if head and all(part.isidentifier() for part in head.split(".")):
            return True
    if "." in bare_val:
        parts = bare_val.split(".")
        if (
            len(parts) >= 2
            and all(part.isidentifier() for part in parts)
            and (allow_dotted or parts[-1].lower() in _CODE_TYPE_OR_LITERAL_VALUES)
        ):
            return True
    return False


_NON_SECRET_TOKEN_KEYS: frozenset[str] = frozenset(
    {
        "tokens",
        "token_count",
        "token_counter",
        "max_tokens",
        "max_context_tokens",
        "compaction_target_tokens",
        "input_tokens",
        "output_tokens",
        "cache_read_tokens",
        "context_tokens",
        "decision_tokens",
        "estimated_tokens",
        "tokens_before",
        "tokens_after",
        "tokens_saved",
    }
)

_SECRET_KEY_EXACT: frozenset[str] = frozenset(
    {
        "password",
        "passwd",
        "pwd",
        "passphrase",
        "secret",
        "secrets",
        "token",
        "apikey",
        "api_key",
        "access_key",
        "accesskey",
        "secret_key",
        "secretkey",
        "private_key",
        "privatekey",
        "client_secret",
        "clientsecret",
        "signing_secret",
        "shared_secret",
        "encryption_key",
        "authorization",
        "proxy_authorization",
        "cookie",
        "cookies",
        "set_cookie",
        "credential",
        "credentials",
        "x_api_key",
        "x_auth_token",
    }
)

# Suffixes requiring an underscore separator (avoids false positives like OLDPWD).
_SECRET_KEY_UNDERSCORE_SUFFIXES: tuple[str, ...] = (
    "_pwd",
    "_pw",
    "_api_key",
    "_private_key",
    "_secret_key",
    "_access_key",
    "_signing_key",
    "_encryption_key",
    "_credential",
    "_credentials",
    "_cookie",
    "_cookies",
    "_authorization",
)

# Suffixes matched with or without a separator (e.g. PGPASSWORD, DB_PASSWORD, AUTHTOKEN).
_SECRET_KEY_BARE_SUFFIXES: tuple[str, ...] = (
    "password",
    "passwd",
    "passphrase",
    "secret",
    "secrets",
    "token",
    "apikey",
    "accesskey",
    "secretkey",
    "privatekey",
    "signingkey",
    "encryptionkey",
)


def _normalize_key_for_redaction(key: str) -> str:
    # Split camelCase before lowercasing so e.g. apiKey -> api_key, clientSecret -> client_secret
    snake = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", key.strip())
    return re.sub(r"[^a-z0-9]+", "_", snake.lower()).strip("_")


def _is_secret_key(key: str) -> bool:
    norm = _normalize_key_for_redaction(key)
    if not norm or norm in _NON_SECRET_TOKEN_KEYS:
        return False
    if norm in _SECRET_KEY_EXACT:
        return True
    return norm.endswith(_SECRET_KEY_UNDERSCORE_SUFFIXES) or norm.endswith(
        _SECRET_KEY_BARE_SUFFIXES
    )


def _redact_secret_value(value: Any) -> Any:
    """Redact all non-empty string leaves inside a value stored under a secret key."""
    if isinstance(value, str):
        return "[REDACTED]" if value else value
    if isinstance(value, list):
        return [_redact_secret_value(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_redact_secret_value(item) for item in value)
    if isinstance(value, dict):
        return {k: _redact_secret_value(v) for k, v in value.items()}
    return value


def _is_line_start_progress_marks(text: str, pos: int) -> bool:
    """Return True if ``text[line_start:pos]`` is a non-empty run of pytest progress marks."""
    if pos <= 0 or text[pos - 1] in ("\n", "\r"):
        return False
    i = pos - 1
    while i >= 0 and text[i] not in ("\n", "\r"):
        if text[i] not in _PROGRESS_MARK_CHARS:
            return text[i] == " " and i < pos - 1 and text[max(0, i - 3) : i] == ".py"
        i -= 1
    return True


def _at_line_start_or_progress_marks(text: str, pos: int) -> bool:
    """Return True if ``pos`` is at a line start or preceded only by pytest progress marks."""
    if pos <= 0 or text[pos - 1] in ("\n", "\r"):
        return True
    return _is_line_start_progress_marks(text, pos)


def _has_valid_assign_boundary(
    text: str, start: int, *, allow_dot: bool = False
) -> bool:
    """Return True when ``start`` is a normal boundary, follows progress marks, or (F252) follows `.`."""
    if start <= 0 or text[start - 1] not in _ASSIGN_BOUNDARY_BLOCKED_CHARS:
        return True
    if allow_dot and text[start - 1] == ".":
        return True
    return _is_line_start_progress_marks(text, start)


def _redact_token_secret_match(m: re.Match[str]) -> str:
    """F251: redact token secrets at normal word boundaries or after line-start / `.py ` test marks."""
    start = m.start()
    if (
        start > 0
        and (m.string[start - 1].isalnum() or m.string[start - 1] == "_")
        and not _is_line_start_progress_marks(m.string, start)
    ):
        return m.group(0)
    return "[REDACTED]"


def _match_secret_key_at(key: str, text: str, start: int) -> str | None:
    """Return the matched secret key name, allowing leading pytest marks (F/E/s/x/X) at line start."""
    if _is_secret_key(key):
        return key
    if not _at_line_start_or_progress_marks(text, start):
        return None
    i = 0
    limit = len(key) - 1
    while i < limit and key[i] in _PROGRESS_MARK_LETTER_CHARS:
        i += 1
        candidate = key[i:]
        if _is_secret_key(candidate):
            return candidate
    return None


def _redact_url_cred_match(m: re.Match[str]) -> str:
    start = m.start()
    if (
        start > 0
        and m.string[start - 1] in _URL_SCHEME_CHARS
        and not _is_line_start_progress_marks(m.string, start)
    ):
        return m.group(0)
    return f"{m.group(1)}{m.group(2)}:[REDACTED]@"


def _redact_nested_assign_value(
    val: str, next_char: str, *, _depth: int = 0
) -> str | None:
    """If ``val`` itself starts with ``name=rest`` or ``name:rest``, redact any inner secret."""
    if _depth >= 8 or ("=" not in val and ":" not in val):
        return None
    m_inner = _INNER_ASSIGN_RE.match(val)
    if m_inner is None:
        return None
    i_quote, i_key, i_sep, i_rest = m_inner.groups()
    if _is_secret_key(i_key):
        if len(i_rest) >= 2 and i_rest[0] == '"' and i_rest[-1] == '"':
            inner_dq = i_rest[1:-1]
            if inner_dq == "[REDACTED]":
                return None
            return f'{i_quote}{i_key}{i_quote}{i_sep}"[REDACTED]"'
        if len(i_rest) >= 2 and i_rest[0] == "'" and i_rest[-1] == "'":
            inner_sq = i_rest[1:-1]
            if inner_sq == "[REDACTED]":
                return None
            return f"{i_quote}{i_key}{i_quote}{i_sep}'[REDACTED]'"
        if i_rest.startswith("[REDACTED]"):
            return None
        is_eq = "=" in i_sep
        if _is_code_like_bare_value(
            i_rest,
            next_char,
            allow_dotted=(not i_key.isupper()) if is_eq else False,
        ):
            return None
        return f"{i_quote}{i_key}{i_quote}{i_sep}[REDACTED]"
    nested = _redact_nested_assign_value(i_rest, next_char, _depth=_depth + 1)
    if nested is None:
        return None
    return f"{i_quote}{i_key}{i_quote}{i_sep}{nested}"


def _starts_with_secret_inner_assign(val: str, *, _depth: int = 0) -> bool:
    """Return True if an unclosed value prefix begins with an inner secret ``name=`` / ``name:``."""
    if _depth >= 8 or ("=" not in val and ":" not in val):
        return False
    m_inner = re.match(
        r"""^(["']?)([A-Za-z_][A-Za-z0-9_-]{0,63})\1[ \t]{0,8}[:=][ \t]{0,8}(.*)$""",
        val,
    )
    if m_inner is None:
        return False
    i_key, i_rest = m_inner.group(2), m_inner.group(3)
    if _is_secret_key(i_key):
        return True
    return _starts_with_secret_inner_assign(i_rest, _depth=_depth + 1)


def _redact_quoted_text(val: str) -> str | None:
    out = _ENV_ASSIGN_RE.sub(_redact_env_assign_match, val) if "=" in val else val
    out = _COLON_ASSIGN_RE.sub(_redact_colon_assign_match, out) if ":" in out else out
    return out if out != val else None


def _redact_query_param_match(m: re.Match[str]) -> str:
    prefix, key, eq, val = m.group(1), m.group(2), m.group(3), m.group(4)
    if not _is_secret_key(key) or val == "[REDACTED]":
        return m.group(0)
    return f"{prefix}{key}{eq}[REDACTED]"


def _redact_env_assign_match(m: re.Match[str]) -> str:
    key, sep = m.group(1), m.group(2)
    dq_val, sq_val, bare_val = m.group(3), m.group(4), m.group(5)
    next_char = m.string[m.end() : m.end() + 1]
    allow_dot = dq_val is not None or sq_val is not None or key.isupper()
    matched_key = (
        _match_secret_key_at(key, m.string, m.start())
        if _has_valid_assign_boundary(m.string, m.start(), allow_dot=allow_dot)
        else None
    )
    if matched_key is None:
        if dq_val is not None:
            nested = _redact_quoted_text(dq_val)
            return f'{key}{sep}"{nested}"' if nested is not None else m.group(0)
        if sq_val is not None:
            nested = _redact_quoted_text(sq_val)
            return f"{key}{sep}'{nested}'" if nested is not None else m.group(0)
        if bare_val is not None:
            nested = _redact_nested_assign_value(bare_val, next_char)
            return f"{key}{sep}{nested}" if nested is not None else m.group(0)
        return m.group(0)
    if dq_val is not None:
        return m.group(0) if dq_val == "[REDACTED]" else f'{key}{sep}"[REDACTED]"'
    if sq_val is not None:
        return m.group(0) if sq_val == "[REDACTED]" else f"{key}{sep}'[REDACTED]'"
    if bare_val is not None:
        if bare_val.startswith("[REDACTED]"):
            return m.group(0)
        if _is_code_like_bare_value(
            bare_val, next_char, allow_dotted=not matched_key.isupper()
        ):
            return m.group(0)
    return f"{key}{sep}[REDACTED]"


def _redact_colon_assign_match(m: re.Match[str]) -> str:
    quote, key, sep = m.group(1), m.group(2), m.group(3)
    dq_val, sq_val, list_val, bare_val = (
        m.group(4),
        m.group(5),
        m.group(6),
        m.group(7),
    )
    next_char = m.string[m.end() : m.end() + 1]
    allow_dot = dq_val is not None or sq_val is not None or key.isupper()
    matched_key = (
        _match_secret_key_at(key, m.string, m.start())
        if _has_valid_assign_boundary(m.string, m.start(), allow_dot=allow_dot)
        else None
    )
    if matched_key is None:
        if dq_val is not None:
            nested = _redact_quoted_text(dq_val)
            return (
                f'{quote}{key}{quote}{sep}"{nested}"'
                if nested is not None
                else m.group(0)
            )
        if sq_val is not None:
            nested = _redact_quoted_text(sq_val)
            return (
                f"{quote}{key}{quote}{sep}'{nested}'"
                if nested is not None
                else m.group(0)
            )
        if bare_val is not None:
            nested = _redact_nested_assign_value(bare_val, next_char)
            return (
                f"{quote}{key}{quote}{sep}{nested}"
                if nested is not None
                else m.group(0)
            )
        return m.group(0)
    if not quote and _preceded_by_code_clause_keyword(m.string, m.start()):
        return m.group(0)
    if dq_val is not None:
        return (
            m.group(0)
            if dq_val == "[REDACTED]"
            else f'{quote}{key}{quote}{sep}"[REDACTED]"'
        )
    if sq_val is not None:
        return (
            m.group(0)
            if sq_val == "[REDACTED]"
            else f"{quote}{key}{quote}{sep}'[REDACTED]'"
        )
    if list_val is not None:
        if list_val == "[REDACTED]":
            return m.group(0)
        try:
            parsed = json.loads(list_val)
        except (ValueError, TypeError):
            return f"{quote}{key}{quote}{sep}[REDACTED]"
        if isinstance(parsed, list):
            return f"{quote}{key}{quote}{sep}{json.dumps(_redact_secret_value(parsed), ensure_ascii=False)}"
        return f"{quote}{key}{quote}{sep}[REDACTED]"
    if bare_val is not None:
        if bare_val.startswith("[REDACTED]"):
            return m.group(0)
        if (
            not quote
            and bare_val in _CODE_COLON_BODY_KEYWORDS
            and _line_has_code_clause_context(m.string, m.start())
        ):
            return m.group(0)
        if _is_code_like_bare_value(bare_val, next_char, allow_dotted=False):
            return m.group(0)
        if bare_val.lower() in {
            "bearer",
            "basic",
            "token",
            "digest",
            "apikey",
        } and m.string[m.end() :].lstrip().startswith("[REDACTED]"):
            return m.group(0)
    return f"{quote}{key}{quote}{sep}[REDACTED]"


def redact_secrets(text: str) -> str:
    """Redact common API keys, Bearer/Basic tokens, URL credentials, query secrets, and key assignments."""
    out = _redact_private_key_blocks(text)
    for token_pattern in _TOKEN_SECRET_PATTERNS:
        out = token_pattern.sub(_redact_token_secret_match, out)
    for pattern, repl in _SECRET_PATTERNS:
        out = pattern.sub(repl, out)
    if "://" in out:
        out = _URL_CRED_RE.sub(_redact_url_cred_match, out)
    if "=" in out:
        out = _QUERY_PARAM_RE.sub(_redact_query_param_match, out)
        out = _ENV_ASSIGN_RE.sub(_redact_env_assign_match, out)
    if ":" in out:
        out = _COLON_ASSIGN_RE.sub(_redact_colon_assign_match, out)
    return out


_STREAM_UNCLOSED_ASSIGN_RE = re.compile(
    r"""(?<![A-DG-WYZa-rt-wyz0-9_/-])(["']?)([A-Za-z_][A-Za-z0-9_-]{0,63})\1[ \t]{0,8}[:=][ \t]{0,8}(["']|\[)"""
)
_STREAM_TRAILING_ASSIGN_RE = re.compile(
    r"""(?<![A-DG-WYZa-rt-wyz0-9_/-])(["']?)([A-Za-z_][A-Za-z0-9_-]{0,63})\1[ \t]{0,8}[:=][ \t]*$"""
)
_STREAM_TRAILING_AUTH_RE = re.compile(
    r"""(?i)(?:(?:\b(?:Proxy-Authorization|Authorization)[ \t]{0,4}:[ \t]{0,4})?\b(?:Bearer|Basic|Token|Digest|ApiKey))[ \t]+$"""
)
_STREAM_TRAILING_WORD_RE = re.compile(
    r"""(?<![A-DG-WYZa-rt-wyz0-9_/-])(["']?)([A-Za-z_][A-Za-z0-9_-]{0,63})\1[ \t]+$"""
)

# Harmless progress words that may be released early in live command output
# when NOT preceded by a secret starter and NOT inside a private key block.
# Never includes `-` (which can start a PEM `-----BEGIN` header).
_CMD_HARMLESS_SYMBOL_WORD_RE = re.compile(r"^[#=*.]+$")
_CMD_HARMLESS_PERCENT_WORD_RE = re.compile(r"^\d+(?:\.\d+)?%$")
_CMD_HARMLESS_PYTEST_WORD_RE = re.compile(r"^[.FEsxX]+$")


def _stream_hold_start(text: str, start: int) -> int:
    """Return the index to hold back from so dotted/progress prefixes stay intact across stream cuts."""
    if _is_line_start_progress_marks(text, start):
        return 0
    if start > 0 and text[start - 1] == ".":
        i = start - 1
        while i > 0 and text[i - 1] in _ASSIGN_BOUNDARY_BLOCKED_CHARS:
            i -= 1
        return i
    return start


def _safe_stream_tail_cut(tail: str, *, allow_cr: bool = False) -> int:
    """Return the largest prefix length of a newline-free tail safe to redact and emit."""
    last_ws = (
        max(tail.rfind(" "), tail.rfind("\t"), tail.rfind("\r"))
        if allow_cr
        else max(tail.rfind(" "), tail.rfind("\t"))
    )
    if last_ws < 0:
        return 0
    cut = last_ws + 1

    # 0. F238: hold back from any unfinished PEM BEGIN header near the end of the tail.
    pem_search_start = max(0, len(tail) - _PEM_MARKER_MAX_LEN)
    pem_begin_idx = tail.find("-----BEGIN", pem_search_start)
    if pem_begin_idx != -1:
        cut = min(cut, pem_begin_idx)

    # 1. Never cut inside an unclosed quoted/list value of a secret (or nested secret) assignment.
    for m in _STREAM_UNCLOSED_ASSIGN_RE.finditer(tail, 0, cut):
        opener = m.group(3)
        closer = "]" if opener == "[" else opener
        if closer in tail[m.end() : cut]:
            continue
        allow_dot = opener in {'"', "'"} or m.group(2).isupper()
        is_secret = (
            _has_valid_assign_boundary(tail, m.start(), allow_dot=allow_dot)
            and _match_secret_key_at(m.group(2), tail, m.start()) is not None
        )
        if not is_secret and opener in {'"', "'"}:
            is_secret = _starts_with_secret_inner_assign(tail[m.end() : cut])
        if is_secret:
            cut = min(cut, _stream_hold_start(tail, m.start()))
            break

    # 2. Never cut right after an incomplete auth scheme, `secret_key = `, or bare `secret_key `.
    while cut > 0:
        prefix = tail[:cut]
        shrunk = False
        m_auth = _STREAM_TRAILING_AUTH_RE.search(prefix)
        if m_auth is not None:
            cut = m_auth.start()
            shrunk = True
        else:
            m_assign = _STREAM_TRAILING_ASSIGN_RE.search(prefix)
            if (
                m_assign is not None
                and _has_valid_assign_boundary(prefix, m_assign.start(), allow_dot=True)
                and _match_secret_key_at(m_assign.group(2), prefix, m_assign.start())
                is not None
            ):
                cut = _stream_hold_start(prefix, m_assign.start())
                shrunk = True
            else:
                m_word = _STREAM_TRAILING_WORD_RE.search(prefix)
                if (
                    m_word is not None
                    and _has_valid_assign_boundary(
                        prefix, m_word.start(), allow_dot=True
                    )
                    and _match_secret_key_at(m_word.group(2), prefix, m_word.start())
                    is not None
                ):
                    cut = _stream_hold_start(prefix, m_word.start())
                    shrunk = True
        if not shrunk:
            break

    return cut


def _harmless_command_progress_release_len(word: str) -> int:
    """Return how many leading chars of a trailing non-whitespace ``word`` are safe to emit live.

    Allows:
    - Symbols only from ``#``, ``=``, ``*``, or ``.`` (never ``-``)
    - Percentages such as ``10%``, ``50%``, ``90%``, ``100%``, ``12.5%``
    - Pytest progress marks (``.``, ``F``, ``E``, ``s``, ``x``, ``X``) up through the
      last ``.``, holding any trailing letters (``F``/``E``/``s``/``x``/``X``) in the
      buffer until the next ``.``, whitespace, newline, or ``flush()`` so they cannot
      detach from a following secret key name or URL scheme (F248).
    """
    if not word:
        return 0
    if _CMD_HARMLESS_SYMBOL_WORD_RE.fullmatch(word):
        return len(word)
    if _CMD_HARMLESS_PERCENT_WORD_RE.fullmatch(word):
        return len(word)
    if _CMD_HARMLESS_PYTEST_WORD_RE.fullmatch(word):
        last_dot = word.rfind(".")
        return last_dot + 1 if last_dot >= 0 else 0
    return 0


class StreamingSecretRedactor:
    """Incrementally redact secrets from streamed text chunks without leaking split secrets.

    Complete lines are redacted and released immediately. On an unfinished line,
    the trailing incomplete token and any open secret assignment or auth prefix
    are held back until a safe word/line boundary or ``flush()``.

    When ``command_output=True``, clearly harmless progress words (pytest progress
    marks through the last dot, ``#=*.`` bars, and ``N%`` percentages) are released
    immediately as long as they are not preceded by a secret starter and not inside
    a private key block.
    """

    def __init__(self, *, command_output: bool = False) -> None:
        self._buf: str = ""
        self._in_private_key: bool = False
        self._command_output: bool = command_output

    def feed(self, chunk: str) -> str:
        """Append ``chunk`` and return the newly safe, redacted prefix (may be empty)."""
        if not chunk:
            return ""
        self._buf += chunk
        emitted_parts: list[str] = []

        while True:
            if self._in_private_key:
                m_begin = _PEM_BEGIN_PRIVATE_RE.match(self._buf)
                if m_begin is None:
                    self._in_private_key = False
                    continue
                end_idx, complete = _find_private_key_block_end(
                    self._buf, m_begin.end(), eof=False
                )
                if not complete:
                    break
                self._buf = self._buf[end_idx:]
                self._in_private_key = False
                emitted_parts.append("[REDACTED]")
                continue

            m_priv = _PEM_BEGIN_PRIVATE_RE.search(self._buf)
            if m_priv is not None:
                before = self._buf[: m_priv.start()]
                if before:
                    emitted_parts.append(redact_secrets(before))
                self._buf = self._buf[m_priv.start() :]
                self._in_private_key = True
                continue

            last_nl = self._buf.rfind("\n")
            if last_nl != -1:
                complete_lines = self._buf[: last_nl + 1]
                self._buf = self._buf[last_nl + 1 :]
                emitted_parts.append(redact_secrets(complete_lines))

            if self._buf:
                last_ws = (
                    max(
                        self._buf.rfind(" "),
                        self._buf.rfind("\t"),
                        self._buf.rfind("\r"),
                    )
                    if self._command_output
                    else max(self._buf.rfind(" "), self._buf.rfind("\t"))
                )
                ws_cut = last_ws + 1 if last_ws >= 0 else 0
                cut = _safe_stream_tail_cut(self._buf, allow_cr=self._command_output)
                if cut > 0:
                    safe_prefix = self._buf[:cut]
                    self._buf = self._buf[cut:]
                    emitted_parts.append(redact_secrets(safe_prefix))
                    ws_cut = max(0, ws_cut - cut)

                # For live command output only, release a trailing harmless progress prefix
                # when nothing before it was held back as a secret starter.
                if (
                    self._command_output
                    and self._buf
                    and cut == (last_ws + 1 if last_ws >= 0 else 0)
                    and ws_cut == 0
                ):
                    rel_len = _harmless_command_progress_release_len(self._buf)
                    if rel_len > 0:
                        emitted_parts.append(self._buf[:rel_len])
                        self._buf = self._buf[rel_len:]
            break

        return "".join(emitted_parts)

    def flush(self) -> str:
        """Redact and release any remaining buffered text."""
        self._in_private_key = False
        if not self._buf:
            return ""
        out = redact_secrets(self._buf)
        self._buf = ""
        return out

    def reset(self) -> None:
        """Discard any buffered text without releasing it (e.g. on model fallback/error)."""
        self._buf = ""
        self._in_private_key = False


def redact_structure(value: Any) -> Any:
    """Recursively redact secrets in dicts, lists, and JSON-encoded strings.

    Hides non-empty string values (including inside lists/nested objects) under
    secret-like keys (``password``, ``PGPASSWORD``, ``MYSQL_PWD``, ``token``,
    ``api_key``, ``secret``, ``authorization``, ``cookie``, ``private_key``,
    ``client_secret``, etc.) at any nesting depth while leaving numeric values
    such as ``max_tokens: 4096`` untouched, and applies ``redact_secrets`` to all
    remaining strings.
    """
    if isinstance(value, str):
        stripped = value.strip()
        if (stripped.startswith("{") and stripped.endswith("}")) or (
            stripped.startswith("[") and stripped.endswith("]")
        ):
            try:
                parsed = json.loads(value)
            except (ValueError, TypeError):
                parsed = None
            if isinstance(parsed, (dict, list)):
                redacted_parsed = redact_structure(parsed)
                if redacted_parsed != parsed:
                    return json.dumps(redacted_parsed, ensure_ascii=False)
                return value
        return redact_secrets(value)
    if isinstance(value, dict):
        out: dict[Any, Any] = {}
        for k, v in value.items():
            if _is_secret_key(str(k)):
                out[k] = _redact_secret_value(v)
            else:
                out[k] = redact_structure(v)
        return out
    if isinstance(value, list):
        return [redact_structure(item) for item in value]
    if isinstance(value, tuple):
        return tuple(redact_structure(item) for item in value)
    return value


def format_trace_summary(
    head_text: str, *, max_chars: int = MAX_SUMMARY_TRACE_CHARS
) -> str:
    """Redact secrets and truncate with an explicit marker if over max_chars."""
    redacted = redact_secrets(head_text)
    if len(redacted) <= max_chars:
        return redacted
    marker = "\n... [truncated]"
    return redacted[: max(0, max_chars - len(marker))] + marker


_GIT_PORCELAIN_RE = re.compile(r"^[ MADRCU?!]{1,2}\s+(.+)$")

TokenCounter = Callable[[str], int]
HistorySummarizer = Callable[[list[str], str], str | None]

_CUSTOM_MODEL_WINDOWS: dict[str, int] = {}
_ACTIVE_TOKEN_COUNTER: TokenCounter | None = None


def chars_per_token_counter(text: str) -> int:
    """Fast default stdlib heuristic (~4 chars/token)."""
    return len(text) // CHARS_PER_TOKEN


def make_tiktoken_counter(encoding_name: str = "o200k_base") -> TokenCounter | None:
    """Return a hash-keyed LRU-cached tiktoken counter if available, else None."""
    try:
        import tiktoken

        enc = tiktoken.get_encoding(encoding_name)
    except Exception:  # noqa: BLE001
        return None

    cache: OrderedDict[tuple[int, bytes], int] = OrderedDict()
    max_entries = 2048

    def _count(text: str) -> int:
        key = (
            len(text),
            hashlib.blake2b(text.encode("utf-8"), digest_size=16).digest(),
        )
        cached = cache.get(key)
        if cached is not None:
            cache.move_to_end(key)
            return cached
        val = len(enc.encode(text, disallowed_special=()))
        cache[key] = val
        if len(cache) > max_entries:
            cache.popitem(last=False)
        return val

    return _count


def set_token_counter(counter: TokenCounter | None) -> None:
    """Swap the active token counter (pass None to restore the default chars // 4 counter)."""
    global _ACTIVE_TOKEN_COUNTER
    _ACTIVE_TOKEN_COUNTER = counter


def get_token_counter() -> TokenCounter:
    """Return the currently active token counter."""
    return _ACTIVE_TOKEN_COUNTER or chars_per_token_counter


def register_model_context_window(model_spec: str, tokens: int) -> None:
    """Register or update a dynamically discovered context window (e.g. from OpenRouter/Ollama)."""
    if tokens > 0:
        _CUSTOM_MODEL_WINDOWS[model_spec.strip().lower()] = tokens


def parse_git_status_porcelain(output: str) -> list[str]:
    """Parse `git status --porcelain` stdout into deduplicated relative file paths."""
    paths: list[str] = []
    for raw_line in output.splitlines():
        m = _GIT_PORCELAIN_RE.match(raw_line)
        if not m:
            continue
        path_part = m.group(1).strip()
        if not path_part:
            continue
        # Handle renames/copies: "old/path -> new/path"
        if " -> " in path_part:
            path_part = path_part.rsplit(" -> ", 1)[1].strip()
        if len(path_part) >= 2 and path_part[0] == '"' and path_part[-1] == '"':
            path_part = path_part[1:-1]
        if path_part and path_part not in paths:
            paths.append(path_part)
    return paths


def context_window_for_model(
    model_spec: str,
    *,
    context_window_override: int | None = None,
) -> int:
    """Return a conservative context window (tokens) for a 'provider:model' spec.

    Priority: explicit `context_window_override` -> provider env (`OLLAMA_NUM_CTX` /
    `LMSTUDIO_CONTEXT_LENGTH`) -> dynamically registered model windows -> built-in table.
    """
    if context_window_override is not None and context_window_override > 0:
        return context_window_override

    spec = model_spec.strip().lower()
    provider, _, model_name = spec.partition(":")

    if provider == "ollama":
        raw_ctx = os.getenv("OLLAMA_NUM_CTX", "").strip()
        if raw_ctx:
            try:
                parsed = int(raw_ctx)
                if parsed > 0:
                    return parsed
            except ValueError:
                pass
    elif provider == "lmstudio":
        raw_ctx = os.getenv("LMSTUDIO_CONTEXT_LENGTH", "").strip()
        if raw_ctx:
            try:
                parsed = int(raw_ctx)
                if parsed > 0:
                    return parsed
            except ValueError:
                pass

    if spec in _CUSTOM_MODEL_WINDOWS:
        return _CUSTOM_MODEL_WINDOWS[spec]

    if provider in {"ollama", "lmstudio"}:
        return 32_000
    if provider == "anthropic" or model_name.startswith("anthropic/"):
        name = model_name.removeprefix("anthropic/").replace(".", "-")
        if name.startswith(
            (
                "claude-fable",
                "claude-mythos",
                "claude-opus-5",
                "claude-opus-4-8",
                "claude-opus-4-7",
                "claude-opus-4-6",
                "claude-sonnet-5",
                "claude-sonnet-4-6",
                "claude-haiku-5-5",
            )
        ):
            return 1_000_000
        return 200_000
    if model_name.startswith("google/") or "gemini" in model_name:
        return 256_000
    if provider == "openai" or model_name.startswith("openai/"):
        if "gpt-4.1" in model_name:
            return 1_000_000
        if (
            "gpt-4o" in model_name
            or "o3-mini" in model_name
            or "gpt-4-turbo" in model_name
        ):
            return 128_000
        return 200_000
    return 128_000


def compaction_threshold_for_model(
    model_spec: str,
    *,
    ratio: float = DEFAULT_COMPACTION_RATIO,
    context_window_override: int | None = None,
) -> int:
    """Return the token threshold at which compaction triggers for a given model."""
    return int(
        context_window_for_model(
            model_spec, context_window_override=context_window_override
        )
        * ratio
    )


def estimate_text_tokens(
    text: str,
    *,
    token_counter: TokenCounter | None = None,
) -> int:
    """Count tokens using the provided or active swappable token counter."""
    if not text:
        return 0
    counter = token_counter or get_token_counter()
    return counter(text)


def measure_overhead_tokens(
    instructions: str,
    tool_schemas: list[dict[str, Any]] | None = None,
    *,
    token_counter: TokenCounter | None = None,
) -> int:
    """Measure system-prompt + tool-schema token overhead instead of guessing 4k."""
    if not instructions and not tool_schemas:
        return DEFAULT_OVERHEAD_TOKENS
    total = estimate_text_tokens(instructions, token_counter=token_counter)
    if tool_schemas:
        serialized = json.dumps(tool_schemas, sort_keys=True, separators=(",", ":"))
        total += estimate_text_tokens(serialized, token_counter=token_counter)
    return max(200, total)


def estimate_tokens(
    messages: list[TranscriptMessage],
    *,
    overhead_tokens: int = 0,
    token_counter: TokenCounter | None = None,
) -> int:
    """Estimate tokens across message parts using the active counter plus optional overhead."""
    counter = token_counter or get_token_counter()
    if counter is chars_per_token_counter:
        total_chars = 0
        for msg in messages:
            for part in msg.parts:
                if isinstance(part, TextItem):
                    total_chars += len(str(part.content))
                elif isinstance(part, ToolCallItem):
                    total_chars += len(part.tool_name) + len(str(part.args))
                elif isinstance(part, ToolResultItem):
                    total_chars += len(part.tool_name) + len(str(part.content))
        base = total_chars // CHARS_PER_TOKEN
        return base + (overhead_tokens if messages else 0)

    total = 0
    for msg in messages:
        for part in msg.parts:
            if isinstance(part, TextItem):
                total += counter(str(part.content))
            elif isinstance(part, ToolCallItem):
                total += counter(part.tool_name) + counter(str(part.args))
            elif isinstance(part, ToolResultItem):
                total += counter(part.tool_name) + counter(str(part.content))
    return total + (overhead_tokens if messages else 0)


# ---------------------------------------------------------------------------
# Item 4: User-only pinned rule extraction with count & length safeguards
# ---------------------------------------------------------------------------


def extract_pins_from_text(text: str) -> list[str]:
    """Extract '!PIN -> ...' rules from a single user text string (keeps newest MAX_PINNED_RULES)."""
    rules: list[str] = []
    for line in text.splitlines():
        match = PIN_LINE_RE.match(line)
        if not match:
            continue
        directive = match.group(1).strip()
        if not directive:
            continue
        if len(directive) > MAX_PIN_LENGTH:
            directive = directive[:MAX_PIN_LENGTH].rstrip()
        if directive not in rules:
            rules.append(directive)
    return rules[-MAX_PINNED_RULES:]


def extract_pinned_instructions(messages: list[TranscriptMessage]) -> list[str]:
    """Extract verbatim '!PIN ->' directives from user TextItems in request messages ONLY.

    Keeps the newest MAX_PINNED_RULES rules so newly pinned rules are never silently dropped.
    """
    pinned: list[str] = []
    for msg in messages:
        if msg.role != "request":
            continue
        for part in msg.parts:
            if not isinstance(part, TextItem):
                continue
            part_text = str(part.content)
            if is_mel_note(part_text) or is_date_note(part_text):
                continue
            for directive in extract_pins_from_text(part_text):
                if directive not in pinned:
                    pinned.append(directive)
    return pinned[-MAX_PINNED_RULES:]


# ---------------------------------------------------------------------------
# Step 0: Structured summary block parser & renderer (pure text/list helpers)
# ---------------------------------------------------------------------------


def _is_summary_block(text: str) -> bool:
    return SUMMARY_MARKER in text or bool(LEGACY_COMPACT_RE.search(text))


def extract_todos_from_transcript(
    messages: Sequence[TranscriptMessage],
) -> list[TodoItem]:
    """Reconstruct the active session todo list from message history.

    Walks the transcript in order:
    - A compaction summary's ``## Todo list`` section seeds the current list.
    - Mel's user-clear note resets the list to empty.
    - Each successful ``todo_write`` call replaces the list; failed calls are ignored.
    """
    current: list[TodoItem] = []
    calls_by_id: dict[str, Any] = {}
    for msg in messages:
        for part in msg.parts:
            if isinstance(part, TextItem) and msg.role == "request":
                text = str(part.content)
                if _is_summary_block(text):
                    parsed_summary = parse_summary_block(text)
                    if parsed_summary is not None:
                        current = list(parsed_summary.todos)
                if TODO_CARRYOVER_HEADER in text:
                    _, _, after = text.partition(TODO_CARRYOVER_HEADER)
                    current = parse_todo_summary_lines(after)
                if TODO_CLEARED_NOTE in text:
                    current = []
            elif isinstance(part, OpaqueItem) and msg.role == "request":
                raw_content = getattr(part.raw, "content", "")
                if isinstance(raw_content, str):
                    if TODO_CARRYOVER_HEADER in raw_content:
                        _, _, after = raw_content.partition(TODO_CARRYOVER_HEADER)
                        current = parse_todo_summary_lines(after)
                    if TODO_CLEARED_NOTE in raw_content:
                        current = []
            elif isinstance(part, ToolCallItem) and part.tool_name == "todo_write":
                calls_by_id[part.tool_call_id] = part.args
            elif isinstance(part, ToolResultItem) and part.tool_name == "todo_write":
                out_str = str(part.content).strip()
                lower = out_str.lower()
                if lower.startswith(("error:", "[denied]", "traceback")):
                    continue
                raw_args = calls_by_id.get(part.tool_call_id)
                if isinstance(raw_args, str):
                    try:
                        raw_args = json.loads(raw_args)
                    except (ValueError, TypeError):
                        raw_args = None
                if isinstance(raw_args, dict) and "items" in raw_args:
                    try:
                        current = validate_todo_items(raw_args["items"])
                    except (ValueError, TypeError):
                        continue
    return current


def parse_summary_block(text: str) -> SummarySections | None:
    """Parse a structured (or legacy unlabelled) summary block into SummarySections."""
    if not _is_summary_block(text):
        return None

    sections = SummarySections(pinned_rules=extract_pins_from_text(text))
    body = text.strip()
    if body.startswith(PINNED_HEADER):
        _, _, rest = body.partition("\n\n")
        body = rest.strip()
    if body.startswith(SUMMARY_MARKER):
        body = body[len(SUMMARY_MARKER) :].strip()

    # New labelled format
    if SUMMARY_MARKER in text and (
        SECTION_TODO in body
        or SECTION_APPROVED_PLAN in body
        or SECTION_GOAL in body
        or SECTION_HISTORY in body
    ):
        header_re = re.compile(
            rf"^({re.escape(SECTION_TODO)}|{re.escape(SECTION_APPROVED_PLAN)}|"
            rf"{re.escape(SECTION_GOAL)}|"
            rf"{re.escape(SECTION_CURRENT)}|{re.escape(SECTION_EARLIER)}|"
            rf"{re.escape(SECTION_STATE)}|{re.escape(SECTION_HISTORY)})$",
            re.MULTILINE,
        )
        # Protect any headings inside the delimited approved plan block from being
        # mistaken for top-level summary section headers (F89), and only recognize
        # ## Approved plan when it is Mel's delimited block at the top of the summary
        # (never pasted user text inside ## Original goal / ## Earlier user requests).
        plan_span: tuple[int, int] | None = None
        goal_match = re.search(rf"^{re.escape(SECTION_GOAL)}$", body, re.MULTILINE)
        plan_hdr_prefix = f"{SECTION_APPROVED_PLAN}\n{APPROVED_PLAN_START}\n"
        ph_idx = body.find(plan_hdr_prefix)
        if ph_idx != -1 and (goal_match is None or ph_idx < goal_match.start()):
            ps_idx = ph_idx + len(SECTION_APPROVED_PLAN) + 1
            pe_idx = body.find(APPROVED_PLAN_END, ps_idx + len(APPROVED_PLAN_START))
            if pe_idx != -1:
                plan_span = (ps_idx, pe_idx + len(APPROVED_PLAN_END))
        matches: list[re.Match[str]] = []
        for m in header_re.finditer(body):
            if plan_span is not None and plan_span[0] <= m.start() < plan_span[1]:
                continue
            if m.group(1) == SECTION_APPROVED_PLAN and (
                plan_span is None or m.start() != ph_idx
            ):
                continue
            matches.append(m)
        for i, m in enumerate(matches):
            label = m.group(1)
            start = m.end()
            end = matches[i + 1].start() if i + 1 < len(matches) else len(body)
            content = body[start:end].strip()
            if label == SECTION_TODO:
                sections.todos = parse_todo_summary_lines(content)
            elif label == SECTION_APPROVED_PLAN and plan_span is not None:
                raw_inner = body[
                    plan_span[0] + len(APPROVED_PLAN_START) : plan_span[1]
                    - len(APPROVED_PLAN_END)
                ]
                sections.approved_plan = raw_inner.strip()
            elif label == SECTION_GOAL:
                sections.original_goal = content
            elif label == SECTION_CURRENT:
                sections.current_task = content
            elif label == SECTION_EARLIER:
                if content:
                    blocks = [b.strip() for b in content.split("\n---\n") if b.strip()]
                    sections.earlier_requests.extend(blocks)
            elif label == SECTION_STATE:
                sub = ""
                for line in content.splitlines():
                    ln = line.strip()
                    if not ln:
                        continue
                    if ln.startswith("### "):
                        sub = ln[4:].strip().lower()
                        if sub.startswith("files changed") and "git" in sub:
                            sections.files_changed_source = "git"
                        continue
                    if ln.startswith("- "):
                        val = ln[2:].strip()
                        if sub.startswith("files changed"):
                            if not val.startswith("... (+"):
                                sections.files_changed.append(val)
                        elif sub.startswith("commands run"):
                            sections.commands_run.append(val)
                        elif sub.startswith(
                            ("check & test results", "last test result")
                        ):
                            if ":" in val:
                                tool_k, _, tool_v = val.partition(":")
                                sections.check_results[tool_k.strip()] = tool_v.strip()
                        elif sub.startswith("open errors"):
                            sections.open_errors.append(val)
                        elif ln.startswith("- Files changed:"):
                            sections.files_changed.extend(
                                x.strip()
                                for x in ln.split(":", 1)[1].split(",")
                                if x.strip()
                            )
                        elif ln.startswith("- Commands run:"):
                            sections.commands_run.extend(
                                x.strip()
                                for x in ln.split(":", 1)[1].split(";")
                                if x.strip()
                            )
                        elif ln.startswith("- Last test result:"):
                            rest = ln.split(":", 1)[1].strip()
                            if ":" in rest:
                                tool_k, _, tool_v = rest.partition(":")
                                sections.check_results[tool_k.strip()] = tool_v.strip()
                        elif ln.startswith("- Open errors:"):
                            sections.open_errors.extend(
                                x.strip()
                                for x in ln.split(":", 1)[1].split(";")
                                if x.strip()
                            )
            elif label == SECTION_HISTORY:
                lines = [
                    ln
                    for ln in content.splitlines()
                    if ln.strip() and not ln.strip().startswith(COMPACT_HEADER)
                ]
                sections.history_entries.extend(lines)
        return sections

    # Legacy unlabelled format: before "[Context compacted" = goal, after = history summary
    if COMPACT_HEADER in body:
        before, _, after = body.partition(COMPACT_HEADER)
        sections.original_goal = before.strip()
        after_lines = after.splitlines()
        hist_lines = [ln for ln in after_lines[1:] if ln.strip()]
        sections.history_entries = hist_lines
        return sections

    return None


def _trim_earlier_requests(requests: list[str]) -> list[str]:
    """Keep earlier requests within total char budget, dropping oldest first."""
    trimmed: list[str] = []
    for req in requests:
        if len(req) > MAX_EARLIER_REQUEST_CHARS:
            req = req[:MAX_EARLIER_REQUEST_CHARS].rstrip() + " [truncated]"
        trimmed.append(req)

    total = sum(len(r) for r in trimmed)
    dropped = 0
    while trimmed and total > MAX_EARLIER_REQUESTS_TOTAL_CHARS:
        removed = trimmed.pop(0)
        total -= len(removed)
        dropped += 1
    if dropped:
        trimmed.insert(0, f"... [{dropped} earlier user request(s) omitted] ...")
    return trimmed


def _entry_priority(line: str) -> int:
    """Lower number = trimmed first when history summary exceeds MAX_DIGEST_CHARS."""
    stripped = line.strip()
    for tool in READ_ONLY_TOOLS:
        if stripped.startswith((f"- [call] {tool}(", f"-> [result:{tool}]")):
            return 1
    if stripped.startswith("- [assistant]"):
        return 2
    return 3


def _trim_history_entries(
    entries: list[str], *, max_chars: int = MAX_DIGEST_CHARS
) -> list[str]:
    """Trim history entries by priority when over max_chars, merging omitted counts."""
    omitted_counts = {1: 0, 2: 0, 3: 0}
    raw_entries: list[str] = []
    for line in entries:
        stripped = line.strip()
        if m := OMITTED_RO_RE.match(stripped):
            omitted_counts[1] += int(m.group(1))
        elif m := OMITTED_ASST_RE.match(stripped):
            omitted_counts[2] += int(m.group(1))
        elif m := OMITTED_OTHER_RE.match(stripped):
            omitted_counts[3] += int(m.group(1))
        else:
            raw_entries.append(line)

    def _notes() -> list[str]:
        out: list[str] = []
        if omitted_counts[1]:
            out.append(f"... [{omitted_counts[1]} earlier read-only steps omitted] ...")
        if omitted_counts[2]:
            out.append(f"... [{omitted_counts[2]} earlier assistant notes omitted] ...")
        if omitted_counts[3]:
            out.append(f"... [{omitted_counts[3]} earlier steps omitted] ...")
        return out

    def _size(lst: list[str]) -> int:
        return sum(len(x) + 1 for x in lst)

    if _size(_notes()) + _size(raw_entries) <= max_chars:
        return [*_notes(), *raw_entries]

    # Pass 1: deduplicate repeated read-only calls AND their immediately following result line
    seen_reads: set[str] = set()
    working: list[str] = []
    i = 0
    while i < len(raw_entries):
        line = raw_entries[i]
        stripped = line.strip()
        if _entry_priority(line) == 1 and stripped.startswith("- [call] "):
            if stripped in seen_reads:
                omitted_counts[1] += 1
                if i + 1 < len(raw_entries) and raw_entries[i + 1].strip().startswith(
                    "-> [result:"
                ):
                    i += 1
                i += 1
                continue
            seen_reads.add(stripped)
        working.append(line)
        i += 1

    for prio in (1, 2, 3):
        if _size(_notes()) + _size(working) <= max_chars:
            break
        kept: list[str] = []
        for idx, line in enumerate(working):
            if _size(_notes()) + _size(kept) + _size(working[idx:]) <= max_chars:
                kept.extend(working[idx:])
                break
            if _entry_priority(line) == prio:
                omitted_counts[prio] += 1
            else:
                kept.append(line)
        working = kept

    return [*_notes(), *working]


def render_summary_block(sections: SummarySections) -> str:
    """Render SummarySections into the canonical labelled summary block."""
    parts: list[str] = []
    if sections.pinned_rules:
        pinned_lines = "\n".join(
            f"- {PIN_KEYWORD} -> {rule}"
            for rule in sections.pinned_rules[-MAX_PINNED_RULES:]
        )
        parts.append(f"{PINNED_HEADER}\n{pinned_lines}")

    parts.append(SUMMARY_MARKER)

    if sections.todos:
        todo_lines = "\n".join(render_todo_summary_lines(sections.todos))
        parts.append(
            f"{SECTION_TODO}\n"
            "Snapshot at compaction time; your latest todo_write replaces it.\n"
            f"{todo_lines}"
        )

    if sections.approved_plan:
        safe_plan = sections.approved_plan.replace(APPROVED_PLAN_START, "").replace(
            APPROVED_PLAN_END, ""
        )
        parts.append(
            f"{SECTION_APPROVED_PLAN}\n"
            f"{APPROVED_PLAN_START}\n"
            f"{safe_plan}\n"
            f"{APPROVED_PLAN_END}"
        )

    def _strip_plan_markers(text: str) -> str:
        return text.replace(APPROVED_PLAN_START, "").replace(APPROVED_PLAN_END, "")

    if sections.original_goal:
        parts.append(f"{SECTION_GOAL}\n{_strip_plan_markers(sections.original_goal)}")

    if sections.current_task and sections.current_task != sections.original_goal:
        parts.append(f"{SECTION_CURRENT}\n{_strip_plan_markers(sections.current_task)}")

    earlier = _trim_earlier_requests(
        [
            _strip_plan_markers(r)
            for r in sections.earlier_requests
            if r and r != sections.original_goal and r != sections.current_task
        ]
    )
    if earlier:
        parts.append(f"{SECTION_EARLIER}\n" + "\n---\n".join(earlier))

    state_blocks: list[str] = []
    if sections.files_changed:
        files_heading = (
            "### Files changed (editing tools + git)"
            if sections.files_changed_source == "git"
            else "### Files changed (by editing tools)"
        )
        shown_files = sections.files_changed[:MAX_FILES_CHANGED_DISPLAY]
        file_lines = [f"- {p}" for p in shown_files]
        extra_count = len(sections.files_changed) - len(shown_files)
        if extra_count > 0:
            file_lines.append(f"- ... (+{extra_count} more)")
        state_blocks.append(f"{files_heading}\n" + "\n".join(file_lines))
    if sections.commands_run:
        state_blocks.append(
            "### Commands run\n"
            + "\n".join(f"- {c}" for c in sections.commands_run[-10:])
        )
    if sections.check_results:
        state_blocks.append(
            "### Check & test results\n"
            + "\n".join(f"- {k}: {v}" for k, v in sections.check_results.items())
        )
    if sections.open_errors:
        state_blocks.append(
            "### Open errors (may be stale)\n"
            + "\n".join(f"- {e}" for e in sections.open_errors[-5:])
        )
    if state_blocks:
        parts.append(f"{SECTION_STATE}\n" + "\n".join(state_blocks))

    history = _trim_history_entries(sections.history_entries)
    hist_body = "\n".join(history) if history else "(no earlier tool steps)"
    parts.append(f"{SECTION_HISTORY}\n{COMPACT_HEADER} summary]\n{hist_body}")

    return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# Item 3: Tool output shortening (pure text helper + message pass)
# ---------------------------------------------------------------------------


def shorten_text_head_tail(
    text: str,
    max_chars: int,
    *,
    call_id: str | None = None,
    total_lines: int | None = None,
) -> str:
    """Shorten oversized text to head + tail lines with an explicit cut note."""
    if len(text) <= max_chars:
        return text

    lines = text.splitlines()
    reported_total = total_lines if total_lines is not None else len(lines)
    keep_budget = max(200, max_chars - 120)
    head_budget = keep_budget // 2
    tail_budget = keep_budget - head_budget

    head_lines: list[str] = []
    used = 0
    for ln in lines:
        if used + len(ln) + 1 > head_budget:
            break
        head_lines.append(ln)
        used += len(ln) + 1

    tail_lines: list[str] = []
    used = 0
    for ln in reversed(lines[len(head_lines) :]):
        if used + len(ln) + 1 > tail_budget:
            break
        tail_lines.append(ln)
        used += len(ln) + 1
    tail_lines.reverse()

    if not head_lines and not tail_lines:
        cut_chars = len(text) - keep_budget
        if call_id:
            mid = (
                f"\n... [{cut_chars:,} characters cut; "
                f"use recall_output('{call_id}', start_line, end_line)] ...\n"
            )
        else:
            mid = f"\n... [{cut_chars:,} characters cut; rerun the command to see them] ...\n"
        return text[:head_budget] + mid + text[-tail_budget:]

    kept_lines = len(head_lines) + len(tail_lines)
    cut_lines = max(0, reported_total - kept_lines)
    kept_chars = sum(len(x) for x in head_lines) + sum(len(x) for x in tail_lines)
    cut_chars = max(0, len(text) - kept_chars)
    if call_id:
        note = (
            f"... [{cut_lines:,} of {reported_total:,} lines cut; "
            f"use recall_output('{call_id}', start_line, end_line)] ..."
        )
    else:
        note = (
            f"... [{cut_lines:,} lines / {cut_chars:,} characters cut; "
            "rerun the command to see them] ..."
        )
    return "\n".join([*head_lines, note, *tail_lines])


def shorten_tool_outputs(
    messages: list[TranscriptMessage],
    *,
    max_tokens: int,
    overhead_tokens: int = DEFAULT_OVERHEAD_TOKENS,
    older_limit_chars: int = OLDER_TOOL_RESULT_MAX_CHARS,
    latest_limit_chars: int = LATEST_TOOL_RESULT_MAX_CHARS,
    force: bool = False,
    store: OutputStore | None = None,
) -> list[TranscriptMessage]:
    """Shorten oversized ToolResultItems (oldest & largest first), preserving call IDs.

    When store is provided, saves the original full output under part.tool_call_id
    before shortening and references recall_output() in the cut note.
    When force=True (explicit /compact), applies per-result caps even if total history fits.
    """
    positions: list[tuple[int, int, int]] = []
    for mi, msg in enumerate(messages):
        if msg.role != "request":
            continue
        for pi, part in enumerate(msg.parts):
            if isinstance(part, ToolResultItem):
                positions.append((mi, pi, len(str(part.content))))

    if not positions:
        return list(messages)

    latest_pos = (positions[-1][0], positions[-1][1])
    older_candidates = [
        (mi, pi, ln)
        for (mi, pi, ln) in positions
        if (mi, pi) != latest_pos and ln > older_limit_chars
    ]
    older_candidates.sort(key=lambda item: (item[0], -item[2]))

    latest_candidates = [
        (mi, pi, ln)
        for (mi, pi, ln) in positions
        if (mi, pi) == latest_pos and ln > latest_limit_chars
    ]

    result = list(messages)
    for mi, pi, _ in [*older_candidates, *latest_candidates]:
        if (
            not force
            and estimate_tokens(result, overhead_tokens=overhead_tokens) <= max_tokens
        ):
            break
        msg = result[mi]
        part = msg.parts[pi]
        if not isinstance(part, ToolResultItem):
            continue
        limit = latest_limit_chars if (mi, pi) == latest_pos else older_limit_chars
        full_text = str(part.content)
        stored = False
        orig_lines: int | None = None
        if store is not None:
            if part.tool_call_id not in store:
                store.put(part.tool_call_id, full_text)
            stored = part.tool_call_id in store
            if stored:
                orig_lines = store.line_count(part.tool_call_id)
        shortened = shorten_text_head_tail(
            full_text,
            limit,
            call_id=part.tool_call_id if stored else None,
            total_lines=orig_lines,
        )
        new_part = dataclasses.replace(part, content=shortened)
        new_parts = list(msg.parts)
        new_parts[pi] = new_part
        result[mi] = dataclasses.replace(msg, parts=new_parts)

    return result


# ---------------------------------------------------------------------------
# Core compaction (Steps 0, 1, 2, 3)
# ---------------------------------------------------------------------------


def _summarize_step_entries(messages: list[TranscriptMessage]) -> list[str]:
    """Convert non-user-prompt messages into concise step lines."""
    lines: list[str] = []
    for msg in messages:
        for part in msg.parts:
            if isinstance(part, ToolCallItem):
                args_str = str(part.args).replace("\n", " ")[:140]
                lines.append(f"- [call] {part.tool_name}({args_str})")
            elif isinstance(part, ToolResultItem):
                raw = str(part.content).strip()
                first_line = raw.splitlines()[0][:140] if raw else ""
                m_recall = re.search(r"use recall_output\('([^']+)'", raw)
                recall_hint = (
                    f" (full output: recall_output('{m_recall.group(1)}'))"
                    if m_recall
                    else ""
                )
                lines.append(
                    f"  -> [result:{part.tool_name}] {first_line}{recall_hint}"
                )
            elif isinstance(part, TextItem) and msg.role == "response":
                raw = part.content.strip()
                snippet = raw.splitlines()[0][:160] if raw else ""
                if snippet:
                    lines.append(f"- [assistant] {snippet}")
    return lines


def _extract_user_prompts(messages: list[TranscriptMessage]) -> list[str]:
    prompts: list[str] = []
    for msg in messages:
        if msg.role != "request":
            continue
        for part in msg.parts:
            if isinstance(part, TextItem):
                text = str(part.content).strip()
                if text and not _is_summary_block(text) and not is_date_note(text):
                    prompts.append(text)
    return prompts


def compact_messages(
    messages: list[TranscriptMessage],
    *,
    keep_recent: int = DEFAULT_KEEP_RECENT,
    git_changed_files: list[str] | Callable[[], list[str] | None] | None = None,
    summarizer: HistorySummarizer | None = None,
    todos_override: list[TodoItem] | None = None,
    approved_plan_override: str | None = None,
) -> list[TranscriptMessage]:
    """Compact older turns into a structured summary block while preserving rules, goals, and recent pairs."""
    if not messages:
        return messages

    first_text = ""
    if messages[0].role == "request":
        first_text = "\n".join(
            str(p.content)
            for p in messages[0].parts
            if isinstance(p, TextItem) and not is_date_note(str(p.content))
        ).strip()
    prev_summary = parse_summary_block(first_text)

    # Choose split_idx so messages[split_idx] is a response (never an orphaned ToolResultItem)
    if len(messages) <= keep_recent + 1:
        return messages

    split_idx = len(messages) - keep_recent
    while split_idx > 1 and messages[split_idx].role != "response":
        split_idx -= 1

    if split_idx <= 1:
        return messages

    middle = messages[1:split_idx]
    kept_recent = messages[split_idx:]

    # 1. Start from previous summary block (or create fresh sections from messages[0])
    if prev_summary is not None:
        sections = SummarySections(
            pinned_rules=list(prev_summary.pinned_rules),
            todos=list(prev_summary.todos),
            approved_plan=prev_summary.approved_plan,
            original_goal=prev_summary.original_goal,
            current_task=prev_summary.current_task,
            earlier_requests=list(prev_summary.earlier_requests),
            files_changed=list(prev_summary.files_changed),
            files_changed_source=prev_summary.files_changed_source,
            commands_run=list(prev_summary.commands_run),
            check_results=dict(prev_summary.check_results),
            open_errors=list(prev_summary.open_errors),
            history_entries=list(prev_summary.history_entries),
        )
    else:
        sections = SummarySections(original_goal=first_text)

    # 2. Refresh pinned rules, active todo list, and approved plan across the entire conversation
    sections.pinned_rules = extract_pinned_instructions(messages)
    sections.todos = (
        list(todos_override)
        if todos_override is not None
        else extract_todos_from_transcript(messages)
    )
    if approved_plan_override is not None:
        sections.approved_plan = approved_plan_override.strip()
    else:
        extracted_plan = extract_approved_plan_from_transcript(messages)
        if extracted_plan:
            sections.approved_plan = extracted_plan

    # 3. Incorporate user prompts from the newly compacted middle slice (Item 2)
    middle_prompts = _extract_user_prompts(middle)
    recent_has_user_prompt = bool(_extract_user_prompts(kept_recent))

    for prompt in middle_prompts:
        if prompt == sections.original_goal:
            continue
        if (
            sections.current_task
            and sections.current_task != prompt
            and sections.current_task not in sections.earlier_requests
        ):
            sections.earlier_requests.append(sections.current_task)
        sections.current_task = prompt

    # If the latest prompt is still inside kept_recent, move current_task into earlier_requests
    if recent_has_user_prompt and sections.current_task:
        if (
            sections.current_task != sections.original_goal
            and sections.current_task not in sections.earlier_requests
        ):
            sections.earlier_requests.append(sections.current_task)
        sections.current_task = ""

    # 4. Update Working State (files changed, commands + exit codes, tests, errors)
    _update_working_state(sections, middle)
    resolved_git = (
        git_changed_files() if callable(git_changed_files) else git_changed_files
    )
    if resolved_git is not None:
        # Keep editing-tool paths first; refresh git-only paths so committed/reverted files clear
        tool_paths = [p for p in sections.files_changed if not p.endswith(" (git)")]
        seen = set(tool_paths)
        merged = list(tool_paths)
        has_git_only = False
        for path in resolved_git:
            if path and path not in seen:
                merged.append(f"{path} (git)")
                seen.add(path)
                has_git_only = True
        sections.files_changed = merged
        sections.files_changed_source = "git" if has_git_only else "tools"

    # 5. Append newly compacted tool/assistant steps (or synthesize via optional LLM summarizer)
    new_step_lines = _summarize_step_entries(middle)
    used_llm = False
    if summarizer is not None and new_step_lines:
        existing_hist = "\n".join(sections.history_entries)
        try:
            llm_text = summarizer(new_step_lines, existing_hist)
        except Exception:  # noqa: BLE001
            llm_text = None
        if isinstance(llm_text, str) and llm_text.strip():
            # Strip any !PIN lines so an LLM summarizer can never inject pinned rules
            cleaned_lines = [
                ln.rstrip()
                for ln in llm_text.strip().splitlines()
                if ln.strip() and not PIN_LINE_RE.match(ln)
            ]
            # Preserve any recall_output('<id>') hints from existing history and new steps
            joined_llm = "\n".join(cleaned_lines)
            for step_line in (*sections.history_entries, *new_step_lines):
                for m_rec in re.finditer(r"recall_output\('([^']+)'\)", step_line):
                    hint = f"recall_output('{m_rec.group(1)}')"
                    if hint not in joined_llm:
                        cleaned_lines.append(f"- [recall] full output: {hint}")
                        joined_llm += f"\n{hint}"
            if cleaned_lines:
                sections.history_entries = cleaned_lines
                used_llm = True
    if not used_llm:
        sections.history_entries.extend(new_step_lines)

    compacted_head = TranscriptMessage(
        role="request",
        parts=[TextItem(content=render_summary_block(sections))],
    )
    return [compacted_head, *kept_recent]


def _mark_stale(err: str) -> str:
    return err if err.startswith("[may be stale] ") else f"[may be stale] {err}"


def _update_working_state(
    sections: SummarySections, messages: list[TranscriptMessage]
) -> None:
    """Extract files changed, commands run with exit codes, test status, and errors."""
    # Errors carried over from earlier compactions may already be resolved
    sections.open_errors = [_mark_stale(e) for e in sections.open_errors]

    calls_by_id: dict[str, tuple[str, Any]] = {}
    for msg in messages:
        for part in msg.parts:
            if isinstance(part, ToolCallItem):
                calls_by_id[part.tool_call_id] = (part.tool_name, part.args)
                if part.tool_name in FILE_MUTATION_TOOLS:
                    args = part.args if isinstance(part.args, dict) else {}
                    path = str(args.get("path", "")).strip()
                    if path and path not in sections.files_changed:
                        sections.files_changed.append(path)
            elif isinstance(part, ToolResultItem):
                output = str(part.content).strip()
                call_info = calls_by_id.get(part.tool_call_id)
                if part.tool_name == "run_bash":
                    cmd_str = ""
                    if call_info and isinstance(call_info[1], dict):
                        raw_cmd = str(call_info[1].get("command", "")).strip()
                        cmd_str = raw_cmd.splitlines()[0][:80] if raw_cmd else ""
                    m = EXIT_CODE_RE.search(output)
                    exit_code = int(m.group(1)) if m else None
                    entry = (
                        f"{cmd_str} (exit {exit_code})"
                        if cmd_str and exit_code is not None
                        else (cmd_str or f"run_bash (exit {exit_code})")
                    )
                    if entry and entry not in sections.commands_run:
                        sections.commands_run.append(entry)
                    tools = _detect_check_tools(cmd_str) if cmd_str else []
                    if exit_code == 0 and cmd_str:
                        # Clear any prior error from the exact same command
                        sections.open_errors = [
                            e
                            for e in sections.open_errors
                            if not _strip_error_prefixes(e).startswith(f"{cmd_str}:")
                        ]
                    if tools:
                        if exit_code == 0:
                            for tool in tools:
                                sections.check_results[tool] = "passed"
                            # Clear errors once EVERY tool in their stored tag currently shows 'passed'
                            sections.open_errors = [
                                e
                                for e in sections.open_errors
                                if not (
                                    (etools := _extract_error_tools(e))
                                    and all(
                                        sections.check_results.get(t) == "passed"
                                        for t in etools
                                    )
                                )
                            ]
                        elif exit_code is not None:
                            status = (
                                "failed (chained)"
                                if len(tools) > 1
                                else f"failed (exit {exit_code})"
                            )
                            for tool in tools:
                                sections.check_results[tool] = status
                    if exit_code is not None and exit_code != 0:
                        err_lines = [
                            ln.strip()
                            for ln in output.splitlines()
                            if ln.strip()
                            and not ln.startswith(
                                ("exit_code:", "--- stdout", "--- stderr")
                            )
                        ]
                        snippet = (
                            err_lines[-1][:120] if err_lines else f"exit {exit_code}"
                        )
                        err_body = f"{cmd_str or 'run_bash'}: {snippet}"
                        err_entry = _format_error_with_tools(tools, err_body)
                        if err_entry not in sections.open_errors:
                            sections.open_errors.append(err_entry)
                elif output.startswith("Error:") or "Diagnostics:" in output:
                    first_err = output.splitlines()[0][:120]
                    err_entry = f"{part.tool_name}: {first_err}"
                    if err_entry not in sections.open_errors:
                        sections.open_errors.append(err_entry)


def compute_token_scale(
    messages: list[TranscriptMessage],
    *,
    overhead_tokens: int = 0,
    actual_input_tokens: int | None = None,
) -> float:
    """Compute multiplier from heuristic message tokens to real provider tokens (capped at 3x)."""
    if not actual_input_tokens or not messages:
        return 1.0
    raw_msg_tokens = estimate_tokens(messages, overhead_tokens=0)
    if raw_msg_tokens <= 0:
        return 1.0
    adjusted_actual = max(0, actual_input_tokens - overhead_tokens)
    return min(MAX_TOKEN_SCALE, max(1.0, adjusted_actual / raw_msg_tokens))


def estimate_scaled_tokens(
    messages: list[TranscriptMessage],
    *,
    overhead_tokens: int = 0,
    scale: float = 1.0,
) -> int:
    """Estimate message tokens scaled by `scale`, plus unscaled fixed `overhead_tokens`."""
    if not messages:
        return 0
    raw = estimate_tokens(messages, overhead_tokens=0)
    return int(raw * scale) + overhead_tokens


@dataclass
class CompactionReport:
    """Per-stage breakdown and summary metadata returned by maybe_compact_with_report."""

    did_compact: bool = False
    decision_tokens: int = 0
    decision_source: str = "estimate"
    estimated_tokens: int = 0
    tokens_before: int = 0
    tokens_after: int = 0
    stages: list[dict[str, Any]] = field(default_factory=list)
    summary_sha256: str = ""
    summary_chars: int = 0
    summary_text: str = ""
    still_over_budget: bool = False


def maybe_compact_with_report(
    messages: list[TranscriptMessage],
    *,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    target_tokens: int | None = None,
    keep_recent: int = DEFAULT_KEEP_RECENT,
    overhead_tokens: int = DEFAULT_OVERHEAD_TOKENS,
    actual_input_tokens: int | None = None,
    store: OutputStore | None = None,
    git_changed_files: list[str] | Callable[[], list[str] | None] | None = None,
    summarizer: HistorySummarizer | None = None,
    include_summary_text: bool = False,
    approved_plan_override: str | None = None,
) -> tuple[list[TranscriptMessage], CompactionReport]:
    """Shorten oversized tool outputs and compact history if over max_tokens, aiming for target_tokens."""
    raw_est = estimate_tokens(messages, overhead_tokens=overhead_tokens)
    scale = compute_token_scale(
        messages,
        overhead_tokens=overhead_tokens,
        actual_input_tokens=actual_input_tokens,
    )
    raw_msg = estimate_tokens(messages, overhead_tokens=0)
    decision_source = (
        "real"
        if actual_input_tokens is not None and actual_input_tokens > raw_est
        else "estimate"
    )
    decision_tokens = (
        actual_input_tokens
        if decision_source == "real" and actual_input_tokens is not None
        else estimate_scaled_tokens(
            messages, overhead_tokens=overhead_tokens, scale=scale
        )
    )
    # When a fresh real count exceeds max_tokens by >3x the heuristic, use the uncapped
    # ratio for cutting decisions so compaction never stalls with did_compact=False.
    active_scale = scale
    if decision_source == "real" and decision_tokens > max_tokens and raw_msg > 0:
        active_scale = max(scale, max(0, decision_tokens - overhead_tokens) / raw_msg)

    def _scaled(msgs: list[TranscriptMessage]) -> int:
        return estimate_scaled_tokens(
            msgs, overhead_tokens=overhead_tokens, scale=active_scale
        )

    effective_before = _scaled(messages)
    if effective_before <= max_tokens and decision_tokens <= max_tokens:
        return messages, CompactionReport(
            did_compact=False,
            decision_tokens=decision_tokens,
            decision_source=decision_source,
            estimated_tokens=raw_est,
            tokens_before=effective_before,
            tokens_after=effective_before,
        )

    # Cutting goal: clamp target_tokens to max_tokens; defaults to max_tokens when None
    goal_tokens = (
        min(target_tokens, max_tokens)
        if target_tokens is not None and target_tokens > 0
        else max_tokens
    )

    stages: list[dict[str, Any]] = []
    candidate = messages

    # Step A: Shorten oversized tool outputs first (using unscaled message budget toward goal)
    before_shorten = _scaled(candidate)
    msg_budget = max(1, int(max(1, goal_tokens - overhead_tokens) / active_scale))
    shortened = shorten_tool_outputs(
        candidate,
        max_tokens=msg_budget + overhead_tokens,
        overhead_tokens=overhead_tokens,
        store=store,
    )
    after_shorten = _scaled(shortened)
    if after_shorten < before_shorten:
        stages.append(
            {
                "stage": "shorten_tool_outputs",
                "tokens_saved": before_shorten - after_shorten,
            }
        )
        candidate = shortened

    # Step B: If still over goal_tokens, progressively reduce keep_recent (e.g. 8 -> 4 -> 2)
    if _scaled(candidate) > goal_tokens:
        cached_git: list[str] | None = None
        git_fetched = False

        def _lazy_git() -> list[str] | None:
            nonlocal cached_git, git_fetched
            if not git_fetched:
                cached_git = (
                    git_changed_files()
                    if callable(git_changed_files)
                    else git_changed_files
                )
                git_fetched = True
            return cached_git

        pre_compact_candidate = candidate
        final_keep: int | None = None
        steps = [k for k in (keep_recent, 4, 2) if k <= keep_recent]
        if not steps:
            steps = [keep_recent]
        for k in steps:
            before_step = _scaled(candidate)
            compacted = compact_messages(
                candidate,
                keep_recent=k,
                git_changed_files=_lazy_git,
                summarizer=None,
                approved_plan_override=approved_plan_override,
            )
            after_step = _scaled(compacted)
            if after_step < before_step:
                stages.append(
                    {
                        "stage": f"compact_keep_{k}",
                        "tokens_saved": before_step - after_step,
                    }
                )
                candidate = compacted
                final_keep = k
            if _scaled(candidate) <= goal_tokens:
                break

        # Invoke optional LLM summarizer at most ONCE using the final chosen keep_recent
        if summarizer is not None and final_keep is not None:
            llm_succeeded = False

            def _tracked_summarizer(step_lines: list[str], existing: str) -> str | None:
                nonlocal llm_succeeded
                res = summarizer(step_lines, existing)
                if isinstance(res, str) and res.strip():
                    llm_succeeded = True
                return res

            det_est = _scaled(candidate)
            llm_compacted = compact_messages(
                pre_compact_candidate,
                keep_recent=final_keep,
                git_changed_files=_lazy_git,
                summarizer=_tracked_summarizer,
                approved_plan_override=approved_plan_override,
            )
            if llm_succeeded:
                llm_est = _scaled(llm_compacted)
                if llm_est < det_est:
                    candidate = llm_compacted
                    stages.append(
                        {
                            "stage": "llm_summarizer",
                            "tokens_saved": det_est - llm_est,
                        }
                    )
                else:
                    stages.append(
                        {"stage": "llm_summarizer_fallback", "tokens_saved": 0}
                    )
            else:
                stages.append({"stage": "llm_summarizer_fallback", "tokens_saved": 0})

    # Step C: If still over goal_tokens, tighten caps on kept tool outputs adaptively
    if _scaled(candidate) > goal_tokens:
        for cap in ADAPTIVE_TOOL_RESULT_CAPS:
            before_cap = _scaled(candidate)
            shrunk = shorten_tool_outputs(
                candidate,
                max_tokens=msg_budget + overhead_tokens,
                overhead_tokens=overhead_tokens,
                older_limit_chars=cap,
                latest_limit_chars=cap,
                store=store,
            )
            after_cap = _scaled(shrunk)
            if after_cap < before_cap:
                stages.append(
                    {
                        "stage": f"shrink_kept_tool_outputs_{cap}",
                        "tokens_saved": before_cap - after_cap,
                    }
                )
                candidate = shrunk
            if _scaled(candidate) <= goal_tokens:
                break

    effective_after = _scaled(candidate)
    meaningful_drop = effective_before > 0 and effective_after <= effective_before * (
        1.0 - MIN_COMPACTION_REDUCTION_RATIO
    )
    now_fits = effective_after <= max_tokens and effective_before > max_tokens
    did_compact = meaningful_drop or now_fits
    still_over_budget = did_compact and effective_after > max_tokens

    if still_over_budget and candidate and candidate[0].role == "request":
        head_text = "\n".join(
            str(p.content) for p in candidate[0].parts if isinstance(p, TextItem)
        )
        sections = parse_summary_block(head_text)
        if sections is not None:
            if TIGHT_CONTEXT_NOTE not in sections.history_entries:
                sections.history_entries.append(TIGHT_CONTEXT_NOTE)
            new_head = TranscriptMessage(
                role="request",
                parts=[TextItem(content=render_summary_block(sections))],
            )
            candidate = [new_head, *candidate[1:]]
            effective_after = _scaled(candidate)

    summary_sha256 = ""
    summary_chars = 0
    summary_text = ""
    if did_compact and candidate and candidate[0].role == "request":
        head_text = "\n".join(
            str(p.content) for p in candidate[0].parts if isinstance(p, TextItem)
        )
        if _is_summary_block(head_text):
            summary_chars = len(head_text)
            # Hash identifies the exact full summary sent to the model (before trace redaction/truncation)
            summary_sha256 = hashlib.sha256(head_text.encode("utf-8")).hexdigest()[:16]
            if include_summary_text:
                summary_text = format_trace_summary(head_text)

    report = CompactionReport(
        did_compact=did_compact,
        decision_tokens=decision_tokens,
        decision_source=decision_source,
        estimated_tokens=raw_est,
        tokens_before=effective_before,
        tokens_after=effective_after if did_compact else effective_before,
        stages=stages if did_compact else [],
        summary_sha256=summary_sha256,
        summary_chars=summary_chars,
        summary_text=summary_text,
        still_over_budget=still_over_budget,
    )
    return (candidate, report) if did_compact else (messages, report)


def maybe_compact(
    messages: list[TranscriptMessage],
    *,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    target_tokens: int | None = None,
    keep_recent: int = DEFAULT_KEEP_RECENT,
    overhead_tokens: int = DEFAULT_OVERHEAD_TOKENS,
    actual_input_tokens: int | None = None,
    store: OutputStore | None = None,
    git_changed_files: list[str] | Callable[[], list[str] | None] | None = None,
    summarizer: HistorySummarizer | None = None,
) -> tuple[list[TranscriptMessage], bool]:
    """Shorten oversized tool outputs and compact history if over max_tokens."""
    result, report = maybe_compact_with_report(
        messages,
        max_tokens=max_tokens,
        target_tokens=target_tokens,
        keep_recent=keep_recent,
        overhead_tokens=overhead_tokens,
        actual_input_tokens=actual_input_tokens,
        store=store,
        git_changed_files=git_changed_files,
        summarizer=summarizer,
    )
    return result, report.did_compact
