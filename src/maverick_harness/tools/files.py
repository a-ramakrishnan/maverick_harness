from __future__ import annotations

import fnmatch
import os
import re
import subprocess
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from difflib import SequenceMatcher
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from maverick_harness.context.output_store import OutputStore
    from maverick_harness.lsp.manager import LspManager

from maverick_harness.context.compaction import (
    mask_private_key_blocks_for_compare,
    redact_secrets,
)
from maverick_harness.context.diagnostics import check_file_diagnostics
from maverick_harness.vcs.safe_git import SafeGitConfigError, run_safe_git

MAX_OUTPUT_CHARS = 12_000
PREVIEW_MAX_BYTES = 256 * 1024  # 256 KiB cap for write/edit approval previews (M38)
PREVIEW_DIFF_CONTEXT_LINES = 3
PREVIEW_DIFF_EQUAL_PAIR_LIMIT = 200_000
IGNORED_DIRS = {".git", ".venv", "__pycache__", "node_modules", ".pytest_cache"}
SECRET_SUFFIXES = {".pem", ".key", ".p12", ".pfx"}
SECRET_NAMES = {"id_rsa", "id_ed25519", "credentials.json"}


def _is_secret_path(path: Path) -> bool:
    """Return True if the file likely contains secrets (e.g. .env, private keys)."""
    name = path.name
    if name == ".env":
        return True
    if name.startswith(".env.") and name not in {
        ".env.example",
        ".env.sample",
        ".env.template",
    }:
        return True
    return name in SECRET_NAMES or path.suffix.lower() in SECRET_SUFFIXES


def validate_workspace_root(raw: str | Path) -> Path:
    """Resolve and validate a session workspace directory, rejecting missing dirs, /, and $HOME."""
    text = str(raw).strip()
    if not text:
        raise ValueError("Workspace directory path is required.")
    candidate = Path(text).expanduser().resolve()
    if not candidate.is_dir():
        raise ValueError(f"Workspace directory not found: '{raw}'.")
    if candidate == candidate.parent:
        raise ValueError(
            f"Refusing to use overly broad root directory '{candidate}' as workspace_root. "
            "Choose a project folder instead."
        )
    if candidate == Path.home().resolve():
        raise ValueError(
            f"Refusing to use overly broad home directory '{candidate}' as workspace_root. "
            "Choose a project folder inside it."
        )
    return candidate


MAX_WORKSPACE_FILE_LIST_LIMIT = 200
MAX_WORKSPACE_FILE_SCAN = 5_000


def _load_simple_gitignore_patterns(root: Path) -> list[tuple[str, bool, bool]]:
    """Parse simple ``.gitignore`` patterns for non-git folder walks.

    Returns tuples of ``(pattern, dir_only, anchored)``. Negation rules (``!``)
    are ignored conservatively so ignored files are never exposed.
    """
    gitignore = root / ".gitignore"
    if not gitignore.is_file():
        return []
    patterns: list[tuple[str, bool, bool]] = []
    try:
        raw_lines = gitignore.read_text(encoding="utf-8", errors="ignore").splitlines()
    except OSError:
        return []
    for raw in raw_lines:
        line = raw.strip()
        if not line or line.startswith(("#", "!")):
            continue
        dir_only = line.endswith("/")
        if dir_only:
            line = line.rstrip("/")
        if not line:
            continue
        anchored = line.startswith("/") or "/" in line
        line = line.lstrip("/")
        if line:
            patterns.append((line, dir_only, anchored))
    return patterns


def _matches_gitignore(
    rel_posix: str,
    name: str,
    *,
    is_dir: bool,
    patterns: Sequence[tuple[str, bool, bool]],
) -> bool:
    for pat, dir_only, anchored in patterns:
        if dir_only and not is_dir:
            continue
        if anchored:
            if fnmatch.fnmatch(rel_posix, pat) or rel_posix.startswith(f"{pat}/"):
                return True
        else:
            if fnmatch.fnmatch(name, pat) or fnmatch.fnmatch(rel_posix, pat):
                return True
    return False


def _rank_workspace_file_match(
    rel_posix: str, query_lower: str
) -> tuple[int, int, str] | None:
    """Return a sort key if ``rel_posix`` matches ``query_lower``, else None."""
    if not query_lower:
        return (0, len(rel_posix), rel_posix)
    lower = rel_posix.lower()
    slash = lower.rfind("/")
    basename = lower[slash + 1 :] if slash >= 0 else lower
    if basename.startswith(query_lower):
        return (0, len(rel_posix), rel_posix)
    if lower.startswith(query_lower):
        return (1, len(rel_posix), rel_posix)
    if query_lower in basename:
        return (2, len(rel_posix), rel_posix)
    if query_lower in lower:
        return (3, len(rel_posix), rel_posix)
    # Ordered subsequence match (e.g. "cpr" -> "components/Composer.tsx")
    qi = 0
    qlen = len(query_lower)
    for ch in lower:
        if ch == query_lower[qi]:
            qi += 1
            if qi == qlen:
                return (4, len(rel_posix), rel_posix)
    return None


def _is_lexically_safe_rel_path(rel_posix: str) -> bool:
    """Fast lexical pre-filter (no disk I/O) before ranking large file lists."""
    if not rel_posix or rel_posix.startswith("/"):
        return False
    parts = Path(rel_posix).parts
    if not parts or ".." in parts:
        return False
    if any(part in IGNORED_DIRS for part in parts):
        return False
    return not _is_secret_path(Path(rel_posix))


def _is_safe_workspace_file(root: Path, rel_posix: str) -> bool:
    """Verify ``rel_posix`` resolves to a regular non-secret file strictly inside ``root``."""
    if not _is_lexically_safe_rel_path(rel_posix):
        return False
    candidate = root / Path(rel_posix)
    try:
        resolved = candidate.resolve(strict=True)
    except OSError:
        return False
    if not resolved.is_relative_to(root):
        return False
    if not resolved.is_file():
        return False
    return not (_is_secret_path(candidate) or _is_secret_path(resolved))


def list_workspace_files(
    workspace_root: Path,
    *,
    query: str = "",
    limit: int = 50,
    max_scan: int = MAX_WORKSPACE_FILE_SCAN,
) -> tuple[list[str], bool]:
    """List non-ignored, non-secret files strictly inside ``workspace_root`` for ``@`` mentions.

    Searches all file names first (pure lexical/query matching) before checking
    filesystem symlink safety and capping results, so large repositories with
    10,000+ files still find exact matches reliably.
    """
    try:
        root = workspace_root.expanduser().resolve()
    except OSError:
        return [], False
    if not root.is_dir():
        return [], False

    clamped_limit = max(1, min(int(limit), MAX_WORKSPACE_FILE_LIST_LIMIT))
    query_lower = query.strip().lower()
    ranked: list[tuple[int, int, str]] = []
    scan_truncated = False
    # For non-git walks without a query, still cap raw entries to avoid walking huge trees
    # forever; when a query is present (or in git repos), scan all names before limiting.
    effective_walk_cap = max(max_scan, 200_000)

    used_git = False
    try:
        probe = run_safe_git(
            ["rev-parse", "--is-inside-work-tree"],
            cwd=root,
            timeout=1.5,
            text=True,
            check=False,
        )
        if probe.returncode == 0 and probe.stdout.strip() == "true":
            proc = run_safe_git(
                ["ls-files", "--cached", "--others", "--exclude-standard", "-z"],
                cwd=root,
                timeout=5.0,
                text=False,
                check=False,
            )
            if proc.returncode == 0:
                used_git = True
                raw_entries = proc.stdout.split(b"\x00")
                for raw_entry in raw_entries:
                    if not raw_entry:
                        continue
                    rel_posix = raw_entry.decode("utf-8", errors="surrogateescape")
                    if any(0xD800 <= ord(c) <= 0xDFFF for c in rel_posix):
                        continue
                    if not _is_lexically_safe_rel_path(rel_posix):
                        continue
                    key = _rank_workspace_file_match(rel_posix, query_lower)
                    if key is not None:
                        ranked.append(key)
    except (OSError, subprocess.SubprocessError, SafeGitConfigError):
        used_git = False

    if not used_git:
        patterns = _load_simple_gitignore_patterns(root)
        scanned = 0
        for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
            cur_dir = Path(dirpath)
            rel_dir = cur_dir.relative_to(root)
            kept_dirs: list[str] = []
            for dname in sorted(dirnames):
                if dname in IGNORED_DIRS:
                    continue
                d_path = cur_dir / dname
                if d_path.is_symlink():
                    continue
                d_rel = (rel_dir / dname).as_posix() if rel_dir != Path(".") else dname
                if patterns and _matches_gitignore(
                    d_rel, dname, is_dir=True, patterns=patterns
                ):
                    continue
                kept_dirs.append(dname)
            dirnames[:] = kept_dirs

            for fname in sorted(filenames):
                scanned += 1
                if scanned > effective_walk_cap:
                    scan_truncated = True
                    break
                rel_posix = (
                    (rel_dir / fname).as_posix() if rel_dir != Path(".") else fname
                )
                if patterns and _matches_gitignore(
                    rel_posix, fname, is_dir=False, patterns=patterns
                ):
                    continue
                if not _is_lexically_safe_rel_path(rel_posix):
                    continue
                key = _rank_workspace_file_match(rel_posix, query_lower)
                if key is not None:
                    ranked.append(key)
            if scan_truncated:
                break

    ranked.sort()
    results: list[str] = []
    truncated = scan_truncated
    for _, _, rel_posix in ranked:
        if not _is_safe_workspace_file(root, rel_posix):
            continue
        if len(results) >= clamped_limit:
            truncated = True
            break
        results.append(rel_posix)
    return results, truncated


def _resolve_path(
    path: str,
    *,
    allow_outside_workspace: bool = False,
    workspace_root: Path | None = None,
) -> Path | str:
    """Resolve a path inside the workspace root (or anywhere if allowed) and block secret files."""
    root = (workspace_root or Path.cwd()).resolve()
    target = (root / path).resolve()
    if not allow_outside_workspace and not target.is_relative_to(root):
        return f"Error: path '{path}' escapes workspace root."
    if _is_secret_path(target):
        return f"Error: access to sensitive file '{path}' is blocked."
    return target


def _resolve_glob(
    pattern: str,
    *,
    allow_outside_workspace: bool = False,
    workspace_root: Path | None = None,
) -> tuple[Path, str] | str:
    """Resolve a glob pattern (relative or absolute) into (base_dir, rel_pattern)."""
    root = (workspace_root or Path.cwd()).resolve()
    if not pattern.startswith("/"):
        return root, pattern

    parts = Path(pattern).parts
    static_parts: list[str] = []
    wildcard_idx = len(parts)
    for i, part in enumerate(parts):
        if any(ch in part for ch in "*?["):
            wildcard_idx = i
            break
        static_parts.append(part)

    base = Path(*static_parts).resolve() if static_parts else Path("/")
    rel_pattern = str(Path(*parts[wildcard_idx:])) if wildcard_idx < len(parts) else "*"

    if not allow_outside_workspace and not base.is_relative_to(root):
        return f"Error: glob pattern '{pattern}' escapes workspace root."
    if not base.exists():
        return f"Error: directory not found for glob pattern: '{pattern}'."
    return base, rel_pattern


def _detect_line_ending(raw_text: str) -> str:
    """Return the file's dominant line ending (``'\\r\\n'`` if more CRLF than LF, else ``'\\n'``)."""
    crlf_count = raw_text.count("\r\n")
    lf_count = raw_text.count("\n") - crlf_count
    return "\r\n" if crlf_count > lf_count else "\n"


def _first_line_ending(text: str) -> str | None:
    """Return the first line ending in ``text`` (``'\\r\\n'`` or ``'\\n'``), or None."""
    idx = text.find("\n")
    if idx == -1:
        return None
    return "\r\n" if idx > 0 and text[idx - 1] == "\r" else "\n"


def _line_ending_for_match(raw_text: str, start: int, end: int) -> str:
    """Choose the line ending for replacement text at ``raw_text[start:end]`` (F77).

    Priority:
    1. First line ending inside the matched text.
    2. Ending of the line the match sits on.
    3. Dominant line ending of the file (``'\\n'`` if none).
    """
    inside = _first_line_ending(raw_text[start:end])
    if inside is not None:
        return inside
    nl = raw_text.find("\n", end)
    if nl != -1:
        return "\r\n" if nl > 0 and raw_text[nl - 1] == "\r" else "\n"
    return _detect_line_ending(raw_text)


_MISMATCH_MIN_SIMILARITY = 0.45
_MISMATCH_MAX_DIFF_LINES = 8
_MISMATCH_MAX_LINE_CHARS = 180
_MISMATCH_MAX_HINT_CHARS = 1_600
_MISMATCH_LONG_OLD_LINES = 15
_MISMATCH_LONG_OLD_CHARS = 1_000
_MISMATCH_MAX_ANCHORS = 12
_MISMATCH_MAX_HITS_PER_ANCHOR = 200
_MISMATCH_MAX_CANDIDATE_STARTS = 200
_MISMATCH_SMALL_FILE_SCAN_LIMIT = 400
_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{2,}")


def _truncate_display_line(line: str, max_chars: int = _MISMATCH_MAX_LINE_CHARS) -> str:
    if len(line) <= max_chars:
        return line
    return line[: max_chars - 3] + "..."


def _describe_indent(line: str) -> str:
    prefix_len = len(line) - len(line.lstrip(" \t"))
    if prefix_len == 0:
        return "0 indent"
    prefix = line[:prefix_len]
    spaces = prefix.count(" ")
    tabs = prefix.count("\t")
    parts: list[str] = []
    if tabs:
        parts.append(f"{tabs} tab" + ("s" if tabs != 1 else ""))
    if spaces:
        parts.append(f"{spaces} space" + ("s" if spaces != 1 else ""))
    return ", ".join(parts)


def _select_anchor_lines(old_lines: list[str]) -> list[tuple[int, str]]:
    """Pick up to _MISMATCH_MAX_ANCHORS distinctive non-empty stripped lines from old_lines."""
    non_empty = [
        (idx, line.strip()) for idx, line in enumerate(old_lines) if line.strip()
    ]
    if not non_empty:
        return []
    if len(non_empty) <= _MISMATCH_MAX_ANCHORS:
        return non_empty

    chosen: dict[int, str] = {}
    # Always include first, middle, and last non-empty lines for boundary alignment.
    for edge in (non_empty[0], non_empty[len(non_empty) // 2], non_empty[-1]):
        chosen[edge[0]] = edge[1]

    # Fill remaining slots with the longest (most distinctive) lines.
    by_len = sorted(non_empty, key=lambda item: (-len(item[1]), item[0]))
    for idx, text in by_len:
        if len(chosen) >= _MISMATCH_MAX_ANCHORS:
            break
        if idx not in chosen:
            chosen[idx] = text
    return sorted(chosen.items())


def _score_candidate_block(
    old_lines: list[str],
    old_stripped: list[str],
    actual_block: list[str],
) -> tuple[float, float, float]:
    """Return (overall_score, aligned_score, seq_score) for comparing old_lines to actual_block."""
    m = len(old_lines)
    if m == 0 or not actual_block:
        return 0.0, 0.0, 0.0

    act_stripped = [line.strip() for line in actual_block]
    if old_stripped == act_stripped and any(old_stripped):
        raw_matches = sum(
            1 for w, a in zip(old_lines, actual_block, strict=True) if w == a
        )
        # Keep slightly under 1.0 when whitespace differs so exact line matches win ties.
        return 0.99 + 0.009 * (raw_matches / m), 0.99, 0.99

    # Sample evenly if old_lines is huge so scoring stays O(1).
    sample_cap = 40
    pair_len = min(m, len(actual_block))
    if pair_len <= sample_cap:
        indices = range(pair_len)
    else:
        step = pair_len / sample_cap
        indices = [int(i * step) for i in range(sample_cap)]

    total_sim = 0.0
    sampled_count = 0
    for idx in indices:
        sampled_count += 1
        so = old_stripped[idx]
        sa = act_stripped[idx]
        if so == sa:
            total_sim += 1.0
        elif so and sa:
            total_sim += SequenceMatcher(
                None, so[:200], sa[:200], autojunk=False
            ).ratio()
    aligned_score = (total_sim / max(1, sampled_count)) * (pair_len / m)

    seq_score = 0.0
    if m >= 3 and m <= 80:
        seq_score = SequenceMatcher(
            None, old_stripped, act_stripped, autojunk=False
        ).ratio()

    return max(aligned_score, seq_score), aligned_score, seq_score


def _find_closest_block(
    content_lines: list[str],
    old_lines: list[str],
) -> tuple[int, list[str], float, float, float] | None:
    """Locate the closest matching block in ``content_lines`` for ``old_lines`` (F148)."""
    n = len(content_lines)
    m = len(old_lines)
    if n == 0 or m == 0:
        return None

    old_stripped = [line.strip() for line in old_lines]
    anchors = _select_anchor_lines(old_lines)
    candidate_hits: dict[int, int] = {}

    if anchors:
        anchor_offsets: dict[str, list[int]] = {}
        for off, text in anchors:
            anchor_offsets.setdefault(text, []).append(off)
        per_anchor_hits: dict[str, int] = {}
        for line_idx, line in enumerate(content_lines):
            stripped = line.strip()
            offsets = anchor_offsets.get(stripped)
            if offsets is None:
                continue
            seen = per_anchor_hits.get(stripped, 0) + 1
            per_anchor_hits[stripped] = seen
            if seen > _MISMATCH_MAX_HITS_PER_ANCHOR:
                continue
            for off in offsets:
                start = max(0, min(n - 1, line_idx - off))
                candidate_hits[start] = candidate_hits.get(start, 0) + 1

    # Fallback: distinctive identifier/token anchors when no full line matched stripped text.
    if not candidate_hits and anchors:
        token_offsets: dict[str, list[int]] = {}
        for off, text in anchors[:6]:
            for tok in sorted(set(_TOKEN_RE.findall(text)), key=len, reverse=True)[:4]:
                token_offsets.setdefault(tok, []).append(off)
        top_tokens = sorted(token_offsets.keys(), key=len, reverse=True)[:12]
        if top_tokens:
            per_tok_hits: dict[str, int] = {}
            for line_idx, line in enumerate(content_lines):
                for tok in top_tokens:
                    if tok in line:
                        seen = per_tok_hits.get(tok, 0) + 1
                        per_tok_hits[tok] = seen
                        if seen > _MISMATCH_MAX_HITS_PER_ANCHOR:
                            continue
                        for off in token_offsets[tok]:
                            start = max(0, min(n - 1, line_idx - off))
                            candidate_hits[start] = candidate_hits.get(start, 0) + 1

    if candidate_hits:
        cap = 60 if m > 30 else _MISMATCH_MAX_CANDIDATE_STARTS
        starts = [
            start
            for start, _hits in sorted(
                candidate_hits.items(), key=lambda kv: (-kv[1], kv[0])
            )[:cap]
        ]
    elif n <= _MISMATCH_SMALL_FILE_SCAN_LIMIT:
        max_start = max(0, n - m)
        starts = list(range(min(max_start + 1, _MISMATCH_MAX_CANDIDATE_STARTS)))
    else:
        return None

    best: tuple[int, list[str], float, float, float] | None = None
    for start in starts:
        block = content_lines[start : min(n, start + m)]
        score, aligned_score, seq_score = _score_candidate_block(
            old_lines, old_stripped, block
        )
        if best is None or score > best[2]:
            best = (start, block, score, aligned_score, seq_score)
    return best


def _collect_block_diffs(
    start_idx: int,
    old_lines: list[str],
    actual_block: list[str],
    *,
    use_sequence_opcodes: bool,
) -> list[tuple[int, str | None, str | None]]:
    """Return list of (1-based line_no, wanted_or_none, actual_or_none) for differing lines."""
    diffs: list[tuple[int, str | None, str | None]] = []
    if use_sequence_opcodes:
        matcher = SequenceMatcher(None, old_lines, actual_block, autojunk=False)
        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            if tag == "equal":
                continue
            if tag == "replace":
                span = max(i2 - i1, j2 - j1)
                for k in range(span):
                    w = old_lines[i1 + k] if i1 + k < i2 else None
                    a = actual_block[j1 + k] if j1 + k < j2 else None
                    line_no = start_idx + min(j1 + k, max(0, len(actual_block) - 1)) + 1
                    diffs.append((line_no, w, a))
            elif tag == "delete":
                for k in range(i1, i2):
                    diffs.append((start_idx + j1 + 1, old_lines[k], None))
            elif tag == "insert":
                for k in range(j1, j2):
                    diffs.append((start_idx + k + 1, None, actual_block[k]))
        return diffs

    span = max(len(old_lines), len(actual_block))
    for idx in range(span):
        w = old_lines[idx] if idx < len(old_lines) else None
        a = actual_block[idx] if idx < len(actual_block) else None
        if w != a:
            diffs.append((start_idx + idx + 1, w, a))
    return diffs


def _format_edit_mismatch_hint(content: str, old_text: str) -> str:
    """Build a bounded diagnostic diff for a failed ``edit_file`` match (F148)."""
    content_lines = content.replace("\r\n", "\n").splitlines()
    old_lines = old_text.replace("\r\n", "\n").splitlines()

    is_long_old = (
        len(old_lines) >= _MISMATCH_LONG_OLD_LINES
        or len(old_text) >= _MISMATCH_LONG_OLD_CHARS
    )
    long_tip = (
        f" Tip: old_text is long ({len(old_lines)} lines) — try a smaller, "
        "targeted edit with just the lines being changed plus a few lines of context."
        if is_long_old
        else ""
    )

    if not any(line.strip() for line in old_lines):
        return f" No similar block found in the file.{long_tip}"

    closest = _find_closest_block(content_lines, old_lines)
    if closest is None or closest[2] < _MISMATCH_MIN_SIMILARITY:
        return f" No similar block found in the file.{long_tip}"

    start_idx, actual_block, _score, aligned_score, seq_score = closest
    start_line = start_idx + 1
    end_line = start_idx + len(actual_block)
    line_span = (
        f"line {start_line}"
        if start_line == end_line
        else f"lines {start_line}..{end_line}"
    )

    indent_only = (
        len(actual_block) == len(old_lines)
        and any(a != w for a, w in zip(actual_block, old_lines, strict=True))
        and all(
            a.lstrip(" \t") == w.lstrip(" \t")
            for a, w in zip(actual_block, old_lines, strict=True)
        )
    )
    use_opcodes = (not indent_only) and (seq_score > aligned_score + 0.15)
    diffs = _collect_block_diffs(
        start_idx, old_lines, actual_block, use_sequence_opcodes=use_opcodes
    )

    if not diffs:
        return (
            f" Closest match at {line_span} matches line-for-line, "
            f"but trailing newline or line-ending boundaries differ.{long_tip}"
        )

    header = (
        f"\nClosest match at {line_span} (only indentation differs):"
        if indent_only
        else f"\nClosest match at {line_span} (differing lines):"
    )
    parts: list[str] = [header]
    used_chars = len(header)
    shown = 0
    total_diffs = len(diffs)

    for line_no, wanted, actual in diffs:
        if shown >= _MISMATCH_MAX_DIFF_LINES:
            break
        if indent_only and wanted is not None and actual is not None:
            entry = (
                f"\n  line {line_no}:"
                f"\n    wanted ({_describe_indent(wanted)}): {_truncate_display_line(repr(wanted))}"
                f"\n    actual ({_describe_indent(actual)}): {_truncate_display_line(repr(actual))}"
            )
        else:
            w_disp = (
                "<missing from old_text>"
                if wanted is None
                else _truncate_display_line(wanted)
            )
            a_disp = (
                "<missing in file>"
                if actual is None
                else _truncate_display_line(actual)
            )
            entry = f"\n  line {line_no}:\n    wanted: {w_disp}\n    actual: {a_disp}"

        if shown > 0 and used_chars + len(entry) > _MISMATCH_MAX_HINT_CHARS:
            break
        parts.append(entry)
        used_chars += len(entry)
        shown += 1

    omitted = total_diffs - shown
    if omitted > 0:
        parts.append(f"\n  ... ({omitted} more differing line(s) omitted)")
    if long_tip:
        parts.append(f"\n{long_tip.strip()}")
    return "".join(parts)


def _apply_edit_text(
    content: str, old_text: str, new_text: str, path: str
) -> tuple[str | None, str | None]:
    """Apply Mel's exact single-match edit without disturbing line endings outside the match (F77)."""
    old_parts = old_text.replace("\r\n", "\n").split("\n")
    pattern = re.compile(r"\r?\n".join(re.escape(part) for part in old_parts))
    matches = list(pattern.finditer(content))
    count = len(matches)
    if count == 0:
        hint = _format_edit_mismatch_hint(content, old_text)
        return (
            None,
            (
                f"Error: old_text not found in {path}.{hint}\n"
                "Use read_file to inspect exact lines before retrying."
            ),
        )
    if count > 1:
        return (
            None,
            (
                f"Error: old_text matched {count} times in {path}. "
                "Include more surrounding lines so the match is unique."
            ),
        )
    match = matches[0]
    eol = _line_ending_for_match(content, match.start(), match.end())
    replacement = new_text.replace("\r\n", "\n")
    if eol == "\r\n":
        replacement = replacement.replace("\n", "\r\n")
    updated = content[: match.start()] + replacement + content[match.end() :]
    return updated, None


def _read_and_apply_edit(
    target: Path,
    path: str,
    old_text: str,
    new_text: str,
) -> tuple[str | None, str | None, str | None]:
    """Read ``target`` and apply Mel's exact single-match edit, preserving CRLF/LF (F76/F77).

    Shared by both ``edit_file`` and ``build_file_edit_preview`` so previews
    always match what the real tool writes byte-for-byte.
    Returns ``(original, updated, error)``.
    """
    if not target.exists():
        return None, None, f"Error: file not found: {path}"
    if target.is_dir():
        return None, None, f"Error: '{path}' is a directory."
    try:
        raw_text = target.read_bytes().decode("utf-8")
    except (OSError, UnicodeDecodeError) as e:
        return None, None, f"Error reading {path}: {e}"
    updated, err = _apply_edit_text(raw_text, old_text, new_text, path)
    if err is not None or updated is None:
        return raw_text, None, err
    return raw_text, updated, None


def preflight_edit_file(
    args: Mapping[str, Any],
    *,
    workspace_root: Path,
    allow_outside_workspace: bool = False,
) -> str | None:
    """Validate an ``edit_file`` call before requesting user approval (F149).

    Returns an ``Error: ...`` string if the edit cannot apply, or ``None`` if
    the edit is valid and ready for approval. Has no preview byte-size limit so
    large valid edits still ask for approval.
    """
    raw_path = args.get("path")
    if not isinstance(raw_path, str) or not raw_path.strip():
        return "Error: missing or invalid file path."
    old_text = args.get("old_text")
    new_text = args.get("new_text")
    if not isinstance(old_text, str) or not isinstance(new_text, str):
        return "Error: missing or invalid 'old_text'/'new_text' arguments."
    target = _resolve_path(
        raw_path,
        allow_outside_workspace=allow_outside_workspace,
        workspace_root=workspace_root.resolve(),
    )
    if isinstance(target, str):
        return target
    _orig, _updated, err = _read_and_apply_edit(target, raw_path, old_text, new_text)
    return err


def _group_opcodes(
    opcodes: list[tuple[str, int, int, int, int]],
    n: int = PREVIEW_DIFF_CONTEXT_LINES,
) -> list[list[tuple[str, int, int, int, int]]]:
    """Group raw difflib opcodes into context hunks in O(len(opcodes)) time."""
    if not opcodes:
        return []
    codes = list(opcodes)
    if codes[0][0] == "equal":
        tag, i1, i2, j1, j2 = codes[0]
        codes[0] = (tag, max(i1, i2 - n), i2, max(j1, j2 - n), j2)
    if codes[-1][0] == "equal":
        tag, i1, i2, j1, j2 = codes[-1]
        codes[-1] = (tag, i1, min(i2, i1 + n), j1, min(j2, j1 + n))

    nn = n + n
    groups: list[list[tuple[str, int, int, int, int]]] = []
    group: list[tuple[str, int, int, int, int]] = []
    for tag, i1, i2, j1, j2 in codes:
        if tag == "equal" and i2 - i1 > nn:
            group.append((tag, i1, min(i2, i1 + n), j1, min(j2, j1 + n)))
            if any(c[0] != "equal" for c in group):
                groups.append(group)
            group = []
            i1, j1 = max(i1, i2 - n), max(j1, j2 - n)
        group.append((tag, i1, i2, j1, j2))
    if group and any(c[0] != "equal" for c in group):
        groups.append(group)
    return groups


def _classify_invisible_change(
    raw_original: str,
    raw_proposed: str,
) -> str | None:
    """Explain why a file changed when visible post-redaction lines are identical."""
    if raw_original == raw_proposed:
        return None
    raw_orig_norm = raw_original.replace("\r\n", "\n").replace("\r", "\n")
    raw_prop_norm = raw_proposed.replace("\r\n", "\n").replace("\r", "\n")
    if raw_orig_norm.rstrip("\n") != raw_prop_norm.rstrip("\n"):
        # Visible lines matched only because redact_secrets masked the difference.
        return "Only hidden secrets change"
    if raw_orig_norm == raw_prop_norm:
        return "Only line endings change"
    if ("\r" in raw_original) != ("\r" in raw_proposed):
        return "Only line endings change"
    return "Only the last newline changes"


def _extract_line_secret_values(raw_line: str, safe_line: str) -> list[str]:
    """Extract the raw substrings masked by '[REDACTED]' on a single line (internal only)."""
    if raw_line == safe_line or "[REDACTED]" not in safe_line:
        return []
    parts = safe_line.split("[REDACTED]")
    if not raw_line.startswith(parts[0]):
        return [raw_line]
    pos = len(parts[0])
    secrets: list[str] = []
    for idx in range(len(parts) - 1):
        nxt = parts[idx + 1]
        if idx == len(parts) - 2 and nxt == "":
            secrets.append(raw_line[pos:])
            break
        if nxt:
            end = raw_line.find(nxt, pos)
            if end == -1:
                secrets.append(raw_line[pos:])
                break
            secrets.append(raw_line[pos:end])
            pos = end + len(nxt)
        else:
            secrets.append("")
    return secrets


def _hidden_secrets_changed_alongside_diff(
    original_text: str,
    proposed_text: str,
    safe_original: str,
    safe_proposed: str,
    old_lines: list[str],
    new_lines: list[str],
    full_opcodes: list[tuple[str, int, int, int, int]],
) -> bool:
    """Return True if redacted secret values changed alongside visible diff lines (F257)."""
    if safe_original == original_text and safe_proposed == proposed_text:
        return False
    orig_aligned = mask_private_key_blocks_for_compare(original_text).splitlines()
    prop_aligned = mask_private_key_blocks_for_compare(proposed_text).splitlines()
    if len(orig_aligned) != len(old_lines) or len(prop_aligned) != len(new_lines):
        # Fallback if alignment ever diverges: compare raw vs safe secret presence
        return orig_aligned != prop_aligned

    for tag, i1, i2, j1, j2 in full_opcodes:
        if tag == "equal":
            for offset in range(i2 - i1):
                if "[REDACTED]" not in old_lines[i1 + offset]:
                    continue
                if orig_aligned[i1 + offset] != prop_aligned[j1 + offset]:
                    return True
        elif tag == "replace" and (i2 - i1) == (j2 - j1):
            for offset in range(i2 - i1):
                ol = old_lines[i1 + offset]
                nl = new_lines[j1 + offset]
                if (
                    "[REDACTED]" in ol
                    and "[REDACTED]" in nl
                    and _extract_line_secret_values(orig_aligned[i1 + offset], ol)
                    != _extract_line_secret_values(prop_aligned[j1 + offset], nl)
                ):
                    return True
    return False


def _build_preview_diff_lines(
    original_text: str,
    proposed_text: str,
    *,
    is_new: bool,
    max_lines: int | None = None,
    max_bytes: int = PREVIEW_MAX_BYTES,
) -> tuple[list[dict[str, Any]], int, int, bool, int, str | None, bool]:
    """Compute fast, size-capped, secret-redacted diff lines with line numbers (M50 PR 2A).

    Returns ``(diff_lines, additions, deletions, truncated, omitted_lines, change_summary, hidden_secrets_changed)``.
    """
    safe_original = redact_secrets(original_text)
    safe_proposed = redact_secrets(proposed_text)
    old_lines = safe_original.splitlines()
    new_lines = safe_proposed.splitlines()

    diff_lines: list[dict[str, Any]] = []
    additions = 0
    deletions = 0
    truncated = False
    used_bytes = 0
    total_emitted = 0

    def _try_append(entry: dict[str, Any]) -> None:
        nonlocal truncated, used_bytes, total_emitted
        total_emitted += 1
        if truncated:
            return
        if max_lines is not None and len(diff_lines) >= max_lines:
            truncated = True
            return
        line_bytes = len(str(entry.get("text", "")).encode("utf-8")) + 1
        if used_bytes + line_bytes > max_bytes and diff_lines:
            truncated = True
            return
        diff_lines.append(entry)
        used_bytes += line_bytes

    if is_new:
        additions = len(new_lines)
        for idx, line in enumerate(new_lines, start=1):
            _try_append(
                {"kind": "add", "old_line": None, "new_line": idx, "text": line}
            )
        omitted = max(0, total_emitted - len(diff_lines))
        return diff_lines, additions, deletions, omitted > 0, omitted, None, False

    # Trim common prefix and suffix in O(N) before invoking SequenceMatcher.
    prefix = 0
    min_len = min(len(old_lines), len(new_lines))
    while prefix < min_len and old_lines[prefix] == new_lines[prefix]:
        prefix += 1
    suffix = 0
    while (
        suffix < min_len - prefix and old_lines[-1 - suffix] == new_lines[-1 - suffix]
    ):
        suffix += 1

    mid_old = old_lines[prefix : len(old_lines) - suffix]
    mid_new = new_lines[prefix : len(new_lines) - suffix]

    if not mid_old and not mid_new:
        change_summary = _classify_invisible_change(original_text, proposed_text)
        return [], 0, 0, False, 0, change_summary, False

    # Guard against quadratic blowup when many repeated lines match across A and B.
    ca = Counter(mid_old)
    cb = Counter(mid_new)
    junk_limit = len(mid_new) // 100 + 1 if len(mid_new) >= 200 else 10**9
    equal_pairs = sum(ca[x] * n for x, n in cb.items() if n <= junk_limit)
    if equal_pairs > PREVIEW_DIFF_EQUAL_PAIR_LIMIT:
        mid_opcodes: Sequence[tuple[str, int, int, int, int]] = [
            ("replace", 0, len(mid_old), 0, len(mid_new))
        ]
    else:
        sm = SequenceMatcher(None, mid_old, mid_new, autojunk=True)
        mid_opcodes = sm.get_opcodes()

    full_opcodes: list[tuple[str, int, int, int, int]] = []
    if prefix > 0:
        full_opcodes.append(("equal", 0, prefix, 0, prefix))
    for tag, i1, i2, j1, j2 in mid_opcodes:
        full_opcodes.append((tag, i1 + prefix, i2 + prefix, j1 + prefix, j2 + prefix))
    if suffix > 0:
        full_opcodes.append(
            (
                "equal",
                len(old_lines) - suffix,
                len(old_lines),
                len(new_lines) - suffix,
                len(new_lines),
            )
        )

    groups = _group_opcodes(full_opcodes, n=PREVIEW_DIFF_CONTEXT_LINES)
    # Count exact total additions and deletions across all hunks.
    for group in groups:
        for tag, i1, i2, j1, j2 in group:
            if tag in {"delete", "replace"}:
                deletions += i2 - i1
            if tag in {"insert", "replace"}:
                additions += j2 - j1

    for group_idx, group in enumerate(groups):
        first = group[0]
        last = group[-1]
        if group_idx > 0 or first[1] > 0 or first[3] > 0:
            header = (
                f"@@ -{first[1] + 1},{last[2] - first[1]} "
                f"+{first[3] + 1},{last[4] - first[3]} @@"
            )
            _try_append(
                {"kind": "hunk", "old_line": None, "new_line": None, "text": header}
            )
        for tag, i1, i2, j1, j2 in group:
            if tag == "equal":
                if truncated:
                    total_emitted += i2 - i1
                else:
                    for offset in range(i2 - i1):
                        _try_append(
                            {
                                "kind": "context",
                                "old_line": i1 + offset + 1,
                                "new_line": j1 + offset + 1,
                                "text": old_lines[i1 + offset],
                            }
                        )
            elif tag in {"delete", "replace"}:
                if truncated:
                    total_emitted += i2 - i1
                else:
                    for old_idx in range(i1, i2):
                        _try_append(
                            {
                                "kind": "del",
                                "old_line": old_idx + 1,
                                "new_line": None,
                                "text": old_lines[old_idx],
                            }
                        )
                if tag == "replace":
                    if truncated:
                        total_emitted += j2 - j1
                    else:
                        for new_idx in range(j1, j2):
                            _try_append(
                                {
                                    "kind": "add",
                                    "old_line": None,
                                    "new_line": new_idx + 1,
                                    "text": new_lines[new_idx],
                                }
                            )
            elif tag == "insert":
                if truncated:
                    total_emitted += j2 - j1
                else:
                    for new_idx in range(j1, j2):
                        _try_append(
                            {
                                "kind": "add",
                                "old_line": None,
                                "new_line": new_idx + 1,
                                "text": new_lines[new_idx],
                            }
                        )

    hidden_secrets_changed = _hidden_secrets_changed_alongside_diff(
        original_text,
        proposed_text,
        safe_original,
        safe_proposed,
        old_lines,
        new_lines,
        full_opcodes,
    )
    omitted = max(0, total_emitted - len(diff_lines))
    return (
        diff_lines,
        additions,
        deletions,
        omitted > 0,
        omitted,
        None,
        hidden_secrets_changed,
    )


def build_file_edit_preview(
    tool_name: str,
    args: Mapping[str, Any],
    *,
    workspace_root: Path,
    allow_outside_workspace: bool = False,
    max_bytes: int = PREVIEW_MAX_BYTES,
) -> dict[str, Any] | None:
    """Build a size-capped diff preview for ``write_file`` / ``edit_file`` approvals (M38).

    Uses the exact same path-resolution and edit-application logic as the real
    ``write_file`` and ``edit_file`` tools so the proposed text matches what the
    tool will write on approval.
    """
    if tool_name not in {"write_file", "edit_file"}:
        return None
    raw_path = args.get("path")
    if not isinstance(raw_path, str) or not raw_path.strip():
        return {
            "path": "",
            "is_new": False,
            "is_binary": False,
            "too_large": False,
            "truncated": False,
            "max_bytes": max_bytes,
            "original": None,
            "proposed": None,
            "error": "Missing or invalid file path.",
        }

    root = workspace_root.resolve()
    target = _resolve_path(
        raw_path,
        allow_outside_workspace=allow_outside_workspace,
        workspace_root=root,
    )
    if isinstance(target, str):
        return {
            "path": raw_path,
            "is_new": False,
            "is_binary": False,
            "too_large": False,
            "truncated": False,
            "max_bytes": max_bytes,
            "original": None,
            "proposed": None,
            "error": target,
        }

    display_path = (
        target.relative_to(root).as_posix()
        if target.is_relative_to(root)
        else str(target)
    )
    base_info: dict[str, Any] = {
        "path": display_path,
        "absolute_path": str(target),
        "is_new": not target.exists(),
        "is_binary": False,
        "too_large": False,
        "truncated": False,
        "max_bytes": max_bytes,
    }

    if target.exists() and target.is_dir():
        return {
            **base_info,
            "original": None,
            "proposed": None,
            "error": f"Error: '{raw_path}' is a directory.",
        }

    is_new = not target.exists()
    original_text = ""
    original_bytes = 0
    if not is_new:
        try:
            file_size = target.stat().st_size
        except OSError as e:
            return {
                **base_info,
                "original": None,
                "proposed": None,
                "error": f"Error reading {raw_path}: {e}",
            }
        original_bytes = file_size
        if file_size > max_bytes:
            return {
                **base_info,
                "too_large": True,
                "truncated": True,
                "original_bytes": file_size,
                "original": None,
                "proposed": None,
                "reason": (
                    f"Existing file exceeds preview limit ({file_size} > {max_bytes} bytes)."
                ),
            }
        try:
            raw_bytes = target.read_bytes()
        except OSError as e:
            return {
                **base_info,
                "original": None,
                "proposed": None,
                "error": f"Error reading {raw_path}: {e}",
            }
        if b"\x00" in raw_bytes[:8192]:
            return {
                **base_info,
                "is_binary": True,
                "original_bytes": len(raw_bytes),
                "original": None,
                "proposed": None,
                "reason": "Binary file; preview unavailable.",
            }
        try:
            original_text = raw_bytes.decode("utf-8")
        except UnicodeDecodeError:
            return {
                **base_info,
                "is_binary": True,
                "original_bytes": len(raw_bytes),
                "original": None,
                "proposed": None,
                "reason": "Binary or non-UTF-8 file; preview unavailable.",
            }

    if tool_name == "write_file":
        content = args.get("content")
        if not isinstance(content, str):
            return {
                **base_info,
                "original_bytes": original_bytes,
                "original": None,
                "proposed": None,
                "error": "Missing or invalid 'content' argument.",
            }
        if "\x00" in content[:8192]:
            return {
                **base_info,
                "is_binary": True,
                "original_bytes": original_bytes,
                "original": None,
                "proposed": None,
                "reason": "Proposed content appears binary; preview unavailable.",
            }
        proposed_bytes = len(content.encode("utf-8"))
        if proposed_bytes > max_bytes:
            return {
                **base_info,
                "too_large": True,
                "truncated": True,
                "original_bytes": original_bytes,
                "proposed_bytes": proposed_bytes,
                "original": None,
                "proposed": None,
                "reason": (
                    f"Proposed content exceeds preview limit ({proposed_bytes} > {max_bytes} bytes)."
                ),
            }
        (
            diff_lines,
            additions,
            deletions,
            diff_truncated,
            diff_omitted_lines,
            change_summary,
            hidden_secrets_changed,
        ) = _build_preview_diff_lines(
            original_text,
            content,
            is_new=is_new,
            max_bytes=max_bytes,
        )
        res: dict[str, Any] = {
            **base_info,
            "original_bytes": original_bytes,
            "proposed_bytes": proposed_bytes,
            "original": original_text,
            "proposed": content,
            "diff_lines": diff_lines,
            "additions": additions,
            "deletions": deletions,
            "diff_truncated": diff_truncated,
            "diff_omitted_lines": diff_omitted_lines,
        }
        if change_summary is not None:
            res["change_summary"] = change_summary
        if hidden_secrets_changed:
            res["hidden_secrets_changed"] = True
        return res

    # tool_name == "edit_file"
    if is_new:
        return {
            **base_info,
            "original_bytes": 0,
            "original": None,
            "proposed": None,
            "error": f"Error: file not found: {raw_path}",
        }
    old_text = args.get("old_text")
    new_text = args.get("new_text")
    if not isinstance(old_text, str) or not isinstance(new_text, str):
        return {
            **base_info,
            "original_bytes": original_bytes,
            "original": None,
            "proposed": None,
            "error": "Missing or invalid 'old_text'/'new_text' arguments.",
        }
    original_from_edit, updated, err = _read_and_apply_edit(
        target, raw_path, old_text, new_text
    )
    if err is not None or updated is None:
        return {
            **base_info,
            "original_bytes": original_bytes,
            "original": None,
            "proposed": None,
            "error": err or "Edit did not apply.",
        }
    original_text = (
        original_from_edit if original_from_edit is not None else original_text
    )
    if "\x00" in updated[:8192]:
        return {
            **base_info,
            "is_binary": True,
            "original_bytes": original_bytes,
            "original": None,
            "proposed": None,
            "reason": "Proposed content appears binary; preview unavailable.",
        }
    proposed_bytes = len(updated.encode("utf-8"))
    if proposed_bytes > max_bytes:
        return {
            **base_info,
            "too_large": True,
            "truncated": True,
            "original_bytes": original_bytes,
            "proposed_bytes": proposed_bytes,
            "original": None,
            "proposed": None,
            "reason": (
                f"Proposed file exceeds preview limit ({proposed_bytes} > {max_bytes} bytes)."
            ),
        }
    (
        diff_lines,
        additions,
        deletions,
        diff_truncated,
        diff_omitted_lines,
        change_summary,
        hidden_secrets_changed,
    ) = _build_preview_diff_lines(
        original_text,
        updated,
        is_new=False,
        max_bytes=max_bytes,
    )
    res_edit: dict[str, Any] = {
        **base_info,
        "original_bytes": original_bytes,
        "proposed_bytes": proposed_bytes,
        "original": original_text,
        "proposed": updated,
        "diff_lines": diff_lines,
        "additions": additions,
        "deletions": deletions,
        "diff_truncated": diff_truncated,
        "diff_omitted_lines": diff_omitted_lines,
    }
    if change_summary is not None:
        res_edit["change_summary"] = change_summary
    if hidden_secrets_changed:
        res_edit["hidden_secrets_changed"] = True
    return res_edit


def make_file_tools(
    *,
    allow_outside_workspace: bool = False,
    workspace_root: Path | None = None,
    lsp_manager: LspManager | None = None,
    store: OutputStore | None = None,
) -> tuple[list[Callable[..., Any]], list[Callable[..., Any]]]:
    """Build (read_only_file_tools, write_file_tools) bound to a workspace root and policy."""
    bound_root = workspace_root.resolve() if workspace_root is not None else None

    def _root() -> Path:
        return bound_root if bound_root is not None else Path.cwd().resolve()

    def read_file(path: str, start_line: int = 1, end_line: int = 200) -> str:
        """Read a text file with line numbers.

        Args:
            path: Path to the file (relative to workspace root).
            start_line: 1-based starting line number (inclusive).
            end_line: 1-based ending line number (inclusive).
        """
        target = _resolve_path(
            path,
            allow_outside_workspace=allow_outside_workspace,
            workspace_root=_root(),
        )
        if isinstance(target, str):
            return target
        if not target.exists():
            if store is not None:
                candidate = path.strip()
                matched_id: str | None = None
                if candidate and candidate in store:
                    matched_id = candidate
                elif (
                    candidate.endswith(".txt")
                    and candidate[:-4]
                    and candidate[:-4] in store
                ):
                    matched_id = candidate[:-4]
                if matched_id is not None:
                    return (
                        f"Error: '{matched_id}' is a saved tool output id, not a workspace file. "
                        f"Use recall_output('{matched_id}', start_line={start_line}, end_line={end_line}) instead."
                    )
            return f"Error: file not found: {path}"
        if target.is_dir():
            return f"Error: '{path}' is a directory. Use glob_files to list it."

        try:
            lines = target.read_text(encoding="utf-8").splitlines()
        except (OSError, UnicodeDecodeError) as e:
            return f"Error reading {path}: {e}"

        total = len(lines)
        start_idx = max(0, start_line - 1)
        end_idx = min(total, end_line)
        numbered = [f"{i + 1:>4} | {lines[i]}" for i in range(start_idx, end_idx)]
        header = f"[{path} — lines {start_idx + 1}..{end_idx} of {total}]\n"
        return (header + "\n".join(numbered))[:MAX_OUTPUT_CHARS]

    def _write_file_sync(path: str, content: str) -> str:
        target = _resolve_path(
            path,
            allow_outside_workspace=allow_outside_workspace,
            workspace_root=_root(),
        )
        if isinstance(target, str):
            return target
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
            diag = check_file_diagnostics(target)
            msg = f"Wrote {len(content)} chars to {path}"
            return f"{msg}\n⚠️ Diagnostics:\n{diag}" if diag else msg
        except OSError as e:
            return f"Error writing {path}: {e}"

    def _edit_file_sync(path: str, old_text: str, new_text: str) -> str:
        target = _resolve_path(
            path,
            allow_outside_workspace=allow_outside_workspace,
            workspace_root=_root(),
        )
        if isinstance(target, str):
            return target
        _orig, updated, err = _read_and_apply_edit(target, path, old_text, new_text)
        if err is not None or updated is None:
            return err or f"Error: could not edit {path}."

        target.write_bytes(updated.encode("utf-8"))
        diag = check_file_diagnostics(target)
        msg = f"Successfully edited {path}"
        return f"{msg}\n⚠️ Diagnostics:\n{diag}" if diag else msg

    if lsp_manager is None:

        def write_file(path: str, content: str) -> str:
            """Create a new file or overwrite an existing file with full content.

            Args:
                path: Target file path (relative to workspace root).
                content: Complete text content to write.
            """
            return _write_file_sync(path, content)

        def edit_file(path: str, old_text: str, new_text: str) -> str:
            """Replace an exact snippet of text in an existing file.

            Args:
                path: Target file path (relative to workspace root).
                old_text: Exact existing text to find (must match once).
                new_text: Replacement text.
            """
            return _edit_file_sync(path, old_text, new_text)

        edit_file._mel_builtin_edit_file = True  # type: ignore[attr-defined]
        edit_file._mel_workspace_root = bound_root  # type: ignore[attr-defined]
        edit_file._mel_allow_outside_workspace = allow_outside_workspace  # type: ignore[attr-defined]
        rw_tools: list[Callable[..., Any]] = [write_file, edit_file]
    else:
        from maverick_harness.lsp.edit_diagnostics import (
            capture_pre_edit_diagnostics,
            collect_post_edit_diagnostics,
        )

        async def write_file_async(path: str, content: str) -> str:
            """Create a new file or overwrite an existing file with full content.

            Args:
                path: Target file path (relative to workspace root).
                content: Complete text content to write.
            """
            target = _resolve_path(
                path,
                allow_outside_workspace=allow_outside_workspace,
                workspace_root=_root(),
            )
            if isinstance(target, str):
                return target
            pre = await capture_pre_edit_diagnostics(lsp_manager, target)
            result = _write_file_sync(path, content)
            if result.startswith("Error"):
                return result
            lsp_diag = await collect_post_edit_diagnostics(lsp_manager, target, pre)
            return f"{result}\n{lsp_diag}" if lsp_diag else result

        async def edit_file_async(path: str, old_text: str, new_text: str) -> str:
            """Replace an exact snippet of text in an existing file.

            Args:
                path: Target file path (relative to workspace root).
                old_text: Exact existing text to find (must match once).
                new_text: Replacement text.
            """
            target = _resolve_path(
                path,
                allow_outside_workspace=allow_outside_workspace,
                workspace_root=_root(),
            )
            if isinstance(target, str):
                return target
            pre = await capture_pre_edit_diagnostics(lsp_manager, target)
            result = _edit_file_sync(path, old_text, new_text)
            if result.startswith("Error"):
                return result
            lsp_diag = await collect_post_edit_diagnostics(lsp_manager, target, pre)
            return f"{result}\n{lsp_diag}" if lsp_diag else result

        write_file_async.__name__ = "write_file"
        edit_file_async.__name__ = "edit_file"
        edit_file_async._mel_builtin_edit_file = True  # type: ignore[attr-defined]
        edit_file_async._mel_workspace_root = bound_root  # type: ignore[attr-defined]
        edit_file_async._mel_allow_outside_workspace = allow_outside_workspace  # type: ignore[attr-defined]
        rw_tools = [write_file_async, edit_file_async]

    def glob_files(pattern: str = "**/*") -> str:
        """Find files matching a glob pattern in the workspace.

        Args:
            pattern: Glob pattern (e.g. 'src/**/*.py', '*.toml').
        """
        root = _root()
        resolved = _resolve_glob(
            pattern,
            allow_outside_workspace=allow_outside_workspace,
            workspace_root=root,
        )
        if isinstance(resolved, str):
            return resolved
        base, rel_pattern = resolved

        matches: list[str] = []
        try:
            candidates = sorted(base.glob(rel_pattern))
        except (NotImplementedError, ValueError, OSError) as e:
            return f"Error: invalid glob pattern '{pattern}': {e}"

        for p in candidates:
            if any(part in IGNORED_DIRS for part in p.parts):
                continue
            if p.is_file() and not _is_secret_path(p):
                display = str(p.relative_to(root)) if p.is_relative_to(root) else str(p)
                matches.append(display)

        if not matches:
            return f"No files matched pattern: {pattern}"
        return "\n".join(matches[:200])

    def grep_search(pattern: str, glob_pattern: str = "**/*") -> str:
        """Search workspace files using a Python regular expression.

        For finding semantic callers/references, definitions, or static type errors
        in Python or TypeScript/JavaScript, prefer the `lsp` tool when available.

        Args:
            pattern: Regex pattern to search for (e.g. 'def create_model', 'class .*Event').
            glob_pattern: Limit search to files matching this glob (default: all files).
        """
        try:
            regex = re.compile(pattern)
        except re.error as e:
            return f"Error: invalid regex '{pattern}': {e}"

        root = _root()
        resolved = _resolve_glob(
            glob_pattern,
            allow_outside_workspace=allow_outside_workspace,
            workspace_root=root,
        )
        if isinstance(resolved, str):
            return resolved
        base, rel_pattern = resolved

        try:
            candidates = sorted(base.glob(rel_pattern))
        except (NotImplementedError, ValueError, OSError) as e:
            return f"Error: invalid glob pattern '{glob_pattern}': {e}"

        hits: list[str] = []

        for p in candidates:
            if (
                not p.is_file()
                or any(part in IGNORED_DIRS for part in p.parts)
                or _is_secret_path(p)
            ):
                continue
            try:
                for line_no, line in enumerate(
                    p.read_text(encoding="utf-8").splitlines(), start=1
                ):
                    if regex.search(line):
                        rel = p.relative_to(root) if p.is_relative_to(root) else p
                        hits.append(f"{rel}:{line_no}: {line.strip()}")
                        if len(hits) >= 100:
                            return "\n".join(hits) + "\n... (truncated at 100 matches)"
            except (UnicodeDecodeError, PermissionError, OSError):
                continue

        return "\n".join(hits) if hits else f"No matches found for pattern '{pattern}'."

    return [read_file, glob_files, grep_search], rw_tools


# Default host-confined file tools for direct imports/tests
_default_ro, _default_rw = make_file_tools(allow_outside_workspace=False)
read_file, glob_files, grep_search = _default_ro
write_file, edit_file = _default_rw
