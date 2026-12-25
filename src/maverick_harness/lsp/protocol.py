"""LSP JSON-RPC 2.0 stdio framing, URI helpers, and UTF-16 position math (M40)."""

from __future__ import annotations

import asyncio
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse


class LspProtocolError(RuntimeError):
    """Raised when LSP framing or JSON-RPC payloads are malformed."""


def encode_message(payload: dict[str, Any]) -> bytes:
    """Encode a JSON-RPC message with the LSP ``Content-Length`` header."""
    body = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode(
        "utf-8"
    )
    header = f"Content-Length: {len(body)}\r\n\r\n".encode("ascii")
    return header + body


async def read_message(reader: asyncio.StreamReader) -> dict[str, Any] | None:
    """Read one Content-Length-framed JSON-RPC message from ``reader``.

    Returns ``None`` cleanly on EOF.
    """
    content_length: int | None = None
    while True:
        line_bytes = await reader.readline()
        if not line_bytes:
            return None
        line = line_bytes.decode("ascii", errors="replace").strip()
        if not line:
            if content_length is not None:
                break
            # Skip any stray leading blank lines before headers.
            continue
        colon = line.find(":")
        if colon == -1:
            continue
        name = line[:colon].strip().lower()
        value = line[colon + 1 :].strip()
        if name == "content-length":
            try:
                content_length = int(value)
            except ValueError as exc:
                raise LspProtocolError(
                    f"Invalid Content-Length header: {value!r}"
                ) from exc

    if content_length is None or content_length < 0:
        raise LspProtocolError("Missing or negative Content-Length header.")
    if content_length == 0:
        return {}

    try:
        body = await reader.readexactly(content_length)
    except asyncio.IncompleteReadError:
        return None
    try:
        parsed = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise LspProtocolError(f"Malformed JSON-RPC body: {exc}") from exc
    if not isinstance(parsed, dict):
        raise LspProtocolError(f"Expected JSON object, got {type(parsed).__name__}")
    return parsed


def path_to_uri(path: Path) -> str:
    """Convert a local filesystem path to a canonical ``file://`` URI."""
    return path.resolve().as_uri()


def uri_to_path(uri: str) -> Path | None:
    """Convert a ``file://`` URI to a resolved :class:`Path`, or None if non-file."""
    parsed = urlparse(uri)
    if parsed.scheme.lower() != "file":
        return None
    raw_path = unquote(parsed.path)
    if parsed.netloc and parsed.netloc.lower() != "localhost":
        raw_path = f"//{parsed.netloc}{raw_path}"
    # Handle Windows /C:/... URIs gracefully
    if len(raw_path) >= 3 and raw_path[0] == "/" and raw_path[2] == ":":
        raw_path = raw_path[1:]
    try:
        return Path(raw_path).resolve()
    except OSError:
        return Path(raw_path)


def py_col_to_utf16(line_text: str, py_col: int) -> int:
    """Convert a 0-based Python ``str`` character index into a 0-based UTF-16 offset."""
    clamped = max(0, min(py_col, len(line_text)))
    return len(line_text[:clamped].encode("utf-16-le")) // 2


def utf16_col_to_py(line_text: str, utf16_col: int) -> int:
    """Convert a 0-based UTF-16 code-unit offset into a 0-based Python ``str`` index."""
    if utf16_col <= 0:
        return 0
    encoded = line_text.encode("utf-16-le")
    byte_limit = min(utf16_col * 2, len(encoded))
    return len(encoded[:byte_limit].decode("utf-16-le", errors="ignore"))


def find_symbol_utf16_col(line_text: str, symbol: str) -> tuple[int, int] | None:
    """Find ``symbol`` on ``line_text`` and return ``(py_col, utf16_col)``.

    Prefers whole-identifier matches (using Unicode-aware word boundaries
    ``(?<!\\w)...(?!\\w)``) so searching for ``bar`` skips ``foobar``, falling
    back to exact substring search when ``symbol`` contains punctuation.
    """
    clean = symbol.strip()
    if not clean:
        return None

    # Whole-token match (works with Unicode identifiers such as café, 日本語, π_val)
    word_pat = re.compile(rf"(?<!\w){re.escape(clean)}(?!\w)")
    match = word_pat.search(line_text)
    if match is not None:
        py_col = match.start()
        return py_col, py_col_to_utf16(line_text, py_col)

    idx = line_text.find(clean)
    if idx != -1:
        return idx, py_col_to_utf16(line_text, idx)
    return None


@dataclass(frozen=True)
class LspLocation:
    """Normalized 1-based location returned by definition / references."""

    path: Path
    line: int  # 1-based
    character: int  # 0-based UTF-16
    end_line: int = 0
    end_character: int = 0


def parse_locations(raw: Any) -> list[LspLocation]:
    """Parse LSP ``Location | Location[] | LocationLink[] | None`` into :class:`LspLocation`."""
    if raw is None:
        return []
    entries = raw if isinstance(raw, list) else [raw]
    out: list[LspLocation] = []
    seen: set[tuple[Path, int, int]] = set()
    for item in entries:
        if not isinstance(item, dict):
            continue
        if "targetUri" in item:
            uri = str(item.get("targetUri") or "")
            rng = item.get("targetSelectionRange") or item.get("targetRange") or {}
        else:
            uri = str(item.get("uri") or "")
            rng = item.get("range") or {}
        path = uri_to_path(uri)
        if path is None or not isinstance(rng, dict):
            continue
        start = rng.get("start") or {}
        end = rng.get("end") or {}
        if not isinstance(start, dict):
            continue
        line = int(start.get("line", 0)) + 1
        char = int(start.get("character", 0))
        end_line = int(end.get("line", line - 1)) + 1 if isinstance(end, dict) else line
        end_char = int(end.get("character", char)) if isinstance(end, dict) else char
        key = (path, line, char)
        if key in seen:
            continue
        seen.add(key)
        out.append(
            LspLocation(
                path=path,
                line=line,
                character=char,
                end_line=end_line,
                end_character=end_char,
            )
        )
    return out


_SEVERITY_NAMES: dict[int, str] = {
    1: "error",
    2: "warning",
    3: "info",
    4: "hint",
}


@dataclass(frozen=True)
class LspDiagnostic:
    """Normalized diagnostic entry (1-based line number)."""

    path: Path
    line: int  # 1-based
    character: int  # 0-based UTF-16
    severity: str  # "error" | "warning" | "info" | "hint"
    message: str
    code: str = ""
    source: str = ""
    end_line: int = 0
    end_character: int = 0


def parse_diagnostics(uri: str, raw_list: Any) -> list[LspDiagnostic]:
    """Parse LSP diagnostic dicts for ``uri`` into :class:`LspDiagnostic` entries."""
    path = uri_to_path(uri)
    if path is None or not isinstance(raw_list, list):
        return []
    out: list[LspDiagnostic] = []
    for item in raw_list:
        if not isinstance(item, dict):
            continue
        rng = item.get("range") or {}
        start = rng.get("start") if isinstance(rng, dict) else {}
        end = rng.get("end") if isinstance(rng, dict) else {}
        line = int(start.get("line", 0)) + 1 if isinstance(start, dict) else 1
        char = int(start.get("character", 0)) if isinstance(start, dict) else 0
        end_line = int(end.get("line", line - 1)) + 1 if isinstance(end, dict) else line
        end_char = int(end.get("character", char)) if isinstance(end, dict) else char
        sev_num = item.get("severity")
        severity = _SEVERITY_NAMES.get(
            int(sev_num) if isinstance(sev_num, int) else 1, "error"
        )
        raw_code = item.get("code")
        code = "" if raw_code is None else str(raw_code)
        source = str(item.get("source") or "")
        message = str(item.get("message") or "").strip()
        if not message:
            continue
        out.append(
            LspDiagnostic(
                path=path,
                line=line,
                character=char,
                severity=severity,
                message=message,
                code=code,
                source=source,
                end_line=end_line,
                end_character=end_char,
            )
        )
    return out


def format_hover_contents(contents: Any) -> str:
    """Format an LSP ``Hover.contents`` value into clean readable text."""
    if contents is None:
        return ""
    if isinstance(contents, str):
        return contents.strip()
    if isinstance(contents, dict):
        val = contents.get("value")
        lang = contents.get("language")
        if isinstance(val, str):
            text = val.strip()
            if isinstance(lang, str) and lang and not text.startswith("```"):
                return f"```{lang}\n{text}\n```"
            return text
        return ""
    if isinstance(contents, list):
        parts = [format_hover_contents(item) for item in contents]
        return "\n\n".join(p for p in parts if p)
    return ""
