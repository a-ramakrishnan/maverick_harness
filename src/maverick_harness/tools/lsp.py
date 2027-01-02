"""Read-only ``lsp`` tool for definition, references, hover, and diagnostics (M40 Phase 3)."""

from __future__ import annotations

import asyncio
import json
import os
import re
import tomllib
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Literal

from maverick_harness.lsp.client import LspError, LspTimeoutError
from maverick_harness.lsp.config import (
    LspLanguage,
    extensions_for_language,
    language_for_path,
)
from maverick_harness.lsp.edit_diagnostics import has_unapproved_project_python
from maverick_harness.lsp.manager import LspManager, LspUnavailableError
from maverick_harness.lsp.protocol import (
    LspDiagnostic,
    LspLocation,
    find_symbol_utf16_col,
)
from maverick_harness.tools.files import (
    IGNORED_DIRS,
    MAX_OUTPUT_CHARS,
    _is_secret_path,
    _resolve_path,
)

LspAction = Literal["definition", "references", "hover", "diagnostics"]

_TEXT_FALLBACK_MAX_FILES = 5_000
_TEXT_FALLBACK_MAX_BYTES = 512 * 1024
_TEXT_FALLBACK_MAX_EXTRA_FILES = 30
_TEXT_FALLBACK_MAX_LINES_PER_FILE = 5
_TS_REFERENCES_OPEN_CAP = 30


def _display_path(path: Path, workspace_root: Path) -> str:
    try:
        return path.resolve().relative_to(workspace_root.resolve()).as_posix()
    except ValueError:
        return str(path)


def _read_line_preview(path: Path, line_one_based: int) -> str:
    if _is_secret_path(path):
        return ""
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ""
    idx = line_one_based - 1
    if 0 <= idx < len(lines):
        return lines[idx].strip()[:140]
    return ""


def _python_server_include_roots(workspace_root: Path) -> list[Path]:
    """Return resolved ``include`` directories from pyrightconfig.json or pyproject.toml.

    When a Python project configures explicit ``include`` paths (e.g. ``["src"]``),
    Pyright already indexes every file inside those roots, so text-only matches
    inside them belong to different symbols with the same name rather than missed
    callers outside server scope (such as ``tests/``).
    """
    root = workspace_root.resolve()
    raw_includes: list[str] = []
    pyright_cfg = root / "pyrightconfig.json"
    if pyright_cfg.is_file():
        try:
            parsed = json.loads(pyright_cfg.read_text(encoding="utf-8"))
            if isinstance(parsed, dict) and isinstance(parsed.get("include"), list):
                raw_includes = [x for x in parsed["include"] if isinstance(x, str)]
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            pass
    if not raw_includes:
        pyproject = root / "pyproject.toml"
        if pyproject.is_file():
            try:
                parsed_toml = tomllib.loads(pyproject.read_text(encoding="utf-8"))
                tool_cfg = parsed_toml.get("tool", {})
                if isinstance(tool_cfg, dict):
                    for key in ("pyright", "basedpyright"):
                        sec = tool_cfg.get(key)
                        if isinstance(sec, dict) and isinstance(
                            sec.get("include"), list
                        ):
                            raw_includes = [
                                x for x in sec["include"] if isinstance(x, str)
                            ]
                            break
            except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError):
                pass
    roots: list[Path] = []
    for entry in raw_includes:
        cleaned = entry.strip()
        if not cleaned or any(ch in cleaned for ch in "*?["):
            continue
        cand = (root / cleaned).resolve()
        if cand != root and cand.is_relative_to(root):
            roots.append(cand)
    return roots


def _find_text_only_reference_files(
    workspace_root: Path,
    symbol: str,
    lsp_files: set[Path],
    *,
    language: LspLanguage,
) -> tuple[list[tuple[str, list[int]]], int]:
    """Find workspace files matching ``symbol`` by text search that LSP did not return.

    Returns ``(out_of_scope_matches, in_scope_unconfirmed_count)``:
    - ``out_of_scope_matches`` lists files outside a server's configured ``include``
      roots (for example, ``tests/`` when ``pyproject.toml`` sets ``include = ["src"]``).
    - ``in_scope_unconfirmed_count`` counts files inside configured ``include`` roots
      that mention ``symbol`` but weren't returned by LSP (F122), so callers know
      without flooding the output with same-name decoys.
    """
    clean = symbol.strip()
    if not clean:
        return [], 0
    pattern = re.compile(rf"(?<!\w){re.escape(clean)}(?!\w)")
    exts = extensions_for_language(language)
    root = workspace_root.resolve()
    include_roots = _python_server_include_roots(root) if language == "python" else []
    extra: list[tuple[str, list[int]]] = []
    in_scope_unconfirmed = 0
    scanned = 0

    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(
            d for d in dirnames if d not in IGNORED_DIRS and not d.startswith(".")
        )
        for fname in sorted(filenames):
            if Path(fname).suffix.lower() not in exts:
                continue
            p = Path(dirpath) / fname
            if _is_secret_path(p):
                continue
            resolved = p.resolve()
            if resolved in lsp_files:
                continue
            scanned += 1
            if scanned > _TEXT_FALLBACK_MAX_FILES:
                return extra, in_scope_unconfirmed
            try:
                if resolved.stat().st_size > _TEXT_FALLBACK_MAX_BYTES:
                    continue
                text = resolved.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            if clean not in text:
                continue
            if include_roots and any(
                resolved.is_relative_to(inc) for inc in include_roots
            ):
                if pattern.search(text):
                    in_scope_unconfirmed += 1
                continue
            if len(extra) >= _TEXT_FALLBACK_MAX_EXTRA_FILES:
                continue
            matched_lines: list[int] = []
            for lineno, line_text in enumerate(text.splitlines(), start=1):
                if pattern.search(line_text):
                    matched_lines.append(lineno)
                    if len(matched_lines) >= _TEXT_FALLBACK_MAX_LINES_PER_FILE:
                        break
            if matched_lines:
                extra.append((_display_path(resolved, root), matched_lines))
    return extra, in_scope_unconfirmed


def _format_locations(
    locations: list[LspLocation],
    workspace_root: Path,
    *,
    max_results: int,
) -> tuple[list[str], set[Path], bool]:
    lines: list[str] = []
    files: set[Path] = set()
    truncated = False
    for loc in locations:
        if _is_secret_path(loc.path):
            continue
        files.add(loc.path.resolve())
        if len(lines) >= max_results:
            truncated = True
            continue
        disp = _display_path(loc.path, workspace_root)
        snippet = _read_line_preview(loc.path, loc.line)
        if snippet:
            lines.append(f"  {disp}:{loc.line}  {snippet}")
        else:
            lines.append(f"  {disp}:{loc.line}")
    return lines, files, truncated


def _format_diagnostics(
    diagnostics: list[LspDiagnostic],
    *,
    max_results: int,
) -> tuple[list[str], bool]:
    lines: list[str] = []
    truncated = len(diagnostics) > max_results
    for d in diagnostics[:max_results]:
        meta_parts = [p for p in (d.source, d.code) if p]
        meta = f" ({':'.join(meta_parts)})" if meta_parts else ""
        lines.append(f"  line {d.line} [{d.severity}]{meta}: {d.message}")
    return lines, truncated


def make_lsp_tool(
    manager: LspManager,
    *,
    workspace_root: Path | None = None,
    allow_outside_workspace: bool = False,
) -> Callable[..., Awaitable[str]]:
    """Create the read-only ``lsp(action, path, line=None, symbol="")`` tool."""
    bound_root = (
        workspace_root.resolve()
        if workspace_root is not None
        else manager.workspace_root.resolve()
    )

    async def lsp(
        action: LspAction,
        path: str,
        line: int | None = None,
        symbol: str = "",
    ) -> str:
        """Query a local language server for code intelligence (read-only).

        ALWAYS prefer this over grep_search/read_file when you need exact definitions,
        all callers/references (including aliased imports or same-name methods on
        different classes), inferred types, or static type diagnostics in Python or
        TypeScript/JavaScript.

        Args:
            action: One of ``"definition"``, ``"references"``, ``"hover"``, or ``"diagnostics"``.
            path: Path to the file (relative to workspace root).
            line: Optional 1-based line number (if omitted, automatically locates the definition or first occurrence of ``symbol`` in ``path``).
            symbol: Exact identifier name (required for definition, references, and hover; no column number needed).
        """
        valid_actions = {"definition", "references", "hover", "diagnostics"}
        if action not in valid_actions:
            return (
                f"Error: unknown lsp action '{action}'. "
                "Use one of: definition, references, hover, diagnostics."
            )

        target = _resolve_path(
            path,
            allow_outside_workspace=allow_outside_workspace,
            workspace_root=bound_root,
        )
        if isinstance(target, str):
            return target
        if not target.exists():
            return f"Error: file not found: {path}"
        if target.is_dir():
            return f"Error: '{path}' is a directory. Pass a source file path."

        lang = language_for_path(target)
        if lang is None:
            return (
                f"LSP unavailable for '{path}': only Python (.py/.pyi) and "
                "TypeScript/JavaScript (.ts/.tsx/.js/.jsx) are supported. "
                "Use grep_search or read_file instead."
            )

        utf16_col = 0
        line_zero = 0
        if action != "diagnostics":
            clean_sym = (symbol or "").strip()
            if not clean_sym:
                return f"Error: lsp '{action}' requires a non-empty 'symbol' name."
            try:
                file_lines = target.read_text(
                    encoding="utf-8", errors="replace"
                ).splitlines()
            except OSError as exc:
                return f"Error reading {path}: {exc}"
            if line is None:
                def_re = re.compile(
                    rf"^\s*(?:export\s+)?(?:default\s+)?(?:async\s+)?"
                    rf"(?:def|class|function|const|let|var|type|interface)\s+"
                    rf"{re.escape(clean_sym)}(?!\w)"
                )
                matched_line: int | None = None
                for idx, txt in enumerate(file_lines, start=1):
                    if def_re.search(txt) and find_symbol_utf16_col(txt, clean_sym):
                        matched_line = idx
                        break
                if matched_line is None:
                    for idx, txt in enumerate(file_lines, start=1):
                        if find_symbol_utf16_col(txt, clean_sym) is not None:
                            matched_line = idx
                            break
                if matched_line is None:
                    return (
                        f"Error: symbol '{clean_sym}' not found anywhere in {path}. "
                        "Use read_file to check the exact symbol name."
                    )
                line = matched_line
            elif isinstance(line, bool) or not isinstance(line, int):
                return f"Error: lsp '{action}' requires a 1-based integer 'line'."
            if line < 1 or line > len(file_lines):
                return (
                    f"Error: line {line} is out of range for {path} "
                    f"(file has {len(file_lines)} line(s))."
                )
            line_text = file_lines[line - 1]
            found = find_symbol_utf16_col(line_text, clean_sym)
            if found is None:
                return (
                    f"Error: symbol '{clean_sym}' not found on {path}:{line} "
                    f"(line text: {line_text.strip()[:140]!r}). "
                    "Use read_file to check the exact line number and symbol name."
                )
            _py_col, utf16_col = found
            line_zero = line - 1

        max_results = manager.config.max_results
        try:
            if action == "definition":
                locs = await manager.definition(lang, target, line_zero, utf16_col)
                formatted, _files, truncated = _format_locations(
                    locs, bound_root, max_results=max_results
                )
                if not formatted:
                    return (
                        f"No definition found for '{symbol.strip()}' at {path}:{line}. "
                        "Try grep_search."
                    )
                header = f"Definition(s) of '{symbol.strip()}' from {path}:{line} ({len(formatted)}):"
                out = [header, *formatted]
                if truncated:
                    out.append(
                        f"  ... (truncated to {max_results} of {len(locs)} results)"
                    )
                return "\n".join(out)[:MAX_OUTPUT_CHARS]

            if action == "references":
                locs = await manager.references(lang, target, line_zero, utf16_col)
                formatted, lsp_files, truncated = _format_locations(
                    locs, bound_root, max_results=max_results
                )
                extra_text_files, in_scope_unconfirmed = await asyncio.to_thread(
                    _find_text_only_reference_files,
                    bound_root,
                    symbol.strip(),
                    lsp_files,
                    language=lang,
                )
                # F128: TypeScript's tsserver may not have loaded unopened workspace files
                # yet (or uses an inferred project without tsconfig.json). Open candidate
                # files that mention the symbol (capped) and ask once more.
                if lang == "typescript" and extra_text_files:
                    candidate_paths: list[Path] = []
                    for rel_p, _matched_lines in extra_text_files[
                        :_TS_REFERENCES_OPEN_CAP
                    ]:
                        cand = (bound_root / rel_p).resolve()
                        if cand.is_file() and not _is_secret_path(cand):
                            candidate_paths.append(cand)
                    if candidate_paths:
                        await manager.sync_files(lang, candidate_paths)
                        locs = await manager.references(
                            lang, target, line_zero, utf16_col
                        )
                        formatted, lsp_files, truncated = _format_locations(
                            locs, bound_root, max_results=max_results
                        )
                        (
                            extra_text_files,
                            in_scope_unconfirmed,
                        ) = await asyncio.to_thread(
                            _find_text_only_reference_files,
                            bound_root,
                            symbol.strip(),
                            lsp_files,
                            language=lang,
                        )
                out: list[str] = []
                if formatted:
                    out.append(
                        f"References to '{symbol.strip()}' from {path}:{line} ({len(formatted)}):"
                    )
                    out.extend(formatted)
                    if truncated:
                        out.append(
                            f"  ... (truncated to {max_results} of {len(locs)} results)"
                        )
                else:
                    out.append(
                        f"No LSP references found for '{symbol.strip()}' at {path}:{line}."
                    )
                if extra_text_files:
                    out.append(
                        "Also mentioned in files not returned by LSP (text-only matches — may be another symbol with the same name, dynamic/untyped usage, or files outside server scope):"
                    )
                    for rel_p, matched_lines in extra_text_files:
                        lns = ", ".join(str(n) for n in matched_lines)
                        out.append(f"  {rel_p} (lines {lns})")
                if in_scope_unconfirmed:
                    out.append(
                        f"Note: {in_scope_unconfirmed} more file(s) mention '{symbol.strip()}' "
                        "but weren't confirmed by LSP (different symbol with the same name, "
                        "or untyped/dynamic callers)."
                    )
                elif not extra_text_files and not formatted:
                    out.append("Try grep_search to verify text occurrences.")
                return "\n".join(out)[:MAX_OUTPUT_CHARS]

            if action == "hover":
                text = await manager.hover(lang, target, line_zero, utf16_col)
                if not text:
                    return (
                        f"No hover/type information found for '{symbol.strip()}' "
                        f"at {path}:{line}."
                    )
                return f"Hover for '{symbol.strip()}' at {path}:{line}:\n{text}"[
                    :MAX_OUTPUT_CHARS
                ]

            # action == "diagnostics"
            diags = await manager.diagnostics(lang, target, raise_on_timeout=True)
            unapproved_py_note = (
                'Note: project Python (.venv) is not approved yet, so "package missing" '
                "errors may be false. Approve project LSP (or run 'mel lsp approve') "
                "to use the project's environment."
                if lang == "python" and has_unapproved_project_python(manager)
                else ""
            )
            if not diags:
                base = f"No diagnostics (0 errors) in {path}."
                return f"{base}\n{unapproved_py_note}" if unapproved_py_note else base
            formatted_d, truncated = _format_diagnostics(diags, max_results=max_results)
            out = [f"Diagnostics in {path} ({len(diags)}):", *formatted_d]
            if truncated:
                out.append(
                    f"  ... (truncated to {max_results} of {len(diags)} diagnostics)"
                )
            if unapproved_py_note:
                out.append(unapproved_py_note)
            return "\n".join(out)[:MAX_OUTPUT_CHARS]

        except LspUnavailableError as exc:
            return f"LSP unavailable: {exc} Use grep_search or read_file instead."
        except LspTimeoutError as exc:
            return f"LSP timed out: {exc} Try grep_search or read_file instead."
        except LspError as exc:
            return f"LSP error: {exc} Try grep_search or read_file instead."

    return lsp
