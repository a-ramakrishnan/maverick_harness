from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from maverick_harness.lsp.manager import LspManager

from maverick_harness.context.diagnostics import check_file_diagnostics

MAX_OUTPUT_CHARS = 12_000
PREVIEW_MAX_BYTES = 256 * 1024  # 256 KiB cap for write/edit approval previews (M38)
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


def _apply_edit_text(
    content: str, old_text: str, new_text: str, path: str
) -> tuple[str | None, str | None]:
    """Apply Mel's exact single-match edit without disturbing line endings outside the match (F77)."""
    old_parts = old_text.replace("\r\n", "\n").split("\n")
    pattern = re.compile(r"\r?\n".join(re.escape(part) for part in old_parts))
    matches = list(pattern.finditer(content))
    count = len(matches)
    if count == 0:
        first_line = next(
            (ln.strip() for ln in old_text.splitlines() if ln.strip()), ""
        )
        hint = ""
        if first_line:
            near_lines = [
                str(i)
                for i, ln in enumerate(content.splitlines(), start=1)
                if first_line in ln
            ][:5]
            if near_lines:
                hint = f" Similar text found near line(s): {', '.join(near_lines)}."
        return (
            None,
            (
                f"Error: old_text not found in {path}.{hint} "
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
    raw_text = target.read_bytes().decode("utf-8")
    updated, err = _apply_edit_text(raw_text, old_text, new_text, path)
    if err is not None or updated is None:
        return raw_text, None, err
    return raw_text, updated, None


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
        return {
            **base_info,
            "original_bytes": original_bytes,
            "proposed_bytes": proposed_bytes,
            "original": original_text,
            "proposed": content,
        }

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
    return {
        **base_info,
        "original_bytes": original_bytes,
        "proposed_bytes": proposed_bytes,
        "original": original_text,
        "proposed": updated,
    }


def make_file_tools(
    *,
    allow_outside_workspace: bool = False,
    workspace_root: Path | None = None,
    lsp_manager: LspManager | None = None,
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
