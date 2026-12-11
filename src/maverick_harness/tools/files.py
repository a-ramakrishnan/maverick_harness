import re
from collections.abc import Callable
from pathlib import Path

from maverick_harness.context.diagnostics import check_file_diagnostics

MAX_OUTPUT_CHARS = 12_000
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
    if candidate == candidate.parent or candidate == Path.home().resolve():
        raise ValueError(
            f"Refusing to use overly broad directory as workspace_root: '{candidate}'."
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


def make_file_tools(
    *,
    allow_outside_workspace: bool = False,
    workspace_root: Path | None = None,
) -> tuple[list[Callable[..., str]], list[Callable[..., str]]]:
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

    def write_file(path: str, content: str) -> str:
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
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
            diag = check_file_diagnostics(target)
            msg = f"Wrote {len(content)} chars to {path}"
            return f"{msg}\n⚠️ Diagnostics:\n{diag}" if diag else msg
        except OSError as e:
            return f"Error writing {path}: {e}"

    def edit_file(path: str, old_text: str, new_text: str) -> str:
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
        if not target.exists():
            return f"Error: file not found: {path}"

        content = target.read_text(encoding="utf-8")
        count = content.count(old_text)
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
                f"Error: old_text not found in {path}.{hint} "
                "Use read_file to inspect exact lines before retrying."
            )
        if count > 1:
            return (
                f"Error: old_text matched {count} times in {path}. "
                "Include more surrounding lines so the match is unique."
            )

        updated = content.replace(old_text, new_text, 1)
        target.write_text(updated, encoding="utf-8")
        diag = check_file_diagnostics(target)
        msg = f"Successfully edited {path}"
        return f"{msg}\n⚠️ Diagnostics:\n{diag}" if diag else msg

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

    return [read_file, glob_files, grep_search], [write_file, edit_file]


# Default host-confined file tools for direct imports/tests
_default_ro, _default_rw = make_file_tools(allow_outside_workspace=False)
read_file, glob_files, grep_search = _default_ro
write_file, edit_file = _default_rw
