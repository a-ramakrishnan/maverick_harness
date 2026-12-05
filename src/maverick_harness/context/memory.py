from pathlib import Path

DEFAULT_MEMORY_FILENAMES = ("MAVERICK.md", "AGENTS.md", "CLAUDE.md")
MAX_MEMORY_CHARS = 8_000


def load_project_memory(
    workspace: Path | None = None,
    *,
    filenames: tuple[str, ...] = DEFAULT_MEMORY_FILENAMES,
    max_chars: int = MAX_MEMORY_CHARS,
) -> str:
    """Discover and concatenate workspace instruction files (e.g. MAVERICK.md, AGENTS.md)."""
    root = (workspace or Path.cwd()).resolve()
    sections: list[str] = []

    for name in filenames:
        candidate = root / name
        if not candidate.is_file():
            continue
        try:
            text = candidate.read_text(encoding="utf-8").strip()
        except (OSError, UnicodeDecodeError):
            continue
        if text:
            sections.append(f"### {name}\n{text}")

    if not sections:
        return ""

    combined = "\n\n".join(sections)
    if len(combined) > max_chars:
        combined = combined[:max_chars] + "\n... [project memory truncated]"
    return combined
