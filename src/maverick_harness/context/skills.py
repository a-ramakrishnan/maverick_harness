from collections.abc import Callable
from pathlib import Path

from pydantic import BaseModel

DEFAULT_SKILLS_SUBDIR = Path(".maverick") / "skills"


class SkillMetadata(BaseModel):
    """Lightweight skill descriptor shown upfront in the system prompt."""

    name: str
    description: str
    path: Path


def _parse_frontmatter(text: str) -> dict[str, str]:
    """Parse simple 'key: value' YAML frontmatter delimited by --- lines."""
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}
    meta: dict[str, str] = {}
    for line in lines[1:]:
        if line.strip() == "---":
            break
        if ":" in line:
            k, v = line.split(":", 1)
            meta[k.strip().lower()] = v.strip().strip('"').strip("'")
    return meta


def discover_skills(
    workspace: Path | None = None,
    *,
    skills_dir: Path | None = None,
) -> dict[str, SkillMetadata]:
    """Find all SKILL.md files under .maverick/skills/ (or a custom skills_dir)."""
    base = skills_dir or ((workspace or Path.cwd()).resolve() / DEFAULT_SKILLS_SUBDIR)
    if not base.is_dir():
        return {}

    skills: dict[str, SkillMetadata] = {}
    for skill_file in sorted(base.glob("*/SKILL.md")):
        try:
            text = skill_file.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        meta = _parse_frontmatter(text)
        name = meta.get("name") or skill_file.parent.name
        description = meta.get("description") or "No description provided."
        skills[name] = SkillMetadata(
            name=name, description=description, path=skill_file
        )
    return skills


def format_skills_catalog(workspace: Path | None = None) -> str:
    """Format a compact catalog of discovered skills for the system prompt."""
    skills = discover_skills(workspace)
    if not skills:
        return ""
    lines = [f"- `{s.name}`: {s.description}" for s in skills.values()]
    return (
        "Available skills (call `load_skill(name)` when a skill applies to your task):\n"
        + "\n".join(lines)
    )


def make_load_skill_tool(workspace: Path | None = None) -> Callable[[str], str]:
    """Build a `load_skill` tool bound to a specific workspace root."""
    bound_root = workspace.resolve() if workspace is not None else None

    def load_skill(name: str) -> str:
        """Load the full instructions of a skill by name.

        Args:
            name: Exact skill name from the Available skills catalog.
        """
        skills = discover_skills(bound_root)
        skill = skills.get(name)
        if skill is None:
            available = ", ".join(sorted(skills)) or "(none)"
            return f"Error: skill '{name}' not found. Available skills: {available}"
        try:
            return skill.path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as e:
            return f"Error reading skill '{name}': {e}"

    return load_skill


def load_skill(name: str) -> str:
    """Load the full instructions of a skill by name.

    Args:
        name: Exact skill name from the Available skills catalog.
    """
    return make_load_skill_tool()(name)
