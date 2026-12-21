"""Markdown worker profile loader and 3-level merged catalog (M8).

Workers are defined as Markdown files with YAML-subset front matter:
- Built-in workers ship under ``src/maverick_harness/agents/builtin/*.md``.
- User workers live under ``~/.maverick/workers/*.md`` (override built-ins).
- Repo/project workers live under ``<repo>/.maverick/workers/*.md`` (override user & built-ins).

Invalid worker files never crash Mel: they produce one warning and are skipped,
preserving any lower-precedence valid worker of the same name.
"""

from __future__ import annotations

import json
import re
from collections.abc import Collection
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from maverick_harness.permissions.evaluators import PermissionMode
from maverick_harness.permissions.policy import VALID_PERMISSION_MODES
from maverick_harness.permissions.risk import BUILTIN_TOOL_RISK

WorkerSource = Literal["builtin", "user", "project"]

KNOWN_BUILTIN_TOOL_NAMES: frozenset[str] = frozenset(BUILTIN_TOOL_RISK.keys())

ALLOWED_WORKER_KEYS: frozenset[str] = frozenset(
    {
        "name",
        "description",
        "tools",
        "model",
        "permission_mode",
        "max_steps",
        "can_delegate",
        "read_only",
    }
)

_MUTATING_TOOL_NAMES: frozenset[str] = frozenset(
    {"write_file", "edit_file", "run_bash"}
)

_WORKER_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")

_CANONICAL_BUILTIN_ORDER: tuple[str, ...] = ("build", "plan", "explore", "reviewer")


class WorkerParseError(ValueError):
    """Raised internally when a single worker Markdown file fails validation."""


@dataclass(frozen=True)
class WorkerLoadWarning:
    """One skipped/invalid worker file warning."""

    path: Path
    source: WorkerSource
    message: str

    def format(self) -> str:
        return f"{self.path} ({self.source}): {self.message}"


@dataclass
class LoadedWorkers:
    """Merged worker catalog (project > user > builtin) with provenance & warnings."""

    workers: dict[str, Any] = field(default_factory=dict)
    warnings: list[WorkerLoadWarning] = field(default_factory=list)
    tool_warnings: list[WorkerLoadWarning] = field(default_factory=list)
    overridden: dict[str, list[WorkerSource]] = field(default_factory=dict)

    def counts_by_source(self) -> dict[WorkerSource, int]:
        counts: dict[WorkerSource, int] = {"builtin": 0, "user": 0, "project": 0}
        for spec in self.workers.values():
            src = getattr(spec, "source", "builtin")
            if src in counts:
                counts[src] += 1
        return counts


def unknown_worker_tools(
    spec: Any,
    *,
    extra_known: Collection[str] = (),
) -> list[str]:
    """Return tool names in ``spec.tools`` that are not recognized built-in (or extra) tools (F61)."""
    tools = getattr(spec, "tools", None)
    if not tools:
        return []
    known = KNOWN_BUILTIN_TOOL_NAMES | set(extra_known)
    return [t for t in tools if t not in known]


def builtin_workers_dir() -> Path:
    """Return the built-in worker directory shipped inside the package."""
    return Path(__file__).resolve().parent / "builtin"


def default_user_workers_dir() -> Path:
    """Return the per-user worker directory (``~/.maverick/workers``)."""
    return Path.home() / ".maverick" / "workers"


def project_workers_dir(workspace_root: Path) -> Path:
    """Return the per-repo worker directory (``<repo>/.maverick/workers``)."""
    return workspace_root.resolve() / ".maverick" / "workers"


# ---------------------------------------------------------------------------
# Zero-dependency YAML-subset front matter parser
# ---------------------------------------------------------------------------


def _strip_inline_comment(raw: str) -> str:
    """Strip an unquoted trailing ``# comment`` from a front matter value."""
    in_single = False
    in_double = False
    escaped = False
    for idx, ch in enumerate(raw):
        if escaped:
            escaped = False
            continue
        if in_double and ch == "\\":
            escaped = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif (
            ch == "#"
            and not in_single
            and not in_double
            and (idx == 0 or raw[idx - 1].isspace())
        ):
            return raw[:idx].rstrip()
    return raw.rstrip()


def _parse_scalar(raw: str) -> Any:
    val = _strip_inline_comment(raw.strip())
    if not val or val.lower() in ("null", "~"):
        return None
    if val.startswith('"') and val.endswith('"') and len(val) >= 2:
        try:
            return json.loads(val)
        except json.JSONDecodeError as exc:
            raise WorkerParseError(
                f"Invalid double-quoted string {val!r}: {exc}"
            ) from exc
    if val.startswith("'") and val.endswith("'") and len(val) >= 2:
        return val[1:-1].replace("''", "'")
    if (val.startswith('"') and not val.endswith('"')) or (
        val.startswith("'") and not val.endswith("'")
    ):
        raise WorkerParseError(f"Unterminated quoted string: {val!r}")
    lower = val.lower()
    if lower == "true":
        return True
    if lower == "false":
        return False
    if re.fullmatch(r"[+-]?[0-9]+", val):
        return int(val)
    return val


def _parse_inline_list(raw: str) -> list[Any]:
    inner = raw.strip()
    if not (inner.startswith("[") and inner.endswith("]")):
        raise WorkerParseError(f"Malformed inline list: {raw!r}")
    body = inner[1:-1].strip()
    if not body:
        return []
    items: list[str] = []
    cur: list[str] = []
    in_single = False
    in_double = False
    escaped = False
    for ch in body:
        if escaped:
            cur.append(ch)
            escaped = False
            continue
        if in_double and ch == "\\":
            cur.append(ch)
            escaped = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
            cur.append(ch)
        elif ch == '"' and not in_single:
            in_double = not in_double
            cur.append(ch)
        elif ch == "," and not in_single and not in_double:
            items.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    if in_single or in_double:
        raise WorkerParseError(f"Unterminated quote inside inline list: {raw!r}")
    tail = "".join(cur).strip()
    if tail:
        items.append(tail)
    elif items:
        # Allow harmless trailing comma like [a, b,]
        pass
    return [_parse_scalar(it) for it in items]


def split_front_matter(text: str) -> tuple[dict[str, Any], str]:
    """Split a Markdown document with ``---`` front matter into ``(meta, body)``."""
    cleaned = text.lstrip("\ufeff")
    lines = cleaned.splitlines()
    if not lines or lines[0].strip() != "---":
        raise WorkerParseError("Missing YAML front matter opening '---' on line 1.")
    end_idx: int | None = None
    for idx in range(1, len(lines)):
        stripped = lines[idx].strip()
        if stripped in ("---", "..."):
            end_idx = idx
            break
    if end_idx is None:
        raise WorkerParseError("Unclosed front matter (missing closing '---').")

    fm_lines = lines[1:end_idx]
    body = "\n".join(lines[end_idx + 1 :]).strip()

    meta: dict[str, Any] = {}
    i = 0
    while i < len(fm_lines):
        raw_line = fm_lines[i]
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            i += 1
            continue
        if raw_line[0].isspace():
            raise WorkerParseError(
                f"Unexpected indentation on front matter line {i + 2}: {raw_line!r}"
            )
        if ":" not in raw_line:
            raise WorkerParseError(
                f"Expected 'key: value' on front matter line {i + 2}: {raw_line!r}"
            )
        key_raw, val_raw = raw_line.split(":", 1)
        key = key_raw.strip()
        if not key:
            raise WorkerParseError(f"Empty key on front matter line {i + 2}.")
        if key in meta:
            raise WorkerParseError(f"Duplicate front matter key '{key}'.")

        val_stripped = _strip_inline_comment(val_raw.strip())
        if not val_stripped:
            # Could be a block list (`- item`) or null
            items: list[Any] = []
            j = i + 1
            saw_list = False
            while j < len(fm_lines):
                sub_raw = fm_lines[j]
                sub_strip = sub_raw.strip()
                if not sub_strip or sub_strip.startswith("#"):
                    j += 1
                    continue
                if sub_strip.startswith("- ") or sub_strip == "-":
                    saw_list = True
                    item_raw = sub_strip[1:].strip()
                    items.append(_parse_scalar(item_raw))
                    j += 1
                    continue
                if sub_raw[0].isspace():
                    raise WorkerParseError(
                        f"Unsupported nested YAML on line {j + 2}: {sub_raw!r}"
                    )
                break
            meta[key] = items if saw_list else None
            i = j
            continue

        if val_stripped.startswith("["):
            meta[key] = _parse_inline_list(val_stripped)
        else:
            meta[key] = _parse_scalar(val_stripped)
        i += 1

    return meta, body


# ---------------------------------------------------------------------------
# Worker file validation & catalog loading
# ---------------------------------------------------------------------------


def parse_worker_markdown(
    text: str,
    *,
    path: Path,
    source: WorkerSource,
) -> Any:
    """Parse and validate a worker Markdown file into an ``AgentSpec``."""
    from maverick_harness.agents.catalog import AgentSpec

    meta, body = split_front_matter(text)

    unknown_keys = sorted(set(meta.keys()) - ALLOWED_WORKER_KEYS)
    if unknown_keys:
        raise WorkerParseError(
            f"Unknown front matter key(s): {', '.join(unknown_keys)} "
            f"(allowed: {', '.join(sorted(ALLOWED_WORKER_KEYS))})."
        )

    stem = path.stem
    if not _WORKER_NAME_RE.match(stem):
        raise WorkerParseError(
            f"Invalid worker filename '{path.name}' (stem must match [A-Za-z0-9][A-Za-z0-9_-]*)."
        )

    raw_name = meta.get("name")
    if raw_name is None:
        name = stem
    else:
        if not isinstance(raw_name, str) or not raw_name.strip():
            raise WorkerParseError("'name' must be a non-empty string.")
        name = raw_name.strip()
        if name != stem:
            raise WorkerParseError(
                f"Worker name '{name}' does not match filename '{stem}'."
            )

    raw_desc = meta.get("description")
    if raw_desc is None:
        description = ""
    elif isinstance(raw_desc, str):
        description = raw_desc.strip()
    else:
        raise WorkerParseError("'description' must be a string.")

    raw_tools = meta.get("tools")
    tools: tuple[str, ...] | None
    if raw_tools is None:
        tools = None
    elif isinstance(raw_tools, list):
        deduped: list[str] = []
        for item in raw_tools:
            if not isinstance(item, str) or not item.strip():
                raise WorkerParseError(
                    "'tools' must be a list of non-empty tool name strings."
                )
            t = item.strip()
            if t not in deduped:
                deduped.append(t)
        tools = tuple(deduped)
    else:
        raise WorkerParseError("'tools' must be a list of tool name strings.")

    raw_model = meta.get("model")
    model_override: str | None
    model_candidates: tuple[str, ...]
    if raw_model is None:
        model_override = None
        model_candidates = ()
    elif isinstance(raw_model, str) and raw_model.strip():
        model_override = raw_model.strip()
        model_candidates = (model_override,)
    elif isinstance(raw_model, list):
        deduped_models: list[str] = []
        for item in raw_model:
            if not isinstance(item, str) or not item.strip():
                raise WorkerParseError(
                    "'model' list must contain non-empty 'provider:model' strings."
                )
            m_str = item.strip()
            if m_str not in deduped_models:
                deduped_models.append(m_str)
        if not deduped_models:
            raise WorkerParseError("'model' must be a non-empty string, list, or null.")
        model_override = deduped_models[0]
        model_candidates = tuple(deduped_models)
    else:
        raise WorkerParseError("'model' must be a non-empty string, list, or null.")

    raw_mode = meta.get("permission_mode")
    permission_mode: PermissionMode | None
    if raw_mode is None:
        permission_mode = None
    elif isinstance(raw_mode, str) and raw_mode.strip() in VALID_PERMISSION_MODES:
        permission_mode = raw_mode.strip()  # type: ignore[assignment]
    else:
        valid = ", ".join(sorted(VALID_PERMISSION_MODES))
        raise WorkerParseError(
            f"Invalid permission_mode {raw_mode!r}. Expected one of: {valid}."
        )

    raw_max_steps = meta.get("max_steps")
    if raw_max_steps is None:
        max_steps = 15
    elif isinstance(raw_max_steps, int) and not isinstance(raw_max_steps, bool):
        if raw_max_steps < 1:
            raise WorkerParseError(f"'max_steps' must be >= 1, got {raw_max_steps}.")
        max_steps = raw_max_steps
    else:
        raise WorkerParseError("'max_steps' must be a positive integer.")

    raw_delegate = meta.get("can_delegate")
    if raw_delegate is None:
        can_delegate = False
    elif isinstance(raw_delegate, bool):
        can_delegate = raw_delegate
    else:
        raise WorkerParseError("'can_delegate' must be a boolean.")

    raw_ro = meta.get("read_only")
    if raw_ro is None:
        if tools is not None:
            read_only = not any(t in _MUTATING_TOOL_NAMES for t in tools)
        else:
            read_only = True
    elif isinstance(raw_ro, bool):
        read_only = raw_ro
    else:
        raise WorkerParseError("'read_only' must be a boolean.")

    if not body:
        raise WorkerParseError("Worker file has an empty system prompt body.")

    return AgentSpec(
        name=name,
        description=description,
        role_instructions=body,
        read_only=read_only,
        max_steps=max_steps,
        can_delegate=can_delegate,
        model_override=model_override,
        model_candidates=model_candidates,
        tools=tools,
        permission_mode=permission_mode,
        source=source,
        source_path=str(path),
    )


def load_worker_file(path: Path, *, source: WorkerSource) -> Any:
    """Read and parse a single Markdown worker file."""
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise WorkerParseError(f"Could not read file: {exc}") from exc
    return parse_worker_markdown(text, path=path, source=source)


def _iter_worker_files(directory: Path, *, canonical_first: bool = False) -> list[Path]:
    if not directory.is_dir():
        return []
    md_files = sorted(
        (p for p in directory.iterdir() if p.is_file() and p.suffix == ".md"),
        key=lambda p: p.name,
    )
    if not canonical_first:
        return md_files
    by_stem = {p.stem: p for p in md_files}
    ordered: list[Path] = []
    seen: set[Path] = set()
    for name in _CANONICAL_BUILTIN_ORDER:
        p = by_stem.get(name)
        if p is not None:
            ordered.append(p)
            seen.add(p)
    for p in md_files:
        if p not in seen:
            ordered.append(p)
    return ordered


def load_builtin_workers(*, builtin_dir: Path | None = None) -> dict[str, Any]:
    """Load the shipped built-in Markdown workers in canonical order."""
    directory = builtin_dir if builtin_dir is not None else builtin_workers_dir()
    out: dict[str, Any] = {}
    for path in _iter_worker_files(directory, canonical_first=True):
        spec = load_worker_file(path, source="builtin")
        out[spec.name] = spec
    return out


def load_worker_catalog(
    workspace_root: Path | None = None,
    *,
    user_workers_dir: Path | None = None,
    builtin_dir: Path | None = None,
) -> LoadedWorkers:
    """Load and merge workers with 3-level precedence: project > user > builtin."""
    result = LoadedWorkers()

    layers: list[tuple[WorkerSource, Path, bool]] = [
        (
            "builtin",
            builtin_dir if builtin_dir is not None else builtin_workers_dir(),
            True,
        ),
        (
            "user",
            user_workers_dir
            if user_workers_dir is not None
            else default_user_workers_dir(),
            False,
        ),
    ]
    if workspace_root is not None:
        layers.append(("project", project_workers_dir(workspace_root), False))

    for source, directory, canonical_first in layers:
        for path in _iter_worker_files(directory, canonical_first=canonical_first):
            try:
                spec = load_worker_file(path, source=source)
            except WorkerParseError as exc:
                result.warnings.append(
                    WorkerLoadWarning(path=path, source=source, message=str(exc))
                )
                continue
            if spec.name in result.workers:
                prev_src = getattr(result.workers[spec.name], "source", "builtin")
                if prev_src in ("builtin", "user", "project"):
                    result.overridden.setdefault(spec.name, []).append(prev_src)
            result.workers[spec.name] = spec

    # F61: warn about unknown tool names on active workers without skipping them.
    for spec in result.workers.values():
        unknown = unknown_worker_tools(spec)
        if unknown:
            src_raw = getattr(spec, "source", "builtin")
            src: WorkerSource = (
                src_raw if src_raw in ("builtin", "user", "project") else "builtin"
            )
            src_path = Path(getattr(spec, "source_path", None) or spec.name)
            result.tool_warnings.append(
                WorkerLoadWarning(
                    path=src_path,
                    source=src,
                    message=(
                        f"Worker '{spec.name}' lists unknown tool name(s): "
                        f"{', '.join(unknown)} (not built-in tools; typos will be ignored "
                        "unless provided by an MCP server)."
                    ),
                )
            )

    return result
