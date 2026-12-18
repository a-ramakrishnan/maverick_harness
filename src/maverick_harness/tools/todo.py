"""Session todo list model, validation, tool, compaction helpers, and eval metrics (M6)."""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from difflib import SequenceMatcher
from typing import Any, Literal, TypedDict

from pydantic import BaseModel, Field

MAX_TODO_ITEMS: int = 30
MAX_TODO_TEXT_CHARS: int = 200
TODO_RENAME_MIN_SIMILARITY: float = 0.6
TodoStatus = Literal["pending", "in_progress", "completed"]


def _is_similar_todo_rename(old_text: str, new_text: str) -> bool:
    """Return True when two same-slot todo texts look like a wording fix rather than a new task."""
    a = " ".join(old_text.lower().split())
    b = " ".join(new_text.lower().split())
    if not a or not b:
        return False
    return (
        SequenceMatcher(None, a, b, autojunk=False).ratio()
        >= TODO_RENAME_MIN_SIMILARITY
    )


VALID_TODO_STATUSES: tuple[TodoStatus, ...] = ("pending", "in_progress", "completed")

TODO_SECTION_HEADER: str = "## Todo list"
TODO_CLEARED_NOTE: str = (
    "[Mel note: the user cleared the todo list; "
    "start fresh with todo_write if you still need a plan.]"
)
TODO_CARRYOVER_HEADER: str = (
    "[Mel note: active session todo list carried over from previous agent]"
)


def format_todo_carryover_note(items: Sequence[TodoItem]) -> str:
    """Format a one-time carry-over note when switching agents with an active todo list."""
    return f"{TODO_CARRYOVER_HEADER}\n" + "\n".join(render_todo_summary_lines(items))


_STATUS_GLYPH: dict[TodoStatus, str] = {
    "pending": "[ ]",
    "in_progress": "[~]",
    "completed": "[x]",
}
_GLYPH_TO_STATUS: dict[str, TodoStatus] = {
    "[ ]": "pending",
    "[~]": "in_progress",
    "[x]": "completed",
}
_SUMMARY_TODO_LINE_RE = re.compile(r"^-\s*(\[[ ~x]\])\s+(.+)$")


class TodoItemInput(TypedDict):
    """Schema exposed to LLMs for each entry passed to ``todo_write``."""

    text: str
    status: str


class TodoItem(BaseModel):
    """One item in the agent's session todo list."""

    text: str
    status: TodoStatus = "pending"


class TodoTimelineEntry(BaseModel):
    """Lifecycle record for one todo item across a turn or eval run."""

    text: str
    status: TodoStatus
    created_step: int = 0
    started_step: int | None = None
    completed_step: int | None = None
    dropped: bool = False


class TodoMetrics(BaseModel):
    """Structured todo tracking metrics computed from TodoUpdated events."""

    todos_created: int = 0
    todos_completed: int = 0
    todos_open_at_end: int = 0
    todo_dropped: int = 0
    todo_rewrites: int = 0
    completed_but_verify_failed: bool = False
    final_todos: list[TodoItem] = Field(default_factory=list)
    todo_timeline: list[TodoTimelineEntry] = Field(default_factory=list)


def validate_todo_items(raw_items: Any) -> list[TodoItem]:
    """Validate and normalize a full replacement todo list.

    Enforces M6 limits:
    - max 30 items
    - non-empty text, max 200 characters each (newlines collapsed to spaces)
    - status in {'pending', 'in_progress', 'completed'}
    - at most 1 item with status 'in_progress'
    An empty list is valid and clears the todo list.
    """
    if not isinstance(raw_items, (list, tuple)):
        raise TypeError(
            "Error: 'items' must be a list of {text, status} objects "
            "(pass an empty list [] to clear)."
        )
    if len(raw_items) > MAX_TODO_ITEMS:
        raise ValueError(
            f"Error: todo list has {len(raw_items)} items; maximum is {MAX_TODO_ITEMS}."
        )

    validated: list[TodoItem] = []
    in_progress_count = 0
    for idx, entry in enumerate(raw_items, start=1):
        if isinstance(entry, TodoItem):
            raw_text: Any = entry.text
            raw_status: Any = entry.status
        elif isinstance(entry, Mapping):
            raw_text = entry.get("text")
            raw_status = entry.get("status", "pending")
        else:
            raise TypeError(
                f"Error: todo item #{idx} must be an object with 'text' and 'status'."
            )

        if not isinstance(raw_text, str):
            raise TypeError(f"Error: todo item #{idx} 'text' must be a string.")
        clean_text = " ".join(raw_text.split())
        if not clean_text:
            raise ValueError(f"Error: todo item #{idx} 'text' must not be empty.")
        if len(clean_text) > MAX_TODO_TEXT_CHARS:
            raise ValueError(
                f"Error: todo item #{idx} exceeds {MAX_TODO_TEXT_CHARS} characters "
                f"(got {len(clean_text)})."
            )

        if not isinstance(raw_status, str) or raw_status not in VALID_TODO_STATUSES:
            raise ValueError(
                f"Error: todo item #{idx} has invalid status {raw_status!r}; "
                f"expected one of: {', '.join(VALID_TODO_STATUSES)}."
            )
        status: TodoStatus = raw_status  # type: ignore[assignment]
        if status == "in_progress":
            in_progress_count += 1
        validated.append(TodoItem(text=clean_text, status=status))

    if in_progress_count > 1:
        raise ValueError(
            f"Error: at most 1 todo item may be 'in_progress' at a time "
            f"(got {in_progress_count})."
        )
    return validated


def format_todo_list(items: Sequence[TodoItem]) -> str:
    """Format the todo list as concise plain text for tool return and TUI output."""
    if not items:
        return "Todo list is empty."
    done = sum(1 for item in items if item.status == "completed")
    lines = [f"Todo list ({done}/{len(items)} completed):"]
    for idx, item in enumerate(items, start=1):
        glyph = _STATUS_GLYPH[item.status]
        suffix = " (in_progress)" if item.status == "in_progress" else ""
        lines.append(f"{idx}. {glyph} {item.text}{suffix}")
    return "\n".join(lines)


def render_todo_summary_lines(items: Sequence[TodoItem]) -> list[str]:
    """Render todo items in canonical lossless markdown checklist lines for compaction."""
    return [f"- {_STATUS_GLYPH[item.status]} {item.text}" for item in items]


def parse_todo_summary_lines(text: str) -> list[TodoItem]:
    """Parse canonical checklist lines from a compaction summary's Todo list section."""
    items: list[TodoItem] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        match = _SUMMARY_TODO_LINE_RE.match(line)
        if not match:
            continue
        glyph, body = match.group(1), match.group(2).strip()
        status = _GLYPH_TO_STATUS.get(glyph)
        if status is None or not body:
            continue
        items.append(TodoItem(text=body, status=status))
    return items


def make_todo_write_tool() -> Callable[[list[TodoItemInput]], str]:
    """Create the stateless ``todo_write(items)`` tool (state lives in message history)."""

    def todo_write(items: list[TodoItemInput]) -> str:
        """Replace the session todo list with the provided items.

        Use this for multi-step tasks (3+ steps) and update it as you make progress.
        Each call replaces the whole list. Pass an empty list [] to clear the list.

        Limits:
        - Maximum 30 items, each at most 200 characters.
        - Valid statuses: "pending", "in_progress", "completed".
        - At most 1 item may be "in_progress" at a time.

        Args:
            items: Full ordered list of todo objects with "text" and "status".
        """
        try:
            validated = validate_todo_items(items)
        except (ValueError, TypeError) as e:
            return str(e)
        return format_todo_list(validated)

    return todo_write


def compute_todo_metrics(
    todo_events: Sequence[Mapping[str, Any]],
    *,
    final_verify_status: str = "",
) -> TodoMetrics:
    """Compute M6 eval/trace metrics and per-item lifecycle timeline from TodoUpdated dicts."""
    if not todo_events:
        return TodoMetrics()

    entries_by_key: dict[str, TodoTimelineEntry] = {}
    ordered_keys: list[str] = []
    ever_completed: set[str] = set()
    prev_model_items: list[TodoItem] | None = None
    todo_dropped = 0
    todo_rewrites = 0
    final_todos: list[TodoItem] = []
    last_verify_status = ""

    for ev in todo_events:
        raw_items = ev.get("items") or []
        parsed_items: list[TodoItem] = []
        for entry in raw_items:
            if isinstance(entry, TodoItem):
                parsed_items.append(entry)
            elif isinstance(entry, Mapping):
                txt = str(entry.get("text", "")).strip()
                st = str(entry.get("status", "pending"))
                if txt and st in VALID_TODO_STATUSES:
                    parsed_items.append(TodoItem(text=txt, status=st))  # type: ignore[arg-type]

        source = str(ev.get("source", "model") or "model")
        step = int(ev.get("step", 0) or 0)
        ev_verify = str(ev.get("verify_status", "") or "")
        if ev_verify:
            last_verify_status = ev_verify

        cur_texts: set[str] = {it.text for it in parsed_items}

        if source == "model":
            if prev_model_items is not None:
                prev_texts = {it.text for it in prev_model_items}
                # Detect in-place renames: an open item disappears and a brand-new item
                # appears at the same index (e.g. fixing a typo "Run tets" -> "Run tests").
                renames: dict[str, str] = {}
                for idx in range(min(len(prev_model_items), len(parsed_items))):
                    old_it = prev_model_items[idx]
                    new_it = parsed_items[idx]
                    if (
                        old_it.status != "completed"
                        and old_it.text not in cur_texts
                        and new_it.text not in prev_texts
                        and new_it.text not in entries_by_key
                        and new_it.text not in renames.values()
                        and _is_similar_todo_rename(old_it.text, new_it.text)
                    ):
                        renames[old_it.text] = new_it.text

                for old_text, new_text in renames.items():
                    if old_text in entries_by_key:
                        renamed_entry = entries_by_key.pop(old_text)
                        renamed_entry.text = new_text
                        entries_by_key[new_text] = renamed_entry
                        try:
                            pos = ordered_keys.index(old_text)
                            ordered_keys[pos] = new_text
                        except ValueError:
                            ordered_keys.append(new_text)
                        if old_text in ever_completed:
                            ever_completed.discard(old_text)
                            ever_completed.add(new_text)

                # Items removed while still pending or in_progress (and not renamed) count as dropped
                for old_it in prev_model_items:
                    if (
                        old_it.text not in cur_texts
                        and old_it.text not in renames
                        and old_it.status != "completed"
                    ):
                        todo_dropped += 1
                        if old_it.text in entries_by_key:
                            entries_by_key[old_it.text].dropped = True

                # Plan rewrite: item set changed beyond pure in-place renames
                normalized_prev = {
                    renames.get(it.text, it.text) for it in prev_model_items
                }
                if prev_model_items and cur_texts != normalized_prev:
                    todo_rewrites += 1
            prev_model_items = list(parsed_items)
        else:
            # User clear resets the baseline without penalizing the model
            prev_model_items = list(parsed_items)

        for it in parsed_items:
            existing = entries_by_key.get(it.text)
            if existing is None:
                existing = TodoTimelineEntry(
                    text=it.text,
                    status=it.status,
                    created_step=step,
                    started_step=step if it.status == "in_progress" else None,
                    completed_step=step if it.status == "completed" else None,
                )
                entries_by_key[it.text] = existing
                ordered_keys.append(it.text)
            else:
                existing.status = it.status
                existing.dropped = False
                if it.status == "in_progress" and existing.started_step is None:
                    existing.started_step = step
                if it.status == "completed" and existing.completed_step is None:
                    existing.completed_step = step
            if it.status == "completed":
                ever_completed.add(it.text)

        final_todos = parsed_items

    todos_open_at_end = sum(1 for it in final_todos if it.status != "completed")
    effective_verify = (final_verify_status or last_verify_status).strip().lower()
    completed_but_verify_failed = (
        len(final_todos) > 0
        and todos_open_at_end == 0
        and effective_verify in {"failed", "verify_failed", "timeout"}
    )

    return TodoMetrics(
        todos_created=len(ordered_keys),
        todos_completed=len(ever_completed),
        todos_open_at_end=todos_open_at_end,
        todo_dropped=todo_dropped,
        todo_rewrites=todo_rewrites,
        completed_but_verify_failed=completed_but_verify_failed,
        final_todos=final_todos,
        todo_timeline=[entries_by_key[k] for k in ordered_keys],
    )
