"""In-memory per-session store for full shortened tool outputs (standard library only)."""

from collections import OrderedDict

DEFAULT_MAX_STORE_BYTES = 20 * 1024 * 1024  # 20 MB
MAX_RECALL_CHARS = 12_000


class OutputStore:
    """Stores full tool outputs keyed by tool_call_id so shortened results can be recalled."""

    def __init__(self, *, max_bytes: int = DEFAULT_MAX_STORE_BYTES) -> None:
        self._max_bytes = max(0, max_bytes)
        self._entries: OrderedDict[str, tuple[str, int, int]] = OrderedDict()
        self._total_bytes = 0

    @property
    def total_bytes(self) -> int:
        return self._total_bytes

    def __len__(self) -> int:
        return len(self._entries)

    def __contains__(self, call_id: str) -> bool:
        return call_id in self._entries

    def line_count(self, call_id: str) -> int | None:
        """Return the original total line count for a stored call_id, or None."""
        entry = self._entries.get(call_id)
        return entry[2] if entry is not None else None

    def put(self, call_id: str, text: str) -> None:
        """Store full text for call_id; keeps the first full text if already stored."""
        if not call_id or call_id in self._entries:
            return
        size = len(text.encode("utf-8"))
        if self._max_bytes > 0 and size > self._max_bytes:
            return
        total_lines = len(text.splitlines())
        self._entries[call_id] = (text, size, total_lines)
        self._total_bytes += size
        while self._max_bytes > 0 and self._total_bytes > self._max_bytes:
            _, (_, evicted_size, _) = self._entries.popitem(last=False)
            self._total_bytes -= evicted_size

    def get_lines(
        self,
        call_id: str,
        start_line: int = 1,
        end_line: int = 200,
    ) -> str | None:
        """Return 1-based numbered lines [start_line..end_line] within 12,000 chars, or None.

        Adds whole lines until the budget runs out so headers always match the exact
        lines shown, and appends a continuation note when truncated.
        """
        entry = self._entries.get(call_id)
        if entry is None:
            return None
        text, _, total = entry
        if total == 0:
            return f"[{call_id} — output is empty (0 lines)]"
        if start_line > total:
            return f"[{call_id} — output has only {total:,} lines]"

        lines = text.splitlines()
        start_idx = max(0, start_line - 1)
        end_idx = min(total, max(start_idx + 1, end_line))

        # Reserve headroom for header + optional truncation trailer
        reserved = 160
        budget = max(200, MAX_RECALL_CHARS - reserved)
        shown: list[str] = []
        used = 0
        for i in range(start_idx, end_idx):
            formatted = f"{i + 1:>4} | {lines[i]}"
            cost = len(formatted) + (1 if shown else 0)
            if shown and used + cost > budget:
                break
            if not shown and len(formatted) > budget:
                formatted = formatted[: budget - 20] + " ... [line cut]"
                shown.append(formatted)
                break
            shown.append(formatted)
            used += cost

        actual_end = start_idx + len(shown)
        header = f"[{call_id} — lines {start_idx + 1}..{actual_end} of {total}]\n"
        body = "\n".join(shown)
        if actual_end < end_idx:
            return (
                f"{header}{body}\n"
                f"... [truncated; continue from line {actual_end + 1}] ..."
            )
        return f"{header}{body}"

    def clear(self) -> None:
        """Remove all stored outputs."""
        self._entries.clear()
        self._total_bytes = 0
