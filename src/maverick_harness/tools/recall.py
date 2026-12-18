from collections.abc import Callable

from maverick_harness.context.output_store import OutputStore


def make_recall_tool(store: OutputStore) -> Callable[..., str]:
    """Create a read-only `recall_output` tool backed by a per-session OutputStore."""

    def recall_output(
        call_id: str,
        start_line: int = 1,
        end_line: int = 200,
    ) -> str:
        """Retrieve a slice of a previously shortened tool output by its call_id.

        Args:
            call_id: The tool call id shown in the shortened output note.
            start_line: 1-based starting line number (inclusive).
            end_line: 1-based ending line number (inclusive).
        """
        result = store.get_lines(call_id, start_line=start_line, end_line=end_line)
        if result is None:
            return (
                f"Output for {call_id} is no longer available "
                "(it may have been pruned or deleted)."
            )
        return result

    return recall_output
