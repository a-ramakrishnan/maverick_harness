from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

from pydantic_ai import Agent

from maverick_harness.agent.factory import create_model
from maverick_harness.context.compaction import HistorySummarizer

SUMMARIZER_INSTRUCTIONS = (
    "You condense coding-agent tool history into concise bullet points.\n"
    "Rules:\n"
    "- Keep file paths, symbol names, key findings, errors, and any recall_output('...') IDs.\n"
    "- Omit repetitive read-only chatter and verbose logs.\n"
    "- Output plain markdown bullet points only (no headings, no !PIN lines).\n"
    "- Stay under 4,000 characters."
)


def make_llm_summarizer(
    model_spec: str,
    *,
    timeout_seconds: float = 15.0,
    on_usage: Callable[[int, int, int, int], None] | None = None,
) -> HistorySummarizer:
    """Create a HistorySummarizer backed by a cheap/fast Pydantic AI model.

    Runs safely even when called from inside an active asyncio event loop by
    executing `run_sync` on a dedicated worker thread with a hard timeout.
    Note: on timeout, control returns immediately with `None` (triggering
    deterministic fallback), while the underlying provider HTTP call may still
    finish in the background.
    """
    model = create_model(model_spec)
    summarizer_agent = Agent(model=model, instructions=SUMMARIZER_INSTRUCTIONS)

    def _summarize(step_lines: list[str], existing_history: str) -> str | None:
        _summarize.last_usage = (0, 0, 0, 0)  # type: ignore[attr-defined]
        parts: list[str] = []
        if existing_history.strip():
            parts.append(f"Previous summary:\n{existing_history.strip()}")
        parts.append("New steps to incorporate:\n" + "\n".join(step_lines))
        prompt = "\n\n".join(parts)

        def _invoke() -> tuple[str, tuple[int, int, int, int]]:
            res = summarizer_agent.run_sync(prompt)
            usage = res.usage
            return (
                str(res.output).strip(),
                (
                    usage.input_tokens or 0,
                    usage.output_tokens or 0,
                    usage.cache_read_tokens or 0,
                    usage.requests or 0,
                ),
            )

        pool = ThreadPoolExecutor(max_workers=1)
        try:
            future = pool.submit(_invoke)
            text, usage_tuple = future.result(timeout=timeout_seconds)
            _summarize.last_usage = usage_tuple  # type: ignore[attr-defined]
            if on_usage is not None:
                on_usage(*usage_tuple)
            return text or None
        except Exception:  # noqa: BLE001
            return None
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

    _summarize.last_usage = (0, 0, 0, 0)  # type: ignore[attr-defined]
    _summarize.model_spec = model_spec  # type: ignore[attr-defined]
    return _summarize
