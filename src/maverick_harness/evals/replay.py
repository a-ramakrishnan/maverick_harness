import argparse
import difflib
import json
import statistics
from collections import Counter
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field
from pydantic_ai import Tool
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from maverick_harness.agent.loop import CodingAgent
from maverick_harness.evals.runner import EvalCase
from maverick_harness.harness.events import HarnessEvent
from maverick_harness.harness.runner import HarnessRunner
from maverick_harness.sandbox.local import LocalSandbox
from maverick_harness.tools.todo import (
    TodoItem,
    TodoTimelineEntry,
    compute_todo_metrics,
)

MUTATING_TOOLS: frozenset[str] = frozenset({"run_bash", "write_file", "edit_file"})


_UNREACHABLE_ERROR_MARKERS: tuple[str, ...] = (
    "connection refused",
    "connection error",
    "connecterror",
    "connection reset",
    "apiconnectionerror",
    "connecttimeout",
    "timed out connecting",
    "failed to establish a new connection",
    "network is unreachable",
    "cannot connect to host",
    "nodename nor servname",
    "name or service not known",
    "temporary failure in name resolution",
    "not allowed for http",
    "not allowed by policy",
    "requires more system memory",
    "not enough memory",
    "out of memory",
    "unable to load",
    "failed to load model",
    "error loading model",
    "llama runner process has terminated",
    "model not found",
)


def is_model_unreachable_error(message: str) -> bool:
    """Return True when a RunError indicates the model could not be reached or loaded."""
    lower = message.lower()
    if any(marker in lower for marker in _UNREACHABLE_ERROR_MARKERS):
        return True
    if "model requires" in lower and "available" in lower:
        return True
    if (
        "requires" in lower
        and ("gib" in lower or "mib" in lower)
        and "available" in lower
    ):
        return True
    if "model '" in lower and "' not found" in lower:
        return True
    if 'model "' in lower and '" not found' in lower:
        return True
    return "port " in lower and "not allowed" in lower


def classify_error_message(message: str) -> str:
    """Single source of truth for classifying RunError messages across replay & Harbor."""
    lower = message.lower()
    if "cyber_policy" in lower or "cybersecurity risk" in lower:
        return "policy_refusal"
    if "max step limit" in lower:
        return "max_steps_exceeded"
    if "doom-loop" in lower:
        return "doom_loop"
    if is_model_unreachable_error(message):
        return "model_unreachable"
    return "runtime_error"


def _extract_http_status_code(message: str) -> int | None:
    """Best-effort extraction of an HTTP status code (401/403/429/5xx) from error text."""
    import re

    for pat in (
        r"\bstatus[_\s-]*code\s*[:=]\s*(\d{3})\b",
        r"\bhttp(?:/\d+(?:\.\d+)?)?\s*(?:error|status)?\s*[:=]?\s*(\d{3})\b",
        r"\berror\s+code\s*[:=]\s*(\d{3})\b",
        r"\bstatus\s*[:=]\s*(401|403|429|500|502|503|504|529)\b",
        r"^\s*(401|403|429|500|502|503|504|529)\b",
        r"\b(?:returned|response|error|failed\s+with)\s*[:=(]?\s*(401|403|429|500|502|503|504|529)\b",
    ):
        m = re.search(pat, message, flags=re.IGNORECASE)
        if m:
            code = int(m.group(1))
            if 400 <= code <= 599:
                return code
    return None


def classify_provider_error(
    message: str,
    *,
    status_code: int | None = None,
) -> tuple[str, int | None]:
    """Classify a provider/model error for M9 health tracking, reusing ``classify_error_message``.

    Returns ``(kind, http_status_or_none)`` where ``kind`` is one of:
    - ``"auth_error"`` (HTTP 401/403 or invalid API key -> drop provider for session)
    - ``"rate_limit"`` (HTTP 429 / rate limit -> pause provider ~30s)
    - ``"server_error"`` (HTTP 5xx / overloaded -> pause provider ~30s)
    - otherwise the base kind from :func:`classify_error_message`.
    """
    base = classify_error_message(message)
    if base in {
        "policy_refusal",
        "max_steps_exceeded",
        "doom_loop",
        "model_unreachable",
    }:
        return base, status_code

    lower = message.lower()
    code = (
        status_code if status_code is not None else _extract_http_status_code(message)
    )

    if code in {401, 403} or any(
        marker in lower
        for marker in (
            "authenticationerror",
            "authentication_error",
            "invalid x-api-key",
            "invalid api key",
            "incorrect api key",
            "permissiondeniederror",
            "unauthorized",
        )
    ):
        return "auth_error", code if code in {401, 403} else 401

    if code == 429 or any(
        marker in lower
        for marker in (
            "ratelimiterror",
            "rate_limit_error",
            "rate limit",
            "too many requests",
        )
    ):
        return "rate_limit", 429

    if (code is not None and 500 <= code <= 599) or any(
        marker in lower
        for marker in (
            "internalservererror",
            "internal server error",
            "service unavailable",
            "bad gateway",
            "gateway timeout",
            "overloaded_error",
            "overloaded",
        )
    ):
        return "server_error", code if (
            code is not None and 500 <= code <= 599
        ) else 500

    return base, code


class TraceAnalysis(BaseModel):
    """Structured diagnostic summary extracted from a JSONL trace file."""

    prompt: str = ""
    agent_name: str = ""
    total_events: int
    tool_calls: int
    tool_counts: dict[str, int] = Field(default_factory=dict)
    compactions: int = 0
    subagent_compactions: int = 0
    repeated_calls: int = 0
    verify_runs: int = 0
    verify_fixes: int = 0
    verify_status: str = ""
    verify_command: str = ""
    todos_created: int = 0
    todos_completed: int = 0
    todos_open_at_end: int = 0
    todo_dropped: int = 0
    todo_rewrites: int = 0
    completed_but_verify_failed: bool = False
    final_todos: list[TodoItem] = Field(default_factory=list)
    todo_timeline: list[TodoTimelineEntry] = Field(default_factory=list)
    recall_calls: int = 0
    recall_misses: int = 0
    outputs_bytes: int = 0
    compaction_stages: dict[str, int] = Field(default_factory=dict)
    compaction_summaries: list[str] = Field(default_factory=list)
    requests_between_compactions: list[int] = Field(default_factory=list)
    estimate_accuracy_min: float | None = None
    estimate_accuracy_median: float | None = None
    estimate_accuracy_max: float | None = None
    errors: list[str] = Field(default_factory=list)
    failure_kind: str = "ok"
    final_reply: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_read_ratio: float = 0.0
    requests: int = 0


def load_trace(path: Path) -> list[dict[str, Any]]:
    """Load all JSONL event records from a trace file."""
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _map_run_error_kind(kind: str) -> str | None:
    """Map RunError.kind (M4+) to TraceAnalysis.failure_kind, or None to fall back to text."""
    k = kind.strip().lower()
    if not k:
        return None
    mapping = {
        "doom_loop": "doom_loop",
        "max_steps": "max_steps_exceeded",
        "max_steps_exceeded": "max_steps_exceeded",
        "refusal": "policy_refusal",
        "policy_refusal": "policy_refusal",
        "max_tokens": "max_tokens",
        "model_unreachable": "model_unreachable",
        "runtime_error": "runtime_error",
    }
    return mapping.get(k)


def analyze_trace(events: list[dict[str, Any]]) -> TraceAnalysis:
    """Summarize prompt, tool usage, compactions, tokens, and failure kind for a trace."""
    prompt = ""
    agent_name = ""
    tool_counts: Counter[str] = Counter()
    compaction_stages: Counter[str] = Counter()
    errors: list[str] = []
    error_kinds: list[str] = []
    compactions = 0
    subagent_compactions = 0
    repeated_calls = 0
    verify_runs = 0
    verify_fixes = 0
    verify_status = ""
    verify_command = ""
    turn_verify_failed = False
    todo_events: list[dict[str, Any]] = []
    recall_calls = 0
    recall_misses = 0
    seen_output_paths: set[str] = set()
    outputs_bytes = 0
    compaction_request_points: list[int] = []
    compaction_summaries: list[str] = []
    estimate_ratios: list[float] = []
    final_reply = ""
    total_in = total_out = total_cache = total_reqs = 0
    turn_in = turn_out = turn_cache = turn_reqs = 0

    for ev in events:
        et = ev.get("event_type")
        if et == "TurnStarted":
            total_in += turn_in
            total_out += turn_out
            total_cache += turn_cache
            total_reqs += turn_reqs
            turn_in = turn_out = turn_cache = turn_reqs = 0
            turn_verify_failed = False
            if not prompt:
                prompt = str(ev.get("prompt", ""))
                agent_name = str(ev.get("agent_name", ""))
        elif et == "ToolCallStarted":
            tname = str(ev.get("tool_name", "unknown"))
            tool_counts[tname] += 1
            if tname == "recall_output":
                recall_calls += 1
        elif et == "RepeatedCall":
            repeated_calls += 1
        elif et == "TodoUpdated":
            todo_events.append(ev)
        elif et == "VerifyStarted":
            cmd_val = ev.get("command")
            if isinstance(cmd_val, str) and cmd_val.strip():
                verify_command = cmd_val.strip()
        elif et == "VerifyFinished":
            cmd_val = ev.get("command")
            if isinstance(cmd_val, str) and cmd_val.strip():
                verify_command = cmd_val.strip()
            st = str(ev.get("status", "") or "")
            if st in {"passed", "failed", "timeout", "error"}:
                verify_runs += 1
            if st == "failed":
                turn_verify_failed = True
            elif st == "passed" and turn_verify_failed:
                verify_fixes += 1
                turn_verify_failed = False
            if st:
                verify_status = st
        elif et == "ContextCompacted":
            ev_agent = str(ev.get("agent_name", "") or "")
            is_subagent = bool(ev_agent and agent_name and ev_agent != agent_name)
            if is_subagent:
                subagent_compactions += 1
            else:
                compactions += 1
                compaction_request_points.append(total_reqs + turn_reqs)
                summary_txt = ev.get("summary_text")
                if isinstance(summary_txt, str) and summary_txt:
                    compaction_summaries.append(summary_txt)
                if ev.get("decision_source") == "real":
                    dec = int(ev.get("decision_tokens", 0) or 0)
                    est = int(ev.get("estimated_tokens", 0) or 0)
                    if dec > 0 and est > 0:
                        estimate_ratios.append(round(dec / est, 4))
                for stage_entry in ev.get("stages") or []:
                    if isinstance(stage_entry, dict) and stage_entry.get("stage"):
                        compaction_stages[str(stage_entry["stage"])] += 1
        elif et in {"ToolCallFinished", "RunError", "AssistantReply"}:
            turn_in = max(turn_in, int(ev.get("input_tokens", 0) or 0))
            turn_out = max(turn_out, int(ev.get("output_tokens", 0) or 0))
            turn_cache = max(turn_cache, int(ev.get("cache_read_tokens", 0) or 0))
            turn_reqs = max(turn_reqs, int(ev.get("requests", 0) or 0))
            if et == "ToolCallFinished":
                if str(ev.get("tool_name", "")) == "recall_output":
                    prev_lower = str(ev.get("output_preview", "")).lower()
                    if (
                        "is no longer available" in prev_lower
                        or "output has only" in prev_lower
                    ):
                        recall_misses += 1
                ref = ev.get("output_ref")
                if isinstance(ref, dict):
                    rpath = str(ref.get("path", "") or "")
                    rsize = int(ref.get("size_bytes", 0) or 0)
                    if rpath and rpath not in seen_output_paths:
                        seen_output_paths.add(rpath)
                        outputs_bytes += max(0, rsize)
            elif et == "RunError":
                errors.append(str(ev.get("message", "")))
                error_kinds.append(str(ev.get("kind", "") or ""))
            elif et == "AssistantReply":
                final_reply = str(ev.get("text", ""))
                vs = ev.get("verify_status")
                if isinstance(vs, str) and vs:
                    verify_status = vs

    total_in += turn_in
    total_out += turn_out
    total_cache += turn_cache
    total_reqs += turn_reqs

    requests_between_compactions = [
        compaction_request_points[i] - compaction_request_points[i - 1]
        for i in range(1, len(compaction_request_points))
    ]
    cache_read_ratio = round(total_cache / total_in, 4) if total_in > 0 else 0.0

    if errors:
        mapped = _map_run_error_kind(error_kinds[-1]) if error_kinds else None
        raw_kind = mapped if mapped is not None else classify_error_message(errors[-1])
        if raw_kind == "model_unreachable" and sum(tool_counts.values()) > 0:
            failure_kind = "runtime_error"
        else:
            failure_kind = raw_kind
    elif not final_reply:
        failure_kind = "no_reply"
    else:
        failure_kind = "ok"

    todo_metrics = compute_todo_metrics(todo_events, final_verify_status=verify_status)

    return TraceAnalysis(
        prompt=prompt,
        agent_name=agent_name,
        total_events=len(events),
        tool_calls=sum(tool_counts.values()),
        tool_counts=dict(tool_counts),
        compactions=compactions,
        subagent_compactions=subagent_compactions,
        repeated_calls=repeated_calls,
        verify_runs=verify_runs,
        verify_fixes=verify_fixes,
        verify_status=verify_status,
        verify_command=verify_command,
        todos_created=todo_metrics.todos_created,
        todos_completed=todo_metrics.todos_completed,
        todos_open_at_end=todo_metrics.todos_open_at_end,
        todo_dropped=todo_metrics.todo_dropped,
        todo_rewrites=todo_metrics.todo_rewrites,
        completed_but_verify_failed=todo_metrics.completed_but_verify_failed,
        final_todos=todo_metrics.final_todos,
        todo_timeline=todo_metrics.todo_timeline,
        recall_calls=recall_calls,
        recall_misses=recall_misses,
        outputs_bytes=outputs_bytes,
        compaction_stages=dict(compaction_stages),
        compaction_summaries=compaction_summaries,
        requests_between_compactions=requests_between_compactions,
        estimate_accuracy_min=min(estimate_ratios) if estimate_ratios else None,
        estimate_accuracy_median=(
            round(statistics.median(estimate_ratios), 4) if estimate_ratios else None
        ),
        estimate_accuracy_max=max(estimate_ratios) if estimate_ratios else None,
        errors=errors,
        failure_kind=failure_kind,
        final_reply=final_reply,
        input_tokens=total_in,
        output_tokens=total_out,
        cache_read_tokens=total_cache,
        cache_read_ratio=cache_read_ratio,
        requests=total_reqs,
    )


def _parse_tool_args(raw_args: Any) -> dict[str, Any]:
    if raw_args is None or raw_args == "":
        return {}
    if isinstance(raw_args, dict):
        return raw_args
    if isinstance(raw_args, str):
        try:
            parsed = json.loads(raw_args)
        except json.JSONDecodeError as e:
            raise ValueError(
                f"Recorded tool args are not valid JSON: {raw_args!r}"
            ) from e
        if not isinstance(parsed, dict):
            raise TypeError(
                f"Expected JSON object for tool args, got {type(parsed).__name__}: {raw_args!r}"
            )
        return parsed
    raise TypeError(
        f"Unsupported recorded tool args type {type(raw_args).__name__}: {raw_args!r}"
    )


def build_replay_model(
    events: list[dict[str, Any]],
    *,
    final_text: str = "Replay completed.",
) -> FunctionModel:
    """Create a deterministic FunctionModel that replays every recorded ToolCallStarted."""
    recorded_calls = [
        (str(ev["tool_name"]), _parse_tool_args(ev.get("args", "{}")))
        for ev in events
        if ev.get("event_type") == "ToolCallStarted"
    ]
    step = 0

    def replay_fn(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal step
        if step < len(recorded_calls):
            tool_name, args = recorded_calls[step]
            step += 1
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name=tool_name,
                        args=args,
                        tool_call_id=f"replay_{step}",
                    )
                ]
            )
        return ModelResponse(parts=[TextPart(content=final_text)])

    return FunctionModel(replay_fn)


async def replay_trace(
    trace_path: Path,
    agent: CodingAgent,
    *,
    prompt: str | None = None,
    allow_local_mutations: bool = False,
    stub_delegation: bool = True,
) -> list[HarnessEvent]:
    """Replay a recorded JSONL trace's tool calls offline through HarnessRunner.

    Safety & determinism guarantees:
    - Fails fast if the trace invokes tools not registered on `agent`.
    - Refuses to replay mutating tools (`run_bash`, `write_file`, `edit_file`) on
      `LocalSandbox` unless `allow_local_mutations=True`. Use `DockerSandbox` for
      container traces (which may reference absolute paths like `/app/...`); only
      use `allow_local_mutations=True` for workspace-relative local traces.
    - Stubs `delegate_task` with recorded outputs (preferring `full_output` over
      `output_preview`) when `stub_delegation=True` so replays stay offline.
    - Restores `agent._agent.model` and any stubbed tool in `finally:`.
    """
    events = load_trace(trace_path)
    summary = analyze_trace(events)
    recorded_tool_names = set(summary.tool_counts.keys())

    tool_registry = agent._agent._function_toolset.tools
    available_tools = set(tool_registry.keys())
    if stub_delegation and "delegate_task" in recorded_tool_names:
        available_tools.add("delegate_task")

    missing = sorted(recorded_tool_names - available_tools)
    if missing:
        raise ValueError(
            f"Cannot replay trace on agent '{agent.agent_name}': missing tools {missing}. "
            "Use a matching agent profile (e.g. build agent instead of read_only)."
        )

    mutating_used = sorted(recorded_tool_names & MUTATING_TOOLS)
    if (
        mutating_used
        and isinstance(agent.sandbox, LocalSandbox)
        and not allow_local_mutations
    ):
        raise ValueError(
            f"Refusing to replay mutating trace ({mutating_used}) on LocalSandbox. "
            "Use DockerSandbox for container traces, or set allow_local_mutations=True "
            "only for workspace-relative local traces."
        )

    replay_prompt = prompt or summary.prompt or "Replay recorded trajectory."

    original_model = agent._agent.model
    had_delegate_tool = "delegate_task" in tool_registry
    original_delegate_tool = tool_registry.get("delegate_task")

    if stub_delegation and "delegate_task" in recorded_tool_names:
        recorded_delegate_outputs = [
            str(ev.get("full_output") or ev.get("output_preview", ""))
            for ev in events
            if ev.get("event_type") == "ToolCallFinished"
            and ev.get("tool_name") == "delegate_task"
        ]
        delegate_idx = 0

        async def _stub_delegate(agent_name: str, task: str) -> str:
            nonlocal delegate_idx
            if delegate_idx < len(recorded_delegate_outputs):
                out = recorded_delegate_outputs[delegate_idx]
                delegate_idx += 1
                return out
            return f"[Replayed stubbed delegate_task({agent_name}): {task[:80]}]"

        tool_registry["delegate_task"] = Tool(
            _stub_delegate, name="delegate_task", takes_ctx=False
        )

    try:
        agent._agent.model = build_replay_model(events)
        runner = HarnessRunner(agent)
        return [ev async for ev in runner.run_turn(replay_prompt)]
    finally:
        agent._agent.model = original_model
        if stub_delegation and "delegate_task" in recorded_tool_names:
            if had_delegate_tool and original_delegate_tool is not None:
                tool_registry["delegate_task"] = original_delegate_tool
            else:
                tool_registry.pop("delegate_task", None)


def trace_to_eval_case(
    *,
    case_id: str,
    prompt: str | None = None,
    trace_events: list[dict[str, Any]] | None = None,
    agent_name: str | None = None,
    must_contain: list[str] | None = None,
    must_not_contain: list[str] | None = None,
    expected_files: list[str] | None = None,
    verify_command: str | None = None,
) -> EvalCase:
    """Promote a diagnosed failure into a reusable EvalCase for tasks/*.json."""
    summary = analyze_trace(trace_events) if trace_events else None
    resolved_prompt = prompt or (summary.prompt if summary else "")
    if not resolved_prompt:
        raise ValueError(
            "Provide `prompt` or `trace_events` containing a TurnStarted event."
        )
    resolved_agent = agent_name or (summary.agent_name if summary else "") or "build"
    return EvalCase(
        id=case_id,
        prompt=resolved_prompt,
        agent_name=resolved_agent,
        must_contain=must_contain or [],
        must_not_contain=must_not_contain or [],
        expected_files=expected_files or [],
        verify_command=verify_command,
    )


def format_trace_summaries(events: list[dict[str, Any]]) -> str:
    """Format all captured compaction summary blocks from a trace for display."""
    summaries = analyze_trace(events).compaction_summaries
    if not summaries:
        return "(no compaction summaries recorded in trace)"
    blocks = [
        f"=== Compaction #{i} ===\n{text}" for i, text in enumerate(summaries, start=1)
    ]
    return "\n\n".join(blocks)


def diff_consecutive_trace_summaries(events: list[dict[str, Any]]) -> str:
    """Return unified diffs between consecutive compaction summaries within a single trace."""
    summaries = analyze_trace(events).compaction_summaries
    if len(summaries) < 2:
        return "(fewer than 2 compaction summaries recorded in trace)"
    diffs: list[str] = []
    for i in range(len(summaries) - 1):
        lines_a = (summaries[i] + "\n").splitlines(keepends=True)
        lines_b = (summaries[i + 1] + "\n").splitlines(keepends=True)
        chunk = "".join(
            difflib.unified_diff(
                lines_a,
                lines_b,
                fromfile=f"compaction_{i + 1}",
                tofile=f"compaction_{i + 2}",
            )
        )
        diffs.append(
            chunk or f"(compaction #{i + 1} and #{i + 2} summaries are identical)"
        )
    return "\n".join(diffs)


def diff_trace_summaries(
    events_a: list[dict[str, Any]],
    events_b: list[dict[str, Any]],
    *,
    label_a: str = "trace_a",
    label_b: str = "trace_b",
) -> str:
    """Return a unified diff comparing captured compaction summaries between two traces."""
    text_a = (format_trace_summaries(events_a) + "\n").splitlines(keepends=True)
    text_b = (format_trace_summaries(events_b) + "\n").splitlines(keepends=True)
    diff = "".join(
        difflib.unified_diff(text_a, text_b, fromfile=label_a, tofile=label_b)
    )
    return diff or "(compaction summaries are identical)"


def _replay_cli() -> None:
    parser = argparse.ArgumentParser(description="Inspect Mel Harness JSONL traces.")
    parser.add_argument(
        "--show-summaries",
        type=Path,
        default=None,
        help="Print all compaction summary blocks recorded in a trace JSONL file.",
    )
    parser.add_argument(
        "--diff-summaries",
        nargs=2,
        type=Path,
        metavar=("TRACE_A", "TRACE_B"),
        default=None,
        help="Diff compaction summary blocks between two trace JSONL files.",
    )
    args = parser.parse_args()
    if args.show_summaries is not None:
        print(format_trace_summaries(load_trace(args.show_summaries)))
    elif args.diff_summaries is not None:
        path_a, path_b = args.diff_summaries
        print(
            diff_trace_summaries(
                load_trace(path_a),
                load_trace(path_b),
                label_a=str(path_a),
                label_b=str(path_b),
            )
        )
    else:
        parser.print_help()


if __name__ == "__main__":
    _replay_cli()
