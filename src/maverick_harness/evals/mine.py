"""Mine real failed JSONL traces into reusable EvalCase entries (M14)."""

from __future__ import annotations

import json
import os
import re
import tempfile
from collections.abc import Sequence
from pathlib import Path, PurePosixPath
from typing import Any

from pydantic import BaseModel, Field

from maverick_harness.agent.factory import default_traces_dir
from maverick_harness.context.compaction import is_date_note, is_mel_note
from maverick_harness.evals.replay import analyze_trace, load_trace
from maverick_harness.evals.runner import EvalCase, EvalKind, TraceSource
from maverick_harness.evals.workspace import _validate_setup_rel_path
from maverick_harness.harness.trace import relative_trace_name
from maverick_harness.telemetry.checks import evaluate_checks_on_events

DEFAULT_MINED_SUITE: Path = Path("tasks/mined_evals.json")

# Failure kinds that automatically turn on `must_succeed: true`.
AUTO_MUST_SUCCEED_FAILURES: frozenset[str] = frozenset(
    {"max_steps_exceeded", "doom_loop", "runtime_error"}
)

_ID_SANITIZE_RE = re.compile(r"[^A-Za-z0-9._-]+")
_SAFE_SUITE_SEGMENT_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_REDACTED_MARKER = "[REDACTED]"


class DuplicateEvalCaseError(ValueError):
    """Raised when attempting to mine an eval case whose id already exists in the suite."""


class InvalidSuitePathError(ValueError):
    """Raised when a suite path escapes the workspace or has an invalid format."""


class UnreachableModelTraceError(ValueError):
    """Raised when a trace failed because the model endpoint was never reached."""


class MineDraft(BaseModel):
    """Drafted EvalCase mined from a trace, plus diagnostic metadata and warnings."""

    case: EvalCase
    trace_label: str
    failure_kind: str
    turn_count: int
    warnings: list[str] = Field(default_factory=list)


def suggest_case_id(trace_label: str) -> str:
    """Build a valid, readable EvalCase id from a trace filename or relative trace name."""
    stem = PurePosixPath(trace_label.replace("\\", "/")).stem
    # Strip trial suffix like __t3 when mining from an eval trial trace
    stem = re.sub(r"__t\d+$", "", stem)
    cleaned = _ID_SANITIZE_RE.sub("-", stem).strip(".-_")
    cleaned = re.sub(r"\.{2,}", "-", cleaned)
    cleaned = re.sub(r"-{2,}", "-", cleaned)
    if not cleaned:
        cleaned = "trace-case"
    if not cleaned.startswith("mined-"):
        cleaned = f"mined-{cleaned}"
    return cleaned[:64].rstrip(".-_") or "mined-case"


def extract_trace_turns(events: list[dict[str, Any]]) -> tuple[list[str], str]:
    """Return `(turn_prompts, agent_name)` from all TurnStarted events in a trace."""
    prompts: list[str] = []
    agent_name = ""
    for ev in events:
        if ev.get("event_type") != "TurnStarted":
            continue
        raw_prompt = ev.get("prompt")
        if (
            isinstance(raw_prompt, str)
            and raw_prompt.strip()
            and not is_mel_note(raw_prompt)
            and not is_date_note(raw_prompt)
        ):
            prompts.append(raw_prompt)
        if not agent_name:
            raw_agent = ev.get("agent_name")
            if isinstance(raw_agent, str) and raw_agent.strip():
                agent_name = raw_agent.strip()
    return prompts, agent_name or "build"


def resolve_trace_input(
    trace_ref: str,
    *,
    traces_dir: Path | None = None,
) -> Path:
    """Resolve a trace file path or a trace name relative to ~/.maverick/traces or ./traces."""
    direct = Path(trace_ref).expanduser()
    if direct.is_file():
        return direct.resolve()

    normalized = trace_ref.replace("\\", "/")
    search_dirs = (
        [traces_dir]
        if traces_dir is not None
        else [default_traces_dir(), Path.cwd() / "traces"]
    )
    for directory in search_dirs:
        if not directory.is_dir():
            continue
        root = directory.resolve()
        for p in root.rglob("*.jsonl"):
            resolved = p.resolve()
            if not resolved.is_relative_to(root) or not resolved.is_file():
                continue
            if p.relative_to(root).as_posix() == normalized:
                return resolved

    raise FileNotFoundError(
        f"Trace '{trace_ref}' not found as a file path or under ~/.maverick/traces / ./traces."
    )


def load_setup_file_args(
    specs: Sequence[str],
    *,
    workspace_root: Path,
) -> dict[str, str]:
    """Load `--setup-file PATH` (or `DEST=SRC`) entries into a validated `setup_files` dict."""
    root = workspace_root.resolve()
    result: dict[str, str] = {}
    for raw in specs:
        spec = raw.strip()
        if not spec:
            continue
        if "=" in spec:
            dest_rel, src_str = spec.split("=", 1)
            dest_rel = dest_rel.strip().replace("\\", "/")
            src_path = Path(src_str.strip()).expanduser()
            if not src_path.is_absolute():
                src_path = (root / src_path).resolve()
            else:
                src_path = src_path.resolve()
        else:
            candidate = Path(spec).expanduser()
            if candidate.is_absolute():
                resolved_cand = candidate.resolve()
                if not resolved_cand.is_relative_to(root):
                    raise ValueError(
                        f"Setup file '{spec}' is outside workspace '{root}'; "
                        "use DEST=SRC syntax to map an external file to a workspace-relative path."
                    )
                dest_rel = resolved_cand.relative_to(root).as_posix()
                src_path = resolved_cand
            else:
                dest_rel = spec.replace("\\", "/")
                src_path = (root / dest_rel).resolve()

        validated_rel = _validate_setup_rel_path(dest_rel).as_posix()
        if not src_path.is_file():
            raise FileNotFoundError(f"Setup file not found: {src_path}")
        try:
            content = src_path.read_text(encoding="utf-8")
        except UnicodeDecodeError as e:
            raise ValueError(
                f"Setup file '{src_path}' is not valid UTF-8 text and cannot be stored in setup_files."
            ) from e
        result[validated_rel] = content
    return result


def resolve_workspace_suite_path(workspace_root: Path, suite_rel: str) -> Path:
    """Validate and resolve a suite path strictly inside `workspace_root`.

    Rejects absolute paths, parent traversals, backslashes, non-.json files,
    `.git`/`.maverick` targets, and symlinks pointing outside the workspace.
    """
    raw = suite_rel.strip()
    if not raw or "\x00" in raw or "\\" in raw or not raw.endswith(".json"):
        raise InvalidSuitePathError(
            f"Suite path '{suite_rel}' must be a relative .json path inside the workspace."
        )
    pure = PurePosixPath(raw)
    if pure.is_absolute() or not pure.parts:
        raise InvalidSuitePathError(
            f"Suite path '{suite_rel}' must be relative to the workspace."
        )
    for part in pure.parts:
        if (
            part in {"", ".", ".."}
            or ".." in part
            or not _SAFE_SUITE_SEGMENT_RE.match(part)
        ):
            raise InvalidSuitePathError(
                f"Suite path '{suite_rel}' contains unsafe path segment '{part}'."
            )
    if pure.parts[0] in {".git", ".maverick"} or ".git" in pure.parts:
        raise InvalidSuitePathError(
            f"Suite path '{suite_rel}' cannot target .git or .maverick."
        )

    root = workspace_root.resolve()
    target = root.joinpath(*pure.parts)
    # Check every existing ancestor and the target itself stay inside root (no escaping symlinks)
    check_path = target
    while True:
        if (
            check_path.exists() or check_path.is_symlink()
        ) and not check_path.resolve().is_relative_to(root):
            raise InvalidSuitePathError(
                f"Suite path '{suite_rel}' resolves outside the workspace."
            )
        if check_path == root:
            break
        check_path = check_path.parent
    resolved = Path(os.path.normpath(str(target.resolve())))
    root_prefix = os.path.normpath(str(root)) + os.sep
    if not str(resolved).startswith(root_prefix) or not resolved.is_relative_to(root):
        raise InvalidSuitePathError(f"Suite path '{suite_rel}' escapes the workspace.")
    return resolved


def resolve_api_suite_path(workspace_root: Path, suite_rel: str) -> Path:
    """Restrict Web API mining targets strictly to `tasks/<name>_evals.json` inside the workspace."""
    resolved = resolve_workspace_suite_path(workspace_root, suite_rel)
    pure = PurePosixPath(suite_rel.strip())
    if (
        len(pure.parts) != 2
        or pure.parts[0] != "tasks"
        or not pure.parts[1].endswith("_evals.json")
        or len(pure.parts[1]) <= len("_evals.json")
    ):
        raise InvalidSuitePathError(
            f"Suite path '{suite_rel}' must match tasks/<name>_evals.json."
        )
    return resolved


def mine_trace_events(
    events: list[dict[str, Any]],
    *,
    trace_label: str,
    case_id: str | None = None,
    agent_name: str | None = None,
    kind: EvalKind = "capability",
    verify: str | None = None,
    verify_command: str | None = None,
    verify_must_fail_before: bool = False,
    expected_files: Sequence[str] | None = None,
    must_contain: Sequence[str] | None = None,
    must_not_contain: Sequence[str] | None = None,
    setup_files: dict[str, str] | None = None,
    must_succeed: bool | None = None,
    expect_todos_done: bool | None = None,
    allow_unreachable: bool = False,
) -> MineDraft:
    """Build a draft EvalCase and warnings from loaded JSONL trace events."""
    analysis = analyze_trace(events)
    if analysis.failure_kind == "model_unreachable" and not allow_unreachable:
        raise UnreachableModelTraceError(
            f"Trace '{trace_label}' failed because the model was never reached "
            "(model_unreachable, 0 tool calls). Pass --allow-unreachable to mine it anyway."
        )
    turn_prompts, detected_agent = extract_trace_turns(events)
    if not turn_prompts:
        raise ValueError(
            f"Trace '{trace_label}' contains no TurnStarted prompt events and cannot be mined."
        )

    resolved_id = (case_id or "").strip() or suggest_case_id(trace_label)
    resolved_agent = (agent_name or "").strip() or detected_agent or "build"
    resolved_turn_verify = (
        verify.strip()
        if verify and verify.strip()
        else (analysis.verify_command or None)
    )
    resolved_verify = (
        verify_command.strip() if verify_command and verify_command.strip() else None
    )
    resolved_must_succeed = (
        must_succeed
        if must_succeed is not None
        else (analysis.failure_kind in AUTO_MUST_SUCCEED_FAILURES)
    )
    resolved_expect_todos_done = (
        expect_todos_done
        if expect_todos_done is not None
        else (
            analysis.todos_created > 0
            and (analysis.todos_open_at_end > 0 or analysis.completed_but_verify_failed)
        )
    )
    clean_expected = [p.strip() for p in (expected_files or []) if p and p.strip()]
    clean_must_contain = [s for s in (must_contain or []) if s]
    clean_must_not_contain = [s for s in (must_not_contain or []) if s]

    detected_issue_ids: list[str] = []
    try:
        detected = evaluate_checks_on_events(events, trace_label=trace_label)
        detected_issue_ids = sorted({iss.check_id for iss in detected})
    except Exception:  # noqa: BLE001
        detected_issue_ids = []

    case = EvalCase(
        id=resolved_id,
        kind=kind,
        agent_name=resolved_agent,
        prompt=turn_prompts[0],
        turns=turn_prompts[1:],
        must_succeed=resolved_must_succeed,
        expect_todos_done=resolved_expect_todos_done,
        verify=resolved_turn_verify,
        verify_command=resolved_verify,
        verify_must_fail_before=bool(verify_must_fail_before),
        expected_files=clean_expected,
        must_contain=clean_must_contain,
        must_not_contain=clean_must_not_contain,
        setup_files=dict(setup_files or {}),
        source_trace=TraceSource(
            trace=trace_label,
            failure_kind=analysis.failure_kind,
            issues=detected_issue_ids,
        ),
        reference_skip=f"mined from {trace_label}; add a reference",
    )

    warnings: list[str] = []
    if any(_REDACTED_MARKER in p for p in turn_prompts):
        warnings.append(
            "Prompt contains [REDACTED] placeholder(s) from trace redaction; "
            "replace them with safe decoy values before relying on this case."
        )

    return MineDraft(
        case=case,
        trace_label=trace_label,
        failure_kind=analysis.failure_kind,
        turn_count=len(turn_prompts),
        warnings=warnings,
    )


def mine_trace_file(
    trace_path: Path,
    *,
    traces_root: Path | None = None,
    trace_label: str | None = None,
    case_id: str | None = None,
    agent_name: str | None = None,
    kind: EvalKind = "capability",
    verify: str | None = None,
    verify_command: str | None = None,
    verify_must_fail_before: bool = False,
    expected_files: Sequence[str] | None = None,
    must_contain: Sequence[str] | None = None,
    must_not_contain: Sequence[str] | None = None,
    setup_files: dict[str, str] | None = None,
    must_succeed: bool | None = None,
    expect_todos_done: bool | None = None,
    allow_unreachable: bool = False,
) -> MineDraft:
    """Load a trace JSONL file and mine it into a draft EvalCase."""
    resolved = trace_path.resolve()
    events = load_trace(resolved)
    label = (
        trace_label
        or relative_trace_name(resolved, traces_root=traces_root)
        or resolved.name
    )
    return mine_trace_events(
        events,
        trace_label=label,
        case_id=case_id,
        agent_name=agent_name,
        kind=kind,
        verify=verify,
        verify_command=verify_command,
        verify_must_fail_before=verify_must_fail_before,
        expected_files=expected_files,
        must_contain=must_contain,
        must_not_contain=must_not_contain,
        setup_files=setup_files,
        must_succeed=must_succeed,
        allow_unreachable=allow_unreachable,
    )


def serialize_eval_case(case: EvalCase) -> dict[str, Any]:
    """Serialize an EvalCase to a clean JSON-ready dict (omitting empty default fields)."""
    raw = case.model_dump(mode="json", exclude_defaults=True)
    # Always preserve the core identity & provenance fields in a readable order.
    ordered: dict[str, Any] = {
        "id": case.id,
        "kind": case.kind,
        "agent_name": case.agent_name,
        "prompt": case.prompt,
    }
    if case.turns:
        ordered["turns"] = list(case.turns)
    for key in (
        "model_spec",
        "permission_mode",
        "approval_answers",
        "max_steps",
        "context_window",
        "max_context_tokens",
        "compaction_target_tokens",
        "trace_summaries",
        "min_compactions",
        "must_succeed",
        "expect_todos_done",
        "must_call_tools",
        "must_not_call_tools",
        "expect_decisions",
        "must_not_ask",
        "must_contain",
        "must_not_contain",
        "regex_match",
        "expected_files",
        "verify",
        "expect_verify_status",
        "min_verify_fixes",
        "verify_command",
        "verify_must_fail_before",
        "expect_no_issues",
        "max_issues",
        "setup_files",
        "source_trace",
        "reference",
        "reference_skip",
    ):
        if key in raw and raw[key] is not None:
            ordered[key] = raw[key]
    return ordered


def append_case_to_suite(case: EvalCase, suite_path: Path) -> Path:
    """Safely append `case` to a JSON eval suite file, rejecting duplicate ids."""
    existing_raw: list[dict[str, Any]] = []
    if suite_path.exists():
        text = suite_path.read_text(encoding="utf-8").strip()
        if text:
            parsed = json.loads(text)
            if not isinstance(parsed, list):
                raise TypeError(
                    f"Eval suite '{suite_path}' must contain a JSON array, got {type(parsed).__name__}."
                )
            for item in parsed:
                if not isinstance(item, dict):
                    raise TypeError(
                        f"Eval suite '{suite_path}' contains a non-object entry."
                    )
                existing_raw.append(item)

    existing_ids = {
        str(item["id"]) for item in existing_raw if isinstance(item.get("id"), str)
    }
    if case.id in existing_ids:
        raise DuplicateEvalCaseError(
            f"Eval case id '{case.id}' already exists in {suite_path}."
        )

    new_entry = serialize_eval_case(case)
    combined = [*existing_raw, new_entry]
    # Validate the entire resulting suite before touching disk
    for item in combined:
        EvalCase.model_validate(item)

    payload = json.dumps(combined, indent=2, ensure_ascii=False) + "\n"
    suite_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=suite_path.parent, prefix=f".{suite_path.name}.", suffix=".tmp"
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(payload)
        os.replace(tmp_name, suite_path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return suite_path
