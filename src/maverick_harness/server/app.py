import asyncio
import hashlib
import inspect
import json
import os
import secrets
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from contextlib import aclosing, asynccontextmanager, suppress
from dataclasses import dataclass, field
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _package_version
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit, urlunsplit

from dotenv import dotenv_values
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field
from pydantic_ai import Agent as PydanticAgent
from pydantic_ai.messages import ModelMessage

from maverick_harness.agent import factory as agent_factory
from maverick_harness.agent.factory import (
    DEFAULT_MODEL,
    GLOBAL_PROVIDER_HEALTH,
    NO_MODEL_AVAILABLE_ERROR,
    SUPPORTED_PROVIDERS,
    build_model_pool,
    default_traces_dir,
    default_user_env_path,
    detect_local_lmstudio_models,
    detect_local_ollama_models,
    mask_secret,
    save_env_key,
)
from maverick_harness.agent.loop import CodingAgent
from maverick_harness.agent.pydantic_adapter import from_pydantic_messages
from maverick_harness.agent.routing import (
    MODEL_ROLES,
    CapabilityRequirement,
    check_candidate_fits,
    load_models_config,
    resolve_all_roles,
    resolve_role_model,
)
from maverick_harness.agent.summarizer import make_llm_summarizer
from maverick_harness.agents.delegate import build_agent_from_spec
from maverick_harness.agents.workers import load_worker_catalog
from maverick_harness.context.compaction import (
    HistorySummarizer,
    StreamingSecretRedactor,
    context_window_for_model,
    estimate_tokens,
    redact_secrets,
    redact_structure,
)
from maverick_harness.context.memory import DEFAULT_MEMORY_FILENAMES
from maverick_harness.context.output_store import (
    copy_session_outputs,
    default_outputs_dir,
    delete_session_outputs,
    is_cap_truncated_text,
    prune_old_output_dirs,
    resolve_output_file,
    session_outputs_dir,
)
from maverick_harness.context.skills import discover_skills
from maverick_harness.evals.mine import (
    DuplicateEvalCaseError,
    InvalidSuitePathError,
    UnreachableModelTraceError,
    append_case_to_suite,
    mine_trace_events,
    resolve_api_suite_path,
    serialize_eval_case,
)
from maverick_harness.evals.replay import analyze_trace, load_trace
from maverick_harness.evals.runner import (
    DEFAULT_EVAL_TRIALS,
    MAX_EVAL_TRIALS,
    EvalKindFilter,
    EvalRunner,
    filter_cases_by_kind,
    load_eval_suite,
)
from maverick_harness.evals.workspace import EvalIsolation
from maverick_harness.harness.budget import (
    BudgetTracker,
    apply_budget_slash_command,
    load_budget_config,
)
from maverick_harness.harness.cache import (
    default_user_config_path,
    format_cache_hit_pct,
    resolve_cache_ttl,
    resolve_resumed_system_prompt,
)
from maverick_harness.harness.events import (
    AssistantNote,
    AssistantReply,
    AssistantTextDelta,
    AssistantThinking,
    AssistantThinkingDelta,
    BudgetWarning,
    ContextCompacted,
    LiveTextReset,
    LiveThinkingReset,
    ModelRequestStats,
    PermissionDecision,
    PlanModeChanged,
    ProvenanceRecorded,
    RunError,
    SteerReturned,
    ToolCallFinished,
    ToolOutputDelta,
    TurnStage,
    VerifyStarted,
)
from maverick_harness.harness.interaction import (
    HumanInputHandler,
    HumanInputRequest,
    HumanInputResponse,
    PlanApprovalDecision,
)
from maverick_harness.harness.runner import (
    DEFAULT_THINKING_QUIET_SECONDS,
    HarnessRunner,
)
from maverick_harness.harness.swarm import SwarmRunner, SwarmTask
from maverick_harness.harness.trace import (
    TraceLogger,
    default_eval_traces_dir,
    resolve_session_tracer,
)
from maverick_harness.harness.verify import format_verify_status_line
from maverick_harness.lsp.trust import (
    LSP_APPROVAL_MISMATCH_DETAIL,
    LspApprovalFingerprintMismatchError,
    build_project_lsp_approval_info,
    discover_project_lsp_artifacts,
    record_lsp_approval,
)
from maverick_harness.mcp.approval import (
    APPROVAL_MISMATCH_DETAIL,
    ApprovalFingerprintMismatchError,
    ApprovalState,
    approval_state_for_config,
    build_project_approval_summary,
    record_project_approval,
)
from maverick_harness.mcp.config import (
    format_mcp_config_warnings,
    resolve_mcp_config,
)
from maverick_harness.mcp.session import McpSession
from maverick_harness.mcp.toolsets import BUILTIN_TOOL_NAMES, extract_toolset_schemas
from maverick_harness.permissions.evaluators import Decision, PolicyResult
from maverick_harness.permissions.gate import ApprovalReply
from maverick_harness.permissions.policy import (
    WEB_ACCESS_TOOLS,
    PermissionMode,
    build_policy,
)
from maverick_harness.permissions.project_commands import (
    ProjectCommandStore,
    command_can_delete_files,
    is_always_allow_eligible,
    normalize_cwd_rel,
    resolve_project_root,
)
from maverick_harness.permissions.provenance import (
    ProvenanceCheckSetting,
    ProvenanceStore,
    ProvenanceTracker,
)
from maverick_harness.permissions.readonly_commands import (
    is_git_viewing_command_eligible,
)
from maverick_harness.permissions.risk import BUILTIN_TOOL_RISK, RiskClass
from maverick_harness.permissions.summary import describe_policy
from maverick_harness.sandbox.base import NoWorkspaceSandbox, SandboxBackend
from maverick_harness.sandbox.docker import DEFAULT_DOCKER_IMAGE, DockerSandbox
from maverick_harness.sandbox.local import LocalSandbox
from maverick_harness.server.workspaces import (
    collect_recent_workspaces,
    is_git_project,
    pick_macos_folder,
    register_picker_cancel,
    terminate_active_folder_pickers,
    workspace_entry_dict,
)
from maverick_harness.store.sessions import (
    SessionLock,
    SessionLockedError,
    SessionLockManager,
    SessionStore,
    StoredCheckpoint,
    StoredSession,
    deserialize_messages,
    normalize_session_title,
    serialize_messages,
    session_locks_dir_for_db,
)
from maverick_harness.store.settings import (
    ConfigFileError,
    SettingsValidationError,
    default_user_settings_path,
    load_user_settings,
    read_user_role_models,
    save_user_settings_patch,
    update_user_role_models,
)
from maverick_harness.store.tui_sessions import (
    DamagedSessionError,
    SessionInUseError,
    TuiSessionManager,
    build_ui_events_from_history,
    default_tui_sessions_db_path,
    load_session_history,
    restore_history_onto_agent,
    safe_restore_mode,
)
from maverick_harness.telemetry.checks import (
    evaluate_checks_on_trace_file,
    format_turn_issues_note,
    index_and_check_trace_safe,
    load_checks,
    query_issues_for_trace,
    query_trace_issue_summaries,
)
from maverick_harness.telemetry.reports import (
    REPORT_NAMES,
    generate_report,
    validate_filters,
)
from maverick_harness.telemetry.store import (
    default_telemetry_db_path,
    get_session_usage_totals,
    refresh_index,
)
from maverick_harness.tools.files import (
    build_file_edit_preview,
    list_workspace_files,
    validate_workspace_root,
)
from maverick_harness.tools.todo import format_todo_list
from maverick_harness.vcs.checkpoints import (
    CheckpointError,
    CheckpointNotFoundError,
    OutsideChangesError,
    create_checkpoint,
    create_turn_start,
    delete_session_checkpoints,
    delete_turn_start,
    git_repo_root,
    revert_to_checkpoint,
)
from maverick_harness.vcs.diffs import DiffScope, compute_session_diff
from maverick_harness.vcs.git_pr import (
    GitPrError,
    ProtectedBranchError,
    build_draft_context,
    commit_changes,
    create_pull_request,
    get_git_status_summary,
    push_branch,
)
from maverick_harness.vcs.worktree import (
    DirtyWorktreeError,
    WorktreeError,
    WorktreeInfo,
    create_session_worktree,
    remove_session_worktree,
)

API_VERSION = 1
ALLOWED_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})
MAX_SESSION_EVENTS = 500
MAX_QUEUED_PROMPTS = 20
MAX_QUEUED_PROMPT_BYTES = 32_000
STATIC_UI_DIR = Path(__file__).resolve().parent / "static"

_ORIG_DETECT_OLLAMA = detect_local_ollama_models
_ORIG_DETECT_LMSTUDIO = detect_local_lmstudio_models


def _detect_ollama_models(base_url: str | None = None) -> list[str]:
    """Call detect_local_ollama_models respecting patches on either server.app or agent.factory."""
    if detect_local_ollama_models is not _ORIG_DETECT_OLLAMA:
        return detect_local_ollama_models(base_url)
    return agent_factory.detect_local_ollama_models(base_url)


def _detect_lmstudio_models(base_url: str | None = None) -> list[str]:
    """Call detect_local_lmstudio_models respecting patches on either server.app or agent.factory."""
    if detect_local_lmstudio_models is not _ORIG_DETECT_LMSTUDIO:
        return detect_local_lmstudio_models(base_url)
    return agent_factory.detect_local_lmstudio_models(base_url)


def get_static_ui_dir(override: Path | None = None) -> Path | None:
    """Return the built static Web UI directory if index.html is present, else None."""
    candidate = (override or STATIC_UI_DIR).resolve()
    if (candidate / "index.html").is_file():
        return candidate
    return None


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _strip_raw_url_password(url: str) -> tuple[str, bool]:
    """Best-effort password removal for malformed URLs that urlsplit/port rejects (F274)."""
    scheme_sep = url.find("://")
    if scheme_sep == -1:
        return url, False
    auth_start = scheme_sep + 3
    path_idx = len(url)
    for ch in ("/", "?", "#"):
        idx = url.find(ch, auth_start)
        if idx != -1 and idx < path_idx:
            path_idx = idx
    authority = url[auth_start:path_idx]
    userinfo, sep, hostport = authority.rpartition("@")
    if not sep or ":" not in userinfo:
        return url, False
    user, _colon, _pw = userinfo.partition(":")
    clean_authority = f"{user}@{hostport}" if user else hostport
    return f"{url[:auth_start]}{clean_authority}{url[path_idx:]}", True


def _sanitize_provider_base_url(url: str) -> tuple[str, bool]:
    """Strip any embedded password from a provider URL for safe API/UI display (F272, F274).

    Never raises even when a malformed URL (e.g. an out-of-range port) is already stored in .env.
    """
    try:
        parts = urlsplit(url)
    except ValueError:
        return _strip_raw_url_password(url)
    if parts.password is None:
        return url, False
    try:
        host = parts.hostname or ""
        if ":" in host and not host.startswith("["):
            host = f"[{host}]"
        netloc = f"{parts.username}@{host}" if parts.username else host
        port = parts.port
        if port is not None:
            netloc = f"{netloc}:{port}"
        sanitized = urlunsplit(
            (parts.scheme, netloc, parts.path, parts.query, parts.fragment)
        )
        return sanitized, True
    except ValueError:
        return _strip_raw_url_password(url)


def _validate_provider_base_url(url: str, *, label: str) -> str:
    """Validate an Ollama/LM Studio base URL before saving it (F274)."""
    cleaned = url.strip()
    if any(ch in cleaned for ch in ("\r", "\n", "\x00")):
        raise HTTPException(
            status_code=400,
            detail=f"Invalid {label} address: must not contain line breaks.",
        )
    try:
        parts = urlsplit(cleaned)
        _ = parts.port
    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid {label} address: URL or port is out of range.",
        ) from exc
    if parts.scheme not in {"http", "https"} or not parts.hostname:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid {label} address: expected an http:// or https:// URL with a host.",
        )
    return cleaned


def _resolve_provider_url_update(
    incoming_raw: str | None, *, env_key: str, label: str
) -> str | None:
    """Validate an incoming provider URL, returning None if it only echoes the sanitized existing URL."""
    if not incoming_raw or not incoming_raw.strip():
        return None
    incoming = incoming_raw.strip()
    existing = os.getenv(env_key, "")
    existing_sanitized, existing_has_pw = _sanitize_provider_base_url(existing)
    incoming_has_pw = False
    try:
        incoming_has_pw = urlsplit(incoming).password is not None
    except ValueError:
        incoming_has_pw = _strip_raw_url_password(incoming)[1]
    if existing_has_pw and not incoming_has_pw and incoming == existing_sanitized:
        return None
    return _validate_provider_base_url(incoming, label=label)


def _extract_dropped_queue(events: list[dict[str, Any]]) -> list[str]:
    """Return queued prompts from the most recent QueueUpdated before any TurnStopped."""
    for ev in reversed(events):
        et = ev.get("event_type")
        if et == "QueueUpdated":
            raw_queued = ev.get("queued")
            if not isinstance(raw_queued, list):
                return []
            prompts: list[str] = []
            for item in raw_queued:
                if isinstance(item, dict):
                    p = item.get("prompt")
                    if isinstance(p, str) and p.strip():
                        prompts.append(p)
                elif isinstance(item, str) and item.strip():
                    prompts.append(item)
            return prompts
        if et == "TurnStopped":
            return []
    return []


def _extract_agent_edited_paths(
    events: list[dict[str, Any]],
    workspace_root: Path,
    repo_root: Path,
) -> set[str]:
    """Collect repo-relative POSIX paths touched by write_file/edit_file tool calls."""
    paths: set[str] = set()
    resolved_ws = workspace_root.resolve()
    resolved_repo = repo_root.resolve()
    for ev in events:
        if ev.get("event_type") != "ToolCallStarted":
            continue
        if ev.get("tool_name") not in {"write_file", "edit_file"}:
            continue
        raw_args = ev.get("args")
        parsed: Any = None
        if isinstance(raw_args, dict):
            parsed = raw_args
        elif isinstance(raw_args, str) and raw_args.strip():
            try:
                parsed = json.loads(raw_args)
            except json.JSONDecodeError:
                continue
        if not isinstance(parsed, dict):
            continue
        raw_path = parsed.get("path")
        if not isinstance(raw_path, str) or not raw_path.strip():
            continue
        candidate = Path(raw_path)
        if not candidate.is_absolute():
            candidate = resolved_ws / candidate
        try:
            rel = candidate.resolve().relative_to(resolved_repo)
        except ValueError:
            continue
        paths.add(rel.as_posix())
    return paths


def _extract_hostname(host_header: str) -> str:
    """Extract lowercase hostname from an HTTP Host header (handles IPv6 brackets & ports)."""
    raw = host_header.strip().lower()
    if raw.startswith("["):
        end = raw.find("]")
        return raw[1:end] if end != -1 else raw
    return raw.split(":", 1)[0]


class CreateSessionRequest(BaseModel):
    title: str = "New session"
    agent_name: str = "build"
    model_spec: str | None = None
    sandbox: Literal["local", "docker"] = "local"
    workspace_root: str | None = None
    no_workspace: bool = False
    use_worktree: bool = False
    permission_mode: PermissionMode | None = None
    auto_approve: bool = False
    plan_mode: bool = False
    max_steps: int | None = None
    context_window: int | None = None
    max_context_tokens: int | None = None
    compaction_target_tokens: int | None = None
    trace_summaries: bool | None = None


class AttachWorkspaceRequest(BaseModel):
    workspace_root: str
    use_worktree: bool = False


class InspectWorkspaceRequest(BaseModel):
    path: str


class UpdateSessionRequest(BaseModel):
    title: str | None = None
    agent_name: str | None = None
    model_spec: str | None = None
    permission_mode: PermissionMode | None = None
    auto_approve: bool | None = None
    verify_enabled: bool | None = None
    plan_mode: bool | None = None


class TurnRequest(BaseModel):
    prompt: str
    include_live: bool = False


class ApprovalDecisionRequest(BaseModel):
    decision: Literal[
        "allow",
        "allow_session",
        "allow_project",
        "allow_git_viewing_session",
        "allow_until_changed",
        "deny",
    ]


class HumanInputDecisionRequest(BaseModel):
    answer: str = ""
    selected_option: str | None = None
    plan_decision: PlanApprovalDecision | None = None
    cancelled: bool = False


class OpenTerminalSessionRequest(BaseModel):
    model_spec: str | None = None


class TerminalSessionInfo(BaseModel):
    session_id: str
    title: str
    agent_name: str
    model_spec: str
    workspace_root: str
    turns: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    requests: int = 0
    compactions: int = 0
    created_at: str = ""
    updated_at: str = ""
    in_use: bool = False


class ProjectMcpApprovalRequest(BaseModel):
    decision: Literal["approve", "decline"]
    fingerprint: str | None = None


class ProjectLspApprovalRequest(BaseModel):
    decision: Literal["approve", "decline"]
    fingerprint: str | None = None


class RevertRequest(BaseModel):
    force: bool = False


class DraftCommitRequest(BaseModel):
    use_model: bool = True


class GitCommitRequest(BaseModel):
    message: str
    confirmed: bool = False
    branch: str | None = None
    paths: list[str] = []


class GitPushRequest(BaseModel):
    confirmed: bool = False
    remote: str = "origin"
    branch: str | None = None
    allow_base_push: bool = False


class GitPrRequest(BaseModel):
    title: str
    body: str = ""
    base: str | None = None
    head: str | None = None
    draft: bool = False
    confirmed: bool = False


class ProviderSettingsUpdate(BaseModel):
    openai_api_key: str | None = None
    anthropic_api_key: str | None = None
    openrouter_api_key: str | None = None
    ollama_base_url: str | None = None
    lmstudio_base_url: str | None = None
    save_to_env: bool = False


class SwarmRunRequest(BaseModel):
    tasks: list[SwarmTask]
    model_spec: str | None = None
    concurrency: int = 4
    sandbox: Literal["local", "docker"] = "local"
    workspace_root: str | None = None
    auto_approve: bool = False
    read_only: bool = False


class EvalMineRequest(BaseModel):
    trace_name: str
    events: list[dict[str, Any]] | None = None
    case_id: str | None = None
    suite: str = "tasks/mined_evals.json"
    agent_name: str | None = None
    verify_command: str | None = None
    verify_must_fail_before: bool = False
    expected_files: list[str] = Field(default_factory=list)
    must_contain: list[str] = Field(default_factory=list)
    must_succeed: bool | None = None
    allow_unreachable: bool = False
    dry_run: bool = False


class EvalRunRequest(BaseModel):
    eval_file: str | None = None
    suite: str | None = None
    model_spec: str | None = None
    concurrency: int = 4
    read_only: bool = False
    isolation: EvalIsolation = "copy"
    keep_workspaces: bool = False
    include_user_policy: bool = False
    kind: EvalKindFilter = "all"
    trials: int = Field(default=DEFAULT_EVAL_TRIALS, ge=1, le=MAX_EVAL_TRIALS)
    save_traces: bool = True
    verify: str | None = None
    max_suite_cost_usd: float | None = Field(default=None, gt=0.0)

    def resolved_eval_file(self) -> str:
        return self.eval_file or self.suite or "tasks/maverick_evals.json"


class PickWorkspaceRequest(BaseModel):
    initial_dir: str | None = None


class BudgetUpdateRequest(BaseModel):
    command: str | None = None
    max_turn_cost_usd: float | None = None
    max_session_cost_usd: float | None = None
    max_turn_tokens: int | None = None
    max_session_tokens: int | None = None


class UpdateQueuedPromptRequest(BaseModel):
    prompt: str | None = None
    held: bool | None = None


class ReorderQueuedPromptsRequest(BaseModel):
    queue_ids: list[str]


class SessionInfo(BaseModel):
    session_id: str
    title: str
    title_user_set: bool = False
    agent_name: str
    model_spec: str
    pending_model_spec: str | None = None
    sandbox: Literal["local", "docker"]
    has_workspace: bool = True
    workspace_root: str = ""
    project_root: str = ""
    workspace_missing: bool = False
    use_worktree: bool = False
    worktree_branch: str = ""
    worktree_note: str = ""
    permission_mode: PermissionMode = "supervised"
    auto_approve: bool
    status: Literal["idle", "running", "awaiting_approval", "awaiting_input", "error"]
    plan_mode: bool = False
    approved_plan: str = ""
    turns: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    cache_ttl: str = "1h"
    cache_hit_pct: str = "n/a"
    requests: int = 0
    context_tokens: int = 0
    context_window: int = 0
    compactions: int = 0
    stripped_parts: int = 0
    checkpoints: list[int] = []
    queued_prompts: list[dict[str, Any]] = []
    pending_steers: list[dict[str, str]] = []
    mcp_servers: list[dict[str, Any]] = []
    project_mcp_approval: dict[str, Any] | None = None
    project_lsp_approval: dict[str, Any] | None = None
    verify_enabled: bool = True
    verify_status: str = ""
    todos: list[dict[str, Any]] = []
    budget: dict[str, Any] | None = None
    locked_by_other: bool = False
    created_at: str = ""
    updated_at: str = ""


@dataclass
class _QueuedPrompt:
    queue_id: str
    prompt: str
    created_at: str = field(default_factory=_utc_now)
    held: bool = False
    paused: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "queue_id": self.queue_id,
            "prompt": self.prompt,
            "created_at": self.created_at,
            "held": self.held,
            "paused": self.paused,
        }


@dataclass(eq=False)
class _EventSubscriber:
    """One attached SSE subscriber queue with its live-event opt-in flag (M50 PR 1A)."""

    queue: asyncio.Queue[dict[str, Any] | None]
    include_live: bool = False


@dataclass
class _ManagedSession:
    session_id: str
    title: str
    sandbox_type: Literal["local", "docker"]
    max_steps_override: int | None
    runner: HarnessRunner
    title_user_set: bool = False
    workspace_root: Path | None = None
    worktree_path: Path | None = None
    worktree_repo_root: Path | None = None
    worktree_branch: str = ""
    worktree_note: str = ""
    context_window: int | None = None
    max_context_tokens: int | None = None
    compaction_target_tokens: int | None = None
    trace_summaries: bool | None = None
    status: Literal[
        "idle", "running", "awaiting_approval", "awaiting_input", "error"
    ] = "idle"
    active_turn: bool = False
    attaching_workspace: bool = False
    turns: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    requests: int = 0
    compactions: int = 0
    created_at: str = field(default_factory=_utc_now)
    updated_at: str = field(default_factory=_utc_now)
    checkpoints: list[int] = field(default_factory=list)
    events: list[dict[str, Any]] = field(default_factory=list)
    next_seq: int = 1
    pending_approvals: dict[str, asyncio.Future[ApprovalReply]] = field(
        default_factory=dict
    )
    pending_approval_results: dict[str, PolicyResult] = field(default_factory=dict)
    pending_approval_args: dict[str, tuple[str, dict[str, Any]]] = field(
        default_factory=dict
    )
    pending_inputs: dict[str, asyncio.Future[HumanInputResponse]] = field(
        default_factory=dict
    )
    pending_input_requests: dict[str, HumanInputRequest] = field(default_factory=dict)
    resolved_input_ids: set[str] = field(default_factory=set)
    expired_input_ids: set[str] = field(default_factory=set)
    subscribers: set[_EventSubscriber] = field(default_factory=set)
    live_seq: int = 0
    live_stage: str = ""
    live_stage_tool: str = ""
    live_stage_since: str = ""
    live_request_index: int = 0
    live_text: str = ""
    live_thinking: str = ""
    live_thinking_started_at: float = 0.0
    live_tool_outputs: dict[str, dict[str, str]] = field(default_factory=dict)
    queued_prompts: list[_QueuedPrompt] = field(default_factory=list)
    pending_model_spec: str | None = None
    active_turn_task: asyncio.Task[Any] | None = None
    producer_task: asyncio.Task[None] | None = None
    cancel_reason: Literal["", "cancelled", "interrupted"] = ""
    turn_cancel_requested: bool = False
    finalizing_turn: bool = False
    returned_messages_on_cancel: list[str] = field(default_factory=list)
    last_saved_len: int = 0
    mcp_session: McpSession | None = None
    tracer: TraceLogger | None = None
    session_lock: SessionLock | None = None
    checks_enabled: bool = True

    def publish_event(self, event: dict[str, Any]) -> None:
        """Broadcast a saved ``event`` to every live SSE subscriber attached to this session (F146)."""
        for sub in list(self.subscribers):
            sub.queue.put_nowait(event)

    def publish_live_event(self, event: dict[str, Any]) -> dict[str, Any]:
        """Broadcast an ephemeral live event (no ``seq``, never persisted) to opt-in subscribers."""
        self.live_seq += 1
        payload = {**event, "live_seq": self.live_seq}
        for sub in list(self.subscribers):
            if sub.include_live:
                sub.queue.put_nowait(payload)
        return payload

    def set_live_stage(
        self,
        stage: str,
        *,
        tool_name: str = "",
        request_index: int | None = None,
    ) -> None:
        """Update in-memory live stage and notify opt-in live subscribers."""
        req_idx = (
            self.live_request_index if request_index is None else int(request_index)
        )
        if stage != self.live_stage or req_idx != self.live_request_index:
            self.live_stage_since = _utc_now()
        self.live_stage = stage
        self.live_stage_tool = tool_name
        self.live_request_index = req_idx
        self.publish_live_event(
            {
                "ts": _utc_now(),
                "event_type": "TurnStage",
                "stage": stage,
                "tool_name": tool_name,
                "request_index": req_idx,
                "since": self.live_stage_since,
            }
        )

    def clear_live_state(self) -> None:
        """Clear in-memory ephemeral streaming state between requests/turns."""
        self.live_stage = ""
        self.live_stage_tool = ""
        self.live_stage_since = ""
        self.live_text = ""
        self.live_thinking = ""
        self.live_thinking_started_at = 0.0
        self.live_tool_outputs.clear()

    def close_subscribers(self) -> None:
        """Signal end-of-stream to all attached SSE subscribers."""
        for sub in list(self.subscribers):
            sub.queue.put_nowait(None)
        self.subscribers.clear()

    def queued_list(self) -> list[dict[str, Any]]:
        return [q.to_dict() for q in self.queued_prompts]

    def pending_steers_list(self) -> list[dict[str, str]]:
        return [
            {"steer_id": s.steer_id, "text": s.text}
            for s in self.runner.pending_steers()
        ]

    def record_event(self, event: dict[str, Any]) -> None:
        event["seq"] = self.next_seq
        self.next_seq += 1
        self.events.append(event)
        if len(self.events) > MAX_SESSION_EVENTS:
            del self.events[: len(self.events) - MAX_SESSION_EVENTS]

    def current_context_tokens(self) -> int:
        history = self.runner.agent.message_history
        return (
            estimate_tokens(from_pydantic_messages(history))
            + self.runner.agent.measured_overhead_tokens()
            if history
            else 0
        )

    def current_context_window(self) -> int:
        return context_window_for_model(
            self.runner.agent.model_spec,
            context_window_override=self.runner.agent.context_window,
        )

    @property
    def has_workspace(self) -> bool:
        return self.workspace_root is not None

    def to_info(self, *, stripped_parts: int = 0) -> SessionInfo:
        has_ws = self.workspace_root is not None
        project_approval_info: dict[str, Any] | None = None
        if (
            has_ws
            and self.workspace_root is not None
            and self.mcp_session is not None
            and self.mcp_session.has_pending_project_approval
            and self.mcp_session.project_config_path is not None
            and self.mcp_session.project_config_path.is_file()
        ):
            project_approval_info = build_project_approval_summary(
                self.mcp_session.project_config_path,
                self.workspace_root,
            ).to_dict()
        project_root = (
            str(self.worktree_repo_root)
            if self.worktree_repo_root is not None
            else (str(self.workspace_root) if self.workspace_root is not None else "")
        )
        return SessionInfo(
            session_id=self.session_id,
            title=self.title,
            title_user_set=self.title_user_set,
            agent_name=self.runner.agent.agent_name,
            model_spec=self.runner.agent.model_spec,
            pending_model_spec=self.pending_model_spec,
            sandbox=self.sandbox_type,
            has_workspace=has_ws,
            workspace_root=str(self.workspace_root)
            if self.workspace_root is not None
            else "",
            project_root=project_root,
            workspace_missing=(
                not self.workspace_root.is_dir()
                if self.workspace_root is not None
                else False
            ),
            use_worktree=self.worktree_path is not None,
            worktree_branch=self.worktree_branch,
            worktree_note=self.worktree_note,
            permission_mode=self.runner.agent.policy.mode,
            auto_approve=self.runner.agent.policy.auto_approve,
            status=self.status,
            plan_mode=self.runner.agent.policy.plan_mode,
            approved_plan=self.runner.agent.approved_plan,
            turns=self.turns,
            input_tokens=self.input_tokens,
            output_tokens=self.output_tokens,
            cache_read_tokens=self.cache_read_tokens,
            cache_write_tokens=self.cache_write_tokens,
            cache_ttl=self.runner.agent.cache_ttl,
            cache_hit_pct=format_cache_hit_pct(
                self.input_tokens,
                self.cache_read_tokens,
                cache_write_tokens=self.cache_write_tokens,
                model_spec=self.runner.agent.model_spec,
            ),
            requests=self.requests,
            context_tokens=self.current_context_tokens(),
            context_window=self.current_context_window(),
            compactions=self.compactions,
            stripped_parts=stripped_parts,
            checkpoints=list(self.checkpoints),
            queued_prompts=self.queued_list(),
            pending_steers=self.pending_steers_list(),
            mcp_servers=(
                [s.to_dict() for s in self.mcp_session.status()]
                if self.mcp_session is not None
                else []
            ),
            project_mcp_approval=project_approval_info,
            project_lsp_approval=(
                build_project_lsp_approval_info(
                    self.workspace_root,
                    is_docker_sandbox=(self.sandbox_type == "docker"),
                )
                if self.workspace_root is not None
                else None
            ),
            verify_enabled=self.runner.verify_enabled if has_ws else False,
            verify_status=(
                format_verify_status_line(
                    self.workspace_root,
                    explicit_command=self.runner.verify_command,
                    enabled=self.runner.verify_enabled,
                    store_path=self.runner.verify_approvals_path,
                )
                if self.workspace_root is not None
                else "No folder attached"
            ),
            todos=[item.model_dump() for item in self.runner.todos],
            budget=self.runner.budget_tracker.snapshot(),
            created_at=self.created_at,
            updated_at=self.updated_at,
        )


AgentBuilder = Callable[..., CodingAgent]


DEFAULT_SSE_KEEPALIVE_SECONDS: float = 5.0
DEFAULT_LIVE_TEXT_FLUSH_SECONDS: float = 0.1
DEFAULT_LIVE_OUTPUT_FLUSH_SECONDS: float = 0.12
MAX_LIVE_OUTPUT_TAIL_CHARS: int = 16_384


def _trim_live_output_tail(
    text: str, max_chars: int = MAX_LIVE_OUTPUT_TAIL_CHARS
) -> str:
    """Keep only the newest ``max_chars`` of live command output in memory."""
    if len(text) <= max_chars:
        return text
    trimmed = text[-max_chars:]
    nl = trimmed.find("\n")
    if 0 <= nl < max_chars // 4:
        trimmed = trimmed[nl + 1 :]
    return trimmed


@dataclass
class _LiveToolOutputBuffer:
    """Per-command redaction & rate-limiting buffer for live run_bash output."""

    tool_call_id: str
    tool_name: str = "run_bash"
    stdout_redactor: StreamingSecretRedactor = field(
        default_factory=lambda: StreamingSecretRedactor(command_output=True)
    )
    stderr_redactor: StreamingSecretRedactor = field(
        default_factory=lambda: StreamingSecretRedactor(command_output=True)
    )
    pending_chunks: list[tuple[Literal["stdout", "stderr"], str]] = field(
        default_factory=list
    )
    pending_chars: int = 0
    last_flush_at: float = 0.0
    flush_timer: asyncio.Task[None] | None = None


SSE_RESPONSE_HEADERS: dict[str, str] = {
    "Cache-Control": "no-cache",
    "X-Accel-Buffering": "no",
}


def create_app(
    *,
    traces_dir: Path | None = None,
    outputs_dir: Path | None = None,
    agent_builder: AgentBuilder | None = None,
    api_token: str | None = None,
    allowed_origins: list[str] | None = None,
    allow_api_auto_approve: bool = False,
    default_model: str = DEFAULT_MODEL,
    default_model_explicit: bool | None = None,
    default_context_window: int | None = None,
    default_max_context_tokens: int | None = None,
    default_compaction_target: int | None = None,
    default_summarizer: HistorySummarizer | None = None,
    default_trace_summaries: bool = False,
    default_workspace_root: Path | None = None,
    static_ui_dir: Path | None = None,
    session_store: SessionStore | None = None,
    sessions_db_path: Path | None = None,
    tui_sessions_db_path: Path | None = None,
    telemetry_db_path: Path | None = None,
    provenance_db_path: Path | None = None,
    provenance_check: ProvenanceCheckSetting | None = None,
    project_command_store: ProjectCommandStore | None = None,
    acquire_db_lock: bool = True,
    session_locks: bool = False,
    mcp_config_path: Path | None = None,
    mcp_enabled: bool = True,
    mcp_client_overrides: Mapping[str, Any] | None = None,
    trace_sessions: bool = True,
    verify_command: str | None = None,
    verify_approvals_path: Path | None = None,
    max_turn_cost: float | None = None,
    max_session_cost: float | None = None,
    max_turn_tokens: int | None = None,
    max_session_tokens: int | None = None,
    cache_ttl: str | None = None,
    workspace_picker_fn: Callable[[Path | None], Any] | None = None,
    settings_path: Path | None = None,
    user_config_path: Path | None = None,
    user_env_path: Path | None = None,
    sse_keepalive_seconds: float = DEFAULT_SSE_KEEPALIVE_SECONDS,
    live_text_flush_seconds: float = DEFAULT_LIVE_TEXT_FLUSH_SECONDS,
    live_output_flush_seconds: float = DEFAULT_LIVE_OUTPUT_FLUSH_SECONDS,
    thinking_quiet_seconds: float = DEFAULT_THINKING_QUIET_SECONDS,
) -> FastAPI:
    """Create the local Maverick Control Plane FastAPI app."""
    keepalive_interval = max(0.01, float(sse_keepalive_seconds))
    live_flush_interval = max(0.0, float(live_text_flush_seconds))
    live_output_flush_interval = max(0.0, float(live_output_flush_seconds))
    thinking_quiet_interval = max(0.0, float(thinking_quiet_seconds))
    sessions: dict[str, _ManagedSession] = {}
    active_swarm_runs = 0
    active_eval_runs = 0
    hydrating_locks: dict[str, asyncio.Lock] = {}
    workspace_pick_lock = asyncio.Lock()
    mcp_warnings_shown: set[str] = set()
    resolved_settings_path = (
        settings_path or default_user_settings_path()
    ).expanduser()
    resolved_user_config_path = (
        user_config_path or default_user_config_path()
    ).expanduser()
    resolved_user_env_path = (user_env_path or default_user_env_path()).expanduser()
    session_only_env_keys: set[str] = set()
    cli_model_explicit = (
        default_model_explicit
        if default_model_explicit is not None
        else bool(default_model and default_model != DEFAULT_MODEL)
    )
    cached_local_models: dict[str, list[str]] = {"ollama": [], "lmstudio": []}
    cmd_store: ProjectCommandStore = (
        project_command_store
        if project_command_store is not None
        else ProjectCommandStore()
    )
    provenance_store: ProvenanceStore | None = None
    try:
        provenance_store = ProvenanceStore(provenance_db_path)
        provenance_store.prune_older_than()
    except Exception:  # noqa: BLE001
        provenance_store = None

    def _make_provenance_tracker(
        session_id: str, workspace_root: Path
    ) -> ProvenanceTracker:
        return ProvenanceTracker(
            surface="web",
            session_id=session_id,
            workspace_root=workspace_root,
            store=provenance_store,
        )

    def _make_budget_tracker(
        workspace_root: Path | None,
        *,
        seed_surface: str | None = None,
        seed_session_id: str | None = None,
        cache_ttl: str = "5m",
    ) -> BudgetTracker:
        resolved = load_budget_config(
            workspace_root=workspace_root,
            cli_max_turn_cost=max_turn_cost,
            cli_max_session_cost=max_session_cost,
            cli_max_turn_tokens=max_turn_tokens,
            cli_max_session_tokens=max_session_tokens,
        )
        tracker = BudgetTracker(
            resolved.limits,
            project_limits=resolved.project_limits,
            warnings=resolved.warnings,
            cache_ttl=cache_ttl,
        )
        if seed_session_id:
            s_cost, s_tok, s_priced, s_warn = get_session_usage_totals(
                seed_surface or "web",
                seed_session_id,
                db_path=resolved_telemetry_db_path,
                traces_dir=traces_roots[0],
                refresh=True,
            )
            tracker.seed_session_totals(
                cost_usd=s_cost,
                tokens=s_tok,
                has_priced_calls=s_priced,
                warning=s_warn,
            )
        return tracker

    def _emit_mcp_warnings(cfg: Any) -> None:
        for warning in format_mcp_config_warnings(cfg):
            if warning not in mcp_warnings_shown:
                mcp_warnings_shown.add(warning)
                print(f"[warning] {warning}", file=sys.stderr)

    def _release_all_session_locks() -> None:
        for managed in list(sessions.values()):
            if managed.session_lock is not None:
                managed.session_lock.release()
                managed.session_lock = None

    def _cancel_active_turn(
        sess: _ManagedSession,
        *,
        reason: Literal["cancelled", "interrupted"],
    ) -> bool:
        if not sess.cancel_reason or (
            sess.cancel_reason == "interrupted" and reason == "cancelled"
        ):
            sess.cancel_reason = reason
        for fut in list(sess.pending_approvals.values()):
            if not fut.done():
                fut.cancel()
        for in_fut in list(sess.pending_inputs.values()):
            if not in_fut.done():
                in_fut.cancel()
        # F178: never cancel a turn a second time or once it has started its final
        # checkpoint + session save, so shutdown or double-Stop cannot abort the save.
        if sess.finalizing_turn or sess.turn_cancel_requested:
            return False
        sess.turn_cancel_requested = True
        if sess.active_turn_task is not None and not sess.active_turn_task.done():
            sess.active_turn_task.cancel()
        return sess.runner.agent.sandbox.cancel_running()

    server_loop: asyncio.AbstractEventLoop | None = None
    shutting_down = False
    shutdown_lock = threading.Lock()
    shutdown_scheduled = False
    shutdown_wait_task: asyncio.Task[None] | None = None

    async def _stop_and_await_session_turn(
        sess: _ManagedSession, *, timeout: float = 5.0
    ) -> None:
        """Cancel an active server-owned turn (e.g. on delete/reset) and wait for cleanup."""
        if not (
            sess.active_turn
            or (sess.producer_task is not None and not sess.producer_task.done())
        ):
            return
        waiting_steers = sess.runner.drain_undelivered_steers()
        if waiting_steers and sess.tracer is not None:
            for s_txt in waiting_steers:
                sess.tracer.log_event(SteerReturned(text=s_txt, reason="cancelled"))
        new_returned = [
            *waiting_steers,
            *(q.prompt for q in sess.queued_prompts),
        ]
        if new_returned:
            sess.returned_messages_on_cancel.extend(new_returned)
        sess.queued_prompts.clear()
        _cancel_active_turn(sess, reason="cancelled")
        prod = sess.producer_task
        if prod is not None and not prod.done():
            with suppress(Exception):
                await asyncio.wait({prod}, timeout=timeout)
        sess.close_subscribers()

    async def _cancel_all_active_sessions() -> None:
        nonlocal shutting_down
        shutting_down = True
        active_producers: list[asyncio.Task[None]] = []
        for managed in list(sessions.values()):
            if managed.active_turn or (
                managed.producer_task is not None and not managed.producer_task.done()
            ):
                if not managed.turn_cancel_requested and not managed.finalizing_turn:
                    waiting_steers = managed.runner.drain_undelivered_steers()
                    if waiting_steers and managed.tracer is not None:
                        for s_txt in waiting_steers:
                            managed.tracer.log_event(
                                SteerReturned(text=s_txt, reason="cancelled")
                            )
                    new_returned = [
                        *waiting_steers,
                        *(q.prompt for q in managed.queued_prompts),
                    ]
                    if new_returned:
                        managed.returned_messages_on_cancel.extend(new_returned)
                    managed.queued_prompts.clear()
                _cancel_active_turn(managed, reason="cancelled")
                if (
                    managed.producer_task is not None
                    and not managed.producer_task.done()
                ):
                    active_producers.append(managed.producer_task)
            else:
                with suppress(Exception):
                    managed.runner.agent.sandbox.cancel_running()
        if active_producers:
            with suppress(Exception):
                await asyncio.wait(active_producers, timeout=4.0)
        for managed in list(sessions.values()):
            managed.close_subscribers()

    def _begin_graceful_shutdown() -> None:
        nonlocal shutting_down, shutdown_scheduled
        with shutdown_lock:
            shutting_down = True
            if shutdown_scheduled:
                return
            shutdown_scheduled = True
            loop = server_loop
        # Kill any running shell subprocesses right away, even before the loop ticks.
        for managed in list(sessions.values()):
            with suppress(Exception):
                managed.runner.agent.sandbox.cancel_running()
        if loop is not None and not loop.is_closed():

            def _schedule() -> None:
                nonlocal shutdown_wait_task
                if shutdown_wait_task is None or shutdown_wait_task.done():
                    shutdown_wait_task = asyncio.create_task(
                        _cancel_all_active_sessions()
                    )

            with suppress(RuntimeError):
                loop.call_soon_threadsafe(_schedule)

    @asynccontextmanager
    async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
        nonlocal server_loop
        server_loop = asyncio.get_running_loop()
        try:
            yield
        finally:
            terminate_active_folder_pickers()
            if shutdown_wait_task is not None and not shutdown_wait_task.done():
                with suppress(Exception):
                    await shutdown_wait_task
            await _cancel_all_active_sessions()
            for managed in list(sessions.values()):
                if managed.mcp_session is not None:
                    with suppress(Exception):
                        await managed.mcp_session.aclose()
                with suppress(Exception):
                    await managed.runner.agent.aclose()
                if managed.session_lock is not None:
                    managed.session_lock.release()
                    managed.session_lock = None

    try:
        app_version = _package_version("maverick-harness")
    except PackageNotFoundError:
        app_version = "0.0.0+unknown"

    app = FastAPI(
        title="Maverick Harness Control Plane",
        version=app_version,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
        lifespan=_lifespan,
    )
    token = api_token or os.getenv("MAVERICK_API_TOKEN") or secrets.token_urlsafe(32)
    app.state.api_token = token

    if allowed_origins is not None:
        origins = [o.strip() for o in allowed_origins if o.strip()]
    else:
        cors_raw = os.getenv(
            "MAVERICK_CORS_ORIGINS",
            "http://localhost:5173,http://127.0.0.1:5173,http://localhost:8080,http://127.0.0.1:8080,http://localhost:3000,http://127.0.0.1:3000",
        )
        origins = [o.strip() for o in cors_raw.split(",") if o.strip()]

    @app.middleware("http")
    async def _security_middleware(request: Request, call_next: Any) -> Any:
        host = _extract_hostname(request.headers.get("host", ""))
        if host not in ALLOWED_HOSTS:
            return JSONResponse(
                status_code=403,
                content={"detail": f"Forbidden Host header: '{host}'."},
            )

        if request.url.path.startswith("/api/") and request.method != "OPTIONS":
            auth = request.headers.get("authorization", "")
            scheme, _, provided = auth.partition(" ")
            if scheme.lower() != "bearer" or not secrets.compare_digest(
                provided, token
            ):
                return JSONResponse(
                    status_code=401,
                    content={"detail": "Missing or invalid Bearer token."},
                )

        return await call_next(request)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type"],
    )

    effective_db_lock = acquire_db_lock and not session_locks
    store = session_store or SessionStore(
        db_path=sessions_db_path,
        exclusive_lock=effective_db_lock,
        shared_lock=session_locks,
    )
    if session_store is not None:
        if effective_db_lock:
            store.acquire_lock(shared=False)
        elif session_locks:
            store.acquire_lock(shared=True)
    session_lock_mgr: SessionLockManager | None = (
        SessionLockManager(session_locks_dir_for_db(store.db_path))
        if session_locks
        else None
    )
    app.state.session_store = store
    app.state.session_locks = session_locks
    app.state.session_lock_manager = session_lock_mgr
    app.state.release_all_session_locks = _release_all_session_locks
    app.state.begin_graceful_shutdown = _begin_graceful_shutdown
    app.state.api_version = API_VERSION
    app.state.app_version = app_version
    app.state.hydrating_locks = hydrating_locks
    app.state.mcp_config_path = mcp_config_path
    app.state.mcp_enabled = mcp_enabled
    resolved_outputs_dir = (
        outputs_dir.expanduser().resolve()
        if outputs_dir is not None
        else default_outputs_dir().resolve()
    )
    app.state.outputs_dir = resolved_outputs_dir
    resolved_telemetry_db_path = (
        telemetry_db_path.expanduser().resolve()
        if telemetry_db_path is not None
        else default_telemetry_db_path().resolve()
    )
    app.state.telemetry_db_path = resolved_telemetry_db_path
    if trace_sessions:
        try:
            prune_old_output_dirs(resolved_outputs_dir)
        except OSError:
            pass
    # Mark any turns interrupted by an unclean shutdown/crash before this server started.
    # In shared per-session lock mode, skip sessions actively locked by another window.
    for _crashed in store.list_sessions():
        if _crashed.status in {"running", "awaiting_approval"}:
            if session_lock_mgr is not None and session_lock_mgr.is_locked(
                _crashed.session_id
            ):
                continue
            _crashed_events = store.load_events(_crashed.session_id)
            _dropped_queue = _extract_dropped_queue(_crashed_events)
            _max_seq = store.max_event_seq(_crashed.session_id)
            _stop_event: dict[str, Any] = {
                "ts": _utc_now(),
                "event_type": "TurnStopped",
                "reason": "server_restarted",
                "seq": _max_seq + 1,
            }
            if _dropped_queue:
                _stop_event["dropped_queue"] = _dropped_queue
            store.append_event(
                _crashed.session_id,
                redact_structure(_stop_event),
                max_events=MAX_SESSION_EVENTS,
            )
            _crashed.status = "idle"
            store.save_session(_crashed)
    if traces_dir is not None:
        traces_roots = [traces_dir.resolve()]
    else:
        raw_roots = [
            default_traces_dir().resolve(),
            (Path.cwd() / "traces").resolve(),
        ]
        traces_roots = list(dict.fromkeys(raw_roots))
    server_workspace_root = (default_workspace_root or Path.cwd()).resolve()
    # Emit any MCP config file warnings once at startup (never fatal).
    _emit_mcp_warnings(
        resolve_mcp_config(
            workspace_root=server_workspace_root,
            mcp_config_path=mcp_config_path,
            mcp_enabled=mcp_enabled,
        )
    )
    builder = agent_builder or build_agent_from_spec

    def _builder_accepts_kwarg(name: str) -> bool:
        try:
            params = inspect.signature(builder).parameters
        except (TypeError, ValueError):
            return False
        return name in params or any(
            p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
        )

    def _build_session_agent(
        agent_name: str,
        *,
        mcp_session: McpSession | None = None,
        cache_ttl: str | None = None,
        system_prompt_override: str | None = None,
        catalog: dict[str, Any] | None = None,
        model_override_explicit: bool | None = None,
        no_workspace: bool = False,
        **kwargs: Any,
    ) -> CodingAgent:
        extra: dict[str, Any] = {}
        if mcp_session is not None and _builder_accepts_kwarg("mcp_session"):
            extra["mcp_session"] = mcp_session
        if cache_ttl is not None and _builder_accepts_kwarg("cache_ttl"):
            extra["cache_ttl"] = cache_ttl
        if system_prompt_override is not None and _builder_accepts_kwarg(
            "system_prompt_override"
        ):
            extra["system_prompt_override"] = system_prompt_override
        if catalog is not None and _builder_accepts_kwarg("catalog"):
            extra["catalog"] = catalog
        if model_override_explicit is not None and _builder_accepts_kwarg(
            "model_override_explicit"
        ):
            extra["model_override_explicit"] = model_override_explicit
        if no_workspace and _builder_accepts_kwarg("no_workspace"):
            extra["no_workspace"] = True
        return builder(agent_name, **extra, **kwargs)

    def _make_session_tracer(
        *,
        agent_name: str,
        session_id: str,
        existing_trace_path: str = "",
    ) -> TraceLogger | None:
        return resolve_session_tracer(
            "web",
            agent_name=agent_name,
            session_id=session_id,
            traces_root=traces_roots[0],
            existing_trace_path=existing_trace_path,
            enabled=trace_sessions,
        )

    def _persist_session(
        sess: _ManagedSession,
        *,
        conversation_override: list[ModelMessage] | None = None,
        touch_updated_at: bool = False,
    ) -> None:
        mode = sess.runner.agent.policy.mode
        history = (
            conversation_override
            if conversation_override is not None
            else sess.runner.agent.message_history
        )
        # F144: only starting or finishing a turn updates `updated_at` so renaming a chat
        # or changing its settings keeps its position in the chat list.
        if touch_updated_at or not sess.updated_at:
            sess.updated_at = _utc_now()
        updated_ts = sess.updated_at
        store.save_session(
            StoredSession(
                session_id=sess.session_id,
                title=sess.title,
                title_user_set=sess.title_user_set,
                agent_name=sess.runner.agent.agent_name,
                model_spec=sess.runner.agent.model_spec,
                sandbox_type=sess.sandbox_type,
                workspace_root=(
                    str(sess.workspace_root) if sess.workspace_root is not None else ""
                ),
                has_workspace=sess.has_workspace,
                worktree_path=str(sess.worktree_path) if sess.worktree_path else "",
                worktree_repo_root=(
                    str(sess.worktree_repo_root) if sess.worktree_repo_root else ""
                ),
                worktree_branch=sess.worktree_branch,
                permission_mode=mode,
                auto_approve=mode == "full_access",
                max_steps=sess.max_steps_override,
                context_window=sess.context_window,
                max_context_tokens=sess.max_context_tokens,
                compaction_target_tokens=sess.compaction_target_tokens,
                trace_summaries=bool(sess.trace_summaries),
                trace_path=str(sess.tracer.path) if sess.tracer is not None else "",
                system_prompt=sess.runner.agent._instructions,
                cache_ttl=sess.runner.agent.cache_ttl,
                last_request_at=sess.runner.last_request_at,
                turns=sess.turns,
                input_tokens=sess.input_tokens,
                output_tokens=sess.output_tokens,
                cache_read_tokens=sess.cache_read_tokens,
                requests=sess.requests,
                compactions=sess.compactions,
                context_tokens=sess.current_context_tokens(),
                status=sess.status,
                plan_mode=sess.runner.agent.policy.plan_mode,
                pre_plan_mode=sess.runner.agent.policy.pre_plan_mode or "",
                approved_plan=sess.runner.agent.approved_plan,
                conversation_json=serialize_messages(history),
                created_at=sess.created_at,
                updated_at=updated_ts,
            )
        )

    def _record_and_persist_event(
        sess: _ManagedSession, event: dict[str, Any]
    ) -> dict[str, Any]:
        redacted = redact_structure(event)
        if not isinstance(redacted, dict):
            redacted = dict(event)
        sess.record_event(redacted)
        store.append_event(sess.session_id, redacted, max_events=MAX_SESSION_EVENTS)
        return redacted

    async def _record_checkpoint(sess: _ManagedSession, turn: int) -> None:
        if sess.workspace_root is None:
            return
        try:
            cp = await asyncio.to_thread(
                create_checkpoint, sess.workspace_root, sess.session_id, turn
            )
        except (CheckpointError, ValueError, OSError, subprocess.SubprocessError):
            return
        if cp is None:
            return
        store.save_checkpoint(
            StoredCheckpoint(
                session_id=sess.session_id,
                turn=turn,
                commit_sha=cp.commit_sha,
                event_count=sess.next_seq - 1,
                conversation_json=serialize_messages(sess.runner.agent.message_history),
                input_tokens=sess.input_tokens,
                output_tokens=sess.output_tokens,
                cache_read_tokens=sess.cache_read_tokens,
                requests=sess.requests,
                compactions=sess.compactions,
            )
        )
        sess.checkpoints = [c.turn for c in store.list_checkpoints(sess.session_id)]

    async def _record_turn_start(sess: _ManagedSession, turn: int) -> bool:
        if sess.workspace_root is None:
            return False
        try:
            cp = await asyncio.to_thread(
                create_turn_start, sess.workspace_root, sess.session_id, turn
            )
        except (CheckpointError, ValueError, OSError, subprocess.SubprocessError):
            return False
        return cp is not None

    async def _delete_turn_start_safe(sess: _ManagedSession, turn: int) -> None:
        if sess.workspace_root is None:
            return
        try:
            await asyncio.to_thread(
                delete_turn_start, sess.workspace_root, sess.session_id, turn
            )
        except (CheckpointError, ValueError, OSError, subprocess.SubprocessError):
            pass

    def _effective_stored_mode(stored: StoredSession) -> PermissionMode:
        if stored.permission_mode == "full_access" or stored.auto_approve:
            return "full_access" if allow_api_auto_approve else "supervised"
        return stored.permission_mode

    def _stored_to_info(
        stored: StoredSession, *, locked_by_other: bool = False
    ) -> SessionInfo:
        status: Literal[
            "idle", "running", "awaiting_approval", "awaiting_input", "error"
        ] = (
            stored.status
            if locked_by_other
            else (
                "idle"
                if stored.status in {"running", "awaiting_approval", "awaiting_input"}
                else stored.status
            )
        )
        effective_mode = _effective_stored_mode(stored)
        has_ws = bool(stored.has_workspace)
        stored_ws = stored.workspace_root if has_ws else ""
        stored_project = (stored.worktree_repo_root or stored_ws) if has_ws else ""
        ws_missing = False
        if has_ws and stored_ws:
            try:
                ws_missing = not Path(stored_ws).expanduser().is_dir()
            except OSError:
                ws_missing = True
        return SessionInfo(
            session_id=stored.session_id,
            title=stored.title,
            title_user_set=stored.title_user_set,
            agent_name=stored.agent_name,
            model_spec=stored.model_spec,
            sandbox=stored.sandbox_type,
            has_workspace=has_ws,
            workspace_root=stored_ws,
            project_root=stored_project,
            workspace_missing=ws_missing,
            use_worktree=bool(stored.worktree_path),
            worktree_branch=stored.worktree_branch,
            permission_mode=effective_mode,
            auto_approve=effective_mode == "full_access",
            status=status,
            plan_mode=stored.plan_mode,
            approved_plan=stored.approved_plan,
            turns=stored.turns,
            input_tokens=stored.input_tokens,
            output_tokens=stored.output_tokens,
            cache_read_tokens=stored.cache_read_tokens,
            cache_ttl=stored.cache_ttl or "1h",
            cache_hit_pct=format_cache_hit_pct(
                stored.input_tokens,
                stored.cache_read_tokens,
                model_spec=stored.model_spec,
            ),
            requests=stored.requests,
            context_tokens=stored.context_tokens,
            context_window=context_window_for_model(
                stored.model_spec,
                context_window_override=stored.context_window,
            ),
            compactions=stored.compactions,
            stripped_parts=0,
            checkpoints=[c.turn for c in store.list_checkpoints(stored.session_id)],
            locked_by_other=locked_by_other,
            created_at=stored.created_at,
            updated_at=stored.updated_at or stored.created_at,
        )

    def _resolve_workspace_root(raw: str | None) -> Path:
        target: str | Path = (
            raw.strip() if (raw and raw.strip()) else server_workspace_root
        )
        try:
            return validate_workspace_root(target)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e

    def _make_sandbox(
        sandbox_type: Literal["local", "docker"], workspace_root: Path
    ) -> SandboxBackend:
        return (
            DockerSandbox(workspace_root=workspace_root, image=DEFAULT_DOCKER_IMAGE)
            if sandbox_type == "docker"
            else LocalSandbox(workspace_root=workspace_root)
        )

    def _make_async_approver(
        session_ref: list[_ManagedSession],
    ) -> Callable[..., Any]:
        async def approve(
            tool_name: str,
            args: dict[str, Any],
            *,
            policy_result: PolicyResult | None = None,
            return_decision: bool = False,
        ) -> bool | ApprovalReply:
            if not session_ref:
                denied_reply = ApprovalReply(decision="deny", decided_by="user_web")
                return denied_reply if return_decision else False
            sess = session_ref[0]
            call_id = f"appr_{uuid.uuid4().hex[:10]}"
            policy = sess.runner.agent.policy
            eval_res = (
                policy_result
                if policy_result is not None
                else policy.evaluate_detailed(tool_name, args)
            )
            record: dict[str, Any] = {
                "event_type": "ApprovalRequired",
                "ts": _utc_now(),
                "call_id": call_id,
                "tool_name": tool_name,
                "args": args,
                "reason": eval_res.reason
                or f"Tool '{tool_name}' requires user approval.",
                "risk_class": eval_res.risk_class.value,
                "hard_floor": eval_res.once_only,
                "once_only": eval_res.once_only,
                "policy_source": eval_res.source,
            }
            if tool_name == "run_bash" and sess.workspace_root is not None:
                raw_cmd = str(args.get("command", ""))
                raw_wd_val = args.get("workdir")
                raw_wd = (
                    raw_wd_val.strip()
                    if isinstance(raw_wd_val, str) and raw_wd_val.strip()
                    else "."
                )
                if command_can_delete_files(raw_cmd):
                    record["command_deletes_files"] = True
                cwd_rel = normalize_cwd_rel(sess.workspace_root, raw_wd)
                # Always expose command_cwd (including for once-only commands);
                # show the folder as given when it lies outside the project.
                record["command_cwd"] = cwd_rel if cwd_rel is not None else raw_wd
                if not eval_res.once_only:
                    cmd_eligible, _elig_reason = is_always_allow_eligible(raw_cmd)
                    proj_root = resolve_project_root(sess.workspace_root)
                    record["always_allow_eligible"] = bool(
                        cmd_eligible and cwd_rel is not None
                    )
                    git_view_ok, _git_view_reason = is_git_viewing_command_eligible(
                        raw_cmd,
                        workspace_root=sess.workspace_root,
                        workdir=raw_wd,
                    )
                    record["git_viewing_session_eligible"] = bool(
                        git_view_ok
                        and policy.allow_project_commands
                        and not policy.allow_git_viewing_session
                    )
                    record["project_root"] = str(proj_root)
                    record["project_name"] = proj_root.name or str(proj_root)
            if eval_res.provenance_matches:
                record["provenance"] = [
                    m.to_dict() for m in eval_res.provenance_matches
                ]
            # Build the edit preview BEFORE registering the pending approval or changing
            # session status so cancellation during preview generation leaves no stale
            # pending request and emits no ApprovalResolved for an unshown prompt.
            if (
                tool_name in {"write_file", "edit_file"}
                and sess.workspace_root is not None
            ):
                preview = await asyncio.to_thread(
                    build_file_edit_preview,
                    tool_name,
                    args,
                    workspace_root=sess.workspace_root,
                    allow_outside_workspace=policy.container_mode,
                )
                if preview is not None:
                    record["preview"] = preview
            loop = asyncio.get_running_loop()
            fut: asyncio.Future[ApprovalReply] = loop.create_future()
            published_approval = False
            sess.pending_approvals[call_id] = fut
            sess.pending_approval_results[call_id] = eval_res
            sess.pending_approval_args[call_id] = (tool_name, dict(args))
            sess.status = "awaiting_approval"
            try:
                redacted_record = _record_and_persist_event(sess, record)
                sess.publish_event(redacted_record)
                published_approval = True
                sess.set_live_stage("waiting", tool_name=tool_name)
                _persist_session(
                    sess,
                    conversation_override=(
                        sess.runner.live_messages or sess.runner.agent.message_history
                    ),
                )
                reply = await fut
                return reply if return_decision else bool(reply)
            finally:
                sess.pending_approvals.pop(call_id, None)
                sess.pending_approval_results.pop(call_id, None)
                sess.pending_approval_args.pop(call_id, None)
                if published_approval and (not fut.done() or fut.cancelled()):
                    resolved_rec = {
                        "ts": _utc_now(),
                        "event_type": "ApprovalResolved",
                        "call_id": call_id,
                        "decision": "deny",
                    }
                    redacted_resolved = _record_and_persist_event(sess, resolved_rec)
                    sess.publish_event(redacted_resolved)
                if sess.status == "awaiting_approval" and not sess.pending_approvals:
                    sess.status = "running"
                if (
                    sess.active_turn
                    and not sess.pending_approvals
                    and not sess.pending_inputs
                ):
                    sess.set_live_stage("running_step")

        return approve

    def _make_async_human_input_handler(
        session_ref: list[_ManagedSession],
    ) -> HumanInputHandler:
        async def handle_input(req: HumanInputRequest) -> HumanInputResponse:
            if not session_ref:
                return HumanInputResponse(cancelled=True, answered_by="user_web")
            sess = session_ref[0]
            loop = asyncio.get_running_loop()
            fut: asyncio.Future[HumanInputResponse] = loop.create_future()
            sess.pending_inputs[req.request_id] = fut
            sess.pending_input_requests[req.request_id] = req
            sess.status = "awaiting_input"
            sess.set_live_stage("waiting")
            _persist_session(
                sess,
                conversation_override=(
                    sess.runner.live_messages or sess.runner.agent.message_history
                ),
            )
            try:
                return await fut
            finally:
                sess.pending_inputs.pop(req.request_id, None)
                sess.pending_input_requests.pop(req.request_id, None)
                if sess.status == "awaiting_input":
                    sess.status = "running"
                if (
                    sess.active_turn
                    and not sess.pending_approvals
                    and not sess.pending_inputs
                ):
                    sess.set_live_stage("running_step")

        return handle_input

    async def _hydrate_session(stored: StoredSession) -> _ManagedSession:
        sess_lock: SessionLock | None = None
        if session_lock_mgr is not None:
            try:
                sess_lock = session_lock_mgr.acquire(stored.session_id)
            except SessionLockedError as e:
                raise HTTPException(status_code=409, detail=str(e)) from e
        is_folderless = not stored.has_workspace
        session_root: Path | None = None
        if not is_folderless:
            raw_root = Path(stored.workspace_root).expanduser().resolve()
            if not raw_root.is_dir():
                if sess_lock is not None:
                    sess_lock.release()
                raise HTTPException(
                    status_code=400,
                    detail=(
                        f"This chat's folder no longer exists: '{stored.workspace_root}'. "
                        "Start a new session in an existing folder."
                    ),
                )
            if raw_root == server_workspace_root and server_workspace_root.is_dir():
                session_root = server_workspace_root
            else:
                try:
                    session_root = validate_workspace_root(stored.workspace_root)
                except ValueError as e:
                    if sess_lock is not None:
                        sess_lock.release()
                    raise HTTPException(
                        status_code=400,
                        detail=f"Saved session workspace_root is unavailable: {e}",
                    ) from e
        session_ref: list[_ManagedSession] = []
        effective_mode = _effective_stored_mode(stored)
        if is_folderless or session_root is None:
            policy = build_policy(
                mode=effective_mode,
                sandbox_type="docker" if stored.sandbox_type == "docker" else "local",
                workspace_root=None,
                load_project_file=False,
                provenance_check=provenance_check,
                provenance_tracker=None,
                project_command_store=None,
                allow_project_commands=False,
            )
        else:
            policy = build_policy(
                mode=effective_mode,
                sandbox_type="docker" if stored.sandbox_type == "docker" else "local",
                workspace_root=session_root,
                provenance_check=provenance_check,
                provenance_tracker=_make_provenance_tracker(
                    stored.session_id, session_root
                ),
                project_command_store=cmd_store,
            )
        if stored.plan_mode:
            policy.plan_mode = True
            policy.pre_plan_mode = None
        sandbox: SandboxBackend = (
            NoWorkspaceSandbox()
            if (is_folderless or session_root is None)
            else _make_sandbox(stored.sandbox_type, session_root)
        )
        approver_cb = _make_async_approver(session_ref)
        mcp_session: McpSession | None = None
        if not is_folderless and session_root is not None:
            mcp_cfg = resolve_mcp_config(
                workspace_root=session_root,
                mcp_config_path=mcp_config_path,
                mcp_enabled=mcp_enabled,
            )
            _emit_mcp_warnings(mcp_cfg)
            proj_approval: ApprovalState | None = approval_state_for_config(
                mcp_cfg, session_root
            )
            mcp_session = McpSession.from_config(
                mcp_cfg,
                policy=policy,
                approver=approver_cb,
                project_approval=proj_approval,
                interactive_project_approval=True,
                client_overrides=mcp_client_overrides,
            )
            await mcp_session.connect()
        effective_cache_ttl = resolve_cache_ttl(
            "web", cli_override=cache_ttl, workspace_root=session_root
        )
        resumed_ts = stored.last_request_at or stored.updated_at
        resumed_prompt = resolve_resumed_system_prompt(
            stored.system_prompt,
            resumed_ts,
            cache_ttl=effective_cache_ttl,
        )
        try:
            agent = _build_session_agent(
                stored.agent_name,
                model_spec=stored.model_spec,
                max_steps_override=stored.max_steps,
                policy=policy,
                approver=approver_cb,
                sandbox=sandbox,
                workspace_root=session_root,
                no_workspace=is_folderless,
                autonomous=False,
                mcp_session=mcp_session,
                cache_ttl=effective_cache_ttl,
                system_prompt_override=resumed_prompt,
                model_override_explicit=True,
            )
        except (ValueError, RuntimeError) as e:
            if mcp_session is not None:
                await mcp_session.aclose()
            sandbox.close()
            if sess_lock is not None:
                sess_lock.release()
            raise HTTPException(status_code=400, detail=str(e)) from e

        agent.trace_summaries = stored.trace_summaries
        agent.approved_plan = stored.approved_plan
        agent.summarizer = _resolve_session_summarizer(session_root, agent.model_spec)
        if trace_sessions:
            agent.output_store.rebind_session_dir(
                session_outputs_dir(
                    "web", stored.session_id, base_dir=resolved_outputs_dir
                ),
                base_dir=resolved_outputs_dir,
            )
        agent.message_history = deserialize_messages(stored.conversation_json)
        restored_status: Literal[
            "idle", "running", "awaiting_approval", "awaiting_input", "error"
        ] = (
            "idle"
            if stored.status in {"running", "awaiting_approval", "awaiting_input"}
            else stored.status
        )
        loaded_events = store.load_events(stored.session_id)
        stored_checkpoints = store.list_checkpoints(stored.session_id)
        max_event_seq = store.max_event_seq(stored.session_id)
        max_cp_seq = max((c.event_count for c in stored_checkpoints), default=0)
        sess = _ManagedSession(
            session_id=stored.session_id,
            title=stored.title,
            title_user_set=stored.title_user_set,
            sandbox_type=stored.sandbox_type,
            max_steps_override=stored.max_steps,
            workspace_root=session_root,
            worktree_path=Path(stored.worktree_path) if stored.worktree_path else None,
            worktree_repo_root=(
                Path(stored.worktree_repo_root) if stored.worktree_repo_root else None
            ),
            worktree_branch=stored.worktree_branch,
            context_window=stored.context_window,
            max_context_tokens=stored.max_context_tokens,
            compaction_target_tokens=stored.compaction_target_tokens,
            trace_summaries=stored.trace_summaries,
            status=restored_status,
            turns=stored.turns,
            input_tokens=stored.input_tokens,
            output_tokens=stored.output_tokens,
            cache_read_tokens=stored.cache_read_tokens,
            requests=stored.requests,
            compactions=stored.compactions,
            created_at=stored.created_at or _utc_now(),
            updated_at=stored.updated_at or stored.created_at or _utc_now(),
            checkpoints=[c.turn for c in stored_checkpoints],
            events=loaded_events,
            next_seq=max(max_event_seq, max_cp_seq) + 1,
            runner=HarnessRunner(
                agent,
                max_context_tokens=stored.max_context_tokens,
                context_window=stored.context_window,
                compaction_target_tokens=stored.compaction_target_tokens,
                stream_text=True,
                emit_live_stages=True,
                thinking_quiet_seconds=thinking_quiet_interval,
                verify_command=None if is_folderless else verify_command,
                verify_enabled=not is_folderless,
                verify_approvals_path=verify_approvals_path,
                surface="web",
                session_id=stored.session_id,
                budget_tracker=_make_budget_tracker(
                    session_root,
                    seed_surface="web",
                    seed_session_id=stored.session_id,
                    cache_ttl=agent.cache_ttl,
                ),
                provider_health=GLOBAL_PROVIDER_HEALTH,
                human_input_handler=_make_async_human_input_handler(session_ref),
            ),
            mcp_session=mcp_session,
            tracer=_make_session_tracer(
                agent_name=agent.agent_name,
                session_id=stored.session_id,
                existing_trace_path=stored.trace_path,
            ),
            session_lock=sess_lock,
        )
        sess.runner.seed_resumed_cache(
            model_spec=stored.model_spec,
            agent_name=stored.agent_name,
            system_prompt=stored.system_prompt,
            cache_ttl=stored.cache_ttl,
            last_request_at=resumed_ts,
            had_prior_turns=stored.turns > 0,
        )
        session_ref.append(sess)
        sessions[stored.session_id] = sess
        # Expire any QuestionAsked events left open across a server restart
        answered_or_expired: set[str] = set()
        for ev in loaded_events:
            et = ev.get("event_type")
            rid = ev.get("request_id")
            if isinstance(rid, str) and rid:
                if et in {"QuestionAnswered", "QuestionExpired"}:
                    answered_or_expired.add(rid)
                if et == "QuestionAnswered":
                    sess.resolved_input_ids.add(rid)
                elif et == "QuestionExpired":
                    sess.expired_input_ids.add(rid)
        expired_any = False
        for ev in loaded_events:
            if ev.get("event_type") == "QuestionAsked":
                rid = ev.get("request_id")
                if isinstance(rid, str) and rid and rid not in answered_or_expired:
                    answered_or_expired.add(rid)
                    sess.expired_input_ids.add(rid)
                    _record_and_persist_event(
                        sess,
                        {
                            "ts": _utc_now(),
                            "event_type": "QuestionExpired",
                            "request_id": rid,
                            "kind": ev.get("kind", "question"),
                            "reason": "server_restarted",
                        },
                    )
                    expired_any = True
        if stored.status in {"running", "awaiting_approval", "awaiting_input"}:
            dropped_queue = _extract_dropped_queue(loaded_events)
            stop_event: dict[str, Any] = {
                "ts": _utc_now(),
                "event_type": "TurnStopped",
                "reason": "server_restarted",
            }
            if dropped_queue:
                stop_event["dropped_queue"] = dropped_queue
            _record_and_persist_event(sess, stop_event)
            _persist_session(sess)
        elif expired_any:
            _persist_session(sess)
        return sess

    async def _get_session(session_id: str) -> _ManagedSession:
        sess = sessions.get(session_id)
        if sess is not None:
            return sess
        if store.get_session(session_id) is None:
            raise HTTPException(
                status_code=404, detail=f"Session '{session_id}' not found."
            )
        lock = hydrating_locks.setdefault(session_id, asyncio.Lock())
        async with lock:
            sess = sessions.get(session_id)
            if sess is not None:
                return sess
            stored = store.get_session(session_id)
            if stored is not None:
                try:
                    return await _hydrate_session(stored)
                finally:
                    if session_id in sessions:
                        hydrating_locks.pop(session_id, None)
            hydrating_locks.pop(session_id, None)
            raise HTTPException(
                status_code=404, detail=f"Session '{session_id}' not found."
            )

    def _resolve_session_summarizer(
        session_root: Path | None, main_model: str
    ) -> HistorySummarizer | None:
        if default_summarizer is not None:
            return default_summarizer
        cfg = load_models_config(session_root)
        if not cfg.candidates_for_role("summarizer"):
            return None
        pool = build_model_pool(
            health=GLOBAL_PROVIDER_HEALTH,
            probe_timeout=0.35,
        )
        res = resolve_role_model(
            "summarizer",
            pool=pool,
            main_model=main_model,
            config=cfg,
            req=CapabilityRequirement(requires_tools=False),
        )
        return make_llm_summarizer(res.model_spec) if res.model_spec else None

    def _roles_snapshot(pool: Any) -> dict[str, Any]:
        cfg = load_models_config(
            server_workspace_root, user_path=resolved_user_config_path
        )
        loaded_workers = load_worker_catalog(server_workspace_root)
        worker_models_by_role: dict[str, tuple[str, ...]] = {}
        for role_name in ("explore", "plan", "reviewer"):
            spec = loaded_workers.workers.get(role_name)
            if spec is not None and (spec.model_candidates or spec.model_override):
                worker_models_by_role[role_name] = (
                    spec.model_candidates
                    if spec.model_candidates
                    else ((spec.model_override,) if spec.model_override else ())
                )
        build_spec = loaded_workers.workers.get("build")
        if build_spec is not None and (
            build_spec.model_candidates or build_spec.model_override
        ):
            worker_models_by_role["main"] = (
                build_spec.model_candidates
                if build_spec.model_candidates
                else ((build_spec.model_override,) if build_spec.model_override else ())
            )
        roles = resolve_all_roles(
            pool=pool,
            main_model=(
                default_model
                if cli_model_explicit
                else (pool.all_models[0] if pool.all_models else "")
            ),
            config=cfg,
            worker_models_by_role=worker_models_by_role,
            probe_ollama=False,
        )
        return {
            "roles": [r.to_dict() for r in roles],
            "fallback": list(cfg.fallback),
            "routing_warnings": list(cfg.warnings),
        }

    def _build_pool_with_cache(*, probe_local: bool = False) -> Any:
        if probe_local:
            ollama_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
            lmstudio_url = os.getenv("LMSTUDIO_BASE_URL", "http://localhost:1234/v1")
            ollama_models = _detect_ollama_models(ollama_url)
            lmstudio_models = _detect_lmstudio_models(lmstudio_url)
            cached_local_models["ollama"] = list(ollama_models)
            cached_local_models["lmstudio"] = list(lmstudio_models)
        else:
            ollama_models = list(cached_local_models["ollama"])
            lmstudio_models = list(cached_local_models["lmstudio"])
        return build_model_pool(
            default_model if cli_model_explicit else None,
            ollama_models=ollama_models,
            lmstudio_models=lmstudio_models,
            health=GLOBAL_PROVIDER_HEALTH,
            load_env=False,
        )

    def _pick_first_fitting_candidate(
        candidates: Sequence[str], live_pool: Any
    ) -> str | None:
        cleaned = [str(c).strip() for c in candidates if str(c).strip()]
        if not cleaned:
            return None
        if live_pool.is_empty:
            return cleaned[0]
        for cand in cleaned:
            fits, _reason, _cap = check_candidate_fits(
                cand,
                pool=live_pool,
                req=CapabilityRequirement(requires_tools=True),
                probe_ollama=False,
            )
            if fits:
                return cand
        return None

    def _resolve_new_chat_model(
        workspace_root: Path | None,
        *,
        agent_name: str = "build",
        explicit_model: str | None = None,
        pool: Any | None = None,
        probe_local: bool = False,
    ) -> tuple[str, str]:
        """Single source of truth for new-chat, swarm, and eval model selection.

        Used by both ``GET /api/sessions/default-model`` and ``POST /api/sessions``
        (which passes the result with ``model_override_explicit=True`` so the agent
        always uses the exact model shown).

        Precedence:
        1. Explicit model picked on the first screen / request
        2. For non-build agents: agent's own model (worker file or role, project before user)
        2b. For build: model set in a project's ``build`` worker file
        3. Project's own ``main`` model (``<project>/.maverick/config.toml``)
        4. Default model in Settings (``~/.maverick/settings.json``)
        4b. CLI ``--model`` given at start (wins over 5 and 6)
        5. User ``build`` worker file (for build) and ``main`` in user's ``~/.maverick/config.toml``
        6. Mel's automatic choice (live pool first entry, or startup fallback)
        """
        picked = (explicit_model or "").strip()
        if picked:
            return picked, "picked"

        live_pool = (
            pool
            if pool is not None
            else _build_pool_with_cache(probe_local=probe_local)
        )
        clean_agent = (agent_name or "build").strip() or "build"

        loaded_workers = load_worker_catalog(workspace_root)
        spec = loaded_workers.workers.get(clean_agent)
        worker_models: tuple[str, ...] = ()
        worker_source = "builtin"
        if spec is not None:
            worker_source = getattr(spec, "source", "builtin")
            worker_models = (
                tuple(spec.model_candidates)
                if spec.model_candidates
                else ((spec.model_override,) if spec.model_override else ())
            )

        cfg = load_models_config(workspace_root, user_path=resolved_user_config_path)

        # 2. Non-build agent's own model: worker file or role, project before user.
        if clean_agent != "build":
            if worker_source == "project" and worker_models:
                chosen = _pick_first_fitting_candidate(worker_models, live_pool)
                if chosen:
                    return chosen, "project_worker"
            if clean_agent in MODEL_ROLES and cfg.source_for_key(clean_agent) == "repo":
                chosen = _pick_first_fitting_candidate(
                    cfg.candidates_for_role(clean_agent), live_pool
                )
                if chosen:
                    return chosen, "project_role"
            if worker_source == "user" and worker_models:
                chosen = _pick_first_fitting_candidate(worker_models, live_pool)
                if chosen:
                    return chosen, "user_worker"
            if clean_agent in MODEL_ROLES and cfg.source_for_key(clean_agent) == "user":
                chosen = _pick_first_fitting_candidate(
                    cfg.candidates_for_role(clean_agent), live_pool
                )
                if chosen:
                    return chosen, "user_role"
            if worker_source == "builtin" and worker_models:
                chosen = _pick_first_fitting_candidate(worker_models, live_pool)
                if chosen:
                    return chosen, "builtin_worker"
        elif worker_source == "project" and worker_models:
            # 2b. Keep a model set in a project's build worker file working.
            chosen = _pick_first_fitting_candidate(worker_models, live_pool)
            if chosen:
                return chosen, "project_worker"

        # 3. Project's own `main` model (<project>/.maverick/config.toml)
        if workspace_root is not None and cfg.source_for_key("main") == "repo":
            chosen = _pick_first_fitting_candidate(
                cfg.candidates_for_role("main"), live_pool
            )
            if chosen:
                return chosen, "project"

        # 4. Default model in Settings (~/.maverick/settings.json), read fresh each time
        loaded_settings = load_user_settings(resolved_settings_path)
        settings_default = loaded_settings.settings.default_model.strip()
        if settings_default:
            return settings_default, "settings"

        # 4b. CLI `--model` given at start wins over user config.toml `main` (5) and auto (6)
        if cli_model_explicit and (default_model or "").strip():
            return default_model.strip(), "cli"

        # 5. User build worker file (if any) and `main` in user's ~/.maverick/config.toml
        if clean_agent == "build" and worker_source == "user" and worker_models:
            chosen = _pick_first_fitting_candidate(worker_models, live_pool)
            if chosen:
                return chosen, "user_worker"

        user_cfg = (
            cfg
            if workspace_root is None
            else load_models_config(None, user_path=resolved_user_config_path)
        )
        if user_cfg.source_for_key("main") == "user":
            chosen = _pick_first_fitting_candidate(
                user_cfg.candidates_for_role("main"), live_pool
            )
            if chosen:
                return chosen, "user_config"

        # 6. Mel's automatic choice
        if live_pool.all_models:
            return live_pool.all_models[0], "auto"
        fallback_default = (default_model or "").strip()
        if fallback_default:
            return fallback_default, "auto"
        return "", "auto"

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        loaded_workers = load_worker_catalog(server_workspace_root)
        pool = await asyncio.to_thread(_build_pool_with_cache, probe_local=True)
        effective_default, _src = _resolve_new_chat_model(
            server_workspace_root, pool=pool
        )
        picker_supported = workspace_picker_fn is not None or sys.platform == "darwin"
        active_chat_turns = sum(
            1 for s in sessions.values() if s.active_turn or bool(s.queued_prompts)
        )
        active_total = active_chat_turns + active_swarm_runs + active_eval_runs
        return {
            "status": "ok",
            "version": app_version,
            "api_version": API_VERSION,
            "workspace_root": str(server_workspace_root),
            "workspace_is_git": is_git_project(server_workspace_root),
            "capabilities": {
                "interaction": True,
                "plan_mode": True,
                "sleep": True,
                "steer": True,
                "interrupt": True,
                "lsp_approval": True,
                "workspaces": True,
                "workspace_picker": picker_supported,
                "detached_turns": True,
                "queue_edit": True,
                "pending_model": True,
                "file_mentions": True,
                "no_workspace": True,
                "settings": True,
            },
            "session_locks": session_locks,
            "active_turns": active_total,
            "active_swarm_runs": active_swarm_runs,
            "active_eval_runs": active_eval_runs,
            "agents": sorted(loaded_workers.workers),
            "providers": list(SUPPORTED_PROVIDERS),
            "default_model": effective_default,
            "models": pool.all_models,
            "models_by_provider": {
                k: list(v) for k, v in pool.models_by_provider.items()
            },
            "unavailable_providers": dict(pool.unavailable_providers),
            **_roles_snapshot(pool),
            "allow_api_auto_approve": allow_api_auto_approve,
        }

    @app.get("/api/workers")
    async def get_workers() -> dict[str, Any]:
        loaded = load_worker_catalog(server_workspace_root)
        return {
            "workers": [
                {
                    "name": spec.name,
                    "description": spec.description,
                    "source": spec.source,
                    "read_only": spec.read_only,
                    "max_steps": spec.max_steps,
                    "can_delegate": spec.can_delegate,
                    "model_override": spec.model_override,
                    "tools": list(spec.tools) if spec.tools is not None else None,
                    "permission_mode": spec.permission_mode,
                }
                for spec in loaded.workers.values()
            ],
            "warnings": [w.format() for w in loaded.warnings],
            "tool_warnings": [w.format() for w in loaded.tool_warnings],
        }

    @app.get("/api/models")
    async def get_models() -> dict[str, Any]:
        pool = await asyncio.to_thread(_build_pool_with_cache, probe_local=True)
        effective_default, _src = _resolve_new_chat_model(
            server_workspace_root, pool=pool
        )
        return {
            "default_model": effective_default,
            "models": pool.all_models,
            "models_by_provider": {
                k: list(v) for k, v in pool.models_by_provider.items()
            },
            "unavailable_providers": dict(pool.unavailable_providers),
            **_roles_snapshot(pool),
        }

    @app.get("/api/sessions/default-model")
    async def get_new_chat_default_model(
        workspace_root: str | None = None,
        no_workspace: bool = False,
        agent_name: str = "build",
    ) -> dict[str, Any]:
        """Return the model that will be used for a new chat in the given folder and agent (fast, no local probe)."""
        target_root: Path | None
        if no_workspace:
            target_root = None
        elif workspace_root and workspace_root.strip():
            try:
                target_root = _resolve_workspace_root(workspace_root)
            except HTTPException:
                target_root = None
        else:
            target_root = server_workspace_root
        clean_agent = (agent_name or "build").strip() or "build"
        model_spec, source = await asyncio.to_thread(
            _resolve_new_chat_model,
            target_root,
            agent_name=clean_agent,
            probe_local=False,
        )
        return {
            "model_spec": model_spec,
            "source": source,
            "project_override": source in {"project", "project_worker", "project_role"},
        }

    def _provider_settings_snapshot() -> dict[str, Any]:
        openai_key = os.getenv("OPENAI_API_KEY")
        anthropic_key = os.getenv("ANTHROPIC_API_KEY")
        openrouter_key = os.getenv("OPENROUTER_API_KEY")
        ollama_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
        lmstudio_url = os.getenv("LMSTUDIO_BASE_URL", "http://localhost:1234/v1")
        ollama_models = _detect_ollama_models(ollama_url)
        lmstudio_models = _detect_lmstudio_models(lmstudio_url)
        cached_local_models["ollama"] = list(ollama_models)
        cached_local_models["lmstudio"] = list(lmstudio_models)
        ollama_display_url, ollama_has_pw = _sanitize_provider_base_url(ollama_url)
        lmstudio_display_url, lmstudio_has_pw = _sanitize_provider_base_url(
            lmstudio_url
        )
        pool = build_model_pool(
            default_model if cli_model_explicit else None,
            ollama_models=ollama_models,
            lmstudio_models=lmstudio_models,
            load_env=False,
        )
        return {
            "openai": {
                "configured": bool(openai_key),
                "masked_key": mask_secret(openai_key),
                "unavailable_reason": pool.unavailable_providers.get("openai"),
            },
            "anthropic": {
                "configured": bool(anthropic_key),
                "masked_key": mask_secret(anthropic_key),
                "unavailable_reason": pool.unavailable_providers.get("anthropic"),
            },
            "openrouter": {
                "configured": bool(openrouter_key),
                "masked_key": mask_secret(openrouter_key),
                "unavailable_reason": pool.unavailable_providers.get("openrouter"),
            },
            "ollama": {
                "configured": bool(ollama_models),
                "base_url": ollama_display_url,
                "has_password": ollama_has_pw,
                "detected_models": ollama_models,
                "unavailable_reason": pool.unavailable_providers.get("ollama"),
            },
            "lmstudio": {
                "configured": bool(lmstudio_models),
                "base_url": lmstudio_display_url,
                "has_password": lmstudio_has_pw,
                "detected_models": lmstudio_models,
                "unavailable_reason": pool.unavailable_providers.get("lmstudio"),
            },
            "models": pool.all_models,
            "unavailable_providers": dict(pool.unavailable_providers),
            **_roles_snapshot(pool),
        }

    @app.get("/api/settings/providers")
    async def get_provider_settings() -> dict[str, Any]:
        return await asyncio.to_thread(_provider_settings_snapshot)

    @app.post("/api/settings/providers")
    async def update_provider_settings(req: ProviderSettingsUpdate) -> dict[str, Any]:
        updates: list[tuple[str, str, str]] = []
        if req.openai_api_key and req.openai_api_key.strip():
            updates.append(("OPENAI_API_KEY", req.openai_api_key.strip(), "openai"))
        if req.anthropic_api_key and req.anthropic_api_key.strip():
            updates.append(
                ("ANTHROPIC_API_KEY", req.anthropic_api_key.strip(), "anthropic")
            )
        if req.openrouter_api_key and req.openrouter_api_key.strip():
            updates.append(
                ("OPENROUTER_API_KEY", req.openrouter_api_key.strip(), "openrouter")
            )
        resolved_ollama = _resolve_provider_url_update(
            req.ollama_base_url, env_key="OLLAMA_BASE_URL", label="Ollama"
        )
        if resolved_ollama is not None:
            updates.append(("OLLAMA_BASE_URL", resolved_ollama, "ollama"))
        resolved_lms = _resolve_provider_url_update(
            req.lmstudio_base_url, env_key="LMSTUDIO_BASE_URL", label="LM Studio"
        )
        if resolved_lms is not None:
            updates.append(("LMSTUDIO_BASE_URL", resolved_lms, "lmstudio"))
        saved_path: Path | None = None
        if req.save_to_env and updates:
            old_env_bytes: bytes | None = None
            if resolved_user_env_path.exists():
                with suppress(OSError):
                    old_env_bytes = resolved_user_env_path.read_bytes()
            try:
                for key_name, val, _prov in updates:
                    saved_path = save_env_key(
                        key_name, val, env_path=resolved_user_env_path
                    )
            except OSError as exc:
                if old_env_bytes is not None:
                    with suppress(OSError):
                        resolved_user_env_path.write_bytes(old_env_bytes)
                raise HTTPException(
                    status_code=500,
                    detail="Could not write ~/.maverick/.env; check file permissions and try again.",
                ) from exc
        for key_name, val, prov in updates:
            os.environ[key_name] = val
            GLOBAL_PROVIDER_HEALTH.clear_provider(prov)
            for live_sess in sessions.values():
                live_sess.runner.provider_health.clear_provider(prov)
        snapshot = await asyncio.to_thread(_provider_settings_snapshot)
        if saved_path is not None:
            snapshot["saved_path"] = str(saved_path)
        return snapshot

    def _read_dotenv_map() -> dict[str, str]:
        if not resolved_user_env_path.is_file():
            return {}
        try:
            raw = dotenv_values(resolved_user_env_path)
        except OSError:
            return {}
        return {
            str(k): str(v)
            for k, v in raw.items()
            if isinstance(k, str) and v is not None
        }

    def _env_key_source(
        key_name: str, dotenv_map: Mapping[str, str]
    ) -> tuple[Literal["none", "session", "dotenv", "env"], bool]:
        val = os.getenv(key_name)
        if not val:
            return "none", False
        if key_name in session_only_env_keys:
            return "session", False
        if dotenv_map.get(key_name) == val:
            return "dotenv", False
        return "env", True

    def _settings_snapshot(*, probe_local: bool = True) -> dict[str, Any]:
        loaded = load_user_settings(resolved_settings_path)
        dotenv_map = _read_dotenv_map()

        openai_src, openai_env_override = _env_key_source("OPENAI_API_KEY", dotenv_map)
        anthropic_src, anthropic_env_override = _env_key_source(
            "ANTHROPIC_API_KEY", dotenv_map
        )
        openrouter_src, openrouter_env_override = _env_key_source(
            "OPENROUTER_API_KEY", dotenv_map
        )
        ollama_src, ollama_env_override = _env_key_source("OLLAMA_BASE_URL", dotenv_map)
        lmstudio_src, lmstudio_env_override = _env_key_source(
            "LMSTUDIO_BASE_URL", dotenv_map
        )

        ollama_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
        lmstudio_url = os.getenv("LMSTUDIO_BASE_URL", "http://localhost:1234/v1")
        ollama_display_url, ollama_has_pw = _sanitize_provider_base_url(ollama_url)
        lmstudio_display_url, lmstudio_has_pw = _sanitize_provider_base_url(
            lmstudio_url
        )

        if probe_local:
            ollama_models = _detect_ollama_models(ollama_url)
            lmstudio_models = _detect_lmstudio_models(lmstudio_url)
            cached_local_models["ollama"] = list(ollama_models)
            cached_local_models["lmstudio"] = list(lmstudio_models)
        else:
            ollama_models = list(cached_local_models["ollama"])
            lmstudio_models = list(cached_local_models["lmstudio"])

        pool = build_model_pool(
            default_model if cli_model_explicit else None,
            ollama_models=ollama_models,
            lmstudio_models=lmstudio_models,
            load_env=False,
        )
        effective_default_model, effective_default_source = _resolve_new_chat_model(
            server_workspace_root, pool=pool
        )

        cfg = load_models_config(
            server_workspace_root, user_path=resolved_user_config_path
        )
        user_roles, config_error = read_user_role_models(resolved_user_config_path)
        roles_snap = _roles_snapshot(pool)
        resolved_by_role = {
            r["role"]: r for r in roles_snap.get("roles", []) if isinstance(r, dict)
        }

        role_entries: list[dict[str, Any]] = []
        for role_name in MODEL_ROLES:
            res = resolved_by_role.get(role_name, {})
            proj_override = cfg.sources.get(role_name) == "repo"
            role_entries.append(
                {
                    "role": role_name,
                    "user_value": list(user_roles.get(role_name, ())),
                    "project_value": list(cfg.roles.get(role_name, ()))
                    if proj_override
                    else [],
                    "effective_model": res.get("model_spec"),
                    "source": res.get("source"),
                    "project_override": proj_override,
                    "skipped": res.get("skipped", []),
                }
            )

        fallback_proj_override = cfg.sources.get("fallback") == "repo"
        fallback_info = {
            "user_value": list(user_roles.get("fallback", ())),
            "project_value": list(cfg.fallback) if fallback_proj_override else [],
            "effective_models": list(cfg.fallback),
            "project_override": fallback_proj_override,
        }

        budget_resolved = load_budget_config(
            workspace_root=server_workspace_root,
            cli_max_turn_cost=max_turn_cost,
            cli_max_session_cost=max_session_cost,
            cli_max_turn_tokens=max_turn_tokens,
            cli_max_session_tokens=max_session_tokens,
        )

        mcp_servers: list[dict[str, Any]] = []
        mcp_errors: list[str] = []
        if mcp_enabled:
            try:
                mcp_cfg = resolve_mcp_config(
                    workspace_root=server_workspace_root,
                    mcp_config_path=mcp_config_path,
                    mcp_enabled=mcp_enabled,
                    check_command_exists=False,
                )
                for srv in mcp_cfg.servers:
                    mcp_servers.append(
                        {
                            "name": srv.name,
                            "status": srv.status,
                            "transport": srv.transport,
                            "source": srv.source,
                            "reason": srv.reason,
                        }
                    )
                mcp_errors = [f"{err.source}: {err.message}" for err in mcp_cfg.errors]
            except Exception:  # noqa: BLE001
                mcp_errors = ["Could not read MCP server configuration."]

        return {
            "settings": loaded.settings.to_dict(),
            "existed": loaded.existed,
            "warnings": list(loaded.warnings),
            "settings_path": str(loaded.path),
            "config_path": str(resolved_user_config_path),
            "env_path": str(resolved_user_env_path),
            "workspace_root": str(server_workspace_root),
            "allow_api_auto_approve": allow_api_auto_approve,
            "effective_default_model": effective_default_model,
            "effective_default_model_source": effective_default_source,
            "providers": {
                "openai": {
                    "configured": openai_src != "none",
                    "status": "saved" if openai_src != "none" else "not_set",
                    "source": openai_src,
                    "env_override": openai_env_override,
                    "unavailable_reason": pool.unavailable_providers.get("openai"),
                },
                "anthropic": {
                    "configured": anthropic_src != "none",
                    "status": "saved" if anthropic_src != "none" else "not_set",
                    "source": anthropic_src,
                    "env_override": anthropic_env_override,
                    "unavailable_reason": pool.unavailable_providers.get("anthropic"),
                },
                "openrouter": {
                    "configured": openrouter_src != "none",
                    "status": "saved" if openrouter_src != "none" else "not_set",
                    "source": openrouter_src,
                    "env_override": openrouter_env_override,
                    "unavailable_reason": pool.unavailable_providers.get("openrouter"),
                },
                "ollama": {
                    "configured": bool(ollama_models),
                    "base_url": ollama_display_url,
                    "has_password": ollama_has_pw,
                    "source": "default" if ollama_src == "none" else ollama_src,
                    "env_override": ollama_env_override,
                    "detected_models": ollama_models,
                    "unavailable_reason": pool.unavailable_providers.get("ollama"),
                },
                "lmstudio": {
                    "configured": bool(lmstudio_models),
                    "base_url": lmstudio_display_url,
                    "has_password": lmstudio_has_pw,
                    "source": "default" if lmstudio_src == "none" else lmstudio_src,
                    "env_override": lmstudio_env_override,
                    "detected_models": lmstudio_models,
                    "unavailable_reason": pool.unavailable_providers.get("lmstudio"),
                },
            },
            "models": pool.all_models,
            "models_by_provider": {
                k: list(v) for k, v in pool.models_by_provider.items()
            },
            "unavailable_providers": dict(pool.unavailable_providers),
            "role_models": role_entries,
            "fallback": fallback_info,
            "config_error": config_error,
            "routing_warnings": list(cfg.warnings),
            "budget_limits": {
                **budget_resolved.limits.to_dict(),
                "summary": budget_resolved.limits.summary(),
                "warnings": list(budget_resolved.warnings),
            },
            "mcp_servers": mcp_servers,
            "mcp_errors": mcp_errors,
        }

    @app.get("/api/settings")
    async def get_settings(probe_local: bool = True) -> dict[str, Any]:
        return await asyncio.to_thread(_settings_snapshot, probe_local=probe_local)

    @app.patch("/api/settings")
    async def patch_settings(req: Request) -> dict[str, Any]:
        try:
            body = await req.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail="Invalid JSON body.") from exc
        if not isinstance(body, dict):
            raise HTTPException(
                status_code=400, detail="Settings update must be a JSON object."
            )
        try:
            save_user_settings_patch(body, path=resolved_settings_path)
        except SettingsValidationError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except OSError as exc:
            raise HTTPException(
                status_code=500, detail="Could not save settings file."
            ) from exc
        return await asyncio.to_thread(_settings_snapshot, probe_local=False)

    @app.patch("/api/settings/roles")
    async def patch_role_models(req: Request) -> dict[str, Any]:
        try:
            body = await req.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail="Invalid JSON body.") from exc
        if not isinstance(body, dict):
            raise HTTPException(
                status_code=400, detail="Role updates must be a JSON object."
            )
        raw_roles = body.get("roles", body)
        if not isinstance(raw_roles, dict):
            raise HTTPException(
                status_code=400, detail="'roles' must be a JSON object."
            )
        cfg = load_models_config(
            server_workspace_root, user_path=resolved_user_config_path
        )
        for key in raw_roles:
            if isinstance(key, str) and cfg.sources.get(key) == "repo":
                raise HTTPException(
                    status_code=400,
                    detail=(
                        f"Role '{key}' is set by the project's .maverick/config.toml "
                        "and cannot be overwritten here."
                    ),
                )
        try:
            update_user_role_models(raw_roles, config_path=resolved_user_config_path)
        except SettingsValidationError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except ConfigFileError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except OSError as exc:
            raise HTTPException(
                status_code=500, detail="Could not update config.toml."
            ) from exc
        return await asyncio.to_thread(_settings_snapshot, probe_local=False)

    @app.post("/api/settings/keys")
    async def save_settings_keys(req: ProviderSettingsUpdate) -> dict[str, Any]:
        dotenv_map = _read_dotenv_map()
        requested: list[tuple[str, str, str]] = []
        if req.openai_api_key and req.openai_api_key.strip():
            requested.append(("OPENAI_API_KEY", req.openai_api_key.strip(), "openai"))
        if req.anthropic_api_key and req.anthropic_api_key.strip():
            requested.append(
                ("ANTHROPIC_API_KEY", req.anthropic_api_key.strip(), "anthropic")
            )
        if req.openrouter_api_key and req.openrouter_api_key.strip():
            requested.append(
                ("OPENROUTER_API_KEY", req.openrouter_api_key.strip(), "openrouter")
            )
        resolved_ollama = _resolve_provider_url_update(
            req.ollama_base_url, env_key="OLLAMA_BASE_URL", label="Ollama"
        )
        if resolved_ollama is not None:
            requested.append(("OLLAMA_BASE_URL", resolved_ollama, "ollama"))
        resolved_lms = _resolve_provider_url_update(
            req.lmstudio_base_url, env_key="LMSTUDIO_BASE_URL", label="LM Studio"
        )
        if resolved_lms is not None:
            requested.append(("LMSTUDIO_BASE_URL", resolved_lms, "lmstudio"))

        for key_name, _val, _prov in requested:
            _src, env_override = _env_key_source(key_name, dotenv_map)
            if env_override:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        f"'{key_name}' is set by your environment and was not overwritten. "
                        "Unset it in your shell to manage it from Settings."
                    ),
                )

        # F268: write ~/.maverick/.env FIRST before mutating os.environ or provider health.
        if req.save_to_env and requested:
            old_env_bytes: bytes | None = None
            if resolved_user_env_path.exists():
                with suppress(OSError):
                    old_env_bytes = resolved_user_env_path.read_bytes()
            try:
                for key_name, val, _prov in requested:
                    save_env_key(key_name, val, env_path=resolved_user_env_path)
            except OSError as exc:
                if old_env_bytes is not None:
                    with suppress(OSError):
                        resolved_user_env_path.write_bytes(old_env_bytes)
                raise HTTPException(
                    status_code=500,
                    detail="Could not write ~/.maverick/.env; check file permissions and try again.",
                ) from exc

        for key_name, val, prov in requested:
            os.environ[key_name] = val
            GLOBAL_PROVIDER_HEALTH.clear_provider(prov)
            for live_sess in sessions.values():
                live_sess.runner.provider_health.clear_provider(prov)
            if req.save_to_env:
                session_only_env_keys.discard(key_name)
            else:
                session_only_env_keys.add(key_name)

        return await asyncio.to_thread(_settings_snapshot, probe_local=True)

    @app.get("/api/workspace")
    async def workspace_context(session_id: str | None = None) -> dict[str, Any]:
        root: Path | None = server_workspace_root
        project_root: Path | None = server_workspace_root
        if session_id is not None:
            live = sessions.get(session_id)
            if live is not None:
                root = live.workspace_root
                project_root = live.worktree_repo_root or live.workspace_root
            else:
                stored = store.get_session(session_id)
                if stored is None:
                    raise HTTPException(
                        status_code=404, detail=f"Session '{session_id}' not found."
                    )
                if not stored.has_workspace:
                    root = None
                    project_root = None
                else:
                    root = Path(stored.workspace_root).expanduser()
                    with suppress(OSError):
                        root = root.resolve()
                    proj_raw = stored.worktree_repo_root or stored.workspace_root
                    project_root = Path(proj_raw).expanduser()
                    with suppress(OSError):
                        project_root = project_root.resolve()
        if root is None:
            return {
                "workspace": "",
                "project_root": "",
                "has_workspace": False,
                "exists": False,
                "is_git_repo": False,
                "instruction_files": [],
                "skills": [],
                "missing_reason": "",
            }
        exists = root.is_dir()
        return {
            "workspace": str(root),
            "project_root": str(project_root or root),
            "has_workspace": True,
            "exists": exists,
            "is_git_repo": is_git_project(root) if exists else False,
            "instruction_files": (
                [
                    {"name": name, "detected": (root / name).is_file()}
                    for name in DEFAULT_MEMORY_FILENAMES
                ]
                if exists
                else []
            ),
            "skills": sorted(discover_skills(root)) if exists else [],
            "missing_reason": (
                "" if exists else f"This chat's folder no longer exists: '{root}'."
            ),
        }

    @app.get("/api/workspaces/recent")
    async def get_recent_workspaces() -> dict[str, Any]:
        current_entry, recent_entries = collect_recent_workspaces(
            server_workspace_root=server_workspace_root,
            stored_sessions=store.list_sessions(),
            live_sessions=sessions,
        )
        return {
            "current": current_entry,
            "recent": recent_entries,
            "picker_supported": (
                workspace_picker_fn is not None or sys.platform == "darwin"
            ),
        }

    @app.post("/api/workspaces/inspect")
    async def inspect_workspace_folder(req: InspectWorkspaceRequest) -> dict[str, Any]:
        """Validate a typed folder path and report whether it is a Git project (F264)."""
        raw = (req.path or "").strip()
        if not raw:
            raise HTTPException(status_code=400, detail="A folder path is required.")
        try:
            validated = validate_workspace_root(raw)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        return {
            "workspace": workspace_entry_dict(
                validated,
                is_current=validated == server_workspace_root,
            )
        }

    @app.post("/api/workspaces/pick")
    async def pick_workspace_folder(
        req: PickWorkspaceRequest | None = None,
    ) -> dict[str, Any]:
        picker = workspace_picker_fn or (
            pick_macos_folder if sys.platform == "darwin" else None
        )
        if picker is None:
            raise HTTPException(
                status_code=501,
                detail="Native folder picker is only available on macOS.",
            )
        if workspace_pick_lock.locked():
            raise HTTPException(
                status_code=409,
                detail="A folder window is already open. Finish or cancel it first.",
            )
        initial_dir: Path | None = None
        if req is not None and req.initial_dir and req.initial_dir.strip():
            cand = Path(req.initial_dir.strip()).expanduser()
            with suppress(OSError):
                cand = cand.resolve()
            if cand.is_dir():
                initial_dir = cand
        if initial_dir is None and server_workspace_root.is_dir():
            initial_dir = server_workspace_root

        async with workspace_pick_lock:
            loop = asyncio.get_running_loop()
            pick_task = asyncio.create_task(picker(initial_dir))

            def _cancel_pick() -> None:
                if not loop.is_closed():
                    with suppress(RuntimeError):
                        loop.call_soon_threadsafe(pick_task.cancel)

            with register_picker_cancel(_cancel_pick):
                try:
                    picked = await pick_task
                except asyncio.CancelledError:
                    return {"cancelled": True, "path": None, "workspace": None}
                except Exception as exc:
                    raise HTTPException(
                        status_code=500,
                        detail=f"Could not open folder picker: {exc}",
                    ) from exc

        if picked is None or not str(picked).strip():
            return {"cancelled": True, "path": None, "workspace": None}

        try:
            validated = validate_workspace_root(picked)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        return {
            "cancelled": False,
            "path": str(validated),
            "workspace": workspace_entry_dict(
                validated,
                is_current=validated == server_workspace_root,
            ),
        }

    @app.get("/api/sessions", response_model=list[SessionInfo])
    async def list_sessions(
        workspace_root: str | None = Query(default=None),
    ) -> list[SessionInfo]:
        filter_norm: str | None = None
        if workspace_root is not None and workspace_root.strip():
            # Pure string normalization (no filesystem syscalls on user input).
            filter_norm = os.path.normpath(workspace_root.strip())

        def _matches_workspace(info: SessionInfo) -> bool:
            if filter_norm is None:
                return True
            candidates: set[str] = set()
            for raw_ws in (info.workspace_root, info.project_root):
                if not raw_ws:
                    continue
                candidates.add(os.path.normpath(raw_ws))
                with suppress(OSError):
                    candidates.add(os.path.normpath(str(Path(raw_ws).resolve())))
            return filter_norm in candidates

        result: list[SessionInfo] = []
        seen: set[str] = set()
        for stored in store.list_sessions():
            seen.add(stored.session_id)
            live = sessions.get(stored.session_id)
            if live is not None:
                info = live.to_info()
            else:
                locked = (
                    session_lock_mgr.is_locked(stored.session_id)
                    if session_lock_mgr is not None
                    else False
                )
                info = _stored_to_info(stored, locked_by_other=locked)
            if not _matches_workspace(info):
                continue
            result.append(info)
        for sid, live in sessions.items():
            if sid not in seen:
                info = live.to_info()
                if not _matches_workspace(info):
                    continue
                result.append(info)
        result.sort(
            key=lambda item: (item.updated_at or item.created_at, item.created_at),
            reverse=True,
        )
        return result

    @app.get("/api/sessions/{session_id}", response_model=SessionInfo)
    async def get_session(session_id: str) -> SessionInfo:
        sess = await _get_session(session_id)
        return sess.to_info()

    @app.get("/api/sessions/{session_id}/events")
    async def get_session_events(session_id: str) -> list[dict[str, Any]]:
        live = sessions.get(session_id)
        if live is not None:
            return list(live.events)
        if store.get_session(session_id) is None:
            raise HTTPException(
                status_code=404, detail=f"Session '{session_id}' not found."
            )
        return store.load_events(session_id)

    @app.get("/api/sessions/{session_id}/thinking")
    async def get_session_thinking(session_id: str) -> list[dict[str, Any]]:
        if session_id not in sessions and store.get_session(session_id) is None:
            raise HTTPException(
                status_code=404, detail=f"Session '{session_id}' not found."
            )
        return [entry.to_dict() for entry in store.load_thinking(session_id)]

    @app.get("/api/sessions/{session_id}/stream")
    async def follow_session_events(
        session_id: str,
        after_seq: int = Query(default=0, ge=0),
        live: bool = Query(default=False),
    ) -> StreamingResponse:
        """Attach an independent live SSE subscriber from ``after_seq`` (F146).

        Replays any recorded events with ``seq > after_seq`` and then streams live
        events until the active server-owned turn finishes. Closing this stream
        never cancels the running task. Opt-in ``live=true`` also delivers ephemeral
        stage updates and live assistant text deltas (M50 PR 1A).
        """
        sess = sessions.get(session_id)
        if sess is None:
            if store.get_session(session_id) is None:
                raise HTTPException(
                    status_code=404, detail=f"Session '{session_id}' not found."
                )
            stored_backlog = [
                e
                for e in store.load_events(session_id)
                if int(e.get("seq", 0)) > after_seq
            ]

            async def _replay_idle_stream() -> AsyncIterator[str]:
                for ev in stored_backlog:
                    yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"

            return StreamingResponse(
                _replay_idle_stream(),
                media_type="text/event-stream",
                headers=SSE_RESPONSE_HEADERS,
            )

        sub_q: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
        sub = _EventSubscriber(queue=sub_q, include_live=live)
        is_live = bool(
            sess.active_turn
            or (sess.producer_task is not None and not sess.producer_task.done())
        )
        if is_live:
            sess.subscribers.add(sub)
        backlog = [e for e in sess.events if int(e.get("seq", 0)) > after_seq]
        snap_live_seq = sess.live_seq
        snap_stage = sess.live_stage
        snap_stage_tool = sess.live_stage_tool
        snap_stage_since = sess.live_stage_since
        snap_req_idx = sess.live_request_index
        snap_text = sess.live_text
        snap_thinking = sess.live_thinking
        snap_tool_outputs = [
            (cid, str(info.get("tool_name", "run_bash")), str(info.get("text", "")))
            for cid, info in sess.live_tool_outputs.items()
            if info.get("text")
        ]

        async def _follow_stream() -> AsyncIterator[str]:
            last_sent_seq = after_seq
            try:
                for ev in backlog:
                    ev_seq = int(ev.get("seq", 0))
                    if ev_seq > 0 and ev_seq <= last_sent_seq:
                        continue
                    last_sent_seq = max(last_sent_seq, ev_seq)
                    yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"
                if not is_live:
                    return
                if live:
                    if snap_stage:
                        stage_snap = {
                            "ts": _utc_now(),
                            "event_type": "TurnStage",
                            "stage": snap_stage,
                            "tool_name": snap_stage_tool,
                            "request_index": snap_req_idx,
                            "since": snap_stage_since,
                            "snapshot": True,
                        }
                        yield f"data: {json.dumps(stage_snap, ensure_ascii=False)}\n\n"
                    if snap_thinking:
                        thinking_snap = {
                            "ts": _utc_now(),
                            "event_type": "AssistantThinkingDelta",
                            "text": snap_thinking,
                            "request_index": snap_req_idx,
                            "snapshot": True,
                        }
                        yield f"data: {json.dumps(thinking_snap, ensure_ascii=False)}\n\n"
                    if snap_text:
                        text_snap = {
                            "ts": _utc_now(),
                            "event_type": "AssistantTextDelta",
                            "text": snap_text,
                            "request_index": snap_req_idx,
                            "snapshot": True,
                        }
                        yield f"data: {json.dumps(text_snap, ensure_ascii=False)}\n\n"
                    for cid, tname, ttext in snap_tool_outputs:
                        out_snap = {
                            "ts": _utc_now(),
                            "event_type": "ToolOutputDelta",
                            "tool_call_id": cid,
                            "tool_name": tname,
                            "stream": "stdout",
                            "text": ttext,
                            "snapshot": True,
                        }
                        yield f"data: {json.dumps(out_snap, ensure_ascii=False)}\n\n"
                while True:
                    try:
                        item = await asyncio.wait_for(
                            sub_q.get(), timeout=keepalive_interval
                        )
                    except TimeoutError:
                        yield ": keep-alive\n\n"
                        continue
                    if item is None:
                        break
                    if "seq" in item:
                        ev_seq = int(item.get("seq", 0))
                        if ev_seq > 0 and ev_seq <= last_sent_seq:
                            continue
                        last_sent_seq = max(last_sent_seq, ev_seq)
                    elif "live_seq" in item:
                        ev_live_seq = int(item.get("live_seq", 0))
                        if ev_live_seq > 0 and ev_live_seq <= snap_live_seq:
                            continue
                    yield f"data: {json.dumps(item, ensure_ascii=False)}\n\n"
            finally:
                sess.subscribers.discard(sub)

        return StreamingResponse(
            _follow_stream(),
            media_type="text/event-stream",
            headers=SSE_RESPONSE_HEADERS,
        )

    @app.post("/api/sessions", response_model=SessionInfo)
    async def create_session(req: CreateSessionRequest) -> SessionInfo:
        requested_mode: PermissionMode = (
            req.permission_mode
            if req.permission_mode is not None
            else ("full_access" if req.auto_approve else "supervised")
        )
        if requested_mode == "full_access" and not allow_api_auto_approve:
            raise HTTPException(
                status_code=403,
                detail="full_access (auto_approve) over API is disabled (start with --allow-api-auto-approve to enable).",
            )
        is_folderless = bool(req.no_workspace)
        if is_folderless and req.use_worktree:
            raise HTTPException(
                status_code=400,
                detail="Own copy (worktree) requires a Git project folder.",
            )
        session_root: Path | None = (
            None if is_folderless else _resolve_workspace_root(req.workspace_root)
        )
        loaded_workers = load_worker_catalog(session_root)
        if req.agent_name not in loaded_workers.workers:
            raise HTTPException(
                status_code=400, detail=f"Unknown agent '{req.agent_name}'."
            )
        selected_worker = loaded_workers.workers[req.agent_name]
        if req.plan_mode and selected_worker.read_only:
            raise HTTPException(
                status_code=400,
                detail=f"Plan mode cannot be enabled for read-only agent '{req.agent_name}'.",
            )
        resolved_model, _resolved_src = await asyncio.to_thread(
            _resolve_new_chat_model,
            session_root,
            agent_name=req.agent_name,
            explicit_model=req.model_spec,
            probe_local=True,
        )
        if not resolved_model:
            raise HTTPException(status_code=400, detail=NO_MODEL_AVAILABLE_ERROR)
        session_id = f"sess-{uuid.uuid4().hex[:8]}"
        sess_lock: SessionLock | None = None
        if session_lock_mgr is not None:
            try:
                sess_lock = session_lock_mgr.acquire(session_id)
            except SessionLockedError as e:
                raise HTTPException(status_code=409, detail=str(e)) from e
        session_ref: list[_ManagedSession] = []
        wt_info: WorktreeInfo | None = None
        if req.use_worktree and session_root is not None:
            if req.sandbox == "docker":
                if sess_lock is not None:
                    sess_lock.release()
                raise HTTPException(
                    status_code=400,
                    detail="Worktrees aren't supported with the Docker sandbox yet; use sandbox=local.",
                )
            if not is_git_project(session_root):
                if sess_lock is not None:
                    sess_lock.release()
                raise HTTPException(
                    status_code=400,
                    detail=(
                        f"Worktree requires a Git project, but '{session_root.name or session_root}' "
                        "is not a Git repository. Turn off Worktree or choose a Git folder."
                    ),
                )
            try:
                wt_info = create_session_worktree(session_root, session_id)
            except (WorktreeError, ValueError) as e:
                if sess_lock is not None:
                    sess_lock.release()
                raise HTTPException(status_code=400, detail=str(e)) from e
            rel = session_root.resolve().relative_to(wt_info.repo_root.resolve())
            session_root = (wt_info.worktree_path / rel).resolve()
            if not session_root.is_dir():
                with suppress(WorktreeError, DirtyWorktreeError):
                    remove_session_worktree(
                        wt_info.repo_root,
                        wt_info.worktree_path,
                        branch_name=wt_info.branch_name,
                    )
                if sess_lock is not None:
                    sess_lock.release()
                raise HTTPException(
                    status_code=400,
                    detail=(
                        f"'{rel.as_posix()}' isn't committed yet, so it isn't in the "
                        "new worktree. Commit it first, or turn off Worktree."
                    ),
                )
        if is_folderless or session_root is None:
            policy = build_policy(
                mode=requested_mode,
                sandbox_type="docker" if req.sandbox == "docker" else "local",
                workspace_root=None,
                load_project_file=False,
                provenance_check=provenance_check,
                provenance_tracker=None,
                project_command_store=None,
                allow_project_commands=False,
            )
            sandbox: SandboxBackend = NoWorkspaceSandbox()
        else:
            policy = build_policy(
                mode=requested_mode,
                sandbox_type="docker" if req.sandbox == "docker" else "local",
                workspace_root=session_root,
                provenance_check=provenance_check,
                provenance_tracker=_make_provenance_tracker(session_id, session_root),
                project_command_store=cmd_store,
            )
            sandbox = _make_sandbox(req.sandbox, session_root)
        if req.plan_mode:
            policy.plan_mode = True
            policy.pre_plan_mode = None
        approver_cb = _make_async_approver(session_ref)
        mcp_session: McpSession | None = None
        if not is_folderless and session_root is not None:
            mcp_cfg = resolve_mcp_config(
                workspace_root=session_root,
                mcp_config_path=mcp_config_path,
                mcp_enabled=mcp_enabled,
            )
            _emit_mcp_warnings(mcp_cfg)
            proj_approval: ApprovalState | None = approval_state_for_config(
                mcp_cfg, session_root
            )
            mcp_session = McpSession.from_config(
                mcp_cfg,
                policy=policy,
                approver=approver_cb,
                project_approval=proj_approval,
                interactive_project_approval=True,
                client_overrides=mcp_client_overrides,
            )
            await mcp_session.connect()
        effective_cache_ttl = resolve_cache_ttl(
            "web", cli_override=cache_ttl, workspace_root=session_root
        )
        try:
            agent = _build_session_agent(
                req.agent_name,
                model_spec=resolved_model,
                max_steps_override=req.max_steps,
                policy=policy,
                approver=approver_cb,
                sandbox=sandbox,
                workspace_root=session_root,
                no_workspace=is_folderless,
                autonomous=False,
                mcp_session=mcp_session,
                cache_ttl=effective_cache_ttl,
                model_override_explicit=True,
            )
        except (ValueError, RuntimeError) as e:
            if mcp_session is not None:
                await mcp_session.aclose()
            sandbox.close()
            if wt_info is not None:
                try:
                    remove_session_worktree(
                        wt_info.repo_root,
                        wt_info.worktree_path,
                        branch_name=wt_info.branch_name,
                    )
                except WorktreeError:
                    pass
            if sess_lock is not None:
                sess_lock.release()
            raise HTTPException(status_code=400, detail=str(e)) from e

        effective_window = (
            req.context_window
            if req.context_window is not None
            else default_context_window
        )
        effective_max_context = (
            req.max_context_tokens
            if req.max_context_tokens is not None
            else default_max_context_tokens
        )
        effective_target = (
            req.compaction_target_tokens
            if req.compaction_target_tokens is not None
            else default_compaction_target
        )
        effective_trace_summaries = (
            req.trace_summaries
            if req.trace_summaries is not None
            else default_trace_summaries
        )
        agent.trace_summaries = effective_trace_summaries
        agent.summarizer = _resolve_session_summarizer(session_root, agent.model_spec)
        if trace_sessions:
            agent.output_store.rebind_session_dir(
                session_outputs_dir("web", session_id, base_dir=resolved_outputs_dir),
                base_dir=resolved_outputs_dir,
            )
        normalized_req_title = normalize_session_title(req.title)
        initial_title = normalized_req_title or "New session"
        initial_title_user_set = bool(
            normalized_req_title and normalized_req_title != "New session"
        )
        sess = _ManagedSession(
            session_id=session_id,
            title=initial_title,
            title_user_set=initial_title_user_set,
            sandbox_type=req.sandbox,
            max_steps_override=req.max_steps,
            workspace_root=session_root,
            worktree_path=wt_info.worktree_path if wt_info is not None else None,
            worktree_repo_root=wt_info.repo_root if wt_info is not None else None,
            worktree_branch=wt_info.branch_name if wt_info is not None else "",
            worktree_note=wt_info.filter_note if wt_info is not None else "",
            context_window=effective_window,
            max_context_tokens=effective_max_context,
            compaction_target_tokens=effective_target,
            trace_summaries=effective_trace_summaries,
            runner=HarnessRunner(
                agent,
                max_context_tokens=effective_max_context,
                context_window=effective_window,
                compaction_target_tokens=effective_target,
                stream_text=True,
                emit_live_stages=True,
                thinking_quiet_seconds=thinking_quiet_interval,
                verify_command=None if is_folderless else verify_command,
                verify_enabled=not is_folderless,
                verify_approvals_path=verify_approvals_path,
                surface="web",
                session_id=session_id,
                budget_tracker=_make_budget_tracker(
                    session_root, cache_ttl=agent.cache_ttl
                ),
                provider_health=GLOBAL_PROVIDER_HEALTH,
                human_input_handler=_make_async_human_input_handler(session_ref),
            ),
            mcp_session=mcp_session,
            tracer=_make_session_tracer(
                agent_name=agent.agent_name,
                session_id=session_id,
            ),
            session_lock=sess_lock,
        )
        session_ref.append(sess)
        sessions[session_id] = sess
        _persist_session(sess)
        if wt_info is not None and wt_info.filter_note:
            _record_and_persist_event(
                sess,
                {
                    "ts": _utc_now(),
                    "event_type": "MelNote",
                    "message": wt_info.filter_note,
                },
            )
        if not is_folderless:
            await _record_checkpoint(sess, 0)
        return sess.to_info()

    @app.post("/api/sessions/{session_id}/workspace", response_model=SessionInfo)
    async def attach_session_workspace(
        session_id: str, req: AttachWorkspaceRequest
    ) -> SessionInfo:
        """Attach a project folder once to a folderless chat (M50 PR 2B, Phase 4)."""
        sess = await _get_session(session_id)
        if sess.active_turn:
            raise HTTPException(
                status_code=409,
                detail="Cannot choose a folder while Mel is working.",
            )
        if sess.attaching_workspace:
            raise HTTPException(
                status_code=409,
                detail="A folder is already being attached to this chat.",
            )
        if sess.workspace_root is not None:
            raise HTTPException(
                status_code=409,
                detail="This chat already has a folder. Start a new chat to work in a different folder.",
            )
        # Lock the session synchronously before the first await and always release on exit.
        sess.attaching_workspace = True
        wt_info: WorktreeInfo | None = None
        new_mcp_session: McpSession | None = None
        new_sandbox: SandboxBackend | None = None
        attach_committed = False
        try:
            raw_ws = (req.workspace_root or "").strip()
            if not raw_ws:
                raise HTTPException(
                    status_code=400, detail="A project folder path is required."
                )
            try:
                target_root = validate_workspace_root(raw_ws)
            except ValueError as e:
                raise HTTPException(status_code=400, detail=str(e)) from e

            session_root = target_root
            if req.use_worktree:
                if sess.sandbox_type == "docker":
                    raise HTTPException(
                        status_code=400,
                        detail="Worktrees aren't supported with the Docker sandbox yet; use sandbox=local.",
                    )
                if not is_git_project(target_root):
                    raise HTTPException(
                        status_code=400,
                        detail=(
                            f"Own copy requires a Git project, but '{target_root.name or target_root}' "
                            "is not a Git repository. Turn off Own copy or choose a Git folder."
                        ),
                    )
                try:
                    wt_info = create_session_worktree(target_root, session_id)
                except (WorktreeError, ValueError) as e:
                    raise HTTPException(status_code=400, detail=str(e)) from e
                rel = target_root.resolve().relative_to(wt_info.repo_root.resolve())
                session_root = (wt_info.worktree_path / rel).resolve()
                if not session_root.is_dir():
                    raise HTTPException(
                        status_code=400,
                        detail=(
                            f"'{rel.as_posix()}' isn't committed yet, so it isn't in the "
                            "new worktree. Commit it first, or turn off Own copy."
                        ),
                    )

            old_agent = sess.runner.agent
            old_mcp = sess.mcp_session
            session_ref = [sess]
            # Choosing a folder gives no permission by itself: rebuild fresh project policy
            # keeping the current mode and plan_mode, with project MCP/LSP/verify requiring approval.
            new_policy = build_policy(
                mode=old_agent.policy.mode,
                sandbox_type="docker" if sess.sandbox_type == "docker" else "local",
                workspace_root=session_root,
                provenance_check=provenance_check,
                provenance_tracker=_make_provenance_tracker(session_id, session_root),
                project_command_store=cmd_store,
            )
            if old_agent.policy.plan_mode:
                new_policy.plan_mode = True
                new_policy.pre_plan_mode = old_agent.policy.pre_plan_mode
            # Preserve only web-access session approvals from before the folder was attached;
            # never carry over any project/file/command permissions.
            web_allowed = old_agent.policy.allowed_tools & WEB_ACCESS_TOOLS
            if web_allowed:
                new_policy.allowed_tools.update(web_allowed)
            new_sandbox = _make_sandbox(sess.sandbox_type, session_root)
            new_approver = _make_async_approver(session_ref)
            mcp_cfg = resolve_mcp_config(
                workspace_root=session_root,
                mcp_config_path=mcp_config_path,
                mcp_enabled=mcp_enabled,
            )
            _emit_mcp_warnings(mcp_cfg)
            proj_approval: ApprovalState | None = approval_state_for_config(
                mcp_cfg, session_root
            )
            new_mcp_session = McpSession.from_config(
                mcp_cfg,
                policy=new_policy,
                approver=new_approver,
                project_approval=proj_approval,
                interactive_project_approval=True,
                client_overrides=mcp_client_overrides,
            )
            await new_mcp_session.connect()
            effective_cache_ttl = resolve_cache_ttl(
                "web", cli_override=cache_ttl, workspace_root=session_root
            )
            loaded_workers = load_worker_catalog(session_root)
            target_agent_name = (
                old_agent.agent_name
                if old_agent.agent_name in loaded_workers.workers
                else "build"
            )
            try:
                new_agent = _build_session_agent(
                    target_agent_name,
                    model_spec=old_agent.model_spec,
                    max_steps_override=sess.max_steps_override,
                    policy=new_policy,
                    approver=new_approver,
                    sandbox=new_sandbox,
                    workspace_root=session_root,
                    no_workspace=False,
                    catalog=loaded_workers.workers,
                    autonomous=False,
                    mcp_session=new_mcp_session,
                    cache_ttl=effective_cache_ttl,
                    model_override_explicit=True,
                )
            except (ValueError, RuntimeError) as e:
                raise HTTPException(status_code=400, detail=str(e)) from e

            new_agent.message_history = list(old_agent.message_history)
            new_agent.approved_plan = old_agent.approved_plan
            new_agent.context_window = sess.context_window
            new_agent.max_context_tokens = sess.max_context_tokens
            new_agent.compaction_target_tokens = sess.compaction_target_tokens
            new_agent.trace_summaries = bool(sess.trace_summaries)
            new_agent.summarizer = _resolve_session_summarizer(
                session_root, new_agent.model_spec
            )
            if old_agent.output_store.is_disk_backed:
                new_agent.output_store.rebind_session_dir(
                    old_agent.output_store.session_dir,
                    base_dir=old_agent.output_store.base_dir,
                )

            sess.workspace_root = session_root
            sess.worktree_path = wt_info.worktree_path if wt_info is not None else None
            sess.worktree_repo_root = wt_info.repo_root if wt_info is not None else None
            sess.worktree_branch = wt_info.branch_name if wt_info is not None else ""
            sess.mcp_session = new_mcp_session
            sess.runner.agent = new_agent
            sess.runner.verify_command = verify_command
            sess.runner.verify_enabled = True
            # Re-resolve project budget limits while preserving accumulated session totals.
            prev_budget = sess.runner.budget_tracker
            new_budget = _make_budget_tracker(
                session_root, cache_ttl=new_agent.cache_ttl
            )
            new_budget.seed_session_totals(
                cost_usd=prev_budget.session_cost_usd,
                tokens=prev_budget.session_tokens,
                has_priced_calls=prev_budget.session_cost_usd_or_none is not None,
                warning=prev_budget.telemetry_warning,
            )
            sess.runner.budget_tracker = new_budget
            new_agent.budget_tracker = new_budget

            if old_mcp is not None:
                await old_mcp.aclose()
            old_agent.close()

            display_name = (
                (wt_info.repo_root.name or str(wt_info.repo_root))
                if wt_info is not None
                else (session_root.name or str(session_root))
            )
            note_prefix = (
                f"Folder attached: {display_name} (own copy on {wt_info.branch_name})."
                if wt_info is not None
                else f"Folder attached: {display_name}."
            )
            note_text = (
                f"{note_prefix} Project tools are now available. "
                "Local models may reread the chat once, and undo points start from here."
            )
            if wt_info is not None and wt_info.filter_note:
                sess.worktree_note = wt_info.filter_note
                note_text = f"{note_text} {wt_info.filter_note}"
            attached_ev = _record_and_persist_event(
                sess,
                {
                    "ts": _utc_now(),
                    "event_type": "WorkspaceAttached",
                    "workspace_root": str(session_root),
                    "project_root": (
                        str(wt_info.repo_root)
                        if wt_info is not None
                        else str(session_root)
                    ),
                    "use_worktree": wt_info is not None,
                    "worktree_branch": wt_info.branch_name
                    if wt_info is not None
                    else "",
                    "note": note_text,
                },
            )
            sess.publish_event(attached_ev)
            _persist_session(sess)
            attach_committed = True
            await _record_checkpoint(sess, sess.turns)
            return sess.to_info()
        finally:
            if not attach_committed:
                if (
                    new_mcp_session is not None
                    and sess.mcp_session is not new_mcp_session
                ):
                    with suppress(Exception):
                        await new_mcp_session.aclose()
                if (
                    new_sandbox is not None
                    and sess.runner.agent.sandbox is not new_sandbox
                ):
                    with suppress(Exception):
                        new_sandbox.close()
                if wt_info is not None:
                    with suppress(WorktreeError, DirtyWorktreeError, OSError):
                        remove_session_worktree(
                            wt_info.repo_root,
                            wt_info.worktree_path,
                            branch_name=wt_info.branch_name,
                        )
            sess.attaching_workspace = False

    def _tui_db_path() -> Path:
        return (
            (tui_sessions_db_path or default_tui_sessions_db_path())
            .expanduser()
            .resolve()
        )

    @app.get("/api/terminal-sessions", response_model=list[TerminalSessionInfo])
    async def list_terminal_sessions() -> list[TerminalSessionInfo]:
        db = _tui_db_path()
        if not db.exists():
            return []
        mgr = TuiSessionManager(db)
        try:
            items = mgr.list_for_workspace(server_workspace_root)
            return [
                TerminalSessionInfo(
                    session_id=s.session_id,
                    title=s.title,
                    agent_name=s.agent_name,
                    model_spec=s.model_spec,
                    workspace_root=s.workspace_root,
                    turns=s.turns,
                    input_tokens=s.input_tokens,
                    output_tokens=s.output_tokens,
                    cache_read_tokens=s.cache_read_tokens,
                    requests=s.requests,
                    compactions=s.compactions,
                    created_at=s.created_at,
                    updated_at=s.updated_at,
                    in_use=mgr.is_in_use(s.session_id),
                )
                for s in items
            ]
        finally:
            mgr.close()

    @app.post(
        "/api/terminal-sessions/{terminal_session_id}/open",
        response_model=SessionInfo,
    )
    async def open_terminal_session(
        terminal_session_id: str,
        req: OpenTerminalSessionRequest | None = None,
    ) -> SessionInfo:
        db = _tui_db_path()
        if not db.exists():
            raise HTTPException(
                status_code=404,
                detail=f"Terminal session '{terminal_session_id}' not found.",
            )
        mgr = TuiSessionManager(db)
        try:
            stored = mgr.get_session(terminal_session_id)
        finally:
            mgr.close()
        if stored is None:
            raise HTTPException(
                status_code=404,
                detail=f"Terminal session '{terminal_session_id}' not found.",
            )
        try:
            stored_ws = Path(stored.workspace_root).expanduser().resolve()
        except OSError:
            stored_ws = None
        if stored_ws != server_workspace_root:
            raise HTTPException(
                status_code=404,
                detail=f"Terminal session '{terminal_session_id}' not found in this workspace.",
            )

        try:
            load_session_history(stored)
        except DamagedSessionError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e

        new_session_id = f"sess-{uuid.uuid4().hex[:8]}"
        sess_lock: SessionLock | None = None
        if session_lock_mgr is not None:
            try:
                sess_lock = session_lock_mgr.acquire(new_session_id)
            except SessionLockedError as e:
                raise HTTPException(status_code=409, detail=str(e)) from e
        session_ref: list[_ManagedSession] = []
        session_root = server_workspace_root
        # Safe-restore rule: full_access is never restored automatically; allowed_tools is empty.
        restored_mode = safe_restore_mode(stored.permission_mode, None)
        loaded_workers = load_worker_catalog(session_root)
        agent_name = (
            stored.agent_name
            if stored.agent_name in loaded_workers.workers
            else "build"
        )
        sandbox_type: Literal["local", "docker"] = (
            "docker" if stored.sandbox_type == "docker" else "local"
        )
        if provenance_store is not None:
            with suppress(Exception):
                provenance_store.copy_session(
                    terminal_session_id,
                    new_session_id,
                    src_surface="tui",
                    dst_surface="web",
                )
        policy = build_policy(
            mode=restored_mode,
            sandbox_type=sandbox_type,
            workspace_root=session_root,
            provenance_check=provenance_check,
            provenance_tracker=_make_provenance_tracker(new_session_id, session_root),
            project_command_store=cmd_store,
        )
        try:
            sandbox = _make_sandbox(sandbox_type, session_root)
        except RuntimeError as e:
            if sess_lock is not None:
                sess_lock.release()
            raise HTTPException(status_code=400, detail=str(e)) from e
        approver_cb = _make_async_approver(session_ref)
        mcp_cfg = resolve_mcp_config(
            workspace_root=session_root,
            mcp_config_path=mcp_config_path,
            mcp_enabled=mcp_enabled,
        )
        _emit_mcp_warnings(mcp_cfg)
        proj_approval: ApprovalState | None = approval_state_for_config(
            mcp_cfg, session_root
        )
        mcp_session = McpSession.from_config(
            mcp_cfg,
            policy=policy,
            approver=approver_cb,
            project_approval=proj_approval,
            interactive_project_approval=True,
            client_overrides=mcp_client_overrides,
        )
        await mcp_session.connect()

        fallback_model, _fb_src = await asyncio.to_thread(
            _resolve_new_chat_model,
            session_root,
            agent_name=agent_name,
            probe_local=True,
        )
        target_model = (
            req.model_spec
            if req is not None and req.model_spec
            else (stored.model_spec or fallback_model)
        )
        effective_cache_ttl = resolve_cache_ttl(
            "web", cli_override=cache_ttl, workspace_root=session_root
        )
        resumed_ts = stored.last_request_at or stored.updated_at
        resumed_prompt = resolve_resumed_system_prompt(
            stored.system_prompt,
            resumed_ts,
            cache_ttl=effective_cache_ttl,
        )
        try:
            agent = _build_session_agent(
                agent_name,
                model_spec=target_model,
                max_steps_override=stored.max_steps,
                policy=policy,
                approver=approver_cb,
                sandbox=sandbox,
                workspace_root=session_root,
                autonomous=False,
                mcp_session=mcp_session,
                cache_ttl=effective_cache_ttl,
                system_prompt_override=resumed_prompt,
                model_override_explicit=True,
            )
        except (ValueError, RuntimeError) as first_err:
            if fallback_model and target_model != fallback_model:
                try:
                    agent = _build_session_agent(
                        agent_name,
                        model_spec=fallback_model,
                        max_steps_override=stored.max_steps,
                        policy=policy,
                        approver=approver_cb,
                        sandbox=sandbox,
                        workspace_root=session_root,
                        autonomous=False,
                        mcp_session=mcp_session,
                        cache_ttl=effective_cache_ttl,
                        system_prompt_override=resumed_prompt,
                        model_override_explicit=True,
                    )
                except (ValueError, RuntimeError) as second_err:
                    await mcp_session.aclose()
                    sandbox.close()
                    raise HTTPException(
                        status_code=400, detail=str(second_err)
                    ) from second_err
            else:
                await mcp_session.aclose()
                sandbox.close()
                raise HTTPException(
                    status_code=400, detail=str(first_err)
                ) from first_err

        effective_window = (
            stored.context_window
            if stored.context_window is not None
            else default_context_window
        )
        effective_max_context = (
            stored.max_context_tokens
            if stored.max_context_tokens is not None
            else default_max_context_tokens
        )
        effective_target = (
            stored.compaction_target_tokens
            if stored.compaction_target_tokens is not None
            else default_compaction_target
        )
        agent.trace_summaries = stored.trace_summaries or default_trace_summaries
        agent.summarizer = _resolve_session_summarizer(session_root, agent.model_spec)
        if trace_sessions:
            dst_out = session_outputs_dir(
                "web", new_session_id, base_dir=resolved_outputs_dir
            )
            src_tui_out = session_outputs_dir(
                "tui", terminal_session_id, base_dir=resolved_outputs_dir
            )
            copy_session_outputs(src_tui_out, dst_out)
            agent.output_store.rebind_session_dir(
                dst_out, base_dir=resolved_outputs_dir
            )
        stripped = restore_history_onto_agent(agent, stored)

        ui_events = build_ui_events_from_history(
            agent.message_history,
            agent_name=agent.agent_name,
            model_spec=agent.model_spec,
        )
        normalized_term_title = normalize_session_title(stored.title)
        sess = _ManagedSession(
            session_id=new_session_id,
            title=normalized_term_title or "Terminal session",
            title_user_set=bool(
                normalized_term_title
                and normalized_term_title not in {"New session", "Terminal session"}
            ),
            sandbox_type=sandbox_type,
            max_steps_override=stored.max_steps,
            workspace_root=session_root,
            context_window=effective_window,
            max_context_tokens=effective_max_context,
            compaction_target_tokens=effective_target,
            trace_summaries=agent.trace_summaries,
            runner=HarnessRunner(
                agent,
                max_context_tokens=effective_max_context,
                context_window=effective_window,
                compaction_target_tokens=effective_target,
                stream_text=True,
                emit_live_stages=True,
                thinking_quiet_seconds=thinking_quiet_interval,
                verify_command=verify_command,
                verify_approvals_path=verify_approvals_path,
                surface="web",
                session_id=new_session_id,
                budget_tracker=_make_budget_tracker(
                    session_root,
                    seed_surface="tui",
                    seed_session_id=terminal_session_id,
                    cache_ttl=agent.cache_ttl,
                ),
                human_input_handler=_make_async_human_input_handler(session_ref),
            ),
            mcp_session=mcp_session,
            tracer=_make_session_tracer(
                agent_name=agent.agent_name,
                session_id=new_session_id,
            ),
            session_lock=sess_lock,
            turns=stored.turns,
            input_tokens=stored.input_tokens,
            output_tokens=stored.output_tokens,
            cache_read_tokens=stored.cache_read_tokens,
            requests=stored.requests,
            compactions=stored.compactions,
            events=ui_events,
        )
        sess.runner.seed_resumed_cache(
            model_spec=stored.model_spec,
            agent_name=stored.agent_name,
            system_prompt=stored.system_prompt,
            cache_ttl=stored.cache_ttl,
            last_request_at=resumed_ts,
            had_prior_turns=stored.turns > 0,
        )
        session_ref.append(sess)
        sessions[new_session_id] = sess
        _persist_session(sess)
        for ev in ui_events:
            store.append_event(
                new_session_id,
                redact_structure(ev),
                max_events=MAX_SESSION_EVENTS,
            )
        await _record_checkpoint(sess, stored.turns)
        return sess.to_info(stripped_parts=stripped)

    @app.delete("/api/terminal-sessions/{terminal_session_id}")
    async def delete_terminal_session(terminal_session_id: str) -> dict[str, Any]:
        db = _tui_db_path()
        if not db.exists():
            raise HTTPException(
                status_code=404,
                detail=f"Terminal session '{terminal_session_id}' not found.",
            )
        mgr = TuiSessionManager(db)
        try:
            stored = mgr.get_session(terminal_session_id)
            if stored is None:
                raise HTTPException(
                    status_code=404,
                    detail=f"Terminal session '{terminal_session_id}' not found.",
                )
            try:
                stored_ws = Path(stored.workspace_root).expanduser().resolve()
            except OSError:
                stored_ws = None
            if stored_ws != server_workspace_root:
                raise HTTPException(
                    status_code=404,
                    detail=f"Terminal session '{terminal_session_id}' not found in this workspace.",
                )
            try:
                mgr.delete_session(terminal_session_id)
            except SessionInUseError as e:
                raise HTTPException(status_code=409, detail=str(e)) from e
            if provenance_store is not None:
                with suppress(Exception):
                    provenance_store.delete_session(terminal_session_id, surface="tui")
            return {"deleted": terminal_session_id}
        finally:
            mgr.close()

    def _session_tool_names(sess: _ManagedSession) -> list[str]:
        agent = sess.runner.agent
        names: list[str] = []
        fn_toolset = getattr(getattr(agent, "_agent", None), "_function_toolset", None)
        tools_map = getattr(fn_toolset, "tools", None)
        if isinstance(tools_map, dict) and tools_map:
            names.extend(str(k) for k in tools_map)
        else:
            for k in BUILTIN_TOOL_RISK:
                if agent.read_only and BUILTIN_TOOL_RISK[k] is not RiskClass.READ:
                    continue
                names.append(k)
        mcp_schemas = extract_toolset_schemas(getattr(agent, "_toolsets", ()))
        for schema in mcp_schemas:
            tname = schema.get("name")
            if isinstance(tname, str) and tname and tname not in names:
                names.append(tname)
        return names

    @app.get("/api/sessions/{session_id}/policy")
    async def get_session_policy(session_id: str) -> dict[str, Any]:
        sess = await _get_session(session_id)
        return describe_policy(
            sess.runner.agent.policy, _session_tool_names(sess)
        ).to_dict()

    @app.get("/api/permissions/allowed-commands")
    async def list_allowed_commands(
        workspace_root: str | None = None,
        session_id: str | None = None,
        all_projects: bool = False,
    ) -> dict[str, Any]:
        target_root: Path | None = None
        if not all_projects:
            if session_id:
                sess = await _get_session(session_id)
                if sess.workspace_root is None:
                    return {"project_root": None, "entries": [], "warning": None}
                target_root = sess.workspace_root
            elif workspace_root:
                target_root = _resolve_workspace_root(workspace_root)
            else:
                target_root = server_workspace_root
        entries, warning = cmd_store.list_entries(project_root=target_root)
        return {
            "project_root": (
                str(resolve_project_root(target_root))
                if target_root is not None
                else None
            ),
            "entries": [e.to_dict() for e in entries],
            "warning": warning,
        }

    @app.delete("/api/permissions/allowed-commands/{entry_id}")
    async def remove_allowed_command(entry_id: str) -> dict[str, Any]:
        removed = cmd_store.remove(entry_id)
        if not removed:
            raise HTTPException(
                status_code=404, detail=f"Allowed command '{entry_id}' not found."
            )
        return {"removed": True, "id": entry_id}

    @app.delete("/api/permissions/allowed-commands")
    async def clear_allowed_commands(
        workspace_root: str | None = None,
        session_id: str | None = None,
        all_projects: bool = False,
    ) -> dict[str, Any]:
        target_root: Path | None = None
        if not all_projects:
            if session_id:
                sess = await _get_session(session_id)
                if sess.workspace_root is None:
                    return {"removed": 0}
                target_root = sess.workspace_root
            elif workspace_root:
                target_root = _resolve_workspace_root(workspace_root)
            else:
                target_root = server_workspace_root
        removed = cmd_store.clear(project_root=target_root)
        return {"removed": removed}

    @app.patch("/api/sessions/{session_id}", response_model=SessionInfo)
    async def update_session(session_id: str, req: UpdateSessionRequest) -> SessionInfo:
        sess = await _get_session(session_id)
        if sess.attaching_workspace and (
            req.agent_name is not None
            or req.model_spec is not None
            or req.permission_mode is not None
            or req.auto_approve is not None
            or req.plan_mode is not None
            or req.verify_enabled is not None
        ):
            raise HTTPException(
                status_code=409,
                detail="Cannot change chat settings while a folder is being attached.",
            )
        stripped = 0
        if req.permission_mode is not None:
            if req.permission_mode == "full_access" and not allow_api_auto_approve:
                raise HTTPException(
                    status_code=403,
                    detail="full_access (auto_approve) over API is disabled (start with --allow-api-auto-approve to enable).",
                )
            sess.runner.agent.policy.mode = req.permission_mode
        elif req.auto_approve is not None:
            if req.auto_approve is True and not allow_api_auto_approve:
                raise HTTPException(
                    status_code=403,
                    detail="auto_approve over API is disabled (start with --allow-api-auto-approve to enable).",
                )
            sess.runner.agent.policy.auto_approve = req.auto_approve
        if req.title is not None:
            cleaned_title = normalize_session_title(req.title)
            if cleaned_title is not None:
                sess.title = cleaned_title
                sess.title_user_set = True
        if req.verify_enabled is not None:
            sess.runner.verify_enabled = req.verify_enabled
        if req.plan_mode is not None:
            if sess.active_turn:
                raise HTTPException(
                    status_code=409,
                    detail="Cannot toggle plan mode while a turn is running.",
                )
            pm_ev = sess.runner.set_plan_mode(req.plan_mode, source="user")
            if pm_ev is not None:
                if sess.tracer is not None:
                    sess.tracer.log_event(pm_ev)
                _record_and_persist_event(
                    sess,
                    {
                        "ts": _utc_now(),
                        "event_type": "PlanModeChanged",
                        **pm_ev.model_dump(),
                    },
                )
        if req.model_spec is not None:
            requested_model = req.model_spec.strip()
            if not requested_model:
                raise HTTPException(
                    status_code=400, detail="Model spec must not be empty."
                )
            if sess.active_turn:
                # M50 PR 2B: hold model selection on the server and apply before
                # the next turn (including queued turns) without disrupting the
                # running turn.
                if requested_model == sess.runner.agent.model_spec:
                    sess.pending_model_spec = None
                else:
                    sess.pending_model_spec = requested_model
                sess.publish_live_event(
                    {
                        "ts": _utc_now(),
                        "event_type": "PendingModelChanged",
                        "pending_model_spec": sess.pending_model_spec,
                    }
                )
            else:
                sess.pending_model_spec = None
                if requested_model != sess.runner.agent.model_spec:
                    try:
                        stripped = sess.runner.agent.switch_model(requested_model)
                    except (ValueError, RuntimeError) as e:
                        raise HTTPException(status_code=400, detail=str(e)) from e
                    _record_and_persist_event(
                        sess,
                        {
                            "ts": _utc_now(),
                            "event_type": "ModelSwitched",
                            "model_spec": sess.runner.agent.model_spec,
                        },
                    )
                    if sess.runner.agent.last_compaction is not None:
                        sess.compactions += 1
                        before_m, after_m, before_t, after_t = (
                            sess.runner.agent.last_compaction
                        )
                        rep = sess.runner.agent.last_compaction_report
                        _record_and_persist_event(
                            sess,
                            {
                                "ts": _utc_now(),
                                "event_type": "ContextCompacted",
                                "before_messages": before_m,
                                "after_messages": after_m,
                                "tokens_before": before_t,
                                "tokens_after": after_t,
                                "stages": rep.stages if rep else [],
                                "decision_tokens": (
                                    rep.decision_tokens if rep else before_t
                                ),
                                "decision_source": (
                                    rep.decision_source if rep else "estimate"
                                ),
                                "estimated_tokens": (
                                    rep.estimated_tokens if rep else before_t
                                ),
                                "summary_sha256": rep.summary_sha256 if rep else "",
                                "summary_chars": rep.summary_chars if rep else 0,
                                "summary_text": rep.summary_text if rep else "",
                            },
                        )
        if (
            req.agent_name is not None
            and req.agent_name != sess.runner.agent.agent_name
        ):
            if sess.active_turn:
                raise HTTPException(
                    status_code=409,
                    detail="Cannot switch agent while a turn is running.",
                )
            loaded_workers = load_worker_catalog(sess.workspace_root)
            if req.agent_name not in loaded_workers.workers:
                raise HTTPException(
                    status_code=400, detail=f"Unknown agent '{req.agent_name}'."
                )
            session_ref = [sess]
            old_agent = sess.runner.agent
            is_folderless = sess.workspace_root is None
            new_sandbox: SandboxBackend = (
                NoWorkspaceSandbox()
                if is_folderless or sess.workspace_root is None
                else _make_sandbox(sess.sandbox_type, sess.workspace_root)
            )
            new_approver = _make_async_approver(session_ref)
            if sess.mcp_session is not None:
                sess.mcp_session.set_policy(old_agent.policy)
                sess.mcp_session.set_approver(new_approver)
            try:
                new_agent = _build_session_agent(
                    req.agent_name,
                    model_spec=old_agent.model_spec,
                    max_steps_override=sess.max_steps_override,
                    policy=old_agent.policy,
                    approver=new_approver,
                    sandbox=new_sandbox,
                    workspace_root=sess.workspace_root,
                    no_workspace=is_folderless,
                    catalog=loaded_workers.workers,
                    autonomous=False,
                    mcp_session=None if is_folderless else sess.mcp_session,
                    cache_ttl=old_agent.cache_ttl,
                )
            except (ValueError, RuntimeError) as e:
                new_sandbox.close()
                raise HTTPException(status_code=400, detail=str(e)) from e
            new_agent.context_window = sess.context_window
            new_agent.max_context_tokens = sess.max_context_tokens
            new_agent.compaction_target_tokens = sess.compaction_target_tokens
            new_agent.trace_summaries = bool(sess.trace_summaries)
            new_agent.summarizer = _resolve_session_summarizer(
                sess.workspace_root, new_agent.model_spec
            )
            if old_agent.output_store.is_disk_backed:
                new_agent.output_store.rebind_session_dir(
                    old_agent.output_store.session_dir,
                    base_dir=old_agent.output_store.base_dir,
                )
            new_agent.approved_plan = old_agent.approved_plan
            sess.runner.agent = new_agent
            old_agent.close()
        _persist_session(
            sess,
            conversation_override=(
                (sess.runner.live_messages or sess.runner.agent.message_history)
                if sess.active_turn
                else None
            ),
        )
        return sess.to_info(stripped_parts=stripped)

    @app.post("/api/sessions/{session_id}/release")
    async def release_session(session_id: str) -> dict[str, str]:
        """Unload an idle session from this server and release its per-session lock."""
        sess = sessions.get(session_id)
        if sess is None:
            if store.get_session(session_id) is None:
                raise HTTPException(
                    status_code=404, detail=f"Session '{session_id}' not found."
                )
            return {"released": session_id}
        if (
            sess.active_turn
            or sess.attaching_workspace
            or sess.pending_approvals
            or sess.pending_inputs
            or sess.queued_prompts
        ):
            raise HTTPException(
                status_code=409,
                detail="Cannot release a session while a turn, folder attach, approval, question, or queued prompt is active.",
            )
        sessions.pop(session_id, None)
        for fut in sess.pending_approvals.values():
            if not fut.done():
                fut.set_result(ApprovalReply(decision="deny", decided_by="user_web"))
        for in_fut in sess.pending_inputs.values():
            if not in_fut.done():
                in_fut.set_result(
                    HumanInputResponse(cancelled=True, answered_by="user_web")
                )
        if sess.mcp_session is not None:
            await sess.mcp_session.aclose()
        sess.runner.agent.close()
        if sess.session_lock is not None:
            sess.session_lock.release()
            sess.session_lock = None
        hydrating_locks.pop(session_id, None)
        return {"released": session_id}

    @app.delete("/api/sessions/{session_id}")
    async def delete_session(session_id: str) -> dict[str, str]:
        sess = sessions.get(session_id)
        stored = None if sess is not None else store.get_session(session_id)
        if sess is None and stored is None:
            raise HTTPException(
                status_code=404, detail=f"Session '{session_id}' not found."
            )
        if sess is not None and sess.attaching_workspace:
            raise HTTPException(
                status_code=409,
                detail="Cannot delete a chat while a folder is being attached.",
            )
        if (
            sess is None
            and session_lock_mgr is not None
            and session_lock_mgr.is_locked(session_id)
        ):
            raise HTTPException(
                status_code=409,
                detail=f"Session '{session_id}' is already open in another window.",
            )
        if sess is not None and (
            sess.active_turn
            or (sess.producer_task is not None and not sess.producer_task.done())
        ):
            await _stop_and_await_session_turn(sess)

        wt_path = (
            sess.worktree_path
            if sess is not None
            else (
                Path(stored.worktree_path) if stored and stored.worktree_path else None
            )
        )
        wt_repo_root = (
            sess.worktree_repo_root
            if sess is not None
            else (
                Path(stored.worktree_repo_root)
                if stored and stored.worktree_repo_root
                else None
            )
        )
        wt_branch = (
            sess.worktree_branch
            if sess is not None
            else (stored.worktree_branch if stored else "")
        )
        ws_path: Path | None = (
            sess.workspace_root
            if sess is not None
            else (
                Path(stored.workspace_root)
                if stored and stored.has_workspace and stored.workspace_root
                else None
            )
        )

        # Refuse deleting a dirty worktree BEFORE removing the session or its records;
        # also prune metadata and clean up the branch when the folder was deleted by hand.
        wt_note = ""
        if wt_path is not None:
            try:
                _, wt_note = remove_session_worktree(
                    wt_repo_root or wt_path, wt_path, branch_name=wt_branch
                )
            except DirtyWorktreeError as e:
                raise HTTPException(status_code=409, detail=str(e)) from e
            except WorktreeError as e:
                raise HTTPException(status_code=400, detail=str(e)) from e

        ref_cleanup_root = wt_repo_root if wt_repo_root is not None else ws_path
        if ref_cleanup_root is not None and ref_cleanup_root.is_dir():
            try:
                delete_session_checkpoints(ref_cleanup_root, session_id)
            except (CheckpointError, ValueError, OSError, subprocess.SubprocessError):
                pass

        if sess is not None:
            sessions.pop(session_id, None)
            for fut in sess.pending_approvals.values():
                if not fut.done():
                    fut.set_result(
                        ApprovalReply(decision="deny", decided_by="user_web")
                    )
            if sess.mcp_session is not None:
                await sess.mcp_session.aclose()
            await sess.runner.agent.aclose()
            if sess.session_lock is not None:
                sess.session_lock.release()
                sess.session_lock = None
        hydrating_locks.pop(session_id, None)
        store.delete_session(session_id)
        if session_lock_mgr is not None:
            session_lock_mgr.unlink_if_unused(session_id)
        if provenance_store is not None:
            with suppress(Exception):
                provenance_store.delete_session(session_id, surface="web")
        if trace_sessions:
            delete_session_outputs(
                session_outputs_dir("web", session_id, base_dir=resolved_outputs_dir),
                base_dir=resolved_outputs_dir,
            )
        resp: dict[str, str] = {"deleted": session_id}
        if wt_note:
            resp["note"] = wt_note
        return resp

    @app.get("/api/sessions/{session_id}/checkpoints")
    async def list_session_checkpoints(session_id: str) -> list[dict[str, Any]]:
        if session_id not in sessions and store.get_session(session_id) is None:
            raise HTTPException(
                status_code=404, detail=f"Session '{session_id}' not found."
            )
        return [
            {
                "turn": c.turn,
                "commit_sha": c.commit_sha,
                "event_count": c.event_count,
                "created_at": c.created_at,
            }
            for c in store.list_checkpoints(session_id)
        ]

    @app.get("/api/sessions/{session_id}/diff")
    async def get_session_diff(
        session_id: str,
        scope: DiffScope = "uncommitted",
    ) -> dict[str, Any]:
        live = sessions.get(session_id)
        ws_root: Path | None
        if live is not None:
            ws_root = live.workspace_root
        else:
            stored = store.get_session(session_id)
            if stored is None:
                raise HTTPException(
                    status_code=404, detail=f"Session '{session_id}' not found."
                )
            ws_root = (
                Path(stored.workspace_root)
                if stored.has_workspace and stored.workspace_root
                else None
            )
        if ws_root is None:
            return {
                "is_git_repo": False,
                "scope": scope,
                "base_ref": "",
                "head_object": "",
                "files": [],
                "truncated": False,
            }
        if not ws_root.is_dir():
            raise HTTPException(
                status_code=400,
                detail=f"Workspace directory no longer exists: {ws_root}",
            )
        turn_active = bool(live is not None and live.active_turn)
        try:
            diff = compute_session_diff(
                ws_root, session_id, scope, turn_active=turn_active
            )
        except (CheckpointError, ValueError) as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        return diff.to_dict()

    def _session_workspace_path(session_id: str) -> Path:
        live = sessions.get(session_id)
        ws_root: Path | None
        if live is not None:
            ws_root = live.workspace_root
        else:
            stored = store.get_session(session_id)
            if stored is None:
                raise HTTPException(
                    status_code=404, detail=f"Session '{session_id}' not found."
                )
            ws_root = (
                Path(stored.workspace_root)
                if stored.has_workspace and stored.workspace_root
                else None
            )
        if ws_root is None:
            raise HTTPException(
                status_code=400,
                detail="No project folder is attached to this chat yet.",
            )
        if not ws_root.is_dir():
            raise HTTPException(
                status_code=400,
                detail=f"Workspace directory no longer exists: {ws_root}",
            )
        return ws_root

    @app.get("/api/sessions/{session_id}/git/status")
    async def session_git_status(session_id: str) -> dict[str, Any]:
        ws_root = _session_workspace_path(session_id)
        try:
            return get_git_status_summary(ws_root).to_dict()
        except (CheckpointError, GitPrError, ValueError) as e:
            raise HTTPException(status_code=400, detail=str(e)) from e

    @app.post("/api/sessions/{session_id}/git/draft-commit")
    async def draft_session_commit(
        session_id: str,
        req: DraftCommitRequest | None = None,
    ) -> dict[str, Any]:
        ws_root = _session_workspace_path(session_id)
        live = sessions.get(session_id)
        session_events = (
            live.events if live is not None else store.load_events(session_id)
        )
        repo_root = git_repo_root(ws_root) or ws_root
        agent_paths = _extract_agent_edited_paths(session_events, ws_root, repo_root)
        try:
            draft, snippet = build_draft_context(
                ws_root, session_id, agent_paths=agent_paths or None
            )
        except (GitPrError, CheckpointError, ValueError) as e:
            raise HTTPException(status_code=400, detail=str(e)) from e

        use_model = True if req is None else req.use_model
        if use_model and snippet and live is not None:
            selected_files = [e.path for e in draft.file_entries if e.selected]
            prompt_files = selected_files or draft.files
            try:
                drafter = PydanticAgent(
                    live.runner.agent.model,
                    instructions=(
                        "Given a git diff, respond with ONLY valid JSON having keys "
                        '"message" (single concise conventional commit subject line), '
                        '"pr_title" (concise PR title), and '
                        '"pr_body" (brief markdown bullet summary). No markdown fences.'
                    ),
                )
                res = await asyncio.wait_for(
                    drafter.run(
                        f"Changed files: {', '.join(prompt_files[:20])}\n\nDiff:\n{snippet}"
                    ),
                    timeout=15.0,
                )
                raw_text = str(res.output).strip()
                if raw_text.startswith("```"):
                    raw_text = raw_text.strip("`").lstrip("json").strip()
                parsed = json.loads(raw_text)
                if isinstance(parsed, dict):
                    msg = str(parsed.get("message", "")).strip()
                    title = str(parsed.get("pr_title", "")).strip()
                    body = str(parsed.get("pr_body", "")).strip()
                    if msg:
                        draft.message = msg
                        draft.pr_title = title or msg
                        if body:
                            draft.pr_body = body
                        draft.source = "model"
            except Exception:  # noqa: BLE001
                # Gracefully fall back to deterministic heuristic draft
                draft.source = "heuristic"
        return draft.to_dict()

    @app.post("/api/sessions/{session_id}/git/commit")
    async def commit_session_changes(
        session_id: str, req: GitCommitRequest
    ) -> dict[str, Any]:
        ws_root = _session_workspace_path(session_id)
        live = sessions.get(session_id)
        if live is not None and live.active_turn:
            raise HTTPException(
                status_code=409,
                detail="Cannot commit while a turn is running.",
            )
        if not req.confirmed:
            raise HTTPException(
                status_code=400,
                detail="Explicit confirmation (confirmed=true) is required before committing.",
            )
        try:
            res = commit_changes(
                ws_root,
                req.message,
                paths=req.paths,
                branch=req.branch,
            )
        except (GitPrError, CheckpointError, ValueError) as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        return res.to_dict()

    @app.post("/api/sessions/{session_id}/git/push")
    async def push_session_branch(
        session_id: str, req: GitPushRequest
    ) -> dict[str, Any]:
        ws_root = _session_workspace_path(session_id)
        if not req.confirmed:
            raise HTTPException(
                status_code=400,
                detail="Explicit confirmation (confirmed=true) is required before pushing.",
            )
        try:
            res = push_branch(
                ws_root,
                remote=req.remote,
                branch=req.branch,
                allow_base_push=req.allow_base_push,
            )
        except ProtectedBranchError as e:
            raise HTTPException(status_code=409, detail=str(e)) from e
        except (GitPrError, CheckpointError, ValueError) as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        return res.to_dict()

    @app.post("/api/sessions/{session_id}/git/pr")
    async def open_session_pr(session_id: str, req: GitPrRequest) -> dict[str, Any]:
        ws_root = _session_workspace_path(session_id)
        if not req.confirmed:
            raise HTTPException(
                status_code=400,
                detail="Explicit confirmation (confirmed=true) is required before creating a pull request.",
            )
        try:
            res = create_pull_request(
                ws_root,
                title=req.title,
                body=req.body,
                base=req.base,
                head=req.head,
                draft=req.draft,
            )
        except (GitPrError, CheckpointError, ValueError) as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        return res.to_dict()

    @app.post("/api/sessions/{session_id}/revert/{turn}")
    async def revert_session_turn(
        session_id: str,
        turn: int,
        req: RevertRequest | None = None,
    ) -> dict[str, Any]:
        sess = await _get_session(session_id)
        if sess.attaching_workspace:
            raise HTTPException(
                status_code=409,
                detail="Cannot revert while a folder is being attached.",
            )
        if sess.active_turn:
            raise HTTPException(
                status_code=409, detail="Cannot revert while a turn is running."
            )
        if sess.workspace_root is None:
            raise HTTPException(
                status_code=400,
                detail="No project folder is attached to this chat yet.",
            )
        stored_cp = store.get_checkpoint(session_id, turn)
        if stored_cp is None:
            raise HTTPException(
                status_code=404,
                detail=f"No checkpoint found for session '{session_id}' at turn {turn}.",
            )
        force = bool(req.force) if req is not None else False
        try:
            result = await asyncio.to_thread(
                revert_to_checkpoint,
                sess.workspace_root,
                session_id,
                turn,
                force=force,
            )
        except CheckpointNotFoundError as e:
            raise HTTPException(status_code=404, detail=str(e)) from e
        except OutsideChangesError as e:
            raise HTTPException(status_code=409, detail=str(e)) from e
        except (CheckpointError, ValueError) as e:
            raise HTTPException(status_code=400, detail=str(e)) from e

        sess.runner.agent.message_history = deserialize_messages(
            stored_cp.conversation_json
        )
        sess.runner.sync_todos_from_history()
        # Keep persisted disk outputs intact across checkpoint reverts (M7)
        sess.runner.agent.output_store.clear()
        truncated_events = [
            e for e in sess.events if int(e.get("seq", 0)) <= stored_cp.event_count
        ]
        sess.events = truncated_events
        sess.next_seq = (
            max(
                (int(e.get("seq", 0)) for e in truncated_events),
                default=stored_cp.event_count,
            )
            + 1
        )
        store.replace_events(session_id, truncated_events)
        store.delete_thinking_after(
            session_id, turn=turn, after_seq=stored_cp.event_count
        )
        store.delete_checkpoints_after(session_id, turn)
        sess.turns = turn
        sess.input_tokens = stored_cp.input_tokens
        sess.output_tokens = stored_cp.output_tokens
        sess.cache_read_tokens = stored_cp.cache_read_tokens
        sess.requests = stored_cp.requests
        sess.compactions = stored_cp.compactions
        sess.status = "idle"
        sess.checkpoints = [c.turn for c in store.list_checkpoints(session_id)]
        _persist_session(sess)
        return {
            "session": sess.to_info().model_dump(),
            "events": list(sess.events),
            "reverted_to_turn": turn,
            "deleted_files": result.deleted_files,
            "restored_files": result.restored_files,
            "pre_revert_ref": result.pre_revert_ref,
        }

    @app.post("/api/sessions/{session_id}/compact")
    async def compact_session(session_id: str) -> dict[str, Any]:
        sess = await _get_session(session_id)
        if sess.attaching_workspace:
            raise HTTPException(
                status_code=409,
                detail="Cannot compact while a folder is being attached.",
            )
        if sess.active_turn:
            raise HTTPException(
                status_code=409, detail="Cannot compact while a turn is running."
            )
        before_messages = len(sess.runner.agent.message_history)
        before, after = sess.runner.compact_now()
        after_messages = len(sess.runner.agent.message_history)
        rep = sess.runner.last_compaction_report
        record = {
            "ts": _utc_now(),
            "event_type": "ContextCompacted",
            "before_messages": before_messages,
            "after_messages": after_messages,
            "tokens_before": before,
            "tokens_after": after,
            "stages": rep.stages if rep else [],
            "decision_tokens": rep.decision_tokens if rep else before,
            "decision_source": rep.decision_source if rep else "estimate",
            "estimated_tokens": rep.estimated_tokens if rep else before,
            "summary_sha256": rep.summary_sha256 if rep else "",
            "summary_chars": rep.summary_chars if rep else 0,
            "summary_text": rep.summary_text if rep else "",
        }
        sess.compactions += 1
        _record_and_persist_event(sess, record)
        _persist_session(sess)
        return record

    @app.post("/api/sessions/{session_id}/reset")
    async def reset_session(session_id: str) -> SessionInfo:
        sess = await _get_session(session_id)
        if sess.attaching_workspace:
            raise HTTPException(
                status_code=409,
                detail="Cannot reset while a folder is being attached.",
            )
        if sess.active_turn or (
            sess.producer_task is not None and not sess.producer_task.done()
        ):
            await _stop_and_await_session_turn(sess)
        sess.runner.reset()
        sess.runner.agent.policy.allow_git_viewing_session = False
        sess.events.clear()
        sess.next_seq = 1
        store.clear_events(session_id)
        store.clear_thinking(session_id)
        if sess.workspace_root is not None:
            try:
                delete_session_checkpoints(sess.workspace_root, session_id)
            except (CheckpointError, ValueError, OSError, subprocess.SubprocessError):
                pass
        store.clear_checkpoints(session_id)
        sess.checkpoints.clear()
        sess.queued_prompts.clear()
        sess.pending_model_spec = None
        sess.turns = 0
        sess.input_tokens = 0
        sess.output_tokens = 0
        sess.cache_read_tokens = 0
        sess.requests = 0
        sess.compactions = 0
        sess.status = "idle"
        _persist_session(sess)
        await _record_checkpoint(sess, 0)
        return sess.to_info()

    @app.post(
        "/api/sessions/{session_id}/mcp/project-approval",
        response_model=SessionInfo,
    )
    async def resolve_project_mcp_approval(
        session_id: str, req: ProjectMcpApprovalRequest
    ) -> Any:
        sess = await _get_session(session_id)
        if sess.active_turn:
            raise HTTPException(
                status_code=409,
                detail="Cannot change project MCP approval while a turn is running.",
            )
        if sess.mcp_session is None or sess.workspace_root is None:
            raise HTTPException(
                status_code=404,
                detail="No MCP session available for this session.",
            )
        proj_path = sess.mcp_session.project_config_path
        if proj_path is None or not proj_path.is_file():
            raise HTTPException(
                status_code=404,
                detail="No project MCP config found for this session.",
            )
        if req.decision == "decline":
            try:
                record_project_approval(
                    proj_path,
                    sess.workspace_root,
                    "declined",
                    expected_fingerprint=req.fingerprint,
                )
            except ApprovalFingerprintMismatchError:
                fresh_summary = build_project_approval_summary(
                    proj_path, sess.workspace_root
                ).to_dict()
                return JSONResponse(
                    status_code=409,
                    content={
                        "detail": APPROVAL_MISMATCH_DETAIL,
                        "project_mcp_approval": fresh_summary,
                    },
                )
            sess.mcp_session.decline_pending_project_servers()
            return sess.to_info()

        if not req.fingerprint:
            raise HTTPException(
                status_code=400,
                detail="fingerprint is required when approving a project MCP config.",
            )
        try:
            record_project_approval(
                proj_path,
                sess.workspace_root,
                "approved",
                expected_fingerprint=req.fingerprint,
            )
        except ApprovalFingerprintMismatchError:
            fresh_summary = build_project_approval_summary(
                proj_path, sess.workspace_root
            ).to_dict()
            return JSONResponse(
                status_code=409,
                content={
                    "detail": APPROVAL_MISMATCH_DETAIL,
                    "project_mcp_approval": fresh_summary,
                },
            )

        # Always connect servers freshly loaded from the approved file and verify
        # those exact parsed bytes still match the stored approval.
        reloaded = resolve_mcp_config(
            workspace_root=sess.workspace_root,
            mcp_config_path=mcp_config_path,
            mcp_enabled=mcp_enabled,
        )
        if approval_state_for_config(reloaded, sess.workspace_root) != "approved":
            fresh_summary = build_project_approval_summary(
                proj_path, sess.workspace_root
            ).to_dict()
            return JSONResponse(
                status_code=409,
                content={
                    "detail": (
                        "Project MCP config changed while loading; review the updated "
                        "summary and approve again."
                    ),
                    "project_mcp_approval": fresh_summary,
                },
            )
        await sess.mcp_session.add_entries(reloaded.ready_project_servers)

        old_agent = sess.runner.agent
        saved_history = list(old_agent.message_history)
        new_sandbox = _make_sandbox(sess.sandbox_type, sess.workspace_root)
        new_approver = _make_async_approver([sess])
        sess.mcp_session.set_policy(old_agent.policy)
        sess.mcp_session.set_approver(new_approver)
        try:
            new_agent = _build_session_agent(
                old_agent.agent_name,
                model_spec=old_agent.model_spec,
                max_steps_override=sess.max_steps_override,
                policy=old_agent.policy,
                approver=new_approver,
                sandbox=new_sandbox,
                workspace_root=sess.workspace_root,
                autonomous=False,
                mcp_session=sess.mcp_session,
                model_override_explicit=True,
            )
        except (ValueError, RuntimeError) as e:
            new_sandbox.close()
            raise HTTPException(status_code=400, detail=str(e)) from e
        new_agent.message_history = saved_history
        new_agent.trace_summaries = old_agent.trace_summaries
        new_agent.summarizer = old_agent.summarizer or default_summarizer
        sess.runner.agent = new_agent
        old_agent.close()
        return sess.to_info()

    @app.post(
        "/api/sessions/{session_id}/lsp/project-approval",
        response_model=SessionInfo,
    )
    async def resolve_project_lsp_approval(
        session_id: str, req: ProjectLspApprovalRequest
    ) -> Any:
        sess = await _get_session(session_id)
        if sess.active_turn:
            raise HTTPException(
                status_code=409,
                detail="Cannot change project LSP approval while a turn is running.",
            )
        is_docker = sess.sandbox_type == "docker"
        if is_docker:
            raise HTTPException(
                status_code=400,
                detail="LSP is disabled in the Docker sandbox.",
            )
        if sess.workspace_root is None:
            raise HTTPException(
                status_code=400,
                detail="No project folder is attached to this chat yet.",
            )
        artifacts = discover_project_lsp_artifacts(sess.workspace_root)
        if not artifacts.has_any:
            raise HTTPException(
                status_code=404,
                detail="No project-local LSP servers or runtimes found for this session.",
            )
        if req.decision == "decline":
            try:
                record_lsp_approval(
                    sess.workspace_root,
                    "declined",
                    expected_fingerprint=req.fingerprint,
                    artifacts=artifacts,
                )
            except LspApprovalFingerprintMismatchError:
                fresh = build_project_lsp_approval_info(
                    sess.workspace_root, is_docker_sandbox=False
                )
                return JSONResponse(
                    status_code=409,
                    content={
                        "detail": LSP_APPROVAL_MISMATCH_DETAIL,
                        "project_lsp_approval": fresh,
                    },
                )
            return sess.to_info()

        if not req.fingerprint:
            raise HTTPException(
                status_code=400,
                detail="fingerprint is required when approving project LSP artifacts.",
            )
        try:
            record_lsp_approval(
                sess.workspace_root,
                "approved",
                expected_fingerprint=req.fingerprint,
                artifacts=artifacts,
            )
        except LspApprovalFingerprintMismatchError:
            fresh = build_project_lsp_approval_info(
                sess.workspace_root, is_docker_sandbox=False
            )
            return JSONResponse(
                status_code=409,
                content={
                    "detail": LSP_APPROVAL_MISMATCH_DETAIL,
                    "project_lsp_approval": fresh,
                },
            )
        return sess.to_info()

    @app.post("/api/sessions/{session_id}/approvals/{call_id}")
    async def resolve_approval(
        session_id: str, call_id: str, req: ApprovalDecisionRequest
    ) -> dict[str, Any]:
        sess = await _get_session(session_id)
        fut = sess.pending_approvals.get(call_id)
        if fut is None or fut.done():
            raise HTTPException(
                status_code=404, detail=f"No pending approval '{call_id}'."
            )
        approval_ev = next(
            (
                e
                for e in reversed(sess.events)
                if e.get("event_type") == "ApprovalRequired"
                and e.get("call_id") == call_id
            ),
            None,
        )
        policy = sess.runner.agent.policy
        tool = str(approval_ev.get("tool_name", "")) if approval_ev else ""
        raw_args = approval_ev.get("args") if approval_ev else None
        approval_args: dict[str, Any] = raw_args if isinstance(raw_args, dict) else {}

        # F130: edit tools and single web tools can use allow_session without
        # --allow-api-auto-approve; session-wide "allow everything" (run_bash / MCP)
        # still requires --allow-api-auto-approve.
        allow_session_safe_tools = {
            "write_file",
            "edit_file",
            "web_fetch",
            "web_search",
        }
        if (
            req.decision == "allow_session"
            and not allow_api_auto_approve
            and tool not in allow_session_safe_tools
        ):
            raise HTTPException(
                status_code=403,
                detail="Session-wide allow_session is disabled unless --allow-api-auto-approve is enabled.",
            )

        if approval_ev is not None and (
            "once_only" in approval_ev or "hard_floor" in approval_ev
        ):
            is_once_only = bool(
                approval_ev.get("once_only") or approval_ev.get("hard_floor")
            )
        else:
            is_once_only = bool(
                tool and policy.evaluate_detailed(tool, approval_args).once_only
            )
        pending_eval = sess.pending_approval_results.get(call_id)
        effective_decision = req.decision
        reason_override: str | None = None
        added_command_entry: dict[str, Any] | None = None
        released_call_ids: list[str] = []

        git_viewing_enabled = False
        web_access_enabled = False

        if req.decision == "allow_git_viewing_session":
            if tool != "run_bash":
                raise HTTPException(
                    status_code=400,
                    detail="Allow Git viewing commands in this session is only supported for shell commands (run_bash).",
                )
            if is_once_only:
                raise HTTPException(
                    status_code=400,
                    detail="This prompt is once-only and cannot enable session Git viewing commands.",
                )
            if not policy.allow_project_commands or sess.workspace_root is None:
                raise HTTPException(
                    status_code=400,
                    detail="Session Git viewing allowance is not available in this session.",
                )
            cmd_text = str(approval_args.get("command", ""))
            workdir_text = str(approval_args.get("workdir", "."))
            git_ok, git_reason = is_git_viewing_command_eligible(
                cmd_text,
                workspace_root=sess.workspace_root,
                workdir=workdir_text,
            )
            if not git_ok:
                raise HTTPException(
                    status_code=400,
                    detail=f"This command does not qualify for Git viewing commands in this session ({git_reason}).",
                )
            # In-memory only (never saved, cleared on restart, scoped to this chat only).
            policy.allow_git_viewing_session = True
            git_viewing_enabled = True
            reason_override = "Allowed Git viewing commands in this session"
        elif req.decision == "allow_project":
            if tool != "run_bash":
                raise HTTPException(
                    status_code=400,
                    detail="Project-level always-allow is only supported for shell commands (run_bash).",
                )
            if is_once_only:
                raise HTTPException(
                    status_code=400,
                    detail="This prompt is once-only and cannot be added to the project always-allow list.",
                )
            cmd_text = str(approval_args.get("command", ""))
            workdir_text = str(approval_args.get("workdir", "."))
            eligible, elig_reason = is_always_allow_eligible(cmd_text)
            if not eligible or sess.workspace_root is None:
                raise HTTPException(
                    status_code=400,
                    detail=f"Cannot always-allow this command ({elig_reason or 'not eligible'}).",
                )
            cwd_rel = normalize_cwd_rel(sess.workspace_root, workdir_text)
            if cwd_rel is None:
                raise HTTPException(
                    status_code=400,
                    detail="Cannot always-allow a command whose working directory is outside the project.",
                )
            saved_entry = cmd_store.add(
                project_root=sess.workspace_root,
                command=cmd_text,
                cwd_rel=cwd_rel,
                sandbox_type=sess.sandbox_type,
                session_id=sess.session_id,
            )
            added_command_entry = saved_entry.to_dict()
            reason_override = "Allowed for this project"
        elif req.decision == "allow_until_changed":
            if (
                pending_eval is not None
                and pending_eval.provenance_matches
                and policy.provenance_tracker is not None
            ):
                policy.provenance_tracker.approve_matches(
                    pending_eval.provenance_matches
                )
                reason_override = f"{pending_eval.reason} [approved until changed]"
        elif req.decision == "allow_session":
            if is_once_only:
                effective_decision = "allow"
            else:
                if tool in {"write_file", "edit_file"}:
                    if policy.mode == "supervised":
                        policy.mode = "auto_edits"
                elif tool in WEB_ACCESS_TOOLS:
                    # F232: allowing web access for this session covers both web_search and web_fetch.
                    policy.allowed_tools.update(WEB_ACCESS_TOOLS)
                    web_access_enabled = True
                    reason_override = "Allowed web access for this session"
                elif tool and tool not in BUILTIN_TOOL_NAMES:
                    policy.allowed_tools.add(tool)
                else:
                    policy.mode = "full_access"
                _persist_session(sess)
        allowed = req.decision in {
            "allow",
            "allow_session",
            "allow_project",
            "allow_git_viewing_session",
            "allow_until_changed",
        }
        if effective_decision == "allow_git_viewing_session":
            reply = ApprovalReply(
                decision="allow_git_viewing_session",
                decided_by="user_web",
                source_override="git_viewing_session",
                reason_override=reason_override
                or "Allowed Git viewing commands in this session",
            )
        elif effective_decision == "allow_project":
            reply = ApprovalReply(
                decision="allow_project",
                decided_by="user_web",
                source_override="project_allowlist",
                reason_override=reason_override or "Allowed for this project",
            )
        elif effective_decision == "allow_session":
            reply = ApprovalReply(decision="allow_session", decided_by="user_web")
        elif allowed:
            reply = ApprovalReply(
                decision="allow_once",
                decided_by="user_web",
                reason_override=reason_override,
            )
        else:
            reply = ApprovalReply(decision="deny", decided_by="user_web")
        fut.set_result(reply)
        resolved_rec = _record_and_persist_event(
            sess,
            {
                "ts": _utc_now(),
                "event_type": "ApprovalResolved",
                "call_id": call_id,
                "decision": effective_decision,
            },
        )
        sess.publish_event(resolved_rec)

        # F232: when web access is allowed for this session, release any sibling waiting
        # web requests in THIS session only, re-checking each against the policy rules
        # first and never releasing once-only requests.
        if web_access_enabled:
            for other_cid, other_fut in list(sess.pending_approvals.items()):
                if other_cid == call_id or other_fut.done():
                    continue
                other_ev = next(
                    (
                        e
                        for e in reversed(sess.events)
                        if e.get("event_type") == "ApprovalRequired"
                        and e.get("call_id") == other_cid
                    ),
                    None,
                )
                raw_entry = sess.pending_approval_args.get(other_cid)
                if raw_entry is not None:
                    other_tool, other_args = raw_entry
                elif other_ev is not None:
                    other_tool = str(other_ev.get("tool_name", ""))
                    ev_args = other_ev.get("args")
                    if not isinstance(ev_args, dict):
                        continue
                    other_args = ev_args
                else:
                    continue
                if other_tool not in WEB_ACCESS_TOOLS:
                    continue
                other_pending_eval = sess.pending_approval_results.get(other_cid)
                if (
                    other_ev is not None
                    and (other_ev.get("once_only") or other_ev.get("hard_floor"))
                ) or (other_pending_eval is not None and other_pending_eval.once_only):
                    continue
                recheck = policy.evaluate_detailed(other_tool, other_args)
                if recheck.decision is not Decision.ALLOW or recheck.once_only:
                    continue
                other_fut.set_result(
                    ApprovalReply(
                        decision="allow_session",
                        decided_by="user_web",
                        source_override="allowed_tools",
                        reason_override="Allowed web access for this session",
                    )
                )
                other_resolved = _record_and_persist_event(
                    sess,
                    {
                        "ts": _utc_now(),
                        "event_type": "ApprovalResolved",
                        "call_id": other_cid,
                        "decision": "allow_session",
                    },
                )
                sess.publish_event(other_resolved)
                released_call_ids.append(other_cid)

        # When Git viewing commands are allowed for this session, release any sibling
        # pending Git viewing approvals in THIS session only.
        if git_viewing_enabled:
            for other_cid, other_fut in list(sess.pending_approvals.items()):
                if other_cid == call_id or other_fut.done():
                    continue
                other_ev = next(
                    (
                        e
                        for e in reversed(sess.events)
                        if e.get("event_type") == "ApprovalRequired"
                        and e.get("call_id") == other_cid
                    ),
                    None,
                )
                if other_ev is None or other_ev.get("tool_name") != "run_bash":
                    continue
                if other_ev.get("once_only") or other_ev.get("hard_floor"):
                    continue
                other_args = other_ev.get("args")
                if not isinstance(other_args, dict):
                    continue
                recheck = policy.evaluate_detailed("run_bash", other_args)
                if (
                    recheck.decision is not Decision.ALLOW
                    or recheck.source != "git_viewing_session"
                ):
                    continue
                other_fut.set_result(
                    ApprovalReply(
                        decision="allow_git_viewing_session",
                        decided_by="user_web",
                        source_override="git_viewing_session",
                        reason_override="Allowed Git viewing commands in this session",
                    )
                )
                other_resolved = _record_and_persist_event(
                    sess,
                    {
                        "ts": _utc_now(),
                        "event_type": "ApprovalResolved",
                        "call_id": other_cid,
                        "decision": "allow_git_viewing_session",
                    },
                )
                sess.publish_event(other_resolved)
                released_call_ids.append(other_cid)

        # Phase 2 #3: when a command becomes allowed for the project, release any other
        # waiting approval requests for the exact same command, folder, project, and sandbox.
        if added_command_entry is not None:
            target_proj = added_command_entry["project_root"]
            target_cmd = added_command_entry["command"]
            target_cwd = added_command_entry["cwd_rel"]
            target_sbx = added_command_entry["sandbox_type"]
            for other_sess in list(sessions.values()):
                if (
                    other_sess.workspace_root is None
                    or str(resolve_project_root(other_sess.workspace_root))
                    != target_proj
                    or other_sess.sandbox_type != target_sbx
                ):
                    continue
                for other_cid, other_fut in list(other_sess.pending_approvals.items()):
                    if other_cid == call_id or other_fut.done():
                        continue
                    other_ev = next(
                        (
                            e
                            for e in reversed(other_sess.events)
                            if e.get("event_type") == "ApprovalRequired"
                            and e.get("call_id") == other_cid
                        ),
                        None,
                    )
                    if other_ev is None or other_ev.get("tool_name") != "run_bash":
                        continue
                    if other_ev.get("once_only") or other_ev.get("hard_floor"):
                        continue
                    other_args = other_ev.get("args")
                    if not isinstance(other_args, dict):
                        continue
                    other_cmd = str(other_args.get("command", ""))
                    other_cwd = normalize_cwd_rel(
                        other_sess.workspace_root, str(other_args.get("workdir", "."))
                    )
                    if other_cmd == target_cmd and other_cwd == target_cwd:
                        recheck = other_sess.runner.agent.policy.evaluate_detailed(
                            "run_bash", other_args
                        )
                        if recheck.decision is not Decision.ALLOW:
                            continue
                        other_fut.set_result(
                            ApprovalReply(
                                decision="allow_project",
                                decided_by="user_web",
                                source_override="project_allowlist",
                                reason_override="Allowed for this project",
                            )
                        )
                        other_resolved = _record_and_persist_event(
                            other_sess,
                            {
                                "ts": _utc_now(),
                                "event_type": "ApprovalResolved",
                                "call_id": other_cid,
                                "decision": "allow_project",
                            },
                        )
                        other_sess.publish_event(other_resolved)
                        released_call_ids.append(other_cid)

        return {
            "call_id": call_id,
            "approved": allowed,
            "hard_floor": is_once_only,
            "once_only": is_once_only,
            "permission_mode": policy.mode,
            "auto_approve": policy.auto_approve,
            "allowed_tools": sorted(policy.allowed_tools),
            **(
                {"allowed_command": added_command_entry}
                if added_command_entry is not None
                else {}
            ),
            **({"released_call_ids": released_call_ids} if released_call_ids else {}),
        }

    @app.post("/api/sessions/{session_id}/input/{request_id}")
    async def resolve_human_input(
        session_id: str, request_id: str, req: HumanInputDecisionRequest
    ) -> dict[str, Any]:
        sess = await _get_session(session_id)
        if request_id in sess.resolved_input_ids:
            raise HTTPException(
                status_code=409,
                detail=f"Input request '{request_id}' has already been answered.",
            )
        if request_id in sess.expired_input_ids:
            raise HTTPException(
                status_code=409,
                detail=f"Input request '{request_id}' has expired.",
            )
        fut = sess.pending_inputs.get(request_id)
        pending_req = sess.pending_input_requests.get(request_id)
        if fut is None or fut.done() or pending_req is None:
            # Inspect persisted events to give a clear 409 for already-answered/expired requests
            for ev in reversed(sess.events):
                if ev.get("request_id") == request_id:
                    et = ev.get("event_type")
                    if et == "QuestionAnswered":
                        raise HTTPException(
                            status_code=409,
                            detail=f"Input request '{request_id}' has already been answered.",
                        )
                    if et in {"QuestionExpired", "QuestionAsked"}:
                        raise HTTPException(
                            status_code=409,
                            detail=f"Input request '{request_id}' has expired.",
                        )
            raise HTTPException(
                status_code=404,
                detail=f"No pending input request '{request_id}'.",
            )

        if (
            pending_req.kind == "plan_approval"
            and not req.cancelled
            and req.plan_decision not in {"approve", "approve_auto_edits", "reject"}
        ):
            raise HTTPException(
                status_code=400,
                detail="plan_decision must be 'approve', 'approve_auto_edits', or 'reject'.",
            )

        reply = HumanInputResponse(
            answer=req.answer,
            selected_option=req.selected_option,
            plan_decision=req.plan_decision,
            answered_by="user_web",
            cancelled=req.cancelled,
        )
        sess.resolved_input_ids.add(request_id)
        sess.pending_inputs.pop(request_id, None)
        sess.pending_input_requests.pop(request_id, None)
        fut.set_result(reply)
        return {
            "request_id": request_id,
            "kind": pending_req.kind,
            "status": "answered",
        }

    async def _emit_queue_updated(sess: _ManagedSession) -> None:
        record: dict[str, Any] = {
            "ts": _utc_now(),
            "event_type": "QueueUpdated",
            "queued": sess.queued_list(),
        }
        redacted = _record_and_persist_event(sess, record)
        sess.publish_event(redacted)

    @app.get("/api/sessions/{session_id}/files")
    async def list_session_files(
        session_id: str,
        q: str = Query(default=""),
        limit: int = Query(default=50, ge=1, le=200),
    ) -> dict[str, Any]:
        """List non-ignored workspace files inside the session's folder for ``@`` mentions."""
        sess = await _get_session(session_id)
        if sess.workspace_root is None or not sess.workspace_root.is_dir():
            return {"files": [], "truncated": False}
        files, truncated = await asyncio.to_thread(
            list_workspace_files, sess.workspace_root, query=q, limit=limit
        )
        return {"files": files, "truncated": truncated}

    @app.get("/api/sessions/{session_id}/queue")
    async def list_queued_prompts(session_id: str) -> dict[str, Any]:
        sess = await _get_session(session_id)
        return {"queued": sess.queued_list()}

    @app.post("/api/sessions/{session_id}/queue")
    async def queue_prompt(session_id: str, req: TurnRequest) -> dict[str, Any]:
        sess = await _get_session(session_id)
        if sess.attaching_workspace:
            raise HTTPException(
                status_code=409,
                detail="A folder is being attached to this chat. Please wait a moment and try again.",
            )
        prompt = req.prompt.strip()
        if not prompt:
            raise HTTPException(status_code=400, detail="Prompt must not be empty.")
        if len(prompt.encode("utf-8")) > MAX_QUEUED_PROMPT_BYTES:
            raise HTTPException(
                status_code=413, detail="Queued message is too long (max 32 KB)."
            )
        if not sess.active_turn:
            return {"status": "idle", "queued": sess.queued_list()}
        if len(sess.queued_prompts) >= MAX_QUEUED_PROMPTS:
            raise HTTPException(
                status_code=429, detail="Queue is full (max 20 messages)."
            )
        item = _QueuedPrompt(queue_id=uuid.uuid4().hex[:8], prompt=prompt)
        sess.queued_prompts.append(item)
        await _emit_queue_updated(sess)
        return {
            "status": "queued",
            "queue_id": item.queue_id,
            "queued": sess.queued_list(),
        }

    @app.patch("/api/sessions/{session_id}/queue/{queue_id}")
    async def update_queued_prompt(
        session_id: str, queue_id: str, req: UpdateQueuedPromptRequest
    ) -> dict[str, Any]:
        """Edit a waiting message's text and/or toggle its hold state while editing (M50 PR 2B)."""
        sess = await _get_session(session_id)
        target = next((q for q in sess.queued_prompts if q.queue_id == queue_id), None)
        if target is None:
            raise HTTPException(
                status_code=404, detail=f"Queued message '{queue_id}' not found."
            )
        if req.prompt is not None:
            cleaned = req.prompt.strip()
            if not cleaned:
                raise HTTPException(status_code=400, detail="Prompt must not be empty.")
            if len(cleaned.encode("utf-8")) > MAX_QUEUED_PROMPT_BYTES:
                raise HTTPException(
                    status_code=413, detail="Queued message is too long (max 32 KB)."
                )
            target.prompt = cleaned
        if req.held is not None:
            target.held = req.held
            if not req.held and sess.active_turn:
                target.paused = False
            elif not sess.active_turn:
                target.paused = True
        await _emit_queue_updated(sess)
        return {"item": target.to_dict(), "queued": sess.queued_list()}

    @app.post("/api/sessions/{session_id}/queue/reorder")
    async def reorder_queued_prompts(
        session_id: str, req: ReorderQueuedPromptsRequest
    ) -> dict[str, Any]:
        """Reorder waiting messages without losing or duplicating concurrently drained items."""
        sess = await _get_session(session_id)
        if len(set(req.queue_ids)) != len(req.queue_ids):
            raise HTTPException(
                status_code=400, detail="queue_ids must not contain duplicates."
            )
        by_id = {q.queue_id: q for q in sess.queued_prompts}
        reordered: list[_QueuedPrompt] = []
        seen: set[str] = set()
        for qid in req.queue_ids:
            item = by_id.get(qid)
            if item is not None:
                reordered.append(item)
                seen.add(qid)
        for item in sess.queued_prompts:
            if item.queue_id not in seen:
                reordered.append(item)
        sess.queued_prompts = reordered
        await _emit_queue_updated(sess)
        return {"queued": sess.queued_list()}

    @app.post("/api/sessions/{session_id}/queue/{queue_id}/send")
    async def send_queued_prompt_now(session_id: str, queue_id: str) -> dict[str, Any]:
        """Atomically send a waiting message now (steer if busy, or start a turn if paused/idle)."""
        sess = await _get_session(session_id)
        if sess.attaching_workspace:
            raise HTTPException(
                status_code=409,
                detail="A folder is being attached to this chat. Please wait a moment and try again.",
            )
        idx = next(
            (i for i, q in enumerate(sess.queued_prompts) if q.queue_id == queue_id),
            None,
        )
        if idx is None:
            raise HTTPException(
                status_code=404, detail=f"Queued message '{queue_id}' not found."
            )
        if sess.active_turn:
            if len(sess.runner.pending_steers()) >= MAX_QUEUED_PROMPTS:
                raise HTTPException(
                    status_code=429,
                    detail="Too many waiting steer messages (max 20).",
                )
            item = sess.queued_prompts.pop(idx)
            steer_item = sess.runner.steer(item.prompt)
            if steer_item is None:
                # Turn is finalizing right now; place at front so it runs next without loss.
                item.held = False
                item.paused = False
                sess.queued_prompts.insert(0, item)
                await _emit_queue_updated(sess)
                return {
                    "status": "queued",
                    "queue_id": item.queue_id,
                    "queued": sess.queued_list(),
                    "pending_steers": sess.pending_steers_list(),
                }
            await _emit_queue_updated(sess)
            return {
                "status": "steering",
                "steer_id": steer_item.steer_id,
                "queue_id": queue_id,
                "queued": sess.queued_list(),
                "pending_steers": sess.pending_steers_list(),
            }
        # Idle (paused queue): validate workspace before popping so nothing is lost on error.
        if sess.workspace_root is not None and not sess.workspace_root.is_dir():
            raise HTTPException(
                status_code=400,
                detail=(
                    f"This chat's folder no longer exists: '{sess.workspace_root}'. "
                    "Start a new session in an existing folder."
                ),
            )
        item = sess.queued_prompts.pop(idx)
        for remaining in sess.queued_prompts:
            if not remaining.held:
                remaining.paused = False
        await _emit_queue_updated(sess)
        _start_session_producer(sess, item.prompt)
        return {
            "status": "started",
            "queue_id": queue_id,
            "queued": sess.queued_list(),
            "session": sess.to_info().model_dump(),
        }

    @app.delete("/api/sessions/{session_id}/queue/{queue_id}")
    async def remove_queued_prompt(session_id: str, queue_id: str) -> dict[str, Any]:
        sess = await _get_session(session_id)
        before = len(sess.queued_prompts)
        sess.queued_prompts = [q for q in sess.queued_prompts if q.queue_id != queue_id]
        if len(sess.queued_prompts) == before:
            raise HTTPException(
                status_code=404, detail=f"Queued message '{queue_id}' not found."
            )
        await _emit_queue_updated(sess)
        return {"removed": queue_id, "queued": sess.queued_list()}

    @app.post("/api/sessions/{session_id}/steer")
    async def steer_session(session_id: str, req: TurnRequest) -> dict[str, Any]:
        """Inject a mid-turn steer message without cancelling the running turn (M45)."""
        sess = await _get_session(session_id)
        prompt = req.prompt.strip()
        if not prompt:
            raise HTTPException(status_code=400, detail="Prompt must not be empty.")
        if len(prompt.encode("utf-8")) > MAX_QUEUED_PROMPT_BYTES:
            raise HTTPException(
                status_code=413, detail="Steer message is too long (max 32 KB)."
            )
        if not sess.active_turn:
            return {
                "status": "idle",
                "killed_command": False,
                "queued": sess.queued_list(),
                "pending_steers": [],
            }
        if len(sess.runner.pending_steers()) >= MAX_QUEUED_PROMPTS:
            raise HTTPException(
                status_code=429,
                detail="Too many waiting steer messages (max 20).",
            )
        item = sess.runner.steer(prompt)
        if item is None:
            # Session is still busy wrapping up the turn (final reply, checkpoint,
            # or trace indexing), so the runner is no longer accepting steers.
            # Queue the message for the next turn instead of returning "idle".
            if len(sess.queued_prompts) >= MAX_QUEUED_PROMPTS:
                raise HTTPException(
                    status_code=429, detail="Queue is full (max 20 messages)."
                )
            q_item = _QueuedPrompt(queue_id=uuid.uuid4().hex[:8], prompt=prompt)
            sess.queued_prompts.append(q_item)
            await _emit_queue_updated(sess)
            return {
                "status": "queued",
                "queue_id": q_item.queue_id,
                "killed_command": False,
                "queued": sess.queued_list(),
                "pending_steers": sess.pending_steers_list(),
            }
        return {
            "status": "steering",
            "steer_id": item.steer_id,
            "queue_id": item.steer_id,
            "killed_command": False,
            "queued": sess.queued_list(),
            "pending_steers": sess.pending_steers_list(),
        }

    @app.post("/api/sessions/{session_id}/interrupt")
    async def interrupt_session(session_id: str, req: TurnRequest) -> dict[str, Any]:
        """Cancel the running turn (including any running command) and run ``req.prompt`` right away."""
        sess = await _get_session(session_id)
        prompt = req.prompt.strip()
        if not prompt:
            raise HTTPException(status_code=400, detail="Prompt must not be empty.")
        if len(prompt.encode("utf-8")) > MAX_QUEUED_PROMPT_BYTES:
            raise HTTPException(
                status_code=413, detail="Interrupt message is too long (max 32 KB)."
            )
        if not sess.active_turn:
            return {
                "status": "idle",
                "killed_command": False,
                "queued": sess.queued_list(),
            }
        if len(sess.queued_prompts) >= MAX_QUEUED_PROMPTS:
            raise HTTPException(
                status_code=429, detail="Queue is full (max 20 messages)."
            )
        returned_steers = sess.runner.drain_undelivered_steers()
        if returned_steers and sess.tracer is not None:
            for s_txt in returned_steers:
                sess.tracer.log_event(SteerReturned(text=s_txt, reason="interrupted"))
        item = _QueuedPrompt(queue_id=uuid.uuid4().hex[:8], prompt=prompt)
        sess.queued_prompts.insert(0, item)
        queued_snapshot = sess.queued_list()
        await _emit_queue_updated(sess)
        killed = _cancel_active_turn(sess, reason="interrupted")
        return {
            "status": "interrupting",
            "queue_id": item.queue_id,
            "killed_command": killed,
            "queued": queued_snapshot,
            "returned_steers": returned_steers,
        }

    @app.post("/api/sessions/{session_id}/cancel")
    async def cancel_session_turn(session_id: str) -> dict[str, Any]:
        sess = await _get_session(session_id)
        waiting_steers = sess.runner.drain_undelivered_steers()
        if waiting_steers and sess.tracer is not None:
            for s_txt in waiting_steers:
                sess.tracer.log_event(SteerReturned(text=s_txt, reason="cancelled"))
        waiting_queued = [q.prompt for q in sess.queued_prompts]
        returned_messages = [*waiting_steers, *waiting_queued]
        if returned_messages:
            sess.returned_messages_on_cancel.extend(returned_messages)
        sess.queued_prompts.clear()
        if sess.active_turn:
            killed = _cancel_active_turn(sess, reason="cancelled")
        else:
            killed = sess.runner.agent.sandbox.cancel_running()
        await _emit_queue_updated(sess)
        return {
            "status": "cancelled",
            "killed_command": killed,
            "queued": [],
            "pending_steers": [],
            "returned_messages": returned_messages,
        }

    @app.post("/api/sessions/{session_id}/todos/clear")
    async def clear_session_todos(session_id: str) -> dict[str, Any]:
        sess = await _get_session(session_id)
        if sess.active_turn:
            raise HTTPException(
                status_code=409,
                detail=f"Cannot clear todos while a turn is running for session '{session_id}'.",
            )
        clear_ev = sess.runner.clear_todos()
        if sess.tracer is not None:
            sess.tracer.log_event(clear_ev)
        record = {
            "ts": _utc_now(),
            "event_type": "TodoUpdated",
            **clear_ev.model_dump(),
        }
        redacted = _record_and_persist_event(sess, record)
        _persist_session(sess)
        return {
            "event": redacted,
            "session": sess.to_info().model_dump(),
        }

    @app.post("/api/sessions/{session_id}/budget")
    async def update_session_budget(
        session_id: str, req: BudgetUpdateRequest
    ) -> dict[str, Any]:
        sess = await _get_session(session_id)
        if req.command is not None:
            ok, message = apply_budget_slash_command(
                sess.runner.budget_tracker, req.command
            )
            if not ok:
                raise HTTPException(status_code=400, detail=message)
            return {
                "message": message,
                "budget": sess.runner.budget_tracker.snapshot(),
                "session": sess.to_info().model_dump(),
            }
        lim = sess.runner.budget_tracker.limits
        if req.max_turn_cost_usd is not None:
            if req.max_turn_cost_usd <= 0:
                raise HTTPException(
                    status_code=400, detail="max_turn_cost_usd must be > 0."
                )
            lim.max_turn_cost_usd = float(req.max_turn_cost_usd)
        if req.max_session_cost_usd is not None:
            if req.max_session_cost_usd <= 0:
                raise HTTPException(
                    status_code=400, detail="max_session_cost_usd must be > 0."
                )
            lim.max_session_cost_usd = float(req.max_session_cost_usd)
        if req.max_turn_tokens is not None:
            if req.max_turn_tokens <= 0:
                raise HTTPException(
                    status_code=400, detail="max_turn_tokens must be > 0."
                )
            lim.max_turn_tokens = int(req.max_turn_tokens)
        if req.max_session_tokens is not None:
            if req.max_session_tokens <= 0:
                raise HTTPException(
                    status_code=400, detail="max_session_tokens must be > 0."
                )
            lim.max_session_tokens = int(req.max_session_tokens)
        sess.runner.budget_tracker.last_breach = None
        return {
            "message": f"Budget limits: {lim.summary()}",
            "budget": sess.runner.budget_tracker.snapshot(),
            "session": sess.to_info().model_dump(),
        }

    @app.post("/api/sessions/{session_id}/verify")
    async def verify_session_now(session_id: str) -> dict[str, Any]:
        sess = await _get_session(session_id)
        if sess.attaching_workspace:
            raise HTTPException(
                status_code=409,
                detail="Cannot run checks while a folder is being attached.",
            )
        if sess.active_turn:
            raise HTTPException(
                status_code=409,
                detail=f"A turn is already running for session '{session_id}'.",
            )
        sess.cancel_reason = ""
        sess.turn_cancel_requested = False
        sess.finalizing_turn = False
        sess.active_turn = True
        sess.status = "running"
        emitted: list[dict[str, Any]] = []

        async def _run_verify_task() -> None:
            try:
                async for event in sess.runner.run_verify_now():
                    if sess.tracer is not None:
                        sess.tracer.log_event(event)
                    event_ts = (
                        event.decided_at
                        if isinstance(event, PermissionDecision) and event.decided_at
                        else _utc_now()
                    )
                    record = {
                        "ts": event_ts,
                        "event_type": type(event).__name__,
                        **event.model_dump(),
                    }
                    redacted = _record_and_persist_event(sess, record)
                    sess.publish_event(redacted)
                    emitted.append(redacted)
            except asyncio.CancelledError:
                if sess.cancel_reason:
                    stop_rec = _record_and_persist_event(
                        sess,
                        {
                            "ts": _utc_now(),
                            "event_type": "TurnStopped",
                            "reason": sess.cancel_reason,
                        },
                    )
                    sess.publish_event(stop_rec)
                    emitted.append(stop_rec)
                raise
            finally:
                sess.active_turn = False
                sess.active_turn_task = None
                sess.producer_task = None
                sess.turn_cancel_requested = False
                sess.finalizing_turn = False
                sess.status = "idle"
                sess.updated_at = _utc_now()
                _persist_session(sess)
                sess.close_subscribers()

        verify_task = asyncio.create_task(_run_verify_task())
        sess.active_turn_task = verify_task
        sess.producer_task = verify_task
        try:
            await asyncio.shield(verify_task)
        except asyncio.CancelledError:
            if verify_task.cancelled():
                return {
                    "events": emitted,
                    "session": sess.to_info().model_dump(),
                }
            raise
        return {
            "events": emitted,
            "session": sess.to_info().model_dump(),
        }

    def _apply_pending_model_if_needed(sess: _ManagedSession) -> None:
        """Apply a mid-turn selected model before the next turn or on turn end (M50 PR 2B)."""
        target = sess.pending_model_spec
        if not target:
            return
        sess.pending_model_spec = None
        if target == sess.runner.agent.model_spec:
            return
        old_model = sess.runner.agent.model_spec
        try:
            sess.runner.agent.switch_model(target)
        except Exception as exc:  # noqa: BLE001 - keep previous model on any switch failure
            fail_rec = _record_and_persist_event(
                sess,
                {
                    "ts": _utc_now(),
                    "event_type": "ModelSwitchFailed",
                    "requested_model_spec": target,
                    "model_spec": old_model,
                    "error": f"Could not switch to {target} ({exc}). Keeping {old_model}.",
                },
            )
            sess.publish_event(fail_rec)
            return
        switched_rec = _record_and_persist_event(
            sess,
            {
                "ts": _utc_now(),
                "event_type": "ModelSwitched",
                "model_spec": sess.runner.agent.model_spec,
            },
        )
        sess.publish_event(switched_rec)
        if sess.runner.agent.last_compaction is not None:
            sess.compactions += 1
            before_m, after_m, before_t, after_t = sess.runner.agent.last_compaction
            rep = sess.runner.agent.last_compaction_report
            comp_rec = _record_and_persist_event(
                sess,
                {
                    "ts": _utc_now(),
                    "event_type": "ContextCompacted",
                    "before_messages": before_m,
                    "after_messages": after_m,
                    "tokens_before": before_t,
                    "tokens_after": after_t,
                    "stages": rep.stages if rep else [],
                    "decision_tokens": rep.decision_tokens if rep else before_t,
                    "decision_source": rep.decision_source if rep else "estimate",
                    "estimated_tokens": rep.estimated_tokens if rep else before_t,
                    "summary_sha256": rep.summary_sha256 if rep else "",
                    "summary_chars": rep.summary_chars if rep else 0,
                    "summary_text": rep.summary_text if rep else "",
                },
            )
            sess.publish_event(comp_rec)

    def _start_session_producer(
        sess: _ManagedSession,
        initial_prompt: str,
        *,
        initial_subscriber: _EventSubscriber | None = None,
    ) -> None:
        """Start the server-owned turn producer for ``sess`` (shared by /turns and /queue/.../send)."""
        stripped_prompt = initial_prompt.strip()
        if (
            sess.turns == 0
            and not sess.title_user_set
            and sess.title == "New session"
            and stripped_prompt
            and not stripped_prompt.startswith(
                ("/verify", "/todos", "/checks", "/budget", "/plan")
            )
        ):
            auto_title = normalize_session_title(stripped_prompt.splitlines()[0][:80])
            if auto_title:
                sess.title = auto_title

        sess.active_turn = True
        if initial_subscriber is not None:
            sess.subscribers.add(initial_subscriber)
        sess.status = "running"
        # M50 PR 2B Check 1: when a new turn starts, paused messages that are no
        # longer being edited count as waiting again in their order; only items
        # still held for editing hold up themselves and items after them.
        unpaused_any = False
        for q_item in sess.queued_prompts:
            if q_item.paused and not q_item.held:
                q_item.paused = False
                unpaused_any = True
        if unpaused_any:
            q_rec = _record_and_persist_event(
                sess,
                {
                    "ts": _utc_now(),
                    "event_type": "QueueUpdated",
                    "queued": sess.queued_list(),
                },
            )
            sess.publish_event(q_rec)
        _persist_session(sess, touch_updated_at=True)

        async def _run_single_turn(prompt_text: str) -> bool:
            turn_had_error = False
            turns_before = sess.turns
            ran_tool = False
            trimmed = prompt_text.strip()
            if trimmed == "/budget" or trimmed.startswith("/budget "):
                arg = trimmed[len("/budget") :].strip()
                try:
                    _, reply_text = apply_budget_slash_command(
                        sess.runner.budget_tracker, arg
                    )
                    reply_ev = AssistantReply(
                        text=reply_text,
                        model_spec=sess.runner.agent.model_spec,
                        cost_usd=sess.runner.budget_tracker.turn_cost_usd_or_none,
                        session_cost_usd=sess.runner.budget_tracker.session_cost_usd_or_none,
                        session_tokens=sess.runner.budget_tracker.session_tokens,
                    )
                    record = {
                        "ts": _utc_now(),
                        "event_type": "AssistantReply",
                        **reply_ev.model_dump(),
                        "context_tokens": sess.current_context_tokens(),
                        "context_window": sess.current_context_window(),
                        "budget": sess.runner.budget_tracker.snapshot(),
                    }
                    redacted_record = _record_and_persist_event(sess, record)
                    sess.publish_event(redacted_record)
                finally:
                    _persist_session(sess)
                return False
            if trimmed == "/todos" or trimmed.startswith("/todos "):
                arg = trimmed[len("/todos") :].strip().lower()
                try:
                    if arg == "clear":
                        clear_ev = sess.runner.clear_todos()
                        if sess.tracer is not None:
                            sess.tracer.log_event(clear_ev)
                        todo_rec = _record_and_persist_event(
                            sess,
                            {
                                "ts": _utc_now(),
                                "event_type": "TodoUpdated",
                                **clear_ev.model_dump(),
                            },
                        )
                        sess.publish_event(todo_rec)
                        reply_text = "Todo list cleared."
                    elif not arg:
                        reply_text = format_todo_list(sess.runner.todos)
                    else:
                        reply_text = "Usage: /todos [clear]"
                    reply_ev = AssistantReply(
                        text=reply_text,
                        model_spec=sess.runner.agent.model_spec,
                    )
                    reply_rec = _record_and_persist_event(
                        sess,
                        {
                            "ts": _utc_now(),
                            "event_type": "AssistantReply",
                            **reply_ev.model_dump(),
                            "context_tokens": sess.current_context_tokens(),
                            "context_window": sess.current_context_window(),
                        },
                    )
                    sess.publish_event(reply_rec)
                finally:
                    _persist_session(sess)
                return False
            if trimmed == "/verify" or trimmed.startswith("/verify "):
                arg = trimmed[len("/verify") :].strip().lower()
                try:
                    if sess.workspace_root is None:
                        reply_ev = AssistantReply(
                            text=(
                                "No project folder is attached to this chat yet. "
                                "Choose a folder first to run checks."
                            ),
                            model_spec=sess.runner.agent.model_spec,
                        )
                        record = {
                            "ts": _utc_now(),
                            "event_type": "AssistantReply",
                            **reply_ev.model_dump(),
                            "context_tokens": sess.current_context_tokens(),
                            "context_window": sess.current_context_window(),
                        }
                        redacted_record = _record_and_persist_event(sess, record)
                        sess.publish_event(redacted_record)
                    elif arg == "now":
                        async for event in sess.runner.run_verify_now():
                            if sess.tracer is not None:
                                sess.tracer.log_event(event)
                            record = {
                                "ts": _utc_now(),
                                "event_type": type(event).__name__,
                                **event.model_dump(),
                            }
                            redacted_record = _record_and_persist_event(sess, record)
                            sess.publish_event(redacted_record)
                    else:
                        if arg == "on":
                            sess.runner.verify_enabled = True
                            status_line = format_verify_status_line(
                                sess.workspace_root,
                                explicit_command=sess.runner.verify_command,
                                enabled=True,
                                store_path=sess.runner.verify_approvals_path,
                            )
                            reply_text = (
                                f"Verify enabled for this session ({status_line})."
                            )
                        elif arg == "off":
                            sess.runner.verify_enabled = False
                            reply_text = "Verify disabled for this session."
                        elif arg in {"", "status"}:
                            status_line = format_verify_status_line(
                                sess.workspace_root,
                                explicit_command=sess.runner.verify_command,
                                enabled=sess.runner.verify_enabled,
                                store_path=sess.runner.verify_approvals_path,
                            )
                            reply_text = f"Verify: {status_line}"
                        else:
                            reply_text = "Usage: /verify [on|off|now|status]"
                        reply_ev = AssistantReply(
                            text=reply_text,
                            model_spec=sess.runner.agent.model_spec,
                        )
                        record = {
                            "ts": _utc_now(),
                            "event_type": "AssistantReply",
                            **reply_ev.model_dump(),
                            "context_tokens": sess.current_context_tokens(),
                            "context_window": sess.current_context_window(),
                        }
                        redacted_record = _record_and_persist_event(sess, record)
                        sess.publish_event(redacted_record)
                finally:
                    _persist_session(sess)
                return False
            if trimmed == "/plan" or trimmed.startswith("/plan "):
                arg = trimmed[len("/plan") :].strip().lower()
                try:
                    if arg == "status":
                        state_txt = (
                            "on (planning)"
                            if sess.runner.agent.policy.plan_mode
                            else "off"
                        )
                        reply_text = f"Plan mode: {state_txt}"
                    elif arg in {"", "toggle", "on", "off", "enter", "exit"}:
                        target_plan = (
                            not sess.runner.agent.policy.plan_mode
                            if arg in {"", "toggle"}
                            else arg in {"on", "enter"}
                        )
                        pm_ev = sess.runner.set_plan_mode(target_plan, source="user")
                        if pm_ev is not None:
                            if sess.tracer is not None:
                                sess.tracer.log_event(pm_ev)
                            pm_rec = _record_and_persist_event(
                                sess,
                                {
                                    "ts": _utc_now(),
                                    "event_type": "PlanModeChanged",
                                    **pm_ev.model_dump(),
                                },
                            )
                            sess.publish_event(pm_rec)
                            reply_text = (
                                "Plan mode ON — file edits are refused until your plan is approved."
                                if pm_ev.active
                                else f"Plan mode OFF (no plan approved; permission mode: {pm_ev.permission_mode})."
                            )
                        else:
                            reply_text = f"Plan mode is already {'on' if target_plan else 'off'}."
                    else:
                        reply_text = "Usage: /plan [on|off|status]"
                    reply_ev = AssistantReply(
                        text=reply_text,
                        model_spec=sess.runner.agent.model_spec,
                    )
                    reply_rec = _record_and_persist_event(
                        sess,
                        {
                            "ts": _utc_now(),
                            "event_type": "AssistantReply",
                            **reply_ev.model_dump(),
                            "context_tokens": sess.current_context_tokens(),
                            "context_window": sess.current_context_window(),
                        },
                    )
                    sess.publish_event(reply_rec)
                finally:
                    _persist_session(sess)
                return False
            if trimmed == "/checks" or trimmed.startswith("/checks "):
                arg = trimmed[len("/checks") :].strip().lower()
                try:
                    if arg == "on":
                        sess.checks_enabled = True
                        reply_text = (
                            "End-of-turn trace checks enabled for this session."
                        )
                    elif arg == "off":
                        sess.checks_enabled = False
                        reply_text = (
                            "End-of-turn trace checks disabled for this session."
                        )
                    elif arg in {"", "status"}:
                        state_txt = "on" if sess.checks_enabled else "off"
                        reply_text = (
                            f"Checks: {state_txt} (warn/error note at end of turn)"
                        )
                    else:
                        reply_text = "Usage: /checks [on|off|status]"
                    reply_ev = AssistantReply(
                        text=reply_text,
                        model_spec=sess.runner.agent.model_spec,
                    )
                    record = {
                        "ts": _utc_now(),
                        "event_type": "AssistantReply",
                        **reply_ev.model_dump(),
                        "context_tokens": sess.current_context_tokens(),
                        "context_window": sess.current_context_window(),
                    }
                    redacted_record = _record_and_persist_event(sess, record)
                    sess.publish_event(redacted_record)
                finally:
                    _persist_session(sess)
                return False
            start_turn = turns_before + 1
            start_copy_task: asyncio.Task[bool] | None = None
            turn_cancelled = False
            live_redactor = StreamingSecretRedactor()
            pending_live_text = ""
            last_live_flush_at = 0.0
            live_flush_timer: asyncio.Task[None] | None = None

            thinking_redactor = StreamingSecretRedactor()
            pending_live_thinking = ""
            last_thinking_flush_at = 0.0
            thinking_flush_timer: asyncio.Task[None] | None = None

            def _cancel_live_timer() -> None:
                nonlocal live_flush_timer
                if live_flush_timer is not None and not live_flush_timer.done():
                    live_flush_timer.cancel()
                live_flush_timer = None

            def _cancel_thinking_timer() -> None:
                nonlocal thinking_flush_timer
                if thinking_flush_timer is not None and not thinking_flush_timer.done():
                    thinking_flush_timer.cancel()
                thinking_flush_timer = None

            def _emit_live_text_now(*, flush_redactor: bool = False) -> None:
                nonlocal pending_live_text, last_live_flush_at
                _cancel_live_timer()
                if flush_redactor:
                    tail = live_redactor.flush()
                    if tail:
                        pending_live_text += tail
                if not pending_live_text:
                    return
                chunk = pending_live_text
                pending_live_text = ""
                last_live_flush_at = time.monotonic()
                sess.live_text += chunk
                sess.publish_live_event(
                    {
                        "ts": _utc_now(),
                        "event_type": "AssistantTextDelta",
                        "text": chunk,
                        "request_index": sess.live_request_index,
                    }
                )

            def _schedule_live_flush() -> None:
                nonlocal live_flush_timer
                if live_flush_timer is not None and not live_flush_timer.done():
                    return
                delay = max(
                    0.0,
                    live_flush_interval - (time.monotonic() - last_live_flush_at),
                )

                async def _delayed_flush() -> None:
                    await asyncio.sleep(delay)
                    _emit_live_text_now(flush_redactor=False)

                live_flush_timer = asyncio.create_task(_delayed_flush())

            def _reset_live_text() -> None:
                nonlocal pending_live_text
                _cancel_live_timer()
                live_redactor.reset()
                pending_live_text = ""
                sess.live_text = ""

            def _emit_live_thinking_now(*, flush_redactor: bool = False) -> None:
                nonlocal pending_live_thinking, last_thinking_flush_at
                _cancel_thinking_timer()
                if flush_redactor:
                    tail = thinking_redactor.flush()
                    if tail:
                        pending_live_thinking += tail
                if not pending_live_thinking:
                    return
                chunk = pending_live_thinking
                pending_live_thinking = ""
                last_thinking_flush_at = time.monotonic()
                sess.live_thinking += chunk
                sess.publish_live_event(
                    {
                        "ts": _utc_now(),
                        "event_type": "AssistantThinkingDelta",
                        "text": chunk,
                        "request_index": sess.live_request_index,
                    }
                )

            def _schedule_thinking_flush() -> None:
                nonlocal thinking_flush_timer
                if thinking_flush_timer is not None and not thinking_flush_timer.done():
                    return
                delay = max(
                    0.0,
                    live_flush_interval - (time.monotonic() - last_thinking_flush_at),
                )

                async def _delayed_thinking_flush() -> None:
                    await asyncio.sleep(delay)
                    _emit_live_thinking_now(flush_redactor=False)

                thinking_flush_timer = asyncio.create_task(_delayed_thinking_flush())

            def _reset_live_thinking() -> None:
                nonlocal pending_live_thinking
                _cancel_thinking_timer()
                thinking_redactor.reset()
                pending_live_thinking = ""
                sess.live_thinking = ""
                sess.live_thinking_started_at = 0.0

            live_output_buffers: dict[str, _LiveToolOutputBuffer] = {}

            def _cancel_output_timer(buf: _LiveToolOutputBuffer) -> None:
                if buf.flush_timer is not None and not buf.flush_timer.done():
                    buf.flush_timer.cancel()
                buf.flush_timer = None

            def _append_pending_output(
                buf: _LiveToolOutputBuffer,
                stream_name: Literal["stdout", "stderr"],
                piece: str,
            ) -> None:
                if not piece:
                    return
                if buf.pending_chunks and buf.pending_chunks[-1][0] == stream_name:
                    prev_s, prev_t = buf.pending_chunks[-1]
                    buf.pending_chunks[-1] = (prev_s, prev_t + piece)
                else:
                    buf.pending_chunks.append((stream_name, piece))
                buf.pending_chars += len(piece)
                if buf.pending_chars > MAX_LIVE_OUTPUT_TAIL_CHARS:
                    # Trim oldest pending text so fast floods (e.g. `yes`) stay O(1) in RAM.
                    excess = buf.pending_chars - MAX_LIVE_OUTPUT_TAIL_CHARS
                    while buf.pending_chunks and excess > 0:
                        s0, t0 = buf.pending_chunks[0]
                        if len(t0) <= excess:
                            excess -= len(t0)
                            buf.pending_chars -= len(t0)
                            buf.pending_chunks.pop(0)
                        else:
                            buf.pending_chunks[0] = (s0, t0[excess:])
                            buf.pending_chars -= excess
                            excess = 0

            def _emit_live_output_now(
                call_id: str, *, flush_redactors: bool = False
            ) -> None:
                buf = live_output_buffers.get(call_id)
                if buf is None:
                    return
                _cancel_output_timer(buf)
                if flush_redactors:
                    out_tail = buf.stdout_redactor.flush()
                    if out_tail:
                        _append_pending_output(buf, "stdout", out_tail)
                    err_tail = buf.stderr_redactor.flush()
                    if err_tail:
                        _append_pending_output(buf, "stderr", err_tail)
                if not buf.pending_chunks:
                    return
                to_send = buf.pending_chunks
                buf.pending_chunks = []
                buf.pending_chars = 0
                buf.last_flush_at = time.monotonic()
                entry = sess.live_tool_outputs.setdefault(
                    call_id, {"tool_name": buf.tool_name, "text": ""}
                )
                for stream_name, chunk_text in to_send:
                    if not chunk_text:
                        continue
                    entry["text"] = _trim_live_output_tail(entry["text"] + chunk_text)
                    sess.publish_live_event(
                        {
                            "ts": _utc_now(),
                            "event_type": "ToolOutputDelta",
                            "tool_call_id": call_id,
                            "tool_name": buf.tool_name,
                            "stream": stream_name,
                            "text": chunk_text,
                        }
                    )

            def _schedule_live_output_flush(call_id: str) -> None:
                buf = live_output_buffers.get(call_id)
                if buf is None:
                    return
                if buf.flush_timer is not None and not buf.flush_timer.done():
                    return
                delay = max(
                    0.0,
                    live_output_flush_interval - (time.monotonic() - buf.last_flush_at),
                )

                async def _delayed_out_flush() -> None:
                    await asyncio.sleep(delay)
                    _emit_live_output_now(call_id, flush_redactors=False)

                buf.flush_timer = asyncio.create_task(_delayed_out_flush())

            def _clear_live_tool_output(
                call_id: str, *, flush_first: bool = True
            ) -> None:
                if flush_first:
                    _emit_live_output_now(call_id, flush_redactors=True)
                buf = live_output_buffers.pop(call_id, None)
                if buf is not None:
                    _cancel_output_timer(buf)
                sess.live_tool_outputs.pop(call_id, None)

            def _clear_all_live_tool_outputs() -> None:
                for cid in list(live_output_buffers.keys()):
                    buf = live_output_buffers.pop(cid, None)
                    if buf is not None:
                        _cancel_output_timer(buf)
                sess.live_tool_outputs.clear()

            sess.clear_live_state()
            sess.live_request_index = 0

            try:
                start_copy_task = asyncio.create_task(
                    _record_turn_start(sess, start_turn)
                )
                await asyncio.shield(start_copy_task)
                async with aclosing(sess.runner.run_turn(prompt_text)) as turn_events:
                    async for event in turn_events:
                        if isinstance(event, TurnStage):
                            if (
                                sess.live_stage == "writing"
                                and event.stage != "writing"
                            ):
                                _emit_live_text_now(flush_redactor=True)
                            if sess.live_stage == "thinking":
                                if event.stage == "preparing_next_step":
                                    _emit_live_thinking_now(flush_redactor=False)
                                elif event.stage != "thinking":
                                    _emit_live_thinking_now(flush_redactor=True)
                            sess.set_live_stage(
                                event.stage,
                                tool_name=event.tool_name,
                                request_index=event.request_index,
                            )
                            continue
                        if isinstance(event, AssistantThinkingDelta):
                            if event.request_index:
                                sess.live_request_index = event.request_index
                            if sess.live_thinking_started_at <= 0.0:
                                sess.live_thinking_started_at = time.monotonic()
                            safe_chunk = thinking_redactor.feed(event.text)
                            if safe_chunk:
                                pending_live_thinking += safe_chunk
                                if (
                                    live_flush_interval <= 0.0
                                    or (time.monotonic() - last_thinking_flush_at)
                                    >= live_flush_interval
                                ):
                                    _emit_live_thinking_now(flush_redactor=False)
                                else:
                                    _schedule_thinking_flush()
                            continue
                        if isinstance(event, LiveThinkingReset):
                            _reset_live_thinking()
                            sess.publish_live_event(
                                {
                                    "ts": _utc_now(),
                                    "event_type": "LiveThinkingReset",
                                    **event.model_dump(),
                                }
                            )
                            continue
                        if isinstance(event, AssistantThinking):
                            _emit_live_thinking_now(flush_redactor=True)
                            safe_thinking = redact_secrets(event.text)
                            if safe_thinking.strip():
                                saved_t = store.append_thinking(
                                    sess.session_id,
                                    turn_index=start_turn,
                                    after_seq=max(0, sess.next_seq - 1),
                                    request_index=event.request_index
                                    or sess.live_request_index,
                                    text=safe_thinking,
                                    duration_ms=event.duration_ms,
                                    partial=event.partial,
                                    ts=_utc_now(),
                                )
                                sess.publish_live_event(
                                    {
                                        "ts": saved_t.ts,
                                        "event_type": "AssistantThinking",
                                        "id": saved_t.id,
                                        "turn_index": saved_t.turn_index,
                                        "after_seq": saved_t.after_seq,
                                        "request_index": saved_t.request_index,
                                        "text": saved_t.text,
                                        "duration_ms": saved_t.duration_ms,
                                        "partial": saved_t.partial,
                                    }
                                )
                            _reset_live_thinking()
                            continue
                        if isinstance(event, AssistantTextDelta):
                            if event.request_index:
                                sess.live_request_index = event.request_index
                            safe_chunk = live_redactor.feed(event.text)
                            if safe_chunk:
                                pending_live_text += safe_chunk
                                if (
                                    live_flush_interval <= 0.0
                                    or (time.monotonic() - last_live_flush_at)
                                    >= live_flush_interval
                                ):
                                    _emit_live_text_now(flush_redactor=False)
                                else:
                                    _schedule_live_flush()
                            continue
                        if isinstance(event, ToolOutputDelta):
                            cid = event.tool_call_id
                            if not cid or not event.text:
                                continue
                            buf = live_output_buffers.get(cid)
                            if buf is None:
                                buf = _LiveToolOutputBuffer(
                                    tool_call_id=cid,
                                    tool_name=event.tool_name or "run_bash",
                                )
                                live_output_buffers[cid] = buf
                            redactor = (
                                buf.stderr_redactor
                                if event.stream == "stderr"
                                else buf.stdout_redactor
                            )
                            safe_piece = redactor.feed(event.text)
                            if safe_piece:
                                _append_pending_output(buf, event.stream, safe_piece)
                                if (
                                    live_output_flush_interval <= 0.0
                                    or (time.monotonic() - buf.last_flush_at)
                                    >= live_output_flush_interval
                                ):
                                    _emit_live_output_now(cid, flush_redactors=False)
                                else:
                                    _schedule_live_output_flush(cid)
                            continue
                        if isinstance(event, LiveTextReset):
                            _reset_live_text()
                            sess.publish_live_event(
                                {
                                    "ts": _utc_now(),
                                    "event_type": "LiveTextReset",
                                    **event.model_dump(),
                                }
                            )
                            continue
                        if sess.tracer is not None:
                            sess.tracer.log_event(event)
                        if isinstance(event, (ProvenanceRecorded, ModelRequestStats)):
                            continue
                        if isinstance(event, AssistantNote):
                            _emit_live_text_now(flush_redactor=True)
                            _reset_live_text()
                        elif isinstance(event, VerifyStarted):
                            _emit_live_text_now(flush_redactor=True)
                            sess.set_live_stage("running_step", tool_name="verify")
                        elif isinstance(event, ContextCompacted):
                            sess.compactions += 1
                        elif isinstance(event, PlanModeChanged):
                            _persist_session(sess)
                        elif isinstance(event, ToolCallFinished):
                            ran_tool = True
                            if event.tool_call_id:
                                _clear_live_tool_output(
                                    event.tool_call_id, flush_first=True
                                )
                        elif isinstance(event, AssistantReply):
                            _emit_live_text_now(flush_redactor=True)
                            _reset_live_text()
                            _reset_live_thinking()
                            _clear_all_live_tool_outputs()
                            sess.clear_live_state()
                            sess.turns += 1
                            sess.input_tokens += event.input_tokens
                            sess.output_tokens += event.output_tokens
                            sess.cache_read_tokens += event.cache_read_tokens
                            sess.cache_write_tokens += event.cache_write_tokens
                            sess.requests += event.requests
                        elif isinstance(event, RunError):
                            _reset_live_text()
                            _reset_live_thinking()
                            _clear_all_live_tool_outputs()
                            sess.clear_live_state()
                            sess.publish_live_event(
                                {
                                    "ts": _utc_now(),
                                    "event_type": "LiveTextReset",
                                    "reason": "error",
                                    "request_index": sess.live_request_index,
                                }
                            )
                            sess.publish_live_event(
                                {
                                    "ts": _utc_now(),
                                    "event_type": "LiveThinkingReset",
                                    "reason": "error",
                                    "request_index": sess.live_request_index,
                                }
                            )
                            turn_had_error = True
                            sess.input_tokens += event.input_tokens
                            sess.output_tokens += event.output_tokens
                            sess.cache_read_tokens += event.cache_read_tokens
                            sess.cache_write_tokens += event.cache_write_tokens
                            sess.requests += event.requests
                        event_ts = (
                            event.decided_at
                            if isinstance(event, PermissionDecision)
                            and event.decided_at
                            else _utc_now()
                        )
                        record = {
                            "ts": event_ts,
                            "event_type": type(event).__name__,
                            **event.model_dump(),
                        }
                        if isinstance(event, (AssistantReply, RunError, BudgetWarning)):
                            record["context_tokens"] = sess.current_context_tokens()
                            record["context_window"] = sess.current_context_window()
                            record["budget"] = sess.runner.budget_tracker.snapshot()
                        if isinstance(event, RunError):
                            returned_steers = sess.runner.drain_undelivered_steers()
                            if returned_steers:
                                record["returned_messages"] = returned_steers
                                if sess.tracer is not None:
                                    for s_txt in returned_steers:
                                        sess.tracer.log_event(
                                            SteerReturned(text=s_txt, reason="error")
                                        )
                        redacted_record = _record_and_persist_event(sess, record)
                        sess.publish_event(redacted_record)
                        if isinstance(event, ToolCallFinished):
                            snapshot = list(
                                sess.runner.live_messages
                                or sess.runner.agent.message_history
                            )
                            if len(snapshot) != sess.last_saved_len:
                                sess.last_saved_len = len(snapshot)
                                await asyncio.to_thread(
                                    _persist_session,
                                    sess,
                                    conversation_override=snapshot,
                                )
            except asyncio.CancelledError:
                turn_cancelled = True
                raise
            finally:
                sess.finalizing_turn = True
                try:
                    _cancel_live_timer()
                    _cancel_thinking_timer()
                    if turn_cancelled and not turn_had_error:
                        t_tail = thinking_redactor.flush()
                        partial_thinking = (
                            sess.live_thinking + pending_live_thinking + t_tail
                        )
                        if partial_thinking.strip():
                            dur_ms = (
                                max(
                                    0,
                                    int(
                                        (
                                            time.monotonic()
                                            - sess.live_thinking_started_at
                                        )
                                        * 1000
                                    ),
                                )
                                if sess.live_thinking_started_at > 0.0
                                else 0
                            )
                            saved_pt = store.append_thinking(
                                sess.session_id,
                                turn_index=start_turn,
                                after_seq=max(0, sess.next_seq - 1),
                                request_index=sess.live_request_index,
                                text=redact_secrets(partial_thinking),
                                duration_ms=dur_ms,
                                partial=True,
                                ts=_utc_now(),
                            )
                            sess.publish_live_event(
                                {
                                    "ts": saved_pt.ts,
                                    "event_type": "AssistantThinking",
                                    "id": saved_pt.id,
                                    "turn_index": saved_pt.turn_index,
                                    "after_seq": saved_pt.after_seq,
                                    "request_index": saved_pt.request_index,
                                    "text": saved_pt.text,
                                    "duration_ms": saved_pt.duration_ms,
                                    "partial": True,
                                }
                            )
                        tail = live_redactor.flush()
                        partial_text = (
                            sess.live_text + pending_live_text + tail
                        ).strip()
                        if partial_text:
                            partial_note = AssistantNote(
                                text=partial_text,
                                request_index=sess.live_request_index,
                                partial=True,
                            )
                            if sess.tracer is not None:
                                sess.tracer.log_event(partial_note)
                            note_rec = _record_and_persist_event(
                                sess,
                                {
                                    "ts": _utc_now(),
                                    "event_type": "AssistantNote",
                                    **partial_note.model_dump(),
                                },
                            )
                            sess.publish_event(note_rec)
                    _reset_live_text()
                    _reset_live_thinking()
                    _clear_all_live_tool_outputs()
                    sess.clear_live_state()
                    # F133: persist any partial helper progress captured on Stop/cancel.
                    for stopped_hp in sess.runner.drain_stopped_helper_progress():
                        if sess.tracer is not None:
                            sess.tracer.log_event(stopped_hp)
                        hp_rec = _record_and_persist_event(
                            sess,
                            {
                                "ts": _utc_now(),
                                "event_type": "HelperProgress",
                                **stopped_hp.model_dump(),
                            },
                        )
                        sess.publish_event(hp_rec)
                    # F234: if Stop landed while the start copy was still running,
                    # wait for it to finish before deleting or keeping its ref.
                    if start_copy_task is not None and not start_copy_task.done():
                        with suppress(Exception):
                            await start_copy_task
                    if sess.turns == turns_before and ran_tool:
                        sess.turns += 1
                    if sess.turns > turns_before:
                        await _record_checkpoint(sess, sess.turns)
                    else:
                        await _delete_turn_start_safe(sess, start_turn)
                    _persist_session(sess, touch_updated_at=True)
                finally:
                    sess.finalizing_turn = False
                if sess.tracer is not None and not shutting_down:
                    turn_issues = await asyncio.to_thread(
                        index_and_check_trace_safe,
                        sess.tracer.path,
                        db_path=resolved_telemetry_db_path,
                        traces_root=traces_roots[0],
                        workspace_root=sess.workspace_root,
                    )
                    if sess.checks_enabled:
                        note = format_turn_issues_note(turn_issues)
                        if note:
                            notable = [
                                i.to_dict()
                                for i in turn_issues
                                if i.severity in ("error", "warn")
                            ]
                            check_record = {
                                "ts": _utc_now(),
                                "event_type": "ChecksNote",
                                "note": note,
                                "severity": (
                                    "error"
                                    if any(i["severity"] == "error" for i in notable)
                                    else "warn"
                                ),
                                "issues": notable,
                            }
                            redacted_check = _record_and_persist_event(
                                sess, check_record
                            )
                            sess.publish_event(redacted_check)
            return turn_had_error

        async def _producer() -> None:
            had_error = False
            outer_cancelled = False
            user_cancelled = False
            next_prompt: str | None = initial_prompt
            try:
                while next_prompt is not None:
                    sess.cancel_reason = ""
                    sess.turn_cancel_requested = False
                    sess.finalizing_turn = False
                    sess.status = "running"
                    _apply_pending_model_if_needed(sess)
                    turn_task = asyncio.create_task(_run_single_turn(next_prompt))
                    sess.active_turn_task = turn_task
                    try:
                        had_error = await turn_task
                    except asyncio.CancelledError:
                        reason = sess.cancel_reason
                        if not reason:
                            outer_cancelled = True
                            if not turn_task.done():
                                if (
                                    not sess.finalizing_turn
                                    and not sess.turn_cancel_requested
                                ):
                                    sess.turn_cancel_requested = True
                                    turn_task.cancel()
                                    sess.runner.agent.sandbox.cancel_running()
                                try:
                                    await turn_task
                                except asyncio.CancelledError:
                                    pass
                            raise
                        stop_rec: dict[str, Any] = {
                            "ts": _utc_now(),
                            "event_type": "TurnStopped",
                            "reason": reason,
                        }
                        if reason == "cancelled":
                            user_cancelled = True
                            extra_steers = sess.runner.drain_undelivered_steers()
                            if extra_steers and sess.tracer is not None:
                                for s_txt in extra_steers:
                                    sess.tracer.log_event(
                                        SteerReturned(text=s_txt, reason="cancelled")
                                    )
                            returned_all = [
                                *sess.returned_messages_on_cancel,
                                *extra_steers,
                            ]
                            sess.returned_messages_on_cancel = []
                            if returned_all:
                                stop_rec["returned_messages"] = returned_all
                        if reason == "cancelled":
                            sess.queued_prompts.clear()
                            await _emit_queue_updated(sess)
                        redacted_stop = _record_and_persist_event(sess, stop_rec)
                        sess.publish_event(redacted_stop)
                        _persist_session(sess)
                        if reason == "cancelled":
                            break
                    finally:
                        sess.active_turn_task = None

                    if (
                        sess.queued_prompts
                        and not sess.queued_prompts[0].held
                        and not sess.queued_prompts[0].paused
                    ):
                        queued_item = sess.queued_prompts.pop(0)
                        await _emit_queue_updated(sess)
                        next_prompt = queued_item.prompt
                    else:
                        if sess.queued_prompts:
                            changed_pause = False
                            for q_item in sess.queued_prompts:
                                if not q_item.paused:
                                    q_item.paused = True
                                    changed_pause = True
                            if changed_pause:
                                await _emit_queue_updated(sess)
                        next_prompt = None
            except asyncio.CancelledError:
                outer_cancelled = True
                raise
            finally:
                if outer_cancelled:
                    redacted_outer = _record_and_persist_event(
                        sess, {"ts": _utc_now(), "event_type": "TurnStopped"}
                    )
                    sess.publish_event(redacted_outer)
                    sess.queued_prompts.clear()
                elif user_cancelled:
                    sess.queued_prompts.clear()
                else:
                    _apply_pending_model_if_needed(sess)
                    if sess.queued_prompts:
                        for q_item in sess.queued_prompts:
                            q_item.paused = True
                if user_cancelled:
                    _apply_pending_model_if_needed(sess)
                sess.active_turn_task = None
                sess.cancel_reason = ""
                sess.turn_cancel_requested = False
                sess.finalizing_turn = False
                sess.active_turn = False
                sess.status = "error" if had_error else "idle"
                if sess.producer_task is asyncio.current_task():
                    sess.producer_task = None
                _persist_session(sess, touch_updated_at=True)
                sess.close_subscribers()

        # Server owns the producer task: closing/reloading the page only detaches sub_q (F146).
        sess.producer_task = asyncio.create_task(_producer())

    @app.post("/api/sessions/{session_id}/turns")
    async def stream_turn(
        session_id: str,
        req: TurnRequest,
        live: bool = Query(default=False),
    ) -> StreamingResponse:
        sess = await _get_session(session_id)
        if sess.attaching_workspace:
            raise HTTPException(
                status_code=409,
                detail="A folder is being attached to this chat. Please wait a moment and try again.",
            )
        if sess.workspace_root is not None and not sess.workspace_root.is_dir():
            raise HTTPException(
                status_code=400,
                detail=(
                    f"This chat's folder no longer exists: '{sess.workspace_root}'. "
                    "Start a new session in an existing folder."
                ),
            )
        if sess.active_turn:
            raise HTTPException(
                status_code=409,
                detail=f"A turn is already running for session '{session_id}'.",
            )
        sub_q: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
        sub = _EventSubscriber(queue=sub_q, include_live=bool(req.include_live or live))
        _start_session_producer(sess, req.prompt, initial_subscriber=sub)

        async def _event_stream() -> AsyncIterator[str]:
            try:
                while True:
                    try:
                        item = await asyncio.wait_for(
                            sub_q.get(), timeout=keepalive_interval
                        )
                    except TimeoutError:
                        yield ": keep-alive\n\n"
                        continue
                    if item is None:
                        break
                    yield f"data: {json.dumps(item, ensure_ascii=False)}\n\n"
            finally:
                sess.subscribers.discard(sub)

        return StreamingResponse(
            _event_stream(),
            media_type="text/event-stream",
            headers=SSE_RESPONSE_HEADERS,
        )

    @app.post("/api/swarm/run")
    async def run_swarm(req: SwarmRunRequest) -> dict[str, Any]:
        nonlocal active_swarm_runs
        task_requests_full = any(
            t.auto_approve is True or t.permission_mode == "full_access"
            for t in req.tasks
        )
        if (req.auto_approve or task_requests_full) and not allow_api_auto_approve:
            raise HTTPException(
                status_code=403,
                detail="auto_approve / full_access over API is disabled (start with --allow-api-auto-approve to enable).",
            )
        swarm_root = _resolve_workspace_root(req.workspace_root)
        swarm_model, _swarm_src = await asyncio.to_thread(
            _resolve_new_chat_model,
            swarm_root,
            explicit_model=req.model_spec,
            probe_local=True,
        )
        if not swarm_model:
            raise HTTPException(status_code=400, detail=NO_MODEL_AVAILABLE_ERROR)
        swarm = SwarmRunner(
            default_model=swarm_model,
            max_concurrency=req.concurrency,
            auto_approve=req.auto_approve,
            read_only=req.read_only,
            sandbox_type=req.sandbox,
            workspace_root=swarm_root,
            mcp_config_path=mcp_config_path,
            mcp_enabled=mcp_enabled,
        )
        active_swarm_runs += 1
        try:
            report = await swarm.run_all(req.tasks)
            return report.model_dump()
        finally:
            active_swarm_runs = max(0, active_swarm_runs - 1)

    @app.post("/api/evals/run")
    async def run_evals(req: EvalRunRequest) -> dict[str, Any]:
        nonlocal active_eval_runs
        if req.trials > 1 and req.isolation != "copy":
            raise HTTPException(
                status_code=400,
                detail=(
                    "Multiple eval trials (trials > 1) require isolation='copy' "
                    "so each trial runs in a clean workspace."
                ),
            )
        # Eval suites are repo-level runs anchored deliberately to the server's start folder.
        target_name = req.resolved_eval_file()
        eval_path = (server_workspace_root / target_name).resolve()
        if (
            not eval_path.is_relative_to(server_workspace_root)
            or not eval_path.exists()
        ):
            raise HTTPException(
                status_code=400,
                detail=f"Eval file not found in workspace: {target_name}",
            )
        cases = filter_cases_by_kind(load_eval_suite(eval_path), req.kind)
        if not allow_api_auto_approve and any(c.verify_command for c in cases):
            raise HTTPException(
                status_code=403,
                detail="Eval suites with shell verify_command require --allow-api-auto-approve.",
            )
        if not allow_api_auto_approve and (
            (req.verify and req.verify.strip()) or any(c.verify for c in cases)
        ):
            raise HTTPException(
                status_code=403,
                detail="Eval suites with shell verify require --allow-api-auto-approve.",
            )
        if (
            not allow_api_auto_approve
            and req.isolation == "none"
            and any(
                ans in {"allow_once", "allow_session"}
                for c in cases
                for ans in (c.approval_answers or ())
            )
        ):
            raise HTTPException(
                status_code=403,
                detail=(
                    "Eval suites with allowing approval_answers in isolation='none' "
                    "require --allow-api-auto-approve."
                ),
            )
        eval_traces_dir = (
            default_eval_traces_dir(eval_path.stem, base_dir=traces_roots[0])
            if req.save_traces
            else None
        )
        eval_model, _eval_src = await asyncio.to_thread(
            _resolve_new_chat_model,
            server_workspace_root,
            explicit_model=req.model_spec,
            probe_local=True,
        )
        if not eval_model:
            raise HTTPException(status_code=400, detail=NO_MODEL_AVAILABLE_ERROR)
        runner = EvalRunner(
            suite_name=eval_path.stem,
            default_model=eval_model,
            max_concurrency=req.concurrency,
            read_only=req.read_only,
            workspace=server_workspace_root,
            traces_dir=eval_traces_dir,
            traces_root=traces_roots[0],
            outputs_dir=resolved_outputs_dir,
            mcp_config_path=mcp_config_path,
            mcp_enabled=mcp_enabled,
            isolation=req.isolation,
            keep_workspaces=req.keep_workspaces,
            include_user_policy=req.include_user_policy,
            trials=req.trials,
            verify_command=req.verify,
            max_suite_cost_usd=req.max_suite_cost_usd,
            cache_ttl=cache_ttl,
        )
        active_eval_runs += 1
        try:
            report = await runner.run(cases)
            return report.model_dump()
        finally:
            active_eval_runs = max(0, active_eval_runs - 1)

    def _index_traces() -> dict[str, Path]:
        index: dict[str, Path] = {}
        for root in traces_roots:
            if not root.is_dir():
                continue
            for p in root.rglob("*.jsonl"):
                resolved = p.resolve()
                if not resolved.is_relative_to(root) or not resolved.is_file():
                    continue
                rel_name = p.relative_to(root).as_posix()
                if rel_name not in index:
                    index[rel_name] = resolved
        return index

    @app.post("/api/evals/mine")
    async def mine_eval_case(req: EvalMineRequest) -> dict[str, Any]:
        if (
            req.verify_command
            and req.verify_command.strip()
            and not allow_api_auto_approve
        ):
            raise HTTPException(
                status_code=403,
                detail=(
                    "Mining an eval case with verify_command requires "
                    "--allow-api-auto-approve."
                ),
            )
        if req.verify_must_fail_before and not (
            req.verify_command and req.verify_command.strip()
        ):
            raise HTTPException(
                status_code=400,
                detail="verify_must_fail_before requires verify_command to be set.",
            )
        try:
            suite_path = resolve_api_suite_path(server_workspace_root, req.suite)
        except InvalidSuitePathError:
            raise HTTPException(
                status_code=400,
                detail="Suite path must match tasks/<name>_evals.json inside the workspace.",
            ) from None

        target = _index_traces().get(req.trace_name)
        if target is not None:
            trace_events = load_trace(target)
        elif req.events is not None:
            trace_events = req.events
        else:
            raise HTTPException(
                status_code=404,
                detail="Trace not found.",
            )

        try:
            draft = mine_trace_events(
                trace_events,
                trace_label=req.trace_name,
                case_id=req.case_id,
                agent_name=req.agent_name,
                verify_command=req.verify_command,
                verify_must_fail_before=req.verify_must_fail_before,
                expected_files=req.expected_files,
                must_contain=req.must_contain,
                must_succeed=req.must_succeed,
                allow_unreachable=req.allow_unreachable,
            )
        except UnreachableModelTraceError:
            raise HTTPException(
                status_code=400,
                detail=(
                    "Trace failed because the model was never reached (model_unreachable); "
                    "pass allow_unreachable=true to mine it anyway."
                ),
            ) from None
        except ValueError:
            raise HTTPException(
                status_code=400,
                detail="Invalid eval case parameters or trace has no TurnStarted prompts.",
            ) from None

        if not req.dry_run:
            try:
                append_case_to_suite(draft.case, suite_path)
            except DuplicateEvalCaseError:
                raise HTTPException(
                    status_code=409,
                    detail=f"Eval case id '{draft.case.id}' already exists in '{req.suite}'.",
                ) from None
            except (ValueError, TypeError, OSError, json.JSONDecodeError):
                raise HTTPException(
                    status_code=400,
                    detail="Target eval suite file is invalid or could not be updated.",
                ) from None

        return {
            "case": serialize_eval_case(draft.case),
            "suite": req.suite,
            "failure_kind": draft.failure_kind,
            "turn_count": draft.turn_count,
            "warnings": draft.warnings,
            "saved": not req.dry_run,
        }

    @app.get("/api/traces")
    async def list_traces() -> list[dict[str, Any]]:
        try:
            await asyncio.to_thread(
                refresh_index,
                db_path=resolved_telemetry_db_path,
                traces_dir=traces_roots[0],
                extra_paths=list(traces_roots[1:]) if len(traces_roots) > 1 else None,
                workspace_root=server_workspace_root,
            )
        except Exception as exc:  # noqa: BLE001
            print(f"[warning] telemetry refresh failed: {exc}", file=sys.stderr)
        issue_summaries = await asyncio.to_thread(
            query_trace_issue_summaries, resolved_telemetry_db_path
        )
        files = sorted(
            _index_traces().items(),
            key=lambda item: item[1].stat().st_mtime,
            reverse=True,
        )
        return [
            {
                "name": rel_name,
                "size_bytes": p.stat().st_size,
                "modified_at": datetime.fromtimestamp(
                    p.stat().st_mtime, tz=UTC
                ).isoformat(),
                "issues": issue_summaries.get(
                    str(p.resolve()),
                    issue_summaries.get(
                        rel_name, {"error": 0, "warn": 0, "info": 0, "total": 0}
                    ),
                ),
            }
            for rel_name, p in files
        ]

    @app.get("/api/traces/{trace_name:path}/analyze")
    async def inspect_trace(trace_name: str) -> dict[str, Any]:
        target = _index_traces().get(trace_name)
        if target is None:
            raise HTTPException(
                status_code=404, detail=f"Trace '{trace_name}' not found."
            )
        events = load_trace(target)
        analysis = analyze_trace(events)
        issues: list[dict[str, Any]] = []
        try:
            await asyncio.to_thread(
                refresh_index,
                db_path=resolved_telemetry_db_path,
                traces_dir=traces_roots[0],
                extra_paths=list(traces_roots[1:]) if len(traces_roots) > 1 else None,
                workspace_root=server_workspace_root,
            )
            issues = await asyncio.to_thread(
                query_issues_for_trace, resolved_telemetry_db_path, target
            )
            if not issues:
                # If the trace wasn't in the primary telemetry DB, evaluate directly on the file
                evaluated = await asyncio.to_thread(
                    evaluate_checks_on_trace_file,
                    target,
                    workspace_root=server_workspace_root,
                )
                issues = [i.to_dict() for i in evaluated]
        except Exception:  # noqa: BLE001
            issues = []
        return {"analysis": analysis.model_dump(), "events": events, "issues": issues}

    @app.get("/api/outputs/{output_path:path}")
    async def get_output_file(
        output_path: str,
        start_line: int | None = Query(default=None, ge=1),
        end_line: int | None = Query(default=None, ge=1),
    ) -> dict[str, Any]:
        if start_line is not None and end_line is not None and end_line < start_line:
            raise HTTPException(
                status_code=422,
                detail="end_line must be greater than or equal to start_line.",
            )
        target = resolve_output_file(output_path, base_dir=resolved_outputs_dir)
        if target is None:
            raise HTTPException(status_code=404, detail="Output file not found.")
        try:
            raw = target.read_bytes()
        except OSError as exc:
            raise HTTPException(
                status_code=404, detail="Output file could not be read."
            ) from exc
        digest = hashlib.sha256(raw).hexdigest()
        text = raw.decode("utf-8", errors="replace")
        all_lines = text.splitlines()
        total_lines = len(all_lines)
        max_display_chars = 2 * 1024 * 1024  # 2 MB cap per API response
        truncated = is_cap_truncated_text(text)
        if start_line is not None or end_line is not None:
            s_idx = (start_line - 1) if start_line is not None else 0
            e_idx = min(total_lines, end_line) if end_line is not None else total_lines
            content = "\n".join(all_lines[s_idx:e_idx])
        else:
            content = text
        if len(content) > max_display_chars:
            content = (
                content[:max_display_chars]
                + f"\n\n... [display truncated at {max_display_chars:,} chars; "
                f"full file is {len(raw):,} bytes ({total_lines:,} lines)] ..."
            )
            truncated = True
        rel = target.resolve().relative_to(resolved_outputs_dir.resolve()).as_posix()
        return {
            "path": rel,
            "content": content,
            "size_bytes": len(raw),
            "line_count": total_lines,
            "sha256": digest,
            "truncated": truncated,
        }

    @app.get("/api/checks")
    async def list_checks_api() -> dict[str, Any]:
        loaded = await asyncio.to_thread(
            load_checks, workspace_root=server_workspace_root
        )
        return {
            "fingerprint": loaded.fingerprint,
            "loaded_files": loaded.loaded_files,
            "checks": [c.to_dict() for c in loaded.checks],
            "errors": [e.to_dict() for e in loaded.errors],
        }

    @app.get("/api/telemetry/reports/{report_name}")
    async def get_telemetry_report(
        report_name: str,
        since: str = "30d",
        surface: str | None = None,
        model: str | None = None,
        include_evals: bool = False,
    ) -> dict[str, Any]:
        norm_name = report_name.strip().lower()
        if norm_name not in REPORT_NAMES:
            raise HTTPException(
                status_code=404,
                detail=(
                    f"Unknown telemetry report '{report_name}'. "
                    f"Valid reports: {', '.join(REPORT_NAMES)}."
                ),
            )
        try:
            validate_filters(
                since=since,
                surface=surface,
                model=model,
                include_evals=include_evals,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from None

        try:
            await asyncio.to_thread(
                refresh_index,
                db_path=resolved_telemetry_db_path,
                traces_dir=traces_roots[0],
                extra_paths=list(traces_roots[1:]) if len(traces_roots) > 1 else None,
                workspace_root=server_workspace_root,
            )
        except Exception as exc:  # noqa: BLE001
            print(f"[warning] telemetry refresh failed: {exc}", file=sys.stderr)

        return await asyncio.to_thread(
            generate_report,
            norm_name,
            db_path=resolved_telemetry_db_path,
            since=since,
            surface=surface,
            model=model,
            include_evals=include_evals,
        )

    ui_root = get_static_ui_dir(static_ui_dir)
    if ui_root is not None:
        index_html = ui_root / "index.html"

        @app.get("/{full_path:path}", include_in_schema=False)
        async def serve_spa(full_path: str) -> FileResponse:
            if full_path == "api" or full_path.startswith("api/"):
                raise HTTPException(status_code=404, detail="Not found.")
            if full_path:
                candidate = (ui_root / full_path).resolve()
                if candidate.is_relative_to(ui_root) and candidate.is_file():
                    return FileResponse(candidate)
            return FileResponse(index_html)

    return app
