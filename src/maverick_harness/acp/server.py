import asyncio
import inspect
import json
import logging
import re
import shlex
import sys
import uuid
from collections.abc import Callable, Mapping
from contextlib import aclosing, suppress
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _package_version
from pathlib import Path
from typing import Any, Literal, cast

import acp
from acp import schema as s
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    RetryPromptPart,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)

from maverick_harness.agent.factory import DEFAULT_MODEL, build_model_pool
from maverick_harness.agent.loop import CodingAgent
from maverick_harness.agent.pydantic_adapter import from_pydantic_messages
from maverick_harness.agent.routing import (
    load_models_config,
    resolve_all_roles,
)
from maverick_harness.agents.delegate import build_agent_from_spec
from maverick_harness.agents.workers import load_worker_catalog
from maverick_harness.commands import TUI_COMMANDS
from maverick_harness.context.compaction import (
    estimate_tokens,
    extract_pinned_instructions,
    is_date_note,
    is_mel_note,
)
from maverick_harness.context.output_store import (
    copy_session_outputs,
    default_outputs_dir,
    delete_session_outputs,
    prune_old_output_dirs,
    session_outputs_dir,
)
from maverick_harness.harness.budget import (
    BudgetTracker,
    apply_budget_slash_command,
    format_tokens,
    format_usd,
    load_budget_config,
)
from maverick_harness.harness.cache import (
    format_cache_hit_pct,
    is_local_model,
    resolve_cache_ttl,
    resolve_resumed_system_prompt,
)
from maverick_harness.harness.events import (
    AssistantReply,
    AssistantTextDelta,
    BudgetWarning,
    CacheBreak,
    ContextCompacted,
    HelperProgress,
    ModelSwitch,
    PlanModeChanged,
    ProviderUnavailable,
    RepeatedCall,
    RulePinned,
    RunError,
    SleepStarted,
    SteerDelivered,
    SteerQueued,
    SteerReturned,
    TodoUpdated,
    ToolCallFinished,
    ToolCallStarted,
    VerifyFinished,
    VerifyStarted,
)
from maverick_harness.harness.interaction import (
    AwaitingHumanInput,
    HumanInputHandler,
    HumanInputRequest,
    HumanInputResponse,
)
from maverick_harness.harness.runner import HarnessRunner
from maverick_harness.harness.trace import TraceLogger, resolve_session_tracer
from maverick_harness.harness.verify import format_verify_status_line
from maverick_harness.lsp.trust import (
    LspApprovalFingerprintMismatchError,
    build_project_lsp_approval_info,
    record_lsp_approval,
)
from maverick_harness.mcp.approval import (
    ApprovalFingerprintMismatchError,
    ApprovalState,
    approval_state_for_config,
    build_project_approval_summary,
    record_project_approval,
)
from maverick_harness.mcp.config import (
    convert_acp_mcp_servers,
    format_mcp_config_warnings,
    merge_mcp_config_with_acp,
    resolve_mcp_config,
)
from maverick_harness.mcp.session import McpSession, format_mcp_status
from maverick_harness.permissions.evaluators import PolicyResult
from maverick_harness.permissions.gate import ApprovalReply
from maverick_harness.permissions.policy import PermissionPolicy, build_policy
from maverick_harness.permissions.project_commands import (
    ProjectCommandStore,
    SandboxKind,
    is_always_allow_eligible,
    normalize_cwd_rel,
    resolve_project_root,
)
from maverick_harness.permissions.provenance import (
    ProvenanceCheckSetting,
    ProvenanceStore,
    ProvenanceTracker,
    format_provenance_preview_markdown,
)
from maverick_harness.permissions.readonly_commands import (
    is_git_viewing_command_eligible,
)
from maverick_harness.permissions.risk import classify_tool
from maverick_harness.permissions.summary import (
    format_decision_counts,
    format_permissions_block,
    risk_kind_for_acp,
)
from maverick_harness.sandbox.base import SandboxBackend
from maverick_harness.sandbox.docker import DEFAULT_DOCKER_IMAGE, DockerSandbox
from maverick_harness.sandbox.local import LocalSandbox
from maverick_harness.store.sessions import (
    SessionStore,
    StoredSession,
    deserialize_messages,
    serialize_messages,
)
from maverick_harness.store.tui_sessions import (
    DamagedSessionError,
    TuiSessionManager,
    default_tui_sessions_db_path,
    load_session_history,
    restore_history_onto_agent,
)
from maverick_harness.telemetry.checks import (
    format_turn_issues_note,
    index_and_check_trace_safe,
)
from maverick_harness.telemetry.store import get_session_usage_totals
from maverick_harness.tools.files import _is_secret_path, validate_workspace_root
from maverick_harness.tools.todo import format_todo_list

logger = logging.getLogger(__name__)


def mel_version() -> str:
    try:
        return _package_version("maverick-harness")
    except PackageNotFoundError:
        return "0.0.0+unknown"


AgentBuilder = Callable[..., CodingAgent]

ACP_COMMAND_NAMES: tuple[str, ...] = (
    "compact",
    "clear",
    "status",
    "mcp",
    "model",
    "agent",
    "permissions",
    "plan",
    "verify",
    "todos",
)
_COMMAND_INPUT_HINTS: dict[str, str] = {
    "model": "<provider:model>",
    "agent": "<build|plan|explore|reviewer>",
    "permissions": "[remove <number|id> | clear]",
    "plan": "[on|off|status]",
}
_SHELL_OPERATORS = (";", "&", "|", "<", ">", "$", "`", "\n")
_NO_ALWAYS_PROGRAMS = frozenset(
    {
        "sh",
        "bash",
        "zsh",
        "fish",
        "dash",
        "ksh",
        "env",
        "xargs",
        "sudo",
        "doas",
        "eval",
        "exec",
        "command",
        "builtin",
        "source",
        ".",
        "nohup",
        "nice",
        "timeout",
        "time",
        "watch",
        "python",
        "python3",
        "node",
        "perl",
        "ruby",
        "awk",
        "find",
        "ssh",
    }
)
_RUNNER_RE = re.compile(r"^(python|pypy|node|nodejs|ruby|perl|php|bun|deno|lua)[\d.]*$")


_REPLAY_OUTPUT_CHARS = 2000


def default_acp_sessions_db_path() -> Path:
    return Path.home() / ".maverick" / "acp_sessions.db"


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _always_allow_key(
    tool_name: str, args: dict[str, Any], workspace_root: Path
) -> str | None:
    """Key that 'Allow always' remembers; None means don't offer it."""
    if tool_name != "run_bash":
        return tool_name
    cmd = str(args.get("command", "")).strip()
    if not cmd or any(op in cmd for op in _SHELL_OPERATORS):
        return None  # chained or redirected commands: allow once only
    try:
        words = shlex.split(cmd)
    except ValueError:
        return None  # unbalanced quotes
    if not words or "=" in words[0]:
        return None
    first = words[0]
    name = Path(first).name.lower().removesuffix(".exe")
    if name in _NO_ALWAYS_PROGRAMS or _RUNNER_RE.match(name):
        return None
    if "/" in first:
        resolved_ws = workspace_root.resolve()
        target = (resolved_ws / first).resolve()
        if not target.is_relative_to(resolved_ws):
            return None  # scripts outside the workspace: allow once only
        return f"run_bash:./{target.relative_to(resolved_ws).as_posix()}"
    return f"run_bash:{name}"


def build_acp_available_commands() -> list[s.AvailableCommand]:
    """Build ACP AvailableCommand entries derived from TUI_COMMANDS."""
    desc_by_name = {cmd.lstrip("/"): desc for cmd, desc, _ex in TUI_COMMANDS}
    commands: list[s.AvailableCommand] = []
    for name in ACP_COMMAND_NAMES:
        hint = _COMMAND_INPUT_HINTS.get(name)
        cmd_input = (
            s.AvailableCommandInput(root=s.UnstructuredCommandInput(hint=hint))
            if hint is not None
            else None
        )
        commands.append(
            s.AvailableCommand(
                name=name,
                description=desc_by_name.get(name, name),
                input=cmd_input,
            )
        )
    return commands


def _tool_kind(tool_name: str, policy: PermissionPolicy | None = None) -> s.ToolKind:
    risk = (
        policy.classify(tool_name) if policy is not None else classify_tool(tool_name)
    )
    return risk_kind_for_acp(risk)


def _parse_args_json(raw: str) -> dict[str, Any]:
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            return parsed
    except (json.JSONDecodeError, TypeError):
        pass
    return {}


def _tool_title(tool_name: str, args: dict[str, Any]) -> str:
    if tool_name in {"read_file", "write_file", "edit_file"} and args.get("path"):
        return f"{tool_name} {args['path']}"
    if tool_name == "run_bash" and args.get("command"):
        cmd = str(args["command"]).splitlines()[0]
        return f"run_bash: {cmd[:60]}"
    if tool_name in {"glob_files", "grep_search"} and args.get("pattern"):
        return f"{tool_name} {args['pattern']}"
    if tool_name == "web_fetch" and args.get("url"):
        return f"web_fetch {str(args['url'])[:120]}"
    if tool_name == "web_search" and args.get("query"):
        return f'web_search "{str(args["query"])[:80]}"'
    return tool_name


def _build_edit_diff(
    tool_name: str, args: dict[str, Any], workspace_root: Path
) -> s.FileEditToolCallContent | None:
    """Build an ACP FileEditToolCallContent diff for write_file / edit_file calls."""
    raw_path = args.get("path")
    if not isinstance(raw_path, str) or not raw_path.strip():
        return None
    target = (workspace_root / raw_path).resolve()
    display_path = str(target) if target.is_relative_to(workspace_root) else raw_path

    if tool_name == "edit_file":
        old_text = args.get("old_text")
        new_text = args.get("new_text")
        if isinstance(new_text, str):
            return s.FileEditToolCallContent(
                type="diff",
                path=display_path,
                old_text=old_text if isinstance(old_text, str) else None,
                new_text=new_text,
            )
        return None

    if tool_name == "write_file":
        content = args.get("content")
        if not isinstance(content, str):
            return None
        old_text: str | None = None
        if (
            target.is_relative_to(workspace_root)
            and target.is_file()
            and not _is_secret_path(target)
        ):
            try:
                old_text = target.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                old_text = None
        return s.FileEditToolCallContent(
            type="diff",
            path=display_path,
            old_text=old_text,
            new_text=content,
        )

    return None


def _extract_prompt_text(blocks: list[Any]) -> str:
    parts: list[str] = []
    for block in blocks:
        text = getattr(block, "text", None)
        if isinstance(text, str) and text:
            parts.append(text)
            continue
        resource = getattr(block, "resource", None)
        if resource is not None:
            res_text = getattr(resource, "text", None)
            if isinstance(res_text, str) and res_text:
                parts.append(res_text)
    return "\n".join(parts).strip()


def _stop_reason_for_error(message: str, kind: str = "") -> s.StopReason | None:
    """Map known non-fatal stop reasons, or return None for runtime/API errors (JSON-RPC error)."""
    if kind == "refusal":
        return "refusal"
    if kind in {"max_steps", "doom_loop", "budget_exceeded"}:
        return "max_turn_requests"
    if kind == "max_tokens":
        return "max_tokens"
    lower = message.lower()
    if "max step limit" in lower or "doom-loop" in lower or "doom loop" in lower:
        return "max_turn_requests"
    if "context cannot be reduced" in lower or "max_tokens" in lower:
        return "max_tokens"
    if "cyber_policy" in lower or "cybersecurity risk" in lower:
        return "refusal"
    return None


@dataclass
class _PendingNextTurn:
    text: str
    cancelled: bool = False


@dataclass
class _AcpSession:
    session_id: str
    workspace_root: Path
    runner: HarnessRunner
    mcp_session: McpSession | None = None
    tracer: TraceLogger | None = None
    checks_enabled: bool = True
    project_mcp_prompted: bool = False
    project_lsp_prompted_fingerprint: str = ""
    title: str = ""
    turns: int = 0
    created_at: str = field(default_factory=_utc_now)
    active_task: asyncio.Task[s.PromptResponse] | None = None
    turn_done_event: asyncio.Event | None = None
    turn_stop_reason: s.StopReason = "end_turn"
    pending_next_turns: list[_PendingNextTurn] = field(default_factory=list)
    cancelled_unused_messages: list[str] = field(default_factory=list)
    commands_task: asyncio.Task[None] | None = None
    notice_task: asyncio.Task[None] | None = None
    cancelled: bool = False
    always_allowed_tools: set[str] = field(default_factory=set)
    pending_args: dict[str, dict[str, Any]] = field(default_factory=dict)
    pending_diffs: dict[str, s.FileEditToolCallContent] = field(default_factory=dict)
    pending_call_ids: dict[str, list[str]] = field(default_factory=dict)
    claimed_perm_ids: set[str] = field(default_factory=set)
    awaiting_freeform_input: HumanInputRequest | None = None


class MelAcpAgent:
    """ACP stdio server adapter driving Mel Harness's CodingAgent & HarnessRunner."""

    def __init__(
        self,
        *,
        default_model: str = DEFAULT_MODEL,
        agent_name: str = "build",
        sandbox_type: Literal["local", "docker"] = "local",
        docker_image: str = DEFAULT_DOCKER_IMAGE,
        context_window: int | None = None,
        max_context_tokens: int | None = None,
        agent_builder: AgentBuilder | None = None,
        startup_notice: str | None = None,
        acp_db_path: Path | None = None,
        tui_sessions_db_path: Path | None = None,
        mcp_config_path: Path | None = None,
        mcp_enabled: bool = True,
        mcp_client_overrides: Mapping[str, Any] | None = None,
        traces_dir: Path | None = None,
        outputs_dir: Path | None = None,
        telemetry_db_path: Path | None = None,
        provenance_db_path: Path | None = None,
        provenance_check: ProvenanceCheckSetting | None = None,
        trace_sessions: bool = True,
        verify_command: str | None = None,
        max_turn_cost: float | None = None,
        max_session_cost: float | None = None,
        max_turn_tokens: int | None = None,
        max_session_tokens: int | None = None,
        cache_ttl: str | None = None,
        model_override_explicit: bool = False,
    ) -> None:
        self._default_model = default_model
        self._model_override_explicit = model_override_explicit
        self._agent_name = agent_name
        self._sandbox_type: Literal["local", "docker"] = sandbox_type
        self._docker_image = docker_image
        self._context_window = context_window
        self._max_context_tokens = max_context_tokens
        self._agent_builder = agent_builder or build_agent_from_spec
        self._startup_notice = startup_notice
        self._notice_sent = False
        self._tui_sessions_db_path = tui_sessions_db_path
        self._mcp_config_path = mcp_config_path
        self._mcp_enabled = mcp_enabled
        self._mcp_client_overrides = dict(mcp_client_overrides or {})
        self._traces_root = traces_dir.resolve() if traces_dir is not None else None
        self._outputs_root = (
            outputs_dir.expanduser().resolve()
            if outputs_dir is not None
            else default_outputs_dir().resolve()
        )
        self._telemetry_db_path = (
            telemetry_db_path.expanduser().resolve()
            if telemetry_db_path is not None
            else None
        )
        self._trace_sessions = trace_sessions
        self._verify_command = verify_command
        self._max_turn_cost = max_turn_cost
        self._max_session_cost = max_session_cost
        self._max_turn_tokens = max_turn_tokens
        self._max_session_tokens = max_session_tokens
        self._cache_ttl = cache_ttl
        self._provenance_check = provenance_check
        self._provenance_store: ProvenanceStore | None = None
        try:
            self._provenance_store = ProvenanceStore(provenance_db_path)
            self._provenance_store.prune_older_than()
        except Exception:  # noqa: BLE001
            self._provenance_store = None
        if self._trace_sessions:
            try:
                prune_old_output_dirs(self._outputs_root)
            except OSError:
                pass
        self._mcp_warnings_shown: set[str] = set()
        self._store = SessionStore(
            db_path=acp_db_path or default_acp_sessions_db_path(),
            exclusive_lock=False,
        )
        cutoff = (datetime.now(UTC) - timedelta(days=90)).isoformat()
        for old in self._store.list_sessions():
            ts = old.updated_at or old.created_at
            if ts and ts < cutoff:
                self._store.delete_session(old.session_id)
        self._conn: acp.Client | None = None
        self._supports_elicitation_form: bool = False
        self._sessions: dict[str, _AcpSession] = {}

    def on_connect(self, conn: acp.Client) -> None:
        self._conn = conn

    async def initialize(
        self,
        protocol_version: int,
        client_capabilities: s.ClientCapabilities | None = None,
        client_info: s.Implementation | None = None,
        **kwargs: Any,
    ) -> s.InitializeResponse:
        del protocol_version, client_info, kwargs
        elicit_caps = (
            getattr(client_capabilities, "elicitation", None)
            if client_capabilities is not None
            else None
        )
        self._supports_elicitation_form = bool(
            elicit_caps is not None and getattr(elicit_caps, "form", None) is not None
        )
        return s.InitializeResponse(
            protocol_version=acp.PROTOCOL_VERSION,
            agent_capabilities=s.AgentCapabilities(
                load_session=True,
                mcp_capabilities=s.McpCapabilities(http=True, sse=True),
                session_capabilities=s.SessionCapabilities(
                    list=s.SessionListCapabilities(),
                    delete=s.SessionDeleteCapabilities(),
                ),
            ),
            agent_info=s.Implementation(
                name="mel-harness",
                title="Mel Harness",
                version=mel_version(),
            ),
        )

    def _make_sandbox(self, workspace_root: Path) -> SandboxBackend:
        if self._sandbox_type == "docker":
            return DockerSandbox(
                workspace_root=workspace_root, image=self._docker_image
            )
        return LocalSandbox(workspace_root=workspace_root)

    def _make_acp_approver(self, session_ref: list[_AcpSession]) -> Callable[..., Any]:
        """Bridge PermissionPolicy ASK decisions to ACP session/request_permission."""

        async def approve(
            tool_name: str,
            args: dict[str, Any],
            *,
            policy_result: PolicyResult | None = None,
            return_decision: bool = False,
        ) -> bool | ApprovalReply:
            if self._conn is None or not session_ref:
                denied_reply = ApprovalReply(decision="deny", decided_by="user_zed")
                return denied_reply if return_decision else False
            sess = session_ref[0]
            policy = sess.runner.agent.policy
            eval_res = (
                policy_result
                if policy_result is not None
                else policy.evaluate_detailed(tool_name, args)
            )
            is_once_only = eval_res.once_only
            is_provenance = eval_res.source == "provenance" and bool(
                eval_res.provenance_matches
            )
            bash_cmd = str(args.get("command", "")) if tool_name == "run_bash" else ""
            bash_workdir = (
                str(args.get("workdir", ".")) if tool_name == "run_bash" else "."
            )
            bash_cwd_rel = (
                normalize_cwd_rel(sess.workspace_root, bash_workdir)
                if tool_name == "run_bash"
                else None
            )
            bash_project_eligible = (
                tool_name == "run_bash"
                and not is_once_only
                and policy.allow_project_commands
                and bash_cwd_rel is not None
                and is_always_allow_eligible(bash_cmd)[0]
            )
            bash_git_viewing_eligible = (
                tool_name == "run_bash"
                and not is_once_only
                and policy.allow_project_commands
                and not policy.allow_git_viewing_session
                and is_git_viewing_command_eligible(
                    bash_cmd,
                    workspace_root=sess.workspace_root,
                    workdir=bash_workdir,
                )[0]
            )
            key = (
                None
                if (is_once_only or tool_name == "run_bash")
                else _always_allow_key(tool_name, args, sess.workspace_root)
            )
            if (
                not is_once_only
                and key is not None
                and key in sess.always_allowed_tools
                and not (
                    tool_name in {"web_fetch", "web_search"}
                    and eval_res.source.startswith("evaluator:")
                )
            ):
                cached_reply = ApprovalReply(
                    decision="session_allow",
                    decided_by="user_zed",
                    source_override="session_allow_zed",
                    reason_override="Allowed by Zed session always-allow list.",
                )
                return cached_reply if return_decision else True

            queued = sess.pending_call_ids.get(tool_name, [])
            call_id: str | None = None
            for cid in queued:
                if (
                    cid not in sess.claimed_perm_ids
                    and sess.pending_args.get(cid) == args
                ):
                    call_id = cid
                    sess.claimed_perm_ids.add(cid)
                    break
            if call_id is None:
                for cid in queued:
                    if cid not in sess.claimed_perm_ids:
                        call_id = cid
                        sess.claimed_perm_ids.add(cid)
                        break
            if call_id is None:
                call_id = f"{sess.session_id}-perm-{uuid.uuid4().hex[:8]}"
            # Always build the diff directly from the approver's own arguments.
            diff = _build_edit_diff(tool_name, args, sess.workspace_root)
            base_title = _tool_title(tool_name, args)
            risk_tag = f"[{eval_res.risk_class.value}]"
            title = (
                f"{base_title} {risk_tag} — {eval_res.reason}"
                if is_once_only
                else f"{base_title} {risk_tag}"
            )
            content_blocks: list[Any] = []
            if diff is not None:
                content_blocks.append(diff)
            if is_provenance:
                preview_md = format_provenance_preview_markdown(
                    eval_res.provenance_matches
                )
                content_blocks.append(
                    s.ContentToolCallContent(
                        type="content",
                        content=s.TextContentBlock(type="text", text=preview_md),
                    )
                )
            tool_update = s.ToolCallUpdate(
                tool_call_id=call_id,
                title=title,
                name=tool_name,
                kind=_tool_kind(tool_name, policy),
                status="pending",
                raw_input=args,
                content=content_blocks or None,
            )
            options = [
                s.PermissionOption(
                    option_id="allow_once",
                    name="Allow once",
                    kind="allow_once",
                ),
            ]
            if is_provenance:
                until_name = (
                    "Allow these files until they change"
                    if len(eval_res.provenance_matches) > 1
                    else "Allow this file until it changes"
                )
                options.append(
                    s.PermissionOption(
                        option_id="allow_until_changed",
                        name=until_name,
                        kind="allow_once",
                    )
                )
            else:
                if bash_git_viewing_eligible:
                    options.append(
                        s.PermissionOption(
                            option_id="allow_git_viewing_session",
                            name="Allow Git viewing commands in this session",
                            kind="allow_always",
                        )
                    )
                if bash_project_eligible:
                    proj_name = resolve_project_root(sess.workspace_root).name or str(
                        sess.workspace_root
                    )
                    short_cmd = (
                        bash_cmd if len(bash_cmd) <= 60 else f"{bash_cmd[:57]}..."
                    )
                    options.append(
                        s.PermissionOption(
                            option_id="allow_always",
                            name=f"Always allow '{short_cmd}' in {proj_name}",
                            kind="allow_always",
                        )
                    )
                elif key is not None:
                    always_name = (
                        "Allow web access for this session"
                        if tool_name in {"web_fetch", "web_search"}
                        else "Allow always (this session)"
                    )
                    options.append(
                        s.PermissionOption(
                            option_id="allow_always",
                            name=always_name,
                            kind="allow_always",
                        )
                    )
            options.append(
                s.PermissionOption(
                    option_id="reject_once",
                    name="Reject",
                    kind="reject_once",
                )
            )
            try:
                resp = await self._conn.request_permission(
                    session_id=sess.session_id,
                    tool_call=tool_update,
                    options=options,
                )
            except Exception as e:  # noqa: BLE001
                logger.warning("ACP request_permission failed: %s", e)
                denied_reply = ApprovalReply(decision="deny", decided_by="user_zed")
                return denied_reply if return_decision else False

            outcome = resp.outcome
            if isinstance(outcome, s.AllowedOutcome):
                if outcome.option_id == "allow_until_changed":
                    if is_provenance and policy.provenance_tracker is not None:
                        policy.provenance_tracker.approve_matches(
                            eval_res.provenance_matches
                        )
                    reply = ApprovalReply(
                        decision="allow_once",
                        decided_by="user_zed",
                        reason_override=(
                            f"{eval_res.reason} [approved until changed]"
                            if is_provenance
                            else None
                        ),
                    )
                    return reply if return_decision else True
                if outcome.option_id == "allow_git_viewing_session":
                    if bash_git_viewing_eligible:
                        policy.allow_git_viewing_session = True
                        reply = ApprovalReply(
                            decision="allow_git_viewing_session",
                            decided_by="user_zed",
                            source_override="git_viewing_session",
                            reason_override="Allowed Git viewing commands in this session",
                        )
                        return reply if return_decision else True
                    denied_reply = ApprovalReply(decision="deny", decided_by="user_zed")
                    return denied_reply if return_decision else False
                if outcome.option_id == "allow_always":
                    if bash_project_eligible and bash_cwd_rel is not None:
                        store = policy.project_command_store or ProjectCommandStore()
                        policy.project_command_store = store
                        sandbox_kind: SandboxKind = policy.sandbox_type
                        store.add(
                            project_root=sess.workspace_root,
                            command=bash_cmd,
                            cwd_rel=bash_cwd_rel,
                            sandbox_type=sandbox_kind,
                            session_id=sess.session_id,
                        )
                        reply = ApprovalReply(
                            decision="allow_project",
                            decided_by="user_zed",
                            source_override="project_allowlist",
                            reason_override="Allowed for this project",
                        )
                        return reply if return_decision else True
                    if tool_name in {"web_fetch", "web_search"} and not is_once_only:
                        # F232: one web-access choice covers both web_search and web_fetch for this session.
                        sess.always_allowed_tools.update({"web_fetch", "web_search"})
                        policy.allowed_tools.update({"web_fetch", "web_search"})
                    elif key is not None:
                        sess.always_allowed_tools.add(key)
                    reply = ApprovalReply(
                        decision="allow_session", decided_by="user_zed"
                    )
                    return reply if return_decision else True
                if outcome.option_id == "allow_once":
                    reply = ApprovalReply(decision="allow_once", decided_by="user_zed")
                    return reply if return_decision else True
            denied_reply = ApprovalReply(decision="deny", decided_by="user_zed")
            return denied_reply if return_decision else False

        return approve

    def _make_acp_input_handler(
        self, session_ref: list[_AcpSession]
    ) -> HumanInputHandler:
        """Bridge ask_user / exit_plan_mode to Zed elicitation forms or permission buttons."""

        async def handle_input(req: HumanInputRequest) -> HumanInputResponse:
            if self._conn is None or not session_ref:
                raise AwaitingHumanInput(req)
            sess = session_ref[0]

            if self._supports_elicitation_form:
                return await self._ask_via_elicitation_form(sess, req)
            return await self._ask_via_permission_buttons(sess, req)

        return handle_input

    async def _ask_via_elicitation_form(
        self, sess: _AcpSession, req: HumanInputRequest
    ) -> HumanInputResponse:
        assert self._conn is not None
        if req.kind == "plan_approval":
            props: dict[str, Any] = {
                "decision": s.ElicitationStringPropertySchema(
                    title="Decision",
                    description="Approve to start work, approve_auto_edits, or reject with feedback",
                    enum=["approve", "approve_auto_edits", "reject"],
                    default="approve",
                ),
                "feedback": s.ElicitationStringPropertySchema(
                    title="Feedback (optional, used if rejecting)",
                    description="What Mel should change in the plan",
                ),
            }
            schema = s.ElicitationSchema(
                title=req.question or "Plan Approval",
                properties=props,
                required=["decision"],
            )
            msg = (
                f"{req.question}\n\n{req.plan}"
                if req.plan
                else (req.question or "Review and approve this plan")
            )
            resp = await self._conn.create_elicitation(
                message=msg,
                mode=s.ElicitationFormSessionMode(
                    session_id=sess.session_id,
                    tool_call_id=req.tool_call_id or None,
                    requested_schema=schema,
                ),
            )
            action = getattr(resp, "action", None)
            if action == "accept":
                raw_content = getattr(resp, "content", None)
                content = raw_content if isinstance(raw_content, dict) else {}
                raw_dec = str(content.get("decision") or "").strip().lower()
                fb = str(content.get("feedback", "") or "").strip()
                if raw_dec == "approve":
                    return HumanInputResponse(
                        plan_decision="approve",
                        answer=fb,
                        answered_by="user_zed",
                    )
                if raw_dec == "approve_auto_edits":
                    return HumanInputResponse(
                        plan_decision="approve_auto_edits",
                        answer=fb,
                        answered_by="user_zed",
                    )
                return HumanInputResponse(
                    plan_decision="reject",
                    answer=fb
                    or "No approval decision provided; remaining in plan mode.",
                    cancelled=raw_dec != "reject",
                    answered_by="user_zed",
                )
            return HumanInputResponse(
                plan_decision="reject",
                cancelled=True,
                answered_by="user_zed",
            )

        q_props: dict[str, Any] = {}
        q_required: list[str] | None = None
        if req.options:
            q_props["choice"] = s.ElicitationStringPropertySchema(
                title="Suggested answers",
                enum=list(req.options),
            )
            q_props["answer"] = s.ElicitationStringPropertySchema(
                title="Custom answer (optional)",
                description="Type your own answer instead of choosing above",
            )
        else:
            q_props["answer"] = s.ElicitationStringPropertySchema(
                title="Your answer",
            )
            q_required = ["answer"]
        q_schema = s.ElicitationSchema(
            title="Mel Question",
            properties=q_props,
            required=q_required,
        )
        resp = await self._conn.create_elicitation(
            message=req.question,
            mode=s.ElicitationFormSessionMode(
                session_id=sess.session_id,
                tool_call_id=req.tool_call_id or None,
                requested_schema=q_schema,
            ),
        )
        action = getattr(resp, "action", None)
        if action == "accept":
            content = getattr(resp, "content", None) or {}
            custom = str(content.get("answer", "") or "").strip()
            choice = str(content.get("choice", "") or "").strip()
            final_ans = custom or choice
            return HumanInputResponse(
                answer=final_ans,
                selected_option=(choice if not custom and choice else None),
                answered_by="user_zed",
            )
        return HumanInputResponse(cancelled=True, answered_by="user_zed")

    async def _ask_via_permission_buttons(
        self, sess: _AcpSession, req: HumanInputRequest
    ) -> HumanInputResponse:
        assert self._conn is not None
        call_id = req.tool_call_id or f"{sess.session_id}-input-{uuid.uuid4().hex[:8]}"

        if req.kind == "plan_approval":
            tool_update = s.ToolCallUpdate(
                tool_call_id=call_id,
                title=f"Plan approval: {req.question or 'Review plan'}",
                name="exit_plan_mode",
                kind="other",
                status="pending",
                content=[
                    s.ContentToolCallContent(
                        type="content",
                        content=s.TextContentBlock(type="text", text=req.plan),
                    )
                ]
                if req.plan
                else None,
            )
            options = [
                s.PermissionOption(
                    option_id="approve",
                    name="Approve (start work now)",
                    kind="allow_once",
                ),
                s.PermissionOption(
                    option_id="approve_auto_edits",
                    name="Approve & auto-accept edits",
                    kind="allow_always",
                ),
                s.PermissionOption(
                    option_id="reject_feedback",
                    name="Reject with feedback",
                    kind="reject_once",
                ),
            ]
            resp = await self._conn.request_permission(
                session_id=sess.session_id,
                tool_call=tool_update,
                options=options,
            )
            outcome = resp.outcome
            if isinstance(outcome, s.AllowedOutcome):
                if outcome.option_id == "approve":
                    return HumanInputResponse(
                        plan_decision="approve",
                        selected_option="Approve",
                        answered_by="user_zed",
                    )
                if outcome.option_id == "approve_auto_edits":
                    return HumanInputResponse(
                        plan_decision="approve_auto_edits",
                        selected_option="Approve & auto-accept edits",
                        answered_by="user_zed",
                    )
                if outcome.option_id == "reject_feedback":
                    sess.awaiting_freeform_input = req
                    raise AwaitingHumanInput(req)
            return HumanInputResponse(
                plan_decision="reject",
                cancelled=True,
                answered_by="user_zed",
            )

        # Free-form question with no suggested choices: end the turn so next message answers.
        if not req.options:
            sess.awaiting_freeform_input = req
            raise AwaitingHumanInput(req)

        tool_update = s.ToolCallUpdate(
            tool_call_id=call_id,
            title=f"Question: {req.question}",
            name="ask_user",
            kind="other",
            status="pending",
            content=[
                s.ContentToolCallContent(
                    type="content",
                    content=s.TextContentBlock(type="text", text=req.question),
                )
            ],
        )
        q_options = [
            s.PermissionOption(
                option_id=f"opt_{idx}",
                name=opt,
                kind="allow_once",
            )
            for idx, opt in enumerate(req.options)
        ]
        q_options.append(
            s.PermissionOption(
                option_id="type_answer",
                name="Type my answer",
                kind="reject_once",
            )
        )
        resp = await self._conn.request_permission(
            session_id=sess.session_id,
            tool_call=tool_update,
            options=q_options,
        )
        outcome = resp.outcome
        if isinstance(outcome, s.AllowedOutcome):
            opt_id = outcome.option_id
            if opt_id == "type_answer":
                sess.awaiting_freeform_input = req
                raise AwaitingHumanInput(req)
            if opt_id.startswith("opt_"):
                idx_str = opt_id[len("opt_") :]
                if idx_str.isdigit():
                    idx = int(idx_str)
                    if 0 <= idx < len(req.options):
                        chosen = req.options[idx]
                        return HumanInputResponse(
                            answer=chosen,
                            selected_option=chosen,
                            answered_by="user_zed",
                        )
        return HumanInputResponse(cancelled=True, answered_by="user_zed")

    def _session_config_options(
        self, sess: _AcpSession
    ) -> list[s.SessionConfigOptionSelect]:
        current_model = sess.runner.agent.model_spec
        pool = build_model_pool(current_model, health=sess.runner.provider_health)
        models = pool.all_models
        return [
            s.SessionConfigOptionSelect(
                id="model",
                name="Model",
                description="Active LLM provider and model",
                category="model",
                current_value=current_model,
                options=[
                    s.SessionConfigSelectOption(value=spec, name=spec)
                    for spec in models
                ],
            ),
            s.SessionConfigOptionSelect(
                id="agent",
                name="Agent",
                description="Active Mel persona",
                category="mode",
                current_value=sess.runner.agent.agent_name,
                options=[
                    s.SessionConfigSelectOption(value=name, name=name)
                    for name in sorted(load_worker_catalog(sess.workspace_root).workers)
                ],
            ),
            s.SessionConfigOptionSelect(
                id="plan_mode",
                name="Plan mode",
                description="Lock file edits until a plan is approved",
                category="mode",
                current_value="on" if sess.runner.agent.policy.plan_mode else "off",
                options=[
                    s.SessionConfigSelectOption(value="off", name="Off"),
                    s.SessionConfigSelectOption(value="on", name="On (planning)"),
                ],
            ),
        ]

    async def _send_available_commands(self, session_id: str) -> None:
        # Delay briefly so the SDK's _run_request task writes NewSessionResponse/LoadSessionResponse
        # before the AvailableCommandsUpdate notification goes out on the wire.
        await asyncio.sleep(0.05)
        try:
            await self._send_update(
                session_id,
                s.AvailableCommandsUpdate(
                    available_commands=build_acp_available_commands()
                ),
            )
        except Exception as e:  # noqa: BLE001
            logger.debug("ACP available_commands update skipped: %s", e)

    async def _send_startup_notice(self, session_id: str, text: str) -> None:
        await asyncio.sleep(0.05)
        try:
            await self._send_update(
                session_id,
                s.AgentMessageChunk(
                    session_update="agent_message_chunk",
                    content=s.TextContentBlock(type="text", text=f"⚠️ {text}"),
                ),
            )
        except Exception as e:  # noqa: BLE001
            logger.debug("ACP startup notice skipped: %s", e)

    def _schedule_post_open_updates(self, sess: _AcpSession) -> None:
        if self._conn is None:
            return
        sess.commands_task = asyncio.create_task(
            self._send_available_commands(sess.session_id)
        )
        if self._startup_notice and not self._notice_sent:
            self._notice_sent = True
            sess.notice_task = asyncio.create_task(
                self._send_startup_notice(sess.session_id, self._startup_notice)
            )
        elif (
            sess.runner.budget_tracker.project_limits is not None
            and sess.runner.budget_tracker.project_limits.has_any_limit()
        ):
            proj_msg = (
                f"Project budget active (.maverick/budget.toml): "
                f"{sess.runner.budget_tracker.project_limits.summary()}"
            )
            sess.notice_task = asyncio.create_task(
                self._send_startup_notice(sess.session_id, proj_msg)
            )

    def _builder_accepts_kwarg(self, name: str) -> bool:
        try:
            params = inspect.signature(self._agent_builder).parameters
        except (TypeError, ValueError):
            return False
        return name in params or any(
            p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
        )

    def _build_agent(
        self,
        agent_name: str,
        *,
        mcp_session: McpSession | None = None,
        cache_ttl: str | None = None,
        system_prompt_override: str | None = None,
        catalog: dict[str, Any] | None = None,
        model_override_explicit: bool | None = None,
        max_context_tokens: int | None = None,
        **kwargs: Any,
    ) -> CodingAgent:
        extra: dict[str, Any] = {}
        if mcp_session is not None and self._builder_accepts_kwarg("mcp_session"):
            extra["mcp_session"] = mcp_session
        if cache_ttl is not None and self._builder_accepts_kwarg("cache_ttl"):
            extra["cache_ttl"] = cache_ttl
        if system_prompt_override is not None and self._builder_accepts_kwarg(
            "system_prompt_override"
        ):
            extra["system_prompt_override"] = system_prompt_override
        if catalog is not None and self._builder_accepts_kwarg("catalog"):
            extra["catalog"] = catalog
        if model_override_explicit is not None and self._builder_accepts_kwarg(
            "model_override_explicit"
        ):
            extra["model_override_explicit"] = model_override_explicit
        if max_context_tokens is not None and self._builder_accepts_kwarg(
            "max_context_tokens"
        ):
            extra["max_context_tokens"] = max_context_tokens
        return self._agent_builder(agent_name, **extra, **kwargs)

    async def _open_session(
        self,
        session_id: str,
        workspace_root: Path,
        model_spec: str,
        *,
        agent_name: str | None = None,
        mcp_servers: list[Any] | None = None,
        existing_trace_path: str = "",
        system_prompt_override: str | None = None,
        model_override_explicit: bool | None = None,
    ) -> _AcpSession:
        session_ref: list[_AcpSession] = []
        sandbox = self._make_sandbox(workspace_root)
        # Always enforce auto_approve=False in ACP mode so the client's permission mode decides.
        tracker = ProvenanceTracker(
            surface="zed",
            session_id=session_id,
            workspace_root=workspace_root,
            store=self._provenance_store,
        )
        policy = build_policy(
            auto_approve=False,
            sandbox_type=self._sandbox_type,
            workspace_root=workspace_root,
            provenance_check=self._provenance_check,
            provenance_tracker=tracker,
        )
        approver = self._make_acp_approver(session_ref)

        mcp_cfg = resolve_mcp_config(
            workspace_root=workspace_root,
            mcp_config_path=self._mcp_config_path,
            mcp_enabled=self._mcp_enabled,
        )
        for warning in format_mcp_config_warnings(mcp_cfg):
            if warning not in self._mcp_warnings_shown:
                self._mcp_warnings_shown.add(warning)
                print(f"[warning] {warning}", file=sys.stderr)
        if self._mcp_enabled and mcp_servers:
            acp_entries = convert_acp_mcp_servers(
                mcp_servers, workspace_root=workspace_root
            )
            mcp_cfg = merge_mcp_config_with_acp(mcp_cfg, acp_entries)

        proj_approval: ApprovalState | None = approval_state_for_config(
            mcp_cfg, workspace_root
        )
        mcp_session = McpSession.from_config(
            mcp_cfg,
            policy=policy,
            approver=approver,
            project_approval=proj_approval,
            interactive_project_approval=True,
            client_overrides=self._mcp_client_overrides,
        )
        await mcp_session.connect()
        effective_cache_ttl = resolve_cache_ttl(
            "zed", cli_override=self._cache_ttl, workspace_root=workspace_root
        )
        try:
            agent = self._build_agent(
                agent_name or self._agent_name,
                model_spec=model_spec,
                policy=policy,
                approver=approver,
                sandbox=sandbox,
                workspace_root=workspace_root,
                autonomous=False,
                context_window=self._context_window,
                max_context_tokens=self._max_context_tokens,
                mcp_session=mcp_session,
                cache_ttl=effective_cache_ttl,
                system_prompt_override=system_prompt_override,
                model_override_explicit=(
                    self._model_override_explicit
                    if model_override_explicit is None
                    else model_override_explicit
                ),
            )
        except (ValueError, RuntimeError) as e:
            await mcp_session.aclose()
            sandbox.close()
            raise acp.RequestError.internal_error({"message": str(e)}) from e

        if self._trace_sessions:
            agent.output_store.rebind_session_dir(
                session_outputs_dir("zed", session_id, base_dir=self._outputs_root),
                base_dir=self._outputs_root,
            )

        resolved_budget = load_budget_config(
            workspace_root=workspace_root,
            cli_max_turn_cost=self._max_turn_cost,
            cli_max_session_cost=self._max_session_cost,
            cli_max_turn_tokens=self._max_turn_tokens,
            cli_max_session_tokens=self._max_session_tokens,
        )
        budget_tracker = BudgetTracker(
            resolved_budget.limits,
            project_limits=resolved_budget.project_limits,
            warnings=resolved_budget.warnings,
            cache_ttl=agent.cache_ttl,
        )
        runner = HarnessRunner(
            agent,
            context_window=self._context_window,
            max_context_tokens=self._max_context_tokens,
            stream_text=True,
            verify_command=self._verify_command,
            surface="zed",
            session_id=session_id,
            budget_tracker=budget_tracker,
            human_input_handler=self._make_acp_input_handler(session_ref),
        )
        tracer = resolve_session_tracer(
            "zed",
            agent_name=agent.agent_name,
            session_id=session_id,
            traces_root=self._traces_root,
            existing_trace_path=existing_trace_path,
            enabled=self._trace_sessions,
        )
        sess = _AcpSession(
            session_id=session_id,
            workspace_root=workspace_root,
            runner=runner,
            mcp_session=mcp_session,
            tracer=tracer,
        )
        session_ref.append(sess)
        self._sessions[session_id] = sess
        return sess

    async def _persist_session(self, sess: _AcpSession) -> None:
        history_copy = list(sess.runner.agent.message_history)
        record = StoredSession(
            session_id=sess.session_id,
            title=sess.title or "Untitled session",
            agent_name=sess.runner.agent.agent_name,
            model_spec=sess.runner.agent.model_spec,
            sandbox_type=self._sandbox_type,
            workspace_root=str(sess.workspace_root),
            plan_mode=sess.runner.agent.policy.plan_mode,
            approved_plan=sess.runner.agent.approved_plan,
            trace_path=str(sess.tracer.path) if sess.tracer is not None else "",
            system_prompt=sess.runner.agent._instructions,
            cache_ttl=sess.runner.agent.cache_ttl,
            last_request_at=sess.runner.last_request_at,
            turns=sess.turns,
            created_at=sess.created_at,
        )

        def _save() -> None:
            record.conversation_json = serialize_messages(history_copy)
            self._store.save_session(record)

        await asyncio.to_thread(_save)

    async def new_session(
        self,
        cwd: str,
        additional_directories: list[str] | None = None,
        mcp_servers: list[Any] | None = None,
        system_prompt: Any = None,
        config_options: list[Any] | None = None,
        **kwargs: Any,
    ) -> s.NewSessionResponse:
        del additional_directories, system_prompt, config_options, kwargs
        if not cwd or not cwd.strip():
            raise acp.RequestError.invalid_params({"cwd": "cwd is required"})
        try:
            workspace_root = validate_workspace_root(cwd)
        except ValueError as e:
            raise acp.RequestError.invalid_params({"cwd": str(e)}) from e

        session_id = f"acp-{uuid.uuid4().hex[:10]}"
        sess = await self._open_session(
            session_id,
            workspace_root,
            self._default_model,
            mcp_servers=mcp_servers,
            model_override_explicit=self._model_override_explicit,
        )
        self._schedule_post_open_updates(sess)
        return s.NewSessionResponse(
            session_id=session_id,
            config_options=list(self._session_config_options(sess)),
        )

    def _resolved_tui_db_path(self) -> Path:
        return (
            (self._tui_sessions_db_path or default_tui_sessions_db_path())
            .expanduser()
            .resolve()
        )

    def _list_terminal_sessions(self) -> list[StoredSession]:
        db = self._resolved_tui_db_path()
        if not db.exists():
            return []
        mgr = TuiSessionManager(db)
        try:
            return mgr.list_all()
        except Exception as e:  # noqa: BLE001
            logger.debug("Could not read terminal sessions from %s: %s", db, e)
            return []
        finally:
            mgr.close()

    def _get_terminal_session(self, session_id: str) -> StoredSession | None:
        db = self._resolved_tui_db_path()
        if not db.exists():
            return None
        mgr = TuiSessionManager(db)
        try:
            return mgr.get_session(session_id)
        except Exception as e:  # noqa: BLE001
            logger.debug("Could not read terminal session %s: %s", session_id, e)
            return None
        finally:
            mgr.close()

    async def load_session(
        self,
        cwd: str,
        session_id: str,
        mcp_servers: list[Any] | None = None,
        additional_directories: list[str] | None = None,
        system_prompt: Any = None,
        config_options: list[Any] | None = None,
        **kwargs: Any,
    ) -> s.LoadSessionResponse:
        del additional_directories, system_prompt, config_options, kwargs
        stored = self._store.get_session(session_id)
        from_terminal = False
        if stored is None:
            stored = self._get_terminal_session(session_id)
            if stored is None:
                raise acp.RequestError.resource_not_found(session_id)
            from_terminal = True
        if not cwd or not cwd.strip():
            raise acp.RequestError.invalid_params({"cwd": "cwd is required"})
        try:
            workspace_root = validate_workspace_root(cwd)
        except ValueError as e:
            raise acp.RequestError.invalid_params({"cwd": str(e)}) from e

        if from_terminal:
            try:
                stored_ws = Path(stored.workspace_root).expanduser().resolve()
            except OSError:
                stored_ws = None
            if stored_ws != workspace_root.resolve():
                raise acp.RequestError.resource_not_found(session_id)
            try:
                load_session_history(stored)
            except DamagedSessionError as e:
                raise acp.RequestError.internal_error({"message": str(e)}) from e

        existing = self._sessions.pop(session_id, None)
        if existing is not None:
            if existing.mcp_session is not None:
                await existing.mcp_session.aclose()
            existing.runner.agent.close()

        target_model = stored.model_spec or self._default_model
        loaded_workers = load_worker_catalog(workspace_root)
        target_agent = (
            stored.agent_name
            if stored.agent_name in loaded_workers.workers
            else self._agent_name
        )
        resume_trace_path = "" if from_terminal else stored.trace_path
        if from_terminal and self._provenance_store is not None:
            try:
                self._provenance_store.copy_session(
                    session_id,
                    session_id,
                    src_surface="tui",
                    dst_surface="zed",
                )
            except Exception as e:  # noqa: BLE001
                logger.debug(
                    "Failed to copy terminal provenance for %s: %s", session_id, e
                )
        effective_ttl = resolve_cache_ttl(
            "zed", cli_override=self._cache_ttl, workspace_root=workspace_root
        )
        resumed_ts = stored.last_request_at or stored.updated_at
        resumed_prompt = resolve_resumed_system_prompt(
            stored.system_prompt,
            resumed_ts,
            cache_ttl=effective_ttl,
        )
        try:
            sess = await self._open_session(
                session_id,
                workspace_root,
                target_model,
                agent_name=target_agent,
                mcp_servers=mcp_servers,
                existing_trace_path=resume_trace_path,
                system_prompt_override=resumed_prompt,
                model_override_explicit=True,
            )
        except (ValueError, RuntimeError, acp.RequestError):
            if target_model != self._default_model:
                sess = await self._open_session(
                    session_id,
                    workspace_root,
                    self._default_model,
                    agent_name=target_agent,
                    mcp_servers=mcp_servers,
                    existing_trace_path=resume_trace_path,
                    system_prompt_override=resumed_prompt,
                    model_override_explicit=True,
                )
            else:
                raise

        if from_terminal:
            if (
                self._trace_sessions
                and sess.runner.agent.output_store.session_dir is not None
            ):
                tui_out = session_outputs_dir(
                    "tui", session_id, base_dir=self._outputs_root
                )
                copy_session_outputs(
                    tui_out, sess.runner.agent.output_store.session_dir
                )
            restore_history_onto_agent(sess.runner.agent, stored)
            history = list(sess.runner.agent.message_history)
        else:
            history = deserialize_messages(stored.conversation_json)
            sess.runner.agent.message_history = history
            sess.runner.agent.policy.plan_mode = bool(stored.plan_mode)
            sess.runner.agent.policy.pre_plan_mode = None
            sess.runner.agent.approved_plan = stored.approved_plan or ""
        sess.runner.sync_todos_from_history()
        sess.runner.seed_resumed_cache(
            model_spec=stored.model_spec,
            agent_name=stored.agent_name,
            system_prompt=stored.system_prompt,
            cache_ttl=stored.cache_ttl,
            last_request_at=resumed_ts,
            had_prior_turns=stored.turns > 0,
        )
        seed_surface = "tui" if from_terminal else "zed"
        seed_cost, seed_tok, seed_priced, seed_warn = await asyncio.to_thread(
            get_session_usage_totals,
            seed_surface,
            session_id,
            db_path=self._telemetry_db_path,
            traces_dir=self._traces_root,
            refresh=True,
        )
        sess.runner.budget_tracker.seed_session_totals(
            cost_usd=seed_cost,
            tokens=seed_tok,
            has_priced_calls=seed_priced,
            warning=seed_warn,
        )
        sess.title = stored.title
        sess.turns = stored.turns
        if stored.created_at:
            sess.created_at = stored.created_at

        if from_terminal:
            # Copy into acp_sessions.db while leaving tui_sessions.db untouched.
            await self._persist_session(sess)

        await self._replay_history(session_id, history)
        if sess.runner.todos:
            await self._send_plan_update(sess)

        self._schedule_post_open_updates(sess)
        return s.LoadSessionResponse(
            config_options=list(self._session_config_options(sess))
        )

    async def _replay_history(
        self, session_id: str, history: list[ModelMessage]
    ) -> None:
        """Send a saved conversation to the client the way it looked live."""
        # Results by call id, so each call can be shown with its outcome.
        results: dict[str, ToolReturnPart | RetryPromptPart] = {}
        for msg in history:
            if isinstance(msg, ModelRequest):
                for part in msg.parts:
                    if (
                        isinstance(part, (ToolReturnPart, RetryPromptPart))
                        and part.tool_call_id
                    ):
                        results[part.tool_call_id] = part

        turn_had_output = True  # nothing to separate before the first prompt
        for msg in history:
            if isinstance(msg, ModelRequest):
                for part in msg.parts:
                    if (
                        isinstance(part, UserPromptPart)
                        and isinstance(part.content, str)
                        and part.content
                    ):
                        if is_date_note(part.content):
                            continue
                        if is_mel_note(part.content):
                            await self._send_update(
                                session_id,
                                s.SessionUpdateNotice(
                                    severity="info",
                                    title="Mel note",
                                    description=part.content.strip(),
                                ),
                            )
                            continue
                        if not turn_had_output:
                            await self._send_update(
                                session_id,
                                s.AgentMessageChunk(
                                    session_update="agent_message_chunk",
                                    content=s.TextContentBlock(
                                        type="text", text="_(stopped)_"
                                    ),
                                ),
                            )
                        await self._send_update(
                            session_id,
                            s.UserMessageChunk(
                                session_update="user_message_chunk",
                                content=s.TextContentBlock(
                                    type="text", text=part.content
                                ),
                            ),
                        )
                        turn_had_output = False
            elif isinstance(msg, ModelResponse):
                for part in msg.parts:
                    if isinstance(part, TextPart) and part.content:
                        await self._send_update(
                            session_id,
                            s.AgentMessageChunk(
                                session_update="agent_message_chunk",
                                content=s.TextContentBlock(
                                    type="text", text=part.content
                                ),
                            ),
                        )
                        turn_had_output = True
                    elif isinstance(part, ToolCallPart):
                        await self._replay_tool_call(
                            session_id, part, results.get(part.tool_call_id)
                        )
                        turn_had_output = True

    async def _replay_tool_call(
        self,
        session_id: str,
        call: ToolCallPart,
        result: ToolReturnPart | RetryPromptPart | None,
    ) -> None:
        args = call.args_as_dict()
        call_id = call.tool_call_id or f"{session_id}-replay-{uuid.uuid4().hex[:8]}"
        sess_obj = self._sessions.get(session_id)
        policy = sess_obj.runner.agent.policy if sess_obj is not None else None
        kind = _tool_kind(call.tool_name, policy)
        # edit_file's args hold both sides of the edit. write_file's diff would read
        # today's file as the "old" text, which is wrong for history, so skip it.
        diff = (
            _build_edit_diff(
                call.tool_name, args, self._sessions[session_id].workspace_root
            )
            if call.tool_name == "edit_file"
            else None
        )
        await self._send_update(
            session_id,
            s.ToolCallStart(
                tool_call_id=call_id,
                title=_tool_title(call.tool_name, args),
                name=call.tool_name,
                kind=kind,
                status="in_progress",
                raw_input=args,
                content=[diff] if diff is not None else None,
            ),
        )

        if result is None:
            output = "No result was recorded."
            status: s.ToolCallStatus = "failed"
        elif isinstance(result, RetryPromptPart):
            output = str(result.content)
            status = "failed"
        else:
            output = str(result.content)
            failed = result.outcome != "success" or output.startswith(
                ("Error:", "Permission denied", "Denied:", "Cancelled by user.")
            )
            status = "failed" if failed else "completed"
        if len(output) > _REPLAY_OUTPUT_CHARS:
            output = output[:_REPLAY_OUTPUT_CHARS] + "\n… (truncated)"

        content: list[Any] = [diff] if diff is not None else []
        content.append(
            s.ContentToolCallContent(
                content=s.TextContentBlock(type="text", text=output)
            )
        )
        await self._send_update(
            session_id,
            s.ToolCallProgress(
                tool_call_id=call_id,
                kind=kind,
                status=status,
                content=content,
                raw_output=output,
            ),
        )

    async def list_sessions(
        self,
        cwd: str | None = None,
        cursor: str | None = None,
        archived: Any = None,
        **kwargs: Any,
    ) -> s.ListSessionsResponse:
        del cursor, archived, kwargs
        acp_stored = self._store.list_sessions()
        acp_ids = {rec.session_id for rec in acp_stored}
        target_cwd: Path | None = None
        if cwd and cwd.strip():
            try:
                target_cwd = Path(cwd).expanduser().resolve()
            except OSError:
                target_cwd = None

        candidates: list[tuple[str, s.SessionInfo]] = []
        for stored in acp_stored:
            if target_cwd is not None:
                try:
                    stored_cwd = Path(stored.workspace_root).expanduser().resolve()
                except OSError:
                    continue
                if stored_cwd != target_cwd:
                    continue
            sort_ts = stored.updated_at or stored.created_at or ""
            candidates.append(
                (
                    sort_ts,
                    s.SessionInfo(
                        session_id=stored.session_id,
                        cwd=stored.workspace_root,
                        title=stored.title or None,
                        updated_at=stored.updated_at or None,
                    ),
                )
            )

        for t_stored in self._list_terminal_sessions():
            if t_stored.session_id in acp_ids:
                continue
            if target_cwd is not None:
                try:
                    t_cwd = Path(t_stored.workspace_root).expanduser().resolve()
                except OSError:
                    continue
                if t_cwd != target_cwd:
                    continue
            sort_ts = t_stored.updated_at or t_stored.created_at or ""
            marked_title = (
                f"[terminal] {t_stored.title}" if t_stored.title else "[terminal]"
            )
            candidates.append(
                (
                    sort_ts,
                    s.SessionInfo(
                        session_id=t_stored.session_id,
                        cwd=t_stored.workspace_root,
                        title=marked_title,
                        updated_at=t_stored.updated_at or None,
                    ),
                )
            )

        candidates.sort(key=lambda pair: pair[0], reverse=True)
        items = [info for _, info in candidates[:50]]
        return s.ListSessionsResponse(sessions=items)

    async def delete_session(
        self, session_id: str, **kwargs: Any
    ) -> s.DeleteSessionResponse:
        del kwargs
        sess = self._sessions.pop(session_id, None)
        if sess is not None:
            if sess.commands_task is not None and not sess.commands_task.done():
                sess.commands_task.cancel()
            if sess.notice_task is not None and not sess.notice_task.done():
                sess.notice_task.cancel()
            if sess.active_task is not None and not sess.active_task.done():
                sess.cancelled = True
                sess.active_task.cancel()
            if sess.mcp_session is not None:
                await sess.mcp_session.aclose()
            await sess.runner.agent.aclose()
        await asyncio.to_thread(self._store.delete_session, session_id)
        if self._provenance_store is not None:
            try:
                await asyncio.to_thread(
                    self._provenance_store.delete_session, session_id, surface="zed"
                )
            except Exception as e:  # noqa: BLE001
                logger.debug("Failed to delete provenance for %s: %s", session_id, e)
        if self._trace_sessions:
            delete_session_outputs(
                session_outputs_dir("zed", session_id, base_dir=self._outputs_root),
                base_dir=self._outputs_root,
            )
        return s.DeleteSessionResponse()

    async def set_config_option(
        self,
        config_id: str,
        session_id: str,
        value: str | bool,
        **kwargs: Any,
    ) -> s.SetSessionConfigOptionResponse:
        del kwargs
        sess = self._sessions.get(session_id)
        if sess is None:
            raise acp.RequestError.resource_not_found(session_id)
        if sess.active_task is not None and not sess.active_task.done():
            raise acp.RequestError.invalid_request(
                {"message": "Cannot change config while a turn is running."}
            )
        val_str = str(value).strip()
        if config_id == "model":
            try:
                sess.runner.agent.switch_model(val_str)
            except (ValueError, RuntimeError) as e:
                raise acp.RequestError.invalid_params({"value": str(e)}) from e
        elif config_id == "agent":
            loaded_workers = load_worker_catalog(sess.workspace_root)
            if val_str not in loaded_workers.workers:
                raise acp.RequestError.invalid_params(
                    {"value": f"Unknown agent '{val_str}'."}
                )
            old_agent = sess.runner.agent
            sandbox = self._make_sandbox(sess.workspace_root)
            new_policy = build_policy(
                auto_approve=False,
                sandbox_type=self._sandbox_type,
                workspace_root=sess.workspace_root,
                provenance_check=self._provenance_check,
                provenance_tracker=old_agent.policy.provenance_tracker,
                project_command_store=old_agent.policy.project_command_store,
            )
            new_policy.plan_mode = old_agent.policy.plan_mode
            new_policy.plan_mode_source = old_agent.policy.plan_mode_source
            new_approver = self._make_acp_approver([sess])
            try:
                new_agent = self._build_agent(
                    val_str,
                    model_spec=old_agent.model_spec,
                    policy=new_policy,
                    approver=new_approver,
                    sandbox=sandbox,
                    workspace_root=sess.workspace_root,
                    autonomous=False,
                    context_window=old_agent.context_window,
                    max_context_tokens=old_agent.max_context_tokens,
                    mcp_session=sess.mcp_session,
                    cache_ttl=old_agent.cache_ttl,
                    catalog=loaded_workers.workers,
                )
            except (ValueError, RuntimeError) as e:
                sandbox.close()
                raise acp.RequestError.internal_error({"message": str(e)}) from e
            if sess.mcp_session is not None:
                sess.mcp_session.set_policy(new_policy)
                sess.mcp_session.set_approver(new_approver)
            if old_agent.output_store.is_disk_backed:
                new_agent.output_store.rebind_session_dir(
                    old_agent.output_store.session_dir,
                    base_dir=old_agent.output_store.base_dir,
                )
            new_agent.approved_plan = old_agent.approved_plan
            sess.runner.agent = new_agent
            old_agent.close()
        elif config_id == "plan_mode":
            low = val_str.lower()
            if low in {"on", "true", "1"}:
                target_plan = True
            elif low in {"off", "false", "0"}:
                target_plan = False
            else:
                raise acp.RequestError.invalid_params(
                    {"value": "plan_mode must be 'on' or 'off'."}
                )
            pm_ev = sess.runner.set_plan_mode(target_plan, source="user")
            if (
                not target_plan
                and sess.awaiting_freeform_input is not None
                and sess.awaiting_freeform_input.kind == "plan_approval"
            ):
                sess.awaiting_freeform_input = None
            if pm_ev is not None and sess.tracer is not None:
                sess.tracer.log_event(pm_ev)
        else:
            raise acp.RequestError.invalid_params(
                {"config_id": f"Unknown config option '{config_id}'."}
            )
        await self._persist_session(sess)
        return s.SetSessionConfigOptionResponse(
            config_options=list(self._session_config_options(sess))
        )

    async def _send_update(self, session_id: str, update: Any) -> None:
        if self._conn is not None:
            await self._conn.session_update(session_id=session_id, update=update)

    async def _send_plan_update(self, sess: _AcpSession) -> None:
        """Push the current todo list to Zed's built-in plan view via AgentPlanUpdate."""
        entries = [
            s.PlanEntry(
                content=item.text,
                priority="medium",
                status=item.status,
            )
            for item in sess.runner.todos
        ]
        await self._send_update(
            sess.session_id,
            s.AgentPlanUpdate(entries=entries),
        )

    async def _send_unused_messages(
        self, session_id: str, messages: list[str], *, reason: str
    ) -> None:
        """Print unused steer/queued messages in the chat (Zed has no input-box restore API)."""
        clean = [m.strip() for m in messages if m and m.strip()]
        if not clean:
            return
        lines = [f"{reason} — unused message(s) (not sent):"]
        for msg in clean:
            lines.append(f"- {msg}")
        await self._send_update(
            session_id,
            s.AgentMessageChunk(
                content=s.TextContentBlock(type="text", text="\n".join(lines))
            ),
        )

    async def _run_prompt_turn(
        self, sess: _AcpSession, prompt_text: str
    ) -> s.PromptResponse:
        stop_reason: s.StopReason = "end_turn"
        usage: s.Usage | None = None
        call_counter = 0
        streamed = False
        trace_indexed = False
        if not sess.title and prompt_text.strip():
            sess.title = prompt_text.strip().splitlines()[0][:60]

        try:
            async with aclosing(sess.runner.run_turn(prompt_text)) as turn_events:
                async for event in turn_events:
                    if sess.tracer is not None and not isinstance(
                        event, AssistantTextDelta
                    ):
                        sess.tracer.log_event(event)
                    if isinstance(event, HelperProgress):
                        await self._send_update(
                            sess.session_id,
                            s.AgentThoughtChunk(
                                session_update="agent_thought_chunk",
                                content=s.TextContentBlock(
                                    type="text",
                                    text=f"[{event.helper_name}] {event.summary}\n",
                                ),
                            ),
                        )
                        continue
                    if isinstance(event, ToolCallStarted):
                        streamed = False
                        call_counter += 1
                        call_id = (
                            event.tool_call_id or f"{sess.session_id}-tc-{call_counter}"
                        )
                        sess.pending_call_ids.setdefault(event.tool_name, []).append(
                            call_id
                        )
                        parsed_args = _parse_args_json(event.args)
                        sess.pending_args[call_id] = parsed_args
                        kind = _tool_kind(event.tool_name, sess.runner.agent.policy)
                        diff = _build_edit_diff(
                            event.tool_name, parsed_args, sess.workspace_root
                        )
                        content_blocks: list[Any] | None = None
                        if diff is not None:
                            sess.pending_diffs[call_id] = diff
                            content_blocks = [diff]
                        await self._send_update(
                            sess.session_id,
                            s.ToolCallStart(
                                tool_call_id=call_id,
                                title=_tool_title(event.tool_name, parsed_args),
                                name=event.tool_name,
                                kind=kind,
                                status="in_progress",
                                raw_input=parsed_args,
                                content=content_blocks,
                            ),
                        )
                    elif isinstance(event, ToolCallFinished):
                        queue = sess.pending_call_ids.get(event.tool_name)
                        if event.tool_call_id:
                            call_id = event.tool_call_id
                            if queue and call_id in queue:
                                queue.remove(call_id)
                        elif queue:
                            call_id = queue.pop(0)
                        else:
                            call_counter += 1
                            call_id = f"{sess.session_id}-tc-{call_counter}"

                        output_text = event.full_output or event.output_preview
                        if event.output_ref and (
                            event.output_ref.get("truncated")
                            or "recall_output(" in output_text
                            or "omitted from middle" in output_text
                            or int(event.output_ref.get("size_bytes", 0)) > 15_000
                        ):
                            saved_path = event.output_ref.get("path", "")
                            if saved_path:
                                output_text = (
                                    f"{output_text}\n[saved: {saved_path}]"
                                    if output_text
                                    else f"[saved: {saved_path}]"
                                )
                        is_err = event.is_error or output_text.startswith(
                            ("Error:", "Permission denied", "Denied:")
                        )
                        status: s.ToolCallStatus = "failed" if is_err else "completed"
                        content_list: list[Any] = []
                        sess.pending_args.pop(call_id, None)
                        sess.claimed_perm_ids.discard(call_id)
                        diff = sess.pending_diffs.pop(call_id, None)
                        if diff is not None:
                            content_list.append(diff)
                        if output_text:
                            content_list.append(
                                s.ContentToolCallContent(
                                    content=s.TextContentBlock(
                                        type="text", text=output_text
                                    )
                                )
                            )
                        await self._send_update(
                            sess.session_id,
                            s.ToolCallProgress(
                                tool_call_id=call_id,
                                kind=_tool_kind(
                                    event.tool_name, sess.runner.agent.policy
                                ),
                                status=status,
                                content=content_list or None,
                                raw_output=output_text,
                            ),
                        )
                    elif isinstance(event, ContextCompacted):
                        desc = (
                            f"{event.before_messages} -> {event.after_messages} msgs "
                            f"(~{event.tokens_before:,} -> ~{event.tokens_after:,} tokens)"
                        )
                        if event.note:
                            desc = f"{desc} — {event.note}"
                        await self._send_update(
                            sess.session_id,
                            s.SessionUpdateNotice(
                                severity="info",
                                title="Context compacted",
                                description=desc,
                            ),
                        )
                    elif isinstance(event, RulePinned):
                        await self._send_update(
                            sess.session_id,
                            s.SessionUpdateNotice(
                                severity="info",
                                title="Rule pinned",
                                description="; ".join(event.rules),
                            ),
                        )
                    elif isinstance(event, RepeatedCall):
                        who = f"[{event.agent_name}] " if event.agent_name else ""
                        preview = f" {event.args_preview}" if event.args_preview else ""
                        await self._send_update(
                            sess.session_id,
                            s.SessionUpdateNotice(
                                severity="warning",
                                title="Repeated tool call",
                                description=(
                                    f"{who}{event.tool_name} repeated ×{event.count} "
                                    f"({event.action}){preview}"
                                ),
                            ),
                        )
                    elif isinstance(event, SleepStarted):
                        await self._send_update(
                            sess.session_id,
                            s.SessionUpdateNotice(
                                severity="info",
                                title=f"waiting {round(event.seconds)}s",
                                description=event.reason or "Waiting before next check",
                            ),
                        )
                    elif isinstance(event, SteerQueued):
                        await self._send_update(
                            sess.session_id,
                            s.SessionUpdateNotice(
                                severity="info",
                                title="Steer queued",
                                description=f"Waiting for next step: {event.text}",
                            ),
                        )
                    elif isinstance(event, SteerDelivered):
                        await self._send_update(
                            sess.session_id,
                            s.SessionUpdateNotice(
                                severity="info",
                                title="Steer delivered",
                                description=event.text,
                            ),
                        )
                    elif isinstance(event, TodoUpdated):
                        await self._send_plan_update(sess)
                    elif isinstance(event, PlanModeChanged):
                        await self._send_update(
                            sess.session_id,
                            s.ConfigOptionUpdate(
                                config_options=list(self._session_config_options(sess))
                            ),
                        )
                        await self._send_update(
                            sess.session_id,
                            s.SessionUpdateNotice(
                                severity="info",
                                title="Plan mode ON"
                                if event.active
                                else "Plan mode OFF",
                                description=(
                                    "File edits disabled until plan is approved."
                                    if event.active
                                    else f"Permission mode: {event.permission_mode}"
                                ),
                            ),
                        )
                    elif isinstance(event, VerifyStarted):
                        await self._send_update(
                            sess.session_id,
                            s.SessionUpdateNotice(
                                severity="info",
                                title=f"Running verify (attempt {event.attempt})",
                                description=event.command,
                            ),
                        )
                    elif isinstance(event, VerifyFinished):
                        if event.status == "passed":
                            sev = "info"
                            title = f"Verify passed (attempt {event.attempt})"
                        elif event.status in {
                            "timeout",
                            "not_approved",
                            "skipped_no_changes",
                            "skipped_missing_tool",
                        }:
                            sev = "warning"
                            title = f"Verify {event.status}"
                        else:
                            sev = "warning"
                            title = f"Verify failed (attempt {event.attempt}, exit {event.exit_code})"
                        desc = event.output_preview or event.command
                        await self._send_update(
                            sess.session_id,
                            s.SessionUpdateNotice(
                                severity=sev,
                                title=title,
                                description=desc[:400],
                            ),
                        )
                    elif isinstance(event, BudgetWarning):
                        await self._send_update(
                            sess.session_id,
                            s.SessionUpdateNotice(
                                severity="warning",
                                title="Budget warning",
                                description=event.message,
                            ),
                        )
                    elif isinstance(event, ProviderUnavailable):
                        await self._send_update(
                            sess.session_id,
                            s.SessionUpdateNotice(
                                severity="warning",
                                title=f"Provider {event.provider} {event.action}",
                                description=event.reason,
                            ),
                        )
                    elif isinstance(event, ModelSwitch):
                        await self._send_update(
                            sess.session_id,
                            s.SessionUpdateNotice(
                                severity="warning",
                                title=f"Model switched: {event.from_model} \u2192 {event.to_model}",
                                description=event.detail or event.reason,
                            ),
                        )
                    elif isinstance(event, CacheBreak):
                        if event.reason == "unknown" and is_local_model(
                            event.model_spec
                        ):
                            await self._send_update(
                                sess.session_id,
                                s.SessionUpdateNotice(
                                    severity="info",
                                    title="Local model reread",
                                    description=event.detail,
                                ),
                            )
                        else:
                            await self._send_update(
                                sess.session_id,
                                s.SessionUpdateNotice(
                                    severity="warning"
                                    if event.reason == "unknown"
                                    else "info",
                                    title=f"Cache break ({event.reason})",
                                    description=event.detail,
                                ),
                            )
                    elif isinstance(event, AssistantTextDelta):
                        if event.text:
                            streamed = True
                            await self._send_update(
                                sess.session_id,
                                s.AgentMessageChunk(
                                    content=s.TextContentBlock(
                                        type="text", text=event.text
                                    )
                                ),
                            )
                    elif isinstance(event, AssistantReply):
                        sess.turns += 1
                        if event.text and not streamed:
                            await self._send_update(
                                sess.session_id,
                                s.AgentMessageChunk(
                                    content=s.TextContentBlock(
                                        type="text", text=event.text
                                    )
                                ),
                            )
                        if event.input_tokens or event.output_tokens or usage is None:
                            usage = s.Usage(
                                total_tokens=event.input_tokens + event.output_tokens,
                                input_tokens=event.input_tokens,
                                output_tokens=event.output_tokens,
                                cached_read_tokens=event.cache_read_tokens,
                            )
                        if event.verify_status in {"verify_failed", "timeout"}:
                            await self._send_update(
                                sess.session_id,
                                s.SessionUpdateNotice(
                                    severity="warning",
                                    title="Verify failed",
                                    description=f"Turn finished with status '{event.verify_status}'.",
                                ),
                            )
                        usage_parts: list[str] = []
                        if event.cost_usd is not None:
                            sess_c = (
                                event.session_cost_usd
                                if event.session_cost_usd is not None
                                else sess.runner.budget_tracker.session_cost_usd_or_none
                            )
                            usage_parts.append(
                                f"turn {format_usd(event.cost_usd)}"
                                + (
                                    f" · session {format_usd(sess_c)}"
                                    if sess_c is not None
                                    else ""
                                )
                            )
                        elif (
                            sess.runner.budget_tracker.session_cost_usd_or_none
                            is not None
                        ):
                            usage_parts.append(
                                f"session {format_usd(sess.runner.budget_tracker.session_cost_usd_or_none)}"
                            )
                        if event.input_tokens or event.output_tokens:
                            cache_pct = format_cache_hit_pct(
                                event.input_tokens,
                                event.cache_read_tokens,
                                cache_write_tokens=event.cache_write_tokens,
                                model_spec=event.model_spec
                                or sess.runner.agent.model_spec,
                            )
                            usage_parts.append(
                                f"{event.input_tokens:,} in / {event.output_tokens:,} out · cache {cache_pct}"
                            )
                        sess_toks = (
                            event.session_tokens
                            or sess.runner.budget_tracker.session_tokens
                        )
                        if sess_toks > 0:
                            usage_parts.append(
                                f"session {format_tokens(sess_toks)} tok"
                            )
                        if sess.runner.budget_tracker.limits.has_any_limit():
                            usage_parts.append(
                                f"budget: {sess.runner.budget_tracker.limits.summary()}"
                            )
                        if usage_parts:
                            await self._send_update(
                                sess.session_id,
                                s.SessionUpdateNotice(
                                    severity="info",
                                    title="Usage",
                                    description=" · ".join(usage_parts),
                                ),
                            )
                        stop_reason = "end_turn"
                    elif isinstance(event, RunError):
                        unused_on_err = sess.runner.drain_undelivered_steers()
                        if unused_on_err and sess.tracer is not None:
                            for s_txt in unused_on_err:
                                sess.tracer.log_event(
                                    SteerReturned(text=s_txt, reason="error")
                                )
                        await self._send_update(
                            sess.session_id,
                            s.SessionUpdateNotice(
                                severity="error",
                                title="Run error",
                                description=event.message,
                            ),
                        )
                        if unused_on_err:
                            await self._send_unused_messages(
                                sess.session_id,
                                unused_on_err,
                                reason="Turn ended with an error",
                            )
                        if event.input_tokens or event.output_tokens or usage is None:
                            usage = s.Usage(
                                total_tokens=event.input_tokens + event.output_tokens,
                                input_tokens=event.input_tokens,
                                output_tokens=event.output_tokens,
                                cached_read_tokens=event.cache_read_tokens,
                            )
                        mapped_reason = _stop_reason_for_error(
                            event.message, event.kind
                        )
                        if mapped_reason is None:
                            raise acp.RequestError.internal_error(
                                {"message": event.message}
                            )
                        stop_reason = mapped_reason

            if sess.tracer is not None:
                trace_indexed = True
                turn_issues = await asyncio.to_thread(
                    index_and_check_trace_safe,
                    sess.tracer.path,
                    db_path=self._telemetry_db_path,
                    traces_root=self._traces_root,
                    workspace_root=sess.workspace_root,
                )
                if sess.checks_enabled:
                    note = format_turn_issues_note(turn_issues)
                    if note:
                        has_err = any(i.severity == "error" for i in turn_issues)
                        await self._send_update(
                            sess.session_id,
                            s.SessionUpdateNotice(
                                severity="error" if has_err else "warning",
                                title="Trace checks",
                                description=note,
                            ),
                        )
            return s.PromptResponse(stop_reason=stop_reason, usage=usage)
        finally:
            await self._persist_session(sess)
            if sess.tracer is not None and not trace_indexed:
                await asyncio.to_thread(
                    index_and_check_trace_safe,
                    sess.tracer.path,
                    db_path=self._telemetry_db_path,
                    traces_root=self._traces_root,
                    workspace_root=sess.workspace_root,
                )

    async def _maybe_handle_slash_command(
        self, sess: _AcpSession, prompt_text: str
    ) -> s.PromptResponse | None:
        """Handle Mel slash commands (/compact, /clear, /status, /model, /agent) directly."""
        if not prompt_text.startswith("/"):
            return None
        parts = prompt_text.split(maxsplit=1)
        cmd = parts[0].lower()
        arg = parts[1].strip() if len(parts) > 1 else ""

        if cmd == "/compact":
            before, after = sess.runner.compact_now()
            reply = f"Compacted context: ~{before:,} -> ~{after:,} tokens."
        elif cmd == "/clear":
            sess.runner.reset()
            sess.runner.agent.policy.allow_git_viewing_session = False
            sess.awaiting_freeform_input = None
            sess.title = ""
            sess.turns = 0
            await self._send_plan_update(sess)
            reply = "Conversation history cleared."
        elif cmd == "/todos":
            sub = arg.strip().lower()
            if sub == "clear":
                clear_ev = sess.runner.clear_todos()
                if sess.tracer is not None:
                    sess.tracer.log_event(clear_ev)
                await self._send_plan_update(sess)
                reply = "Todo list cleared."
            elif not sub:
                reply = format_todo_list(sess.runner.todos)
            else:
                reply = "Usage: /todos [clear]"
        elif cmd == "/status":
            transcript = from_pydantic_messages(sess.runner.agent.message_history)
            ov = sess.runner.agent.measured_overhead_tokens()
            est = estimate_tokens(transcript, overhead_tokens=ov)
            window = sess.runner.agent.effective_context_window()
            pins = extract_pinned_instructions(transcript)
            reply = (
                f"Agent: {sess.runner.agent.agent_name} | "
                f"Model: {sess.runner.agent.model_spec} | "
                f"Context: ~{est:,} / {window:,} tokens | "
                f"Workspace: {sess.workspace_root} | "
                f"Pinned rules: {len(pins)}"
            )
            mcp_statuses = sess.mcp_session.status() if sess.mcp_session else []
            mcp_lines = format_mcp_status(mcp_statuses, self._sandbox_type)
            if mcp_lines:
                reply += "\nMCP servers:\n" + "\n".join(mcp_lines)
            perm_lines = format_permissions_block(sess.runner.agent.policy)
            reply += "\nPermissions:\n" + "\n".join(perm_lines)
            reply += (
                f"\nDecisions: {format_decision_counts(sess.runner.decision_counts)}"
            )
            reply += (
                f"\nBudget: {sess.runner.budget_tracker.limits.summary()} "
                f"(session: {format_usd(sess.runner.budget_tracker.session_cost_usd_or_none)}, "
                f"{format_tokens(sess.runner.budget_tracker.session_tokens)} tok)"
            )
            verify_line = format_verify_status_line(
                sess.workspace_root,
                explicit_command=sess.runner.verify_command,
                enabled=sess.runner.verify_enabled,
            )
            reply += f"\nVerify: {verify_line}"
            status_pool = build_model_pool(
                sess.runner.agent.model_spec, health=sess.runner.provider_health
            )
            avail_txt = (
                ", ".join(
                    f"{p} ({len(ms)})"
                    for p, ms in status_pool.models_by_provider.items()
                )
                or "(empty)"
            )
            unavail_txt = "; ".join(
                f"{p}: {r}" for p, r in status_pool.unavailable_providers.items()
            )
            reply += f"\nModel pool: {avail_txt}" + (
                f" | unavailable: {unavail_txt}" if unavail_txt else ""
            )
            status_cfg = load_models_config(sess.workspace_root)
            status_roles = resolve_all_roles(
                pool=status_pool,
                main_model=sess.runner.agent.model_spec,
                config=status_cfg,
                cli_main_override=sess.runner.agent.model_spec,
                probe_ollama=False,
            )
            role_txt = ", ".join(f"{r.role}={r.model_spec}" for r in status_roles)
            if status_cfg.fallback:
                role_txt += f" | fallback={', '.join(status_cfg.fallback)}"
            reply += f"\nRoles: {role_txt}"
            waiting_steers = sess.runner.pending_steers()
            if waiting_steers:
                reply += f"\nWaiting steers: {len(waiting_steers)}"
        elif cmd == "/permissions":
            pol = sess.runner.agent.policy
            store = pol.project_command_store or ProjectCommandStore()
            sub_parts = arg.strip().split(maxsplit=1)
            sub_cmd = sub_parts[0].lower() if sub_parts else ""
            sub_val = sub_parts[1].strip() if len(sub_parts) > 1 else ""
            if sub_cmd == "clear":
                removed = store.clear(project_root=sess.workspace_root)
                reply = f"Removed {removed} allowed command(s) for this project."
            elif sub_cmd == "remove" and sub_val:
                entries, _warn = store.list_entries(project_root=sess.workspace_root)
                target_id = sub_val
                if sub_val.isdigit():
                    idx = int(sub_val) - 1
                    if 0 <= idx < len(entries):
                        target_id = entries[idx].id
                if store.remove(target_id):
                    reply = f"Removed allowed command `{target_id}`."
                else:
                    reply = f"Allowed command `{sub_val}` not found."
            else:
                entries, warn = store.list_entries(project_root=sess.workspace_root)
                proj_root = resolve_project_root(sess.workspace_root)
                ro_state = (
                    "on"
                    if (
                        pol.allow_project_commands and pol.auto_allow_read_only_commands
                    )
                    else "off"
                )
                lines = [
                    f"Permissions mode: {pol.mode}",
                    f"Read-only commands: {ro_state}",
                    f"Project: {proj_root}",
                ]
                if warn:
                    lines.append(f"Warning: {warn}")
                if entries:
                    lines.append("Always-allowed commands in this project:")
                    for i, e in enumerate(entries, start=1):
                        lines.append(
                            f"  {i}. `{e.command}` (folder: {e.cwd_rel}, {e.sandbox_type}, id: {e.id})"
                        )
                    lines.append(
                        "Use `/permissions remove <number|id>` or `/permissions clear`."
                    )
                else:
                    lines.append("No always-allowed commands saved for this project.")
                reply = "\n".join(lines)
        elif cmd == "/plan":
            sub = arg.strip().lower()
            if sub == "status":
                state_txt = (
                    "on (planning)" if sess.runner.agent.policy.plan_mode else "off"
                )
                reply = f"Plan mode: {state_txt}"
            elif sub in {"", "toggle", "on", "off", "enter", "exit"}:
                target_plan = (
                    not sess.runner.agent.policy.plan_mode
                    if sub in {"", "toggle"}
                    else sub in {"on", "enter"}
                )
                pm_ev = sess.runner.set_plan_mode(target_plan, source="user")
                if (
                    not target_plan
                    and sess.awaiting_freeform_input is not None
                    and sess.awaiting_freeform_input.kind == "plan_approval"
                ):
                    sess.awaiting_freeform_input = None
                if pm_ev is not None:
                    if sess.tracer is not None:
                        sess.tracer.log_event(pm_ev)
                    await self._send_update(
                        sess.session_id,
                        s.ConfigOptionUpdate(
                            config_options=list(self._session_config_options(sess))
                        ),
                    )
                    reply = (
                        "Plan mode ON — file edits disabled until plan is approved."
                        if pm_ev.active
                        else f"Plan mode OFF (no plan approved; permission mode: {pm_ev.permission_mode})."
                    )
                else:
                    reply = f"Plan mode is already {'on' if target_plan else 'off'}."
            else:
                reply = "Usage: /plan [on|off|status]"
        elif cmd == "/budget":
            _, reply = apply_budget_slash_command(sess.runner.budget_tracker, arg)
        elif cmd == "/verify":
            sub = arg.strip().lower() or "status"
            if sub == "on":
                sess.runner.verify_enabled = True
                reply = "Verify-before-finishing enabled for this session."
            elif sub == "off":
                sess.runner.verify_enabled = False
                reply = "Verify-before-finishing disabled for this session."
            elif sub == "now":
                lines: list[str] = []
                async for vev in sess.runner.run_verify_now():
                    if sess.tracer is not None:
                        sess.tracer.log_event(vev)
                    if isinstance(vev, VerifyStarted):
                        await self._send_update(
                            sess.session_id,
                            s.SessionUpdateNotice(
                                severity="info",
                                title="Running verify",
                                description=vev.command,
                            ),
                        )
                    elif isinstance(vev, VerifyFinished):
                        lines.append(
                            f"Verify {vev.status} ({vev.duration_ms}ms, exit={vev.exit_code})"
                        )
                        if vev.output_preview:
                            lines.append(vev.output_preview)
                reply = "\n".join(lines) or "Verify finished."
            elif sub == "status":
                reply = "Verify: " + format_verify_status_line(
                    sess.workspace_root,
                    explicit_command=sess.runner.verify_command,
                    enabled=sess.runner.verify_enabled,
                )
            else:
                reply = "Usage: /verify [on|off|now|status]"
        elif cmd == "/checks":
            sub = arg.strip().lower() or "status"
            if sub == "on":
                sess.checks_enabled = True
                reply = "End-of-turn trace checks enabled for this session."
            elif sub == "off":
                sess.checks_enabled = False
                reply = "End-of-turn trace checks disabled for this session."
            elif sub == "status":
                state_txt = "on" if sess.checks_enabled else "off"
                reply = f"Checks: {state_txt} (warn/error note at end of turn)"
            else:
                reply = "Usage: /checks [on|off|status]"
        elif cmd == "/mcp":
            mcp_statuses = sess.mcp_session.status() if sess.mcp_session else []
            mcp_lines = format_mcp_status(
                mcp_statuses, self._sandbox_type, include_tools=True
            )
            reply = (
                "MCP servers:\n" + "\n".join(mcp_lines)
                if mcp_lines
                else "No MCP servers configured."
            )
        elif cmd == "/model":
            if not arg:
                pool = build_model_pool(
                    sess.runner.agent.model_spec, health=sess.runner.provider_health
                )
                sess.runner.model_pool = pool
                models = pool.all_models
                reply = (
                    f"Current model: {sess.runner.agent.model_spec}\n"
                    f"Available: {', '.join(models) if models else '(none)'}"
                )
                if pool.unavailable_providers:
                    unavail = "; ".join(
                        f"{p}: {r}" for p, r in pool.unavailable_providers.items()
                    )
                    reply += f"\nUnavailable: {unavail}"
            else:
                try:
                    sess.runner.agent.switch_model(arg)
                    sess.runner.refresh_pool()
                    await self._send_update(
                        sess.session_id,
                        s.ConfigOptionUpdate(
                            config_options=list(self._session_config_options(sess))
                        ),
                    )
                    reply = f"Switched model to '{sess.runner.agent.model_spec}'."
                except (ValueError, RuntimeError) as e:
                    reply = f"Cannot switch model: {e}"
        elif cmd == "/agent":
            loaded_workers = load_worker_catalog(sess.workspace_root)
            if not arg or arg not in loaded_workers.workers:
                reply = (
                    f"Current agent: {sess.runner.agent.agent_name} "
                    f"(available: {', '.join(sorted(loaded_workers.workers))})"
                )
            else:
                await self.set_config_option("agent", sess.session_id, arg)
                await self._send_update(
                    sess.session_id,
                    s.ConfigOptionUpdate(
                        config_options=list(self._session_config_options(sess))
                    ),
                )
                reply = f"Switched agent to '{arg}' (fresh context)."
        else:
            return None

        await self._send_update(
            sess.session_id,
            s.AgentMessageChunk(content=s.TextContentBlock(type="text", text=reply)),
        )
        if (
            cmd in {"/compact", "/clear", "/plan"}
            or (cmd == "/model" and arg)
            or (cmd == "/todos" and arg.strip().lower() == "clear")
        ):
            await self._persist_session(sess)
        return s.PromptResponse(stop_reason="end_turn")

    async def _maybe_prompt_project_mcp(self, sess: _AcpSession) -> None:
        """Ask once via request_permission before the first prompt if a project mcp.json awaits approval."""
        if sess.project_mcp_prompted or self._conn is None or sess.mcp_session is None:
            return
        if not sess.mcp_session.has_pending_project_approval:
            return
        proj_path = sess.mcp_session.project_config_path
        if proj_path is None or not proj_path.is_file():
            return

        sess.project_mcp_prompted = True
        summary = build_project_approval_summary(proj_path, sess.workspace_root)
        tool_update = s.ToolCallUpdate(
            tool_call_id=f"{sess.session_id}-mcp-project-approval",
            title="Approve project MCP config (.maverick/mcp.json)",
            name="mcp_project_config",
            kind="other",
            status="pending",
            raw_input={
                "config_path": str(proj_path),
                "servers": [srv.name for srv in summary.servers],
            },
            content=[
                s.ContentToolCallContent(
                    content=s.TextContentBlock(type="text", text=summary.format_text())
                )
            ],
        )
        options = [
            s.PermissionOption(
                option_id="approve",
                name="Approve project MCP config",
                kind="allow_always",
            ),
            s.PermissionOption(
                option_id="not_now",
                name="Not now (ask next session)",
                kind="reject_once",
            ),
            s.PermissionOption(
                option_id="decline",
                name="Decline (remember until changed)",
                kind="reject_always",
            ),
        ]
        try:
            resp = await self._conn.request_permission(
                session_id=sess.session_id,
                tool_call=tool_update,
                options=options,
            )
        except Exception as e:  # noqa: BLE001
            logger.warning("ACP project MCP approval request failed: %s", e)
            return

        outcome = resp.outcome
        if isinstance(outcome, s.AllowedOutcome):
            opt_id = outcome.option_id
            if opt_id in {"approve", "allow_always", "allow_once"}:
                try:
                    record_project_approval(
                        proj_path,
                        sess.workspace_root,
                        "approved",
                        expected_fingerprint=summary.fingerprint,
                    )
                except ApprovalFingerprintMismatchError as e:
                    sess.project_mcp_prompted = False
                    await self._send_update(
                        sess.session_id,
                        s.SessionUpdateNotice(
                            severity="warning",
                            title="Project MCP config changed",
                            description=str(e),
                        ),
                    )
                    return
                # Always connect freshly loaded project servers and verify their exact
                # parsed bytes still match the stored approval.
                reloaded = resolve_mcp_config(
                    workspace_root=sess.workspace_root,
                    mcp_config_path=self._mcp_config_path,
                    mcp_enabled=self._mcp_enabled,
                )
                if (
                    approval_state_for_config(reloaded, sess.workspace_root)
                    != "approved"
                ):
                    sess.project_mcp_prompted = False
                    await self._send_update(
                        sess.session_id,
                        s.SessionUpdateNotice(
                            severity="warning",
                            title="Project MCP config changed",
                            description=(
                                "Project MCP config changed while loading; "
                                "project servers were not started."
                            ),
                        ),
                    )
                    return
                await sess.mcp_session.add_entries(reloaded.ready_project_servers)
                old_agent = sess.runner.agent
                saved_history = list(old_agent.message_history)
                new_sandbox = self._make_sandbox(sess.workspace_root)
                new_policy = old_agent.policy
                new_approver = self._make_acp_approver([sess])
                try:
                    new_agent = self._build_agent(
                        old_agent.agent_name,
                        model_spec=old_agent.model_spec,
                        policy=new_policy,
                        approver=new_approver,
                        sandbox=new_sandbox,
                        workspace_root=sess.workspace_root,
                        autonomous=False,
                        context_window=old_agent.context_window,
                        max_context_tokens=old_agent.max_context_tokens,
                        mcp_session=sess.mcp_session,
                        model_override_explicit=True,
                    )
                except (ValueError, RuntimeError) as e:
                    new_sandbox.close()
                    logger.warning(
                        "Failed to rebuild ACP agent after project MCP approval: %s", e
                    )
                    return
                new_agent.message_history = saved_history
                sess.mcp_session.set_policy(new_policy)
                sess.mcp_session.set_approver(new_approver)
                sess.runner.agent = new_agent
                old_agent.close()
            elif opt_id in {"decline", "reject_always"}:
                try:
                    record_project_approval(
                        proj_path,
                        sess.workspace_root,
                        "declined",
                        expected_fingerprint=summary.fingerprint,
                    )
                except ApprovalFingerprintMismatchError:
                    sess.project_mcp_prompted = False
                    return
                sess.mcp_session.decline_pending_project_servers()

    async def _maybe_prompt_project_lsp(self, sess: _AcpSession) -> None:
        """Ask via request_permission before a prompt if project LSP artifacts await approval (M40)."""
        if self._conn is None:
            return
        info = build_project_lsp_approval_info(
            sess.workspace_root,
            is_docker_sandbox=(self._sandbox_type == "docker"),
        )
        if info is None or not info["needs_approval"]:
            return
        fp = str(info["fingerprint"])
        if sess.project_lsp_prompted_fingerprint == fp:
            return

        sess.project_lsp_prompted_fingerprint = fp
        title = (
            "Re-approve changed project LSP server/runtimes"
            if info["status"] == "changed"
            else "Approve project LSP server/runtimes"
        )
        tool_update = s.ToolCallUpdate(
            tool_call_id=f"{sess.session_id}-lsp-project-approval-{fp[:8]}",
            title=title,
            name="lsp_project_approval",
            kind="other",
            status="pending",
            raw_input={
                "workspace_root": str(sess.workspace_root),
                "status": info["status"],
                "artifacts": info["artifacts"],
            },
            content=[
                s.ContentToolCallContent(
                    content=s.TextContentBlock(type="text", text=str(info["summary"]))
                )
            ],
        )
        options = [
            s.PermissionOption(
                option_id="approve",
                name="Approve project LSP",
                kind="allow_always",
            ),
            s.PermissionOption(
                option_id="not_now",
                name="Not now (ask next session)",
                kind="reject_once",
            ),
            s.PermissionOption(
                option_id="decline",
                name="Decline (remember until changed)",
                kind="reject_always",
            ),
        ]
        try:
            resp = await self._conn.request_permission(
                session_id=sess.session_id,
                tool_call=tool_update,
                options=options,
            )
        except Exception as e:  # noqa: BLE001
            logger.warning("ACP project LSP approval request failed: %s", e)
            return

        outcome = resp.outcome
        if isinstance(outcome, s.AllowedOutcome):
            opt_id = outcome.option_id
            if opt_id in {"approve", "allow_always", "allow_once"}:
                try:
                    record_lsp_approval(
                        sess.workspace_root,
                        "approved",
                        expected_fingerprint=fp,
                    )
                except LspApprovalFingerprintMismatchError as e:
                    sess.project_lsp_prompted_fingerprint = ""
                    await self._send_update(
                        sess.session_id,
                        s.SessionUpdateNotice(
                            severity="warning",
                            title="Project LSP binaries changed",
                            description=str(e),
                        ),
                    )
                    return
            elif opt_id in {"decline", "reject_always"}:
                try:
                    record_lsp_approval(
                        sess.workspace_root,
                        "declined",
                        expected_fingerprint=fp,
                    )
                except LspApprovalFingerprintMismatchError:
                    sess.project_lsp_prompted_fingerprint = ""
                    return

    async def prompt(
        self,
        session_id: str,
        prompt: list[Any],
        **kwargs: Any,
    ) -> s.PromptResponse:
        del kwargs
        sess = self._sessions.get(session_id)
        if sess is None:
            raise acp.RequestError.resource_not_found(session_id)
        if sess.commands_task is not None and not sess.commands_task.done():
            await sess.commands_task
        if sess.notice_task is not None and not sess.notice_task.done():
            await sess.notice_task
        prompt_text = _extract_prompt_text(prompt)

        while sess.active_task is not None and not sess.active_task.done():
            # While Mel is working, only /status runs; other slash commands show a short hint.
            if prompt_text.startswith("/"):
                cmd = prompt_text.split(maxsplit=1)[0].lower()
                if cmd == "/status":
                    slash_resp = await self._maybe_handle_slash_command(
                        sess, prompt_text
                    )
                    if slash_resp is not None:
                        return slash_resp
                await self._send_update(
                    sess.session_id,
                    s.AgentMessageChunk(
                        content=s.TextContentBlock(
                            type="text",
                            text=(
                                "Only /status works while Mel is running. "
                                "Send a message to steer, or Stop to cancel."
                            ),
                        )
                    ),
                )
                return s.PromptResponse(stop_reason="end_turn")

            if not prompt_text:
                return s.PromptResponse(stop_reason="end_turn")

            turn_done = sess.turn_done_event
            owner_task = sess.active_task

            steered = sess.runner.steer(prompt_text)
            if steered is not None:
                # Keep this second request open until the running turn finishes so
                # both finish together. Only the turn owner performs cleanup.
                if turn_done is not None:
                    await turn_done.wait()
                else:
                    with suppress(BaseException):
                        await asyncio.shield(owner_task)
                return s.PromptResponse(
                    stop_reason="cancelled" if sess.cancelled else sess.turn_stop_reason
                )

            # Too late to steer (turn is wrapping up): wait for the active turn to
            # finish, then run this message as the next turn unless Stop intervened.
            pending_next = _PendingNextTurn(text=prompt_text)
            sess.pending_next_turns.append(pending_next)
            try:
                if turn_done is not None:
                    await turn_done.wait()
                else:
                    with suppress(BaseException):
                        await asyncio.shield(owner_task)
            finally:
                if pending_next in sess.pending_next_turns:
                    sess.pending_next_turns.remove(pending_next)
            if pending_next.cancelled or sess.cancelled:
                return s.PromptResponse(stop_reason="cancelled")

        slash_resp = await self._maybe_handle_slash_command(sess, prompt_text)
        if slash_resp is not None:
            return slash_resp
        if sess.awaiting_freeform_input is not None:
            pending_req = sess.awaiting_freeform_input
            sess.awaiting_freeform_input = None
            if pending_req.kind == "plan_approval":
                prompt_text = (
                    "Feedback on your rejected plan (stay in plan mode and revise):\n"
                    f"{prompt_text}"
                )
            else:
                prompt_text = (
                    f"Answer to your question ({pending_req.question}):\n{prompt_text}"
                )
        await self._maybe_prompt_project_mcp(sess)
        await self._maybe_prompt_project_lsp(sess)
        sess.cancelled = False
        sess.cancelled_unused_messages.clear()
        turn_done = asyncio.Event()
        sess.turn_done_event = turn_done
        sess.turn_stop_reason = "end_turn"
        task = asyncio.create_task(self._run_prompt_turn(sess, prompt_text))
        sess.active_task = task
        try:
            resp = await task
            sess.turn_stop_reason = resp.stop_reason
            return resp
        except asyncio.CancelledError:
            for stopped_hp in sess.runner.drain_stopped_helper_progress():
                if sess.tracer is not None:
                    sess.tracer.log_event(stopped_hp)
                await self._send_update(
                    sess.session_id,
                    s.AgentMessageChunk(
                        session_update="agent_message_chunk",
                        content=s.TextContentBlock(
                            type="text",
                            text=f"\n[{stopped_hp.helper_name}] {stopped_hp.summary}\n",
                        ),
                    ),
                )
            if sess.cancelled:
                more_unused = sess.runner.drain_undelivered_steers()
                if more_unused and sess.tracer is not None:
                    for s_txt in more_unused:
                        sess.tracer.log_event(
                            SteerReturned(text=s_txt, reason="cancelled")
                        )
                all_unused = [*sess.cancelled_unused_messages, *more_unused]
                sess.cancelled_unused_messages.clear()
                if all_unused:
                    await self._send_unused_messages(
                        sess.session_id, all_unused, reason="Stopped"
                    )
                await self._persist_session(sess)
                sess.turn_stop_reason = "cancelled"
                return s.PromptResponse(stop_reason="cancelled")
            raise
        finally:
            if sess.active_task is task:
                sess.active_task = None
            if sess.turn_done_event is turn_done:
                sess.turn_done_event = None
            sess.pending_args.clear()
            sess.pending_diffs.clear()
            sess.pending_call_ids.clear()
            sess.claimed_perm_ids.clear()
            turn_done.set()

    async def cancel(self, session_id: str, **kwargs: Any) -> None:
        del kwargs
        sess = self._sessions.get(session_id)
        if sess is None:
            return
        sess.cancelled = True
        sess.runner.agent.sandbox.cancel_running()
        unused = sess.runner.drain_undelivered_steers()
        if unused and sess.tracer is not None:
            for s_txt in unused:
                sess.tracer.log_event(SteerReturned(text=s_txt, reason="cancelled"))
        for pending in sess.pending_next_turns:
            if not pending.cancelled:
                pending.cancelled = True
                unused.append(pending.text)
        sess.pending_next_turns.clear()
        if unused:
            sess.cancelled_unused_messages.extend(unused)
        if sess.active_task is not None and not sess.active_task.done():
            sess.active_task.cancel()

    async def close_all(self) -> None:
        for sess in list(self._sessions.values()):
            if sess.commands_task is not None and not sess.commands_task.done():
                sess.commands_task.cancel()
            if sess.notice_task is not None and not sess.notice_task.done():
                sess.notice_task.cancel()
            if sess.active_task is not None and not sess.active_task.done():
                sess.active_task.cancel()
            if sess.mcp_session is not None:
                await sess.mcp_session.aclose()
            await sess.runner.agent.aclose()
        self._sessions.clear()
        self._store.close()


async def run_acp_stdio(
    *,
    default_model: str = DEFAULT_MODEL,
    agent_name: str = "build",
    sandbox_type: Literal["local", "docker"] = "local",
    docker_image: str = DEFAULT_DOCKER_IMAGE,
    context_window: int | None = None,
    max_context_tokens: int | None = None,
    agent_builder: AgentBuilder | None = None,
    startup_notice: str | None = None,
    acp_db_path: Path | None = None,
    mcp_config_path: Path | None = None,
    mcp_enabled: bool = True,
    traces_dir: Path | None = None,
    trace_sessions: bool = True,
    verify_command: str | None = None,
    provenance_check: ProvenanceCheckSetting | None = None,
    max_turn_cost: float | None = None,
    max_session_cost: float | None = None,
    max_turn_tokens: int | None = None,
    max_session_tokens: int | None = None,
    cache_ttl: str | None = None,
    model_override_explicit: bool = False,
) -> None:
    """Run MelAcpAgent over stdio with strict stdout isolation (all logs -> stderr)."""
    logging.basicConfig(stream=sys.stderr, level=logging.WARNING, force=True)
    reader, writer = await acp.stdio_streams()
    orig_stdout = sys.stdout
    sys.stdout = sys.stderr
    agent = MelAcpAgent(
        default_model=default_model,
        agent_name=agent_name,
        sandbox_type=sandbox_type,
        docker_image=docker_image,
        context_window=context_window,
        max_context_tokens=max_context_tokens,
        agent_builder=agent_builder,
        startup_notice=startup_notice,
        acp_db_path=acp_db_path,
        mcp_config_path=mcp_config_path,
        mcp_enabled=mcp_enabled,
        traces_dir=traces_dir,
        trace_sessions=trace_sessions,
        verify_command=verify_command,
        provenance_check=provenance_check,
        max_turn_cost=max_turn_cost,
        max_session_cost=max_session_cost,
        max_turn_tokens=max_turn_tokens,
        max_session_tokens=max_session_tokens,
        cache_ttl=cache_ttl,
        model_override_explicit=model_override_explicit,
    )
    try:
        await acp.run_agent(
            cast(acp.Agent, agent), input_stream=writer, output_stream=reader
        )
    finally:
        await agent.close_all()
        sys.stdout = orig_stdout
