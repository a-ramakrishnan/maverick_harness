import asyncio
import json
import logging
import uuid
from collections.abc import Awaitable, Callable, Sequence
from contextlib import aclosing, suppress
from pathlib import Path
from typing import Any

from pydantic_ai.toolsets import AbstractToolset

from maverick_harness.agent.factory import (
    DEFAULT_MODEL,
    ProviderHealthTracker,
    build_model_pool,
)
from maverick_harness.agent.loop import CodingAgent
from maverick_harness.agent.prompts import build_system_prompt
from maverick_harness.agent.routing import (
    MODEL_ROLES,
    CapabilityRequirement,
    load_models_config,
    resolve_role_model,
)
from maverick_harness.agents.catalog import (
    AgentSpec,
    format_subagent_catalog,
    get_agent_spec,
)
from maverick_harness.agents.workers import load_worker_catalog
from maverick_harness.context.compaction import (
    HistorySummarizer,
    redact_secrets,
    redact_structure,
)
from maverick_harness.context.output_store import OutputStore
from maverick_harness.harness.budget import BudgetTracker
from maverick_harness.harness.cache import CacheTtl
from maverick_harness.harness.events import (
    AssistantReply,
    BudgetWarning,
    ContextCompacted,
    HelperProgress,
    ModelRequestStats,
    ModelSwitch,
    PermissionDecision,
    RepeatedCall,
    RunError,
    ToolCallFinished,
    ToolCallStarted,
)
from maverick_harness.harness.interaction import ACTIVE_HUMAN_INPUT_BRIDGE
from maverick_harness.harness.keep_awake import (
    ACTIVE_KEEP_AWAKE_LEASE,
    get_keep_awake_manager,
)
from maverick_harness.harness.runner import HarnessRunner
from maverick_harness.mcp.session import McpSession
from maverick_harness.mcp.toolsets import filter_toolsets_by_names
from maverick_harness.permissions.gate import ACTIVE_TOOL_CALL_ID, Approver
from maverick_harness.permissions.policy import (
    PermissionMode,
    PermissionPolicy,
    build_policy,
    tighten_permission_mode,
)
from maverick_harness.sandbox.base import NoWorkspaceSandbox, SandboxBackend

logger = logging.getLogger(__name__)

MAX_DELEGATE_OUTPUT_CHARS = 6_000
_MAX_HELPER_SUMMARY_CHARS = 140
_MAX_STOPPED_HELPER_ITEMS = 12


def _short_single_line(text: str, limit: int = 80) -> str:
    line = " ".join(str(text).splitlines()).strip()
    redacted = redact_secrets(line)
    if len(redacted) <= limit:
        return redacted
    return redacted[: max(1, limit - 1)].rstrip() + "…"


def summarize_helper_tool_call(tool_name: str, raw_args: str) -> str:
    """Build a short, redacted, content-free progress line for a helper tool call (F133)."""
    parsed: dict[str, Any] = {}
    if raw_args:
        try:
            obj = json.loads(raw_args)
            if isinstance(obj, dict):
                red = redact_structure(obj)
                if isinstance(red, dict):
                    parsed = red
        except (ValueError, TypeError):
            parsed = {}

    def _str_arg(*keys: str) -> str:
        for k in keys:
            val = parsed.get(k)
            if isinstance(val, str) and val.strip():
                return _short_single_line(val, 72)
        return ""

    if tool_name == "read_file":
        path = _str_arg("path", "file_path") or "file"
        start = parsed.get("start_line")
        end = parsed.get("end_line")
        rng = ""
        if isinstance(start, int) and isinstance(end, int):
            rng = f" (L{start}-L{end})"
        elif isinstance(start, int):
            rng = f" (from L{start})"
        summary = f"Read {path}{rng}"
    elif tool_name == "glob_files":
        pat = _str_arg("pattern", "glob") or "*"
        path = _str_arg("path", "directory")
        summary = f"Find files {pat}" + (f" in {path}" if path else "")
    elif tool_name == "grep_search":
        pat = _str_arg("pattern", "query") or ""
        path = _str_arg("path", "directory")
        summary = f"Search '{pat}'" if pat else "Search"
        if path:
            summary += f" in {path}"
    elif tool_name == "lsp":
        action = _str_arg("action") or "lookup"
        path = _str_arg("path", "file_path")
        line = parsed.get("line")
        loc = f" {path}" if path else ""
        if path and isinstance(line, int):
            loc += f":{line}"
        summary = f"LSP {action}{loc}"
    elif tool_name == "run_bash":
        cmd = _str_arg("command")
        summary = f"Run: {cmd}" if cmd else "Run shell command"
    elif tool_name == "web_search":
        q = _str_arg("query")
        summary = f"Web search: {q}" if q else "Web search"
    elif tool_name == "web_fetch":
        url = _str_arg("url")
        summary = f"Fetch {url}" if url else "Fetch URL"
    elif tool_name == "write_file":
        path = _str_arg("path", "file_path") or "file"
        summary = f"Write {path}"
    elif tool_name == "edit_file":
        path = _str_arg("path", "file_path") or "file"
        summary = f"Edit {path}"
    elif tool_name == "sleep":
        secs = parsed.get("seconds")
        summary = f"Wait {secs}s" if secs is not None else "Wait"
    else:
        target = _str_arg("path", "file_path", "query", "pattern", "name", "url")
        summary = f"{tool_name}: {target}" if target else tool_name

    return _short_single_line(summary, _MAX_HELPER_SUMMARY_CHARS)


def _format_stopped_helper_summary(
    helper_name: str, step_count: int, notes: list[str]
) -> str:
    if not notes:
        return f"Helper '{helper_name}' stopped before running any tools."
    shown = notes[:_MAX_STOPPED_HELPER_ITEMS]
    extra = len(notes) - len(shown)
    suffix = f" (+{extra} more)" if extra > 0 else ""
    body = ", ".join(shown)
    return redact_secrets(
        f"Helper '{helper_name}' stopped after {step_count} step(s). Checked: {body}{suffix}"
    )


def _clone_policy_with_mode(
    policy: PermissionPolicy, mode: PermissionMode
) -> PermissionPolicy:
    """Return a policy tightened to ``mode`` preserving evaluators, risk, and provenance."""
    if policy.mode == mode:
        return policy
    return PermissionPolicy(
        mode=mode,
        container_mode=policy.container_mode,
        sandbox_type=policy.sandbox_type,
        workspace_root=policy.workspace_root,
        risk_registry=policy.risk_registry.clone(),
        evaluators=list(policy.evaluators),
        warnings=list(policy.warnings),
        provenance_check=policy.provenance_check,
        provenance_tracker=policy.provenance_tracker,
        project_command_store=policy.project_command_store,
        allow_project_commands=policy.allow_project_commands,
        auto_allow_read_only_commands=policy.auto_allow_read_only_commands,
        plan_mode=policy.plan_mode,
        pre_plan_mode=policy.pre_plan_mode,
    )


def make_delegate_tool(
    *,
    default_model: str | Callable[[], str] = DEFAULT_MODEL,
    catalog: dict[str, AgentSpec] | None = None,
    sandbox: SandboxBackend | None = None,
    workspace_root: Path | None = None,
    no_workspace: bool = False,
    container_mode: bool = False,
    allow_mutating_subagents: bool = False,
    context_window: int | Callable[[], int | None] | None = None,
    max_context_tokens: int | Callable[[], int | None] | None = None,
    compaction_target_tokens: int | Callable[[], int | None] | None = None,
    summarizer: HistorySummarizer | None = None,
    get_summarizer: Callable[[], HistorySummarizer | None] | None = None,
    trace_summaries: bool | Callable[[], bool] = False,
    mcp_session: McpSession | None = None,
    toolsets: Sequence[AbstractToolset[Any]] | None = None,
    read_only_toolsets: Sequence[AbstractToolset[Any]] | None = None,
    parent_policy: PermissionPolicy | Callable[[], PermissionPolicy] | None = None,
    parent_output_store: OutputStore | Callable[[], OutputStore | None] | None = None,
    parent_budget_tracker: (
        BudgetTracker | Callable[[], BudgetTracker | None] | None
    ) = None,
    parent_provider_health: (
        ProviderHealthTracker | Callable[[], ProviderHealthTracker | None] | None
    ) = None,
    cache_ttl: CacheTtl | str | Callable[[], CacheTtl] | None = None,
    on_usage: Callable[[int, int, int, int], None] | None = None,
    on_compaction: Callable[[ContextCompacted], None] | None = None,
    on_decision: Callable[[PermissionDecision], None] | None = None,
    on_repeated_call: Callable[[RepeatedCall], None] | None = None,
    on_budget_warning: Callable[[BudgetWarning], None] | None = None,
    on_model_request_stats: Callable[[ModelRequestStats], None] | None = None,
    on_model_switch: Callable[[ModelSwitch], None] | None = None,
    on_routing_warning: Callable[[str], None] | None = None,
    on_helper_progress: Callable[[HelperProgress], None] | None = None,
) -> Callable[[str, str], Awaitable[str]]:
    """Create an async `delegate_task(agent_name, task)` tool bound to a catalog & runtime config."""
    seen_routing_warnings: set[str] = set()

    def _resolve_opt_int(val: int | Callable[[], int | None] | None) -> int | None:
        return val() if callable(val) else val

    async def delegate_task(agent_name: str, task: str) -> str:
        """Delegate a focused subtask to a specialized subagent in an isolated context window.

        Use `explore` for broad codebase searches, `plan` for architecture/implementation plans,
        and `reviewer` for reviewing code changes.

        Args:
            agent_name: Name of the subagent from the Available subagents catalog.
            task: Clear, self-contained task description and what to return.
        """
        effective_root = (
            None
            if no_workspace
            else (
                workspace_root
                if workspace_root is not None
                else getattr(sandbox, "workspace_root", None)
            )
        )
        active_catalog = (
            catalog
            if catalog is not None
            else load_worker_catalog(effective_root).workers
        )
        try:
            spec = get_agent_spec(agent_name, catalog=active_catalog)
        except ValueError as e:
            return f"Error: {e}"

        if spec.can_delegate:
            return (
                f"Error: cannot delegate to '{agent_name}' "
                "(subagent recursion is disabled)."
            )

        resolved_parent_policy = (
            parent_policy() if callable(parent_policy) else parent_policy
        )
        if (
            resolved_parent_policy is not None
            and resolved_parent_policy.plan_mode
            and not spec.read_only
        ):
            return (
                f"Error: cannot delegate to mutating agent '{agent_name}' "
                "while in plan mode. Only read-only subagents can run while planning."
            )

        if not spec.read_only and not allow_mutating_subagents:
            return (
                f"Error: cannot delegate to mutating agent '{agent_name}' "
                "without explicit allow_mutating_subagents=True."
            )

        resolved_default = default_model() if callable(default_model) else default_model
        base_prompt = build_system_prompt(
            workspace=effective_root,
            read_only=spec.read_only,
            autonomous=True,
            no_workspace=no_workspace,
        )
        sub_prompt = f"{base_prompt}\nRole instructions ({spec.name}):\n{spec.role_instructions}\n"

        if resolved_parent_policy is not None:
            if spec.read_only:
                sub_mode: PermissionMode = (
                    "full_access"
                    if resolved_parent_policy.mode == "full_access"
                    else "supervised"
                )
                sub_mode, mode_warn = tighten_permission_mode(
                    sub_mode, spec.permission_mode, worker_name=spec.name
                )
                if mode_warn:
                    logger.warning(mode_warn)
                sub_policy = PermissionPolicy(
                    mode=sub_mode,
                    container_mode=container_mode,
                    sandbox_type=resolved_parent_policy.sandbox_type,
                    workspace_root=effective_root,
                    risk_registry=resolved_parent_policy.risk_registry.clone(),
                    evaluators=list(resolved_parent_policy.evaluators),
                    warnings=list(resolved_parent_policy.warnings),
                    provenance_check=resolved_parent_policy.provenance_check,
                    provenance_tracker=resolved_parent_policy.provenance_tracker,
                    project_command_store=(
                        resolved_parent_policy.project_command_store
                        if not spec.read_only
                        else None
                    ),
                    allow_project_commands=(
                        resolved_parent_policy.allow_project_commands
                        and not spec.read_only
                    ),
                    auto_allow_read_only_commands=(
                        resolved_parent_policy.auto_allow_read_only_commands
                        and not spec.read_only
                    ),
                    plan_mode=resolved_parent_policy.plan_mode,
                )
            else:
                base_sub_mode: PermissionMode = (
                    "full_access" if allow_mutating_subagents else "supervised"
                )
                sub_mode, mode_warn = tighten_permission_mode(
                    base_sub_mode, spec.permission_mode, worker_name=spec.name
                )
                if mode_warn:
                    logger.warning(mode_warn)
                sub_policy = PermissionPolicy(
                    mode=sub_mode,
                    container_mode=container_mode,
                    sandbox_type=resolved_parent_policy.sandbox_type,
                    workspace_root=effective_root,
                    risk_registry=resolved_parent_policy.risk_registry.clone(),
                    evaluators=list(resolved_parent_policy.evaluators),
                    warnings=list(resolved_parent_policy.warnings),
                    provenance_check=resolved_parent_policy.provenance_check,
                    provenance_tracker=resolved_parent_policy.provenance_tracker,
                    project_command_store=(
                        resolved_parent_policy.project_command_store
                        if not spec.read_only
                        else None
                    ),
                    allow_project_commands=(
                        resolved_parent_policy.allow_project_commands
                        and not spec.read_only
                    ),
                    auto_allow_read_only_commands=(
                        resolved_parent_policy.auto_allow_read_only_commands
                        and not spec.read_only
                    ),
                )
        else:
            sub_policy = build_policy(
                auto_approve=not spec.read_only and allow_mutating_subagents,
                container_mode=container_mode,
                sandbox_type=(
                    "docker" if getattr(sandbox, "name", "") == "docker" else "local"
                ),
                workspace_root=effective_root,
            )
            sub_mode, mode_warn = tighten_permission_mode(
                sub_policy.mode, spec.permission_mode, worker_name=spec.name
            )
            if mode_warn:
                logger.warning(mode_warn)
            sub_policy = _clone_policy_with_mode(sub_policy, sub_mode)
        if no_workspace:
            sub_toolsets: Sequence[AbstractToolset[Any]] | None = None
        elif mcp_session is not None:
            sub_toolsets = mcp_session.toolsets_for(read_only=spec.read_only)
        elif spec.read_only:
            sub_toolsets = read_only_toolsets
        else:
            sub_toolsets = toolsets
        sub_toolsets = filter_toolsets_by_names(sub_toolsets, spec.tools) or None
        resolved_parent_store = (
            parent_output_store()
            if callable(parent_output_store)
            else parent_output_store
        )
        sub_run_id = f"{spec.name}-{uuid.uuid4().hex[:8]}"
        sub_output_store = (
            resolved_parent_store.make_subagent_store(sub_run_id)
            if resolved_parent_store is not None
            else OutputStore()
        )
        resolved_cache_ttl = cache_ttl() if callable(cache_ttl) else cache_ttl
        resolved_parent_health = (
            parent_provider_health()
            if callable(parent_provider_health)
            else parent_provider_health
        )
        worker_models: tuple[str, ...] = (
            spec.model_candidates
            if spec.model_candidates
            else ((spec.model_override,) if spec.model_override else ())
        )
        models_cfg = load_models_config(effective_root)
        for cfg_warn in models_cfg.warnings:
            if cfg_warn not in seen_routing_warnings:
                seen_routing_warnings.add(cfg_warn)
                logger.warning(cfg_warn)
                if on_routing_warning is not None:
                    on_routing_warning(cfg_warn)
        sub_model_spec = resolved_default
        if worker_models or models_cfg.candidates_for_role(spec.name):
            sub_pool = build_model_pool(
                health=resolved_parent_health,
                probe_timeout=0.35,
            )
            role_res = resolve_role_model(
                spec.name,
                pool=sub_pool,
                main_model=resolved_default,
                config=models_cfg,
                worker_models=worker_models,
                req=CapabilityRequirement(requires_tools=True),
            )
            sub_model_spec = role_res.model_spec or resolved_default
            for skip in role_res.skipped:
                warn_msg = f"Role '{spec.name}' {skip.format()}"
                if warn_msg not in seen_routing_warnings:
                    seen_routing_warnings.add(warn_msg)
                    logger.warning(warn_msg)
                    if on_routing_warning is not None:
                        on_routing_warning(warn_msg)
        subagent = CodingAgent(
            model_spec=sub_model_spec,
            read_only=spec.read_only,
            max_steps=spec.max_steps,
            policy=sub_policy,
            approver=None,
            sandbox=NoWorkspaceSandbox() if no_workspace else sandbox,
            workspace_root=effective_root,
            no_workspace=no_workspace,
            autonomous=True,
            include_todo=False,
            include_ask_user=True,
            include_plan_mode=False,
            include_lsp=not no_workspace,
            toolsets=sub_toolsets,
            system_prompt=sub_prompt,
            agent_name=spec.name,
            context_window=_resolve_opt_int(context_window),
            max_context_tokens=_resolve_opt_int(max_context_tokens),
            compaction_target_tokens=_resolve_opt_int(compaction_target_tokens),
            summarizer=(get_summarizer() if get_summarizer is not None else summarizer),
            trace_summaries=(
                trace_summaries() if callable(trace_summaries) else trace_summaries
            ),
            output_store=sub_output_store,
            cache_ttl=resolved_cache_ttl,
            allowed_tools=spec.tools,
        )
        resolved_parent_budget = (
            parent_budget_tracker()
            if callable(parent_budget_tracker)
            else parent_budget_tracker
        )
        sub_runner = HarnessRunner(
            subagent,
            is_subagent=True,
            budget_tracker=resolved_parent_budget,
            provider_health=resolved_parent_health,
        )
        parent_bridge = ACTIVE_HUMAN_INPUT_BRIDGE.get()
        parent_call_id = ACTIVE_TOOL_CALL_ID.get()
        ka_mgr = get_keep_awake_manager()
        # F184: give each helper its own keep-awake lease and pause the parent's lease
        # while waiting on helpers, so one helper waiting for approval does not let the
        # Mac sleep while a sibling helper is still working.
        helper_lease = ka_mgr.acquire(f"helper:{spec.name}")
        parent_lease = ACTIVE_KEEP_AWAKE_LEASE.get()
        if parent_lease is not None:
            ka_mgr.pause(parent_lease)
        helper_ka_token = ACTIVE_KEEP_AWAKE_LEASE.set(helper_lease)
        in_tok = out_tok = cache_tok = reqs = 0
        reply_text: str | None = None
        error_msg: str | None = None
        error_kind: str = ""
        helper_steps = 0
        checked_notes: list[str] = []
        step_info_by_call_id: dict[str, tuple[int, str]] = {}
        try:
            async with aclosing(sub_runner.run_turn(task)) as sub_events:
                async for event in sub_events:
                    if isinstance(event, ContextCompacted):
                        if on_compaction is not None:
                            on_compaction(event)
                    elif isinstance(event, PermissionDecision):
                        if on_decision is not None:
                            on_decision(event)
                    elif isinstance(event, RepeatedCall):
                        if on_repeated_call is not None:
                            on_repeated_call(event)
                    elif isinstance(event, BudgetWarning):
                        if on_budget_warning is not None:
                            on_budget_warning(event)
                    elif isinstance(event, ModelRequestStats):
                        if on_model_request_stats is not None:
                            on_model_request_stats(event)
                    elif isinstance(event, ModelSwitch):
                        if on_model_switch is not None:
                            on_model_switch(event)
                    elif isinstance(event, ToolCallStarted):
                        helper_steps += 1
                        summary = summarize_helper_tool_call(
                            event.tool_name, event.args
                        )
                        if event.tool_call_id:
                            step_info_by_call_id[event.tool_call_id] = (
                                helper_steps,
                                summary,
                            )
                        if summary not in checked_notes and len(checked_notes) < 50:
                            checked_notes.append(summary)
                        prog_ev = HelperProgress(
                            helper_name=spec.name,
                            tool_name=event.tool_name,
                            summary=summary,
                            status="running",
                            step=helper_steps,
                            parent_tool_call_id=parent_call_id,
                        )
                        if parent_bridge is not None:
                            parent_bridge.emit(prog_ev)
                        if on_helper_progress is not None:
                            on_helper_progress(prog_ev)
                    elif isinstance(event, ToolCallFinished):
                        in_tok = max(in_tok, event.input_tokens)
                        out_tok = max(out_tok, event.output_tokens)
                        cache_tok = max(cache_tok, event.cache_read_tokens)
                        reqs = max(reqs, event.requests)
                        # F185: match finished call by tool_call_id, not last step started.
                        step_entry = (
                            step_info_by_call_id.pop(event.tool_call_id, None)
                            if event.tool_call_id
                            else None
                        )
                        if event.is_error:
                            if step_entry is not None:
                                err_step, err_summary = step_entry
                            else:
                                err_step = helper_steps
                                err_summary = summarize_helper_tool_call(
                                    event.tool_name, "{}"
                                )
                            err_ev = HelperProgress(
                                helper_name=spec.name,
                                tool_name=event.tool_name,
                                summary=f"{err_summary} (failed)",
                                status="error",
                                step=err_step,
                                parent_tool_call_id=parent_call_id,
                            )
                            if parent_bridge is not None:
                                parent_bridge.emit(err_ev)
                            if on_helper_progress is not None:
                                on_helper_progress(err_ev)
                    elif isinstance(event, AssistantReply):
                        in_tok = max(in_tok, event.input_tokens)
                        out_tok = max(out_tok, event.output_tokens)
                        cache_tok = max(cache_tok, event.cache_read_tokens)
                        reqs = max(reqs, event.requests)
                        reply_text = event.text
                    elif isinstance(event, RunError):
                        in_tok = max(in_tok, event.input_tokens)
                        out_tok = max(out_tok, event.output_tokens)
                        cache_tok = max(cache_tok, event.cache_read_tokens)
                        reqs = max(reqs, event.requests)
                        error_msg = event.message
                        error_kind = event.kind
        except asyncio.CancelledError:
            stopped_ev = HelperProgress(
                helper_name=spec.name,
                summary=_format_stopped_helper_summary(
                    spec.name, helper_steps, checked_notes
                ),
                status="stopped",
                step=helper_steps,
                parent_tool_call_id=parent_call_id,
            )
            if parent_bridge is not None:
                parent_bridge.record_stopped_helper(stopped_ev)
            if on_helper_progress is not None:
                on_helper_progress(stopped_ev)
            raise
        except Exception as e:  # noqa: BLE001
            return f"Error: subagent '{agent_name}' failed: {e}"
        finally:
            if parent_lease is not None:
                ka_mgr.resume(parent_lease)
            ka_mgr.release(helper_lease)
            with suppress(ValueError):
                ACTIVE_KEEP_AWAKE_LEASE.reset(helper_ka_token)
            subagent.last_usage = (in_tok, out_tok, cache_tok, reqs)
            if on_usage is not None:
                on_usage(in_tok, out_tok, cache_tok, reqs)
            subagent.output_store.clear()
            if sandbox is None:
                await subagent.aclose()

        if error_kind == "doom_loop":
            header = f"[Subagent '{agent_name}' stopped by doom loop: {error_msg}]"
            if reply_text:
                combined = f"{header}\n\n{reply_text}"
                if len(combined) > MAX_DELEGATE_OUTPUT_CHARS:
                    return (
                        combined[:MAX_DELEGATE_OUTPUT_CHARS]
                        + "\n... [subagent output truncated]"
                    )
                return combined
            return f"Error: subagent '{agent_name}' failed: {error_msg}"

        if error_msg is not None and reply_text is None:
            return f"Error: subagent '{agent_name}' failed: {error_msg}"

        output = reply_text or ""
        if len(output) > MAX_DELEGATE_OUTPUT_CHARS:
            return (
                output[:MAX_DELEGATE_OUTPUT_CHARS] + "\n... [subagent output truncated]"
            )
        return output

    return delegate_task


def build_agent_from_spec(
    agent_name: str = "build",
    *,
    model_spec: str = DEFAULT_MODEL,
    read_only_override: bool = False,
    max_steps_override: int | None = None,
    policy: PermissionPolicy | None = None,
    approver: Approver | None = None,
    sandbox: SandboxBackend | None = None,
    workspace_root: Path | None = None,
    no_workspace: bool = False,
    autonomous: bool = False,
    catalog: dict[str, AgentSpec] | None = None,
    context_window: int | None = None,
    max_context_tokens: int | None = None,
    compaction_target_tokens: int | None = None,
    summarizer: HistorySummarizer | None = None,
    trace_summaries: bool = False,
    toolsets: Sequence[AbstractToolset[Any]] | None = None,
    mcp_session: McpSession | None = None,
    output_store: OutputStore | None = None,
    cache_ttl: CacheTtl | str | None = None,
    system_prompt_override: str | None = None,
    model_override_explicit: bool = False,
) -> CodingAgent:
    """Build a CodingAgent configured from an AgentSpec (with delegate_task if allowed)."""
    effective_root = (
        None
        if no_workspace
        else (
            workspace_root
            if workspace_root is not None
            else getattr(sandbox, "workspace_root", None)
        )
    )
    resolved_catalog = (
        catalog if catalog is not None else load_worker_catalog(effective_root).workers
    )
    spec = get_agent_spec(agent_name, catalog=resolved_catalog)
    effective_read_only = read_only_override or spec.read_only
    effective_max_steps = (
        max_steps_override if max_steps_override is not None else spec.max_steps
    )
    worker_warnings: list[str] = []
    routing_warnings: list[str] = []
    if model_override_explicit:
        effective_model = model_spec
    else:
        worker_models = (
            spec.model_candidates
            if spec.model_candidates
            else ((spec.model_override,) if spec.model_override else ())
        )
        role_key = "main" if spec.name == "build" else spec.name
        models_cfg = load_models_config(effective_root)
        for cfg_warn in models_cfg.warnings:
            if cfg_warn not in routing_warnings:
                logger.warning(cfg_warn)
                routing_warnings.append(cfg_warn)
        has_role_cfg = role_key in MODEL_ROLES and bool(
            models_cfg.candidates_for_role(role_key)
        )
        if worker_models or has_role_cfg:
            pool = build_model_pool(probe_timeout=0.35)
            role_res = resolve_role_model(
                role_key,
                pool=pool,
                main_model=model_spec,
                config=models_cfg,
                worker_models=worker_models,
                req=CapabilityRequirement(requires_tools=True),
            )
            effective_model = role_res.model_spec or model_spec
            for skip in role_res.skipped:
                warn_msg = f"Role '{role_key}' {skip.format()}"
                if warn_msg not in routing_warnings:
                    logger.warning(warn_msg)
                    routing_warnings.append(warn_msg)
        else:
            effective_model = model_spec
    effective_policy = policy or build_policy(
        auto_approve=False,
        sandbox_type=(
            "docker" if getattr(sandbox, "name", "") == "docker" else "local"
        ),
        workspace_root=effective_root,
        load_project_file=not no_workspace,
        allow_project_commands=not no_workspace,
    )
    effective_mode, mode_warn = tighten_permission_mode(
        effective_policy.mode, spec.permission_mode, worker_name=spec.name
    )
    if mode_warn is not None:
        logger.warning(mode_warn)
        worker_warnings.append(mode_warn)
    effective_policy = _clone_policy_with_mode(effective_policy, effective_mode)

    from maverick_harness.lsp.trust import has_any_discoverable_lsp_server

    lsp_allowed = not spec.tools or "lsp" in spec.tools
    has_lsp_for_spec = (
        not no_workspace
        and lsp_allowed
        and isinstance(effective_root, Path)
        and has_any_discoverable_lsp_server(
            effective_root,
            is_docker_sandbox=getattr(sandbox, "name", "") == "docker",
        )
    )
    base_prompt = build_system_prompt(
        workspace=effective_root,
        read_only=effective_read_only,
        autonomous=autonomous,
        has_lsp=has_lsp_for_spec,
        no_workspace=no_workspace,
    )
    prompt_parts = [
        base_prompt,
        f"Role instructions ({spec.name}):\n{spec.role_instructions}",
    ]

    sub_usage = [0, 0, 0, 0]
    sub_compactions: list[ContextCompacted] = []
    sub_decisions: list[PermissionDecision] = []
    sub_repeated_calls: list[RepeatedCall] = []
    sub_budget_warnings: list[BudgetWarning] = []
    sub_model_request_stats: list[ModelRequestStats] = []
    sub_model_switches: list[ModelSwitch] = []
    parent_ref: list[CodingAgent] = []

    def _record_sub_usage(in_tok: int, out_tok: int, cache_tok: int, reqs: int) -> None:
        sub_usage[0] += in_tok
        sub_usage[1] += out_tok
        sub_usage[2] += cache_tok
        sub_usage[3] += reqs

    def _record_sub_compaction(ev: ContextCompacted) -> None:
        sub_compactions.append(ev)

    def _record_sub_decision(ev: PermissionDecision) -> None:
        sub_decisions.append(ev)

    def _record_sub_repeated_call(ev: RepeatedCall) -> None:
        sub_repeated_calls.append(ev)

    def _record_sub_budget_warning(ev: BudgetWarning) -> None:
        sub_budget_warnings.append(ev)

    def _record_sub_model_request_stats(ev: ModelRequestStats) -> None:
        sub_model_request_stats.append(ev)

    def _record_sub_model_switch(ev: ModelSwitch) -> None:
        sub_model_switches.append(ev)

    def _record_routing_warning(msg: str) -> None:
        if msg not in routing_warnings:
            routing_warnings.append(msg)

    def _current_parent_model() -> str:
        return parent_ref[0].model_spec if parent_ref else effective_model

    def _current_context_window() -> int | None:
        return parent_ref[0].context_window if parent_ref else context_window

    def _current_max_context_tokens() -> int | None:
        return parent_ref[0].max_context_tokens if parent_ref else max_context_tokens

    def _current_compaction_target() -> int | None:
        return (
            parent_ref[0].compaction_target_tokens
            if parent_ref
            else compaction_target_tokens
        )

    def _current_summarizer() -> HistorySummarizer | None:
        return parent_ref[0].summarizer if parent_ref else summarizer

    def _current_trace_summaries() -> bool:
        return parent_ref[0].trace_summaries if parent_ref else trace_summaries

    unfiltered_toolsets: list[AbstractToolset[Any]] = (
        []
        if no_workspace
        else (
            list(toolsets)
            if toolsets is not None
            else (
                mcp_session.toolsets_for(read_only=effective_read_only)
                if mcp_session is not None
                else []
            )
        )
    )
    effective_toolsets: list[AbstractToolset[Any]] = filter_toolsets_by_names(
        unfiltered_toolsets, spec.tools
    )

    extra_tools: list[Callable[..., Any]] = []
    delegate_allowed_by_tools = spec.tools is None or "delegate_task" in spec.tools
    if spec.can_delegate and not effective_read_only and delegate_allowed_by_tools:
        sub_catalog = format_subagent_catalog(
            catalog=resolved_catalog, exclude={spec.name}
        )
        if sub_catalog:
            prompt_parts.append(sub_catalog)
        extra_tools.append(
            make_delegate_tool(
                default_model=_current_parent_model,
                catalog=resolved_catalog,
                sandbox=None if no_workspace else sandbox,
                workspace_root=effective_root,
                no_workspace=no_workspace,
                container_mode=effective_policy.container_mode,
                context_window=_current_context_window,
                max_context_tokens=_current_max_context_tokens,
                compaction_target_tokens=_current_compaction_target,
                get_summarizer=_current_summarizer,
                trace_summaries=_current_trace_summaries,
                mcp_session=None if no_workspace else mcp_session,
                toolsets=None if no_workspace else (unfiltered_toolsets or None),
                parent_policy=(
                    lambda: parent_ref[0].policy if parent_ref else effective_policy
                ),
                parent_output_store=(
                    lambda: parent_ref[0].output_store if parent_ref else output_store
                ),
                parent_budget_tracker=(
                    lambda: parent_ref[0].budget_tracker if parent_ref else None
                ),
                parent_provider_health=(
                    lambda: parent_ref[0].provider_health if parent_ref else None
                ),
                cache_ttl=lambda: parent_ref[0].cache_ttl if parent_ref else "5m",
                on_usage=_record_sub_usage,
                on_compaction=_record_sub_compaction,
                on_decision=_record_sub_decision,
                on_repeated_call=_record_sub_repeated_call,
                on_budget_warning=_record_sub_budget_warning,
                on_model_request_stats=_record_sub_model_request_stats,
                on_model_switch=_record_sub_model_switch,
                on_routing_warning=_record_routing_warning,
            )
        )

    agent = CodingAgent(
        model_spec=effective_model,
        read_only=effective_read_only,
        max_steps=effective_max_steps,
        policy=effective_policy,
        approver=approver,
        sandbox=NoWorkspaceSandbox() if no_workspace else sandbox,
        workspace_root=effective_root,
        no_workspace=no_workspace,
        autonomous=autonomous,
        include_ask_user=True,
        include_plan_mode=not effective_read_only,
        include_lsp=not no_workspace,
        extra_tools=extra_tools,
        toolsets=effective_toolsets or None,
        system_prompt=(
            system_prompt_override
            if system_prompt_override is not None
            else "\n\n".join(prompt_parts) + "\n"
        ),
        agent_name=spec.name,
        context_window=context_window,
        max_context_tokens=max_context_tokens,
        compaction_target_tokens=compaction_target_tokens,
        summarizer=summarizer,
        trace_summaries=trace_summaries,
        output_store=output_store,
        cache_ttl=cache_ttl,
        allowed_tools=spec.tools,
    )
    parent_ref.append(agent)
    agent.worker_warnings = worker_warnings
    agent.routing_warnings = routing_warnings
    agent.subagent_usage = sub_usage
    agent.subagent_compactions = sub_compactions
    agent.subagent_decisions = sub_decisions
    agent.subagent_repeated_calls = sub_repeated_calls
    agent.subagent_budget_warnings = sub_budget_warnings
    agent.subagent_model_request_stats = sub_model_request_stats
    agent.subagent_model_switches = sub_model_switches
    return agent
