from __future__ import annotations

import uuid
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pydantic_ai import Agent, UsageLimitExceeded, UsageLimits
from pydantic_ai.capabilities import ProcessHistory
from pydantic_ai.messages import ModelMessage
from pydantic_ai.toolsets import AbstractToolset
from pydantic_ai.usage import RunUsage

from maverick_harness.agent.factory import (
    DEFAULT_MODEL,
    create_model,
    parse_model_spec,
)
from maverick_harness.agent.prompts import build_system_prompt
from maverick_harness.agent.pydantic_adapter import (
    from_pydantic_messages,
    to_pydantic_messages,
)
from maverick_harness.context.compaction import (
    DEFAULT_COMPACTION_RATIO,
    DEFAULT_COMPACTION_TARGET_RATIO,
    DEFAULT_EXPLICIT_TARGET_RATIO,
    CompactionReport,
    HistorySummarizer,
    TokenCounter,
    context_window_for_model,
    estimate_tokens,
    get_token_counter,
    maybe_compact_with_report,
    measure_overhead_tokens,
    parse_git_status_porcelain,
)
from maverick_harness.context.output_store import OutputStore
from maverick_harness.context.portable import sanitize_history_for_model_switch
from maverick_harness.harness.cache import (
    CacheTtl,
    compute_prefix_fingerprint,
    normalize_cache_ttl,
)
from maverick_harness.harness.events import ProvenanceRecorded
from maverick_harness.mcp.toolsets import (
    extract_toolset_schemas,
    filter_toolsets_by_names,
)
from maverick_harness.permissions.gate import Approver, wrap_tool_with_permission
from maverick_harness.permissions.policy import PermissionPolicy, build_policy
from maverick_harness.permissions.provenance import ProvenanceRecord, ProvenanceTracker
from maverick_harness.sandbox.base import NoWorkspaceSandbox, SandboxBackend
from maverick_harness.sandbox.local import LocalSandbox
from maverick_harness.tools.registry import get_tools
from maverick_harness.tools.web import ACTIVE_WEB_TURN_STATE, WebTurnState

if TYPE_CHECKING:
    from maverick_harness.lsp.manager import LspManager


class CodingAgent:
    """Core ReAct loop wrapping a Pydantic AI Agent with coding tools & history."""

    def __init__(
        self,
        model_spec: str = DEFAULT_MODEL,
        *,
        read_only: bool = False,
        max_steps: int = 25,
        policy: PermissionPolicy | None = None,
        approver: Approver | None = None,
        sandbox: SandboxBackend | None = None,
        workspace_root: Path | None = None,
        no_workspace: bool = False,
        autonomous: bool = False,
        tools: list[Callable[..., Any]] | None = None,
        extra_tools: list[Callable[..., Any]] | None = None,
        toolsets: Sequence[AbstractToolset[Any]] | None = None,
        system_prompt: str | None = None,
        agent_name: str | None = None,
        context_window: int | None = None,
        max_context_tokens: int | None = None,
        compaction_target_tokens: int | None = None,
        summarizer: HistorySummarizer | None = None,
        trace_summaries: bool = False,
        include_todo: bool = True,
        include_ask_user: bool = True,
        include_plan_mode: bool = True,
        include_lsp: bool = True,
        lsp_manager: LspManager | None = None,
        output_store: OutputStore | None = None,
        cache_ttl: CacheTtl | str | None = None,
        allowed_tools: Sequence[str] | None = None,
    ) -> None:
        provider_name, model_name = parse_model_spec(model_spec)
        self.agent_name = (
            agent_name
            if agent_name is not None
            else ("explore" if read_only else "build")
        )
        self.model_spec = f"{provider_name}:{model_name}"
        self.cache_ttl: CacheTtl = normalize_cache_ttl(cache_ttl) or "5m"
        self.read_only = read_only
        self.max_steps = max_steps
        self.context_window = context_window
        self.max_context_tokens = max_context_tokens
        self.compaction_target_tokens = compaction_target_tokens
        self.summarizer = summarizer
        self.trace_summaries = trace_summaries
        self.no_workspace = no_workspace
        if no_workspace:
            self.workspace_root: Path | None = None
            self.policy = policy or build_policy(
                auto_approve=False,
                workspace_root=None,
                load_project_file=False,
                allow_project_commands=False,
            )
        else:
            resolved_root = (
                workspace_root
                if workspace_root is not None
                else getattr(sandbox, "workspace_root", None)
            )
            self.workspace_root = (resolved_root or Path.cwd()).resolve()
            self.policy = policy or build_policy(
                auto_approve=False, workspace_root=self.workspace_root
            )
        self.approver: Approver | None = approver
        self.approved_plan: str = ""
        self.message_history: list[ModelMessage] = []
        self.last_usage: tuple[int, int, int, int] = (0, 0, 0, 0)
        self.last_compaction: tuple[int, int, int, int] | None = None
        self.last_compaction_report: CompactionReport | None = None
        self.subagent_usage: list[int] = [0, 0, 0, 0]
        self.summarizer_usage: list[int] = [0, 0, 0, 0]
        self.subagent_compactions: list[Any] = []
        self.pending_decisions: list[Any] = []
        self.subagent_decisions: list[Any] = []
        self.pending_provenance: list[ProvenanceRecorded] = []
        self.subagent_repeated_calls: list[Any] = []
        self.subagent_budget_warnings: list[Any] = []
        self.subagent_model_request_stats: list[Any] = []
        self.subagent_model_switches: list[Any] = []
        self.worker_warnings: list[str] = []
        self.routing_warnings: list[str] = []
        self.budget_tracker: Any = None
        self.provider_health: Any = None
        self.late_tool_results: list[tuple[str, dict[str, Any], str]] = []
        if not self.no_workspace and self.workspace_root is not None:
            if self.policy.provenance_tracker is None:
                self.policy.provenance_tracker = ProvenanceTracker(
                    session_id=f"mem-{uuid.uuid4().hex[:10]}",
                    workspace_root=self.workspace_root,
                    store=None,
                    on_record=self.record_provenance,
                )
            elif self.policy.provenance_tracker._on_record is None:
                self.policy.provenance_tracker.set_on_record(self.record_provenance)
        self.output_store = output_store if output_store is not None else OutputStore()
        if self.no_workspace:
            self.sandbox: SandboxBackend = sandbox or NoWorkspaceSandbox()
        else:
            self.sandbox = sandbox or LocalSandbox(
                workspace_root=self.workspace_root,
                allow_outside_workspace=self.policy.container_mode,
            )
        self._history_processor: (
            Callable[[list[ModelMessage]], list[ModelMessage]] | None
        ) = None

        self._closed: bool = False
        self._lsp_manager: LspManager | None = None
        if (
            not self.no_workspace
            and include_lsp
            and self.workspace_root is not None
            and getattr(self.sandbox, "name", "") != "docker"
        ):
            if lsp_manager is not None:
                self._lsp_manager = lsp_manager
            else:
                from maverick_harness.lsp.manager import get_shared_lsp_manager

                self._lsp_manager = get_shared_lsp_manager(
                    self.workspace_root, is_docker_sandbox=False
                )
            self._lsp_manager.acquire_session()

        if tools is not None:
            tool_list = list(tools)
            if allowed_tools is not None:
                allowed_set = set(allowed_tools)
                tool_list = [
                    fn for fn in tool_list if getattr(fn, "__name__", "") in allowed_set
                ]
        else:
            tool_list = get_tools(
                read_only=read_only,
                sandbox=self.sandbox,
                container_mode=self.policy.container_mode,
                store=self.output_store,
                workspace_root=self.workspace_root,
                no_workspace=self.no_workspace,
                include_todo=include_todo,
                include_ask_user=include_ask_user,
                include_plan_mode=include_plan_mode,
                include_lsp=include_lsp and not self.no_workspace,
                lsp_manager=self._lsp_manager,
                allowed_tools=allowed_tools,
            )
        if extra_tools:
            tool_list.extend(extra_tools)
        self._frozen_tool_names: tuple[str, ...] = tuple(
            getattr(fn, "__name__", "tool") for fn in tool_list
        )
        has_lsp_tool = "lsp" in self._frozen_tool_names

        instructions = (
            system_prompt
            if system_prompt is not None
            else build_system_prompt(
                workspace=self.workspace_root,
                read_only=read_only,
                autonomous=autonomous,
                has_lsp=has_lsp_tool,
                no_workspace=self.no_workspace,
            )
        )
        self._instructions = instructions
        self._toolsets: list[AbstractToolset[Any]] = filter_toolsets_by_names(
            toolsets, allowed_tools
        )
        self._agent = Agent(
            model=self._create_model(self.model_spec),
            instructions=instructions,
            capabilities=[ProcessHistory(self._apply_history_processor)],
            toolsets=self._toolsets or None,
        )
        self._tool_fallback_schemas: list[dict[str, Any]] = [
            {
                "name": getattr(fn, "__name__", "tool"),
                "description": (getattr(fn, "__doc__", "") or "").strip(),
            }
            for fn in tool_list
        ]
        self._overhead_cache: (
            tuple[TokenCounter, tuple[tuple[int, int], ...], int] | None
        ) = None
        for tool_fn in tool_list:
            gated = wrap_tool_with_permission(
                tool_fn,
                self.policy,
                approver,
                on_late_result=lambda n, k, r: self.late_tool_results.append(
                    (n, k, str(r))
                ),
                on_decision=self.record_decision,
                agent_name=self.agent_name,
                takes_ctx=True,
                workspace_root=self.workspace_root,
            )
            self._agent.tool(gated)
        self._frozen_tool_schemas: tuple[dict[str, Any], ...] = tuple(
            self._collect_tool_schemas()
        )

    def _create_model(self, model_spec: str) -> Any:
        """Create a model with active ``cache_ttl``, staying compatible with 1-arg test mocks."""
        try:
            return create_model(model_spec, cache_ttl=self.cache_ttl)
        except TypeError as exc:
            if "cache_ttl" not in str(exc):
                raise
            return create_model(model_spec)

    def _collect_tool_schemas(self) -> list[dict[str, Any]]:
        schemas: list[dict[str, Any]] = []
        toolset = getattr(self._agent, "_function_toolset", None)
        tools_map = getattr(toolset, "tools", None)
        if isinstance(tools_map, dict) and tools_map:
            for name, tool in tools_map.items():
                fn_schema = getattr(tool, "function_schema", None)
                json_schema = getattr(fn_schema, "json_schema", None)
                schemas.append(
                    {
                        "name": name,
                        "description": getattr(tool, "description", "") or "",
                        "parameters": json_schema
                        if isinstance(json_schema, dict)
                        else {},
                    }
                )
        else:
            schemas = list(self._tool_fallback_schemas)
        mcp_schemas = extract_toolset_schemas(self._toolsets)
        if mcp_schemas:
            schemas.extend(mcp_schemas)
        return schemas

    @property
    def frozen_tool_names(self) -> tuple[str, ...]:
        """Immutable tuple of registered built-in tool names for this agent."""
        return self._frozen_tool_names

    def prefix_fingerprint(self) -> tuple[str, str, str]:
        """Return ``(prefix_hash, prompt_hash, tools_hash)`` for the current system prompt & tools."""
        return compute_prefix_fingerprint(
            self._instructions, self._collect_tool_schemas()
        )

    def record_decision(self, decision: Any) -> None:
        """Append a PermissionDecision record for HarnessRunner to drain."""
        self.pending_decisions.append(decision)

    def record_provenance(self, rec: ProvenanceRecord) -> None:
        """Append a ProvenanceRecorded audit event for HarnessRunner to drain."""
        self.pending_provenance.append(
            ProvenanceRecorded(
                path=rec.path,
                display_path=rec.display_path,
                sha256=rec.sha256,
                origin=rec.origin,
                tool_call_id=rec.tool_call_id,
                agent_name=rec.agent_name,
                size_bytes=rec.size_bytes,
            )
        )

    @property
    def model(self) -> Any:
        """Active pydantic-ai Model instance for this agent."""
        return self._agent.model

    def run_turn(self, user_prompt: str) -> str:
        """Run one user turn (may execute multiple LLM <-> tool steps internally)."""
        limits = UsageLimits(request_limit=self.max_steps)
        run_usage = RunUsage()
        web_token = ACTIVE_WEB_TURN_STATE.set(WebTurnState())
        try:
            result = self._agent.run_sync(
                user_prompt,
                message_history=self.message_history,
                usage_limits=limits,
                usage=run_usage,
            )
            self.message_history = result.all_messages()
            return str(result.output)
        except UsageLimitExceeded:
            return f"[Stopped: reached max step limit ({self.max_steps})]"
        finally:
            ACTIVE_WEB_TURN_STATE.reset(web_token)
            self.last_usage = (
                run_usage.input_tokens or 0,
                run_usage.output_tokens or 0,
                run_usage.cache_read_tokens or 0,
                run_usage.requests or 0,
            )

    async def run_turn_async(self, user_prompt: str) -> str:
        """Async version of run_turn (safe to await from inside async tools / event loops)."""
        limits = UsageLimits(request_limit=self.max_steps)
        run_usage = RunUsage()
        web_token = ACTIVE_WEB_TURN_STATE.set(WebTurnState())
        try:
            result = await self._agent.run(
                user_prompt,
                message_history=self.message_history,
                usage_limits=limits,
                usage=run_usage,
            )
            self.message_history = result.all_messages()
            return str(result.output)
        except UsageLimitExceeded:
            return f"[Stopped: reached max step limit ({self.max_steps})]"
        finally:
            ACTIVE_WEB_TURN_STATE.reset(web_token)
            self.last_usage = (
                run_usage.input_tokens or 0,
                run_usage.output_tokens or 0,
                run_usage.cache_read_tokens or 0,
                run_usage.requests or 0,
            )

    def _apply_history_processor(
        self, messages: list[ModelMessage]
    ) -> list[ModelMessage]:
        """Public ProcessHistory capability callback delegating to active runner hook."""
        if self._history_processor is not None:
            return self._history_processor(messages)
        return messages

    def measured_overhead_tokens(self) -> int:
        """Measure (and cache per active counter & toolsets) token overhead from instructions + tool schemas."""
        if self.max_context_tokens is not None:
            return 0
        counter = get_token_counter()
        mcp_schemas = extract_toolset_schemas(self._toolsets)
        toolsets_sig = tuple(
            (id(ts), len(extract_toolset_schemas([ts]))) for ts in self._toolsets
        )
        if (
            self._overhead_cache is not None
            and self._overhead_cache[0] is counter
            and self._overhead_cache[1] == toolsets_sig
        ):
            return self._overhead_cache[2]
        schemas: list[dict[str, Any]] = []
        toolset = getattr(self._agent, "_function_toolset", None)
        tools_map = getattr(toolset, "tools", None)
        if isinstance(tools_map, dict) and tools_map:
            for name, tool in tools_map.items():
                fn_schema = getattr(tool, "function_schema", None)
                json_schema = getattr(fn_schema, "json_schema", None)
                schemas.append(
                    {
                        "name": name,
                        "description": getattr(tool, "description", "") or "",
                        "parameters": json_schema
                        if isinstance(json_schema, dict)
                        else {},
                    }
                )
        else:
            schemas = list(self._tool_fallback_schemas)
        if mcp_schemas:
            schemas.extend(mcp_schemas)
        measured = measure_overhead_tokens(self._instructions, schemas)
        self._overhead_cache = (counter, toolsets_sig, measured)
        return measured

    def detect_git_changed_files(self) -> list[str] | None:
        """Query `git --no-optional-locks status --porcelain` via sandbox, or None."""
        if self.read_only or self.no_workspace or self.workspace_root is None:
            return None
        try:
            res = self.sandbox.run(
                "git --no-optional-locks status --porcelain --untracked-files=normal",
                timeout_seconds=2,
            )
        except Exception:  # noqa: BLE001
            return None
        if res.exit_code != 0:
            return None
        return parse_git_status_porcelain(res.stdout)

    def effective_context_window(self, model_spec: str | None = None) -> int:
        """Resolve context window using explicit override, OLLAMA_NUM_CTX, or model table."""
        return context_window_for_model(
            model_spec or self.model_spec,
            context_window_override=self.context_window,
        )

    def effective_max_context_tokens(self, model_spec: str | None = None) -> int:
        """Resolve compaction threshold using explicit max_context_tokens or 75% of window."""
        if self.max_context_tokens is not None:
            return self.max_context_tokens
        return int(self.effective_context_window(model_spec) * DEFAULT_COMPACTION_RATIO)

    def effective_compaction_target_tokens(self, model_spec: str | None = None) -> int:
        """Resolve post-compaction target size (45% of window or 45% of explicit limit)."""
        trigger = self.effective_max_context_tokens(model_spec)
        if self.compaction_target_tokens is not None:
            return min(self.compaction_target_tokens, trigger)
        if self.max_context_tokens is not None:
            return int(self.max_context_tokens * DEFAULT_EXPLICIT_TARGET_RATIO)
        return int(
            self.effective_context_window(model_spec) * DEFAULT_COMPACTION_TARGET_RATIO
        )

    def switch_model(
        self, new_model_spec: str, *, compact_if_needed: bool = True
    ) -> int:
        """Hot-swap the active LLM mid-session without losing conversation history.

        Validates and creates the new model before mutating state so invalid specs
        or missing keys leave the current session intact. Sanitizes provider-specific
        metadata on any model change and compacts history if switching down to a
        smaller-context model (unless ``compact_if_needed=False``). Returns the
        number of stripped ThinkingPart blocks.
        """
        provider_name, model_name = parse_model_spec(new_model_spec)
        normalized = f"{provider_name}:{model_name}"
        new_model = self._create_model(normalized)
        stripped = 0
        self.last_compaction = None
        self.last_compaction_report = None
        if self.message_history and normalized != self.model_spec:
            transcript = from_pydantic_messages(self.message_history)
            sanitized, stripped = sanitize_history_for_model_switch(transcript)
            if compact_if_needed:
                overhead = self.measured_overhead_tokens()
                before_msgs = len(sanitized)
                before_tok = estimate_tokens(sanitized, overhead_tokens=overhead)
                compacted, report = maybe_compact_with_report(
                    sanitized,
                    max_tokens=self.effective_max_context_tokens(normalized),
                    target_tokens=self.effective_compaction_target_tokens(normalized),
                    overhead_tokens=overhead,
                    store=self.output_store,
                    git_changed_files=self.detect_git_changed_files,
                    summarizer=self.summarizer,
                    include_summary_text=self.trace_summaries,
                    approved_plan_override=self.approved_plan or None,
                )
                if report.did_compact:
                    after_tok = estimate_tokens(compacted, overhead_tokens=overhead)
                    self.last_compaction = (
                        before_msgs,
                        len(compacted),
                        before_tok,
                        after_tok,
                    )
                    self.last_compaction_report = report
                    self.message_history = to_pydantic_messages(compacted)
                else:
                    self.message_history = to_pydantic_messages(sanitized)
            else:
                self.message_history = to_pydantic_messages(sanitized)
        self._agent.model = new_model
        self.model_spec = normalized
        return stripped

    def reset(self) -> None:
        """Clear conversation history, plan mode lock, and stored outputs for a fresh session."""
        self.message_history = []
        self.approved_plan = ""
        self.policy.plan_mode = False
        self.policy.plan_mode_source = None
        self.policy.pre_plan_mode = None
        self.output_store.clear()

    def close(self) -> None:
        """Release any sandbox, shared LSP session, and stored-output resources (idempotent)."""
        if self._closed:
            return
        self._closed = True
        if self._lsp_manager is not None:
            self._lsp_manager.release_session()
            self._lsp_manager = None
        self.output_store.clear()
        self.sandbox.close()

    async def aclose(self) -> None:
        """Asynchronously release sandbox, LSP session (graceful shutdown), and stored outputs."""
        if self._closed:
            return
        self._closed = True
        if self._lsp_manager is not None:
            await self._lsp_manager.release_session_async()
            self._lsp_manager = None
        self.output_store.clear()
        self.sandbox.close()
