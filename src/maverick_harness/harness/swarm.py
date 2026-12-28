import asyncio
import inspect
import json
import re
import time
from collections.abc import Callable, Mapping
from contextlib import aclosing, suppress
from pathlib import Path
from typing import Any, Literal, cast

from pydantic import BaseModel, Field, field_validator

from maverick_harness.agent.factory import DEFAULT_MODEL
from maverick_harness.agent.loop import CodingAgent
from maverick_harness.agents.delegate import build_agent_from_spec
from maverick_harness.context.compaction import HistorySummarizer
from maverick_harness.harness.budget import BudgetLimits, BudgetTracker
from maverick_harness.harness.cache import CacheTtl, resolve_cache_ttl
from maverick_harness.harness.events import (
    AssistantReply,
    ContextCompacted,
    PermissionDecision,
    PermissionOutcome,
    QuestionAsked,
    RepeatedCall,
    RunError,
    SteerDelivered,
    SteerQueued,
    TodoUpdated,
    ToolCallFinished,
    ToolCallStarted,
    TurnStarted,
    VerifyFinished,
)
from maverick_harness.harness.interaction import HumanInputHandler
from maverick_harness.harness.keep_awake import (
    ACTIVE_KEEP_AWAKE_LEASE,
    get_keep_awake_manager,
)
from maverick_harness.harness.runner import HarnessRunner
from maverick_harness.harness.trace import TraceLogger
from maverick_harness.mcp.approval import ApprovalState, approval_state_for_config
from maverick_harness.mcp.config import resolve_mcp_config
from maverick_harness.mcp.session import McpSession
from maverick_harness.permissions.gate import Approver
from maverick_harness.permissions.policy import (
    PermissionMode,
    PermissionPolicy,
    build_policy,
)
from maverick_harness.permissions.provenance import (
    ProvenanceCheckSetting,
    ProvenanceTracker,
)
from maverick_harness.sandbox.base import SandboxBackend
from maverick_harness.sandbox.docker import DEFAULT_DOCKER_IMAGE, DockerSandbox
from maverick_harness.sandbox.local import LocalSandbox
from maverick_harness.telemetry.store import index_trace_file_safe
from maverick_harness.tools.todo import (
    TodoItem,
    TodoTimelineEntry,
    compute_todo_metrics,
)

SAFE_TASK_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")


class ScriptedSteer(BaseModel):
    """One scripted mid-turn steer injected at a chosen point in an eval run (M45)."""

    text: str
    turn: int = Field(default=1, ge=1)
    after_tool_calls: int = Field(default=1, ge=0)
    on_tool: str | None = None
    trigger_on: Literal["tool_start", "tool_finish"] = "tool_start"


class SwarmTask(BaseModel):
    """One independent unit of work for a swarm worker."""

    id: str
    prompt: str
    turns: list[str] = Field(default_factory=list)
    scripted_steers: list[ScriptedSteer] = Field(default_factory=list)
    agent_name: str = "explore"
    model_spec: str | None = None
    max_steps: int | None = None
    context_window: int | None = None
    max_context_tokens: int | None = None
    compaction_target_tokens: int | None = None
    trace_summaries: bool = False
    permission_mode: PermissionMode | None = None
    auto_approve: bool | None = None
    provenance_check: ProvenanceCheckSetting | None = None
    verify: str | None = None
    max_cost_usd: float | None = None
    max_tokens: int | None = None

    @field_validator("id")
    @classmethod
    def _validate_id(cls, value: str) -> str:
        if (
            not value
            or value in {".", ".."}
            or ".." in value
            or not SAFE_TASK_ID_RE.match(value)
        ):
            raise ValueError(
                f"Invalid task id '{value}': must match [A-Za-z0-9._-]+ and cannot contain '..' or path separators."
            )
        return value


class DecisionRecord(BaseModel):
    """Compact record of one PermissionDecision captured during a task run."""

    tool_name: str
    outcome: PermissionOutcome
    source: str
    risk_class: str = ""
    decided_by: str = ""
    reason: str = ""


class SwarmTaskResult(BaseModel):
    """Structured outcome and usage metrics for a single swarm worker."""

    task_id: str
    agent_name: str
    status: Literal["ok", "error"]
    output: str = ""
    error: str = ""
    error_kind: str = ""
    requests: int = 0
    compactions: int = 0
    repeated_calls: int = 0
    verify_runs: int = 0
    verify_fixes: int = 0
    verify_status: str = ""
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
    questions_asked: int = 0
    plan_approvals_requested: int = 0
    awaiting_input: bool = False
    awaiting_input_kind: str = ""
    steers_queued: int = 0
    steers_delivered: int = 0
    tool_calls: list[str] = Field(default_factory=list)
    decisions: list[DecisionRecord] = Field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    cache_write_1h_tokens: int = 0
    cost_usd: float | None = None
    duration_seconds: float = 0.0
    trace_path: str | None = None


class SwarmReport(BaseModel):
    """Aggregated results across all tasks in a swarm run."""

    results: list[SwarmTaskResult]

    @property
    def succeeded(self) -> int:
        return sum(1 for r in self.results if r.status == "ok")

    @property
    def failed(self) -> int:
        return sum(1 for r in self.results if r.status == "error")

    @property
    def total_requests(self) -> int:
        return sum(r.requests for r in self.results)

    @property
    def total_input_tokens(self) -> int:
        return sum(r.input_tokens for r in self.results)

    @property
    def total_output_tokens(self) -> int:
        return sum(r.output_tokens for r in self.results)

    @property
    def total_cache_read_tokens(self) -> int:
        return sum(r.cache_read_tokens for r in self.results)


AgentFactory = Callable[[SwarmTask], CodingAgent]
ApproverFactory = Callable[[PermissionPolicy], Approver]
HumanInputHandlerFactory = Callable[[], HumanInputHandler]


def _ensure_unique_ids(tasks: list[SwarmTask]) -> None:
    seen: set[str] = set()
    for task in tasks:
        if task.id in seen:
            raise ValueError(f"Duplicate swarm task id: '{task.id}'")
        seen.add(task.id)


class SwarmRunner:
    """Runs multiple independent SwarmTasks concurrently with bounded parallelism.

    Note: Concurrent mutating tasks (e.g. multiple `build` workers) share the workspace;
    use `explore`/`plan`/`reviewer` (read-only) or `max_concurrency=1` for writing tasks.
    """

    def __init__(
        self,
        *,
        default_model: str = DEFAULT_MODEL,
        max_concurrency: int = 4,
        auto_approve: bool = False,
        container_mode: bool = False,
        read_only: bool = False,
        max_steps_override: int | None = None,
        context_window_override: int | None = None,
        compaction_target_override: int | None = None,
        summarizer_override: HistorySummarizer | None = None,
        trace_summaries_override: bool = False,
        sandbox_type: Literal["local", "docker"] = "local",
        docker_image: str = DEFAULT_DOCKER_IMAGE,
        workspace_root: Path | None = None,
        traces_dir: Path | None = None,
        outputs_dir: Path | None = None,
        telemetry_db_path: Path | None = None,
        agent_factory: AgentFactory | None = None,
        mcp_config_path: Path | None = None,
        mcp_enabled: bool = True,
        mcp_client_overrides: Mapping[str, Any] | None = None,
        load_user_policy: bool = True,
        load_policy_plugins: bool = True,
        verify_command: str | None = None,
        cache_ttl: str | None = None,
    ) -> None:
        self.default_model = default_model
        self.max_concurrency = max(1, max_concurrency)
        self.auto_approve = auto_approve
        self.container_mode = container_mode
        self.read_only = read_only
        self.max_steps_override = max_steps_override
        self.context_window_override = context_window_override
        self.compaction_target_override = compaction_target_override
        self.summarizer_override = summarizer_override
        self.trace_summaries_override = trace_summaries_override
        self.sandbox_type = sandbox_type
        self.docker_image = docker_image
        self.workspace_root = (workspace_root or Path.cwd()).resolve()
        self.traces_dir = traces_dir
        self.outputs_dir = (
            outputs_dir.expanduser().resolve() if outputs_dir is not None else None
        )
        self.telemetry_db_path = (
            telemetry_db_path.expanduser().resolve()
            if telemetry_db_path is not None
            else None
        )
        self.mcp_config_path = mcp_config_path
        self.mcp_enabled = mcp_enabled
        self.mcp_client_overrides = dict(mcp_client_overrides or {})
        self.load_user_policy = load_user_policy
        self.load_policy_plugins = load_policy_plugins
        self.verify_command = verify_command
        self.cache_ttl: CacheTtl = resolve_cache_ttl(
            "eval", cli_override=cache_ttl, workspace_root=self.workspace_root
        )
        self._custom_agent_factory = agent_factory
        self._agent_factory = agent_factory or self._default_agent_factory

    def _task_policy(
        self, task: SwarmTask, *, workspace_root: Path | None = None
    ) -> PermissionPolicy:
        effective_root = (
            workspace_root.resolve()
            if workspace_root is not None
            else self.workspace_root
        )
        tracker = ProvenanceTracker(
            surface="eval",
            session_id=f"swarm-{task.id}",
            workspace_root=effective_root,
            store=None,
        )
        if task.permission_mode is not None:
            return build_policy(
                mode=task.permission_mode,
                container_mode=self.container_mode,
                workspace_root=effective_root,
                load_user_file=self.load_user_policy,
                load_plugins=self.load_policy_plugins,
                provenance_check=task.provenance_check,
                provenance_tracker=tracker,
                allow_project_commands=False,
                auto_allow_read_only_commands=False,
            )
        effective_auto = (
            task.auto_approve if task.auto_approve is not None else self.auto_approve
        )
        return build_policy(
            auto_approve=effective_auto,
            container_mode=self.container_mode,
            workspace_root=effective_root,
            load_user_file=self.load_user_policy,
            load_plugins=self.load_policy_plugins,
            provenance_check=task.provenance_check,
            provenance_tracker=tracker,
            allow_project_commands=False,
            auto_allow_read_only_commands=False,
        )

    def _default_agent_factory(
        self,
        task: SwarmTask,
        *,
        policy: PermissionPolicy | None = None,
        approver: Approver | None = None,
        mcp_session: McpSession | None = None,
        workspace_root: Path | None = None,
        autonomous: bool = True,
    ) -> CodingAgent:
        effective_root = (
            workspace_root.resolve()
            if workspace_root is not None
            else self.workspace_root
        )
        sandbox: SandboxBackend = (
            DockerSandbox(workspace_root=effective_root, image=self.docker_image)
            if self.sandbox_type == "docker"
            else LocalSandbox(
                workspace_root=effective_root,
                allow_outside_workspace=self.container_mode,
            )
        )
        effective_policy = (
            policy
            if policy is not None
            else self._task_policy(task, workspace_root=effective_root)
        )
        effective_steps = (
            task.max_steps if task.max_steps is not None else self.max_steps_override
        )
        return build_agent_from_spec(
            task.agent_name,
            model_spec=task.model_spec or self.default_model,
            read_only_override=self.read_only,
            max_steps_override=effective_steps,
            policy=effective_policy,
            approver=approver,
            sandbox=sandbox,
            workspace_root=effective_root,
            autonomous=autonomous,
            summarizer=self.summarizer_override,
            trace_summaries=task.trace_summaries or self.trace_summaries_override,
            mcp_session=mcp_session,
            cache_ttl=self.cache_ttl,
        )

    def _custom_factory_accepts_kwarg(self, name: str) -> bool:
        if self._custom_agent_factory is None:
            return False
        try:
            params = inspect.signature(self._custom_agent_factory).parameters
        except (TypeError, ValueError):
            return False
        return name in params or any(
            p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
        )

    async def _run_one(
        self,
        task: SwarmTask,
        semaphore: asyncio.Semaphore,
        *,
        workspace_root: Path | None = None,
        approver_factory: ApproverFactory | None = None,
        human_input_factory: HumanInputHandlerFactory | None = None,
        trace_path: Path | None = None,
        output_session_dir: Path | None = None,
    ) -> SwarmTaskResult:
        async with semaphore:
            ka_mgr = get_keep_awake_manager()
            ka_lease: str | None = None
            ka_token = None
            if ACTIVE_KEEP_AWAKE_LEASE.get() is None:
                ka_lease = ka_mgr.acquire(f"swarm:{task.id}")
                ka_token = ACTIVE_KEEP_AWAKE_LEASE.set(ka_lease)
            start = time.monotonic()
            effective_workspace = (
                workspace_root.resolve()
                if workspace_root is not None
                else self.workspace_root
            )
            trace_file = (
                trace_path
                if trace_path is not None
                else (
                    self.traces_dir / f"{task.id}.jsonl"
                    if self.traces_dir is not None
                    else None
                )
            )
            tracer = TraceLogger(trace_file) if trace_file is not None else None

            agent: CodingAgent | None = None
            mcp_session: McpSession | None = None
            try:
                task_policy = self._task_policy(
                    task, workspace_root=effective_workspace
                )
                task_approver: Approver | None = (
                    approver_factory(task_policy)
                    if approver_factory is not None
                    else None
                )
                mcp_cfg = resolve_mcp_config(
                    workspace_root=effective_workspace,
                    mcp_config_path=self.mcp_config_path,
                    mcp_enabled=self.mcp_enabled,
                )
                proj_approval: ApprovalState | None = approval_state_for_config(
                    mcp_cfg, effective_workspace
                )
                mcp_session = McpSession.from_config(
                    mcp_cfg,
                    policy=task_policy,
                    approver=task_approver,
                    project_approval=proj_approval,
                    interactive_project_approval=False,
                    client_overrides=self.mcp_client_overrides,
                )
                await mcp_session.connect()
                if self._custom_agent_factory is None:
                    agent = self._default_agent_factory(
                        task,
                        policy=task_policy,
                        approver=task_approver,
                        mcp_session=mcp_session,
                        workspace_root=effective_workspace,
                        autonomous=human_input_factory is None,
                    )
                else:
                    factory_kwargs: dict[str, Any] = {}
                    if self._custom_factory_accepts_kwarg("mcp_session"):
                        factory_kwargs["mcp_session"] = mcp_session
                    if self._custom_factory_accepts_kwarg("policy"):
                        factory_kwargs["policy"] = task_policy
                    if self._custom_factory_accepts_kwarg("approver"):
                        factory_kwargs["approver"] = task_approver
                    if workspace_root is not None:
                        if not self._custom_factory_accepts_kwarg("workspace_root"):
                            raise TypeError(
                                "Custom agent_factory must accept a 'workspace_root' keyword "
                                "argument when per-task workspace isolation is enabled "
                                "(or run with isolation='none')."
                            )
                        factory_kwargs["workspace_root"] = effective_workspace
                    elif self._custom_factory_accepts_kwarg("workspace_root"):
                        factory_kwargs["workspace_root"] = effective_workspace
                    agent = cast(
                        CodingAgent,
                        self._custom_agent_factory(task, **factory_kwargs),  # type: ignore[call-arg]
                    )
                    mcp_session.set_policy(agent.policy)
                if self.summarizer_override is not None and agent.summarizer is None:
                    agent.summarizer = self.summarizer_override
                if output_session_dir is not None:
                    agent.output_store.rebind_session_dir(
                        output_session_dir, base_dir=self.outputs_dir
                    )
                if task.trace_summaries or self.trace_summaries_override:
                    agent.trace_summaries = True
                effective_window = (
                    task.context_window
                    if task.context_window is not None
                    else self.context_window_override
                )
                effective_target = (
                    task.compaction_target_tokens
                    if task.compaction_target_tokens is not None
                    else self.compaction_target_override
                )
                effective_verify = (
                    task.verify if task.verify is not None else self.verify_command
                )
                is_eval_trace = bool(
                    trace_file is not None and "evals" in trace_file.parts
                )
                task_budget = BudgetTracker(
                    BudgetLimits(
                        max_session_cost_usd=task.max_cost_usd,
                        max_session_tokens=task.max_tokens,
                    ),
                    cache_ttl=agent.cache_ttl,
                )
                task_human_input: HumanInputHandler | None = (
                    human_input_factory() if human_input_factory is not None else None
                )
                runner = HarnessRunner(
                    agent,
                    max_context_tokens=task.max_context_tokens,
                    context_window=effective_window,
                    compaction_target_tokens=effective_target,
                    verify_enabled=effective_verify is not None,
                    verify_command=effective_verify,
                    verify_source="eval" if effective_verify is not None else "project",
                    surface="eval" if is_eval_trace else "cli",
                    session_id=task.id,
                    budget_tracker=task_budget,
                    human_input_handler=task_human_input,
                )

                reply: AssistantReply | None = None
                errors: list[str] = []
                error_kind = ""
                compactions = 0
                repeated_calls = 0
                verify_runs = 0
                verify_fixes = 0
                verify_status = ""
                todo_events: list[dict[str, Any]] = []
                recall_calls = 0
                recall_misses = 0
                seen_output_paths: set[str] = set()
                outputs_bytes = 0
                questions_asked = 0
                plan_approvals_requested = 0
                awaiting_input = False
                awaiting_input_kind = ""
                steers_queued = 0
                steers_delivered = 0
                tool_calls: list[str] = []
                decisions: list[DecisionRecord] = []
                total_in = total_out = total_cache = total_cw = total_cw_1h = (
                    total_req
                ) = 0

                prompts = [p for p in [task.prompt, *task.turns] if p]
                fired_steers: set[int] = set()

                def _maybe_fire_steers(
                    trigger: Literal["turn_start", "tool_start", "tool_finish"],
                    *,
                    cur_turn: int,
                    starts_total: int,
                    finishes_total: int,
                    starts_by_name: Mapping[str, int],
                    finishes_by_name: Mapping[str, int],
                    tname: str = "",
                ) -> None:
                    for s_idx, steer_spec in enumerate(task.scripted_steers):
                        if s_idx in fired_steers or steer_spec.turn != cur_turn:
                            continue
                        if steer_spec.after_tool_calls == 0:
                            if (
                                trigger == "turn_start"
                                and runner.steer(steer_spec.text) is not None
                            ):
                                fired_steers.add(s_idx)
                            continue
                        if trigger != steer_spec.trigger_on:
                            continue
                        if (
                            steer_spec.on_tool is not None
                            and tname != steer_spec.on_tool
                        ):
                            continue
                        if steer_spec.on_tool is not None:
                            count = (
                                starts_by_name.get(tname, 0)
                                if trigger == "tool_start"
                                else finishes_by_name.get(tname, 0)
                            )
                        else:
                            count = (
                                starts_total
                                if trigger == "tool_start"
                                else finishes_total
                            )
                        if (
                            count >= steer_spec.after_tool_calls
                            and runner.steer(steer_spec.text) is not None
                        ):
                            fired_steers.add(s_idx)

                for turn_idx, turn_prompt in enumerate(prompts, start=1):
                    turn_in = turn_out = turn_cache = turn_cw = turn_cw_1h = (
                        turn_req
                    ) = 0
                    turn_errored = False
                    turn_verify_failed = False
                    tool_starts_in_turn = 0
                    tool_finishes_in_turn = 0
                    tool_starts_by_name: dict[str, int] = {}
                    tool_finishes_by_name: dict[str, int] = {}

                    async with aclosing(runner.run_turn(turn_prompt)) as turn_events:
                        async for event in turn_events:
                            if tracer is not None:
                                tracer.log_event(event)
                            if isinstance(event, TurnStarted):
                                _maybe_fire_steers(
                                    "turn_start",
                                    cur_turn=turn_idx,
                                    starts_total=tool_starts_in_turn,
                                    finishes_total=tool_finishes_in_turn,
                                    starts_by_name=tool_starts_by_name,
                                    finishes_by_name=tool_finishes_by_name,
                                )
                            elif isinstance(event, SteerQueued):
                                steers_queued += 1
                            elif isinstance(event, SteerDelivered):
                                steers_delivered += 1
                            elif isinstance(event, ToolCallStarted):
                                tool_calls.append(event.tool_name)
                                if event.tool_name == "recall_output":
                                    recall_calls += 1
                                tool_starts_in_turn += 1
                                tool_starts_by_name[event.tool_name] = (
                                    tool_starts_by_name.get(event.tool_name, 0) + 1
                                )
                                _maybe_fire_steers(
                                    "tool_start",
                                    cur_turn=turn_idx,
                                    starts_total=tool_starts_in_turn,
                                    finishes_total=tool_finishes_in_turn,
                                    starts_by_name=tool_starts_by_name,
                                    finishes_by_name=tool_finishes_by_name,
                                    tname=event.tool_name,
                                )
                            elif isinstance(event, RepeatedCall):
                                repeated_calls += 1
                            elif isinstance(event, TodoUpdated):
                                todo_events.append(event.model_dump())
                            elif isinstance(event, VerifyFinished):
                                if event.status in {
                                    "passed",
                                    "failed",
                                    "timeout",
                                    "error",
                                }:
                                    verify_runs += 1
                                if event.status == "failed":
                                    turn_verify_failed = True
                                elif event.status == "passed" and turn_verify_failed:
                                    verify_fixes += 1
                                    turn_verify_failed = False
                                verify_status = event.status
                            elif isinstance(event, PermissionDecision):
                                decisions.append(
                                    DecisionRecord(
                                        tool_name=event.tool_name,
                                        outcome=event.outcome,
                                        source=event.source,
                                        risk_class=event.risk_class,
                                        decided_by=event.decided_by,
                                        reason=event.reason,
                                    )
                                )
                            elif isinstance(event, ContextCompacted):
                                if (
                                    not event.agent_name
                                    or event.agent_name == agent.agent_name
                                ):
                                    compactions += 1
                            elif isinstance(event, ToolCallFinished):
                                if event.tool_name == "recall_output":
                                    prev_lower = (event.output_preview or "").lower()
                                    if (
                                        "is no longer available" in prev_lower
                                        or "output has only" in prev_lower
                                    ):
                                        recall_misses += 1
                                if isinstance(event.output_ref, dict):
                                    rpath = str(event.output_ref.get("path", "") or "")
                                    rsize = int(
                                        event.output_ref.get("size_bytes", 0) or 0
                                    )
                                    if rpath and rpath not in seen_output_paths:
                                        seen_output_paths.add(rpath)
                                        outputs_bytes += max(0, rsize)
                                turn_in = max(turn_in, event.input_tokens)
                                turn_out = max(turn_out, event.output_tokens)
                                turn_cache = max(turn_cache, event.cache_read_tokens)
                                turn_cw = max(turn_cw, event.cache_write_tokens)
                                turn_cw_1h = max(
                                    turn_cw_1h, event.cache_write_1h_tokens
                                )
                                turn_req = max(turn_req, event.requests)
                                tool_finishes_in_turn += 1
                                tool_finishes_by_name[event.tool_name] = (
                                    tool_finishes_by_name.get(event.tool_name, 0) + 1
                                )
                                _maybe_fire_steers(
                                    "tool_finish",
                                    cur_turn=turn_idx,
                                    starts_total=tool_starts_in_turn,
                                    finishes_total=tool_finishes_in_turn,
                                    starts_by_name=tool_starts_by_name,
                                    finishes_by_name=tool_finishes_by_name,
                                    tname=event.tool_name,
                                )
                            elif isinstance(event, QuestionAsked):
                                if event.kind == "plan_approval":
                                    plan_approvals_requested += 1
                                else:
                                    questions_asked += 1
                            elif isinstance(event, AssistantReply):
                                reply = event
                                if event.verify_status:
                                    verify_status = event.verify_status
                                if event.awaiting_input:
                                    awaiting_input = True
                                    awaiting_input_kind = event.awaiting_input_kind
                                turn_in = max(turn_in, event.input_tokens)
                                turn_out = max(turn_out, event.output_tokens)
                                turn_cache = max(turn_cache, event.cache_read_tokens)
                                turn_cw = max(turn_cw, event.cache_write_tokens)
                                turn_cw_1h = max(
                                    turn_cw_1h, event.cache_write_1h_tokens
                                )
                                turn_req = max(turn_req, event.requests)
                            elif isinstance(event, RunError):
                                errors.append(event.message)
                                if event.kind:
                                    error_kind = event.kind
                                turn_in = max(turn_in, event.input_tokens)
                                turn_out = max(turn_out, event.output_tokens)
                                turn_cache = max(turn_cache, event.cache_read_tokens)
                                turn_cw = max(turn_cw, event.cache_write_tokens)
                                turn_cw_1h = max(
                                    turn_cw_1h, event.cache_write_1h_tokens
                                )
                                turn_req = max(turn_req, event.requests)
                                turn_errored = True
                    total_in += turn_in
                    total_out += turn_out
                    total_cache += turn_cache
                    total_cw += turn_cw
                    total_cw_1h += turn_cw_1h
                    total_req += turn_req
                    if turn_errored or awaiting_input:
                        break

                elapsed = round(time.monotonic() - start, 3)
                todo_metrics = compute_todo_metrics(
                    todo_events, final_verify_status=verify_status
                )
                if errors or reply is None:
                    return SwarmTaskResult(
                        task_id=task.id,
                        agent_name=task.agent_name,
                        status="error",
                        output=reply.text if reply is not None else "",
                        error="; ".join(errors) or "No reply produced.",
                        error_kind=error_kind,
                        requests=total_req,
                        compactions=compactions,
                        repeated_calls=repeated_calls,
                        verify_runs=verify_runs,
                        verify_fixes=verify_fixes,
                        verify_status=verify_status,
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
                        questions_asked=questions_asked,
                        plan_approvals_requested=plan_approvals_requested,
                        awaiting_input=awaiting_input,
                        awaiting_input_kind=awaiting_input_kind,
                        steers_queued=steers_queued,
                        steers_delivered=steers_delivered,
                        tool_calls=tool_calls,
                        decisions=decisions,
                        input_tokens=total_in,
                        output_tokens=total_out,
                        cache_read_tokens=total_cache,
                        cache_write_tokens=total_cw,
                        cache_write_1h_tokens=total_cw_1h,
                        cost_usd=task_budget.session_cost_usd_or_none,
                        duration_seconds=elapsed,
                        trace_path=str(trace_file) if trace_file else None,
                    )

                return SwarmTaskResult(
                    task_id=task.id,
                    agent_name=task.agent_name,
                    status="ok",
                    output=reply.text,
                    requests=total_req,
                    compactions=compactions,
                    repeated_calls=repeated_calls,
                    verify_runs=verify_runs,
                    verify_fixes=verify_fixes,
                    verify_status=verify_status,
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
                    questions_asked=questions_asked,
                    plan_approvals_requested=plan_approvals_requested,
                    awaiting_input=awaiting_input,
                    awaiting_input_kind=awaiting_input_kind,
                    steers_queued=steers_queued,
                    steers_delivered=steers_delivered,
                    tool_calls=tool_calls,
                    decisions=decisions,
                    input_tokens=total_in,
                    output_tokens=total_out,
                    cache_read_tokens=total_cache,
                    cache_write_tokens=total_cw,
                    cache_write_1h_tokens=total_cw_1h,
                    cost_usd=task_budget.session_cost_usd_or_none,
                    duration_seconds=elapsed,
                    trace_path=str(trace_file) if trace_file else None,
                )
            except Exception as e:  # noqa: BLE001
                elapsed = round(time.monotonic() - start, 3)
                return SwarmTaskResult(
                    task_id=task.id,
                    agent_name=task.agent_name,
                    status="error",
                    error=str(e),
                    duration_seconds=elapsed,
                    trace_path=str(trace_file) if trace_file else None,
                )
            finally:
                if tracer is not None:
                    await asyncio.to_thread(
                        index_trace_file_safe,
                        tracer.path,
                        db_path=self.telemetry_db_path,
                    )
                if mcp_session is not None:
                    await mcp_session.aclose()
                if agent is not None:
                    await agent.aclose()
                if ka_lease is not None:
                    ka_mgr.release(ka_lease)
                if ka_token is not None:
                    with suppress(ValueError):
                        ACTIVE_KEEP_AWAKE_LEASE.reset(ka_token)

    async def run_all(
        self,
        tasks: list[SwarmTask],
        *,
        task_workspaces: Mapping[str, Path] | None = None,
        task_approver_factories: Mapping[str, ApproverFactory] | None = None,
        task_human_input_factories: Mapping[str, HumanInputHandlerFactory]
        | None = None,
        task_trace_paths: Mapping[str, Path] | None = None,
        task_output_dirs: Mapping[str, Path] | None = None,
    ) -> SwarmReport:
        """Execute all tasks concurrently (up to max_concurrency) and return a SwarmReport."""
        _ensure_unique_ids(tasks)
        semaphore = asyncio.Semaphore(self.max_concurrency)
        results = await asyncio.gather(
            *(
                self._run_one(
                    task,
                    semaphore,
                    workspace_root=(
                        task_workspaces.get(task.id)
                        if task_workspaces is not None
                        else None
                    ),
                    approver_factory=(
                        task_approver_factories.get(task.id)
                        if task_approver_factories is not None
                        else None
                    ),
                    human_input_factory=(
                        task_human_input_factories.get(task.id)
                        if task_human_input_factories is not None
                        else None
                    ),
                    trace_path=(
                        task_trace_paths.get(task.id)
                        if task_trace_paths is not None
                        else None
                    ),
                    output_session_dir=(
                        task_output_dirs.get(task.id)
                        if task_output_dirs is not None
                        else None
                    ),
                )
                for task in tasks
            )
        )
        return SwarmReport(results=list(results))


def load_swarm_tasks(path: Path) -> list[SwarmTask]:
    """Load and validate a JSON array of SwarmTask objects (unique, safe IDs)."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise TypeError(
            f"Expected a JSON list of tasks in {path}, got {type(raw).__name__}."
        )
    tasks = [SwarmTask.model_validate(item) for item in raw]
    _ensure_unique_ids(tasks)
    return tasks
