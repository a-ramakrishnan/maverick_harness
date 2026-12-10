import asyncio
import json
import re
import time
from collections.abc import Callable
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, field_validator

from maverick_harness.agent.factory import DEFAULT_MODEL
from maverick_harness.agent.loop import CodingAgent
from maverick_harness.agents.delegate import build_agent_from_spec
from maverick_harness.harness.events import AssistantReply, RunError
from maverick_harness.harness.runner import HarnessRunner
from maverick_harness.harness.trace import TraceLogger
from maverick_harness.permissions.policy import PermissionPolicy
from maverick_harness.sandbox.base import SandboxBackend
from maverick_harness.sandbox.docker import DEFAULT_DOCKER_IMAGE, DockerSandbox
from maverick_harness.sandbox.local import LocalSandbox

SAFE_TASK_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")


class SwarmTask(BaseModel):
    """One independent unit of work for a swarm worker."""

    id: str
    prompt: str
    agent_name: str = "explore"
    model_spec: str | None = None
    max_steps: int | None = None
    context_window: int | None = None
    max_context_tokens: int | None = None
    compaction_target_tokens: int | None = None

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


class SwarmTaskResult(BaseModel):
    """Structured outcome and usage metrics for a single swarm worker."""

    task_id: str
    agent_name: str
    status: Literal["ok", "error"]
    output: str = ""
    error: str = ""
    requests: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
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
        sandbox_type: Literal["local", "docker"] = "local",
        docker_image: str = DEFAULT_DOCKER_IMAGE,
        traces_dir: Path | None = None,
        agent_factory: AgentFactory | None = None,
    ) -> None:
        self.default_model = default_model
        self.max_concurrency = max(1, max_concurrency)
        self.auto_approve = auto_approve
        self.container_mode = container_mode
        self.read_only = read_only
        self.max_steps_override = max_steps_override
        self.context_window_override = context_window_override
        self.compaction_target_override = compaction_target_override
        self.sandbox_type = sandbox_type
        self.docker_image = docker_image
        self.traces_dir = traces_dir
        self._agent_factory = agent_factory or self._default_agent_factory

    def _default_agent_factory(self, task: SwarmTask) -> CodingAgent:
        sandbox: SandboxBackend = (
            DockerSandbox(image=self.docker_image)
            if self.sandbox_type == "docker"
            else LocalSandbox(allow_outside_workspace=self.container_mode)
        )
        policy = PermissionPolicy(
            auto_approve=self.auto_approve,
            container_mode=self.container_mode,
        )
        effective_steps = (
            task.max_steps if task.max_steps is not None else self.max_steps_override
        )
        return build_agent_from_spec(
            task.agent_name,
            model_spec=task.model_spec or self.default_model,
            read_only_override=self.read_only,
            max_steps_override=effective_steps,
            policy=policy,
            approver=None,
            sandbox=sandbox,
            autonomous=True,
        )

    async def _run_one(
        self,
        task: SwarmTask,
        semaphore: asyncio.Semaphore,
    ) -> SwarmTaskResult:
        async with semaphore:
            start = time.monotonic()
            trace_file = (
                self.traces_dir / f"{task.id}.jsonl"
                if self.traces_dir is not None
                else None
            )
            tracer = TraceLogger(trace_file) if trace_file is not None else None

            agent: CodingAgent | None = None
            try:
                agent = self._agent_factory(task)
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
                runner = HarnessRunner(
                    agent,
                    max_context_tokens=task.max_context_tokens,
                    context_window=effective_window,
                    compaction_target_tokens=effective_target,
                )

                reply: AssistantReply | None = None
                errors: list[str] = []
                err_in = err_out = err_cache = err_req = 0

                async for event in runner.run_turn(task.prompt):
                    if tracer is not None:
                        tracer.log_event(event)
                    if isinstance(event, AssistantReply):
                        reply = event
                    elif isinstance(event, RunError):
                        errors.append(event.message)
                        err_in = max(err_in, event.input_tokens)
                        err_out = max(err_out, event.output_tokens)
                        err_cache = max(err_cache, event.cache_read_tokens)
                        err_req = max(err_req, event.requests)

                elapsed = round(time.monotonic() - start, 3)
                if errors or reply is None:
                    return SwarmTaskResult(
                        task_id=task.id,
                        agent_name=task.agent_name,
                        status="error",
                        error="; ".join(errors) or "No reply produced.",
                        requests=err_req,
                        input_tokens=err_in,
                        output_tokens=err_out,
                        cache_read_tokens=err_cache,
                        duration_seconds=elapsed,
                        trace_path=str(trace_file) if trace_file else None,
                    )

                return SwarmTaskResult(
                    task_id=task.id,
                    agent_name=task.agent_name,
                    status="ok",
                    output=reply.text,
                    requests=reply.requests,
                    input_tokens=reply.input_tokens,
                    output_tokens=reply.output_tokens,
                    cache_read_tokens=reply.cache_read_tokens,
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
                if agent is not None:
                    agent.close()

    async def run_all(self, tasks: list[SwarmTask]) -> SwarmReport:
        """Execute all tasks concurrently (up to max_concurrency) and return a SwarmReport."""
        _ensure_unique_ids(tasks)
        semaphore = asyncio.Semaphore(self.max_concurrency)
        results = await asyncio.gather(
            *(self._run_one(task, semaphore) for task in tasks)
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
