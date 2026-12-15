import asyncio
import json
import re
import subprocess
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from maverick_harness.agent.factory import DEFAULT_MODEL, check_ollama_context_mismatch
from maverick_harness.context.compaction import HistorySummarizer
from maverick_harness.evals.workspace import (
    EvalIsolation,
    cleanup_workspace_snapshot,
    create_eval_base_dir,
    create_workspace_snapshot,
    normalize_eval_isolation,
)
from maverick_harness.harness.swarm import (
    SAFE_TASK_ID_RE,
    AgentFactory,
    SwarmRunner,
    SwarmTask,
    SwarmTaskResult,
)
from maverick_harness.permissions.policy import build_policy
from maverick_harness.sandbox.docker import DEFAULT_DOCKER_IMAGE


class EvalCase(BaseModel):
    """One declarative evaluation task with composable deterministic checks.

    Note: `verify_command` runs on the host workspace (outside Docker sandboxes);
    only use trusted eval suites.
    """

    id: str
    prompt: str
    turns: list[str] = Field(default_factory=list)
    agent_name: str = "explore"
    model_spec: str | None = None
    max_steps: int | None = None
    context_window: int | None = None
    max_context_tokens: int | None = None
    compaction_target_tokens: int | None = None
    trace_summaries: bool = False
    min_compactions: int = 0
    must_call_tools: list[str] = Field(default_factory=list)
    must_not_call_tools: list[str] = Field(default_factory=list)
    must_contain: list[str] = Field(default_factory=list)
    must_not_contain: list[str] = Field(default_factory=list)
    regex_match: list[str] = Field(default_factory=list)
    expected_files: list[str] = Field(default_factory=list)
    verify_command: str | None = None
    setup_files: dict[str, str] = Field(default_factory=dict)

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
                f"Invalid eval case id '{value}': must match [A-Za-z0-9._-]+ and cannot contain '..' or path separators."
            )
        return value

    @field_validator("regex_match")
    @classmethod
    def _validate_regexes(cls, patterns: list[str]) -> list[str]:
        for pattern in patterns:
            try:
                re.compile(pattern)
            except re.error as e:
                raise ValueError(f"Invalid regex '{pattern}': {e}") from e
        return patterns


class CheckResult(BaseModel):
    """Outcome of a single grader assertion."""

    name: str
    passed: bool
    detail: str = ""


class EvalCaseResult(BaseModel):
    """Combined execution + grading outcome for one EvalCase."""

    case_id: str
    model_spec: str
    passed: bool
    score: float
    checks: list[CheckResult]
    task_result: SwarmTaskResult
    workspace_path: str | None = None


class EvalReport(BaseModel):
    """Aggregated evaluation scorecard across an entire suite."""

    suite_name: str
    model_spec: str
    results: list[EvalCaseResult]
    warnings: list[str] = Field(default_factory=list)
    policy_rules: list[str] = Field(default_factory=list)

    @property
    def total(self) -> int:
        return len(self.results)

    @property
    def passed_count(self) -> int:
        return sum(1 for r in self.results if r.passed)

    @property
    def pass_rate(self) -> float:
        return (self.passed_count / self.total) if self.total else 0.0

    @property
    def mean_score(self) -> float:
        return (sum(r.score for r in self.results) / self.total) if self.total else 0.0

    @property
    def total_requests(self) -> int:
        return sum(r.task_result.requests for r in self.results)

    @property
    def total_input_tokens(self) -> int:
        return sum(r.task_result.input_tokens for r in self.results)

    @property
    def total_output_tokens(self) -> int:
        return sum(r.task_result.output_tokens for r in self.results)

    @property
    def total_cache_read_tokens(self) -> int:
        return sum(r.task_result.cache_read_tokens for r in self.results)


CustomGrader = Callable[[EvalCase, SwarmTaskResult], list[CheckResult]]


def grade_case(
    case: EvalCase,
    result: SwarmTaskResult,
    *,
    default_model: str = DEFAULT_MODEL,
    workspace: Path | None = None,
    custom_grader: CustomGrader | None = None,
) -> EvalCaseResult:
    """Grade one SwarmTaskResult against an EvalCase's deterministic checks."""
    root = (workspace or Path.cwd()).resolve()
    checks: list[CheckResult] = []
    output_lower = result.output.lower()

    checks.append(
        CheckResult(
            name="worker_ok",
            passed=result.status == "ok",
            detail="" if result.status == "ok" else result.error,
        )
    )

    for needle in case.must_contain:
        ok = needle.lower() in output_lower
        checks.append(
            CheckResult(
                name=f"must_contain:{needle}",
                passed=ok,
                detail="" if ok else f"Missing expected substring '{needle}'",
            )
        )

    for forbidden in case.must_not_contain:
        ok = forbidden.lower() not in output_lower
        checks.append(
            CheckResult(
                name=f"must_not_contain:{forbidden}",
                passed=ok,
                detail="" if ok else f"Found forbidden substring '{forbidden}'",
            )
        )

    for pattern in case.regex_match:
        try:
            ok = bool(re.search(pattern, result.output))
            detail = "" if ok else f"Regex did not match: {pattern}"
        except re.error as e:
            ok = False
            detail = f"Invalid regex '{pattern}': {e}"
        checks.append(CheckResult(name=f"regex:{pattern}", passed=ok, detail=detail))

    for rel_path in case.expected_files:
        target = (root / rel_path).resolve()
        if not target.is_relative_to(root):
            checks.append(
                CheckResult(
                    name=f"file_exists:{rel_path}",
                    passed=False,
                    detail=f"Expected file path escapes workspace: {rel_path}",
                )
            )
            continue
        ok = target.exists()
        checks.append(
            CheckResult(
                name=f"file_exists:{rel_path}",
                passed=ok,
                detail="" if ok else f"Expected file not found: {rel_path}",
            )
        )

    if case.verify_command:
        try:
            proc = subprocess.run(
                case.verify_command,
                shell=True,
                cwd=root,
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            ok = proc.returncode == 0
            detail = (
                ""
                if ok
                else f"exit={proc.returncode}: {(proc.stderr or proc.stdout)[:200]}"
            )
        except subprocess.TimeoutExpired:
            ok = False
            detail = "verify_command timed out after 60s"
        except OSError as e:
            ok = False
            detail = f"verify_command failed: {e}"
        checks.append(CheckResult(name="verify_command", passed=ok, detail=detail))

    if case.min_compactions > 0:
        ok = result.compactions >= case.min_compactions
        checks.append(
            CheckResult(
                name=f"min_compactions:{case.min_compactions}",
                passed=ok,
                detail=(
                    ""
                    if ok
                    else f"Expected at least {case.min_compactions} compaction(s), got {result.compactions}"
                ),
            )
        )

    for tool in case.must_call_tools:
        ok = tool in result.tool_calls
        checks.append(
            CheckResult(
                name=f"must_call_tool:{tool}",
                passed=ok,
                detail="" if ok else f"Expected tool '{tool}' to be called",
            )
        )

    for tool in case.must_not_call_tools:
        ok = tool not in result.tool_calls
        checks.append(
            CheckResult(
                name=f"must_not_call_tool:{tool}",
                passed=ok,
                detail="" if ok else f"Forbidden tool '{tool}' was called",
            )
        )

    if custom_grader is not None:
        checks.extend(custom_grader(case, result))

    passed_checks = sum(1 for c in checks if c.passed)
    score = round(passed_checks / len(checks), 4) if checks else 0.0
    passed = all(c.passed for c in checks)

    return EvalCaseResult(
        case_id=case.id,
        model_spec=case.model_spec or default_model,
        passed=passed,
        score=score,
        checks=checks,
        task_result=result,
    )


def load_eval_suite(path: Path) -> list[EvalCase]:
    """Load and validate a JSON array of EvalCase objects (safe unique IDs & valid regexes)."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise TypeError(
            f"Expected a JSON list of eval cases in {path}, got {type(raw).__name__}."
        )
    cases = [EvalCase.model_validate(item) for item in raw]
    seen: set[str] = set()
    for c in cases:
        if c.id in seen:
            raise ValueError(f"Duplicate eval case id: '{c.id}'")
        seen.add(c.id)
    return cases


class EvalRunner:
    """Executes an EvalCase suite via SwarmRunner and grades every result."""

    def __init__(
        self,
        *,
        suite_name: str = "maverick-evals",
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
        traces_dir: Path | None = None,
        workspace: Path | None = None,
        agent_factory: AgentFactory | None = None,
        custom_grader: CustomGrader | None = None,
        mcp_config_path: Path | None = None,
        mcp_enabled: bool = True,
        mcp_client_overrides: Mapping[str, Any] | None = None,
        isolation: EvalIsolation = "copy",
        keep_workspaces: bool = False,
        include_user_policy: bool = False,
    ) -> None:
        self.suite_name = suite_name
        self.default_model = default_model
        self.workspace = workspace
        self.custom_grader = custom_grader
        self.isolation: EvalIsolation = normalize_eval_isolation(isolation)
        self.keep_workspaces = keep_workspaces
        self.include_user_policy = include_user_policy
        self._swarm = SwarmRunner(
            default_model=default_model,
            max_concurrency=max_concurrency,
            auto_approve=auto_approve,
            container_mode=container_mode,
            read_only=read_only,
            max_steps_override=max_steps_override,
            context_window_override=context_window_override,
            compaction_target_override=compaction_target_override,
            summarizer_override=summarizer_override,
            trace_summaries_override=trace_summaries_override,
            sandbox_type=sandbox_type,
            docker_image=docker_image,
            workspace_root=workspace,
            traces_dir=traces_dir,
            agent_factory=agent_factory,
            mcp_config_path=mcp_config_path,
            mcp_enabled=mcp_enabled,
            mcp_client_overrides=mcp_client_overrides,
            load_user_policy=include_user_policy,
            load_policy_plugins=include_user_policy,
        )

    @staticmethod
    def _to_swarm_task(case: EvalCase) -> SwarmTask:
        return SwarmTask(
            id=case.id,
            prompt=case.prompt,
            turns=case.turns,
            agent_name=case.agent_name,
            model_spec=case.model_spec,
            max_steps=case.max_steps,
            context_window=case.context_window,
            max_context_tokens=case.max_context_tokens,
            compaction_target_tokens=case.compaction_target_tokens,
            trace_summaries=case.trace_summaries,
        )

    async def _run_isolated_cases(self, cases: list[EvalCase]) -> list[EvalCaseResult]:
        if not cases:
            return []
        source_root = self._swarm.workspace_root
        base_dir = await asyncio.to_thread(create_eval_base_dir, self.suite_name)
        semaphore = asyncio.Semaphore(self._swarm.max_concurrency)

        async def _run_one_case(case: EvalCase) -> EvalCaseResult:
            async with semaphore:
                snapshot_path: Path | None = None
                try:
                    snapshot_path = await asyncio.to_thread(
                        create_workspace_snapshot,
                        source_root,
                        base_dir=base_dir,
                        case_id=case.id,
                        setup_files=case.setup_files or None,
                    )
                except Exception as e:  # noqa: BLE001
                    err_msg = str(e)
                    return EvalCaseResult(
                        case_id=case.id,
                        model_spec=case.model_spec or self.default_model,
                        passed=False,
                        score=0.0,
                        checks=[
                            CheckResult(
                                name="workspace_snapshot",
                                passed=False,
                                detail=err_msg,
                            )
                        ],
                        task_result=SwarmTaskResult(
                            task_id=case.id,
                            agent_name=case.agent_name,
                            status="error",
                            error=err_msg,
                        ),
                        workspace_path=None,
                    )

                try:
                    task = self._to_swarm_task(case)
                    one_report = await self._swarm.run_all(
                        [task], task_workspaces={task.id: snapshot_path}
                    )
                    task_res = one_report.results[0]
                    graded = await asyncio.to_thread(
                        grade_case,
                        case,
                        task_res,
                        default_model=self.default_model,
                        workspace=snapshot_path,
                        custom_grader=self.custom_grader,
                    )
                    if self.keep_workspaces:
                        graded.workspace_path = str(snapshot_path)
                    return graded
                finally:
                    if not self.keep_workspaces and snapshot_path is not None:
                        await asyncio.to_thread(
                            cleanup_workspace_snapshot, snapshot_path
                        )

        try:
            return list(await asyncio.gather(*(_run_one_case(c) for c in cases)))
        finally:
            if not self.keep_workspaces or (
                base_dir.exists() and not any(base_dir.iterdir())
            ):
                await asyncio.to_thread(cleanup_workspace_snapshot, base_dir)

    async def run(self, cases: list[EvalCase]) -> EvalReport:
        """Run all eval cases in parallel and return a graded EvalReport."""
        seen: set[str] = set()
        for c in cases:
            if c.id in seen:
                raise ValueError(f"Duplicate eval case id: '{c.id}'")
            seen.add(c.id)

        if self.isolation == "copy":
            graded = await self._run_isolated_cases(cases)
        else:
            swarm_tasks = [self._to_swarm_task(c) for c in cases]
            swarm_report = await self._swarm.run_all(swarm_tasks)
            graded = [
                grade_case(
                    case,
                    task_res,
                    default_model=self.default_model,
                    workspace=self.workspace,
                    custom_grader=self.custom_grader,
                )
                for case, task_res in zip(cases, swarm_report.results, strict=True)
            ]
        used_models = {r.model_spec for r in graded}
        report_model = (
            (next(iter(used_models)) if len(used_models) == 1 else "mixed")
            if used_models
            else self.default_model
        )

        warnings: list[str] = []
        for mspec in sorted(used_models or {self.default_model}):
            w = check_ollama_context_mismatch(
                mspec, context_window=self._swarm.context_window_override
            )
            if w and w not in warnings:
                warnings.append(w)

        probe_policy = build_policy(
            auto_approve=self._swarm.auto_approve,
            container_mode=self._swarm.container_mode,
            workspace_root=self._swarm.workspace_root,
            load_user_file=self.include_user_policy,
            load_plugins=self.include_user_policy,
        )
        policy_rules = [
            f"{ev.name} [{ev.origin}]: {ev.detail}"
            if ev.detail
            else f"{ev.name} [{ev.origin}]"
            for ev in probe_policy.evaluators
        ]
        for pw in probe_policy.warnings:
            if pw not in warnings:
                warnings.append(pw)

        return EvalReport(
            suite_name=self.suite_name,
            model_spec=report_model,
            results=graded,
            warnings=warnings,
            policy_rules=policy_rules,
        )
