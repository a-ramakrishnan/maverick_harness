import asyncio
import csv
import io
import json
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
import webbrowser
from contextlib import aclosing, suppress
from dataclasses import replace as dataclass_replace
from pathlib import Path
from typing import Literal, cast

import click
from click.core import ParameterSource
from rich.console import Console
from rich.markup import escape as rich_escape
from rich.table import Table

from maverick_harness.agent.capabilities import (
    ModelCapabilities,
    build_pool_capabilities,
    format_cap_flag,
)
from maverick_harness.agent.factory import (
    DEFAULT_ANTHROPIC_MODEL,
    DEFAULT_MODEL,
    DEFAULT_OPENROUTER_MODEL,
    GLOBAL_PROVIDER_HEALTH,
    NO_MODEL_AVAILABLE_ERROR,
    ModelPool,
    build_model_pool,
    check_ollama_context_mismatch,
    check_ollama_model_ready,
    default_user_env_path,
    detect_local_lmstudio_models,
    detect_local_ollama_models,
    detect_ollama_running_models,
    load_harness_env,
    mask_secret,
    save_env_key,
)
from maverick_harness.agent.pricing import load_price_table
from maverick_harness.agent.routing import (
    CapabilityRequirement,
    load_models_config,
    resolve_all_roles,
    resolve_role_model,
)
from maverick_harness.agent.summarizer import make_llm_summarizer
from maverick_harness.agents.delegate import build_agent_from_spec
from maverick_harness.agents.workers import load_worker_catalog, unknown_worker_tools
from maverick_harness.context.compaction import (
    HistorySummarizer,
    make_tiktoken_counter,
    set_token_counter,
)
from maverick_harness.context.output_store import (
    DEFAULT_RETENTION_DAYS,
    VALID_SURFACES,
    default_outputs_dir,
    delete_session_outputs,
    prune_old_output_dirs,
    session_outputs_dir,
    summarize_outputs,
)
from maverick_harness.evals.mine import (
    DEFAULT_MINED_SUITE,
    DuplicateEvalCaseError,
    append_case_to_suite,
    load_setup_file_args,
    mine_trace_file,
    resolve_trace_input,
    serialize_eval_case,
)
from maverick_harness.evals.replay import (
    analyze_trace,
    diff_consecutive_trace_summaries,
    format_trace_summaries,
    load_trace,
)
from maverick_harness.evals.runner import (
    DEFAULT_EVAL_TRIALS,
    MAX_EVAL_TRIALS,
    EvalKindFilter,
    EvalRunner,
    filter_cases_by_kind,
    format_cost_usd,
    format_duration_seconds,
    load_eval_suite,
)
from maverick_harness.evals.workspace import EvalIsolation
from maverick_harness.harness.budget import (
    EXIT_CODE_BUDGET_EXCEEDED,
    BudgetTracker,
    format_usd,
    load_budget_config,
)
from maverick_harness.harness.cache import (
    default_user_config_path,
    format_cache_hit_pct,
    project_config_path,
    resolve_cache_ttl,
    resolve_resumed_system_prompt,
)
from maverick_harness.harness.events import (
    AssistantReply,
    BudgetWarning,
    CacheBreak,
    ContextCompacted,
    ModelSwitch,
    ProviderUnavailable,
    RunError,
    SleepStarted,
    ToolCallStarted,
    VerifyFinished,
    VerifyStarted,
)
from maverick_harness.harness.interaction import EXIT_CODE_AWAITING_INPUT
from maverick_harness.harness.runner import HarnessRunner
from maverick_harness.harness.swarm import SwarmRunner, load_swarm_tasks
from maverick_harness.harness.trace import (
    TraceLogger,
    default_eval_traces_dir,
    default_trace_path,
    find_latest_trace,
)
from maverick_harness.harness.verify import (
    DEFAULT_VERIFY_MAX_FIX_ATTEMPTS,
    DEFAULT_VERIFY_TIMEOUT_SECONDS,
    VerifyConfigError,
    VerifyFingerprintMismatchError,
    build_flag_verify_config,
    format_verify_status_line,
    format_verify_toml,
    load_verify_toml,
    record_verify_approval,
    resolve_verify_config,
    revoke_verify_approval,
    run_verify_command,
    suggest_verify_command,
    verify_config_path,
)
from maverick_harness.lsp import (
    INSTALL_HINTS,
    SUPPORTED_LANGUAGES,
    LspApprovalFingerprintMismatchError,
    LspApprovalState,
    approval_state_for_workspace,
    build_project_lsp_approval_info,
    build_project_lsp_approval_summary,
    default_lsp_approvals_path,
    discover_project_lsp_artifacts,
    load_lsp_config,
    record_lsp_approval,
    resolve_lsp_server,
    revoke_lsp_approval,
)
from maverick_harness.mcp.approval import (
    ApprovalFingerprintMismatchError,
    ApprovalState,
    approval_state,
    approval_state_for_config,
    build_project_approval_summary,
    list_project_approvals,
    record_project_approval,
    revoke_project_approval,
)
from maverick_harness.mcp.config import (
    McpConfigLoadResult,
    default_user_mcp_config_path,
    format_mcp_config_warnings,
    project_mcp_config_path,
    resolve_mcp_config,
)
from maverick_harness.mcp.session import (
    McpServerStatus,
    McpSession,
    format_mcp_status,
)
from maverick_harness.permissions.evaluators import format_policy_status
from maverick_harness.permissions.policy import PermissionMode, build_policy
from maverick_harness.permissions.provenance import (
    ProvenanceCheckSetting,
    ProvenanceStore,
    ProvenanceTracker,
    default_provenance_db_path,
)
from maverick_harness.sandbox.base import SandboxBackend
from maverick_harness.sandbox.docker import DEFAULT_DOCKER_IMAGE, DockerSandbox
from maverick_harness.sandbox.local import LocalSandbox
from maverick_harness.store.sessions import StoredSession
from maverick_harness.store.tui_sessions import (
    DamagedSessionError,
    SessionInUseError,
    SessionLookupError,
    TuiSessionLock,
    TuiSessionManager,
    default_tui_sessions_db_path,
    load_session_history,
    restore_history_onto_agent,
    safe_restore_mode,
    snapshot_agent_session,
)
from maverick_harness.telemetry import (
    DEFAULT_QUERY_TIMEOUT_SECONDS,
    MAX_QUERY_ROWS,
    QueryTimeoutError,
    UnsafeQueryError,
    describe_schema,
    ensure_issues_current,
    format_turn_issues_note,
    generate_report,
    get_telemetry_status,
    index_and_check_trace_safe,
    load_checks,
    rebuild_index,
    refresh_index,
    run_readonly_query,
)
from maverick_harness.telemetry.store import (
    get_session_usage_totals,
    list_unpriced_models_seen,
)
from maverick_harness.tools.web import detect_web_search_backend
from maverick_harness.tui.app import make_terminal_approver, run_tui


async def _run_headless(
    runner: HarnessRunner,
    prompt: str,
    trace_path: Path | None = None,
    *,
    stats: dict[str, int] | None = None,
    telemetry_db_path: Path | None = None,
) -> int:
    """Execute one non-interactive turn (ideal for benchmarks & CI). Returns exit code."""
    tracer = TraceLogger(trace_path) if trace_path else None
    if not runner.surface:
        runner.surface = "cli"
    if not runner.session_id and trace_path is not None:
        runner.session_id = trace_path.stem
    exit_code = 0

    try:
        async with aclosing(runner.run_turn(prompt)) as turn_events:
            async for event in turn_events:
                if tracer:
                    tracer.log_event(event)

                if isinstance(event, ToolCallStarted):
                    click.echo(f"[tool] {event.tool_name} {event.args}", err=True)
                elif isinstance(event, VerifyStarted):
                    click.echo(
                        f"[verify] running (attempt {event.attempt}): {event.command}",
                        err=True,
                    )
                elif isinstance(event, VerifyFinished):
                    detail = ""
                    if event.output_preview and event.status in {
                        "not_approved",
                        "skipped_missing_tool",
                        "skipped_no_changes",
                    }:
                        first_line = event.output_preview.splitlines()[0].strip()
                        if first_line:
                            detail = f" — {first_line}"
                    click.echo(
                        f"[verify] {event.status} (exit={event.exit_code}, {event.duration_ms}ms){detail}",
                        err=True,
                    )
                elif isinstance(event, BudgetWarning):
                    click.echo(f"[budget] {event.message}", err=True)
                elif isinstance(event, CacheBreak):
                    from maverick_harness.harness.cache import is_local_model

                    if event.reason == "unknown" and is_local_model(event.model_spec):
                        click.echo(f"[cache] note: {event.detail}", err=True)
                    else:
                        click.echo(
                            f"[cache] break ({event.reason}): {event.detail}",
                            err=True,
                        )
                elif isinstance(event, ProviderUnavailable):
                    click.echo(
                        f"[provider] {event.provider} {event.action}: {event.reason}",
                        err=True,
                    )
                elif isinstance(event, ModelSwitch):
                    reason_txt = event.detail or event.reason
                    click.echo(
                        f"[model] {event.from_model} \u2192 {event.to_model}: {reason_txt}",
                        err=True,
                    )
                elif isinstance(event, SleepStarted):
                    reason_note = f" ({event.reason})" if event.reason else ""
                    click.echo(
                        f"[sleep] waiting {round(event.seconds)}s{reason_note}",
                        err=True,
                    )
                elif isinstance(event, ContextCompacted):
                    if stats is not None:
                        stats["compactions"] = stats.get("compactions", 0) + 1
                    if event.note:
                        click.echo(f"[context] {event.note}", err=True)
                elif isinstance(event, AssistantReply):
                    if stats is not None:
                        stats["turns"] = stats.get("turns", 0) + 1
                        stats["input_tokens"] = (
                            stats.get("input_tokens", 0) + event.input_tokens
                        )
                        stats["output_tokens"] = (
                            stats.get("output_tokens", 0) + event.output_tokens
                        )
                        stats["cache_read_tokens"] = (
                            stats.get("cache_read_tokens", 0) + event.cache_read_tokens
                        )
                        stats["requests"] = stats.get("requests", 0) + event.requests
                    click.echo(event.text)
                    if event.awaiting_input:
                        exit_code = EXIT_CODE_AWAITING_INPUT
                    verify_note = (
                        f" verify={event.verify_status}" if event.verify_status else ""
                    )
                    cost_note = (
                        f" cost={format_usd(event.cost_usd)}"
                        if event.cost_usd is not None
                        else ""
                    )
                    sess_note = (
                        f" session={format_usd(event.session_cost_usd)}"
                        if event.session_cost_usd is not None
                        else ""
                    )
                    cache_pct = format_cache_hit_pct(
                        event.input_tokens,
                        event.cache_read_tokens,
                        cache_write_tokens=event.cache_write_tokens,
                        model_spec=event.model_spec or runner.agent.model_spec,
                    )
                    click.echo(
                        f"[usage] steps={event.requests} "
                        f"in={event.input_tokens} out={event.output_tokens} "
                        f"cache={cache_pct}"
                        f"{cost_note}{sess_note}{verify_note}",
                        err=True,
                    )
                elif isinstance(event, RunError):
                    click.echo(f"[error] {event.message}", err=True)
                    exit_code = (
                        EXIT_CODE_BUDGET_EXCEEDED
                        if event.kind == "budget_exceeded"
                        else 1
                    )
    finally:
        if tracer is not None:
            turn_issues = await asyncio.to_thread(
                index_and_check_trace_safe,
                tracer.path,
                db_path=telemetry_db_path,
                workspace_root=runner.agent.workspace_root,
            )
            note = format_turn_issues_note(turn_issues)
            if note:
                click.echo(f"[checks] {note}", err=True)

    return exit_code


async def _run_swarm_cli(
    *,
    swarm_file: Path,
    model: str,
    concurrency: int,
    read_only: bool,
    max_steps: int | None,
    context_window: int | None,
    compaction_target: int | None,
    summarizer: HistorySummarizer | None,
    trace_summaries: bool,
    auto_approve: bool,
    container_mode: bool,
    sandbox_type: Literal["local", "docker"],
    docker_image: str,
    traces_dir: Path | None,
    swarm_output: Path | None,
    console: Console,
    mcp_config_path: Path | None = None,
    mcp_enabled: bool = True,
    cache_ttl: str | None = None,
) -> int:
    """Run a batch of SwarmTasks concurrently and render a Rich summary table."""
    try:
        tasks = load_swarm_tasks(swarm_file)
    except (ValueError, TypeError, OSError) as e:
        click.echo(f"[error] Invalid swarm file '{swarm_file}': {e}", err=True)
        return 1

    console.print(
        f"[bold cyan]Starting Maverick Swarm:[/bold cyan] "
        f"{len(tasks)} task(s) • concurrency={concurrency} • "
        f"sandbox={sandbox_type} • model={model}"
    )

    mutating_count = sum(1 for t in tasks if t.agent_name == "build")
    if mutating_count > 1 and not read_only and concurrency > 1:
        console.print(
            "[yellow]Warning: multiple 'build' tasks share one workspace when concurrency > 1 "
            "(including with --sandbox docker, which mounts the same workspace directory); "
            "use --concurrency 1 or read-only agents to avoid file clashes.[/yellow]"
        )

    for warning in format_mcp_config_warnings(
        resolve_mcp_config(
            workspace_root=Path.cwd(),
            mcp_config_path=mcp_config_path,
            mcp_enabled=mcp_enabled,
        )
    ):
        click.echo(f"[warning] {warning}", err=True)

    swarm = SwarmRunner(
        default_model=model,
        max_concurrency=concurrency,
        auto_approve=auto_approve,
        container_mode=container_mode,
        read_only=read_only,
        max_steps_override=max_steps,
        context_window_override=context_window,
        compaction_target_override=compaction_target,
        summarizer_override=summarizer,
        trace_summaries_override=trace_summaries,
        sandbox_type=sandbox_type,
        docker_image=docker_image,
        traces_dir=traces_dir,
        mcp_config_path=mcp_config_path,
        mcp_enabled=mcp_enabled,
        cache_ttl=cache_ttl,
    )
    report = await swarm.run_all(tasks)

    table = Table(title="Maverick Swarm Report")
    table.add_column("Task ID", style="bold")
    table.add_column("Agent")
    table.add_column("Status")
    table.add_column("Steps", justify="right")
    table.add_column("Tokens (in/out)", justify="right")
    table.add_column("Time", justify="right")
    table.add_column("Preview")

    for r in report.results:
        status_cell = "[green]ok[/green]" if r.status == "ok" else "[red]error[/red]"
        raw_preview = r.output if r.status == "ok" else r.error
        preview = raw_preview.replace("\n", " ")[:60]
        table.add_row(
            r.task_id,
            r.agent_name,
            status_cell,
            str(r.requests),
            f"{r.input_tokens:,}/{r.output_tokens:,}",
            f"{r.duration_seconds:.1f}s",
            preview,
        )

    console.print(table)
    console.print(
        f"[dim]Summary: {report.succeeded}/{len(report.results)} succeeded • "
        f"total steps={report.total_requests} • "
        f"tokens={report.total_input_tokens:,} in "
        f"({report.total_cache_read_tokens:,} cached) / "
        f"{report.total_output_tokens:,} out[/dim]"
    )

    if swarm_output is not None:
        swarm_output.parent.mkdir(parents=True, exist_ok=True)
        swarm_output.write_text(report.model_dump_json(indent=2), encoding="utf-8")
        console.print(f"[dim]Full report written to {swarm_output}[/dim]")

    return 0 if report.failed == 0 else 1


async def _run_eval_cli(
    *,
    eval_file: Path,
    model: str,
    concurrency: int,
    read_only: bool,
    max_steps: int | None,
    context_window: int | None,
    compaction_target: int | None,
    summarizer: HistorySummarizer | None,
    trace_summaries: bool,
    auto_approve: bool,
    container_mode: bool,
    sandbox_type: Literal["local", "docker"],
    docker_image: str,
    traces_dir: Path | None,
    eval_output: Path | None,
    console: Console,
    mcp_config_path: Path | None = None,
    mcp_enabled: bool = True,
    eval_isolation: EvalIsolation = "copy",
    keep_eval_workspaces: bool = False,
    eval_include_user_policy: bool = False,
    eval_kind: EvalKindFilter = "all",
    eval_trials: int = DEFAULT_EVAL_TRIALS,
    eval_verify: str | None = None,
    max_suite_cost: float | None = None,
    cache_ttl: str | None = None,
) -> int:
    """Run a graded EvalCase suite concurrently and print a Rich Scorecard."""
    if eval_trials > 1 and eval_isolation != "copy":
        click.echo(
            "[error] --eval-trials > 1 requires --eval-isolation copy "
            "so each trial runs in a clean workspace.",
            err=True,
        )
        return 1

    try:
        all_cases = load_eval_suite(eval_file)
    except (ValueError, TypeError, OSError) as e:
        click.echo(f"[error] Invalid eval file '{eval_file}': {e}", err=True)
        return 1

    cases = filter_cases_by_kind(all_cases, eval_kind)
    kind_note = f" • kind={eval_kind}" if eval_kind != "all" else ""
    trials_note = f" • trials={eval_trials}" if eval_trials > 1 else ""
    console.print(
        f"[bold cyan]Running Maverick Eval Suite:[/bold cyan] "
        f"{eval_file.name} • {len(cases)} case(s){kind_note}{trials_note} • "
        f"concurrency={concurrency} • isolation={eval_isolation} • model={model}"
    )
    if not cases:
        console.print(
            f"[yellow]No cases matched --eval-kind {eval_kind} in {eval_file.name}.[/yellow]"
        )
        return 0
    ctx_warning = check_ollama_context_mismatch(model, context_window=context_window)
    if ctx_warning:
        console.print(f"[bold yellow]Warning:[/bold yellow] {ctx_warning}")

    for warning in format_mcp_config_warnings(
        resolve_mcp_config(
            workspace_root=Path.cwd(),
            mcp_config_path=mcp_config_path,
            mcp_enabled=mcp_enabled,
        )
    ):
        click.echo(f"[warning] {warning}", err=True)

    runner = EvalRunner(
        suite_name=eval_file.stem,
        default_model=model,
        max_concurrency=concurrency,
        auto_approve=auto_approve,
        container_mode=container_mode,
        read_only=read_only,
        max_steps_override=max_steps,
        context_window_override=context_window,
        compaction_target_override=compaction_target,
        summarizer_override=summarizer,
        trace_summaries_override=trace_summaries,
        sandbox_type=sandbox_type,
        docker_image=docker_image,
        traces_dir=traces_dir,
        mcp_config_path=mcp_config_path,
        mcp_enabled=mcp_enabled,
        isolation=eval_isolation,
        keep_workspaces=keep_eval_workspaces,
        include_user_policy=eval_include_user_policy,
        trials=eval_trials,
        verify_command=eval_verify,
        max_suite_cost_usd=max_suite_cost,
        cache_ttl=cache_ttl,
    )
    report = await runner.run(cases)

    table = Table(title=f"Eval Scorecard — {report.suite_name}")
    table.add_column("Case ID", style="bold", no_wrap=True)
    table.add_column("Kind")
    table.add_column("Pass", no_wrap=True)
    if report.trials > 1:
        table.add_column("Trials", justify="right")
    table.add_column("Score", justify="right")
    table.add_column("Steps", justify="right")
    table.add_column("Tools", justify="right")
    table.add_column("Repeats", justify="right")
    table.add_column("Verify")
    table.add_column("Todos", justify="right")
    table.add_column("Recall", justify="right")
    table.add_column("Outputs", justify="right")
    table.add_column("Issues", justify="right")
    table.add_column("Tokens (in/out)", justify="right")
    table.add_column("Time", justify="right")
    table.add_column("Cost", justify="right")
    table.add_column("Failed Checks")

    for r in report.results:
        kind_cell = (
            "[magenta]regression[/magenta]"
            if r.kind == "regression"
            else "[dim]capability[/dim]"
        )
        if r.skipped_budget:
            pass_cell = "[yellow]not run (budget)[/yellow]"
        elif r.model_unavailable:
            pass_cell = "[yellow]MODEL UNAVAILABLE[/yellow]"
        elif r.passed:
            pass_cell = "[green]PASS[/green]"
        elif r.kind == "regression":
            pass_cell = "[bold red]REGRESSION BROKEN[/bold red]"
        else:
            pass_cell = "[red]FAIL[/red]"
        if r.verify_status:
            fix_suffix = f" (+{r.verify_fixes} fix)" if r.verify_fixes > 0 else ""
            if r.verify_status == "passed":
                verify_cell = f"[green]passed{fix_suffix}[/green]"
            elif r.verify_status in {"verify_failed", "failed", "timeout", "error"}:
                verify_cell = f"[red]{rich_escape(r.verify_status)}[/red]"
            else:
                verify_cell = f"[dim]{rich_escape(r.verify_status)}[/dim]"
        else:
            verify_cell = "-"
        if r.todos_created > 0:
            if r.completed_but_verify_failed:
                todo_cell = f"[red]{r.todos_completed}/{r.todos_created} !verify[/red]"
            elif r.todos_open_at_end == 0:
                todo_cell = f"[green]{r.todos_completed}/{r.todos_created}[/green]"
            else:
                todo_cell = (
                    f"[yellow]{r.todos_completed}/{r.todos_created} "
                    f"({r.todos_open_at_end} open)[/yellow]"
                )
        else:
            todo_cell = "-"
        if r.recall_calls > 0:
            if r.recall_misses > 0:
                recall_cell = f"[red]{r.recall_calls} ({r.recall_misses} miss)[/red]"
            else:
                recall_cell = f"[green]{r.recall_calls}[/green]"
        else:
            recall_cell = "-"
        outputs_cell = _format_bytes(r.outputs_bytes) if r.outputs_bytes > 0 else "-"
        iss_err = r.issue_counts.get("error", 0)
        iss_warn = r.issue_counts.get("warn", 0)
        iss_info = r.issue_counts.get("info", 0)
        iss_bits: list[str] = []
        if iss_err:
            iss_bits.append(f"[red]{iss_err}E[/red]")
        if iss_warn:
            iss_bits.append(f"[yellow]{iss_warn}W[/yellow]")
        if iss_info:
            iss_bits.append(f"[dim]{iss_info}I[/dim]")
        issues_cell = " ".join(iss_bits) if iss_bits else "-"
        failed = ", ".join(c.name for c in r.checks if not c.passed) or "-"
        row: list[str] = [r.case_id, kind_cell, pass_cell]
        if report.trials > 1:
            row.append(f"{r.trials_passed}/{r.trials_total}")
        row.extend(
            [
                f"{r.score:.2f}",
                str(r.steps),
                str(r.tool_calls),
                str(r.repeated_calls),
                verify_cell,
                todo_cell,
                recall_cell,
                outputs_cell,
                issues_cell,
                f"{r.input_tokens:,}/{r.output_tokens:,}",
                format_duration_seconds(r.duration_seconds),
                format_cost_usd(r.cost_usd),
                failed[:60],
            ]
        )
        table.add_row(*row)

    console.print(table)
    if report.regression_broken:
        console.print(
            f"[bold red]REGRESSION BROKEN:[/bold red] "
            f"{report.regression_failed} of {report.regression_total} regression case(s) failed."
        )
    split_parts: list[str] = []
    if report.regression_total > 0:
        reg_style = "bold red" if report.regression_broken else "green"
        if report.trials > 1:
            split_parts.append(
                f"[{reg_style}]Regression: pass^{report.trials} "
                f"{report.regression_passed}/{report.regression_total} "
                f"({report.regression_pass_rate * 100:.1f}%), "
                f"pass@{report.trials} {report.regression_pass_at_k}/{report.regression_total} "
                f"({report.regression_pass_at_k_rate * 100:.1f}%)[/{reg_style}]"
            )
        else:
            split_parts.append(
                f"[{reg_style}]Regression: {report.regression_passed}/{report.regression_total} "
                f"({report.regression_pass_rate * 100:.1f}%)[/{reg_style}]"
            )
    if report.capability_total > 0:
        if report.trials > 1:
            split_parts.append(
                f"Capability: pass^{report.trials} "
                f"{report.capability_passed}/{report.capability_total} "
                f"({report.capability_pass_rate * 100:.1f}%), "
                f"pass@{report.trials} {report.capability_pass_at_k}/{report.capability_total} "
                f"({report.capability_pass_at_k_rate * 100:.1f}%)"
            )
        else:
            split_parts.append(
                f"Capability: {report.capability_passed}/{report.capability_total} "
                f"({report.capability_pass_rate * 100:.1f}%)"
            )
    if report.unavailable_count > 0:
        split_parts.append(
            f"[yellow]Model unavailable: {report.unavailable_count}/{report.total}[/yellow]"
        )
    if report.skipped_budget_count > 0:
        split_parts.append(
            f"[yellow]Not run (budget): {report.skipped_budget_count}/{report.total}[/yellow]"
        )
    split_line = f" • {' • '.join(split_parts)}" if split_parts else ""
    if report.trials > 1:
        headline = (
            f"[bold]pass^{report.trials}:[/bold] {report.pass_pow_k_rate * 100:.1f}% "
            f"({report.pass_pow_k_count}/{report.evaluated_total}) • "
            f"[bold]pass@{report.trials}:[/bold] {report.pass_at_k_rate * 100:.1f}% "
            f"({report.pass_at_k_count}/{report.evaluated_total})"
        )
    else:
        headline = (
            f"[bold]Pass rate:[/bold] {report.pass_rate * 100:.1f}% "
            f"({report.passed_count}/{report.evaluated_total})"
        )
    verify_summary = (
        f" • verify_runs={report.total_verify_runs} (fixes={report.total_verify_fixes})"
        if report.total_verify_runs > 0
        else ""
    )
    todo_summary = (
        f" • todos={report.total_todos_completed}/{report.total_todos_created}"
        + (
            f" (dropped={report.total_todo_dropped})"
            if report.total_todo_dropped > 0
            else ""
        )
        if report.total_todos_created > 0
        else ""
    )
    recall_summary = (
        f" • recalls={report.total_recall_calls} (misses={report.total_recall_misses})"
        if report.total_recall_calls > 0
        else ""
    )
    outputs_summary = (
        f" • outputs={_format_bytes(report.total_outputs_bytes)}"
        if report.total_outputs_bytes > 0
        else ""
    )
    console.print(
        f"{headline}{split_line} • "
        f"[bold]Mean score:[/bold] {report.mean_score:.2f} • "
        f"[bold]Time:[/bold] {format_duration_seconds(report.total_duration_seconds)} • "
        f"[bold]Cost:[/bold] {format_cost_usd(report.total_cost_usd)} • "
        f"[dim]tools={report.total_tool_calls} • repeats={report.total_repeated_calls}{verify_summary}{todo_summary}{recall_summary}{outputs_summary} • tokens={report.total_input_tokens:,} in "
        f"({report.total_cache_read_tokens:,} cached) / "
        f"{report.total_output_tokens:,} out[/dim]"
    )

    if report.traces_dir:
        console.print(f"[dim]Eval traces saved to {report.traces_dir}[/dim]")

    cases_with_decisions = [r for r in report.results if r.decisions]
    if cases_with_decisions:
        console.print("[bold]Permission decisions by case:[/bold]")
        for r in cases_with_decisions:
            summary = ", ".join(
                f"{d.tool_name}({d.risk_class or '?'})={d.outcome}[{d.source}]"
                for d in r.decisions
            )
            console.print(
                f"  [dim]{rich_escape(r.case_id)}:[/dim] {rich_escape(summary)}",
                soft_wrap=True,
            )

    if report.policy_rules:
        console.print("[bold]Policy rules loaded:[/bold]")
        for rule_line in report.policy_rules:
            console.print(f"  [dim]{rich_escape(rule_line)}[/dim]", soft_wrap=True)

    kept_workspaces = [
        (r.case_id, r.workspace_path)
        for r in report.results
        if r.workspace_path is not None
    ]
    if kept_workspaces:
        console.print("[bold]Kept eval workspaces:[/bold]")
        for case_id, ws_path in kept_workspaces:
            console.print(f"  [dim]{case_id}:[/dim] {ws_path}", soft_wrap=True)

    if eval_output is not None:
        eval_output.parent.mkdir(parents=True, exist_ok=True)
        eval_output.write_text(report.model_dump_json(indent=2), encoding="utf-8")
        console.print(f"[dim]Eval report written to {eval_output}[/dim]")

    return (
        0
        if report.evaluated_total > 0
        and report.passed_count == report.evaluated_total
        and report.unavailable_count == 0
        else 1
    )


def _resolve_startup_model(
    explicit_model: str | None,
    *,
    interactive: bool,
    console: Console,
    allow_empty: bool = False,
    workspace_root: Path | None = None,
) -> str:
    """Resolve the startup model: explicit flag -> [models].main -> available pool -> interactive."""
    load_harness_env()
    if explicit_model:
        return explicit_model

    ollama_models = detect_local_ollama_models()
    lmstudio_models = detect_local_lmstudio_models()
    pool = build_model_pool(
        ollama_models=ollama_models,
        lmstudio_models=lmstudio_models,
        load_env=False,
    )

    cfg = load_models_config(workspace_root or Path.cwd())
    for warn in cfg.warnings:
        click.echo(f"[warning] {warn}", err=True)

    pool_default = ""
    if "openai" in pool.models_by_provider:
        pool_default = DEFAULT_MODEL
    elif "anthropic" in pool.models_by_provider:
        pool_default = DEFAULT_ANTHROPIC_MODEL
    elif "openrouter" in pool.models_by_provider:
        pool_default = DEFAULT_OPENROUTER_MODEL

    local_default: str | None = (
        f"ollama:{ollama_models[0]}"
        if ollama_models
        else (f"lmstudio:{lmstudio_models[0]}" if lmstudio_models else None)
    )
    fallback_main = pool_default or local_default or ""

    if cfg.candidates_for_role("main") and not pool.is_empty:
        main_res = resolve_role_model(
            "main",
            pool=pool,
            main_model=fallback_main,
            config=cfg,
            req=CapabilityRequirement(requires_tools=True),
        )
        for skip in main_res.skipped:
            click.echo(f"[warning] Role 'main' {skip.format()}", err=True)
        if main_res.model_spec:
            return main_res.model_spec

    if pool_default:
        return pool_default

    if interactive:
        if local_default:
            local_label = "Local Ollama" if ollama_models else "Local LM Studio"
            console.print(
                f"[bold cyan]{local_label} detected:[/bold cyan] {local_default}\n"
                "[dim]No OpenAI, Anthropic, or OpenRouter API key found in environment/.env.[/dim]\n"
                f"  [1] Use {local_label.lower()} ({local_default}) [default]\n"
                "  [2] Enter OpenAI API key for this session\n"
                "  [3] Enter OpenRouter API key for this session\n"
                "  [4] Enter Anthropic API key for this session"
            )
            choice = console.input("[bold]Choose provider [1/2/3/4]: [/bold]").strip()
            if choice in {"", "1"}:
                return local_default
        else:
            console.print(
                "[bold yellow]No API key or running local Ollama / LM Studio server detected.[/bold yellow]\n"
                "  [1] Enter OpenAI API key for this session\n"
                "  [2] Enter OpenRouter API key for this session\n"
                "  [3] Enter Anthropic API key for this session\n"
                "  [4] Exit (or start Ollama / LM Studio locally and re-run)"
            )
            choice = console.input("[bold]Choose option [1/2/3/4]: [/bold]").strip()
            if choice == "1":
                choice = "2"
            elif choice == "2":
                choice = "3"
            elif choice == "3":
                choice = "4"
            else:
                raise click.ClickException(NO_MODEL_AVAILABLE_ERROR)

        if choice == "2":
            key = click.prompt("OPENAI_API_KEY", hide_input=True).strip()
            if not key:
                raise click.ClickException("No OPENAI_API_KEY entered.")
            os.environ["OPENAI_API_KEY"] = key
            GLOBAL_PROVIDER_HEALTH.clear_provider("openai")
            save_ans = (
                console.input(
                    f"[dim]Save OPENAI_API_KEY to {default_user_env_path()}? [y/N]: [/dim]"
                )
                .strip()
                .lower()
            )
            if save_ans in {"y", "yes"}:
                saved = save_env_key("OPENAI_API_KEY", key)
                console.print(f"[green]Saved to {saved} (mode 0600).[/green]")
            return DEFAULT_MODEL
        if choice == "3":
            key = click.prompt("OPENROUTER_API_KEY", hide_input=True).strip()
            if not key:
                raise click.ClickException("No OPENROUTER_API_KEY entered.")
            os.environ["OPENROUTER_API_KEY"] = key
            GLOBAL_PROVIDER_HEALTH.clear_provider("openrouter")
            save_ans = (
                console.input(
                    f"[dim]Save OPENROUTER_API_KEY to {default_user_env_path()}? [y/N]: [/dim]"
                )
                .strip()
                .lower()
            )
            if save_ans in {"y", "yes"}:
                saved = save_env_key("OPENROUTER_API_KEY", key)
                console.print(f"[green]Saved to {saved} (mode 0600).[/green]")
            return DEFAULT_OPENROUTER_MODEL
        if choice == "4":
            key = click.prompt("ANTHROPIC_API_KEY", hide_input=True).strip()
            if not key:
                raise click.ClickException("No ANTHROPIC_API_KEY entered.")
            os.environ["ANTHROPIC_API_KEY"] = key
            GLOBAL_PROVIDER_HEALTH.clear_provider("anthropic")
            save_ans = (
                console.input(
                    f"[dim]Save ANTHROPIC_API_KEY to {default_user_env_path()}? [y/N]: [/dim]"
                )
                .strip()
                .lower()
            )
            if save_ans in {"y", "yes"}:
                saved = save_env_key("ANTHROPIC_API_KEY", key)
                console.print(f"[green]Saved to {saved} (mode 0600).[/green]")
            return DEFAULT_ANTHROPIC_MODEL

    if local_default:
        return local_default
    if allow_empty:
        return ""
    raise click.ClickException(NO_MODEL_AVAILABLE_ERROR)


def _check_port_available(host: str, port: int) -> None:
    """Raise RuntimeError with an actionable message if host:port is already in use."""
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    with socket.socket(family, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((host, port))
        except OSError as e:
            raise RuntimeError(
                f"Port {port} is already in use on {host}. "
                f"Stop the other process or pass --port {port + 1}."
            ) from e


def _is_docker_daemon_running() -> bool:
    docker_bin = shutil.which("docker")
    if not docker_bin:
        return False
    try:
        proc = subprocess.run(
            [docker_bin, "info"],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        return proc.returncode == 0
    except Exception:  # noqa: BLE001
        return False


def _maybe_show_first_run_safety_notice(
    console: Console,
    *,
    sandbox_type: str,
    container_mode: bool,
) -> None:
    """Show a one-time safety notice when the local host sandbox is used."""
    if sandbox_type != "local" or container_mode:
        return
    marker = Path.home() / ".maverick" / "safety_notice_seen"
    if marker.exists():
        return
    docker_hint = (
        " Docker is running — pass `--sandbox docker` (or `--profile safe`) to isolate commands."
        if _is_docker_daemon_running()
        else " Pass `--sandbox docker` once Docker is running to isolate commands."
    )
    console.print(
        "[bold yellow]Safety notice (shown once):[/bold yellow] "
        "The local sandbox executes shell commands directly on this machine; "
        f"interactive approvals are enabled for mutating actions.{docker_hint}"
    )
    try:
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text("seen\n", encoding="utf-8")
    except OSError:
        pass


def _confirm_local_auto_approve(
    console: Console,
    *,
    interactive: bool,
    yes: bool,
) -> None:
    """Require explicit confirmation before running --auto-approve on the local host."""
    if yes:
        return
    if not interactive:
        raise RuntimeError(
            "--auto-approve with the local sandbox requires confirmation. "
            "Pass --yes for non-interactive runs, or use --sandbox docker."
        )
    console.print(
        "[bold yellow]Warning:[/bold yellow] --auto-approve is enabled with the local sandbox "
        "(commands and file edits run on this machine without prompting)."
    )
    ans = console.input('Type "yes" to continue: ').strip().lower()
    if ans != "yes":
        raise RuntimeError("Aborted — confirmation not received.")


def _check_docker_ready(*, interactive: bool) -> None:
    """For non-interactive --sandbox docker runs, fail fast with a 1-line error if Docker is down."""
    docker_bin = shutil.which("docker")
    if not docker_bin:
        raise RuntimeError(
            "Docker is not installed. Install Docker Desktop or run without --sandbox docker."
        )
    if interactive:
        return
    try:
        proc = subprocess.run(
            [docker_bin, "info"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except Exception as e:
        raise RuntimeError(
            "Docker is not running. Start Docker Desktop or run without --sandbox docker."
        ) from e
    if proc.returncode != 0:
        raise RuntimeError(
            "Docker is not running. Start Docker Desktop or run without --sandbox docker."
        )


def _resolve_project_approval_for_cli(
    mcp_cfg: McpConfigLoadResult,
    workspace_root: Path,
    *,
    interactive: bool,
    auto_approve: bool,
    console: Console,
) -> ApprovalState | None:
    """Resolve project MCP approval state; prompts ONLY in interactive non-auto-approve TUI."""
    proj_path = mcp_cfg.project_config_path
    if proj_path is None or not proj_path.is_file():
        return None
    state = approval_state_for_config(mcp_cfg, workspace_root)
    if state is None or state in {"approved", "declined"}:
        return state
    if not mcp_cfg.ready_project_servers:
        return state
    if not interactive or auto_approve:
        return state

    summary = build_project_approval_summary(proj_path, workspace_root)
    console.print()
    console.print(f"[bold yellow]{rich_escape(summary.format_text())}[/bold yellow]")
    try:
        ans = (
            console.input(
                "[bold]Approve project MCP servers? "
                "[a]pprove / [n]ot now / [d]ecline (default: n): [/bold]"
            )
            .strip()
            .lower()
        )
    except (EOFError, KeyboardInterrupt):
        ans = "n"
    if ans in {"a", "approve", "y", "yes"}:
        try:
            record_project_approval(
                proj_path,
                workspace_root,
                "approved",
                expected_fingerprint=summary.fingerprint,
            )
        except ApprovalFingerprintMismatchError as e:
            console.print(f"[bold red]{rich_escape(str(e))}[/bold red]")
            return "changed"
        console.print("[green]Approved project MCP config.[/green]")
        return "approved"
    if ans in {"d", "decline"}:
        try:
            record_project_approval(
                proj_path,
                workspace_root,
                "declined",
                expected_fingerprint=summary.fingerprint,
            )
        except ApprovalFingerprintMismatchError as e:
            console.print(f"[bold red]{rich_escape(str(e))}[/bold red]")
            return "changed"
        console.print(
            "[dim]Declined project MCP config (remembered until the file changes).[/dim]"
        )
        return "declined"
    console.print("[dim]Skipped project MCP servers for this session.[/dim]")
    return state


def _resolve_project_lsp_approval_for_cli(
    workspace_root: Path,
    *,
    interactive: bool,
    is_docker_sandbox: bool,
    console: Console,
) -> LspApprovalState | None:
    """Resolve project LSP approval at CLI startup; prompt in interactive TUI, note in headless."""
    info = build_project_lsp_approval_info(
        workspace_root, is_docker_sandbox=is_docker_sandbox
    )
    if info is None:
        return None
    state: LspApprovalState = info["status"]
    if not info["needs_approval"]:
        return state
    if not interactive:
        click.echo(
            f"[lsp] Project LSP artifacts awaiting approval ({state}); "
            "using host server/defaults or skipping project server. "
            "Run 'mel lsp approve' to enable project LSP.",
            err=True,
        )
        return state

    console.print()
    console.print(f"[bold yellow]{rich_escape(info['summary'])}[/bold yellow]")
    try:
        ans = (
            console.input(
                "[bold]Approve project LSP server/runtimes? "
                "[a]pprove / [n]ot now / [d]ecline (default: n): [/bold]"
            )
            .strip()
            .lower()
        )
    except (EOFError, KeyboardInterrupt):
        ans = "n"
    if ans in {"a", "approve", "y", "yes"}:
        try:
            record_lsp_approval(
                workspace_root,
                "approved",
                expected_fingerprint=info["fingerprint"],
            )
        except LspApprovalFingerprintMismatchError as e:
            console.print(f"[bold red]{rich_escape(str(e))}[/bold red]")
            return "changed"
        console.print("[green]Approved project LSP server/runtimes.[/green]")
        return "approved"
    if ans in {"d", "decline"}:
        try:
            record_lsp_approval(
                workspace_root,
                "declined",
                expected_fingerprint=info["fingerprint"],
            )
        except LspApprovalFingerprintMismatchError as e:
            console.print(f"[bold red]{rich_escape(str(e))}[/bold red]")
            return "changed"
        console.print(
            "[dim]Declined project LSP server/runtimes (remembered until changed).[/dim]"
        )
        return "declined"
    console.print("[dim]Skipped project LSP approval for this session.[/dim]")
    return state


async def _probe_mcp_servers_for_doctor(
    cfg: McpConfigLoadResult,
    *,
    workspace_root: Path,
    project_approval: ApprovalState | None = None,
    timeout_seconds: float = 5.0,
) -> list[McpServerStatus]:
    """Connect each ready MCP server briefly, collect live statuses, and disconnect."""
    short_entries = [
        dataclass_replace(entry, timeout=min(entry.timeout, timeout_seconds))
        if entry.status == "ready"
        else entry
        for entry in cfg.servers
    ]
    mcp_session = McpSession(
        short_entries,
        policy=build_policy(mode="supervised", workspace_root=workspace_root),
        approver=None,
        config_errors=cfg.errors,
        project_approval=project_approval,
        interactive_project_approval=False,
        replaced_user_servers=cfg.replaced_user_servers,
        project_config_path=cfg.project_config_path,
    )
    async with mcp_session:
        return mcp_session.status()


def _format_context_tokens(tokens: int) -> str:
    if tokens >= 1_000_000 and tokens % 1_000_000 == 0:
        return f"{tokens // 1_000_000}M"
    if tokens >= 1_000 and tokens % 1_000 == 0:
        return f"{tokens // 1_000}K"
    return f"{tokens:,}"


def _print_models_registry(
    console: Console,
    pool: ModelPool,
    *,
    probe_ollama: bool = True,
    caps: list[ModelCapabilities] | None = None,
) -> None:
    """Render the available model pool joined with the M9 capability registry."""
    records = (
        caps
        if caps is not None
        else build_pool_capabilities(pool, probe_ollama=probe_ollama)
    )
    if records:
        tbl = Table(title=f"Available Models ({len(records)})", padding=(0, 1))
        tbl.add_column("Model", style="bold", overflow="fold")
        tbl.add_column("Type", no_wrap=True)
        tbl.add_column("Ctx", justify="right", no_wrap=True)
        tbl.add_column("Tools", no_wrap=True)
        tbl.add_column("Vision", no_wrap=True)
        tbl.add_column("Think", no_wrap=True)
        tbl.add_column("Price / 1M", no_wrap=True)
        for rec in records:
            price_txt = (
                f"${rec.price.input:g}/${rec.price.output:g}"
                if rec.price is not None
                else ("local" if rec.is_local else "–")
            )
            tbl.add_row(
                rich_escape(rec.model_spec),
                "local" if rec.is_local else "cloud",
                _format_context_tokens(rec.context_window),
                format_cap_flag(rec.tool_calling),
                format_cap_flag(rec.vision),
                format_cap_flag(rec.thinking),
                price_txt,
            )
        console.print(tbl)
    else:
        console.print(f"[yellow]{NO_MODEL_AVAILABLE_ERROR}[/yellow]")

    if pool.unavailable_providers:
        parts = [
            f"{prov}: {reason}" for prov, reason in pool.unavailable_providers.items()
        ]
        console.print(
            f"[dim]Unavailable providers: {rich_escape('; '.join(parts))}[/dim]"
        )

    cwd_root = Path.cwd()
    cfg = load_models_config(cwd_root)
    loaded_workers = load_worker_catalog(cwd_root)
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
    pool_default = (
        DEFAULT_MODEL
        if "openai" in pool.models_by_provider
        else (
            DEFAULT_ANTHROPIC_MODEL
            if "anthropic" in pool.models_by_provider
            else (
                DEFAULT_OPENROUTER_MODEL
                if "openrouter" in pool.models_by_provider
                else (pool.all_models[0] if pool.all_models else "")
            )
        )
    )
    role_resolutions = resolve_all_roles(
        pool=pool,
        main_model=pool_default,
        config=cfg,
        worker_models_by_role=worker_models_by_role,
        probe_ollama=False,
    )
    role_tbl = Table(title="Roles", padding=(0, 1))
    role_tbl.add_column("Role", style="bold", no_wrap=True)
    role_tbl.add_column("Model", overflow="fold")
    role_tbl.add_column("Source", no_wrap=True)
    role_tbl.add_column("Skipped", overflow="fold")
    for r in role_resolutions:
        skip_txt = "; ".join(s.format() for s in r.skipped) if r.skipped else "–"
        role_tbl.add_row(
            r.role,
            rich_escape(r.model_spec or "(none)"),
            r.source,
            rich_escape(skip_txt),
        )
    console.print(role_tbl)
    if cfg.fallback:
        console.print(f"[dim]Fallback: {rich_escape(', '.join(cfg.fallback))}[/dim]")
    for warn in cfg.warnings:
        console.print(f"[yellow]Config warning:[/yellow] {rich_escape(warn)}")


def _run_doctor(
    console: Console,
    *,
    mcp_config_path: Path | None = None,
    mcp_enabled: bool = True,
    cache_ttl: str | None = None,
    show_models: bool = False,
) -> int:
    """Check Python/uv, provider keys, Ollama & context_length, Docker, and built Web UI."""
    from maverick_harness.server.app import get_static_ui_dir

    load_harness_env()
    table = Table(title="Mel Harness — Environment Check (doctor)")
    table.add_column("Check", style="bold")
    table.add_column("Status")
    table.add_column("Details")

    has_blocker = False

    py_ver = (
        f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    )
    py_ok = sys.version_info >= (3, 12)
    uv_bin = shutil.which("uv")
    if py_ok and uv_bin:
        table.add_row("Python & uv", "[green]OK[/green]", f"Python {py_ver}, uv found")
    elif not py_ok:
        has_blocker = True
        table.add_row(
            "Python & uv",
            "[red]FAIL[/red]",
            f"Python {py_ver} (< 3.12 required)",
        )
    else:
        table.add_row(
            "Python & uv",
            "[yellow]WARN[/yellow]",
            f"Python {py_ver}, uv not installed (optional; https://docs.astral.sh/uv/)",
        )

    openai_set = bool(os.getenv("OPENAI_API_KEY"))
    anthropic_set = bool(os.getenv("ANTHROPIC_API_KEY"))
    openrouter_set = bool(os.getenv("OPENROUTER_API_KEY"))
    table.add_row(
        "API keys",
        "[green]OK[/green]"
        if (openai_set or anthropic_set or openrouter_set)
        else "[dim]None[/dim]",
        f"OPENAI_API_KEY: {'yes' if openai_set else 'no'}, "
        f"ANTHROPIC_API_KEY: {'yes' if anthropic_set else 'no'}, "
        f"OPENROUTER_API_KEY: {'yes' if openrouter_set else 'no'}",
    )

    ollama_models = detect_local_ollama_models()
    lmstudio_models = detect_local_lmstudio_models()
    doctor_pool = build_model_pool(
        ollama_models=ollama_models,
        lmstudio_models=lmstudio_models,
        load_env=False,
    )
    if ollama_models:
        table.add_row(
            "Local Ollama",
            "[green]OK[/green]",
            f"Reachable ({', '.join(ollama_models[:4])})",
        )
    else:
        table.add_row(
            "Local Ollama",
            "[dim]Not reachable[/dim]",
            "Optional; install from ollama.com and run `ollama pull qwen3.5:4b`",
        )

    avail_counts = [
        f"{prov}={len(specs)}" for prov, specs in doctor_pool.models_by_provider.items()
    ]
    missing_reasons = [
        f"{prov} ({reason})"
        for prov, reason in doctor_pool.unavailable_providers.items()
    ]
    if avail_counts:
        models_detail = ", ".join(avail_counts)
        if missing_reasons:
            models_detail += f" — missing: {', '.join(missing_reasons)}"
        table.add_row("Models", "[green]OK[/green]", rich_escape(models_detail))
    else:
        table.add_row(
            "Models",
            "[red]FAIL[/red]",
            rich_escape(
                f"0 available — missing: {', '.join(missing_reasons)}"
                if missing_reasons
                else NO_MODEL_AVAILABLE_ERROR
            ),
        )

    has_any_provider = not doctor_pool.is_empty
    if not has_any_provider:
        has_blocker = True
        table.add_row(
            "LLM provider",
            "[red]FAIL[/red]",
            NO_MODEL_AVAILABLE_ERROR,
        )

    expected_ctx_raw = os.getenv("OLLAMA_NUM_CTX", "").strip()
    expected_ctx = int(expected_ctx_raw) if expected_ctx_raw.isdigit() else 0
    running_ollama = detect_ollama_running_models()
    mismatches: list[str] = []
    unverified_4096: list[str] = []
    loaded_info: list[str] = []
    for item in running_ollama:
        mname = str(item.get("name", ""))
        ctx_len = item.get("context_length")
        if isinstance(ctx_len, int) and ctx_len > 0:
            loaded_info.append(f"{mname} ({ctx_len:,})")
            if expected_ctx > 0 and ctx_len < expected_ctx:
                if ctx_len == 4096:
                    unverified_4096.append(mname)
                else:
                    mismatches.append(
                        f"{mname}: loaded {ctx_len:,} < OLLAMA_NUM_CTX={expected_ctx:,}"
                    )
    if mismatches:
        has_blocker = True
        table.add_row(
            "Ollama context",
            "[red]FAIL[/red]",
            f"{'; '.join(mismatches)} — set OLLAMA_CONTEXT_LENGTH={expected_ctx} on the Ollama server and restart it",
        )
    elif unverified_4096:
        table.add_row(
            "Ollama context",
            "[yellow]Unverified[/yellow]",
            f"{', '.join(unverified_4096)} reported 4,096 in /api/ps (dynamic-context Ollama builds may report 4,096 even with a larger window); Mel warns only if a real request is truncated",
        )
    elif loaded_info:
        table.add_row(
            "Ollama context",
            "[green]OK[/green]",
            f"Loaded: {', '.join(loaded_info)}",
        )
    elif ollama_models or expected_ctx > 0:
        table.add_row(
            "Ollama context",
            "[yellow]Not checked[/yellow]",
            "No model currently loaded in Ollama — run one prompt, then rerun doctor to verify context_length",
        )
    else:
        table.add_row(
            "Ollama context",
            "[dim]Skipped[/dim]",
            "Ollama not running",
        )

    docker_bin = shutil.which("docker")
    if docker_bin:
        try:
            proc = subprocess.run(
                [docker_bin, "info", "--format", "{{.ServerVersion}}"],
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            )
            if proc.returncode == 0:
                table.add_row(
                    "Docker",
                    "[green]OK[/green]",
                    f"Running (Docker {proc.stdout.strip()})",
                )
            else:
                table.add_row(
                    "Docker",
                    "[yellow]WARN[/yellow]",
                    "Daemon stopped (optional; start Docker Desktop for --sandbox docker)",
                )
        except Exception as e:  # noqa: BLE001
            table.add_row("Docker", "[yellow]WARN[/yellow]", str(e)[:80])
    else:
        table.add_row(
            "Docker",
            "[yellow]WARN[/yellow]",
            "Not installed (optional; install Docker Desktop for --sandbox docker)",
        )

    static_ui = get_static_ui_dir()
    if static_ui is not None:
        table.add_row(
            "Web UI",
            "[green]OK[/green]",
            "Built and ready (run `maverick-harness --serve`)",
        )
    else:
        table.add_row(
            "Web UI",
            "[yellow]WARN[/yellow]",
            "Not built (optional; run `cd ui && npm install && npm run build:static`)",
        )

    web_search_info = detect_web_search_backend()
    if web_search_info.available:
        table.add_row(
            "Web",
            "[green]OK[/green]",
            f"web_fetch ready (SSRF-guarded); web_search via {web_search_info.detail}",
        )
    else:
        table.add_row(
            "Web",
            "[yellow]WARN[/yellow]",
            f"web_fetch ready (SSRF-guarded); web_search unavailable ({web_search_info.detail})",
        )

    if not mcp_enabled:
        table.add_row("MCP servers", "[dim]Disabled[/dim]", "Disabled via --no-mcp")
    else:
        cwd = Path.cwd()
        mcp_cfg = resolve_mcp_config(
            workspace_root=cwd,
            mcp_config_path=mcp_config_path,
            mcp_enabled=True,
        )
        mcp_warnings = format_mcp_config_warnings(mcp_cfg)
        proj_approval: ApprovalState | None = approval_state_for_config(mcp_cfg, cwd)
        if not mcp_cfg.servers and not mcp_warnings and proj_approval is None:
            table.add_row(
                "MCP servers",
                "[dim]None[/dim]",
                "No MCP servers configured (~/.maverick/mcp.json)",
            )
        else:
            statuses = (
                asyncio.run(
                    _probe_mcp_servers_for_doctor(
                        mcp_cfg,
                        workspace_root=cwd,
                        project_approval=proj_approval,
                    )
                )
                if mcp_cfg.servers
                else []
            )
            detail_lines = [*mcp_warnings]
            if proj_approval is not None and mcp_cfg.project_config_path is not None:
                detail_lines.append(
                    f"Project config ({mcp_cfg.project_config_path}): approval={proj_approval}"
                )
            detail_lines.extend(format_mcp_status(statuses, "local"))
            all_ok = not mcp_warnings and all(
                s.state == "connected" and not s.warnings for s in statuses
            )
            table.add_row(
                "MCP servers",
                "[green]OK[/green]" if all_ok else "[yellow]WARN[/yellow]",
                "\n".join(rich_escape(line) for line in detail_lines),
            )

    cwd_lsp = Path.cwd().resolve()
    lsp_cfg = load_lsp_config(cwd_lsp)
    if not lsp_cfg.enabled:
        table.add_row(
            "LSP", "[dim]Disabled[/dim]", "Disabled via [lsp].enabled = false"
        )
    else:
        lsp_lines: list[str] = []
        any_lsp_ready = False
        any_lsp_pending = False
        lsp_artifacts = discover_project_lsp_artifacts(cwd_lsp)
        for lang in SUPPORTED_LANGUAGES:
            res = resolve_lsp_server(lang, cwd_lsp, config=lsp_cfg)
            lang_pending = res.approval_state in {"unknown", "changed"} and (
                lang in lsp_artifacts.project_servers
                or (
                    lang == "typescript"
                    and lsp_artifacts.project_tsdk is not None
                    and "global typescript" in res.unavailable_reason.lower()
                )
            )
            if res.command is not None:
                any_lsp_ready = True
                exe = Path(res.command[0]).name
                extra_bits: list[str] = [res.source]
                if lang == "python" and res.python_path is not None:
                    extra_bits.append("project Python")
                elif lang == "typescript" and res.tsdk_path is not None:
                    extra_bits.append(
                        "project TS" if res.uses_project_code else "global TS"
                    )
                lsp_lines.append(f"{lang}: {exe} ({', '.join(extra_bits)})")
            elif lang_pending:
                any_lsp_pending = True
                lsp_lines.append(
                    f"{lang}: awaiting project approval ({res.approval_state}; run `mel lsp approve`)"
                )
            else:
                lsp_lines.append(f"{lang}: missing (install: {INSTALL_HINTS[lang]})")
        lsp_info = build_project_lsp_approval_info(cwd_lsp, config=lsp_cfg)
        if lsp_info is not None and lsp_info["needs_approval"] and not any_lsp_pending:
            any_lsp_pending = True
            lsp_lines.append(
                f"project approval: {lsp_info['status']} (run `mel lsp approve`)"
            )
        for warn in lsp_cfg.warnings:
            lsp_lines.append(f"warning: {warn}")
        lsp_status = (
            "[green]OK[/green]"
            if any_lsp_ready and not any_lsp_pending
            else "[yellow]WARN[/yellow]"
        )
        table.add_row(
            "LSP",
            lsp_status,
            "\n".join(rich_escape(line) for line in lsp_lines),
        )

    policy_check = build_policy(mode="supervised", workspace_root=Path.cwd())
    policy_lines = format_policy_status(policy_check.evaluators, policy_check.warnings)
    if not policy_lines:
        table.add_row(
            "Policy rules",
            "[dim]Default[/dim]",
            f"Built-in risk model & hard floors (provenance_check={policy_check.provenance_check}; no ~/.maverick/policy.toml or project rules)",
        )
    else:
        has_policy_err = bool(policy_check.warnings) or any(
            ev.broken for ev in policy_check.evaluators
        )
        table.add_row(
            "Policy rules",
            "[red]WARN[/red]" if has_policy_err else "[green]OK[/green]",
            "\n".join(
                [
                    f"provenance_check={policy_check.provenance_check}",
                    *(rich_escape(line) for line in policy_lines),
                ]
            ),
        )

    try:
        verify_res = resolve_verify_config(Path.cwd())
    except VerifyConfigError as e:
        table.add_row(
            "Verify",
            "[yellow]WARN[/yellow]",
            rich_escape(str(e)),
        )
    else:
        if verify_res.config is None:
            table.add_row(
                "Verify",
                "[dim]None[/dim]",
                "No .maverick/verify.toml (run `mel verify init` to create one)",
            )
        elif verify_res.is_approved:
            table.add_row(
                "Verify",
                "[green]OK[/green]",
                rich_escape(format_verify_status_line(Path.cwd())),
            )
        else:
            table.add_row(
                "Verify",
                "[yellow]WARN[/yellow]",
                rich_escape(format_verify_status_line(Path.cwd())),
            )

    tui_db = default_tui_sessions_db_path()
    if tui_db.exists():
        try:
            mgr = TuiSessionManager(tui_db)
            try:
                all_tui = mgr.list_all()
                ws_tui = mgr.list_for_workspace(Path.cwd())
                in_use_cnt = sum(1 for s in all_tui if mgr.is_in_use(s.session_id))
            finally:
                mgr.close()
            in_use_note = f", {in_use_cnt} in use" if in_use_cnt else ""
            table.add_row(
                "Terminal sessions",
                "[green]OK[/green]",
                f"{len(all_tui)} saved ({len(ws_tui)} in this folder{in_use_note}) — {tui_db}",
            )
        except Exception as e:  # noqa: BLE001
            table.add_row(
                "Terminal sessions",
                "[yellow]WARN[/yellow]",
                f"Could not read {tui_db}: {str(e)[:80]}",
            )
    else:
        table.add_row(
            "Terminal sessions",
            "[dim]None[/dim]",
            f"No saved terminal sessions yet ({tui_db})",
        )

    out_summary = summarize_outputs()
    if out_summary.sessions:
        table.add_row(
            "Tool outputs",
            "[green]OK[/green]",
            f"{len(out_summary.sessions)} session(s), {out_summary.total_files} file(s), "
            f"{_format_bytes(out_summary.total_bytes)} — {out_summary.base_dir}",
        )
    else:
        table.add_row(
            "Tool outputs",
            "[dim]None[/dim]",
            f"No saved tool outputs yet ({out_summary.base_dir})",
        )

    tel_status = get_telemetry_status()
    if tel_status.exists:
        from maverick_harness.harness.timefmt import format_local_datetime

        updated_str = (
            format_local_datetime(tel_status.last_updated_at)
            if tel_status.last_updated_at
            else "never"
        )
        broken_note = (
            f", {tel_status.broken_lines} broken line(s)"
            if tel_status.broken_lines
            else ""
        )
        table.add_row(
            "Telemetry",
            "[green]OK[/green]",
            f"{tel_status.trace_count} trace(s), {tel_status.turn_count} turn(s), "
            f"{_format_bytes(tel_status.size_bytes)}, updated {updated_str}{broken_note} "
            f"— {tel_status.db_path}",
        )
    else:
        table.add_row(
            "Telemetry",
            "[dim]None[/dim]",
            f"No telemetry index yet (run a turn or `mel telemetry rebuild` — {tel_status.db_path})",
        )

    loaded_checks = load_checks(workspace_root=Path.cwd())
    src_counts = loaded_checks.counts_by_source()
    disabled_cnt = len(loaded_checks.checks) - len(loaded_checks.active_checks)
    disabled_note = f", {disabled_cnt} disabled" if disabled_cnt else ""
    skipped_cnt = len(loaded_checks.errors)
    if skipped_cnt > 0:
        first_err = loaded_checks.errors[0].format()
        table.add_row(
            "Checks",
            "[yellow]WARN[/yellow]",
            f"{len(loaded_checks.active_checks)} active "
            f"({src_counts['builtin']} built-in, {src_counts['user']} user, "
            f"{src_counts['project']} project{disabled_note}), "
            f"{skipped_cnt} skipped — {rich_escape(first_err[:120])}",
        )
    else:
        table.add_row(
            "Checks",
            "[green]OK[/green]",
            f"{len(loaded_checks.active_checks)} active "
            f"({src_counts['builtin']} built-in, {src_counts['user']} user, "
            f"{src_counts['project']} project{disabled_note}), 0 skipped",
        )

    loaded_workers = load_worker_catalog(workspace_root=Path.cwd())
    w_counts = loaded_workers.counts_by_source()
    if loaded_workers.warnings or loaded_workers.tool_warnings:
        notes: list[str] = []
        if loaded_workers.warnings:
            w0 = loaded_workers.warnings[0]
            notes.append(
                f"{len(loaded_workers.warnings)} skipped — "
                f"{rich_escape(f'{w0.path.name}: {w0.message}'[:140])}"
            )
        if loaded_workers.tool_warnings:
            tw0 = loaded_workers.tool_warnings[0]
            notes.append(
                f"{len(loaded_workers.tool_warnings)} unknown-tool warning(s) — "
                f"{rich_escape(tw0.message[:140])}"
            )
        table.add_row(
            "Workers",
            "[yellow]WARN[/yellow]",
            f"{len(loaded_workers.workers)} available "
            f"({w_counts['builtin']} built-in, {w_counts['user']} user, "
            f"{w_counts['project']} project), " + "; ".join(notes),
        )
    else:
        table.add_row(
            "Workers",
            "[green]OK[/green]",
            f"{len(loaded_workers.workers)} available "
            f"({w_counts['builtin']} built-in, {w_counts['user']} user, "
            f"{w_counts['project']} project), 0 skipped",
        )

    price_table = load_price_table(use_cache=False)
    unpriced_seen = list_unpriced_models_seen()
    price_src = (
        f"built-in + {price_table.user_path}"
        if price_table.user_loaded and price_table.user_path is not None
        else f"built-in ({price_table.builtin_path})"
    )
    unpriced_note = (
        f"; unpriced model(s) seen: {', '.join(unpriced_seen[:5])}"
        + (f" (+{len(unpriced_seen) - 5} more)" if len(unpriced_seen) > 5 else "")
        if unpriced_seen
        else ""
    )
    if price_table.warnings:
        table.add_row(
            "Prices",
            "[yellow]WARN[/yellow]",
            f"{len(price_table.models)} model(s) ({price_src}); "
            f"{rich_escape(price_table.warnings[0])}{rich_escape(unpriced_note)}",
        )
    elif unpriced_seen:
        table.add_row(
            "Prices",
            "[yellow]WARN[/yellow]",
            f"{len(price_table.models)} model(s) ({price_src}){rich_escape(unpriced_note)}",
        )
    else:
        table.add_row(
            "Prices",
            "[green]OK[/green]",
            f"{len(price_table.models)} model(s) ({price_src})",
        )

    doctor_budget = load_budget_config(workspace_root=Path.cwd())
    if doctor_budget.warnings:
        table.add_row(
            "Budget",
            "[yellow]WARN[/yellow]",
            f"{rich_escape(doctor_budget.limits.summary())} — "
            f"{rich_escape(doctor_budget.warnings[0])}",
        )
    elif doctor_budget.limits.has_any_limit():
        b_sources = [
            s
            for s, present in (
                ("user", doctor_budget.user_path is not None),
                ("project", doctor_budget.project_path is not None),
            )
            if present
        ]
        src_txt = f" ({', '.join(b_sources)})" if b_sources else ""
        table.add_row(
            "Budget",
            "[green]OK[/green]",
            f"{rich_escape(doctor_budget.limits.summary())}{src_txt}",
        )
    else:
        table.add_row(
            "Budget",
            "[dim]Off[/dim]",
            "No budget limits configured (~/.maverick/budget.toml or .maverick/budget.toml)",
        )

    cwd_now = Path.cwd()
    interactive_ttl = resolve_cache_ttl("tui", workspace_root=cwd_now)
    batch_ttl = resolve_cache_ttl("cli", workspace_root=cwd_now)
    cfg_sources = [
        str(p)
        for p in (default_user_config_path(), project_config_path(cwd_now))
        if p.is_file()
    ]
    cfg_note = f" (config: {', '.join(cfg_sources)})" if cfg_sources else " (defaults)"
    table.add_row(
        "Prompt cache",
        "[green]OK[/green]" if interactive_ttl != "off" else "[dim]Off[/dim]",
        f"interactive={interactive_ttl}, headless/eval={batch_ttl}{cfg_note}",
    )

    console.print(table)
    if show_models:
        _print_models_registry(console, doctor_pool)
    return 1 if has_blocker else 0


def _run_init(console: Console, env_file: Path | None = None) -> int:
    """Interactive first-run setup that writes provider config after confirmation."""
    load_harness_env()
    target = (env_file or default_user_env_path()).resolve()
    ollama_models = detect_local_ollama_models()

    console.print("[bold cyan]Mel Harness — First-Run Setup (init)[/bold cyan]")
    if ollama_models:
        console.print(
            f"  [1] Use local Ollama (detected: ollama:{ollama_models[0]})\n"
            "  [2] Configure OpenAI API key\n"
            "  [3] Configure OpenRouter API key\n"
            "  [4] Configure Anthropic API key\n"
            "  [5] Configure Tavily API key (optional web search)"
        )
        choice = console.input("[bold]Choose provider [1/2/3/4/5]: [/bold]").strip()
    else:
        console.print(
            "  [1] Configure OpenAI API key\n"
            "  [2] Configure OpenRouter API key\n"
            "  [3] Configure Anthropic API key\n"
            "  [4] Use local Ollama (configure OLLAMA_BASE_URL)\n"
            "  [5] Configure Tavily API key (optional web search)"
        )
        raw_choice = console.input("[bold]Choose provider [1/2/3/4/5]: [/bold]").strip()
        choice = {"1": "2", "2": "3", "3": "4", "4": "1", "5": "5"}.get(raw_choice, "")

    entries: list[tuple[str, str, str]] = []  # (key, raw_value, display_value)
    if choice in {"", "1"}:
        base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
        entries.append(("OLLAMA_BASE_URL", base_url, base_url))
    elif choice == "2":
        key = click.prompt("OPENAI_API_KEY", hide_input=True).strip()
        if not key:
            click.echo("[error] No OPENAI_API_KEY entered.", err=True)
            return 1
        entries.append(("OPENAI_API_KEY", key, mask_secret(key)))
    elif choice == "3":
        key = click.prompt("OPENROUTER_API_KEY", hide_input=True).strip()
        if not key:
            click.echo("[error] No OPENROUTER_API_KEY entered.", err=True)
            return 1
        entries.append(("OPENROUTER_API_KEY", key, mask_secret(key)))
    elif choice == "4":
        key = click.prompt("ANTHROPIC_API_KEY", hide_input=True).strip()
        if not key:
            click.echo("[error] No ANTHROPIC_API_KEY entered.", err=True)
            return 1
        entries.append(("ANTHROPIC_API_KEY", key, mask_secret(key)))
    elif choice == "5":
        key = click.prompt("TAVILY_API_KEY", hide_input=True).strip()
        if not key:
            click.echo("[error] No TAVILY_API_KEY entered.", err=True)
            return 1
        entries.append(("TAVILY_API_KEY", key, mask_secret(key)))
    else:
        click.echo("[error] Invalid selection.", err=True)
        return 1

    preview = "\n".join(f"  {k}={disp}" for k, _, disp in entries)
    action_word = "Update existing" if target.exists() else "Create"
    console.print(f"\n[bold]{action_word} {target}:[/bold]\n{preview}")
    prompt_msg = (
        f"File {target} already exists. Update it? [y/N]: "
        if target.exists()
        else f"Write to {target}? [Y/n]: "
    )
    ans = console.input(prompt_msg).strip().lower()
    confirmed = ans in {"y", "yes"} if target.exists() else ans in {"", "y", "yes"}
    if not confirmed:
        console.print("[yellow]Aborted — no files were written.[/yellow]")
        return 0

    for k, val, _ in entries:
        save_env_key(k, val, env_path=target)
    console.print(
        f"[green]Saved configuration to {target} (mode 0600).[/green]\n"
        "You can now run `maverick-harness` or `maverick-harness doctor`."
    )
    return 0


@click.group(invoke_without_command=True)
@click.version_option(None, "--version", "-V", package_name="maverick-harness")
@click.pass_context
@click.option(
    "--agent",
    "agent_name",
    type=str,
    default="build",
    show_default=True,
    help="Worker persona to run (built-ins: build, plan, explore, reviewer; or custom .maverick/workers/<name>.md). Ignored with --swarm-file/--eval-file.",
)
@click.option(
    "--model",
    default=None,
    help="Model spec in 'provider:model' format (auto-detects local Ollama or cloud keys if omitted).",
)
@click.option(
    "--read-only",
    is_flag=True,
    default=False,
    help="Restrict the agent to read-only tools (no file writes or bash).",
)
@click.option(
    "--max-steps",
    default=None,
    type=int,
    help="Override the active agent spec's max step limit.",
)
@click.option(
    "--prompt",
    default=None,
    help="Run one non-interactive headless turn and exit (for benchmarks/CI).",
)
@click.option(
    "--trace",
    type=click.Path(path_type=Path),
    default=None,
    help="Write a JSONL trajectory log (defaults to ~/.maverick/traces/ unless --no-trace is set).",
)
@click.option(
    "--no-trace",
    "no_trace",
    is_flag=True,
    default=False,
    help="Disable default redacted trace logging to ~/.maverick/traces/.",
)
@click.option(
    "--auto-approve",
    is_flag=True,
    default=False,
    help="Auto-approve mutating tools (write/edit/bash). Hard-deny rules still apply.",
)
@click.option(
    "--permission-mode",
    type=click.Choice(["supervised", "auto_edits", "full_access"]),
    default=None,
    help="How much to ask before acting. --auto-approve is the same as full_access.",
)
@click.option(
    "--provenance-check",
    "provenance_check",
    type=click.Choice(["off", "default", "always"]),
    default=None,
    help="Ask before running files written or downloaded by the agent ('default': supervised/auto_edits; 'always': even full_access; 'off': disabled).",
)
@click.option(
    "--yes",
    "-y",
    is_flag=True,
    default=False,
    help="Confirm --auto-approve with the local sandbox without prompting (for scripts).",
)
@click.option(
    "--profile",
    type=click.Choice(["default", "safe"]),
    default="default",
    show_default=True,
    help="Preset safety profile ('safe' enables Docker sandbox, approvals, and read-only subagents).",
)
@click.option(
    "--sandbox",
    "sandbox_type",
    type=click.Choice(["local", "docker"]),
    default="local",
    show_default=True,
    help="Where shell commands execute ('local' host or isolated 'docker' container).",
)
@click.option(
    "--docker-image",
    default=DEFAULT_DOCKER_IMAGE,
    show_default=True,
    help="Docker image used when --sandbox=docker.",
)
@click.option(
    "--container-mode",
    is_flag=True,
    default=False,
    help="Relax workspace path & sudo guards (ONLY use inside an already-isolated benchmark container).",
)
@click.option(
    "--swarm-file",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Run a JSON array of SwarmTasks concurrently and exit.",
)
@click.option(
    "--concurrency",
    default=4,
    show_default=True,
    type=int,
    help="Maximum concurrent workers when using --swarm-file or --eval-file.",
)
@click.option(
    "--swarm-output",
    type=click.Path(path_type=Path),
    default=None,
    help="Optional path to save the full SwarmReport JSON.",
)
@click.option(
    "--eval-file",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Run a JSON array of graded EvalCases concurrently and print a Scorecard.",
)
@click.option(
    "--eval-output",
    type=click.Path(path_type=Path),
    default=None,
    help="Optional path to save the full EvalReport JSON.",
)
@click.option(
    "--eval-isolation",
    "eval_isolation",
    type=click.Choice(["copy", "none"]),
    default="copy",
    show_default=True,
    help="Workspace isolation for --eval-file ('copy' snapshots a fresh per-case temp folder; 'none' shares the live workspace).",
)
@click.option(
    "--keep-eval-workspaces",
    "keep_eval_workspaces",
    is_flag=True,
    default=False,
    help="Keep temporary per-case eval snapshot folders after --eval-file finishes and print their paths.",
)
@click.option(
    "--eval-include-user-policy",
    "eval_include_user_policy",
    is_flag=True,
    default=False,
    help="Also apply ~/.maverick/policy.toml and installed policy plugins during --eval-file (skipped by default for reproducibility).",
)
@click.option(
    "--eval-kind",
    "eval_kind",
    type=click.Choice(["all", "regression", "capability"]),
    default="all",
    show_default=True,
    help="Filter --eval-file cases by kind: regression, capability, or all.",
)
@click.option(
    "--eval-trials",
    "eval_trials",
    type=click.IntRange(1, MAX_EVAL_TRIALS),
    default=DEFAULT_EVAL_TRIALS,
    show_default=True,
    help=f"Run each eval case N times (1–{MAX_EVAL_TRIALS}) and report pass@k and pass^k.",
)
@click.option(
    "--eval-verify",
    "eval_verify",
    type=str,
    default=None,
    help="Verify command to run after file-editing turns during --eval-file.",
)
@click.option(
    "--max-suite-cost",
    "max_suite_cost",
    type=float,
    default=None,
    help="Stop remaining --eval-file cases once cumulative suite USD cost reaches this limit.",
)
@click.option(
    "--max-turn-cost",
    "max_turn_cost",
    type=float,
    default=None,
    help="Maximum estimated USD cost per turn (warns at 80%, stops cleanly at 100%).",
)
@click.option(
    "--max-session-cost",
    "max_session_cost",
    type=float,
    default=None,
    help="Maximum estimated USD cost across the session (warns at 80%, refuses further turns at 100%).",
)
@click.option(
    "--max-turn-tokens",
    "max_turn_tokens",
    type=int,
    default=None,
    help="Maximum uncached input + output tokens per turn.",
)
@click.option(
    "--max-session-tokens",
    "max_session_tokens",
    type=int,
    default=None,
    help="Maximum uncached input + output tokens across the session.",
)
@click.option(
    "--verify",
    "verify_command",
    type=str,
    default=None,
    help="Verify command to run after file-editing turns (overrides .maverick/verify.toml; trusted without approval).",
)
@click.option(
    "--serve",
    is_flag=True,
    default=False,
    help="Start the local HTTP/SSE Control Plane API server for the web UI.",
)
@click.option(
    "--open",
    "open_browser",
    is_flag=True,
    default=False,
    help="With --serve, start the Web UI dev server (if static UI is not built) and open the browser.",
)
@click.option(
    "--no-browser",
    "no_browser",
    is_flag=True,
    default=False,
    help="With --serve, do not automatically open the Web UI in the default browser.",
)
@click.option(
    "--doctor",
    is_flag=True,
    default=False,
    help="Check Python, provider keys, local Ollama, Docker, and Web UI readiness, then exit.",
)
@click.option(
    "--host",
    default="127.0.0.1",
    show_default=True,
    help="Host interface to bind when using --serve (loopback only; non-localhost Host headers are rejected).",
)
@click.option(
    "--port",
    default=8420,
    show_default=True,
    type=int,
    help="Port to bind when using --serve (0 picks a free ephemeral port).",
)
@click.option(
    "--ready-json",
    "ready_json",
    is_flag=True,
    default=False,
    help=(
        "With --serve, emit a single JSON ready line (port, pid, version, api_version; "
        "no token) on stdout, route logs to stderr, and do not open a browser."
    ),
)
@click.option(
    "--session-locks",
    "session_locks",
    is_flag=True,
    default=False,
    help=(
        "With --serve, share sessions.db across windows using per-session locks "
        "(HTTP 409 when a session is already open in another window)."
    ),
)
@click.option(
    "--parent-pid",
    "parent_pid",
    type=int,
    default=None,
    help="With --serve, exit cleanly when the given parent PID terminates.",
)
@click.option(
    "--context-window",
    type=int,
    default=None,
    help="Override the model's context window size in tokens (used for compaction thresholds).",
)
@click.option(
    "--max-context-tokens",
    type=int,
    default=None,
    help=(
        "Absolute context cap in tokens: triggers compaction at this limit on any "
        "model and disables automatic switching to a bigger-window model."
    ),
)
@click.option(
    "--compaction-target",
    type=int,
    default=None,
    help="Target token budget to shrink down to when compaction runs (defaults to 45% of window).",
)
@click.option(
    "--token-counter",
    type=click.Choice(["chars", "tiktoken"]),
    default="chars",
    show_default=True,
    help="Token estimator for compaction ('chars' fast heuristic or cached 'tiktoken').",
)
@click.option(
    "--summarizer-model",
    default=None,
    help="Optional cheap model spec (e.g. 'openai:gpt-4o-mini') to synthesize compaction history.",
)
@click.option(
    "--trace-summaries",
    is_flag=True,
    default=False,
    help="Include redacted compaction summary blocks in ContextCompacted events and traces.",
)
@click.option(
    "--allow-api-auto-approve",
    is_flag=True,
    default=False,
    help="Allow auto_approve, allow_session, and eval verify_command over --serve API.",
)
@click.option(
    "--mcp-config",
    "mcp_config",
    type=click.Path(path_type=Path),
    default=None,
    help="Use only this MCP config JSON file instead of ~/.maverick/mcp.json.",
)
@click.option(
    "--no-mcp",
    "no_mcp",
    is_flag=True,
    default=False,
    help="Disable all MCP servers for this run.",
)
@click.option(
    "--continue",
    "continue_session",
    is_flag=True,
    default=False,
    help="Reopen the most recent saved terminal session for this folder.",
)
@click.option(
    "--resume",
    "resume_session",
    is_flag=False,
    flag_value="__PICK__",
    default=None,
    help="Pick a saved terminal session for this folder, or pass a session id/prefix directly.",
)
@click.option(
    "--cache-ttl",
    "cache_ttl",
    type=click.Choice(["5m", "1h", "off"], case_sensitive=False),
    default=None,
    help="Override prompt-cache lifetime (5m, 1h, or off; default 1h interactive, 5m headless/evals).",
)
def main(
    ctx: click.Context,
    agent_name: str,
    model: str | None,
    read_only: bool,
    max_steps: int | None,
    context_window: int | None,
    max_context_tokens: int | None,
    compaction_target: int | None,
    token_counter: str,
    summarizer_model: str | None,
    trace_summaries: bool,
    auto_approve: bool,
    permission_mode: str | None,
    provenance_check: str | None,
    yes: bool,
    profile: str,
    prompt: str | None,
    trace: Path | None,
    no_trace: bool,
    sandbox_type: str,
    docker_image: str,
    container_mode: bool,
    swarm_file: Path | None,
    concurrency: int,
    swarm_output: Path | None,
    eval_file: Path | None,
    eval_output: Path | None,
    eval_isolation: str,
    keep_eval_workspaces: bool,
    eval_include_user_policy: bool,
    eval_kind: str,
    eval_trials: int,
    eval_verify: str | None,
    max_suite_cost: float | None,
    max_turn_cost: float | None,
    max_session_cost: float | None,
    max_turn_tokens: int | None,
    max_session_tokens: int | None,
    verify_command: str | None,
    serve: bool,
    open_browser: bool,
    no_browser: bool,
    doctor: bool,
    host: str,
    port: int,
    ready_json: bool,
    session_locks: bool,
    parent_pid: int | None,
    allow_api_auto_approve: bool,
    mcp_config: Path | None,
    no_mcp: bool,
    continue_session: bool,
    resume_session: str | None,
    cache_ttl: str | None,
) -> None:
    """Maverick Harness — a coding agent built from scratch."""
    if ctx.invoked_subcommand is not None:
        return
    os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")
    if token_counter == "tiktoken":
        tik = make_tiktoken_counter()
        if tik is not None:
            set_token_counter(tik)
        else:
            click.echo(
                "[warning] tiktoken counter unavailable; falling back to chars/4 heuristic.",
                err=True,
            )
            set_token_counter(None)
    else:
        set_token_counter(None)

    summarizer = make_llm_summarizer(summarizer_model) if summarizer_model else None
    active_modes = [
        name
        for name, val in (
            ("--prompt", prompt),
            ("--swarm-file", swarm_file),
            ("--eval-file", eval_file),
            ("--serve", True if serve else None),
        )
        if val is not None
    ]
    if len(active_modes) > 1:
        raise click.UsageError(
            f"Cannot combine {' and '.join(active_modes)}; choose only one mode."
        )

    if mcp_config is not None and no_mcp:
        raise click.UsageError("Cannot combine --mcp-config with --no-mcp.")

    if eval_trials > 1 and eval_isolation != "copy":
        raise click.UsageError(
            "--eval-trials > 1 requires --eval-isolation copy "
            "so each trial runs in a clean workspace."
        )
    if max_suite_cost is not None and max_suite_cost <= 0:
        raise click.UsageError("--max-suite-cost must be a positive number.")
    if max_turn_cost is not None and max_turn_cost <= 0:
        raise click.UsageError("--max-turn-cost must be a positive number.")
    if max_session_cost is not None and max_session_cost <= 0:
        raise click.UsageError("--max-session-cost must be a positive number.")
    if max_turn_tokens is not None and max_turn_tokens <= 0:
        raise click.UsageError("--max-turn-tokens must be a positive integer.")
    if max_session_tokens is not None and max_session_tokens <= 0:
        raise click.UsageError("--max-session-tokens must be a positive integer.")

    if verify_command is not None:
        try:
            build_flag_verify_config(verify_command)
        except VerifyConfigError as e:
            raise click.UsageError(f"Invalid --verify command: {e}") from None

    loaded_acp_workers = load_worker_catalog(workspace_root=Path.cwd())
    for w in loaded_acp_workers.warnings:
        click.echo(f"[warning] Worker skipped: {w.format()}", err=True)
    if agent_name not in loaded_acp_workers.workers:
        avail_agents = ", ".join(sorted(loaded_acp_workers.workers))
        raise click.UsageError(
            f"Unknown agent '{agent_name}'. Available workers: {avail_agents}"
        )
    if eval_verify is not None:
        try:
            build_flag_verify_config(eval_verify)
        except VerifyConfigError as e:
            raise click.UsageError(f"Invalid --eval-verify command: {e}") from None

    if continue_session and resume_session is not None:
        raise click.UsageError("Cannot combine --continue with --resume.")

    wants_resume = continue_session or resume_session is not None
    if wants_resume and (
        serve or swarm_file is not None or eval_file is not None or doctor
    ):
        raise click.UsageError(
            "Cannot combine --continue/--resume with --serve, --swarm-file, --eval-file, or --doctor."
        )
    if resume_session == "__PICK__" and prompt is not None:
        raise click.UsageError(
            "Cannot combine interactive --resume (without an id) with --prompt; "
            "pass --resume <id> or --continue instead."
        )

    if (
        auto_approve
        and permission_mode is not None
        and permission_mode != "full_access"
    ):
        raise click.UsageError(
            f"Cannot combine --auto-approve with --permission-mode {permission_mode}."
        )
    explicit_permission_mode: PermissionMode | None = (
        "full_access"
        if auto_approve
        else (
            cast(PermissionMode, permission_mode)
            if permission_mode is not None
            else None
        )
    )
    resolved_permission_mode: PermissionMode = explicit_permission_mode or "supervised"

    console = Console()

    if doctor:
        sys.exit(
            _run_doctor(console, mcp_config_path=mcp_config, mcp_enabled=not no_mcp)
        )

    if profile == "safe":
        sandbox_type = "docker"
        auto_approve = False
        explicit_permission_mode = "supervised"
        resolved_permission_mode = "supervised"
        console.print(
            "[bold green]Profile: safe[/bold green] "
            "(sandbox=docker, approvals=ask, subagents=read-only)"
        )

    if serve:
        import uvicorn

        from maverick_harness.server.app import (
            API_VERSION,
            create_app,
            get_static_ui_dir,
        )
        from maverick_harness.server.lifecycle import (
            ReadyNotifyingServer,
            bind_listen_socket,
            emit_ready_json,
            stderr_uvicorn_log_config,
            watch_parent_pid,
        )
        from maverick_harness.store.sessions import (
            DatabaseLockedError,
            NewerSchemaError,
        )

        if parent_pid is not None and parent_pid <= 0:
            raise click.UsageError("--parent-pid must be a positive integer.")

        use_lifecycle_server = ready_json or port == 0 or parent_pid is not None
        listen_sock: socket.socket | None = None
        bound_port = port
        try:
            if use_lifecycle_server:
                listen_sock, bound_port = bind_listen_socket(host, port)
            else:
                _check_port_available(host, port)
        except (RuntimeError, ValueError) as e:
            click.echo(f"[error] {e}", err=True)
            sys.exit(1)

        serve_console = Console(stderr=True) if ready_json else console
        serve_default_model = _resolve_startup_model(
            model, interactive=False, console=serve_console, allow_empty=True
        )
        try:
            app = create_app(
                allow_api_auto_approve=allow_api_auto_approve,
                default_model=serve_default_model if model else "",
                default_model_explicit=bool(model),
                default_context_window=context_window,
                default_max_context_tokens=max_context_tokens,
                default_compaction_target=compaction_target,
                default_summarizer=summarizer,
                default_trace_summaries=trace_summaries,
                acquire_db_lock=not session_locks,
                session_locks=session_locks,
                mcp_config_path=mcp_config,
                mcp_enabled=not no_mcp,
                trace_sessions=not no_trace,
                verify_command=verify_command,
                provenance_check=cast(ProvenanceCheckSetting | None, provenance_check),
                max_turn_cost=max_turn_cost,
                max_session_cost=max_session_cost,
                max_turn_tokens=max_turn_tokens,
                max_session_tokens=max_session_tokens,
                cache_ttl=cache_ttl,
            )
        except (DatabaseLockedError, NewerSchemaError) as e:
            if listen_sock is not None:
                listen_sock.close()
            click.echo(f"[error] {e}", err=True)
            sys.exit(1)

        ui_proc: subprocess.Popen[bytes] | None = None
        if not ready_json:
            has_static_ui = get_static_ui_dir() is not None
            if has_static_ui:
                ui_url = f"http://{host}:{bound_port}/#token={app.state.api_token}"
                console.print(
                    f"[bold cyan]Mel Control Plane & Web UI:[/bold cyan] http://{host}:{bound_port}\n"
                    f"[bold yellow]Bearer Token:[/bold yellow] {app.state.api_token}\n"
                    f"[bold green]One-click Web UI:[/bold green] {ui_url}"
                )
            else:
                ui_url = f"http://localhost:5173/#token={app.state.api_token}"
                console.print(
                    f"[bold cyan]Mel Control Plane API:[/bold cyan] http://{host}:{bound_port}\n"
                    f"[bold yellow]Bearer Token:[/bold yellow] {app.state.api_token}\n"
                    f"[bold green]Dev Web UI:[/bold green] {ui_url}\n"
                    "[dim]Tip: run `cd ui && npm run build:static` to serve the Web UI directly on this port.[/dim]"
                )
            should_open = (has_static_ui and not no_browser) or (
                open_browser and not no_browser
            )
            if should_open:
                if not has_static_ui:
                    ui_dir = Path.cwd() / "ui"
                    npm_bin = shutil.which("npm")
                    if npm_bin and (ui_dir / "node_modules").is_dir():
                        ui_proc = subprocess.Popen(
                            [npm_bin, "run", "dev"],
                            cwd=ui_dir,
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL,
                        )
                        console.print(
                            "[dim]Starting Web UI dev server in ui/ (Ctrl+C stops both)...[/dim]"
                        )
                    elif ui_dir.is_dir():
                        console.print(
                            "[yellow]ui/node_modules not found; run `cd ui && npm install` first.[/yellow]"
                        )

                def _open_later() -> None:
                    time.sleep(1.0 if has_static_ui else 1.5)
                    webbrowser.open(ui_url)

                threading.Thread(target=_open_later, daemon=True).start()

        from maverick_harness.server.workspaces import (
            terminate_active_folder_pickers,
        )

        watcher_stop: threading.Event | None = None
        try:

            def _on_ready(actual_port: int) -> None:
                if ready_json:
                    emit_ready_json(
                        host=host,
                        port=actual_port,
                        pid=os.getpid(),
                        version=str(getattr(app.state, "app_version", app.version)),
                        api_version=int(getattr(app.state, "api_version", API_VERSION)),
                    )

            uv_config = (
                uvicorn.Config(
                    app,
                    host=host,
                    port=bound_port,
                    log_config=stderr_uvicorn_log_config(),
                    timeout_graceful_shutdown=5,
                )
                if ready_json
                else uvicorn.Config(
                    app,
                    host=host,
                    port=bound_port,
                    timeout_graceful_shutdown=5,
                )
            )
            begin_shutdown = getattr(app.state, "begin_graceful_shutdown", None)

            def _on_exit() -> None:
                if callable(begin_shutdown):
                    begin_shutdown()

            uv_server = ReadyNotifyingServer(
                uv_config,
                on_ready=_on_ready if use_lifecycle_server else None,
                on_exit=_on_exit if callable(begin_shutdown) else None,
            )
            if use_lifecycle_server and parent_pid is not None:

                def _shutdown_on_parent_exit() -> None:
                    terminate_active_folder_pickers()
                    if callable(begin_shutdown):
                        with suppress(Exception):
                            begin_shutdown()
                    uv_server.should_exit = True

                watcher_stop, _ = watch_parent_pid(parent_pid, _shutdown_on_parent_exit)
            with suppress(KeyboardInterrupt):
                uv_server.run(
                    sockets=[listen_sock] if listen_sock is not None else None
                )
        finally:
            terminate_active_folder_pickers()
            if watcher_stop is not None:
                watcher_stop.set()
            with suppress(Exception):
                app.state.release_all_session_locks()
            app.state.session_store.close()
            if listen_sock is not None:
                with suppress(OSError):
                    listen_sock.close()
            if ui_proc is not None and ui_proc.poll() is None:
                ui_proc.terminate()
                try:
                    ui_proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    ui_proc.kill()
        return

    if eval_file is not None:
        if auto_approve and sandbox_type == "local" and not container_mode:
            try:
                _confirm_local_auto_approve(console, interactive=False, yes=yes)
            except RuntimeError as e:
                click.echo(f"[error] {e}", err=True)
                sys.exit(1)
        resolved_model = _resolve_startup_model(
            model, interactive=False, console=console
        )
        resolved_eval_traces_dir = (
            None if no_trace else (trace or default_eval_traces_dir(eval_file.stem))
        )
        code = asyncio.run(
            _run_eval_cli(
                eval_file=eval_file,
                model=resolved_model,
                concurrency=concurrency,
                read_only=read_only,
                max_steps=max_steps,
                context_window=context_window,
                compaction_target=compaction_target,
                summarizer=summarizer,
                trace_summaries=trace_summaries,
                auto_approve=auto_approve,
                container_mode=container_mode,
                sandbox_type=cast(Literal["local", "docker"], sandbox_type),
                docker_image=docker_image,
                traces_dir=resolved_eval_traces_dir,
                eval_output=eval_output,
                console=console,
                mcp_config_path=mcp_config,
                mcp_enabled=not no_mcp,
                eval_isolation=cast(EvalIsolation, eval_isolation),
                keep_eval_workspaces=keep_eval_workspaces,
                eval_include_user_policy=eval_include_user_policy,
                eval_kind=cast(EvalKindFilter, eval_kind),
                eval_trials=eval_trials,
                eval_verify=eval_verify or verify_command,
                max_suite_cost=max_suite_cost,
                cache_ttl=cache_ttl,
            )
        )
        sys.exit(code)

    if swarm_file is not None:
        if auto_approve and sandbox_type == "local" and not container_mode:
            try:
                _confirm_local_auto_approve(console, interactive=False, yes=yes)
            except RuntimeError as e:
                click.echo(f"[error] {e}", err=True)
                sys.exit(1)
        resolved_model = _resolve_startup_model(
            model, interactive=False, console=console
        )
        code = asyncio.run(
            _run_swarm_cli(
                swarm_file=swarm_file,
                model=resolved_model,
                concurrency=concurrency,
                read_only=read_only,
                max_steps=max_steps,
                context_window=context_window,
                compaction_target=compaction_target,
                summarizer=summarizer,
                trace_summaries=trace_summaries,
                auto_approve=auto_approve,
                container_mode=container_mode,
                sandbox_type=cast(Literal["local", "docker"], sandbox_type),
                docker_image=docker_image,
                traces_dir=trace,
                swarm_output=swarm_output,
                console=console,
                mcp_config_path=mcp_config,
                mcp_enabled=not no_mcp,
                cache_ttl=cache_ttl,
            )
        )
        sys.exit(code)

    cwd_resolved = Path.cwd().resolve()
    tui_manager: TuiSessionManager | None = None
    resumed_session: StoredSession | None = None
    resumed_lock: TuiSessionLock | None = None

    def _cleanup_resumed() -> None:
        if resumed_lock is not None:
            resumed_lock.release()
        if tui_manager is not None:
            tui_manager.close()

    if wants_resume:
        tui_manager = TuiSessionManager()
        try:
            if continue_session:
                resumed_session = tui_manager.latest_for_workspace(cwd_resolved)
                if resumed_session is None:
                    click.echo(
                        f"[error] No saved terminal sessions found for {cwd_resolved}.",
                        err=True,
                    )
                    _cleanup_resumed()
                    sys.exit(1)
            elif resume_session == "__PICK__":
                ws_sessions = tui_manager.list_for_workspace(cwd_resolved)
                if not ws_sessions:
                    click.echo(
                        f"[error] No saved terminal sessions found for {cwd_resolved}.",
                        err=True,
                    )
                    _cleanup_resumed()
                    sys.exit(1)
                pick_tbl = Table(title=f"Saved Terminal Sessions ({cwd_resolved.name})")
                pick_tbl.add_column("#", justify="right", style="bold cyan")
                pick_tbl.add_column("Session ID", style="cyan", no_wrap=True)
                pick_tbl.add_column("Title")
                pick_tbl.add_column("Model", style="dim")
                pick_tbl.add_column("Turns", justify="right")
                pick_tbl.add_column("Status")
                for idx, s in enumerate(ws_sessions, start=1):
                    st_label = (
                        "[yellow]in use[/yellow]"
                        if tui_manager.is_in_use(s.session_id)
                        else "[dim]idle[/dim]"
                    )
                    pick_tbl.add_row(
                        str(idx),
                        s.session_id,
                        rich_escape(s.title),
                        rich_escape(s.model_spec),
                        str(s.turns),
                        st_label,
                    )
                console.print(pick_tbl)
                try:
                    raw_pick = console.input(
                        f"[bold]Choose session [1-{len(ws_sessions)}] (or q to cancel): [/bold]"
                    ).strip()
                except (EOFError, KeyboardInterrupt):
                    _cleanup_resumed()
                    sys.exit(0)
                if not raw_pick or raw_pick.lower() in {"q", "quit", "cancel"}:
                    _cleanup_resumed()
                    sys.exit(0)
                if raw_pick.isdigit() and 1 <= int(raw_pick) <= len(ws_sessions):
                    resumed_session = ws_sessions[int(raw_pick) - 1]
                else:
                    try:
                        resumed_session = tui_manager.resolve_session(
                            raw_pick, workspace_root=cwd_resolved
                        )
                    except SessionLookupError as e:
                        click.echo(f"[error] {e}", err=True)
                        _cleanup_resumed()
                        sys.exit(1)
            else:
                assert resume_session is not None
                try:
                    resumed_session = tui_manager.resolve_session(
                        resume_session, workspace_root=cwd_resolved
                    )
                except SessionLookupError as e:
                    click.echo(f"[error] {e}", err=True)
                    _cleanup_resumed()
                    sys.exit(1)

            try:
                load_session_history(resumed_session)
            except DamagedSessionError as e:
                click.echo(f"[error] {e}", err=True)
                _cleanup_resumed()
                sys.exit(1)

            try:
                resumed_lock = tui_manager.acquire_lock(resumed_session.session_id)
            except SessionInUseError as e:
                click.echo(f"[error] {e}", err=True)
                _cleanup_resumed()
                sys.exit(1)

            loaded_workers_resume = load_worker_catalog(workspace_root=cwd_resolved)
            resolved_permission_mode = safe_restore_mode(
                resumed_session.permission_mode, explicit_permission_mode
            )
            if (
                ctx.get_parameter_source("agent_name") == ParameterSource.DEFAULT
                and resumed_session.agent_name in loaded_workers_resume.workers
            ):
                agent_name = resumed_session.agent_name
        except SystemExit:
            raise
        except Exception:
            _cleanup_resumed()
            raise

    loaded_workers = load_worker_catalog(workspace_root=Path.cwd())
    for w in loaded_workers.warnings:
        click.echo(f"[warning] Worker skipped: {w.format()}", err=True)
    if agent_name not in loaded_workers.workers:
        avail_agents = ", ".join(sorted(loaded_workers.workers))
        raise click.UsageError(
            f"Unknown agent '{agent_name}'. Available workers: {avail_agents}"
        )

    if resumed_session is not None and model is None and resumed_session.model_spec:
        resolved_model = resumed_session.model_spec
    else:
        resolved_model = _resolve_startup_model(
            model, interactive=(prompt is None), console=console
        )

    is_interactive = prompt is None
    _maybe_show_first_run_safety_notice(
        console, sandbox_type=sandbox_type, container_mode=container_mode
    )
    if (
        resolved_permission_mode == "full_access"
        and sandbox_type == "local"
        and not container_mode
    ):
        try:
            _confirm_local_auto_approve(console, interactive=is_interactive, yes=yes)
        except RuntimeError as e:
            _cleanup_resumed()
            click.echo(f"[error] {e}", err=True)
            sys.exit(1)

    effective_trace: Path | None = (
        None if no_trace else (trace or default_trace_path(agent_name))
    )

    try:
        check_ollama_model_ready(resolved_model)
        if sandbox_type == "docker":
            _check_docker_ready(interactive=is_interactive)
    except (ValueError, RuntimeError) as e:
        _cleanup_resumed()
        click.echo(f"[error] {e}", err=True)
        sys.exit(1)

    def _approve_docker_start(message: str) -> bool:
        ans = (
            console.input(f"[bold yellow]{message} [Y/n]: [/bold yellow]")
            .strip()
            .lower()
        )
        return ans in {"", "y", "yes"}

    daemon_approver = _approve_docker_start if prompt is None else None
    try:
        sandbox: SandboxBackend = (
            DockerSandbox(image=docker_image, daemon_approver=daemon_approver)
            if sandbox_type == "docker"
            else LocalSandbox(
                allow_outside_workspace=container_mode,
                persistent=container_mode,
            )
        )
    except RuntimeError as e:
        _cleanup_resumed()
        click.echo(f"[error] {e}", err=True)
        sys.exit(1)
    prov_tracker: ProvenanceTracker | None = None
    if resumed_session is not None:
        try:
            prov_store = ProvenanceStore()
            prov_store.prune_older_than()
            prov_tracker = ProvenanceTracker(
                surface="tui",
                session_id=resumed_session.session_id,
                workspace_root=cwd_resolved,
                store=prov_store,
            )
        except Exception:  # noqa: BLE001
            prov_tracker = None
    policy = build_policy(
        mode=resolved_permission_mode,
        container_mode=container_mode,
        sandbox_type="docker" if sandbox_type == "docker" else "local",
        workspace_root=cwd_resolved,
        provenance_check=provenance_check,
        provenance_tracker=prov_tracker,
        allow_project_commands=(prompt is None),
    )
    for policy_warn in policy.warnings:
        click.echo(f"[warning] {policy_warn}", err=True)

    if prompt is not None:
        ctx_warning = check_ollama_context_mismatch(
            resolved_model, context_window=context_window
        )
        if ctx_warning:
            click.echo(f"[warning] {ctx_warning}", err=True)

        async def _run_headless_with_mcp() -> int:
            cwd = cwd_resolved
            mcp_cfg = resolve_mcp_config(
                workspace_root=cwd,
                mcp_config_path=mcp_config,
                mcp_enabled=not no_mcp,
            )
            for warning in format_mcp_config_warnings(mcp_cfg):
                click.echo(f"[warning] {warning}", err=True)
            proj_approval = _resolve_project_approval_for_cli(
                mcp_cfg,
                cwd,
                interactive=False,
                auto_approve=auto_approve,
                console=console,
            )
            _resolve_project_lsp_approval_for_cli(
                cwd,
                interactive=False,
                is_docker_sandbox=(sandbox_type == "docker"),
                console=console,
            )
            mcp_session = McpSession.from_config(
                mcp_cfg,
                policy=policy,
                approver=None,
                project_approval=proj_approval,
                interactive_project_approval=False,
            )
            effective_cache_ttl = resolve_cache_ttl(
                "cli", cli_override=cache_ttl, workspace_root=cwd
            )
            resumed_ts = (
                resumed_session.last_request_at or resumed_session.updated_at
                if resumed_session is not None
                else ""
            )
            resumed_prompt = (
                resolve_resumed_system_prompt(
                    resumed_session.system_prompt,
                    resumed_ts,
                    cache_ttl=effective_cache_ttl,
                )
                if resumed_session is not None
                else None
            )
            async with mcp_session:
                agent = build_agent_from_spec(
                    agent_name,
                    model_spec=resolved_model,
                    read_only_override=read_only,
                    max_steps_override=max_steps,
                    policy=policy,
                    approver=None,
                    sandbox=sandbox,
                    workspace_root=cwd,
                    autonomous=True,
                    catalog=loaded_workers.workers,
                    context_window=context_window,
                    max_context_tokens=max_context_tokens,
                    compaction_target_tokens=compaction_target,
                    summarizer=(
                        summarizer
                        if summarizer is not None
                        else _resolve_configured_summarizer(
                            summarizer_model,
                            workspace_root=cwd,
                            main_model=resolved_model,
                        )
                    ),
                    trace_summaries=trace_summaries,
                    mcp_session=mcp_session,
                    cache_ttl=effective_cache_ttl,
                    system_prompt_override=resumed_prompt,
                    model_override_explicit=(
                        model is not None or resumed_session is not None
                    ),
                )
                for w_warn in agent.worker_warnings:
                    click.echo(f"[warning] {w_warn}", err=True)
                for r_warn in agent.routing_warnings:
                    click.echo(f"[warning] {r_warn}", err=True)
                if effective_trace is not None:
                    base_out = default_outputs_dir()
                    try:
                        prune_old_output_dirs(base_out)
                    except OSError:
                        pass
                    if resumed_session is not None:
                        out_dir = session_outputs_dir(
                            "tui", resumed_session.session_id, base_dir=base_out
                        )
                    else:
                        import uuid as _uuid

                        out_dir = session_outputs_dir(
                            "cli", f"cli-{_uuid.uuid4().hex[:8]}", base_dir=base_out
                        )
                    agent.output_store.rebind_session_dir(out_dir, base_dir=base_out)
                if resumed_session is not None:
                    restore_history_onto_agent(agent, resumed_session)
                resolved_budget = load_budget_config(
                    workspace_root=cwd,
                    cli_max_turn_cost=max_turn_cost,
                    cli_max_session_cost=max_session_cost,
                    cli_max_turn_tokens=max_turn_tokens,
                    cli_max_session_tokens=max_session_tokens,
                )
                for b_warn in resolved_budget.warnings:
                    click.echo(f"[warning] {b_warn}", err=True)
                if resolved_budget.project_summary:
                    click.echo(
                        f"[budget] Project budget (.maverick/budget.toml): {resolved_budget.project_summary}",
                        err=True,
                    )
                headless_budget = BudgetTracker(
                    resolved_budget.limits,
                    project_limits=resolved_budget.project_limits,
                    warnings=resolved_budget.warnings,
                    cache_ttl=agent.cache_ttl,
                )
                if resumed_session is not None:
                    s_cost, s_tok, s_priced, s_warn = get_session_usage_totals(
                        "tui", resumed_session.session_id, refresh=True
                    )
                    headless_budget.seed_session_totals(
                        cost_usd=s_cost,
                        tokens=s_tok,
                        has_priced_calls=s_priced,
                        warning=s_warn,
                    )
                runner = HarnessRunner(
                    agent,
                    verify_command=verify_command,
                    surface="tui" if resumed_session is not None else "cli",
                    session_id=(
                        resumed_session.session_id
                        if resumed_session is not None
                        else ""
                    ),
                    budget_tracker=headless_budget,
                )
                if resumed_session is not None:
                    runner.seed_resumed_cache(
                        model_spec=resumed_session.model_spec,
                        agent_name=resumed_session.agent_name,
                        system_prompt=resumed_session.system_prompt,
                        cache_ttl=resumed_session.cache_ttl,
                        last_request_at=resumed_ts,
                        had_prior_turns=resumed_session.turns > 0,
                    )
                turn_stats: dict[str, int] = {}
                try:
                    rc = await _run_headless(
                        runner,
                        prompt,
                        trace_path=effective_trace,
                        stats=turn_stats if resumed_session is not None else None,
                    )
                    if resumed_session is not None and tui_manager is not None:
                        updated_rec = snapshot_agent_session(
                            agent,
                            session_id=resumed_session.session_id,
                            title=resumed_session.title,
                            created_at=resumed_session.created_at,
                            turns=resumed_session.turns + turn_stats.get("turns", 0),
                            input_tokens=resumed_session.input_tokens
                            + turn_stats.get("input_tokens", 0),
                            output_tokens=resumed_session.output_tokens
                            + turn_stats.get("output_tokens", 0),
                            cache_read_tokens=resumed_session.cache_read_tokens
                            + turn_stats.get("cache_read_tokens", 0),
                            requests=resumed_session.requests
                            + turn_stats.get("requests", 0),
                            compactions=resumed_session.compactions
                            + turn_stats.get("compactions", 0),
                            max_steps=max_steps,
                            last_request_at=runner.last_request_at,
                        )
                        tui_manager.save_session(updated_rec)
                    return rc
                finally:
                    await agent.aclose()

        try:
            code = asyncio.run(_run_headless_with_mcp())
        except (ValueError, RuntimeError) as e:
            sandbox.close()
            click.echo(f"[error] {e}", err=True)
            sys.exit(1)
        finally:
            _cleanup_resumed()
        sys.exit(code)

    approver = make_terminal_approver(console, policy, async_prompt=True)

    async def _run_tui_with_mcp() -> None:
        cwd = cwd_resolved
        mcp_cfg = resolve_mcp_config(
            workspace_root=cwd,
            mcp_config_path=mcp_config,
            mcp_enabled=not no_mcp,
        )
        for warning in format_mcp_config_warnings(mcp_cfg):
            click.echo(f"[warning] {warning}", err=True)
        proj_approval = _resolve_project_approval_for_cli(
            mcp_cfg,
            cwd,
            interactive=True,
            auto_approve=auto_approve or resolved_permission_mode == "full_access",
            console=console,
        )
        _resolve_project_lsp_approval_for_cli(
            cwd,
            interactive=True,
            is_docker_sandbox=(sandbox_type == "docker"),
            console=console,
        )
        if proj_approval == "approved":
            # Reload freshly from disk and re-verify those exact parsed bytes match approval.
            mcp_cfg = resolve_mcp_config(
                workspace_root=cwd,
                mcp_config_path=mcp_config,
                mcp_enabled=not no_mcp,
            )
            proj_approval = approval_state_for_config(mcp_cfg, cwd)
        mcp_session = McpSession.from_config(
            mcp_cfg,
            policy=policy,
            approver=approver,
            project_approval=proj_approval,
            interactive_project_approval=False,
        )
        effective_cache_ttl = resolve_cache_ttl(
            "tui", cli_override=cache_ttl, workspace_root=cwd
        )
        resumed_ts = (
            resumed_session.last_request_at or resumed_session.updated_at
            if resumed_session is not None
            else ""
        )
        resumed_prompt = (
            resolve_resumed_system_prompt(
                resumed_session.system_prompt,
                resumed_ts,
                cache_ttl=effective_cache_ttl,
            )
            if resumed_session is not None
            else None
        )
        async with mcp_session:
            agent = build_agent_from_spec(
                agent_name,
                model_spec=resolved_model,
                read_only_override=read_only,
                max_steps_override=max_steps,
                policy=policy,
                approver=approver,
                sandbox=sandbox,
                workspace_root=cwd,
                autonomous=False,
                catalog=loaded_workers.workers,
                context_window=context_window,
                max_context_tokens=max_context_tokens,
                compaction_target_tokens=compaction_target,
                summarizer=(
                    summarizer
                    if summarizer is not None
                    else _resolve_configured_summarizer(
                        summarizer_model,
                        workspace_root=cwd,
                        main_model=resolved_model,
                    )
                ),
                trace_summaries=trace_summaries,
                mcp_session=mcp_session,
                cache_ttl=effective_cache_ttl,
                system_prompt_override=resumed_prompt,
                model_override_explicit=(
                    model is not None or resumed_session is not None
                ),
            )
            for w_warn in agent.worker_warnings:
                console.print(f"[yellow]Warning:[/yellow] {rich_escape(w_warn)}")
            for r_warn in agent.routing_warnings:
                console.print(f"[yellow]Warning:[/yellow] {rich_escape(r_warn)}")
            if resumed_session is not None:
                restore_history_onto_agent(agent, resumed_session)
            resolved_budget = load_budget_config(
                workspace_root=cwd,
                cli_max_turn_cost=max_turn_cost,
                cli_max_session_cost=max_session_cost,
                cli_max_turn_tokens=max_turn_tokens,
                cli_max_session_tokens=max_session_tokens,
            )
            tui_budget = BudgetTracker(
                resolved_budget.limits,
                project_limits=resolved_budget.project_limits,
                warnings=resolved_budget.warnings,
                cache_ttl=agent.cache_ttl,
            )
            runner = HarnessRunner(
                agent,
                verify_command=verify_command,
                budget_tracker=tui_budget,
            )
            try:
                await run_tui(
                    runner,
                    read_only=read_only,
                    max_steps_override=max_steps,
                    trace_path=effective_trace,
                    mcp_session=mcp_session,
                    console=console,
                    session_manager=tui_manager,
                    initial_session=resumed_session,
                    session_lock=resumed_lock,
                    explicit_permission_mode=explicit_permission_mode,
                )
            finally:
                await agent.aclose()

    try:
        asyncio.run(_run_tui_with_mcp())
    except (ValueError, RuntimeError) as e:
        sandbox.close()
        click.echo(f"[error] {e}", err=True)
        sys.exit(1)
    finally:
        _cleanup_resumed()


@main.command("doctor")
@click.option(
    "--mcp-config",
    "mcp_config",
    type=click.Path(path_type=Path),
    default=None,
    help="Use only this MCP config JSON file instead of ~/.maverick/mcp.json.",
)
@click.option(
    "--no-mcp",
    "no_mcp",
    is_flag=True,
    default=False,
    help="Skip MCP server checks.",
)
@click.option(
    "--models",
    "show_models",
    is_flag=True,
    default=False,
    help="Also print the available model pool joined with the capability registry.",
)
def doctor_cmd(mcp_config: Path | None, no_mcp: bool, show_models: bool) -> None:
    """Check Python, uv, API keys, Ollama, Docker, MCP servers, and Web UI readiness."""
    if mcp_config is not None and no_mcp:
        raise click.UsageError("Cannot combine --mcp-config with --no-mcp.")
    sys.exit(
        _run_doctor(
            Console(),
            mcp_config_path=mcp_config,
            mcp_enabled=not no_mcp,
            show_models=show_models,
        )
    )


def _resolve_configured_summarizer(
    cli_summarizer_model: str | None,
    *,
    workspace_root: Path,
    main_model: str,
) -> HistorySummarizer | None:
    """Resolve summarizer from ``--summarizer-model`` or ``[models].summarizer``."""
    if cli_summarizer_model:
        return make_llm_summarizer(cli_summarizer_model)
    cfg = load_models_config(workspace_root)
    if not cfg.candidates_for_role("summarizer"):
        return None
    pool = build_model_pool(probe_timeout=0.35)
    res = resolve_role_model(
        "summarizer",
        pool=pool,
        main_model=main_model,
        config=cfg,
        req=CapabilityRequirement(requires_tools=False),
    )
    for skip in res.skipped:
        click.echo(f"[warning] Role 'summarizer' {skip.format()}", err=True)
    return make_llm_summarizer(res.model_spec) if res.model_spec else None


@main.command("models")
@click.option(
    "--json",
    "as_json",
    is_flag=True,
    default=False,
    help="Print available models, capabilities, and unavailable providers as JSON.",
)
def models_cmd(as_json: bool) -> None:
    """Show the live available model pool joined with the capability registry."""
    load_harness_env()
    pool = build_model_pool(
        ollama_models=detect_local_ollama_models(),
        lmstudio_models=detect_local_lmstudio_models(),
        load_env=False,
    )
    caps = build_pool_capabilities(pool, probe_ollama=True)
    if as_json:
        cwd_root = Path.cwd()
        cfg = load_models_config(cwd_root)
        pool_default = (
            DEFAULT_MODEL
            if "openai" in pool.models_by_provider
            else (
                DEFAULT_ANTHROPIC_MODEL
                if "anthropic" in pool.models_by_provider
                else (
                    DEFAULT_OPENROUTER_MODEL
                    if "openrouter" in pool.models_by_provider
                    else (pool.all_models[0] if pool.all_models else "")
                )
            )
        )
        roles = resolve_all_roles(
            pool=pool,
            main_model=pool_default,
            config=cfg,
            probe_ollama=False,
        )
        payload = {
            **pool.to_dict(),
            "capabilities": [c.to_dict() for c in caps],
            "roles": [r.to_dict() for r in roles],
            "fallback": list(cfg.fallback),
            "config_warnings": list(cfg.warnings),
        }
        click.echo(json.dumps(payload, indent=2))
        return
    _print_models_registry(Console(), pool, probe_ollama=True, caps=caps)


@main.command("init")
@click.option(
    "--env-file",
    type=click.Path(path_type=Path),
    default=None,
    help="Path to write configuration (defaults to ~/.maverick/.env).",
)
def init_cmd(env_file: Path | None) -> None:
    """Interactive first-run setup to configure Ollama or cloud API keys."""
    sys.exit(_run_init(Console(), env_file=env_file))


@main.command("replay")
@click.argument("trace_file", type=click.Path(path_type=Path), required=False)
@click.option(
    "--last",
    "use_last",
    is_flag=True,
    default=False,
    help="Open the most recent trace in ~/.maverick/traces/ (or ./traces/).",
)
@click.option(
    "--show-summaries",
    is_flag=True,
    default=False,
    help="Print captured compaction summary blocks from the trace.",
)
@click.option(
    "--diff-summaries",
    is_flag=True,
    default=False,
    help="Print unified diffs between consecutive compaction summaries.",
)
def replay_cmd(
    trace_file: Path | None,
    use_last: bool,
    show_summaries: bool,
    diff_summaries: bool,
) -> None:
    """Inspect a recorded JSONL session trace (or use --last for the newest trace)."""
    target = trace_file
    if use_last or target is None:
        target = find_latest_trace()
        if target is None:
            click.echo(
                "[error] No trace files found in ~/.maverick/traces/ or ./traces/.",
                err=True,
            )
            sys.exit(1)
    if not target.is_file():
        click.echo(f"[error] Trace file not found: {target}", err=True)
        sys.exit(1)

    events = load_trace(target)
    analysis = analyze_trace(events)
    console = Console()
    console.print(
        f"[bold cyan]Trace Replay:[/bold cyan] {target}\n"
        f"  events={analysis.total_events} • tool_calls={analysis.tool_calls} • "
        f"steps={analysis.requests} • compactions={analysis.compactions} • "
        f"tokens={analysis.input_tokens:,} in ({analysis.cache_read_tokens:,} cached) / "
        f"{analysis.output_tokens:,} out • status={analysis.failure_kind}",
        soft_wrap=True,
    )
    if show_summaries:
        click.echo(format_trace_summaries(events))
    if diff_summaries:
        click.echo(diff_consecutive_trace_summaries(events))


@main.command("acp")
@click.option(
    "--agent",
    "agent_name",
    type=str,
    default="build",
    show_default=True,
    help="Worker/agent persona for new ACP sessions.",
)
@click.option(
    "--model",
    default=None,
    help="Model spec in 'provider:model' format (auto-detects keys or local Ollama if omitted).",
)
@click.option(
    "--sandbox",
    "sandbox_type",
    type=click.Choice(["local", "docker"]),
    default="local",
    show_default=True,
    help="Sandbox backend for ACP sessions ('local' or 'docker').",
)
@click.option(
    "--docker-image",
    default=DEFAULT_DOCKER_IMAGE,
    show_default=True,
    help="Docker image used when --sandbox=docker.",
)
@click.option(
    "--context-window",
    type=int,
    default=None,
    help="Override context window size in tokens.",
)
@click.option(
    "--max-context-tokens",
    type=int,
    default=None,
    help=(
        "Absolute context cap in tokens: triggers compaction at this limit on any "
        "model and disables automatic switching to a bigger-window model."
    ),
)
@click.option(
    "--yes",
    "-y",
    "ignored_yes",
    is_flag=True,
    default=False,
    hidden=True,
)
@click.option(
    "--auto-approve",
    "ignored_auto_approve",
    is_flag=True,
    default=False,
    hidden=True,
)
@click.option(
    "--mcp-config",
    "mcp_config",
    type=click.Path(path_type=Path),
    default=None,
    help="Use only this MCP config JSON file instead of ~/.maverick/mcp.json.",
)
@click.option(
    "--no-mcp",
    "no_mcp",
    is_flag=True,
    default=False,
    help="Disable all MCP servers for this ACP session.",
)
@click.option(
    "--no-trace",
    "no_trace",
    is_flag=True,
    default=False,
    help="Disable automatic JSONL trace logging for ACP sessions.",
)
@click.option(
    "--verify",
    "verify_command",
    type=str,
    default=None,
    help="Verify command to run after file-editing turns (overrides .maverick/verify.toml).",
)
@click.option(
    "--provenance-check",
    "provenance_check",
    type=click.Choice(["off", "default", "always"]),
    default=None,
    help="Ask before running files written or downloaded by the agent (off | default | always).",
)
@click.option(
    "--max-turn-cost",
    "max_turn_cost",
    type=float,
    default=None,
    help="Maximum estimated USD cost per turn.",
)
@click.option(
    "--max-session-cost",
    "max_session_cost",
    type=float,
    default=None,
    help="Maximum estimated USD cost across the session.",
)
@click.option(
    "--max-turn-tokens",
    "max_turn_tokens",
    type=int,
    default=None,
    help="Maximum uncached input + output tokens per turn.",
)
@click.option(
    "--max-session-tokens",
    "max_session_tokens",
    type=int,
    default=None,
    help="Maximum uncached input + output tokens across the session.",
)
@click.option(
    "--cache-ttl",
    "cache_ttl",
    type=click.Choice(["5m", "1h", "off"], case_sensitive=False),
    default=None,
    help="Override prompt-cache lifetime (5m, 1h, or off; default 1h in ACP/Zed).",
)
def acp_cmd(
    agent_name: str,
    model: str | None,
    sandbox_type: str,
    docker_image: str,
    context_window: int | None,
    max_context_tokens: int | None,
    ignored_yes: bool,
    ignored_auto_approve: bool,
    mcp_config: Path | None,
    no_mcp: bool,
    no_trace: bool,
    verify_command: str | None,
    provenance_check: str | None,
    max_turn_cost: float | None,
    max_session_cost: float | None,
    max_turn_tokens: int | None,
    max_session_tokens: int | None,
    cache_ttl: str | None,
) -> None:
    """Run Mel Harness as an Agent Client Protocol (ACP) stdio agent."""
    import stat

    from maverick_harness.acp.server import run_acp_stdio

    if mcp_config is not None and no_mcp:
        raise click.UsageError("Cannot combine --mcp-config with --no-mcp.")
    if verify_command is not None:
        try:
            build_flag_verify_config(verify_command)
        except VerifyConfigError as e:
            raise click.UsageError(f"Invalid --verify command: {e}") from None

    loaded_acp_workers = load_worker_catalog(workspace_root=Path.cwd())
    for w in loaded_acp_workers.warnings:
        click.echo(f"[warning] Worker skipped: {w.format()}", err=True)
    if agent_name not in loaded_acp_workers.workers:
        avail_agents = ", ".join(sorted(loaded_acp_workers.workers))
        raise click.UsageError(
            f"Unknown agent '{agent_name}'. Available workers: {avail_agents}"
        )

    if ignored_yes or ignored_auto_approve:
        click.echo(
            "Note: --yes/--auto-approve are ignored in ACP mode; "
            "the client's permission mode decides.",
            err=True,
        )
    try:
        stdin_mode: int | None = os.fstat(sys.stdin.fileno()).st_mode
    except (OSError, ValueError):
        stdin_mode = None
    if sys.stdin.isatty() or (
        stdin_mode is not None
        and not (stat.S_ISFIFO(stdin_mode) or stat.S_ISSOCK(stdin_mode))
    ):
        click.echo(
            "mel acp is meant to be started by an editor over stdio "
            "(stdin must be a pipe). See the README's Zed section.",
            err=True,
        )
        sys.exit(2)

    os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")
    err_console = Console(stderr=True)
    resolved_model = _resolve_startup_model(
        model, interactive=False, console=err_console
    )
    key_for_provider = {
        "openai": "OPENAI_API_KEY",
        "anthropic": "ANTHROPIC_API_KEY",
        "openrouter": "OPENROUTER_API_KEY",
    }
    notice: str | None = None
    if model is None:
        # Mel chose the model: warn if that happened because no keys were found.
        if not any(os.getenv(k) for k in key_for_provider.values()):
            notice = (
                f"No API keys found, so Mel is using {resolved_model}. "
                "Run `mel init` or put your keys in ~/.maverick/.env, then restart the agent."
            )
    else:
        provider = resolved_model.split(":", 1)[0]
        needed = key_for_provider.get(provider)
        if needed and not os.getenv(needed):
            notice = (
                f"{needed} isn't set, so {resolved_model} won't work. "
                "Put it in ~/.maverick/.env, then restart the agent."
            )
    if notice:
        click.echo(f"[warning] {notice}", err=True)

    asyncio.run(
        run_acp_stdio(
            default_model=resolved_model,
            agent_name=agent_name,
            sandbox_type=cast(Literal["local", "docker"], sandbox_type),
            docker_image=docker_image,
            context_window=context_window,
            max_context_tokens=max_context_tokens,
            startup_notice=notice,
            mcp_config_path=mcp_config,
            mcp_enabled=not no_mcp,
            trace_sessions=not no_trace,
            verify_command=verify_command,
            provenance_check=cast(ProvenanceCheckSetting | None, provenance_check),
            max_turn_cost=max_turn_cost,
            max_session_cost=max_session_cost,
            max_turn_tokens=max_turn_tokens,
            max_session_tokens=max_session_tokens,
            cache_ttl=cache_ttl,
            model_override_explicit=(model is not None),
        )
    )


@main.group("mcp")
def mcp_group() -> None:
    """Inspect and manage MCP server configurations and project approvals."""


@mcp_group.command("status")
@click.option(
    "--workspace",
    type=click.Path(path_type=Path),
    default=None,
    help="Workspace folder to inspect (defaults to current working directory).",
)
def mcp_status_cmd(workspace: Path | None) -> None:
    """Show user and project MCP configs, approval states, and configured servers."""
    ws = (workspace or Path.cwd()).resolve()
    user_path = default_user_mcp_config_path()
    proj_path = project_mcp_config_path(ws)
    cfg = resolve_mcp_config(workspace_root=ws)

    click.echo(
        f"User config:    {user_path} ({'present' if user_path.is_file() else 'not found'})"
    )
    if proj_path.is_file():
        st = approval_state(proj_path, ws)
        click.echo(f"Project config: {proj_path} (approval: {st})")
    else:
        click.echo(f"Project config: {proj_path} (not found)")

    for warning in format_mcp_config_warnings(cfg):
        click.echo(f"[warning] {warning}", err=True)

    if cfg.servers:
        click.echo("Servers:")
        for entry in cfg.servers:
            extra = f" — {entry.reason}" if entry.reason else ""
            tr = entry.transport or "unknown"
            click.echo(
                f"  - {entry.name} [{entry.source}, {tr}]: {entry.status}{extra}"
            )
    else:
        click.echo("Servers: (none)")

    stored = list_project_approvals()
    if stored:
        click.echo("Stored project approvals:")
        for path_str, rec in sorted(stored.items()):
            click.echo(
                f"  - {path_str}: {rec.get('decision', 'unknown')} "
                f"(updated {rec.get('updated_at', 'unknown')})"
            )


@mcp_group.command("approve")
@click.argument("config_path", type=click.Path(path_type=Path), required=False)
@click.option(
    "--workspace",
    type=click.Path(path_type=Path),
    default=None,
    help="Workspace folder for relative script hashing (defaults to current directory).",
)
def mcp_approve_cmd(config_path: Path | None, workspace: Path | None) -> None:
    """Inspect a project .maverick/mcp.json and approve its fingerprint."""
    ws = (workspace or Path.cwd()).resolve()
    target = (config_path or project_mcp_config_path(ws)).resolve()
    if not target.is_file():
        click.echo(f"[error] Project MCP config not found: {target}", err=True)
        sys.exit(1)

    summary = build_project_approval_summary(target, ws)
    click.echo(summary.format_text())
    if click.confirm("Approve this project MCP config?", default=False):
        try:
            record_project_approval(
                target, ws, "approved", expected_fingerprint=summary.fingerprint
            )
        except ApprovalFingerprintMismatchError as e:
            click.echo(f"[error] {e}", err=True)
            sys.exit(1)
        click.echo(f"Approved: {target}")
    else:
        click.echo("Not approved.")


@mcp_group.command("revoke")
@click.argument("config_path", type=click.Path(path_type=Path), required=False)
@click.option(
    "--workspace",
    type=click.Path(path_type=Path),
    default=None,
    help="Workspace folder containing .maverick/mcp.json (defaults to current directory).",
)
def mcp_revoke_cmd(config_path: Path | None, workspace: Path | None) -> None:
    """Remove a stored approval or decline for a project .maverick/mcp.json."""
    ws = (workspace or Path.cwd()).resolve()
    target = (config_path or project_mcp_config_path(ws)).resolve()
    removed = revoke_project_approval(target)
    if removed:
        click.echo(f"Revoked approval for: {target}")
    else:
        click.echo(f"No stored approval found for: {target}")


@main.group("lsp")
def lsp_group() -> None:
    """Inspect language servers and manage project LSP approvals."""


@lsp_group.command("status")
@click.option(
    "--workspace",
    type=click.Path(path_type=Path),
    default=None,
    help="Workspace folder to inspect (defaults to current directory).",
)
def lsp_status_cmd(workspace: Path | None) -> None:
    """Show detected language servers, config, and project LSP approval status."""
    ws = (workspace or Path.cwd()).resolve()
    cfg = load_lsp_config(ws)
    artifacts = discover_project_lsp_artifacts(ws)
    state = approval_state_for_workspace(ws, artifacts=artifacts)

    click.echo(f"Workspace:           {ws}")
    click.echo(f"Enabled:             {cfg.enabled}")
    click.echo(f"Diagnostics on edit: {cfg.diagnostics_on_edit}")
    click.echo(
        f"Timeouts:            lookup={cfg.request_timeout_seconds:g}s, "
        f"edit={cfg.edit_diagnostics_timeout_seconds:g}s, "
        f"startup={cfg.startup_timeout_seconds:g}s, "
        f"idle={cfg.idle_timeout_seconds:g}s"
    )
    click.echo(f"Approvals store:     {default_lsp_approvals_path()}")
    click.echo(f"Project approval:    {state}")
    for warn in cfg.warnings:
        click.echo(f"[warning] {warn}", err=True)

    click.echo("Servers:")
    for lang in SUPPORTED_LANGUAGES:
        res = resolve_lsp_server(lang, ws, config=cfg)
        if res.command is not None:
            extras: list[str] = [res.source]
            if lang == "python" and res.python_path is not None:
                extras.append(f"python={res.python_path}")
            if lang == "typescript" and res.tsdk_path is not None:
                kind = "project" if res.uses_project_code else "global"
                extras.append(f"{kind}_tsdk={res.tsdk_path}")
            click.echo(f"  - {lang}: {res.command[0]} ({', '.join(extras)})")
        else:
            click.echo(f"  - {lang}: unavailable — {res.unavailable_reason}")

    if artifacts.has_any:
        summary_text, _fp = build_project_lsp_approval_summary(ws, artifacts=artifacts)
        click.echo(summary_text)


@lsp_group.command("approve")
@click.option(
    "--workspace",
    type=click.Path(path_type=Path),
    default=None,
    help="Workspace folder to approve (defaults to current directory).",
)
@click.option(
    "--yes",
    "-y",
    is_flag=True,
    default=False,
    help="Approve without interactive confirmation prompt.",
)
def lsp_approve_cmd(workspace: Path | None, yes: bool) -> None:
    """Inspect a project's local LSP servers/runtimes and approve their fingerprint."""
    ws = (workspace or Path.cwd()).resolve()
    artifacts = discover_project_lsp_artifacts(ws)
    if not artifacts.has_any:
        click.echo(f"No project-local LSP servers or runtimes found in {ws}.")
        return
    summary_text, fp_digest = build_project_lsp_approval_summary(
        ws, artifacts=artifacts
    )
    click.echo(summary_text)
    if yes or click.confirm(
        "Approve these project LSP servers/runtimes?", default=False
    ):
        try:
            record_lsp_approval(
                ws,
                "approved",
                expected_fingerprint=fp_digest,
                artifacts=artifacts,
            )
        except LspApprovalFingerprintMismatchError as e:
            click.echo(f"[error] {e}", err=True)
            sys.exit(1)
        click.echo(f"Approved project LSP for: {ws}")
    else:
        click.echo("Not approved.")


@lsp_group.command("revoke")
@click.option(
    "--workspace",
    type=click.Path(path_type=Path),
    default=None,
    help="Workspace folder to revoke (defaults to current directory).",
)
def lsp_revoke_cmd(workspace: Path | None) -> None:
    """Remove a stored approval or decline for a workspace's project LSP."""
    ws = (workspace or Path.cwd()).resolve()
    removed = revoke_lsp_approval(ws)
    if removed:
        click.echo(f"Revoked project LSP approval for: {ws}")
    else:
        click.echo(f"No stored project LSP approval found for: {ws}")


@main.group("sessions")
def sessions_group() -> None:
    """List and manage saved terminal sessions."""


@sessions_group.command("list")
@click.option(
    "--all",
    "show_all",
    is_flag=True,
    default=False,
    help="List saved terminal sessions across all folders (default: current folder only).",
)
def sessions_list_cmd(show_all: bool) -> None:
    """List saved terminal sessions."""
    console = Console()
    cwd = Path.cwd().resolve()
    mgr = TuiSessionManager()
    try:
        items = mgr.list_all() if show_all else mgr.list_for_workspace(cwd)
        if not items:
            scope = "anywhere" if show_all else f"for {cwd}"
            console.print(f"[dim]No saved terminal sessions {scope}.[/dim]")
            return
        tbl = Table(
            title="Saved Terminal Sessions"
            if show_all
            else f"Saved Terminal Sessions ({cwd.name})"
        )
        tbl.add_column("Session ID", style="bold cyan", no_wrap=True)
        tbl.add_column("Title")
        tbl.add_column("Agent", style="dim")
        tbl.add_column("Model", style="dim")
        tbl.add_column("Turns", justify="right")
        if show_all:
            tbl.add_column("Workspace", style="dim")
        tbl.add_column("Updated", style="dim")
        tbl.add_column("Status")
        from maverick_harness.harness.timefmt import format_local_datetime

        for s in items:
            updated = format_local_datetime(s.updated_at or s.created_at)
            st_label = (
                "[yellow]in use[/yellow]"
                if mgr.is_in_use(s.session_id)
                else "[dim]idle[/dim]"
            )
            row = [
                s.session_id,
                rich_escape(s.title),
                rich_escape(s.agent_name),
                rich_escape(s.model_spec),
                str(s.turns),
            ]
            if show_all:
                row.append(rich_escape(s.workspace_root))
            row.extend([updated, st_label])
            tbl.add_row(*row)
        console.print(tbl)
    finally:
        mgr.close()


@sessions_group.command("delete")
@click.argument("session_ref")
def sessions_delete_cmd(session_ref: str) -> None:
    """Delete a saved terminal session by id or unique prefix."""
    cwd = Path.cwd().resolve()
    mgr = TuiSessionManager()
    try:
        try:
            target = mgr.resolve_session(session_ref, workspace_root=cwd)
        except SessionLookupError as ws_err:
            if ws_err.kind == "ambiguous":
                click.echo(f"[error] {ws_err}", err=True)
                sys.exit(1)
            try:
                target = mgr.resolve_session(session_ref, workspace_root=None)
            except SessionLookupError as all_err:
                click.echo(f"[error] {all_err}", err=True)
                sys.exit(1)
        try:
            mgr.delete_session(target.session_id)
        except SessionInUseError as e:
            click.echo(f"[error] {e}", err=True)
            sys.exit(1)
        delete_session_outputs(session_outputs_dir("tui", target.session_id))
        if default_provenance_db_path().exists():
            with suppress(Exception):
                ProvenanceStore().delete_session(target.session_id, surface="tui")
        click.echo(f"Deleted terminal session: {target.session_id}")
    finally:
        mgr.close()


@main.group("evals")
def evals_group() -> None:
    """Create and manage eval suites."""


@evals_group.command("mine")
@click.argument("trace_ref", required=False, default=None)
@click.option(
    "--last",
    "use_last",
    is_flag=True,
    default=False,
    help="Mine the most recent trace in ~/.maverick/traces or ./traces.",
)
@click.option(
    "--id",
    "case_id",
    type=str,
    default=None,
    help="Eval case id (default: derived from the trace filename).",
)
@click.option(
    "--suite",
    "suite_path",
    type=click.Path(path_type=Path),
    default=DEFAULT_MINED_SUITE,
    show_default=True,
    help="Target JSON eval suite file to append the mined case to.",
)
@click.option(
    "--verify",
    "verify_command",
    type=str,
    default=None,
    help="Shell verify_command that must pass after the agent runs.",
)
@click.option(
    "--verify-must-fail-before",
    is_flag=True,
    default=False,
    help="Require --verify to fail on the fresh copy before the agent runs (fail-to-pass).",
)
@click.option(
    "--expect-file",
    "expected_files",
    type=str,
    multiple=True,
    help="Expected file path created/present after the run (repeatable).",
)
@click.option(
    "--must-contain",
    "must_contain",
    type=str,
    multiple=True,
    help="Case-insensitive substring required in the final reply (repeatable).",
)
@click.option(
    "--setup-file",
    "setup_files",
    type=str,
    multiple=True,
    help="File to bundle into setup_files (PATH or DEST=SRC; repeatable).",
)
@click.option(
    "--must-succeed/--no-must-succeed",
    "must_succeed",
    default=None,
    help="Require the run to finish without error (auto-enabled for error traces).",
)
@click.option(
    "--allow-unreachable",
    is_flag=True,
    default=False,
    help="Allow mining traces whose failure_kind is model_unreachable (model never reached).",
)
@click.option(
    "--dry-run",
    is_flag=True,
    default=False,
    help="Show the drafted EvalCase JSON without writing to the suite file.",
)
def evals_mine_cmd(
    trace_ref: str | None,
    use_last: bool,
    case_id: str | None,
    suite_path: Path,
    verify_command: str | None,
    verify_must_fail_before: bool,
    expected_files: tuple[str, ...],
    must_contain: tuple[str, ...],
    setup_files: tuple[str, ...],
    must_succeed: bool | None,
    allow_unreachable: bool,
    dry_run: bool,
) -> None:
    """Mine a real failed JSONL trace into an EvalCase in tasks/mined_evals.json."""
    if trace_ref and use_last:
        raise click.UsageError("Cannot combine a trace path with --last.")
    if not trace_ref and not use_last:
        raise click.UsageError("Provide a trace path/name or pass --last.")
    if verify_must_fail_before and not (verify_command and verify_command.strip()):
        raise click.UsageError("--verify-must-fail-before requires --verify.")

    if use_last:
        target_trace = find_latest_trace()
        if target_trace is None:
            click.echo(
                "[error] No traces found in ~/.maverick/traces or ./traces.", err=True
            )
            sys.exit(1)
    else:
        assert trace_ref is not None
        try:
            target_trace = resolve_trace_input(trace_ref)
        except FileNotFoundError as e:
            click.echo(f"[error] {e}", err=True)
            sys.exit(1)

    try:
        loaded_setup = load_setup_file_args(setup_files, workspace_root=Path.cwd())
    except (FileNotFoundError, ValueError) as e:
        click.echo(f"[error] {e}", err=True)
        sys.exit(1)

    try:
        draft = mine_trace_file(
            target_trace,
            case_id=case_id,
            verify_command=verify_command,
            verify_must_fail_before=verify_must_fail_before,
            expected_files=expected_files,
            must_contain=must_contain,
            setup_files=loaded_setup,
            must_succeed=must_succeed,
            allow_unreachable=allow_unreachable,
        )
    except (ValueError, OSError, json.JSONDecodeError) as e:
        click.echo(f"[error] Could not mine trace '{target_trace}': {e}", err=True)
        sys.exit(1)

    click.echo(
        f"Mined draft from {draft.trace_label} "
        f"(failure_kind={draft.failure_kind}, agent={draft.case.agent_name}, "
        f"turns={draft.turn_count}):"
    )
    click.echo(
        json.dumps(serialize_eval_case(draft.case), indent=2, ensure_ascii=False)
    )
    click.echo(
        "Note: mined cases run against the current repo copy (use --setup-file for extra fixtures)."
    )
    for warning in draft.warnings:
        click.echo(f"[warning] {warning}", err=True)

    if dry_run:
        click.echo(f"Dry run: not written to {suite_path}.")
        return

    try:
        append_case_to_suite(draft.case, suite_path)
    except DuplicateEvalCaseError as e:
        click.echo(f"[error] {e}", err=True)
        sys.exit(1)
    except (ValueError, TypeError, OSError, json.JSONDecodeError) as e:
        click.echo(f"[error] Failed to update '{suite_path}': {e}", err=True)
        sys.exit(1)

    click.echo(f"Saved case '{draft.case.id}' to {suite_path}.")


@main.group("verify", invoke_without_command=True)
@click.pass_context
@click.option(
    "--workspace",
    type=click.Path(path_type=Path),
    default=None,
    help="Workspace folder (defaults to current working directory).",
)
@click.option(
    "--command",
    "-c",
    "verify_command",
    type=str,
    default=None,
    help="Explicit verify command to run instead of .maverick/verify.toml.",
)
@click.option(
    "--timeout",
    "timeout_seconds",
    type=int,
    default=None,
    help="Override timeout in seconds (1–1800).",
)
@click.option(
    "--sandbox",
    "sandbox_type",
    type=click.Choice(["local", "docker"]),
    default="local",
    show_default=True,
    help="Sandbox backend to execute verify in ('local' or 'docker').",
)
@click.option(
    "--docker-image",
    default=DEFAULT_DOCKER_IMAGE,
    show_default=True,
    help="Docker image used when --sandbox=docker.",
)
@click.option(
    "--approvals-file",
    "approvals_file",
    type=click.Path(path_type=Path),
    default=None,
    hidden=True,
)
def verify_group(
    ctx: click.Context,
    workspace: Path | None,
    verify_command: str | None,
    timeout_seconds: int | None,
    sandbox_type: str,
    docker_image: str,
    approvals_file: Path | None,
) -> None:
    """Run or manage the project's verify command (.maverick/verify.toml)."""
    if ctx.invoked_subcommand is not None:
        return
    ws = (workspace or Path.cwd()).resolve()
    try:
        res = resolve_verify_config(
            ws,
            explicit_command=verify_command,
            timeout_seconds=timeout_seconds,
            store_path=approvals_file,
        )
    except VerifyConfigError as e:
        click.echo(f"[error] {e}", err=True)
        sys.exit(1)
    if res.config is None:
        click.echo(
            "[error] No verify command configured. Run 'mel verify init' to create "
            ".maverick/verify.toml or pass --command.",
            err=True,
        )
        sys.exit(1)
    if not res.is_approved:
        click.echo(
            f"[error] Project .maverick/verify.toml is not approved "
            f"(state={res.approval_state}). Review it and run 'mel verify approve'.",
            err=True,
        )
        sys.exit(1)
    sandbox: SandboxBackend = (
        DockerSandbox(workspace_root=ws, image=docker_image)
        if sandbox_type == "docker"
        else LocalSandbox(workspace_root=ws)
    )
    try:
        outcome = run_verify_command(res.config, sandbox, workspace_root=ws)
    finally:
        sandbox.close()
    if outcome.output:
        click.echo(outcome.output)
    click.echo(
        f"[verify] {outcome.status} (exit={outcome.exit_code}, {outcome.duration_ms}ms)",
        err=True,
    )
    sys.exit(0 if outcome.status == "passed" else 1)


@verify_group.command("init")
@click.option(
    "--workspace",
    type=click.Path(path_type=Path),
    default=None,
    help="Workspace folder (defaults to current working directory).",
)
@click.option(
    "--command",
    "-c",
    "verify_command",
    type=str,
    default=None,
    help="Verify command to write into .maverick/verify.toml (otherwise suggests one).",
)
@click.option(
    "--timeout",
    "timeout_seconds",
    type=int,
    default=DEFAULT_VERIFY_TIMEOUT_SECONDS,
    show_default=True,
    help="Timeout in seconds (1–1800).",
)
@click.option(
    "--max-fix-attempts",
    "max_fix_attempts",
    type=int,
    default=DEFAULT_VERIFY_MAX_FIX_ATTEMPTS,
    show_default=True,
    help="Maximum automatic fix attempts per turn.",
)
@click.option(
    "--force",
    is_flag=True,
    default=False,
    help="Overwrite an existing .maverick/verify.toml.",
)
@click.option(
    "--yes",
    "-y",
    is_flag=True,
    default=False,
    help="Accept the suggested command without prompting.",
)
def verify_init_cmd(
    workspace: Path | None,
    verify_command: str | None,
    timeout_seconds: int,
    max_fix_attempts: int,
    force: bool,
    yes: bool,
) -> None:
    """Create .maverick/verify.toml with a suggested or chosen verify command."""
    ws = (workspace or Path.cwd()).resolve()
    target = verify_config_path(ws)
    if target.exists() and not force:
        click.echo(
            f"[error] {target} already exists. Pass --force to overwrite.",
            err=True,
        )
        sys.exit(1)

    cmd = verify_command
    if cmd is None:
        suggested = suggest_verify_command(ws)
        if suggested is not None:
            click.echo(f"Suggested verify command: {suggested}")
            if yes:
                cmd = suggested
            else:
                entered = click.prompt("Verify command", default=suggested).strip()
                cmd = entered
        else:
            if yes:
                click.echo(
                    "[error] Could not suggest a verify command for this folder; pass --command.",
                    err=True,
                )
                sys.exit(1)
            cmd = click.prompt("Verify command").strip()

    try:
        cfg = build_flag_verify_config(
            cmd,
            timeout_seconds=timeout_seconds,
            max_fix_attempts=max_fix_attempts,
        )
    except VerifyConfigError as e:
        click.echo(f"[error] {e}", err=True)
        sys.exit(1)

    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        format_verify_toml(
            cfg.command,
            timeout_seconds=cfg.timeout_seconds,
            max_fix_attempts=cfg.max_fix_attempts,
        ),
        encoding="utf-8",
    )
    click.echo(f"Wrote {target}")
    click.echo(
        "Review the file, then run 'mel verify approve' to enable automatic verify for this project."
    )


@verify_group.command("approve")
@click.option(
    "--workspace",
    type=click.Path(path_type=Path),
    default=None,
    help="Workspace folder (defaults to current working directory).",
)
@click.option(
    "--yes",
    "-y",
    is_flag=True,
    default=False,
    help="Approve without interactive confirmation.",
)
@click.option(
    "--approvals-file",
    "approvals_file",
    type=click.Path(path_type=Path),
    default=None,
    hidden=True,
)
def verify_approve_cmd(
    workspace: Path | None,
    yes: bool,
    approvals_file: Path | None,
) -> None:
    """Approve this project's .maverick/verify.toml fingerprint."""
    ws = (workspace or Path.cwd()).resolve()
    cfg_path = verify_config_path(ws)
    if not cfg_path.is_file():
        click.echo(f"[error] No {cfg_path} found.", err=True)
        sys.exit(1)
    try:
        cfg = load_verify_toml(cfg_path)
    except VerifyConfigError as e:
        click.echo(f"[error] {e}", err=True)
        sys.exit(1)

    click.echo(f"Project verify config: {cfg_path}")
    click.echo(f"  command:          {cfg.command}")
    click.echo(f"  timeout_seconds:  {cfg.timeout_seconds}")
    click.echo(f"  max_fix_attempts: {cfg.max_fix_attempts}")
    click.echo(f"  fingerprint:      {cfg.fingerprint[:16]}...")
    if not yes and not click.confirm(
        "Approve running this verify command for this project?", default=False
    ):
        click.echo("Aborted — verify config not approved.")
        sys.exit(1)
    try:
        record_verify_approval(
            cfg_path,
            "approved",
            expected_fingerprint=cfg.fingerprint,
            store_path=approvals_file,
        )
    except VerifyFingerprintMismatchError as e:
        click.echo(f"[error] {e}", err=True)
        sys.exit(1)
    click.echo(f"Approved {cfg_path} (fingerprint {cfg.fingerprint[:16]}...).")


@verify_group.command("revoke")
@click.option(
    "--workspace",
    type=click.Path(path_type=Path),
    default=None,
    help="Workspace folder (defaults to current working directory).",
)
@click.option(
    "--approvals-file",
    "approvals_file",
    type=click.Path(path_type=Path),
    default=None,
    hidden=True,
)
def verify_revoke_cmd(workspace: Path | None, approvals_file: Path | None) -> None:
    """Revoke approval for this project's .maverick/verify.toml."""
    ws = (workspace or Path.cwd()).resolve()
    removed = revoke_verify_approval(verify_config_path(ws), store_path=approvals_file)
    if removed:
        click.echo(f"Revoked verify approval for {ws}.")
    else:
        click.echo(f"No stored verify approval found for {ws}.")


@verify_group.command("show")
@click.option(
    "--workspace",
    type=click.Path(path_type=Path),
    default=None,
    help="Workspace folder (defaults to current working directory).",
)
@click.option(
    "--approvals-file",
    "approvals_file",
    type=click.Path(path_type=Path),
    default=None,
    hidden=True,
)
def verify_show_cmd(workspace: Path | None, approvals_file: Path | None) -> None:
    """Show the project's .maverick/verify.toml settings and approval status."""
    ws = (workspace or Path.cwd()).resolve()
    cfg_path = verify_config_path(ws)
    try:
        res = resolve_verify_config(ws, store_path=approvals_file)
    except VerifyConfigError as e:
        click.echo(f"[error] {e}", err=True)
        sys.exit(1)
    if res.config is None:
        click.echo(f"No {cfg_path} found.")
        return
    cfg = res.config
    click.echo(f"Config:           {cfg_path}")
    click.echo(f"Command:          {cfg.command}")
    click.echo(f"Timeout:          {cfg.timeout_seconds}s")
    click.echo(f"Max fix attempts: {cfg.max_fix_attempts}")
    click.echo(f"Fingerprint:      {cfg.fingerprint[:16]}...")
    click.echo(f"Approval:         {res.approval_state}")
    if not res.is_approved:
        click.echo("Run 'mel verify approve' to enable automatic verify.")


def _format_bytes(num_bytes: int) -> str:
    """Format byte counts concisely for CLI tables and reports."""
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:.1f} KB"
    if num_bytes < 1024 * 1024 * 1024:
        return f"{num_bytes / (1024 * 1024):.1f} MB"
    return f"{num_bytes / (1024 * 1024 * 1024):.2f} GB"


@main.group("outputs", invoke_without_command=True)
@click.pass_context
def outputs_group(ctx: click.Context) -> None:
    """Inspect and prune saved tool output folders (~/.maverick/outputs)."""
    if ctx.invoked_subcommand is None:
        ctx.invoke(outputs_show_cmd)


@outputs_group.command("show")
@click.option(
    "--surface",
    type=click.Choice(list(VALID_SURFACES)),
    default=None,
    help="Filter by surface (tui, web, zed, cli, eval).",
)
@click.option(
    "--outputs-dir",
    type=click.Path(path_type=Path),
    default=None,
    hidden=True,
)
@click.option(
    "--json",
    "as_json",
    is_flag=True,
    default=False,
    help="Output summary as JSON.",
)
def outputs_show_cmd(
    surface: str | None = None,
    outputs_dir: Path | None = None,
    as_json: bool = False,
) -> None:
    """Show stored tool output folders and disk usage."""
    from datetime import UTC, datetime

    summary = summarize_outputs(outputs_dir, surface=surface)
    if as_json:
        payload = {
            "base_dir": str(summary.base_dir),
            "total_files": summary.total_files,
            "total_bytes": summary.total_bytes,
            "sessions": [
                {
                    "surface": s.surface,
                    "session_id": s.session_id,
                    "file_count": s.file_count,
                    "total_bytes": s.total_bytes,
                    "updated_at": datetime.fromtimestamp(
                        s.latest_mtime, tz=UTC
                    ).isoformat()
                    if s.latest_mtime > 0
                    else "",
                }
                for s in summary.sessions
            ],
        }
        click.echo(json.dumps(payload, indent=2))
        return

    console = Console()
    if not summary.sessions:
        console.print(f"[dim]No saved tool outputs under {summary.base_dir}[/dim]")
        return

    tbl = Table(title=f"Saved Tool Outputs — {summary.base_dir}")
    tbl.add_column("Surface", style="cyan")
    tbl.add_column("Session", style="bold")
    tbl.add_column("Files", justify="right")
    tbl.add_column("Size", justify="right")
    tbl.add_column("Last Modified")
    for s in summary.sessions:
        ts_str = (
            datetime.fromtimestamp(s.latest_mtime, tz=UTC).strftime("%Y-%m-%d %H:%M")
            if s.latest_mtime > 0
            else "-"
        )
        tbl.add_row(
            s.surface,
            rich_escape(s.session_id),
            str(s.file_count),
            _format_bytes(s.total_bytes),
            ts_str,
        )
    console.print(tbl)
    console.print(
        f"[dim]Total: {len(summary.sessions)} session(s), "
        f"{summary.total_files} file(s), {_format_bytes(summary.total_bytes)}[/dim]"
    )


@outputs_group.command("prune")
@click.option(
    "--days",
    type=int,
    default=DEFAULT_RETENTION_DAYS,
    show_default=True,
    help="Delete session output folders older than this many days.",
)
@click.option(
    "--all",
    "prune_all",
    is_flag=True,
    default=False,
    help="Delete all saved tool output folders regardless of age.",
)
@click.option(
    "--dry-run",
    is_flag=True,
    default=False,
    help="Show what would be deleted without removing anything.",
)
@click.option(
    "--outputs-dir",
    type=click.Path(path_type=Path),
    default=None,
    hidden=True,
)
def outputs_prune_cmd(
    days: int,
    prune_all: bool,
    dry_run: bool,
    outputs_dir: Path | None,
) -> None:
    """Prune old saved tool output folders."""
    if not prune_all and days < 1:
        raise click.UsageError("--days must be at least 1 (or pass --all).")
    report = prune_old_output_dirs(
        outputs_dir,
        older_than_days=0 if prune_all else days,
        dry_run=dry_run,
    )
    prefix = "[dry-run] Would remove" if dry_run else "Removed"
    click.echo(
        f"{prefix} {report.removed_sessions} session folder(s), "
        f"freeing {_format_bytes(report.freed_bytes)} under {report.base_dir}."
    )
    for rel in report.removed_paths:
        click.echo(f"  - {rel}")


def _telemetry_common_options(fn):
    """Attach common filter options to each `mel telemetry <report>` subcommand."""
    options = [
        click.option(
            "--since",
            default="30d",
            show_default=True,
            help="Time window (e.g. 7d, 30d, 24h, YYYY-MM-DD, or all).",
        ),
        click.option(
            "--surface",
            default=None,
            help="Filter by surface (tui, cli, web, zed, eval, all).",
        ),
        click.option(
            "--model",
            default=None,
            help="Filter by model spec substring (e.g. qwen3.5, claude-haiku).",
        ),
        click.option(
            "--include-evals",
            is_flag=True,
            default=False,
            help="Include eval traces (excluded from reports by default).",
        ),
        click.option(
            "--path",
            "extra_paths",
            type=click.Path(path_type=Path),
            multiple=True,
            help="Additional trace folder to index (e.g. ./traces).",
        ),
        click.option(
            "--db",
            "db_path",
            type=click.Path(path_type=Path),
            default=None,
            help="Override telemetry SQLite database path.",
        ),
        click.option(
            "--json",
            "as_json",
            is_flag=True,
            default=False,
            help="Emit report as JSON.",
        ),
    ]
    for opt in reversed(options):
        fn = opt(fn)
    return fn


def _fmt_cost(val: float | None) -> str:
    return f"${val:.4f}" if val is not None else "–"


def _fmt_ms(val: int | None) -> str:
    if val is None:
        return "–"
    if val >= 1000:
        return f"{val / 1000:.2f}s"
    return f"{val}ms"


def _run_telemetry_report_cli(
    report_name: str,
    *,
    since: str,
    surface: str | None,
    model: str | None,
    include_evals: bool,
    extra_paths: tuple[Path, ...],
    db_path: Path | None,
    as_json: bool,
) -> None:
    try:
        refresh_index(
            db_path=db_path,
            extra_paths=list(extra_paths) if extra_paths else None,
            workspace_root=Path.cwd(),
        )
        data = generate_report(
            report_name,
            db_path=db_path,
            since=since,
            surface=surface,
            model=model,
            include_evals=include_evals,
        )
    except ValueError as exc:
        raise click.UsageError(str(exc)) from None

    if as_json:
        click.echo(json.dumps(data, indent=2, ensure_ascii=False))
        return

    console = Console()
    summary = data.get("summary", {})
    meta = data.get("meta", {})
    filter_bits = [f"since={meta.get('since', since)}"]
    if meta.get("surface"):
        filter_bits.append(f"surface={meta['surface']}")
    if meta.get("model"):
        filter_bits.append(f"model={meta['model']}")
    if meta.get("include_evals"):
        filter_bits.append("evals=included")
    header_sub = " • ".join(filter_bits)

    if report_name == "overview":
        steers = summary.get("steers") or {}
        st_total = int(steers.get("total") or 0)
        st_delivered = int(steers.get("delivered") or 0)
        st_returned = int(steers.get("returned") or 0)
        st_avg_wait = steers.get("avg_wait_ms")
        console.print(
            f"[bold cyan]Telemetry Overview[/bold cyan] [dim]({header_sub})[/dim]\n"
            f"  runs={summary['runs']} • sessions={summary['sessions']} • "
            f"turns={summary['turns']} • tools={summary['tool_calls']} • "
            f"errors={summary['errors']} • compactions={summary['compactions']} • "
            f"verify={summary['verify_runs']} • repeats={summary['repeated_calls']}\n"
            f"  tokens={summary['input_tokens']:,} in ({summary['cache_read_tokens']:,} cached) "
            f"/ {summary['output_tokens']:,} out • cost={_fmt_cost(summary['cost_usd'])}\n"
            f"  steers={st_total} (delivered={st_delivered}, returned={st_returned}, "
            f"avg_wait={_fmt_ms(st_avg_wait)})"
        )
        by_day = data.get("by_day", [])
        if by_day:
            tbl = Table(title="Activity by Day")
            tbl.add_column("Day", style="bold", no_wrap=True)
            tbl.add_column("Runs", justify="right")
            tbl.add_column("Turns", justify="right")
            tbl.add_column("Tools", justify="right")
            tbl.add_column("Errors", justify="right")
            tbl.add_column("Tokens (in/out)", justify="right")
            tbl.add_column("Cost", justify="right")
            for row in by_day:
                tbl.add_row(
                    row["day"],
                    str(row["runs"]),
                    str(row["turns"]),
                    str(row["tool_calls"]),
                    str(row["errors"]),
                    f"{row['input_tokens']:,} / {row['output_tokens']:,}",
                    _fmt_cost(row["cost_usd"]),
                )
            console.print(tbl)
        else:
            console.print("[dim]No matching traces in this window.[/dim]")

    elif report_name == "tools":
        tbl = Table(title=f"Tool Usage ({header_sub})")
        tbl.add_column("Tool", style="bold", no_wrap=True)
        tbl.add_column("Calls", justify="right")
        tbl.add_column("Errors", justify="right")
        tbl.add_column("Error %", justify="right")
        tbl.add_column("p50", justify="right")
        tbl.add_column("p95", justify="right")
        tbl.add_column("Outputs", justify="right")
        for row in data.get("tools", []):
            tbl.add_row(
                row["tool_name"],
                str(row["calls"]),
                str(row["errors"]),
                f"{row['error_rate'] * 100:.1f}%",
                _fmt_ms(row["p50_duration_ms"]),
                _fmt_ms(row["p95_duration_ms"]),
                _format_bytes(row["total_output_bytes"]),
            )
        console.print(tbl)

    elif report_name == "shell":
        console.print(
            f"[bold cyan]Shell Commands[/bold cyan] [dim]({header_sub})[/dim] — "
            f"{summary['total_shell_calls']} call(s), {summary['unique_commands']} unique, "
            f"[yellow]{summary['tool_candidates']} tool candidate(s)[/yellow]"
        )
        tbl = Table(title="Repeated run_bash Commands")
        tbl.add_column("Command", style="bold", no_wrap=True)
        tbl.add_column("Uses", justify="right")
        tbl.add_column("Sessions", justify="right")
        tbl.add_column("Errors", justify="right")
        tbl.add_column("Candidate", no_wrap=True)
        tbl.add_column("Example")
        for row in data.get("commands", []):
            cand = (
                "[bold yellow]TOOL CANDIDATE[/bold yellow]"
                if row["tool_candidate"]
                else "[dim]-[/dim]"
            )
            tbl.add_row(
                row["command_key"],
                str(row["uses"]),
                str(row["sessions"]),
                str(row["errors"]),
                cand,
                rich_escape(row["example_command"][:70]),
            )
        console.print(tbl)

    elif report_name == "approvals":
        console.print(
            f"[bold cyan]Approvals & Denials[/bold cyan] [dim]({header_sub})[/dim] — "
            f"total={summary['total']} • auto={summary['allowed_auto']} • "
            f"asked={summary['asked']} • rejected={summary['rejected']} • "
            f"denied_rule={summary['denied_rule']} • denied_unattended={summary['denied_unattended']}"
        )
        tbl = Table(title="Decisions by Tool & Risk Class")
        tbl.add_column("Tool", style="bold", no_wrap=True)
        tbl.add_column("Risk", no_wrap=True)
        tbl.add_column("Total", justify="right")
        tbl.add_column("Auto", justify="right")
        tbl.add_column("Asked", justify="right")
        tbl.add_column("Approved", justify="right")
        tbl.add_column("Rejected", justify="right")
        tbl.add_column("Denied", justify="right")
        for row in data.get("by_tool_risk", []):
            denied = row["denied_rule"] + row["denied_unattended"]
            tbl.add_row(
                row["tool_name"],
                row["risk_class"],
                str(row["total"]),
                str(row["allowed_auto"]),
                str(row["asked"]),
                str(row["approved"]),
                str(row["rejected"]),
                str(denied),
            )
        console.print(tbl)
        interactions = data.get("interactions") or {}
        int_summary = interactions.get("summary") or {}
        if int_summary.get("total", 0) > 0:
            itbl = Table(title="Questions & Plan Approvals")
            itbl.add_column("Kind", no_wrap=True)
            itbl.add_column("Question")
            itbl.add_column("Decision", no_wrap=True)
            itbl.add_column("Answered By", no_wrap=True)
            itbl.add_column("Status", no_wrap=True)
            for row in interactions.get("recent", []):
                itbl.add_row(
                    row["kind"],
                    rich_escape(row["question"][:60]),
                    row["plan_decision"] or "—",
                    row["answered_by"] or "—",
                    row["status"],
                )
            console.print(itbl)

    elif report_name == "failures":
        console.print(
            f"[bold cyan]Failures[/bold cyan] [dim]({header_sub})[/dim] — "
            f"errors={summary['total_errors']} • verify_failures={summary['verify_failures']} • "
            f"recall_misses={summary['recall_misses']}"
        )
        err_kinds = data.get("error_kinds", [])
        if err_kinds:
            tbl = Table(title="RunError Kinds")
            tbl.add_column("Kind", style="bold red", no_wrap=True)
            tbl.add_column("Count", justify="right")
            tbl.add_column("Sample Message")
            for row in err_kinds:
                tbl.add_row(
                    row["kind"],
                    str(row["count"]),
                    rich_escape(row["sample_message"][:90]),
                )
            console.print(tbl)
        vf = data.get("verify_failures", [])
        if vf:
            vtbl = Table(title="Verify Failures")
            vtbl.add_column("Command", style="bold")
            vtbl.add_column("Status", style="red", no_wrap=True)
            vtbl.add_column("Count", justify="right")
            for row in vf:
                vtbl.add_row(
                    rich_escape(row["command"][:80]), row["status"], str(row["count"])
                )
            console.print(vtbl)
        misses = data.get("recall_miss_traces", [])
        if misses:
            mtbl = Table(title="Recall Misses")
            mtbl.add_column("Trace")
            mtbl.add_column("Misses", justify="right")
            for row in misses:
                mtbl.add_row(rich_escape(row["rel_path"]), str(row["misses"]))
            console.print(mtbl)

    elif report_name == "cost":
        console.print(
            f"[bold cyan]Token Usage & Cost[/bold cyan] [dim]({header_sub})[/dim] — "
            f"tokens={summary['input_tokens']:,} in ({summary['cache_read_tokens']:,} cached) "
            f"/ {summary['output_tokens']:,} out • cost={_fmt_cost(summary['cost_usd'])}"
        )
        tbl = Table(title="Cost by Model & Day")
        tbl.add_column("Day", style="bold", no_wrap=True)
        tbl.add_column("Model", no_wrap=True)
        tbl.add_column("Turns", justify="right")
        tbl.add_column("Input", justify="right")
        tbl.add_column("Cached", justify="right")
        tbl.add_column("Output", justify="right")
        tbl.add_column("Cost", justify="right")
        for row in data.get("by_model_day", []):
            tbl.add_row(
                row["day"],
                row["model_spec"],
                str(row["turns"]),
                f"{row['input_tokens']:,}",
                f"{row['cache_read_tokens']:,}",
                f"{row['output_tokens']:,}",
                _fmt_cost(row["cost_usd"]),
            )
        console.print(tbl)

    elif report_name == "issues":
        console.print(
            f"[bold cyan]Trace Issues[/bold cyan] [dim]({header_sub})[/dim] — "
            f"total={summary['total_issues']} • "
            f"[red]error={summary['error_count']}[/red] • "
            f"[yellow]warn={summary['warn_count']}[/yellow] • "
            f"[dim]info={summary['info_count']}[/dim] • "
            f"traces={summary['affected_traces']}"
        )
        by_check = data.get("by_check", [])
        if by_check:
            tbl = Table(title="Issues by Check")
            tbl.add_column("Check ID", style="bold", no_wrap=True)
            tbl.add_column("Severity", no_wrap=True)
            tbl.add_column("Source", no_wrap=True)
            tbl.add_column("Count", justify="right")
            tbl.add_column("Traces", justify="right")
            tbl.add_column("Title")
            for row in by_check:
                sev = row["severity"]
                sev_styled = (
                    f"[bold red]{sev}[/bold red]"
                    if sev == "error"
                    else f"[yellow]{sev}[/yellow]"
                    if sev == "warn"
                    else f"[dim]{sev}[/dim]"
                )
                src = row.get("source", "builtin")
                src_styled = f"[cyan]{src}[/cyan]" if src == "project" else src
                tbl.add_row(
                    row["check_id"],
                    sev_styled,
                    src_styled,
                    str(row["count"]),
                    str(row["traces"]),
                    rich_escape(row["title"][:60]),
                )
            console.print(tbl)
        recent = data.get("recent", [])
        if recent:
            rtbl = Table(title="Recent Issues")
            rtbl.add_column("Severity", no_wrap=True)
            rtbl.add_column("Check", style="bold", no_wrap=True)
            rtbl.add_column("Turn", justify="right")
            rtbl.add_column("Trace")
            rtbl.add_column("Detail")
            for row in recent[:25]:
                sev = row["severity"]
                sev_styled = (
                    f"[red]{sev}[/red]"
                    if sev == "error"
                    else f"[yellow]{sev}[/yellow]"
                    if sev == "warn"
                    else f"[dim]{sev}[/dim]"
                )
                rtbl.add_row(
                    sev_styled,
                    row["check_id"],
                    str(row["turn_index"]),
                    rich_escape(row["rel_path"][-45:]),
                    rich_escape(row["detail"][:80]),
                )
            console.print(rtbl)
        elif not by_check:
            console.print("[dim]No issues detected in this window.[/dim]")

    elif report_name == "cache":
        hit_pct = (
            f"{summary['hit_rate'] * 100:.1f}%"
            if summary.get("hit_rate") is not None
            else "n/a"
        )
        console.print(
            f"[bold cyan]Prompt Cache[/bold cyan] [dim]({header_sub})[/dim] — "
            f"requests={summary['requests']} • hit_rate={hit_pct} • "
            f"read={summary['cache_read_tokens']:,} • "
            f"write_5m={summary['cache_write_5m_tokens']:,} • "
            f"write_1h={summary['cache_write_1h_tokens']:,} • "
            f"breaks={summary['total_breaks']} (unknown={summary['unknown_breaks']})"
        )
        by_model = data.get("by_model", [])
        if by_model:
            mtbl = Table(title="Cache Hit Rate by Model")
            mtbl.add_column("Model", style="bold", no_wrap=True)
            mtbl.add_column("Reqs", justify="right")
            mtbl.add_column("Hit %", justify="right")
            mtbl.add_column("Input", justify="right")
            mtbl.add_column("Cache Read", justify="right")
            mtbl.add_column("Write 5m", justify="right")
            mtbl.add_column("Write 1h", justify="right")
            for row in by_model:
                mpct = (
                    f"{row['hit_rate'] * 100:.1f}%"
                    if row.get("hit_rate") is not None
                    else "n/a"
                )
                mtbl.add_row(
                    row["model_spec"],
                    str(row["requests"]),
                    mpct,
                    f"{row['input_tokens']:,}",
                    f"{row['cache_read_tokens']:,}",
                    f"{row['cache_write_5m_tokens']:,}",
                    f"{row['cache_write_1h_tokens']:,}",
                )
            console.print(mtbl)
        by_reason = data.get("breaks_by_reason", [])
        if by_reason:
            btbl = Table(title="Cache Breaks by Reason")
            btbl.add_column("Reason", style="bold", no_wrap=True)
            btbl.add_column("Count", justify="right")
            btbl.add_column("Traces", justify="right")
            for row in by_reason:
                r_lbl = (
                    f"[yellow]{row['reason']}[/yellow]"
                    if row["reason"] == "unknown"
                    else row["reason"]
                )
                btbl.add_row(r_lbl, str(row["count"]), str(row["traces"]))
            console.print(btbl)
        recent = data.get("recent_breaks", [])
        if recent:
            rtbl = Table(title="Recent Cache Breaks")
            rtbl.add_column("Reason", no_wrap=True)
            rtbl.add_column("Model", no_wrap=True)
            rtbl.add_column("Turn", justify="right")
            rtbl.add_column("Trace")
            rtbl.add_column("Detail")
            for row in recent[:20]:
                r_lbl = (
                    f"[yellow]{row['reason']}[/yellow]"
                    if row["reason"] == "unknown"
                    else row["reason"]
                )
                rtbl.add_row(
                    r_lbl,
                    row["model_spec"],
                    str(row["turn_index"]),
                    rich_escape(row["rel_path"][-45:]),
                    rich_escape(row["detail"][:80]),
                )
            console.print(rtbl)


@main.group("telemetry")
def telemetry_group() -> None:
    """Query and report over the local SQLite trace telemetry index (~/.maverick/telemetry.db)."""


@telemetry_group.command("overview")
@_telemetry_common_options
def telemetry_overview_cmd(
    since: str,
    surface: str | None,
    model: str | None,
    include_evals: bool,
    extra_paths: tuple[Path, ...],
    db_path: Path | None,
    as_json: bool,
) -> None:
    """Show runs, turns, tool calls, errors, tokens, and cost per day."""
    _run_telemetry_report_cli(
        "overview",
        since=since,
        surface=surface,
        model=model,
        include_evals=include_evals,
        extra_paths=extra_paths,
        db_path=db_path,
        as_json=as_json,
    )


@telemetry_group.command("tools")
@_telemetry_common_options
def telemetry_tools_cmd(
    since: str,
    surface: str | None,
    model: str | None,
    include_evals: bool,
    extra_paths: tuple[Path, ...],
    db_path: Path | None,
    as_json: bool,
) -> None:
    """Show per-tool call counts, error rates, and p50/p95 durations."""
    _run_telemetry_report_cli(
        "tools",
        since=since,
        surface=surface,
        model=model,
        include_evals=include_evals,
        extra_paths=extra_paths,
        db_path=db_path,
        as_json=as_json,
    )


@telemetry_group.command("shell")
@_telemetry_common_options
def telemetry_shell_cmd(
    since: str,
    surface: str | None,
    model: str | None,
    include_evals: bool,
    extra_paths: tuple[Path, ...],
    db_path: Path | None,
    as_json: bool,
) -> None:
    """Show repeated run_bash commands and flag tool candidates (3+ uses across 2+ sessions)."""
    _run_telemetry_report_cli(
        "shell",
        since=since,
        surface=surface,
        model=model,
        include_evals=include_evals,
        extra_paths=extra_paths,
        db_path=db_path,
        as_json=as_json,
    )


@telemetry_group.command("approvals")
@_telemetry_common_options
def telemetry_approvals_cmd(
    since: str,
    surface: str | None,
    model: str | None,
    include_evals: bool,
    extra_paths: tuple[Path, ...],
    db_path: Path | None,
    as_json: bool,
) -> None:
    """Show asked and denied permission decisions by tool and risk class."""
    _run_telemetry_report_cli(
        "approvals",
        since=since,
        surface=surface,
        model=model,
        include_evals=include_evals,
        extra_paths=extra_paths,
        db_path=db_path,
        as_json=as_json,
    )


@telemetry_group.command("failures")
@_telemetry_common_options
def telemetry_failures_cmd(
    since: str,
    surface: str | None,
    model: str | None,
    include_evals: bool,
    extra_paths: tuple[Path, ...],
    db_path: Path | None,
    as_json: bool,
) -> None:
    """Show RunError kinds, verify failures, and recall misses."""
    _run_telemetry_report_cli(
        "failures",
        since=since,
        surface=surface,
        model=model,
        include_evals=include_evals,
        extra_paths=extra_paths,
        db_path=db_path,
        as_json=as_json,
    )


@telemetry_group.command("cost")
@_telemetry_common_options
def telemetry_cost_cmd(
    since: str,
    surface: str | None,
    model: str | None,
    include_evals: bool,
    extra_paths: tuple[Path, ...],
    db_path: Path | None,
    as_json: bool,
) -> None:
    """Show token usage and estimated USD cost per model and day."""
    _run_telemetry_report_cli(
        "cost",
        since=since,
        surface=surface,
        model=model,
        include_evals=include_evals,
        extra_paths=extra_paths,
        db_path=db_path,
        as_json=as_json,
    )


@telemetry_group.command("issues")
@_telemetry_common_options
def telemetry_issues_cmd(
    since: str,
    surface: str | None,
    model: str | None,
    include_evals: bool,
    extra_paths: tuple[Path, ...],
    db_path: Path | None,
    as_json: bool,
) -> None:
    """Show trace issues detected by active checks."""
    _run_telemetry_report_cli(
        "issues",
        since=since,
        surface=surface,
        model=model,
        include_evals=include_evals,
        extra_paths=extra_paths,
        db_path=db_path,
        as_json=as_json,
    )


@telemetry_group.command("cache")
@_telemetry_common_options
def telemetry_cache_cmd(
    since: str,
    surface: str | None,
    model: str | None,
    include_evals: bool,
    extra_paths: tuple[Path, ...],
    db_path: Path | None,
    as_json: bool,
) -> None:
    """Show prompt-cache hit rates, 5m/1h writes, and cache-break reasons."""
    _run_telemetry_report_cli(
        "cache",
        since=since,
        surface=surface,
        model=model,
        include_evals=include_evals,
        extra_paths=extra_paths,
        db_path=db_path,
        as_json=as_json,
    )


@telemetry_group.command("rebuild")
@click.option(
    "--path",
    "extra_paths",
    type=click.Path(path_type=Path),
    multiple=True,
    help="Additional trace folder to include (e.g. ./traces).",
)
@click.option(
    "--db",
    "db_path",
    type=click.Path(path_type=Path),
    default=None,
    help="Override telemetry SQLite database path.",
)
@click.option(
    "--json",
    "as_json",
    is_flag=True,
    default=False,
    help="Emit rebuild stats as JSON.",
)
def telemetry_rebuild_cmd(
    extra_paths: tuple[Path, ...],
    db_path: Path | None,
    as_json: bool,
) -> None:
    """Rebuild the entire telemetry index from all trace files."""
    stats = rebuild_index(
        db_path=db_path,
        extra_paths=list(extra_paths) if extra_paths else None,
        workspace_root=Path.cwd(),
    )
    if as_json:
        click.echo(
            json.dumps(
                {
                    "db_path": str(stats.db_path),
                    "files_scanned": stats.files_scanned,
                    "files_indexed": stats.files_indexed,
                    "lines_indexed": stats.lines_indexed,
                    "broken_lines": stats.broken_lines,
                },
                indent=2,
            )
        )
        return
    click.echo(
        f"Rebuilt telemetry index at {stats.db_path}: "
        f"{stats.files_indexed} file(s), {stats.lines_indexed} line(s), "
        f"{stats.broken_lines} broken line(s)."
    )


@telemetry_group.command("schema")
@click.option(
    "--db",
    "db_path",
    type=click.Path(path_type=Path),
    default=None,
    help="Override telemetry SQLite database path.",
)
@click.option(
    "--path",
    "extra_paths",
    type=click.Path(path_type=Path),
    multiple=True,
    help="Additional trace folder to index before inspecting schema.",
)
@click.option(
    "--json",
    "as_json",
    is_flag=True,
    default=False,
    help="Emit schema as JSON.",
)
def telemetry_schema_cmd(
    db_path: Path | None,
    extra_paths: tuple[Path, ...],
    as_json: bool,
) -> None:
    """List all telemetry tables and columns."""
    refresh_index(
        db_path=db_path,
        extra_paths=list(extra_paths) if extra_paths else None,
    )
    schema = describe_schema(db_path=db_path)
    if as_json:
        click.echo(json.dumps(schema, indent=2))
        return
    console = Console()
    for entry in schema:
        cols_str = ", ".join(f"{c['name']} ({c['type']})" for c in entry["columns"])
        console.print(
            f"[bold cyan]{entry['table']}[/bold cyan] "
            f"[dim]({entry['row_count']} rows)[/dim]\n  {cols_str}"
        )


@telemetry_group.command("query")
@click.argument("sql")
@click.option(
    "--limit",
    type=int,
    default=MAX_QUERY_ROWS,
    show_default=True,
    help=f"Maximum rows to return (capped at {MAX_QUERY_ROWS}).",
)
@click.option(
    "--timeout",
    "timeout_seconds",
    type=float,
    default=DEFAULT_QUERY_TIMEOUT_SECONDS,
    show_default=True,
    help="Maximum query execution time in seconds.",
)
@click.option(
    "--path",
    "extra_paths",
    type=click.Path(path_type=Path),
    multiple=True,
    help="Additional trace folder to index before running the query.",
)
@click.option(
    "--db",
    "db_path",
    type=click.Path(path_type=Path),
    default=None,
    help="Override telemetry SQLite database path.",
)
@click.option(
    "--json",
    "as_json",
    is_flag=True,
    default=False,
    help="Emit query results as JSON.",
)
@click.option(
    "--csv",
    "as_csv",
    is_flag=True,
    default=False,
    help="Emit query results as CSV.",
)
def telemetry_query_cmd(
    sql: str,
    limit: int,
    timeout_seconds: float,
    extra_paths: tuple[Path, ...],
    db_path: Path | None,
    as_json: bool,
    as_csv: bool,
) -> None:
    """Run a read-only SQL SELECT query against the telemetry index."""
    if as_json and as_csv:
        raise click.UsageError("Cannot combine --json and --csv.")
    if limit < 1 or limit > MAX_QUERY_ROWS:
        raise click.UsageError(f"--limit must be between 1 and {MAX_QUERY_ROWS}.")
    if timeout_seconds <= 0:
        raise click.UsageError("--timeout must be greater than 0.")

    refresh_index(
        db_path=db_path,
        extra_paths=list(extra_paths) if extra_paths else None,
    )
    try:
        res = run_readonly_query(
            sql,
            db_path=db_path,
            limit=limit,
            timeout_seconds=timeout_seconds,
        )
    except (UnsafeQueryError, QueryTimeoutError, FileNotFoundError) as exc:
        click.echo(f"[error] {exc}", err=True)
        sys.exit(1)
    except Exception as exc:  # noqa: BLE001
        click.echo(f"[error] SQL query failed: {exc}", err=True)
        sys.exit(1)

    if as_json:
        records = [dict(zip(res.columns, row, strict=False)) for row in res.rows]
        click.echo(
            json.dumps(
                {
                    "columns": res.columns,
                    "rows": records,
                    "row_count": len(res.rows),
                    "truncated": res.truncated,
                    "elapsed_ms": res.elapsed_ms,
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return

    if as_csv:
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(res.columns)
        for row in res.rows:
            writer.writerow(["" if v is None else v for v in row])
        click.echo(buf.getvalue(), nl=False)
        return

    console = Console()
    tbl = Table(title=f"Telemetry Query ({len(res.rows)} row(s), {res.elapsed_ms}ms)")
    for col in res.columns:
        tbl.add_column(col)
    for row in res.rows:
        tbl.add_row(*["" if v is None else rich_escape(str(v)) for v in row])
    console.print(tbl)
    if res.truncated:
        console.print(
            f"[yellow]Results truncated at {limit} row(s). Add a WHERE/LIMIT clause to narrow.[/yellow]"
        )


@main.group("checks")
def checks_group() -> None:
    """List, inspect, and run data-driven trace checks (built-in, user, and project TOML)."""


@checks_group.command("list")
@click.option(
    "--project",
    "project_dir",
    type=click.Path(path_type=Path),
    default=None,
    help="Workspace root for .maverick/checks.toml (defaults to current directory).",
)
@click.option(
    "--json",
    "as_json",
    is_flag=True,
    default=False,
    help="Emit loaded checks and warnings as JSON.",
)
def checks_list_cmd(project_dir: Path | None, as_json: bool) -> None:
    """List all loaded trace checks (built-in, ~/.maverick/checks.toml, .maverick/checks.toml)."""
    workspace = (project_dir or Path.cwd()).expanduser().resolve()
    loaded = load_checks(workspace_root=workspace)
    if as_json:
        click.echo(
            json.dumps(
                {
                    "fingerprint": loaded.fingerprint,
                    "loaded_files": loaded.loaded_files,
                    "checks": [c.to_dict() for c in loaded.checks],
                    "errors": [e.to_dict() for e in loaded.errors],
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return

    console = Console()
    tbl = Table(
        title=f"Trace Checks ({len(loaded.active_checks)} active / {len(loaded.checks)} total)"
    )
    tbl.add_column("ID", style="bold", no_wrap=True)
    tbl.add_column("Severity", no_wrap=True)
    tbl.add_column("Source", no_wrap=True)
    tbl.add_column("Status", no_wrap=True)
    tbl.add_column("Title")
    for c in loaded.checks:
        sev_styled = (
            f"[bold red]{c.severity}[/bold red]"
            if c.severity == "error"
            else f"[yellow]{c.severity}[/yellow]"
            if c.severity == "warn"
            else f"[dim]{c.severity}[/dim]"
        )
        src_styled = f"[cyan]{c.source}[/cyan]" if c.source == "project" else c.source
        status_styled = "[green]enabled[/green]" if c.enabled else "[dim]disabled[/dim]"
        tbl.add_row(
            c.id,
            sev_styled,
            src_styled,
            status_styled,
            rich_escape(c.title),
        )
    console.print(tbl)
    if loaded.errors:
        for err in loaded.errors:
            console.print(
                f"[yellow]Warning (skipped):[/yellow] {rich_escape(err.format())}"
            )


@checks_group.command("show")
@click.argument("check_id", type=str)
@click.option(
    "--project",
    "project_dir",
    type=click.Path(path_type=Path),
    default=None,
    help="Workspace root for .maverick/checks.toml (defaults to current directory).",
)
@click.option(
    "--json",
    "as_json",
    is_flag=True,
    default=False,
    help="Emit check definition as JSON.",
)
def checks_show_cmd(check_id: str, project_dir: Path | None, as_json: bool) -> None:
    """Show full details and SQL for a single trace check by ID."""
    workspace = (project_dir or Path.cwd()).expanduser().resolve()
    loaded = load_checks(workspace_root=workspace)
    spec = loaded.get(check_id.strip())
    if spec is None:
        click.echo(f"[error] Unknown check id '{check_id}'.", err=True)
        sys.exit(1)
    if as_json:
        click.echo(json.dumps(spec.to_dict(), indent=2, ensure_ascii=False))
        return

    console = Console()
    state = "[green]enabled[/green]" if spec.enabled else "[dim]disabled[/dim]"
    console.print(
        f"[bold cyan]{rich_escape(spec.id)}[/bold cyan] ({spec.severity}, {spec.source}, {state})\n"
        f"  [bold]Title:[/bold] {rich_escape(spec.title)}\n"
        f"  [bold]Description:[/bold] {rich_escape(spec.description)}\n"
        f"  [bold]File:[/bold] {rich_escape(spec.source_path)}\n"
        f"  [bold]SQL:[/bold]\n{rich_escape(spec.sql)}"
    )


@checks_group.command("run")
@click.option(
    "--all",
    "recompute_all",
    is_flag=True,
    default=False,
    help="Force recomputation of all checks across every indexed trace.",
)
@click.option(
    "--since",
    type=str,
    default="30d",
    show_default=True,
    help="Time range for displayed issues: e.g. 7d, 30d, 24h, YYYY-MM-DD, or all.",
)
@click.option(
    "--surface",
    type=str,
    default=None,
    help="Filter displayed issues by surface (tui, cli, web, zed, eval, other).",
)
@click.option(
    "--model",
    type=str,
    default=None,
    help="Filter displayed issues by model substring.",
)
@click.option(
    "--include-evals",
    is_flag=True,
    default=False,
    help="Include eval traces in the issues summary.",
)
@click.option(
    "--path",
    "extra_paths",
    type=click.Path(path_type=Path),
    multiple=True,
    help="Additional trace folder to index (e.g. ./traces).",
)
@click.option(
    "--db",
    "db_path",
    type=click.Path(path_type=Path),
    default=None,
    help="Override telemetry SQLite database path.",
)
@click.option(
    "--project",
    "project_dir",
    type=click.Path(path_type=Path),
    default=None,
    help="Workspace root for .maverick/checks.toml (defaults to current directory).",
)
@click.option(
    "--json",
    "as_json",
    is_flag=True,
    default=False,
    help="Emit check run results and issues report as JSON.",
)
def checks_run_cmd(
    recompute_all: bool,
    since: str,
    surface: str | None,
    model: str | None,
    include_evals: bool,
    extra_paths: tuple[Path, ...],
    db_path: Path | None,
    project_dir: Path | None,
    as_json: bool,
) -> None:
    """Refresh traces, run active checks, and report detected issues."""
    workspace = (project_dir or Path.cwd()).expanduser().resolve()
    try:
        stats = refresh_index(
            db_path=db_path,
            extra_paths=list(extra_paths) if extra_paths else None,
            workspace_root=workspace,
            run_checks=False,
        )
        run_res = ensure_issues_current(
            db_path=stats.db_path,
            workspace_root=workspace,
            force_all=recompute_all or stats.schema_rebuilt,
            trace_ids=stats.indexed_trace_ids,
        )
        report = generate_report(
            "issues",
            db_path=stats.db_path,
            since=since,
            surface=surface,
            model=model,
            include_evals=include_evals,
        )
    except ValueError as exc:
        raise click.UsageError(str(exc)) from None

    if as_json:
        click.echo(
            json.dumps(
                {
                    "run": {
                        "traces_checked": run_res.traces_checked,
                        "issues_written": run_res.issues_written,
                        "full_recompute": run_res.full_recompute,
                        "checks_run": run_res.checks_run,
                        "checks_skipped": run_res.checks_skipped,
                        "fingerprint": run_res.fingerprint,
                        "warnings": run_res.warnings,
                    },
                    "report": report,
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return

    console = Console()
    mode_txt = "full recompute" if run_res.full_recompute else "incremental"
    console.print(
        f"[bold cyan]Checks Run[/bold cyan] ({mode_txt}): "
        f"checked {run_res.traces_checked} trace(s), "
        f"{run_res.checks_run} check execution(s), "
        f"{run_res.checks_skipped} skipped."
    )
    for warn in run_res.warnings:
        console.print(f"[yellow]Warning:[/yellow] {rich_escape(warn)}")

    summary = report.get("summary", {})
    console.print(
        f"Issues (since={since}): total={summary.get('total_issues', 0)} • "
        f"[red]error={summary.get('error_count', 0)}[/red] • "
        f"[yellow]warn={summary.get('warn_count', 0)}[/yellow] • "
        f"[dim]info={summary.get('info_count', 0)}[/dim]"
    )
    by_check = report.get("by_check", [])
    if by_check:
        tbl = Table(title="Detected Issues by Check")
        tbl.add_column("Check ID", style="bold", no_wrap=True)
        tbl.add_column("Severity", no_wrap=True)
        tbl.add_column("Source", no_wrap=True)
        tbl.add_column("Count", justify="right")
        tbl.add_column("Traces", justify="right")
        tbl.add_column("Title")
        for row in by_check:
            sev = row["severity"]
            sev_styled = (
                f"[bold red]{sev}[/bold red]"
                if sev == "error"
                else f"[yellow]{sev}[/yellow]"
                if sev == "warn"
                else f"[dim]{sev}[/dim]"
            )
            src = row.get("source", "builtin")
            src_styled = f"[cyan]{src}[/cyan]" if src == "project" else src
            tbl.add_row(
                row["check_id"],
                sev_styled,
                src_styled,
                str(row["count"]),
                str(row["traces"]),
                rich_escape(row["title"][:60]),
            )
        console.print(tbl)
    else:
        console.print("[green]No issues detected in this window.[/green]")


@main.group("workers")
def workers_group() -> None:
    """Inspect built-in, user, and project Markdown worker profiles."""


@workers_group.command("list")
@click.option(
    "--workspace",
    type=click.Path(file_okay=False, path_type=Path),
    default=None,
    help="Workspace root to scan for .maverick/workers/ (defaults to cwd).",
)
@click.option(
    "--json",
    "as_json",
    is_flag=True,
    default=False,
    help="Print workers and warnings as JSON.",
)
def workers_list_cmd(workspace: Path | None, as_json: bool) -> None:
    """List merged worker profiles (project > user > built-in)."""
    ws = (workspace or Path.cwd()).resolve()
    loaded = load_worker_catalog(workspace_root=ws)
    if as_json:
        payload = {
            "workspace": str(ws),
            "workers": [
                {
                    "name": spec.name,
                    "source": spec.source,
                    "source_path": spec.source_path,
                    "description": spec.description,
                    "read_only": spec.read_only,
                    "permission_mode": spec.permission_mode,
                    "tools": list(spec.tools) if spec.tools is not None else None,
                    "max_steps": spec.max_steps,
                    "can_delegate": spec.can_delegate,
                    "model_override": spec.model_override,
                    "overrides": loaded.overridden.get(spec.name, []),
                }
                for spec in loaded.workers.values()
            ],
            "warnings": [w.format() for w in loaded.warnings],
            "tool_warnings": [w.format() for w in loaded.tool_warnings],
        }
        click.echo(json.dumps(payload, indent=2))
        return

    console = Console()
    tbl = Table(title=f"Workers ({len(loaded.workers)})")
    tbl.add_column("Name", style="bold", no_wrap=True)
    tbl.add_column("Source", no_wrap=True)
    tbl.add_column("Access", no_wrap=True)
    tbl.add_column("Tools")
    tbl.add_column("Max Steps", justify="right", no_wrap=True)
    tbl.add_column("Model")
    tbl.add_column("Description")
    for spec in loaded.workers.values():
        src_style = (
            f"[cyan]{spec.source}[/cyan]"
            if spec.source == "project"
            else f"[green]{spec.source}[/green]"
            if spec.source == "user"
            else spec.source
        )
        access = "read-only" if spec.read_only else "full"
        if spec.permission_mode:
            access = f"{access} ({spec.permission_mode})"
        tools_txt = ", ".join(spec.tools) if spec.tools is not None else "(default)"
        tbl.add_row(
            spec.name,
            src_style,
            access,
            rich_escape(tools_txt),
            str(spec.max_steps),
            rich_escape(spec.model_override or "–"),
            rich_escape(spec.description),
        )
    console.print(tbl)
    for w in loaded.warnings:
        console.print(f"[yellow]Warning (skipped):[/yellow] {rich_escape(w.format())}")
    for tw in loaded.tool_warnings:
        console.print(f"[yellow]Warning:[/yellow] {rich_escape(tw.format())}")


@workers_group.command("show")
@click.argument("name")
@click.option(
    "--workspace",
    type=click.Path(file_okay=False, path_type=Path),
    default=None,
    help="Workspace root to scan for .maverick/workers/ (defaults to cwd).",
)
@click.option(
    "--json",
    "as_json",
    is_flag=True,
    default=False,
    help="Print the worker definition as JSON.",
)
def workers_show_cmd(name: str, workspace: Path | None, as_json: bool) -> None:
    """Show the full configuration and system prompt for a worker."""
    ws = (workspace or Path.cwd()).resolve()
    loaded = load_worker_catalog(workspace_root=ws)
    spec = loaded.workers.get(name)
    if spec is None:
        avail = ", ".join(sorted(loaded.workers))
        click.echo(f"[error] Unknown worker '{name}'. Available: {avail}", err=True)
        sys.exit(1)

    unknown_tools = unknown_worker_tools(spec)
    if as_json:
        payload = {
            "name": spec.name,
            "source": spec.source,
            "source_path": spec.source_path,
            "description": spec.description,
            "read_only": spec.read_only,
            "permission_mode": spec.permission_mode,
            "tools": list(spec.tools) if spec.tools is not None else None,
            "unknown_tools": unknown_tools,
            "max_steps": spec.max_steps,
            "can_delegate": spec.can_delegate,
            "model_override": spec.model_override,
            "overrides": loaded.overridden.get(spec.name, []),
            "role_instructions": spec.role_instructions,
        }
        click.echo(json.dumps(payload, indent=2))
        return

    console = Console()
    overrides = loaded.overridden.get(spec.name, [])
    override_note = f" (overrides: {', '.join(overrides)})" if overrides else ""
    console.print(f"[bold cyan]Worker:[/bold cyan] {rich_escape(spec.name)}")
    console.print(
        f"  Source:          {spec.source}{override_note}"
        + (f" — {rich_escape(spec.source_path)}" if spec.source_path else "")
    )
    console.print(f"  Description:     {rich_escape(spec.description or '–')}")
    console.print(f"  Read-only:       {spec.read_only}")
    console.print(f"  Permission mode: {spec.permission_mode or '(inherit)'}")
    console.print(
        "  Tools:           "
        + (
            rich_escape(", ".join(spec.tools))
            if spec.tools is not None
            else "(default)"
        )
    )
    if unknown_tools:
        console.print(
            f"  [yellow]Warning:[/yellow]         unknown tool name(s): "
            f"{rich_escape(', '.join(unknown_tools))} "
            "(not built-in tools; typos will be ignored unless provided by an MCP server)"
        )
    console.print(f"  Max steps:       {spec.max_steps}")
    console.print(f"  Can delegate:    {spec.can_delegate}")
    console.print(
        f"  Model:           {rich_escape(spec.model_override or '(inherit)')}"
    )
    console.print("\n[bold]System prompt:[/bold]")
    console.print(rich_escape(spec.role_instructions))


@main.group("permissions", invoke_without_command=True)
@click.option(
    "--all",
    "all_projects",
    is_flag=True,
    default=False,
    help="Show allowed commands across all projects.",
)
@click.option("--json", "as_json", is_flag=True, default=False, help="Output JSON.")
@click.pass_context
def permissions_group(ctx: click.Context, all_projects: bool, as_json: bool) -> None:
    """View and manage always-allowed shell commands for this project (M49)."""
    if ctx.invoked_subcommand is None:
        _print_allowed_commands(all_projects=all_projects, as_json=as_json)


def _print_allowed_commands(*, all_projects: bool, as_json: bool) -> None:
    from maverick_harness.permissions.project_commands import (
        ProjectCommandStore,
        resolve_project_root,
    )
    from maverick_harness.permissions.readonly_commands import (
        load_read_only_commands_setting,
    )

    store = ProjectCommandStore()
    cwd = Path.cwd().resolve()
    project_root = None if all_projects else resolve_project_root(cwd)
    entries, warning = store.list_entries(project_root=project_root)
    ro_enabled, ro_warnings = load_read_only_commands_setting(cwd)
    if as_json:
        click.echo(
            json.dumps(
                {
                    "project_root": str(project_root) if project_root else None,
                    "auto_allow_read_only_commands": ro_enabled,
                    "entries": [e.to_dict() for e in entries],
                    "warning": warning,
                    "config_warnings": ro_warnings,
                },
                indent=2,
            )
        )
        return
    console = Console()
    console.print(
        f"[dim]Read-only commands: {'on' if ro_enabled else 'off'} "
        "(set auto_allow_read_only_commands = false in ~/.maverick/config.toml to turn off)[/dim]"
    )
    for rw in ro_warnings:
        console.print(f"[yellow]Warning:[/yellow] {rich_escape(rw)}")
    if warning:
        console.print(f"[yellow]Warning:[/yellow] {rich_escape(warning)}")
    scope = "all projects" if all_projects else str(project_root)
    if not entries:
        console.print(
            f"[dim]No always-allowed commands saved for {rich_escape(scope)}.[/dim]"
        )
        return
    console.print(f"[bold cyan]Allowed commands ({rich_escape(scope)}):[/bold cyan]")
    for idx, entry in enumerate(entries, start=1):
        proj_part = f" | {entry.project_root}" if all_projects else ""
        console.print(
            f"  [bold]{idx}.[/bold] [green]{rich_escape(entry.command)}[/green]  "
            f"[dim](folder: {rich_escape(entry.cwd_rel)}, {entry.sandbox_type}, "
            f"id: {entry.id}{rich_escape(proj_part)})[/dim]"
        )


@permissions_group.command("list")
@click.option(
    "--all",
    "all_projects",
    is_flag=True,
    default=False,
    help="Show allowed commands across all projects.",
)
@click.option("--json", "as_json", is_flag=True, default=False, help="Output JSON.")
def permissions_list(all_projects: bool, as_json: bool) -> None:
    """List always-allowed shell commands."""
    _print_allowed_commands(all_projects=all_projects, as_json=as_json)


@permissions_group.command("remove")
@click.argument("entry_id")
def permissions_remove(entry_id: str) -> None:
    """Remove a single always-allowed command by ID or 1-based list index."""
    from maverick_harness.permissions.project_commands import (
        ProjectCommandStore,
        resolve_project_root,
    )

    store = ProjectCommandStore()
    target_id = entry_id.strip()
    if target_id.isdigit():
        entries, _warn = store.list_entries(
            project_root=resolve_project_root(Path.cwd().resolve())
        )
        idx = int(target_id) - 1
        if 0 <= idx < len(entries):
            target_id = entries[idx].id
    if store.remove(target_id):
        click.echo(f"Removed allowed command {target_id}.")
    else:
        click.echo(f"Allowed command '{entry_id}' not found.", err=True)
        sys.exit(1)


@permissions_group.command("clear")
@click.option(
    "--all",
    "all_projects",
    is_flag=True,
    default=False,
    help="Clear allowed commands across all projects.",
)
def permissions_clear(all_projects: bool) -> None:
    """Remove all always-allowed commands for this project (or all projects with --all)."""
    from maverick_harness.permissions.project_commands import (
        ProjectCommandStore,
        resolve_project_root,
    )

    store = ProjectCommandStore()
    project_root = None if all_projects else resolve_project_root(Path.cwd().resolve())
    removed = store.clear(project_root=project_root)
    scope = "all projects" if all_projects else str(project_root)
    click.echo(f"Removed {removed} allowed command(s) for {scope}.")


if __name__ == "__main__":
    main()
