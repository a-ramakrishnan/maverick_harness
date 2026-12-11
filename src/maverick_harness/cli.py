import asyncio
import os
import sys
from pathlib import Path
from typing import Literal, cast

import click
from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table

from maverick_harness.agent.factory import (
    DEFAULT_MODEL,
    DEFAULT_OPENROUTER_MODEL,
    detect_local_ollama_models,
)
from maverick_harness.agent.summarizer import make_llm_summarizer
from maverick_harness.agents.catalog import BUILTIN_AGENTS
from maverick_harness.agents.delegate import build_agent_from_spec
from maverick_harness.context.compaction import (
    HistorySummarizer,
    make_tiktoken_counter,
    set_token_counter,
)
from maverick_harness.evals.runner import EvalRunner, load_eval_suite
from maverick_harness.harness.events import (
    AssistantReply,
    RunError,
    ToolCallStarted,
)
from maverick_harness.harness.runner import HarnessRunner
from maverick_harness.harness.swarm import SwarmRunner, load_swarm_tasks
from maverick_harness.harness.trace import TraceLogger
from maverick_harness.permissions.policy import PermissionPolicy
from maverick_harness.sandbox.base import SandboxBackend
from maverick_harness.sandbox.docker import DEFAULT_DOCKER_IMAGE, DockerSandbox
from maverick_harness.sandbox.local import LocalSandbox
from maverick_harness.tui.app import make_terminal_approver, run_tui


async def _run_headless(
    runner: HarnessRunner,
    prompt: str,
    trace_path: Path | None = None,
) -> int:
    """Execute one non-interactive turn (ideal for benchmarks & CI). Returns exit code."""
    tracer = TraceLogger(trace_path) if trace_path else None
    exit_code = 0

    async for event in runner.run_turn(prompt):
        if tracer:
            tracer.log_event(event)

        if isinstance(event, ToolCallStarted):
            click.echo(f"[tool] {event.tool_name} {event.args}", err=True)
        elif isinstance(event, AssistantReply):
            click.echo(event.text)
            click.echo(
                f"[usage] steps={event.requests} "
                f"in={event.input_tokens} out={event.output_tokens}",
                err=True,
            )
        elif isinstance(event, RunError):
            click.echo(f"[error] {event.message}", err=True)
            exit_code = 1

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
) -> int:
    """Run a graded EvalCase suite concurrently and print a Rich Scorecard."""
    try:
        cases = load_eval_suite(eval_file)
    except (ValueError, TypeError, OSError) as e:
        click.echo(f"[error] Invalid eval file '{eval_file}': {e}", err=True)
        return 1

    console.print(
        f"[bold cyan]Running Maverick Eval Suite:[/bold cyan] "
        f"{eval_file.name} • {len(cases)} case(s) • concurrency={concurrency} • model={model}"
    )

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
    )
    report = await runner.run(cases)

    table = Table(title=f"Eval Scorecard — {report.suite_name}")
    table.add_column("Case ID", style="bold")
    table.add_column("Pass")
    table.add_column("Score", justify="right")
    table.add_column("Steps", justify="right")
    table.add_column("Tokens (in/out)", justify="right")
    table.add_column("Failed Checks")

    for r in report.results:
        pass_cell = "[green]PASS[/green]" if r.passed else "[red]FAIL[/red]"
        failed = ", ".join(c.name for c in r.checks if not c.passed) or "-"
        table.add_row(
            r.case_id,
            pass_cell,
            f"{r.score:.2f}",
            str(r.task_result.requests),
            f"{r.task_result.input_tokens:,}/{r.task_result.output_tokens:,}",
            failed[:60],
        )

    console.print(table)
    console.print(
        f"[bold]Pass rate:[/bold] {report.pass_rate * 100:.1f}% "
        f"({report.passed_count}/{report.total}) • "
        f"[bold]Mean score:[/bold] {report.mean_score:.2f} • "
        f"[dim]tokens={report.total_input_tokens:,} in "
        f"({report.total_cache_read_tokens:,} cached) / "
        f"{report.total_output_tokens:,} out[/dim]"
    )

    if eval_output is not None:
        eval_output.parent.mkdir(parents=True, exist_ok=True)
        eval_output.write_text(report.model_dump_json(indent=2), encoding="utf-8")
        console.print(f"[dim]Eval report written to {eval_output}[/dim]")

    return 0 if report.passed_count == report.total else 1


def _resolve_startup_model(
    explicit_model: str | None,
    *,
    interactive: bool,
    console: Console,
) -> str:
    """Resolve the startup model: explicit flag -> cloud keys -> local Ollama -> interactive onboarding."""
    load_dotenv()
    if explicit_model:
        return explicit_model

    has_openai = bool(os.getenv("OPENAI_API_KEY"))
    has_openrouter = bool(os.getenv("OPENROUTER_API_KEY"))
    if has_openai:
        return DEFAULT_MODEL
    if has_openrouter:
        return DEFAULT_OPENROUTER_MODEL

    ollama_models = detect_local_ollama_models()

    if interactive:
        if ollama_models:
            local_spec = f"ollama:{ollama_models[0]}"
            console.print(
                f"[bold cyan]Local Ollama detected:[/bold cyan] {local_spec}\n"
                "[dim]No OpenAI or OpenRouter API key found in environment/.env.[/dim]\n"
                f"  [1] Use local Ollama ({local_spec}) [default]\n"
                "  [2] Enter OpenAI API key for this session\n"
                "  [3] Enter OpenRouter API key for this session"
            )
            choice = console.input("[bold]Choose provider [1/2/3]: [/bold]").strip()
            if choice in {"", "1"}:
                return local_spec
        else:
            console.print(
                "[bold yellow]No API key or running local Ollama server detected.[/bold yellow]\n"
                "  [1] Enter OpenAI API key for this session\n"
                "  [2] Enter OpenRouter API key for this session\n"
                "  [3] Exit (or start Ollama locally and re-run)"
            )
            choice = console.input("[bold]Choose option [1/2/3]: [/bold]").strip()
            if choice == "1":
                choice = "2"
            elif choice == "2":
                choice = "3"
            else:
                raise click.ClickException(
                    "No model configured. Set OPENAI_API_KEY / OPENROUTER_API_KEY, "
                    "or start Ollama and pass --model ollama:<model>."
                )

        if choice == "2":
            key = click.prompt("OPENAI_API_KEY", hide_input=True).strip()
            if not key:
                raise click.ClickException("No OPENAI_API_KEY entered.")
            os.environ["OPENAI_API_KEY"] = key
            return DEFAULT_MODEL
        if choice == "3":
            key = click.prompt("OPENROUTER_API_KEY", hide_input=True).strip()
            if not key:
                raise click.ClickException("No OPENROUTER_API_KEY entered.")
            os.environ["OPENROUTER_API_KEY"] = key
            return DEFAULT_OPENROUTER_MODEL

    if ollama_models:
        return f"ollama:{ollama_models[0]}"
    return DEFAULT_MODEL


@click.command()
@click.option(
    "--agent",
    "agent_name",
    type=click.Choice(sorted(BUILTIN_AGENTS)),
    default="build",
    show_default=True,
    help="Agent persona to run ('build', 'plan', 'explore', or 'reviewer'). Ignored with --swarm-file/--eval-file.",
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
    help="Write a JSONL trajectory log (or directory of per-task traces for --swarm-file/--eval-file).",
)
@click.option(
    "--auto-approve",
    is_flag=True,
    default=False,
    help="Auto-approve mutating tools (write/edit/bash). Hard-deny rules still apply.",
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
    "--serve",
    is_flag=True,
    default=False,
    help="Start the local HTTP/SSE Control Plane API server for the web UI.",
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
    help="Port to bind when using --serve.",
)
@click.option(
    "--context-window",
    type=int,
    default=None,
    help="Override the model's context window size in tokens (used for compaction thresholds).",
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
def main(
    agent_name: str,
    model: str | None,
    read_only: bool,
    max_steps: int | None,
    context_window: int | None,
    compaction_target: int | None,
    token_counter: str,
    summarizer_model: str | None,
    trace_summaries: bool,
    auto_approve: bool,
    prompt: str | None,
    trace: Path | None,
    sandbox_type: str,
    docker_image: str,
    container_mode: bool,
    swarm_file: Path | None,
    concurrency: int,
    swarm_output: Path | None,
    eval_file: Path | None,
    eval_output: Path | None,
    serve: bool,
    host: str,
    port: int,
    allow_api_auto_approve: bool,
) -> None:
    """Maverick Harness — a coding agent built from scratch."""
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

    console = Console()

    if serve:
        import uvicorn

        from maverick_harness.server.app import create_app

        serve_default_model = _resolve_startup_model(
            model, interactive=False, console=console
        )
        app = create_app(
            traces_dir=trace,
            allow_api_auto_approve=allow_api_auto_approve,
            default_model=serve_default_model,
            default_context_window=context_window,
            default_compaction_target=compaction_target,
            default_summarizer=summarizer,
            default_trace_summaries=trace_summaries,
        )
        console.print(
            f"[bold cyan]Maverick Control Plane API:[/bold cyan] http://{host}:{port}\n"
            f"[bold yellow]Bearer Token:[/bold yellow] {app.state.api_token}"
        )
        uvicorn.run(app, host=host, port=port)
        return

    if eval_file is not None:
        resolved_model = _resolve_startup_model(
            model, interactive=False, console=console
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
                traces_dir=trace,
                eval_output=eval_output,
                console=console,
            )
        )
        sys.exit(code)

    if swarm_file is not None:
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
            )
        )
        sys.exit(code)

    resolved_model = _resolve_startup_model(
        model, interactive=(prompt is None), console=console
    )

    def _approve_docker_start(message: str) -> bool:
        ans = (
            console.input(f"[bold yellow]{message} [Y/n]: [/bold yellow]")
            .strip()
            .lower()
        )
        return ans in {"", "y", "yes"}

    daemon_approver = _approve_docker_start if prompt is None else None
    sandbox: SandboxBackend = (
        DockerSandbox(image=docker_image, daemon_approver=daemon_approver)
        if sandbox_type == "docker"
        else LocalSandbox(
            allow_outside_workspace=container_mode,
            persistent=container_mode,
        )
    )
    policy = PermissionPolicy(auto_approve=auto_approve, container_mode=container_mode)

    if prompt is not None:
        try:
            agent = build_agent_from_spec(
                agent_name,
                model_spec=resolved_model,
                read_only_override=read_only,
                max_steps_override=max_steps,
                policy=policy,
                approver=None,
                sandbox=sandbox,
                autonomous=True,
                context_window=context_window,
                compaction_target_tokens=compaction_target,
                summarizer=summarizer,
                trace_summaries=trace_summaries,
            )
        except (ValueError, RuntimeError) as e:
            sandbox.close()
            click.echo(f"[error] {e}", err=True)
            sys.exit(1)
        runner = HarnessRunner(agent)
        try:
            code = asyncio.run(_run_headless(runner, prompt, trace_path=trace))
        finally:
            agent.close()
        sys.exit(code)

    approver = None if auto_approve else make_terminal_approver(console, policy)
    try:
        agent = build_agent_from_spec(
            agent_name,
            model_spec=resolved_model,
            read_only_override=read_only,
            max_steps_override=max_steps,
            policy=policy,
            approver=approver,
            sandbox=sandbox,
            autonomous=False,
            context_window=context_window,
            compaction_target_tokens=compaction_target,
            summarizer=summarizer,
            trace_summaries=trace_summaries,
        )
    except (ValueError, RuntimeError) as e:
        sandbox.close()
        click.echo(f"[error] {e}", err=True)
        sys.exit(1)
    runner = HarnessRunner(agent)
    try:
        asyncio.run(
            run_tui(
                runner,
                read_only=read_only,
                max_steps_override=max_steps,
                trace_path=trace,
                console=console,
            )
        )
    finally:
        agent.close()


if __name__ == "__main__":
    main()
