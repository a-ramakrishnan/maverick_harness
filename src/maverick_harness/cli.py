import asyncio
import os
import sys
from pathlib import Path

import click
from rich.console import Console

from maverick_harness.agent.factory import DEFAULT_MODEL
from maverick_harness.agents.catalog import BUILTIN_AGENTS
from maverick_harness.agents.delegate import build_agent_from_spec
from maverick_harness.harness.events import (
    AssistantReply,
    RunError,
    ToolCallStarted,
)
from maverick_harness.harness.runner import HarnessRunner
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


@click.command()
@click.option(
    "--agent",
    "agent_name",
    type=click.Choice(sorted(BUILTIN_AGENTS)),
    default="build",
    show_default=True,
    help="Agent persona to run ('build', 'plan', 'explore', or 'reviewer').",
)
@click.option(
    "--model",
    default=DEFAULT_MODEL,
    show_default=True,
    help="Model spec in 'provider:model' format.",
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
    help="Write a JSONL trajectory log of all HarnessEvents to this path.",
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
def main(
    agent_name: str,
    model: str,
    read_only: bool,
    max_steps: int | None,
    auto_approve: bool,
    prompt: str | None,
    trace: Path | None,
    sandbox_type: str,
    docker_image: str,
    container_mode: bool,
) -> None:
    """Maverick Harness — a coding agent built from scratch."""
    os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")
    console = Console()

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
        else LocalSandbox(allow_outside_workspace=container_mode)
    )
    policy = PermissionPolicy(auto_approve=auto_approve, container_mode=container_mode)

    if prompt is not None:
        agent = build_agent_from_spec(
            agent_name,
            model_spec=model,
            read_only_override=read_only,
            max_steps_override=max_steps,
            policy=policy,
            approver=None,
            sandbox=sandbox,
            autonomous=True,
        )
        runner = HarnessRunner(agent)
        try:
            code = asyncio.run(_run_headless(runner, prompt, trace_path=trace))
        finally:
            agent.close()
        sys.exit(code)

    approver = None if auto_approve else make_terminal_approver(console, policy)
    agent = build_agent_from_spec(
        agent_name,
        model_spec=model,
        read_only_override=read_only,
        max_steps_override=max_steps,
        policy=policy,
        approver=approver,
        sandbox=sandbox,
        autonomous=False,
    )
    runner = HarnessRunner(agent)
    try:
        asyncio.run(
            run_tui(runner, read_only=read_only, trace_path=trace, console=console)
        )
    finally:
        agent.close()


if __name__ == "__main__":
    main()
