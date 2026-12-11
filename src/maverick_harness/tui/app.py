from pathlib import Path
from typing import Any

from prompt_toolkit import PromptSession
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel

from maverick_harness.agents.catalog import BUILTIN_AGENTS
from maverick_harness.agents.delegate import build_agent_from_spec
from maverick_harness.harness.events import (
    AssistantReply,
    ContextCompacted,
    RulePinned,
    RunError,
    ToolCallFinished,
    ToolCallStarted,
)
from maverick_harness.harness.runner import HarnessRunner
from maverick_harness.harness.trace import TraceLogger
from maverick_harness.permissions.gate import Approver
from maverick_harness.permissions.policy import PermissionPolicy


def make_terminal_approver(console: Console, policy: PermissionPolicy) -> Approver:
    """Create a synchronous [y/N/a] Rich approval callback for the TUI."""

    def approve(tool_name: str, args: dict[str, Any]) -> bool:
        details = "\n".join(f"  {k}: {str(v)[:160]}" for k, v in args.items())
        console.print(
            Panel(
                f"[bold yellow]Tool:[/bold yellow] {tool_name}\n{details}",
                title="[bold yellow]Approval Required[/bold yellow]",
                border_style="yellow",
            )
        )
        answer = (
            console.input("[bold yellow]Allow? [y/N/a (always)]: [/bold yellow]")
            .strip()
            .lower()
        )
        if answer == "a":
            policy.auto_approve = True
            console.print(
                "[dim]Auto-approve enabled for the rest of this session.[/dim]"
            )
            return True
        return answer in {"y", "yes"}

    return approve


async def run_tui(
    runner: HarnessRunner,
    *,
    read_only: bool = False,
    max_steps_override: int | None = None,
    trace_path: Path | None = None,
    console: Console | None = None,
) -> None:
    """Interactive terminal REPL connected to the headless HarnessRunner."""
    console = console or Console()
    session: PromptSession[str] = PromptSession()
    tracer = TraceLogger(trace_path) if trace_path else None

    mode_label = "read-only" if read_only else "full (read/write/bash)"
    trace_line = f"\n[dim]Trace:[/dim] {trace_path}" if trace_path else ""
    approval_label = "auto" if runner.agent.policy.auto_approve else "ask [y/N/a]"
    console.print(
        Panel.fit(
            f"[bold cyan]Maverick Harness[/bold cyan]\n"
            f"[dim]Agent:[/dim] {runner.agent.agent_name}   "
            f"[dim]Model:[/dim] {runner.agent.model_spec}   "
            f"[dim]Mode:[/dim] {mode_label}\n"
            f"[dim]Sandbox:[/dim] {runner.agent.sandbox.name}   "
            f"[dim]Approvals:[/dim] {approval_label}\n"
            f"[dim]Workspace:[/dim] {Path.cwd()}{trace_line}\n"
            f"[dim]Commands:[/dim] /model <spec>, /agent <name>, /compact, /clear, /exit   "
            f"[dim]Pin:[/dim] !PIN -> <rule>",
            border_style="cyan",
        )
    )

    while True:
        try:
            user_input = (await session.prompt_async("\nyou > ")).strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\n[dim]Goodbye![/dim]")
            break

        if not user_input:
            continue
        if user_input in {"/exit", "/quit"}:
            console.print("[dim]Goodbye![/dim]")
            break
        if user_input == "/clear":
            runner.reset()
            console.print("[yellow]Conversation history cleared.[/yellow]")
            continue
        if user_input == "/compact":
            before, after = runner.compact_now()
            rep = runner.last_compaction_report
            stage_note = (
                " ["
                + ", ".join(f"{s['stage']}: -{s['tokens_saved']:,}" for s in rep.stages)
                + "]"
                if rep and rep.stages
                else ""
            )
            console.print(
                f"[magenta]📦 Compacted context: ~{before:,} -> ~{after:,} tokens{stage_note}.[/magenta]"
            )
            continue
        if user_input.startswith("/model"):
            parts = user_input.split(maxsplit=1)
            if len(parts) < 2 or not parts[1].strip():
                console.print(
                    f"[yellow]Current model: {runner.agent.model_spec}  "
                    "(usage: /model <provider:model>, e.g. /model ollama:qwen3-coder)[/yellow]"
                )
                continue
            new_spec = parts[1].strip()
            try:
                stripped = runner.agent.switch_model(new_spec)
            except (ValueError, RuntimeError) as e:
                console.print(f"[bold red]Cannot switch model:[/bold red] {e}")
                continue
            note = (
                f" (sanitized {stripped} provider-specific part(s))" if stripped else ""
            )
            console.print(
                f"[cyan]Switched model to '{new_spec}' — history preserved{note}.[/cyan]"
            )
            if runner.agent.last_compaction is not None:
                before_m, after_m, before_t, after_t = runner.agent.last_compaction
                rep = runner.agent.last_compaction_report
                stage_note = (
                    " ["
                    + ", ".join(
                        f"{s['stage']}: -{s['tokens_saved']:,}" for s in rep.stages
                    )
                    + "]"
                    if rep and rep.stages
                    else ""
                )
                console.print(
                    f"  [magenta]📦 Context compacted for '{new_spec}': "
                    f"{before_m} -> {after_m} msgs "
                    f"(~{before_t:,} -> ~{after_t:,} tokens){stage_note}[/magenta]"
                )
            continue
        if user_input.startswith("/agent"):
            parts = user_input.split(maxsplit=1)
            if len(parts) < 2 or parts[1].strip() not in BUILTIN_AGENTS:
                names = ", ".join(sorted(BUILTIN_AGENTS))
                console.print(
                    f"[yellow]Usage: /agent <name>  (available: {names})[/yellow]"
                )
                continue
            new_name = parts[1].strip()
            approver = (
                None
                if runner.agent.policy.auto_approve
                else make_terminal_approver(console, runner.agent.policy)
            )
            runner.agent = build_agent_from_spec(
                new_name,
                model_spec=runner.agent.model_spec,
                read_only_override=read_only,
                max_steps_override=max_steps_override,
                policy=runner.agent.policy,
                approver=approver,
                sandbox=runner.agent.sandbox,
                autonomous=False,
                context_window=runner.agent.context_window,
                max_context_tokens=runner.agent.max_context_tokens,
                compaction_target_tokens=runner.agent.compaction_target_tokens,
                summarizer=runner.agent.summarizer,
                trace_summaries=runner.agent.trace_summaries,
            )
            console.print(
                f"[cyan]Switched active agent to '{new_name}' "
                f"(max_steps={runner.agent.max_steps}, fresh context).[/cyan]"
            )
            continue

        console.print()
        async for event in runner.run_turn(user_input):
            if tracer:
                tracer.log_event(event)
            if isinstance(event, ToolCallStarted):
                console.print(
                    f"  [bold yellow]⚡ {event.tool_name}[/bold yellow] "
                    f"[dim]{event.args}[/dim]"
                )
            elif isinstance(event, ToolCallFinished):
                first_line = (
                    event.output_preview.splitlines()[0] if event.output_preview else ""
                )
                console.print(
                    f"  [green]✓ {event.tool_name}[/green] [dim]{first_line[:100]}[/dim]"
                )
            elif isinstance(event, AssistantReply):
                subtitle = (
                    f"[dim]{event.model_spec} • steps: {event.requests} • "
                    f"tokens: {event.input_tokens:,} in / {event.output_tokens:,} out[/dim]"
                )
                console.print(
                    Panel(
                        Markdown(event.text),
                        title=f"[bold cyan]maverick ({runner.agent.agent_name})[/bold cyan]",
                        subtitle=subtitle,
                        border_style="blue",
                    )
                )
            elif isinstance(event, RulePinned):
                for rule in event.rules:
                    console.print(f"  [yellow]📌 Pinned:[/yellow] {rule}")
                if event.dropped:
                    console.print(
                        f"  [yellow]⚠️ Pin limit reached; dropped:[/yellow] {', '.join(event.dropped)}"
                    )
            elif isinstance(event, ContextCompacted):
                stage_note = (
                    " ["
                    + ", ".join(
                        f"{s['stage']}: -{s['tokens_saved']:,}" for s in event.stages
                    )
                    + "]"
                    if event.stages
                    else ""
                )
                who = (
                    f"[{event.agent_name}] "
                    if event.agent_name and event.agent_name != runner.agent.agent_name
                    else ""
                )
                console.print(
                    f"  [magenta]📦 {who}Context compacted ({event.decision_source}): "
                    f"{event.before_messages} -> {event.after_messages} msgs "
                    f"(~{event.tokens_before:,} -> ~{event.tokens_after:,} tokens){stage_note}[/magenta]"
                )
            elif isinstance(event, RunError):
                console.print(f"[bold red]Error:[/bold red] {event.message}")
