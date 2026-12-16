import asyncio
import time
from contextlib import suppress
from pathlib import Path
from typing import Any

from prompt_toolkit import PromptSession
from rich.console import Console
from rich.markdown import Markdown
from rich.markup import escape as rich_escape
from rich.panel import Panel
from rich.table import Table

from maverick_harness.agent.factory import (
    check_ollama_context_mismatch,
    estimate_cost_usd,
    list_available_models,
)
from maverick_harness.agent.pydantic_adapter import from_pydantic_messages
from maverick_harness.agents.catalog import BUILTIN_AGENTS
from maverick_harness.agents.delegate import build_agent_from_spec
from maverick_harness.commands import TUI_COMMANDS
from maverick_harness.context.compaction import (
    estimate_tokens,
    extract_pinned_instructions,
)
from maverick_harness.harness.events import (
    AssistantReply,
    ContextCompacted,
    RulePinned,
    RunError,
    ToolCallFinished,
    ToolCallStarted,
    TurnStarted,
)
from maverick_harness.harness.runner import HarnessRunner
from maverick_harness.harness.trace import TraceLogger
from maverick_harness.mcp.session import McpSession, format_mcp_status
from maverick_harness.mcp.toolsets import BUILTIN_TOOL_NAMES
from maverick_harness.permissions.evaluators import PolicyResult
from maverick_harness.permissions.gate import Approver
from maverick_harness.permissions.policy import (
    VALID_PERMISSION_MODES,
    PermissionPolicy,
)
from maverick_harness.permissions.summary import (
    format_permissions_block,
    format_policy_why,
)


def format_duration(ms: int) -> str:
    """Format elapsed milliseconds as e.g. '4.2s' or '1m 12s'."""
    if ms >= 60_000:
        mins = ms // 60_000
        secs = round((ms % 60_000) / 1000)
        if secs == 60:
            mins += 1
            secs = 0
        return f"{mins}m {secs}s"
    return f"{max(0, ms) / 1000:.1f}s"


async def _tick_thinking_status(
    status: Any, started_at: float, active_flag: list[bool]
) -> None:
    while True:
        await asyncio.sleep(0.1)
        if active_flag[0]:
            elapsed_ms = int((time.monotonic() - started_at) * 1000)
            status.update(f"[cyan]Thinking... {format_duration(elapsed_ms)}[/cyan]")


def make_terminal_approver(console: Console, policy: PermissionPolicy) -> Approver:
    """Create a synchronous [y/N/a] Rich approval callback for the TUI."""

    def approve(
        tool_name: str,
        args: dict[str, Any],
        *,
        policy_result: PolicyResult | None = None,
    ) -> bool:
        eval_res = (
            policy_result
            if policy_result is not None
            else policy.evaluate_detailed(tool_name, args)
        )
        is_once_only = eval_res.once_only
        why_label = format_policy_why(eval_res.source, policy.mode)
        risk_line = (
            f"[dim]Risk:[/dim] {rich_escape(eval_res.risk_class.value)} · "
            f"[dim]why:[/dim] {rich_escape(why_label)}\n"
        )
        details = "\n".join(
            f"  {k}: {str(v)[:300] if k in {'url', 'query'} else str(v)[:160]}"
            for k, v in args.items()
        )
        reason_line = (
            f"[bold red]{rich_escape(eval_res.reason)}[/bold red]\n"
            if is_once_only
            else ""
        )
        console.print(
            Panel(
                f"{reason_line}{risk_line}[bold yellow]Tool:[/bold yellow] {tool_name}\n{details}",
                title="[bold yellow]Approval Required[/bold yellow]",
                border_style="red" if is_once_only else "yellow",
            )
        )
        prompt_text = (
            "[bold yellow]Allow once? [y/N] (once-only policy prompt — cannot always allow): [/bold yellow]"
            if is_once_only
            else "[bold yellow]Allow? [y/N/a (always)]: [/bold yellow]"
        )
        answer = console.input(prompt_text).strip().lower()
        if answer == "a":
            if is_once_only:
                console.print(
                    "[dim]Once-only policy prompt: approved once only (session mode and always-allow list unchanged).[/dim]"
                )
                return True
            if (
                tool_name in {"web_fetch", "web_search"}
                or tool_name not in BUILTIN_TOOL_NAMES
            ):
                policy.allowed_tools.add(tool_name)
                console.print(
                    f"[dim]Always allowing '{tool_name}' for the rest of this session.[/dim]"
                )
            else:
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
    mcp_session: McpSession | None = None,
    console: Console | None = None,
) -> None:
    """Interactive terminal REPL connected to the headless HarnessRunner."""
    console = console or Console()
    session: PromptSession[str] = PromptSession()
    tracer = TraceLogger(trace_path) if trace_path else None
    total_in = 0
    total_out = 0
    total_cache = 0
    total_requests = 0
    total_compactions = 0
    total_cost_usd: float | None = None

    def _print_session_summary() -> None:
        if total_requests <= 0:
            return
        cost_part = f" • ~${total_cost_usd:.4f}" if total_cost_usd is not None else ""
        console.print(
            f"[dim]Session totals: {total_requests} step(s) • "
            f"{total_in:,} in ({total_cache:,} cached) / {total_out:,} out{cost_part}[/dim]"
        )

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
            f"[dim]Workspace:[/dim] {runner.agent.workspace_root}{trace_line}\n"
            f"[dim]Commands:[/dim] /help, /status, /models, /model <spec>, /agent <name>, /compact, /clear, /exit   "
            f"[dim]Pin:[/dim] !PIN -> <rule>",
            border_style="cyan",
        )
    )
    ctx_warning = check_ollama_context_mismatch(
        runner.agent.model_spec, context_window=runner.agent.context_window
    )
    if ctx_warning:
        console.print(f"[bold yellow]Warning:[/bold yellow] {ctx_warning}")

    while True:
        try:
            user_input = (await session.prompt_async("\nyou > ")).strip()
        except (EOFError, KeyboardInterrupt):
            console.print()
            _print_session_summary()
            console.print("[dim]Goodbye![/dim]")
            break

        if not user_input:
            continue
        if user_input in {"/exit", "/quit"}:
            _print_session_summary()
            console.print("[dim]Goodbye![/dim]")
            break
        if user_input == "/help":
            help_tbl = Table(title="Mel Harness — Slash Commands", show_header=True)
            help_tbl.add_column("Command", style="bold cyan")
            help_tbl.add_column("Action")
            help_tbl.add_column("Example", style="dim")
            for cmd, desc, ex in TUI_COMMANDS:
                help_tbl.add_row(cmd, desc, ex)
            help_tbl.add_row(
                "!PIN -> <rule>",
                "Pin a rule in any prompt so it survives compaction",
                "!PIN -> Always run pytest before finishing",
            )
            console.print(help_tbl)
            continue
        if user_input == "/status":
            transcript = from_pydantic_messages(runner.agent.message_history)
            ov = runner.agent.measured_overhead_tokens()
            est = estimate_tokens(transcript, overhead_tokens=ov)
            trigger = runner.agent.effective_max_context_tokens()
            window = runner.agent.effective_context_window()
            pct = (est / trigger * 100.0) if trigger > 0 else 0.0
            pins = extract_pinned_instructions(transcript)
            pins_text = ", ".join(pins) if pins else "(none)"
            cost_text = (
                f" (~${total_cost_usd:.4f})" if total_cost_usd is not None else ""
            )
            trace_text = str(trace_path) if trace_path else "disabled (--no-trace)"
            mcp_lines = (
                format_mcp_status(mcp_session.status(), runner.agent.sandbox.name)
                if mcp_session is not None
                else []
            )
            mcp_block = (
                "\n[dim]MCP servers:[/dim]\n"
                + "\n".join(rich_escape(line) for line in mcp_lines)
                if mcp_lines
                else "\n[dim]MCP servers:[/dim] (none)"
            )
            perm_lines = format_permissions_block(runner.agent.policy)
            policy_block = "\n[dim]Permissions:[/dim]\n" + "\n".join(
                rich_escape(line) for line in perm_lines
            )
            console.print(
                Panel.fit(
                    f"[dim]Agent:[/dim] {runner.agent.agent_name}   "
                    f"[dim]Model:[/dim] {runner.agent.model_spec}\n"
                    f"[dim]Context:[/dim] ~{est:,} / {trigger:,} trigger tokens "
                    f"({pct:.1f}% of trigger · window {window:,})   "
                    f"[dim]Compactions:[/dim] {total_compactions}\n"
                    f"[dim]Tokens:[/dim] {total_in:,} in ({total_cache:,} cached) / "
                    f"{total_out:,} out ({total_requests} steps){cost_text}\n"
                    f"[dim]Messages:[/dim] {len(runner.agent.message_history)}   "
                    f"[dim]Sandbox:[/dim] {runner.agent.sandbox.name}   "
                    f"[dim]Approvals:[/dim] {'auto' if runner.agent.policy.auto_approve else 'ask'}\n"
                    f"[dim]Trace:[/dim] {trace_text}\n"
                    f"[dim]Pinned rules ({len(pins)}):[/dim] {pins_text}"
                    f"{mcp_block}"
                    f"{policy_block}",
                    title="[bold cyan]Session Status[/bold cyan]",
                    border_style="cyan",
                )
            )
            continue
        if user_input == "/mcp":
            mcp_lines = (
                format_mcp_status(
                    mcp_session.status(),
                    runner.agent.sandbox.name,
                    include_tools=True,
                )
                if mcp_session is not None
                else []
            )
            body = (
                "\n".join(rich_escape(line) for line in mcp_lines)
                if mcp_lines
                else "No MCP servers configured."
            )
            console.print(
                Panel.fit(
                    body,
                    title="[bold cyan]MCP Servers[/bold cyan]",
                    border_style="cyan",
                )
            )
            continue
        if user_input == "/models" or user_input == "/model":
            avail = list_available_models(runner.agent.model_spec)
            tbl = Table(title="Available Models")
            tbl.add_column("Provider", style="bold")
            tbl.add_column("Model Spec")
            tbl.add_column("Active")
            for spec in avail:
                prov = spec.split(":", 1)[0] if ":" in spec else ""
                active = "[green]*[/green]" if spec == runner.agent.model_spec else ""
                tbl.add_row(prov, spec, active)
            console.print(tbl)
            example = avail[0] if avail else runner.agent.model_spec
            console.print(
                f"[dim]Switch anytime with: /model <provider:model> (e.g. /model {example})[/dim]"
            )
            continue
        if user_input == "/clear":
            runner.reset()
            total_in = total_out = total_cache = total_requests = total_compactions = 0
            total_cost_usd = None
            console.print("[yellow]Conversation history cleared.[/yellow]")
            continue
        if user_input == "/compact":
            before, after = runner.compact_now()
            total_compactions += 1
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
        if user_input.startswith("/model "):
            parts = user_input.split(maxsplit=1)
            new_spec = parts[1].strip()
            if not new_spec:
                continue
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
            if mcp_session is not None:
                mcp_session.set_policy(runner.agent.policy)
                mcp_session.set_approver(approver)
            runner.agent = build_agent_from_spec(
                new_name,
                model_spec=runner.agent.model_spec,
                read_only_override=read_only,
                max_steps_override=max_steps_override,
                policy=runner.agent.policy,
                approver=approver,
                sandbox=runner.agent.sandbox,
                workspace_root=runner.agent.workspace_root,
                autonomous=False,
                context_window=runner.agent.context_window,
                max_context_tokens=runner.agent.max_context_tokens,
                compaction_target_tokens=runner.agent.compaction_target_tokens,
                summarizer=runner.agent.summarizer,
                trace_summaries=runner.agent.trace_summaries,
                mcp_session=mcp_session,
            )
            console.print(
                f"[cyan]Switched active agent to '{new_name}' "
                f"(max_steps={runner.agent.max_steps}, fresh context).[/cyan]"
            )
            continue
        if user_input == "/mode" or user_input.startswith("/mode "):
            parts = user_input.split(maxsplit=1)
            if len(parts) < 2 or not parts[1].strip():
                modes = ", ".join(sorted(VALID_PERMISSION_MODES))
                console.print(
                    f"[cyan]Permission mode:[/cyan] {runner.agent.policy.mode} "
                    f"(available: {modes})"
                )
                continue
            new_mode = parts[1].strip()
            if new_mode not in VALID_PERMISSION_MODES:
                modes = ", ".join(sorted(VALID_PERMISSION_MODES))
                console.print(
                    f"[yellow]Usage: /mode <mode>  (available: {modes})[/yellow]"
                )
                continue
            runner.agent.policy.mode = new_mode  # type: ignore[assignment]
            console.print(f"[cyan]Switched permission mode to '{new_mode}'.[/cyan]")
            continue

        console.print()
        turn_t0 = time.monotonic()
        status = console.status("[cyan]Thinking... 0.0s[/cyan]", spinner="dots")
        status_active = [True]
        status.start()
        timer_task = asyncio.create_task(
            _tick_thinking_status(status, turn_t0, status_active)
        )
        try:
            async for event in runner.run_turn(user_input):
                if tracer:
                    tracer.log_event(event)
                if isinstance(event, TurnStarted):
                    continue
                status_active[0] = False
                status.stop()
                if isinstance(event, ToolCallStarted):
                    console.print(
                        f"  [bold yellow]⚡ {event.tool_name}[/bold yellow] "
                        f"[dim]{event.args}[/dim]"
                    )
                elif isinstance(event, ToolCallFinished):
                    first_line = (
                        event.output_preview.splitlines()[0]
                        if event.output_preview
                        else ""
                    )
                    console.print(
                        f"  [green]✓ {event.tool_name}[/green] [dim]{first_line[:100]}[/dim]"
                    )
                    status_active[0] = True
                    status.start()
                elif isinstance(event, AssistantReply):
                    total_in += event.input_tokens
                    total_out += event.output_tokens
                    total_cache += event.cache_read_tokens
                    total_requests += event.requests
                    elapsed_ms = (
                        event.duration_ms
                        if event.duration_ms > 0
                        else int((time.monotonic() - turn_t0) * 1000)
                    )
                    active_model = event.model_spec or runner.agent.model_spec
                    turn_cost = estimate_cost_usd(
                        active_model,
                        event.input_tokens,
                        event.output_tokens,
                        event.cache_read_tokens,
                    )
                    if turn_cost is not None:
                        total_cost_usd = (total_cost_usd or 0.0) + turn_cost
                        cost_str = f" • ~${turn_cost:.4f}"
                    elif active_model.lower().startswith(("ollama:", "lmstudio:")):
                        cost_str = ""
                    else:
                        cost_str = " • cost unknown"
                    subtitle = (
                        f"[dim]{event.model_spec} • {format_duration(elapsed_ms)} • "
                        f"steps: {event.requests} • "
                        f"tokens: {event.input_tokens:,} in ({event.cache_read_tokens:,} cached) / "
                        f"{event.output_tokens:,} out{cost_str}[/dim]"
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
                    status_active[0] = True
                    status.start()
                elif isinstance(event, ContextCompacted):
                    total_compactions += 1
                    stage_note = (
                        " ["
                        + ", ".join(
                            f"{s['stage']}: -{s['tokens_saved']:,}"
                            for s in event.stages
                        )
                        + "]"
                        if event.stages
                        else ""
                    )
                    who = (
                        f"[{event.agent_name}] "
                        if event.agent_name
                        and event.agent_name != runner.agent.agent_name
                        else ""
                    )
                    console.print(
                        f"  [magenta]📦 {who}Context compacted ({event.decision_source}): "
                        f"{event.before_messages} -> {event.after_messages} msgs "
                        f"(~{event.tokens_before:,} -> ~{event.tokens_after:,} tokens){stage_note}[/magenta]"
                    )
                    status_active[0] = True
                    status.start()
                elif isinstance(event, RunError):
                    elapsed_ms = (
                        event.duration_ms
                        if event.duration_ms > 0
                        else int((time.monotonic() - turn_t0) * 1000)
                    )
                    console.print(
                        f"[bold red]Error:[/bold red] {event.message}\n"
                        f"  [dim]{format_duration(elapsed_ms)} • "
                        f"tokens: {event.input_tokens:,} in ({event.cache_read_tokens:,} cached) / "
                        f"{event.output_tokens:,} out[/dim]"
                    )
        finally:
            status_active[0] = False
            timer_task.cancel()
            with suppress(asyncio.CancelledError):
                await timer_task
            status.stop()
