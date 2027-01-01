import asyncio
import os
import signal
import sys
import threading
import time
import weakref
from collections.abc import Callable
from contextlib import AbstractContextManager, aclosing, nullcontext, suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from prompt_toolkit import PromptSession
from prompt_toolkit.formatted_text import ANSI
from prompt_toolkit.input.base import Input
from prompt_toolkit.input.defaults import create_input
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.key_binding.key_processor import KeyPress
from prompt_toolkit.output.defaults import create_output
from prompt_toolkit.patch_stdout import StdoutProxy, patch_stdout
from rich.console import Console
from rich.markdown import Markdown
from rich.markup import escape as rich_escape
from rich.panel import Panel
from rich.table import Table

from maverick_harness.agent.factory import (
    build_model_pool,
    check_ollama_context_mismatch,
    estimate_cost_usd,
)
from maverick_harness.agent.pydantic_adapter import from_pydantic_messages
from maverick_harness.agent.routing import (
    load_models_config,
    resolve_all_roles,
)
from maverick_harness.agents.delegate import build_agent_from_spec
from maverick_harness.agents.workers import load_worker_catalog
from maverick_harness.commands import TUI_COMMANDS
from maverick_harness.context.compaction import (
    estimate_tokens,
    extract_pinned_instructions,
)
from maverick_harness.context.output_store import (
    default_outputs_dir,
    prune_old_output_dirs,
    session_outputs_dir,
)
from maverick_harness.harness.budget import (
    apply_budget_slash_command,
    format_tokens,
    format_usd,
)
from maverick_harness.harness.cache import (
    format_cache_hit_pct,
    is_local_model,
    resolve_resumed_system_prompt,
)
from maverick_harness.harness.events import (
    AssistantReply,
    BudgetWarning,
    CacheBreak,
    ContextCompacted,
    HelperProgress,
    ModelRequestStats,
    ModelSwitch,
    PermissionDecision,
    PlanModeChanged,
    ProviderUnavailable,
    QuestionAnswered,
    QuestionAsked,
    RepeatedCall,
    RulePinned,
    RunError,
    SleepFinished,
    SleepStarted,
    SteerDelivered,
    SteerQueued,
    SteerReturned,
    TodoUpdated,
    ToolCallFinished,
    ToolCallStarted,
    TurnStarted,
    VerifyFinished,
    VerifyStarted,
)
from maverick_harness.harness.interaction import (
    HumanInputHandler,
    HumanInputRequest,
    HumanInputResponse,
)
from maverick_harness.harness.runner import HarnessRunner
from maverick_harness.harness.trace import TraceLogger
from maverick_harness.harness.verify import format_verify_status_line
from maverick_harness.mcp.session import McpSession, format_mcp_status
from maverick_harness.mcp.toolsets import BUILTIN_TOOL_NAMES
from maverick_harness.permissions.evaluators import PolicyResult
from maverick_harness.permissions.gate import ApprovalReply, Approver
from maverick_harness.permissions.policy import (
    VALID_PERMISSION_MODES,
    Decision,
    PermissionMode,
    PermissionPolicy,
)
from maverick_harness.permissions.project_commands import (
    ProjectCommandStore,
    SandboxKind,
    is_always_allow_eligible,
    normalize_cwd_rel,
    resolve_project_root,
)
from maverick_harness.permissions.provenance import (
    ProvenanceStore,
    ProvenanceTracker,
    format_file_size,
)
from maverick_harness.permissions.readonly_commands import (
    is_git_viewing_command_eligible,
)
from maverick_harness.permissions.summary import (
    format_decision_counts,
    format_permissions_block,
    format_policy_why,
)
from maverick_harness.store.sessions import StoredSession
from maverick_harness.store.tui_sessions import (
    DamagedSessionError,
    SessionInUseError,
    SessionLookupError,
    TuiSessionLock,
    TuiSessionManager,
    load_session_history,
    redact_session_title,
    restore_history_onto_agent,
    safe_restore_mode,
    snapshot_agent_session,
)
from maverick_harness.telemetry.checks import (
    format_turn_issues_note,
    index_and_check_trace_safe,
)
from maverick_harness.telemetry.store import get_session_usage_totals
from maverick_harness.tools.todo import format_todo_list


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
    status: Any,
    started_at: float,
    active_flag: list[bool],
    label_ref: list[str] | None = None,
) -> None:
    while True:
        await asyncio.sleep(0.1)
        if active_flag[0]:
            elapsed_ms = int((time.monotonic() - started_at) * 1000)
            label = label_ref[0] if label_ref else "Thinking..."
            status.update(
                f"[cyan]{rich_escape(label)} {format_duration(elapsed_ms)}[/cyan]"
            )


_MODAL_TAKEOVER = object()
_TURN_DONE = object()
_SPINNER_FRAMES: tuple[str, ...] = ("⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏")


@dataclass
class _TerminalPromptState:
    """Per-event-loop prompt coordination state (F93 lock, F94 cancel guard, M45 takeover, F124 SIGINT)."""

    lock: asyncio.Lock
    cancelled: bool = False
    controller: "_LiveTerminalController | None" = None
    cancel_active_turn: Callable[[], None] | None = None
    session_sigint_installed: bool = False


_TERMINAL_PROMPT_STATES: weakref.WeakKeyDictionary[
    asyncio.AbstractEventLoop, _TerminalPromptState
] = weakref.WeakKeyDictionary()


def _get_terminal_prompt_state() -> _TerminalPromptState:
    """Return the per-event-loop prompt state (lock, F94 cancel flag, live controller)."""
    loop = asyncio.get_running_loop()
    state = _TERMINAL_PROMPT_STATES.get(loop)
    if state is None:
        state = _TerminalPromptState(lock=asyncio.Lock())
        _TERMINAL_PROMPT_STATES[loop] = state
    return state


def _get_terminal_prompt_lock() -> asyncio.Lock:
    """Return the per-event-loop lock serializing interactive terminal prompts (F93)."""
    return _get_terminal_prompt_state().lock


def _is_terminal_prompt_active() -> bool:
    """Return True when an interactive terminal prompt currently holds the prompt lock."""
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return False
    state = _TERMINAL_PROMPT_STATES.get(loop)
    return state is not None and state.lock.locked()


class _RawPreservingInput(Input):
    """Input proxy that keeps the TTY in raw mode across run_in_terminal() stdout flushes (F216).

    ``prompt_toolkit.patch_stdout`` uses ``run_in_terminal()`` to erase and redraw
    the live prompt around background writes, which normally toggles
    ``input.cooked_mode()`` (re-enabling POSIX ``ICANON``/``ECHO``/``ISIG``) for the
    duration of each write. A Ctrl-D (``0x04``) arriving during that window is
    consumed as ``VEOF`` by the kernel line discipline and lost before prompt_toolkit
    can read it. Modal prompts exit ``prompt_async`` via ``suspend_for_modal()``
    (which exits ``raw_mode()`` cleanly), so stdout flushes never need cooked mode.
    """

    def __init__(self, inner: Input) -> None:
        self._inner = inner

    def fileno(self) -> int:
        return self._inner.fileno()

    def typeahead_hash(self) -> str:
        return self._inner.typeahead_hash()

    def read_keys(self) -> list[KeyPress]:
        return self._inner.read_keys()

    def flush_keys(self) -> list[KeyPress]:
        return self._inner.flush_keys()

    def flush(self) -> None:
        self._inner.flush()

    @property
    def closed(self) -> bool:
        return self._inner.closed

    def raw_mode(self) -> AbstractContextManager[None]:
        return self._inner.raw_mode()

    def cooked_mode(self) -> AbstractContextManager[None]:
        return nullcontext()

    def attach(
        self, input_ready_callback: Callable[[], None]
    ) -> AbstractContextManager[None]:
        return self._inner.attach(input_ready_callback)

    def detach(self) -> AbstractContextManager[None]:
        return self._inner.detach()

    def close(self) -> None:
        self._inner.close()


class _LiveTerminalController:
    """Keeps the terminal input line live while Mel works, with spinner inside the prompt (M45)."""

    def __init__(
        self,
        *,
        console: Console,
        turn_t0: float,
        status_label_ref: list[str],
        plan_mode_fn: Callable[[], bool],
        waiting_counts_fn: Callable[[], tuple[int, int]],
        on_line: Callable[[str], None],
        on_ctrl_c: Callable[[], None],
        initial_draft: str = "",
        handle_sigint: bool = True,
    ) -> None:
        self._console = console
        self._turn_t0 = turn_t0
        self._status_label_ref = status_label_ref
        self._plan_mode_fn = plan_mode_fn
        self._waiting_counts_fn = waiting_counts_fn
        self._on_line = on_line
        self._on_ctrl_c = on_ctrl_c
        self._handle_sigint = handle_sigint
        kb = KeyBindings()

        @kb.add("c-d")
        def _handle_busy_ctrl_d(event: Any) -> None:
            # F95: Ctrl-D while Mel is working must not remove the live input line.
            buf = event.current_buffer
            if buf.text:
                buf.delete(count=1)
            else:
                self._console.print(
                    "  [yellow]Mel is still working. Press Ctrl-C to stop, "
                    "or wait for the turn to finish.[/yellow]"
                )

        self._live_session: PromptSession[Any] = PromptSession(
            key_bindings=kb,
            input=_RawPreservingInput(create_input()),
            output=create_output(
                stdout=getattr(sys.stdout, "original_stdout", sys.stdout)
            ),
        )
        self._draft: str = initial_draft
        self._prompt_running: bool = False
        self._prompt_idle: asyncio.Event = asyncio.Event()
        self._prompt_idle.set()
        self._resume_event: asyncio.Event = asyncio.Event()
        self._resume_event.set()
        self._stopped: bool = False
        self._paused_stdout_proxy: StdoutProxy | None = None
        self.ctrl_c_requested: bool = False
        self._input_task: asyncio.Task[None] | None = None

    def _render_prompt(self) -> ANSI:
        elapsed_ms = int((time.monotonic() - self._turn_t0) * 1000)
        frame = _SPINNER_FRAMES[
            int((time.monotonic() - self._turn_t0) * 10) % len(_SPINNER_FRAMES)
        ]
        label = self._status_label_ref[0] if self._status_label_ref else "Thinking..."
        plan_tag = (
            "[bold magenta][planning][/bold magenta] " if self._plan_mode_fn() else ""
        )
        n_steers, n_queued = self._waiting_counts_fn()
        extra_bits: list[str] = []
        if n_steers:
            extra_bits.append(f"{n_steers} steer")
        if n_queued:
            extra_bits.append(f"{n_queued} queued")
        extra_txt = f" · {', '.join(extra_bits)}" if extra_bits else ""
        markup = (
            f"{plan_tag}[cyan]{frame} {rich_escape(label)} "
            f"{format_duration(elapsed_ms)}[/cyan][dim]{extra_txt}[/dim] "
            "[bold cyan]steer > [/bold cyan]"
        )
        return ANSI(_render_rich_prompt_ansi(self._console, markup))

    def invalidate(self) -> None:
        with suppress(Exception):
            app = self._live_session.app
            if app.is_running:
                app.invalidate()

    def start(self) -> None:
        if self._input_task is None:
            self._input_task = asyncio.create_task(self._input_loop())

    async def _input_loop(self) -> None:
        while not self._stopped:
            await self._resume_event.wait()
            if self._stopped:
                break
            self._prompt_idle.clear()
            self._prompt_running = True
            try:
                res: Any = await self._live_session.prompt_async(
                    self._render_prompt,
                    default=self._draft,
                    refresh_interval=0.1,
                    handle_sigint=self._handle_sigint,
                )
            except KeyboardInterrupt:
                with suppress(Exception):
                    self._draft = self._live_session.default_buffer.text
                self.ctrl_c_requested = True
                self._stopped = True
                self._on_ctrl_c()
                break
            except (EOFError, asyncio.CancelledError, OSError):
                with suppress(Exception):
                    if self._live_session.app.is_running:
                        self._draft = self._live_session.default_buffer.text
                break
            finally:
                self._prompt_running = False
                self._prompt_idle.set()

            if res is _MODAL_TAKEOVER:
                continue
            if res is _TURN_DONE:
                break
            if self._stopped:
                if isinstance(res, str) and res and not self._draft:
                    self._draft = res
                break
            if isinstance(res, str):
                self._draft = ""
                self._on_line(res)

    def request_ctrl_c(self) -> None:
        """Stop the live prompt immediately on SIGINT while preserving any draft text (F124)."""
        self.ctrl_c_requested = True
        self._stopped = True
        self._resume_event.set()
        with suppress(Exception):
            app = self._live_session.app
            if app.is_running:
                self._draft = self._live_session.default_buffer.text
                app.exit(result=_TURN_DONE)

    async def suspend_for_modal(self) -> None:
        """Pause the live input line and preserve half-typed text for a question/approval."""
        self._resume_event.clear()
        while not self._prompt_idle.is_set():
            with suppress(Exception):
                app = self._live_session.app
                if app.is_running:
                    self._draft = self._live_session.default_buffer.text
                    app.exit(result=_MODAL_TAKEOVER)
            with suppress(TimeoutError):
                await asyncio.wait_for(self._prompt_idle.wait(), timeout=0.02)
        # Flush queued patched-stdout writes and temporarily expose the real stdout so
        # modal panels render synchronously immediately before the inline prompt.
        cur_stdout = sys.stdout
        if isinstance(cur_stdout, StdoutProxy):
            with suppress(Exception):
                cur_stdout.flush()
            deadline = time.monotonic() + 0.25
            while not cur_stdout._flush_queue.empty() and time.monotonic() < deadline:
                await asyncio.sleep(0.01)
            await asyncio.sleep(0)
            self._paused_stdout_proxy = cur_stdout
            sys.stdout = cur_stdout.original_stdout

    def _restore_stdout_proxy(self) -> None:
        proxy = self._paused_stdout_proxy
        self._paused_stdout_proxy = None
        if (
            proxy is not None
            and not proxy.closed
            and sys.stdout is proxy.original_stdout
        ):
            sys.stdout = proxy

    def resume_after_modal(self) -> None:
        """Restore the live input line with the user's preserved half-typed text."""
        self._restore_stdout_proxy()
        if not self._stopped:
            self._resume_event.set()

    async def stop_turn(self) -> str:
        """Stop the live input loop at turn end/cancel and return any unsent draft text."""
        self._stopped = True
        self._restore_stdout_proxy()
        self._resume_event.set()
        while not self._prompt_idle.is_set():
            with suppress(Exception):
                app = self._live_session.app
                if app.is_running:
                    self._draft = self._live_session.default_buffer.text
                    app.exit(result=_TURN_DONE)
            with suppress(TimeoutError):
                await asyncio.wait_for(self._prompt_idle.wait(), timeout=0.02)
        if self._input_task is not None:
            if not self._input_task.done():
                self._input_task.cancel()
            with suppress(asyncio.CancelledError, OSError):
                await self._input_task
            self._input_task = None
        return self._draft


def _clear_task_cancellation() -> None:
    """Clear pending cancellation counts on the current asyncio task so later turns run cleanly."""
    task = asyncio.current_task()
    while task is not None and task.cancelling() > 0:
        task.uncancel()


def _render_rich_prompt_ansi(console: Console, prompt_text: str) -> str:
    """Render Rich markup prompt text to ANSI for prompt_toolkit."""
    with console.capture() as capture:
        console.print(prompt_text, end="")
    return capture.get()


async def _async_read_line(
    console: Console,
    prompt_text: str,
    *,
    prompt_session: PromptSession[str] | None = None,
) -> str:
    """Read one line asynchronously, cancelling immediately on a single Ctrl-C.

    Uses ``prompt_toolkit``'s ``PromptSession.prompt_async`` when stdin is a TTY
    (handling Ctrl-C on the first press, restoring termios, and never leaving a
    background stdin thread running), and falls back to an event-loop fd reader
    for non-TTY pipes.
    """
    stdin = sys.stdin
    if stdin is None:
        raise asyncio.CancelledError("Cancelled by user")
    is_tty = False
    with suppress(Exception):
        is_tty = bool(stdin.isatty())

    if is_tty:
        orig_stdout = getattr(sys.stdout, "original_stdout", sys.stdout)
        inline_session = prompt_session or PromptSession(
            output=create_output(stdout=orig_stdout)
        )
        rendered = _render_rich_prompt_ansi(console, prompt_text)
        prompt_state = _get_terminal_prompt_state()
        try:
            if prompt_session is None or (
                isinstance(PromptSession, type)
                and isinstance(prompt_session, PromptSession)
            ):
                return await inline_session.prompt_async(
                    ANSI(rendered),
                    handle_sigint=not prompt_state.session_sigint_installed,
                )
            return await inline_session.prompt_async(ANSI(rendered))
        except (KeyboardInterrupt, EOFError) as exc:
            raise asyncio.CancelledError("Cancelled by user") from exc

    console.print(prompt_text, end="")
    with suppress(Exception):
        console.file.flush()
    loop = asyncio.get_running_loop()
    try:
        fd = stdin.fileno()
    except (AttributeError, OSError, ValueError):
        line = stdin.readline()
        if not line:
            raise asyncio.CancelledError("Cancelled by user")
        return line.rstrip("\r\n")

    buf = bytearray()
    done: asyncio.Future[str] = loop.create_future()

    def _on_readable() -> None:
        if done.done():
            return
        try:
            chunk = os.read(fd, 1)
        except OSError as exc:
            done.set_exception(exc)
            return
        if not chunk:
            if buf:
                done.set_result(buf.decode("utf-8", errors="replace").rstrip("\r\n"))
            else:
                done.set_exception(EOFError())
            return
        if chunk == b"\x03":
            done.set_exception(KeyboardInterrupt())
            return
        if chunk == b"\n":
            done.set_result(buf.decode("utf-8", errors="replace").rstrip("\r"))
            return
        buf.extend(chunk)

    try:
        loop.add_reader(fd, _on_readable)
    except (OSError, NotImplementedError, PermissionError):
        line = stdin.readline()
        if not line:
            raise asyncio.CancelledError("Cancelled by user")
        return line.rstrip("\r\n")

    try:
        return await done
    except (KeyboardInterrupt, EOFError) as exc:
        raise asyncio.CancelledError("Cancelled by user") from exc
    finally:
        with suppress(Exception):
            loop.remove_reader(fd)


def _render_question_or_plan_prompt(console: Console, req: HumanInputRequest) -> str:
    """Render the Rich panel for a question or plan approval and return the input prompt."""
    if req.kind == "plan_approval":
        title = rich_escape(req.question or "Review and approve this plan")
        console.print(
            Panel(
                Markdown(req.plan or "(empty plan)"),
                title=f"[bold magenta]Plan Approval — {title}[/bold magenta]",
                border_style="magenta",
            )
        )
        console.print(
            "  [bold cyan]1.[/bold cyan] Approve (start work now)\n"
            "  [bold cyan]2.[/bold cyan] Approve & auto-accept edits\n"
            "  [bold cyan]3.[/bold cyan] Reject with feedback (stay in plan mode)"
        )
        return "[bold magenta]Decision [1/2/3 or a/e/r] (Ctrl-C to cancel): [/bold magenta]"

    body_lines = [f"[bold]{rich_escape(req.question)}[/bold]"]
    if req.options:
        body_lines.append("")
        for idx, opt in enumerate(req.options, start=1):
            body_lines.append(f"  [bold cyan]{idx}.[/bold cyan] {rich_escape(opt)}")
        body_lines.append(
            "\n[dim]Enter a number (1-"
            f"{len(req.options)}) or type your own answer (Ctrl-C to cancel).[/dim]"
        )
    else:
        body_lines.append("\n[dim]Type your answer (Ctrl-C to cancel).[/dim]")
    console.print(
        Panel(
            "\n".join(body_lines),
            title="[bold cyan]Mel Question[/bold cyan]",
            border_style="cyan",
        )
    )
    return "[bold cyan]Your answer > [/bold cyan]"


def _parse_question_answer(req: HumanInputRequest, raw: str) -> HumanInputResponse:
    if raw.isdigit() and req.options:
        choice_idx = int(raw)
        if 1 <= choice_idx <= len(req.options):
            chosen = req.options[choice_idx - 1]
            return HumanInputResponse(
                answer=chosen,
                selected_option=chosen,
                answered_by="user_terminal",
            )
    return HumanInputResponse(
        answer=raw,
        selected_option=None,
        answered_by="user_terminal",
    )


def _parse_plan_decision_initial(raw: str) -> HumanInputResponse | None:
    """Parse initial plan decision input; returns None if feedback prompt is needed."""
    low = raw.lower()
    if low in {"1", "a", "approve", "y", "yes"}:
        return HumanInputResponse(
            plan_decision="approve",
            selected_option="Approve",
            answered_by="user_terminal",
        )
    if low in {"2", "e", "auto", "auto_edits", "approve_auto_edits"}:
        return HumanInputResponse(
            plan_decision="approve_auto_edits",
            selected_option="Approve & auto-accept edits",
            answered_by="user_terminal",
        )
    if low in {"3", "r", "reject", "n", "no", ""}:
        return None
    return HumanInputResponse(
        plan_decision="reject",
        answer=raw,
        selected_option="Reject with feedback",
        answered_by="user_terminal",
    )


def make_terminal_input_handler(
    console: Console,
    *,
    before_prompt: Callable[[], None] | None = None,
    input_fn: Callable[[str], str] | None = None,
    prompt_session: PromptSession[str] | None = None,
) -> HumanInputHandler:
    """Create a Rich terminal HumanInputHandler for ``ask_user`` and ``exit_plan_mode``.

    When ``input_fn`` is omitted, returns a cancellable async handler powered by
    :func:`_async_read_line` so a single Ctrl-C cancels cleanly without leaving
    a background reader on stdin.
    """
    if input_fn is not None:

        def handle_sync(req: HumanInputRequest) -> HumanInputResponse:
            if before_prompt is not None:
                before_prompt()
            prompt_text = _render_question_or_plan_prompt(console, req)
            try:
                raw = input_fn(prompt_text).strip()
            except (KeyboardInterrupt, EOFError) as exc:
                raise asyncio.CancelledError("Cancelled by user") from exc
            if req.kind == "plan_approval":
                parsed = _parse_plan_decision_initial(raw)
                if parsed is not None:
                    return parsed
                try:
                    feedback = input_fn(
                        "[bold magenta]Feedback for Mel (optional): [/bold magenta]"
                    ).strip()
                except (KeyboardInterrupt, EOFError) as exc:
                    raise asyncio.CancelledError("Cancelled by user") from exc
                return HumanInputResponse(
                    plan_decision="reject",
                    answer=feedback,
                    selected_option="Reject with feedback",
                    answered_by="user_terminal",
                )
            return _parse_question_answer(req, raw)

        return handle_sync

    async def handle_async(req: HumanInputRequest) -> HumanInputResponse:
        state = _get_terminal_prompt_state()
        async with state.lock:
            if state.cancelled:
                raise asyncio.CancelledError("Cancelled by user")
            ctrl = state.controller
            if ctrl is not None:
                await ctrl.suspend_for_modal()
            try:
                if before_prompt is not None:
                    before_prompt()
                prompt_text = _render_question_or_plan_prompt(console, req)
                raw = (
                    await _async_read_line(
                        console, prompt_text, prompt_session=prompt_session
                    )
                ).strip()
                if req.kind == "plan_approval":
                    parsed = _parse_plan_decision_initial(raw)
                    if parsed is not None:
                        return parsed
                    feedback = (
                        await _async_read_line(
                            console,
                            "[bold magenta]Feedback for Mel (optional): [/bold magenta]",
                            prompt_session=prompt_session,
                        )
                    ).strip()
                    return HumanInputResponse(
                        plan_decision="reject",
                        answer=feedback,
                        selected_option="Reject with feedback",
                        answered_by="user_terminal",
                    )
                return _parse_question_answer(req, raw)
            except (KeyboardInterrupt, asyncio.CancelledError):
                state.cancelled = True
                raise
            finally:
                if ctrl is not None:
                    if state.cancelled:
                        ctrl._restore_stdout_proxy()
                    else:
                        ctrl.resume_after_modal()

    return handle_async


def _render_approval_panel(
    console: Console,
    policy: PermissionPolicy,
    tool_name: str,
    args: dict[str, Any],
    eval_res: PolicyResult,
) -> tuple[bool, bool, str]:
    """Render the Rich approval panel and return ``(is_once_only, is_provenance, prompt_text)``."""
    is_once_only = eval_res.once_only
    is_provenance = eval_res.source == "provenance" and bool(
        eval_res.provenance_matches
    )
    why_label = format_policy_why(eval_res.source, policy.mode)
    risk_line = (
        f"[dim]Risk:[/dim] {rich_escape(eval_res.risk_class.value)} · "
        f"[dim]why:[/dim] {rich_escape(why_label)}\n"
    )
    details = "\n".join(
        f"  {k}: {str(v)[:300] if k in {'url', 'query'} else str(v)[:160]}"
        for k, v in args.items()
    )
    if is_provenance:
        prov_blocks: list[str] = []
        for m in eval_res.provenance_matches:
            size_str = format_file_size(m.size_bytes)
            header = f"[bold red]{rich_escape(m.reason_note)}[/bold red]\n[dim]File:[/dim] {rich_escape(m.record.display_path)} ({size_str}"
            if m.is_binary:
                prov_blocks.append(f"{header}, binary — no preview)")
            else:
                body_lines = [
                    f"  {idx:>2} | {rich_escape(ln)}"
                    for idx, ln in enumerate(m.preview_lines, start=1)
                ]
                if m.truncated:
                    rem = max(0, m.total_lines - len(m.preview_lines))
                    more_txt = (
                        f"  ... ({rem} more line(s))"
                        if rem > 0
                        else "  ... (truncated)"
                    )
                    body_lines.append(f"[dim]{more_txt}[/dim]")
                preview_block = (
                    "\n".join(body_lines) if body_lines else "  [dim](empty file)[/dim]"
                )
                prov_blocks.append(f"{header})\n{preview_block}")
        prov_section = "\n\n".join(prov_blocks) + "\n\n"
        console.print(
            Panel(
                f"{prov_section}{risk_line}[bold yellow]Tool:[/bold yellow] {tool_name}\n{details}",
                title="[bold red]Approval Required — Agent-Written File[/bold red]",
                border_style="red",
            )
        )
        until_label = (
            "allow these files until they change"
            if len(eval_res.provenance_matches) > 1
            else "allow this file until it changes"
        )
        prompt_text = f"[bold yellow]Allow? \\[y (once) / u ({until_label}) / N (deny)]: [/bold yellow]"
        return is_once_only, True, prompt_text

    reason_line = (
        f"[bold red]{rich_escape(eval_res.reason)}[/bold red]\n" if is_once_only else ""
    )
    can_always_project = False
    can_git_viewing = False
    project_note = ""
    git_note = ""
    if (
        tool_name == "run_bash"
        and not is_once_only
        and policy.workspace_root is not None
        and policy.allow_project_commands
    ):
        cmd_text = str(args.get("command", ""))
        wd_text = str(args.get("workdir", "."))
        cwd_rel = normalize_cwd_rel(policy.workspace_root, wd_text)
        if cwd_rel is not None and is_always_allow_eligible(cmd_text)[0]:
            can_always_project = True
            proj_name = resolve_project_root(policy.workspace_root).name or str(
                policy.workspace_root
            )
            sbx = policy.sandbox_type
            project_note = (
                f"\n[dim]Project allow (\\[p]): exact command in project "
                f"'{rich_escape(proj_name)}' (folder: {rich_escape(cwd_rel)}, {sbx})[/dim]"
            )
        if (
            not policy.allow_git_viewing_session
            and is_git_viewing_command_eligible(
                cmd_text, workspace_root=policy.workspace_root, workdir=wd_text
            )[0]
        ):
            can_git_viewing = True
            git_note = (
                "\n[dim]Git viewing (\\[g]): Allow Git viewing commands in this session "
                "(git status/diff/log/show)[/dim]"
            )
    console.print(
        Panel(
            f"{reason_line}{risk_line}[bold yellow]Tool:[/bold yellow] {tool_name}\n{details}{git_note}{project_note}",
            title="[bold yellow]Approval Required[/bold yellow]",
            border_style="red" if is_once_only else "yellow",
        )
    )
    if is_once_only:
        prompt_text = "[bold yellow]Allow once? \\[y/N] (once-only policy prompt — cannot always allow): [/bold yellow]"
    elif can_git_viewing and can_always_project:
        prompt_text = "[bold yellow]Allow? \\[y (once) / g (Allow Git viewing commands in this session) / p (always in this project) / a (session) / N (deny)]: [/bold yellow]"
    elif can_git_viewing:
        prompt_text = "[bold yellow]Allow? \\[y (once) / g (Allow Git viewing commands in this session) / a (session) / N (deny)]: [/bold yellow]"
    elif can_always_project:
        prompt_text = "[bold yellow]Allow? \\[y (once) / p (always in this project) / a (session) / N (deny)]: [/bold yellow]"
    elif tool_name in {"web_fetch", "web_search"}:
        prompt_text = "[bold yellow]Allow? \\[y (once) / a (Allow web access for this session) / N (deny)]: [/bold yellow]"
    else:
        prompt_text = "[bold yellow]Allow? \\[y/N/a (always)]: [/bold yellow]"
    return is_once_only, False, prompt_text


def _apply_approval_answer(
    console: Console,
    policy: PermissionPolicy,
    tool_name: str,
    eval_res: PolicyResult,
    *,
    is_once_only: bool,
    is_provenance: bool,
    answer: str,
    return_decision: bool,
    args: dict[str, Any] | None = None,
    session_id: str = "",
) -> bool | ApprovalReply:
    if is_provenance:
        if answer in {"u", "until"}:
            if policy.provenance_tracker is not None:
                policy.provenance_tracker.approve_matches(eval_res.provenance_matches)
            names = ", ".join(
                m.record.display_path for m in eval_res.provenance_matches
            )
            console.print(f"[dim]Allowed {rich_escape(names)} until it changes.[/dim]")
            reply = ApprovalReply(
                decision="allow_once",
                decided_by="user_terminal",
                reason_override=f"{eval_res.reason} [approved until changed]",
            )
            return reply if return_decision else True
        if answer in {"y", "yes"}:
            reply = ApprovalReply(decision="allow_once", decided_by="user_terminal")
            return reply if return_decision else True
        reply = ApprovalReply(decision="deny", decided_by="user_terminal")
        return reply if return_decision else False

    if answer in {"g", "git"}:
        call_args = args or {}
        cmd_text = str(call_args.get("command", ""))
        wd_text = str(call_args.get("workdir", "."))
        if (
            tool_name == "run_bash"
            and not is_once_only
            and policy.workspace_root is not None
            and policy.allow_project_commands
            and is_git_viewing_command_eligible(
                cmd_text, workspace_root=policy.workspace_root, workdir=wd_text
            )[0]
        ):
            policy.allow_git_viewing_session = True
            console.print(
                "[dim]Allowed Git viewing commands (git status/diff/log/show) for this session.[/dim]"
            )
            reply = ApprovalReply(
                decision="allow_git_viewing_session",
                decided_by="user_terminal",
                source_override="git_viewing_session",
                reason_override="Allowed Git viewing commands in this session",
            )
            return reply if return_decision else True
        console.print(
            "[dim]This command does not qualify for Git viewing commands in this session; approving once only.[/dim]"
        )
        reply = ApprovalReply(decision="allow_once", decided_by="user_terminal")
        return reply if return_decision else True

    if answer in {"p", "project"}:
        call_args = args or {}
        cmd_text = str(call_args.get("command", ""))
        wd_text = str(call_args.get("workdir", "."))
        cwd_rel = (
            normalize_cwd_rel(policy.workspace_root, wd_text)
            if policy.workspace_root is not None
            else None
        )
        if (
            tool_name == "run_bash"
            and not is_once_only
            and policy.workspace_root is not None
            and cwd_rel is not None
            and is_always_allow_eligible(cmd_text)[0]
        ):
            store = policy.project_command_store or ProjectCommandStore()
            policy.project_command_store = store
            sbx: SandboxKind = policy.sandbox_type
            store.add(
                project_root=policy.workspace_root,
                command=cmd_text,
                cwd_rel=cwd_rel,
                sandbox_type=sbx,
                session_id=session_id,
            )
            proj_name = resolve_project_root(policy.workspace_root).name or str(
                policy.workspace_root
            )
            console.print(
                f"[dim]Always allowing '{rich_escape(cmd_text)}' in project "
                f"'{rich_escape(proj_name)}' (folder: {rich_escape(cwd_rel)}, {sbx}).[/dim]"
            )
            reply = ApprovalReply(
                decision="allow_project",
                decided_by="user_terminal",
                source_override="project_allowlist",
                reason_override="Allowed for this project",
            )
            return reply if return_decision else True
        console.print(
            "[dim]This command cannot be always-allowed for the project; approving once only.[/dim]"
        )
        reply = ApprovalReply(decision="allow_once", decided_by="user_terminal")
        return reply if return_decision else True

    if answer == "a":
        if is_once_only:
            console.print(
                "[dim]Once-only policy prompt: approved once only (session mode and always-allow list unchanged).[/dim]"
            )
            reply = ApprovalReply(decision="allow_once", decided_by="user_terminal")
            return reply if return_decision else True
        if tool_name in {"web_fetch", "web_search"}:
            # F232: one web-access choice covers both web_search and web_fetch for this session.
            policy.allowed_tools.update({"web_fetch", "web_search"})
            console.print(
                "[dim]Always allowing web access (web_search, web_fetch) for the rest of this session.[/dim]"
            )
        elif tool_name not in BUILTIN_TOOL_NAMES:
            policy.allowed_tools.add(tool_name)
            console.print(
                f"[dim]Always allowing '{tool_name}' for the rest of this session.[/dim]"
            )
        else:
            policy.auto_approve = True
            console.print(
                "[dim]Auto-approve enabled for the rest of this session.[/dim]"
            )
        reply = ApprovalReply(decision="allow_session", decided_by="user_terminal")
        return reply if return_decision else True
    if answer in {"y", "yes"}:
        reply = ApprovalReply(decision="allow_once", decided_by="user_terminal")
        return reply if return_decision else True
    reply = ApprovalReply(decision="deny", decided_by="user_terminal")
    return reply if return_decision else False


def make_terminal_approver(
    console: Console,
    policy: PermissionPolicy,
    *,
    before_prompt: Callable[[], None] | None = None,
    async_prompt: bool = False,
    prompt_session: PromptSession[str] | None = None,
) -> Approver:
    """Create a Rich terminal approval callback for the TUI.

    When ``async_prompt=True``, returns an ``async def`` approver using the
    shared cancellable :func:`_async_read_line` helper so a single Ctrl-C
    cancels cleanly with no leaked stdin reader thread.
    """
    before_prompt_ref: list[Callable[[], None] | None] = [before_prompt]

    if async_prompt:

        async def approve_async(
            tool_name: str,
            args: dict[str, Any],
            *,
            policy_result: PolicyResult | None = None,
            return_decision: bool = False,
        ) -> bool | ApprovalReply:
            state = _get_terminal_prompt_state()
            async with state.lock:
                # F94: if an earlier approval in this step was cancelled via Ctrl-C,
                # bail immediately without flashing the next approval panel.
                if state.cancelled:
                    raise asyncio.CancelledError("Cancelled by user")
                # Re-evaluate after acquiring the lock: an earlier approval in the same
                # step (e.g. 'a' for always or 'u' for allow-until-changed) may have
                # already allowed this call.
                fresh_eval = policy.evaluate_detailed(tool_name, args)
                if fresh_eval.decision is Decision.ALLOW:
                    auto_reply = ApprovalReply(
                        decision="session_allow",
                        decided_by="user_terminal",
                        source_override=fresh_eval.source,
                        reason_override=fresh_eval.reason,
                    )
                    return auto_reply if return_decision else True
                ctrl = state.controller
                if ctrl is not None:
                    await ctrl.suspend_for_modal()
                try:
                    if before_prompt_ref[0] is not None:
                        before_prompt_ref[0]()
                    eval_res = (
                        policy_result
                        if (
                            policy_result is not None
                            and fresh_eval.source == policy_result.source
                        )
                        else fresh_eval
                    )
                    is_once_only, is_provenance, prompt_text = _render_approval_panel(
                        console, policy, tool_name, args, eval_res
                    )
                    answer = (
                        (
                            await _async_read_line(
                                console, prompt_text, prompt_session=prompt_session
                            )
                        )
                        .strip()
                        .lower()
                    )
                    return _apply_approval_answer(
                        console,
                        policy,
                        tool_name,
                        eval_res,
                        is_once_only=is_once_only,
                        is_provenance=is_provenance,
                        answer=answer,
                        return_decision=return_decision,
                        args=args,
                    )
                except (KeyboardInterrupt, asyncio.CancelledError):
                    state.cancelled = True
                    raise
                finally:
                    if ctrl is not None and not state.cancelled:
                        ctrl.resume_after_modal()

        approve_async._set_before_prompt = (  # type: ignore[attr-defined]
            lambda cb: before_prompt_ref.__setitem__(0, cb)
        )
        return approve_async

    def approve_sync(
        tool_name: str,
        args: dict[str, Any],
        *,
        policy_result: PolicyResult | None = None,
        return_decision: bool = False,
    ) -> bool | ApprovalReply:
        if before_prompt_ref[0] is not None:
            before_prompt_ref[0]()
        eval_res = (
            policy_result
            if policy_result is not None
            else policy.evaluate_detailed(tool_name, args)
        )
        is_once_only, is_provenance, prompt_text = _render_approval_panel(
            console, policy, tool_name, args, eval_res
        )
        answer = console.input(prompt_text).strip().lower()
        return _apply_approval_answer(
            console,
            policy,
            tool_name,
            eval_res,
            is_once_only=is_once_only,
            is_provenance=is_provenance,
            answer=answer,
            return_decision=return_decision,
            args=args,
        )

    approve_sync._set_before_prompt = (  # type: ignore[attr-defined]
        lambda cb: before_prompt_ref.__setitem__(0, cb)
    )
    return approve_sync


@dataclass
class _TuiSessionTotals:
    """Mutable session-level counters updated across turns in ``run_tui``."""

    turns: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    requests: int = 0
    compactions: int = 0
    cost_usd: float | None = None


async def _execute_tui_turn(
    *,
    console: Console,
    runner: HarnessRunner,
    user_input: str,
    live_input_enabled: bool,
    queued_prompts: list[str],
    initial_draft: str,
    totals: _TuiSessionTotals,
    tracer: TraceLogger | None,
    active_status_ref: list[tuple[Any, list[bool]] | None],
    print_busy_status: Callable[[], None],
) -> str:
    """Run one TUI turn with live steer/queue input (when TTY) and return next idle draft."""
    console.print()
    turn_t0 = time.monotonic()
    prompt_state = _get_terminal_prompt_state()
    prompt_state.cancelled = False
    status_label = ["Thinking..."]
    live_ctrl: _LiveTerminalController | None = None
    status: Any = None
    status_active = [False]
    timer_task: asyncio.Task[None] | None = None
    next_draft = initial_draft

    if not live_input_enabled:
        status = console.status("[cyan]Thinking... 0.0s[/cyan]", spinner="dots")
        status_active = [True]
        active_status_ref[0] = (status, status_active)
        status.start()
        timer_task = asyncio.create_task(
            _tick_thinking_status(status, turn_t0, status_active, status_label)
        )

    def _maybe_start_spinner() -> None:
        if status is not None and not _is_terminal_prompt_active():
            status_active[0] = True
            status.start()
        elif live_ctrl is not None:
            live_ctrl.invalidate()

    def _maybe_stop_spinner() -> None:
        if status is not None:
            status_active[0] = False
            status.stop()

    turn_task: asyncio.Task[None] | None = None
    turn_had_error = False

    async def _consume_turn_events() -> None:
        nonlocal turn_had_error
        async with aclosing(runner.run_turn(user_input)) as turn_events:
            async for event in turn_events:
                if tracer:
                    tracer.log_event(event)
                if isinstance(event, PermissionDecision):
                    if (
                        event.source in {"project_allowlist", "read_only_command"}
                        and event.outcome == "allowed_auto"
                    ):
                        _maybe_stop_spinner()
                        cmd_preview = str(event.args.get("command", "")).strip()
                        suffix = f": {rich_escape(cmd_preview)}" if cmd_preview else ""
                        label = (
                            "Read-only command"
                            if event.source == "read_only_command"
                            else "Allowed for this project"
                        )
                        console.print(f"  [dim green]✓ {label}{suffix}[/dim green]")
                        _maybe_start_spinner()
                    continue
                if isinstance(event, (TurnStarted, ModelRequestStats)):
                    continue
                _maybe_stop_spinner()
                if isinstance(event, SteerQueued):
                    console.print(
                        f"  [cyan]↪ Steer queued (waiting for next step):[/cyan] "
                        f"{rich_escape(event.text)}"
                    )
                    _maybe_start_spinner()
                    continue
                if isinstance(event, SteerDelivered):
                    console.print(
                        f"  [green]↪ Steer delivered:[/green] {rich_escape(event.text)}"
                    )
                    _maybe_start_spinner()
                    continue
                if isinstance(event, SleepStarted):
                    secs_lbl = f"waiting {round(event.seconds)}s"
                    if event.reason:
                        secs_lbl = f"{secs_lbl} ({event.reason})"
                    status_label[0] = secs_lbl
                    if status is not None:
                        status.update(f"[cyan]{rich_escape(secs_lbl)}[/cyan]")
                    _maybe_start_spinner()
                    continue
                if isinstance(event, SleepFinished):
                    status_label[0] = "Thinking..."
                    _maybe_start_spinner()
                    continue
                if isinstance(event, QuestionAsked):
                    # Spinner is stopped; make_terminal_input_handler renders the prompt.
                    continue
                if isinstance(event, QuestionAnswered):
                    _maybe_start_spinner()
                    continue
                if isinstance(event, PlanModeChanged):
                    if event.active:
                        console.print(
                            "  [bold magenta]📋 Plan mode ON[/bold magenta] "
                            "[dim](writes disabled; shell/MCP ask)[/dim]"
                        )
                    else:
                        console.print(
                            f"  [cyan]📋 Plan mode OFF[/cyan] "
                            f"[dim](mode: {event.permission_mode})[/dim]"
                        )
                    _maybe_start_spinner()
                    continue
                if isinstance(event, HelperProgress):
                    tag = (
                        "[yellow]stopped[/yellow] " if event.status == "stopped" else ""
                    )
                    console.print(
                        f"  [dim]↳ helper ({rich_escape(event.helper_name)}):[/dim] "
                        f"{tag}[dim]{rich_escape(event.summary)}[/dim]"
                    )
                    continue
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
                    saved_note = ""
                    if event.output_ref and (
                        event.output_ref.get("truncated")
                        or "recall_output(" in (event.output_preview or "")
                        or "omitted from middle" in (event.output_preview or "")
                        or int(event.output_ref.get("size_bytes", 0)) > 15_000
                    ):
                        saved_note = (
                            f" [dim](saved: {event.output_ref.get('path', '')})[/dim]"
                        )
                    console.print(
                        f"  [green]✓ {event.tool_name}[/green] [dim]{first_line[:100]}[/dim]{saved_note}"
                    )
                    _maybe_start_spinner()
                elif isinstance(event, BudgetWarning):
                    console.print(
                        f"  [bold yellow]⚠ {rich_escape(event.message)}[/bold yellow]"
                    )
                    _maybe_start_spinner()
                elif isinstance(event, CacheBreak):
                    if event.reason == "unknown" and is_local_model(event.model_spec):
                        console.print(f"  [dim]ℹ {rich_escape(event.detail)}[/dim]")
                    else:
                        cb_style = "bold yellow" if event.reason == "unknown" else "dim"
                        console.print(
                            f"  [{cb_style}]⚡ Cache break ({event.reason}): "
                            f"{rich_escape(event.detail)}[/{cb_style}]"
                        )
                    _maybe_start_spinner()
                elif isinstance(event, AssistantReply):
                    totals.turns += 1
                    totals.input_tokens += event.input_tokens
                    totals.output_tokens += event.output_tokens
                    totals.cache_read_tokens += event.cache_read_tokens
                    totals.cache_write_tokens += event.cache_write_tokens
                    totals.requests += event.requests
                    elapsed_ms = (
                        event.duration_ms
                        if event.duration_ms > 0
                        else int((time.monotonic() - turn_t0) * 1000)
                    )
                    active_model = event.model_spec or runner.agent.model_spec
                    turn_cost = (
                        event.cost_usd
                        if event.cost_usd is not None
                        else estimate_cost_usd(
                            active_model,
                            event.input_tokens,
                            event.output_tokens,
                            event.cache_read_tokens,
                            cache_write_tokens=event.cache_write_tokens,
                            cache_write_1h_tokens=event.cache_write_1h_tokens,
                        )
                    )
                    sess_cost = event.session_cost_usd
                    if sess_cost is None and turn_cost is not None:
                        sess_cost = (totals.cost_usd or 0.0) + turn_cost
                    if sess_cost is not None:
                        totals.cost_usd = sess_cost
                    if turn_cost is not None:
                        sess_part = (
                            f" (session {format_usd(sess_cost)})"
                            if sess_cost is not None
                            else ""
                        )
                        cost_str = f" • ~{format_usd(turn_cost)}{sess_part}"
                    elif active_model.lower().startswith(("ollama:", "lmstudio:")):
                        sess_tok = (
                            event.session_tokens or runner.budget_tracker.session_tokens
                        )
                        cost_str = (
                            f" • session {format_tokens(sess_tok)} tok"
                            if sess_tok > 0
                            else ""
                        )
                    else:
                        cost_str = " • cost unknown"
                    verify_note = (
                        f" • [yellow]verify: {event.verify_status}[/yellow]"
                        if event.verify_status
                        in {"verify_failed", "timeout", "not_approved"}
                        else (
                            " • [green]verify: passed[/green]"
                            if event.verify_status == "passed"
                            else ""
                        )
                    )
                    cache_pct = format_cache_hit_pct(
                        event.input_tokens,
                        event.cache_read_tokens,
                        cache_write_tokens=event.cache_write_tokens,
                        model_spec=active_model,
                    )
                    subtitle = (
                        f"[dim]{event.model_spec} • {format_duration(elapsed_ms)} • "
                        f"steps: {event.requests} • "
                        f"tokens: {event.input_tokens:,} in ({event.cache_read_tokens:,} cached, cache: {cache_pct}) / "
                        f"{event.output_tokens:,} out{cost_str}[/dim]{verify_note}"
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
                    _maybe_start_spinner()
                elif isinstance(event, ContextCompacted):
                    totals.compactions += 1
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
                    if event.note:
                        console.print(f"  [dim]Note: {rich_escape(event.note)}[/dim]")
                    _maybe_start_spinner()
                elif isinstance(event, RepeatedCall):
                    who = (
                        f"[{event.agent_name}] "
                        if event.agent_name
                        and event.agent_name != runner.agent.agent_name
                        else ""
                    )
                    preview = (
                        f" {rich_escape(event.args_preview)}"
                        if event.args_preview
                        else ""
                    )
                    console.print(
                        f"  [dim]↻ {who}repeated {rich_escape(event.tool_name)} "
                        f"(×{event.count}, {event.action}){preview}[/dim]"
                    )
                    _maybe_start_spinner()
                elif isinstance(event, TodoUpdated):
                    console.print(
                        Panel.fit(
                            rich_escape(format_todo_list(event.items)),
                            title="[bold cyan]Todo List[/bold cyan]",
                            border_style="cyan",
                        )
                    )
                    _maybe_start_spinner()
                elif isinstance(event, VerifyStarted):
                    console.print(
                        f"  [cyan]🔍 Verifying (attempt {event.attempt}):[/cyan] "
                        f"[dim]{rich_escape(event.command)}[/dim]"
                    )
                    _maybe_start_spinner()
                elif isinstance(event, VerifyFinished):
                    if event.status == "passed":
                        console.print(
                            f"  [green]✓ Verify passed[/green] "
                            f"[dim](attempt {event.attempt}, {format_duration(event.duration_ms)})[/dim]"
                        )
                    elif event.status == "timeout":
                        console.print(
                            f"  [yellow]⏱ Verify timed out[/yellow] "
                            f"[dim](attempt {event.attempt}, {format_duration(event.duration_ms)})[/dim]"
                        )
                    elif event.status in {
                        "not_approved",
                        "skipped_missing_tool",
                    }:
                        label = (
                            "Verify not approved"
                            if event.status == "not_approved"
                            else "Verify skipped"
                        )
                        console.print(
                            f"  [yellow]⚠ {label}:[/yellow] "
                            f"[dim]{rich_escape(event.output_preview)}[/dim]"
                        )
                    else:
                        first_line = (
                            event.output_preview.splitlines()[0]
                            if event.output_preview
                            else ""
                        )
                        console.print(
                            f"  [red]✗ Verify failed[/red] "
                            f"[dim](attempt {event.attempt}, exit {event.exit_code}, "
                            f"{format_duration(event.duration_ms)}): "
                            f"{rich_escape(first_line[:100])}[/dim]"
                        )
                    _maybe_start_spinner()
                elif isinstance(event, ProviderUnavailable):
                    console.print(
                        f"  [yellow]⚠ Provider '{rich_escape(event.provider)}' "
                        f"{event.action}:[/yellow] [dim]{rich_escape(event.reason)}[/dim]"
                    )
                elif isinstance(event, ModelSwitch):
                    reason_txt = event.detail or event.reason
                    console.print(
                        f"  [yellow][model] {rich_escape(event.from_model)} \u2192 "
                        f"{rich_escape(event.to_model)}: {rich_escape(reason_txt)}[/yellow]"
                    )
                elif isinstance(event, RunError):
                    turn_had_error = True
                    elapsed_ms = (
                        event.duration_ms
                        if event.duration_ms > 0
                        else int((time.monotonic() - turn_t0) * 1000)
                    )
                    if event.session_cost_usd is not None:
                        totals.cost_usd = event.session_cost_usd
                    err_cost = ""
                    if event.cost_usd is not None:
                        sess_p = (
                            f" (session {format_usd(event.session_cost_usd)})"
                            if event.session_cost_usd is not None
                            else ""
                        )
                        err_cost = f" • ~{format_usd(event.cost_usd)}{sess_p}"
                    if event.input_tokens or event.output_tokens or err_cost:
                        err_cache_pct = format_cache_hit_pct(
                            event.input_tokens,
                            event.cache_read_tokens,
                            cache_write_tokens=event.cache_write_tokens,
                            model_spec=runner.agent.model_spec,
                        )
                        console.print(
                            f"[bold red]Error:[/bold red] {event.message}\n"
                            f"  [dim]{format_duration(elapsed_ms)} • "
                            f"tokens: {event.input_tokens:,} in ({event.cache_read_tokens:,} cached, cache: {err_cache_pct}) / "
                            f"{event.output_tokens:,} out{err_cost}[/dim]"
                        )
                    else:
                        console.print(f"[bold red]Error:[/bold red] {event.message}")

    def _cancel_active_turn() -> None:
        prompt_state.cancelled = True
        runner.agent.sandbox.cancel_running()
        if live_ctrl is not None:
            live_ctrl.request_ctrl_c()
        if turn_task is not None and not turn_task.done():
            turn_task.cancel()

    prompt_state.cancel_active_turn = _cancel_active_turn
    try:
        if live_input_enabled:

            def _handle_busy_line(raw_line: str) -> None:
                text = raw_line.strip()
                if not text:
                    return
                if text == "/queue" or text.startswith("/queue "):
                    q_msg = text[len("/queue") :].strip()
                    if not q_msg:
                        if queued_prompts:
                            for idx, qm in enumerate(queued_prompts, start=1):
                                console.print(
                                    f"  [cyan]{idx}.[/cyan] {rich_escape(qm)}"
                                )
                        else:
                            console.print("  [dim]No queued messages.[/dim]")
                    else:
                        queued_prompts.append(q_msg)
                        console.print(
                            f"  [cyan]📥 Queued (#{len(queued_prompts)}):[/cyan] "
                            f"{rich_escape(q_msg)}"
                        )
                    if live_ctrl is not None:
                        live_ctrl.invalidate()
                    return
                if text == "/status":
                    print_busy_status()
                    return
                if text in {"/exit", "/quit"}:
                    waiting_cnt = len(runner.pending_steers()) + len(queued_prompts)
                    if waiting_cnt > 0:
                        console.print(
                            f"  [yellow]⚠ {waiting_cnt} waiting message(s) would be discarded. "
                            "Press Ctrl-C to stop and recover them, or wait for Mel to finish.[/yellow]"
                        )
                    else:
                        console.print(
                            "  [yellow]Mel is still working. Press Ctrl-C to stop, "
                            "or wait for the turn to finish before /exit.[/yellow]"
                        )
                    return
                if text.startswith("/"):
                    console.print(
                        "  [yellow]Only /queue and /status work while Mel is running "
                        "(Enter steers, Ctrl-C stops).[/yellow]"
                    )
                    return
                if runner.steer(text) is None:
                    queued_prompts.append(text)
                    console.print(
                        f"  [cyan]📥 Queued (#{len(queued_prompts)}):[/cyan] "
                        f"{rich_escape(text)}"
                    )
                if live_ctrl is not None:
                    live_ctrl.invalidate()

            live_ctrl = _LiveTerminalController(
                console=console,
                turn_t0=turn_t0,
                status_label_ref=status_label,
                plan_mode_fn=lambda: runner.agent.policy.plan_mode,
                waiting_counts_fn=lambda: (
                    len(runner.pending_steers()),
                    len(queued_prompts),
                ),
                on_line=_handle_busy_line,
                on_ctrl_c=_cancel_active_turn,
                initial_draft=next_draft,
                handle_sigint=not prompt_state.session_sigint_installed,
            )
            next_draft = ""
            prompt_state.controller = live_ctrl
            with patch_stdout(raw=True):
                turn_task = asyncio.create_task(_consume_turn_events())
                live_ctrl.start()
                await turn_task
                next_draft = await live_ctrl.stop_turn()
        else:
            turn_task = asyncio.create_task(_consume_turn_events())
            await turn_task
        if turn_had_error:
            leftover_steers = runner.drain_undelivered_steers()
            if leftover_steers:
                if tracer is not None:
                    for s_txt in leftover_steers:
                        tracer.log_event(SteerReturned(text=s_txt, reason="error"))
                waiting_all = [*leftover_steers, *queued_prompts]
                queued_prompts.clear()
                if next_draft.strip():
                    waiting_all.append(next_draft)
                next_draft = "\n".join(waiting_all)
                console.print(
                    f"[dim]Returned {len(waiting_all)} waiting message(s) to the input box.[/dim]"
                )
    except (KeyboardInterrupt, asyncio.CancelledError):
        _clear_task_cancellation()
        prompt_state.cancelled = True
        runner.agent.sandbox.cancel_running()
        if turn_task is not None and not turn_task.done():
            turn_task.cancel()
            with suppress(asyncio.CancelledError, KeyboardInterrupt):
                await turn_task
        draft_after = ""
        if live_ctrl is not None:
            draft_after = await live_ctrl.stop_turn()
        waiting_steers = runner.drain_undelivered_steers()
        if waiting_steers and tracer is not None:
            for s_txt in waiting_steers:
                tracer.log_event(SteerReturned(text=s_txt, reason="cancelled"))
        waiting_all = [*waiting_steers, *queued_prompts]
        queued_prompts.clear()
        if draft_after.strip():
            waiting_all.append(draft_after)
        next_draft = "\n".join(waiting_all)
        for stopped_hp in runner.drain_stopped_helper_progress():
            if tracer is not None:
                tracer.log_event(stopped_hp)
            console.print(
                f"  [dim]↳ helper ({rich_escape(stopped_hp.helper_name)}):[/dim] "
                f"[yellow]{rich_escape(stopped_hp.summary)}[/yellow]"
            )
        console.print("\n[yellow]Interrupted.[/yellow]")
        if waiting_all:
            console.print(
                f"[dim]Returned {len(waiting_all)} waiting message(s) to the input box.[/dim]"
            )
    finally:
        prompt_state.cancel_active_turn = None
        prompt_state.controller = None
        if live_ctrl is not None:
            with suppress(Exception):
                await live_ctrl.stop_turn()
        active_status_ref[0] = None
        status_active[0] = False
        if timer_task is not None:
            timer_task.cancel()
            with suppress(asyncio.CancelledError):
                await timer_task
        if status is not None:
            status.stop()
    return next_draft


async def run_tui(
    runner: HarnessRunner,
    *,
    read_only: bool = False,
    max_steps_override: int | None = None,
    trace_path: Path | None = None,
    mcp_session: McpSession | None = None,
    console: Console | None = None,
    session_manager: TuiSessionManager | None = None,
    initial_session: StoredSession | None = None,
    session_id: str | None = None,
    session_lock: TuiSessionLock | None = None,
    explicit_permission_mode: PermissionMode | None = None,
    telemetry_db_path: Path | None = None,
    provenance_db_path: Path | None = None,
) -> None:
    """Interactive terminal REPL connected to the headless HarnessRunner."""
    console = console or Console()
    session: PromptSession[str] = PromptSession()
    tracer = TraceLogger(trace_path) if trace_path else None

    owned_manager = session_manager is None
    manager = session_manager or TuiSessionManager()

    active_session_id = (
        initial_session.session_id
        if initial_session is not None
        else (session_id or manager.generate_session_id())
    )
    runner.surface = "tui"
    runner.session_id = active_session_id
    active_created_at = (
        initial_session.created_at
        if initial_session is not None and initial_session.created_at
        else datetime.now(UTC).isoformat()
    )
    active_title = initial_session.title if initial_session is not None else ""
    already_persisted = initial_session is not None

    active_lock: TuiSessionLock | None = session_lock
    if active_lock is None:
        active_lock = manager.acquire_lock(active_session_id)

    if trace_path is not None:
        base_out = runner.agent.output_store.base_dir or default_outputs_dir()
        try:
            prune_old_output_dirs(base_out)
        except OSError:
            pass
        if not runner.agent.output_store.is_disk_backed:
            runner.agent.output_store.rebind_session_dir(
                session_outputs_dir("tui", active_session_id, base_dir=base_out),
                base_dir=base_out,
            )

    prov_store: ProvenanceStore | None = None
    try:
        prov_store = ProvenanceStore(provenance_db_path)
        prov_store.prune_older_than()
    except Exception:  # noqa: BLE001
        prov_store = None
    runner.agent.policy.provenance_tracker = ProvenanceTracker(
        surface="tui",
        session_id=active_session_id,
        workspace_root=runner.agent.workspace_root,
        store=prov_store,
        on_record=runner.agent.record_provenance,
    )

    total_turns = initial_session.turns if initial_session is not None else 0
    total_in = initial_session.input_tokens if initial_session is not None else 0
    total_out = initial_session.output_tokens if initial_session is not None else 0
    total_cache = (
        initial_session.cache_read_tokens if initial_session is not None else 0
    )
    total_cache_write = 0
    total_requests = initial_session.requests if initial_session is not None else 0
    total_compactions = (
        initial_session.compactions if initial_session is not None else 0
    )
    total_cost_usd: float | None = runner.budget_tracker.session_cost_usd_or_none
    if initial_session is not None:
        if runner.cache_tracker.last_request_ts is None:
            resumed_ts = initial_session.last_request_at or initial_session.updated_at
            runner.seed_resumed_cache(
                model_spec=initial_session.model_spec,
                agent_name=initial_session.agent_name,
                system_prompt=initial_session.system_prompt,
                cache_ttl=initial_session.cache_ttl,
                last_request_at=resumed_ts,
                had_prior_turns=initial_session.turns > 0,
            )
        seed_cost, seed_tok, seed_priced, seed_warn = get_session_usage_totals(
            "tui",
            active_session_id,
            db_path=telemetry_db_path,
            refresh=True,
        )
        runner.budget_tracker.seed_session_totals(
            cost_usd=seed_cost,
            tokens=seed_tok,
            has_priced_calls=seed_priced,
            warning=seed_warn,
        )
        total_cost_usd = runner.budget_tracker.session_cost_usd_or_none
    active_status_ref: list[tuple[Any, list[bool]] | None] = [None]

    def _pause_status() -> None:
        entry = active_status_ref[0]
        if entry is not None:
            st, active_flag = entry
            active_flag[0] = False
            with suppress(Exception):
                st.stop()

    if runner.human_input_handler is None:
        runner.human_input_handler = make_terminal_input_handler(
            console, before_prompt=_pause_status
        )
    # F88: ensure an interactive terminal approver is always attached (including in
    # full_access mode so plan-mode shell/MCP prompts ask instead of refusing).
    if runner.agent.approver is None:
        runner.agent.approver = make_terminal_approver(
            console,
            runner.agent.policy,
            before_prompt=_pause_status,
            async_prompt=True,
        )
    else:
        set_bp = getattr(runner.agent.approver, "_set_before_prompt", None)
        if callable(set_bp):
            set_bp(_pause_status)

    last_listed_sessions: list[StoredSession] = []

    def _save_current_session() -> bool:
        nonlocal already_persisted, active_title
        if (
            not already_persisted
            and not runner.agent.message_history
            and total_turns == 0
        ):
            return False
        record = snapshot_agent_session(
            runner.agent,
            session_id=active_session_id,
            title=active_title,
            created_at=active_created_at,
            turns=total_turns,
            input_tokens=total_in,
            output_tokens=total_out,
            cache_read_tokens=total_cache,
            requests=total_requests,
            compactions=total_compactions,
            max_steps=max_steps_override,
            last_request_at=runner.last_request_at,
        )
        active_title = record.title
        manager.save_session(record)
        already_persisted = True
        return True

    def _print_session_summary() -> None:
        if total_requests <= 0 and runner.budget_tracker.session_tokens <= 0:
            return
        sess_cost = runner.budget_tracker.session_cost_usd_or_none
        if sess_cost is None:
            sess_cost = total_cost_usd
        cost_part = f" • ~{format_usd(sess_cost)}" if sess_cost is not None else ""
        cache_pct = format_cache_hit_pct(
            total_in,
            total_cache,
            cache_write_tokens=total_cache_write,
            model_spec=runner.agent.model_spec,
        )
        console.print(
            f"[dim]Session totals: {total_requests} step(s) • "
            f"{total_in:,} in ({total_cache:,} cached, cache: {cache_pct}) / "
            f"{total_out:,} out{cost_part}[/dim]"
        )

    def _short_time(iso_ts: str) -> str:
        from maverick_harness.harness.timefmt import format_local_time

        return format_local_time(iso_ts, include_tz=True)

    mode_label = "read-only" if read_only else "full (read/write/bash)"
    checks_enabled = True
    trace_line = f"\n[dim]Trace:[/dim] {trace_path}" if trace_path else ""
    perm_mode = runner.agent.policy.mode
    if perm_mode == "full_access":
        approval_label = "full_access (auto)"
    elif perm_mode == "auto_edits":
        approval_label = "auto_edits (edits auto, bash ask)"
    else:
        approval_label = "supervised (ask [y/N/a])"
    resumed_note = (
        f" [dim](resumed · {total_turns} turn(s))[/dim]"
        if initial_session is not None
        else ""
    )
    budget_lines = ""
    if runner.budget_tracker.limits.has_any_limit():
        budget_lines += f"\n[dim]Budget:[/dim] {rich_escape(runner.budget_tracker.limits.summary())}"
    if (
        runner.budget_tracker.project_limits is not None
        and runner.budget_tracker.project_limits.has_any_limit()
    ):
        budget_lines += (
            f"\n[dim]Project budget:[/dim] "
            f"{rich_escape(runner.budget_tracker.project_limits.summary())} (.maverick/budget.toml)"
        )
    console.print(
        Panel.fit(
            f"[bold cyan]Maverick Harness[/bold cyan]\n"
            f"[dim]Session:[/dim] {active_session_id}{resumed_note}\n"
            f"[dim]Agent:[/dim] {runner.agent.agent_name}   "
            f"[dim]Model:[/dim] {runner.agent.model_spec}   "
            f"[dim]Mode:[/dim] {mode_label}\n"
            f"[dim]Sandbox:[/dim] {runner.agent.sandbox.name}   "
            f"[dim]Permissions:[/dim] {approval_label}"
            f"{'   [bold magenta][planning][/bold magenta]' if runner.agent.policy.plan_mode else ''}   "
            f"[dim]Cache TTL:[/dim] {runner.agent.cache_ttl}\n"
            f"[dim]Workspace:[/dim] {runner.agent.workspace_root}{trace_line}{budget_lines}\n"
            f"[dim]Commands:[/dim] /help, /status, /plan, /budget, /sessions, /resume, /models, /model <spec>, /agent <name>, /compact, /clear, /exit   "
            f"[dim]Pin:[/dim] !PIN -> <rule>",
            border_style="cyan",
        )
    )
    for b_warn in runner.budget_tracker.config_warnings:
        console.print(f"[bold yellow]Warning:[/bold yellow] {rich_escape(b_warn)}")
    tel_init_warn = runner.budget_tracker.consume_telemetry_warning()
    if tel_init_warn:
        console.print(
            f"[bold yellow]Warning:[/bold yellow] {rich_escape(tel_init_warn)}"
        )
    ctx_warning = check_ollama_context_mismatch(
        runner.agent.model_spec, context_window=runner.agent.context_window
    )
    if ctx_warning:
        console.print(f"[bold yellow]Warning:[/bold yellow] {ctx_warning}")

    queued_prompts: list[str] = []
    next_idle_default = ""
    exit_warned = False
    is_real_prompt_session = isinstance(PromptSession, type) and isinstance(
        session, PromptSession
    )
    stdin_is_tty = False
    with suppress(Exception):
        stdin_is_tty = bool(sys.stdin is not None and sys.stdin.isatty())
    live_input_enabled = is_real_prompt_session and stdin_is_tty

    def _print_busy_status() -> None:
        n_st = len(runner.pending_steers())
        n_q = len(queued_prompts)
        plan_txt = "on (planning)" if runner.agent.policy.plan_mode else "off"
        console.print(
            f"  [cyan]Status:[/cyan] agent={runner.agent.agent_name} • "
            f"model={runner.agent.model_spec} • plan={plan_txt} • "
            f"waiting={n_st} steer, {n_q} queued"
        )

    session_prompt_state = _get_terminal_prompt_state()
    sigint_loop: asyncio.AbstractEventLoop | None = None
    prev_sigint_handler: Any = None
    if (
        sys.platform != "win32"
        and threading.current_thread() is threading.main_thread()
    ):
        try:
            loop = asyncio.get_running_loop()
            prev_sigint_handler = signal.getsignal(signal.SIGINT)

            def _on_session_sigint() -> None:
                cancel_cb = session_prompt_state.cancel_active_turn
                if cancel_cb is not None:
                    cancel_cb()
                    return
                if is_real_prompt_session:
                    with suppress(Exception):
                        app = session.app
                        if app.is_running:
                            app.key_processor.send_sigint()

            loop.add_signal_handler(signal.SIGINT, _on_session_sigint)
            sigint_loop = loop
            session_prompt_state.session_sigint_installed = True
        except (NotImplementedError, ValueError, RuntimeError):
            sigint_loop = None
            prev_sigint_handler = None

    try:
        while True:
            if queued_prompts:
                user_input = queued_prompts.pop(0)
                exit_warned = False
                console.print(
                    f"\n[dim]▶ Running queued message:[/dim] {rich_escape(user_input)}"
                )
            else:
                try:
                    prompt_prefix = (
                        "\n[planning] you > "
                        if runner.agent.policy.plan_mode
                        else "\nyou > "
                    )
                    prompt_any: Any = session
                    if is_real_prompt_session:
                        draft_val = next_idle_default
                        next_idle_default = ""
                        user_input = (
                            await prompt_any.prompt_async(
                                prompt_prefix,
                                default=draft_val,
                                handle_sigint=not session_prompt_state.session_sigint_installed,
                            )
                        ).strip()
                    else:
                        user_input = (
                            await prompt_any.prompt_async(prompt_prefix)
                        ).strip()
                except (EOFError, KeyboardInterrupt, asyncio.CancelledError):
                    _clear_task_cancellation()
                    console.print()
                    _save_current_session()
                    _print_session_summary()
                    console.print("[dim]Goodbye![/dim]")
                    break

            if not user_input:
                continue
            if user_input in {"/exit", "/quit"}:
                if queued_prompts and not exit_warned:
                    exit_warned = True
                    console.print(
                        f"[yellow]⚠ {len(queued_prompts)} queued message(s) are still waiting. "
                        "Type /exit again to discard them and quit.[/yellow]"
                    )
                    continue
                _save_current_session()
                _print_session_summary()
                console.print("[dim]Goodbye![/dim]")
                break
            exit_warned = False
            if user_input == "/queue" or user_input.startswith("/queue "):
                q_arg = user_input[len("/queue") :].strip()
                if q_arg:
                    console.print(
                        "[dim]Mel is idle — send your message directly, or use /queue <text> while Mel is working.[/dim]"
                    )
                elif queued_prompts:
                    for idx, qm in enumerate(queued_prompts, start=1):
                        console.print(f"  [cyan]{idx}.[/cyan] {rich_escape(qm)}")
                else:
                    console.print("[dim]No queued messages.[/dim]")
                continue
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
                sess_cost_val = runner.budget_tracker.session_cost_usd_or_none
                if sess_cost_val is None:
                    sess_cost_val = total_cost_usd
                cost_text = (
                    f" (~{format_usd(sess_cost_val)})"
                    if sess_cost_val is not None
                    else ""
                )
                budget_line = (
                    f"\n[dim]Budget:[/dim] {rich_escape(runner.budget_tracker.limits.summary())} "
                    f"(session: {format_usd(sess_cost_val)}, {format_tokens(runner.budget_tracker.session_tokens)} tok)"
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
                decisions_line = (
                    f"\n[dim]Decisions:[/dim] "
                    f"{rich_escape(format_decision_counts(runner.decision_counts))}"
                )
                verify_line = (
                    f"\n[dim]Verify:[/dim] "
                    f"{rich_escape(format_verify_status_line(runner.agent.workspace_root, explicit_command=runner.verify_command, enabled=runner.verify_enabled, store_path=runner.verify_approvals_path))}"
                )
                status_cache_pct = format_cache_hit_pct(
                    total_in,
                    total_cache,
                    cache_write_tokens=total_cache_write,
                    model_spec=runner.agent.model_spec,
                )
                status_pool = build_model_pool(
                    runner.agent.model_spec, health=runner.provider_health
                )
                pool_avail_parts = [
                    f"{prov} ({len(specs)})"
                    for prov, specs in status_pool.models_by_provider.items()
                ]
                pool_unavail_parts = [
                    f"{prov}: {reason}"
                    for prov, reason in status_pool.unavailable_providers.items()
                ]
                pool_summary = (
                    ", ".join(pool_avail_parts) if pool_avail_parts else "(empty)"
                )
                if pool_unavail_parts:
                    pool_summary += f" · unavailable: {'; '.join(pool_unavail_parts)}"
                pool_line = f"\n[dim]Model pool:[/dim] {rich_escape(pool_summary)}"
                status_cfg = load_models_config(runner.agent.workspace_root)
                status_roles = resolve_all_roles(
                    pool=status_pool,
                    main_model=runner.agent.model_spec,
                    config=status_cfg,
                    cli_main_override=runner.agent.model_spec,
                    probe_ollama=False,
                )
                role_map_txt = ", ".join(
                    f"{r.role}={r.model_spec}" for r in status_roles
                )
                if status_cfg.fallback:
                    role_map_txt += f" · fallback={', '.join(status_cfg.fallback)}"
                roles_line = f"\n[dim]Roles:[/dim] {rich_escape(role_map_txt)}"
                console.print(
                    Panel.fit(
                        f"[dim]Session:[/dim] {active_session_id}   "
                        f"[dim]Agent:[/dim] {runner.agent.agent_name}   "
                        f"[dim]Model:[/dim] {runner.agent.model_spec}\n"
                        f"[dim]Context:[/dim] ~{est:,} / {trigger:,} trigger tokens "
                        f"({pct:.1f}% of trigger · window {window:,})   "
                        f"[dim]Compactions:[/dim] {total_compactions}\n"
                        f"[dim]Tokens:[/dim] {total_in:,} in ({total_cache:,} cached, cache: {status_cache_pct}) / "
                        f"{total_out:,} out ({total_requests} steps){cost_text}\n"
                        f"[dim]Messages:[/dim] {len(runner.agent.message_history)}   "
                        f"[dim]Sandbox:[/dim] {runner.agent.sandbox.name}   "
                        f"[dim]Cache TTL:[/dim] {runner.agent.cache_ttl}   "
                        f"[dim]Approvals:[/dim] {'auto' if runner.agent.policy.auto_approve else 'ask'}   "
                        f"[dim]Plan mode:[/dim] {'[bold magenta]on (planning)[/bold magenta]' if runner.agent.policy.plan_mode else 'off'}\n"
                        f"[dim]Trace:[/dim] {trace_text}\n"
                        f"[dim]Pinned rules ({len(pins)}):[/dim] {pins_text}"
                        f"{pool_line}"
                        f"{roles_line}"
                        f"{budget_line}"
                        f"{verify_line}"
                        f"{mcp_block}"
                        f"{policy_block}"
                        f"{decisions_line}",
                        title="[bold cyan]Session Status[/bold cyan]",
                        border_style="cyan",
                    )
                )
                continue
            if user_input == "/sessions":
                _save_current_session()
                last_listed_sessions = manager.list_for_workspace(
                    runner.agent.workspace_root
                )
                if not last_listed_sessions:
                    console.print(
                        f"[dim]No saved terminal sessions for {runner.agent.workspace_root}.[/dim]"
                    )
                    continue
                tbl = Table(
                    title=f"Terminal Sessions ({runner.agent.workspace_root.name})"
                )
                tbl.add_column("#", justify="right", style="bold cyan")
                tbl.add_column("Session ID", style="cyan", no_wrap=True)
                tbl.add_column("Title")
                tbl.add_column("Model", style="dim")
                tbl.add_column("Turns", justify="right")
                tbl.add_column("Updated", style="dim")
                tbl.add_column("Status")
                for idx, s in enumerate(last_listed_sessions, start=1):
                    if s.session_id == active_session_id:
                        st_label = "[green]current[/green]"
                    elif manager.is_in_use(s.session_id):
                        st_label = "[yellow]in use[/yellow]"
                    else:
                        st_label = "[dim]idle[/dim]"
                    tbl.add_row(
                        str(idx),
                        s.session_id,
                        rich_escape(s.title),
                        rich_escape(s.model_spec),
                        str(s.turns),
                        _short_time(s.updated_at or s.created_at),
                        st_label,
                    )
                console.print(tbl)
                console.print(
                    "[dim]Switch with: /resume <number or id> (e.g. /resume 2)[/dim]"
                )
                continue
            if user_input == "/resume" or user_input.startswith("/resume "):
                parts = user_input.split(maxsplit=1)
                if len(parts) < 2 or not parts[1].strip():
                    console.print(
                        "[yellow]Usage: /resume <number or session-id> (run /sessions to list)[/yellow]"
                    )
                    continue
                ref = parts[1].strip()
                target: StoredSession | None = None
                if ref.isdigit():
                    num = int(ref)
                    pool = (
                        last_listed_sessions
                        if last_listed_sessions
                        else manager.list_for_workspace(runner.agent.workspace_root)
                    )
                    if 1 <= num <= len(pool):
                        target = manager.get_session(pool[num - 1].session_id)
                        if target is None:
                            target = pool[num - 1]
                    else:
                        console.print(
                            f"[bold red]Invalid session number '{ref}'.[/bold red] "
                            f"Run /sessions (1..{len(pool)})."
                        )
                        continue
                else:
                    try:
                        target = manager.resolve_session(
                            ref, workspace_root=runner.agent.workspace_root
                        )
                    except SessionLookupError as e:
                        console.print(f"[bold red]{e}[/bold red]")
                        continue

                if target.session_id == active_session_id:
                    console.print(
                        f"[dim]Already in session '{active_session_id}'.[/dim]"
                    )
                    continue

                try:
                    load_session_history(target)
                except DamagedSessionError as e:
                    console.print(f"[bold red]{e}[/bold red]")
                    continue

                try:
                    new_lock = manager.acquire_lock(target.session_id)
                except SessionInUseError as e:
                    console.print(f"[bold red]{e}[/bold red]")
                    continue

                _save_current_session()
                if active_lock is not None:
                    active_lock.release()
                active_lock = new_lock

                prev_mode = target.permission_mode
                restored_mode = safe_restore_mode(prev_mode, explicit_permission_mode)
                runner.agent.policy.mode = restored_mode
                runner.agent.policy.allowed_tools.clear()
                runner.agent.policy.allow_git_viewing_session = False

                resumed_prompt = resolve_resumed_system_prompt(
                    target.system_prompt,
                    target.last_request_at or target.updated_at,
                    cache_ttl=runner.agent.cache_ttl,
                )
                loaded_workers = load_worker_catalog(runner.agent.workspace_root)
                target_agent_name = (
                    target.agent_name
                    if target.agent_name in loaded_workers.workers
                    else runner.agent.agent_name
                )
                needs_agent_rebuild = target_agent_name != runner.agent.agent_name or (
                    resumed_prompt is not None
                    and resumed_prompt != runner.agent._instructions
                )
                if needs_agent_rebuild:
                    # F88: always attach a terminal approver even in full_access mode so
                    # hard floors, provenance checks, and plan-mode shell/MCP prompts ask.
                    approver = make_terminal_approver(
                        console,
                        runner.agent.policy,
                        before_prompt=_pause_status,
                        async_prompt=True,
                    )
                    if mcp_session is not None:
                        mcp_session.set_policy(runner.agent.policy)
                        mcp_session.set_approver(approver)
                    runner.agent = build_agent_from_spec(
                        target_agent_name,
                        model_spec=runner.agent.model_spec,
                        read_only_override=read_only,
                        max_steps_override=max_steps_override,
                        policy=runner.agent.policy,
                        approver=approver,
                        sandbox=runner.agent.sandbox,
                        workspace_root=runner.agent.workspace_root,
                        autonomous=False,
                        catalog=loaded_workers.workers,
                        context_window=runner.agent.context_window,
                        max_context_tokens=runner.agent.max_context_tokens,
                        compaction_target_tokens=runner.agent.compaction_target_tokens,
                        summarizer=runner.agent.summarizer,
                        trace_summaries=runner.agent.trace_summaries,
                        mcp_session=mcp_session,
                        output_store=runner.agent.output_store,
                        cache_ttl=runner.agent.cache_ttl,
                        system_prompt_override=resumed_prompt,
                        model_override_explicit=True,
                    )
                    for warn in runner.agent.worker_warnings:
                        console.print(f"[yellow]Warning: {warn}[/yellow]")

                if runner.agent.output_store.is_disk_backed:
                    base_out = (
                        runner.agent.output_store.base_dir or default_outputs_dir()
                    )
                    runner.agent.output_store.rebind_session_dir(
                        session_outputs_dir(
                            "tui", target.session_id, base_dir=base_out
                        ),
                        base_dir=base_out,
                    )
                stripped = restore_history_onto_agent(runner.agent, target)
                runner.sync_todos_from_history()
                resumed_ts = target.last_request_at or target.updated_at
                runner.cache_tracker.reset()
                runner.seed_resumed_cache(
                    model_spec=target.model_spec,
                    agent_name=target.agent_name,
                    system_prompt=target.system_prompt,
                    cache_ttl=target.cache_ttl,
                    last_request_at=resumed_ts,
                    had_prior_turns=target.turns > 0,
                )
                total_cache_write = 0
                active_session_id = target.session_id
                runner.session_id = active_session_id
                if runner.agent.policy.provenance_tracker is not None:
                    runner.agent.policy.provenance_tracker.rebind_session(
                        active_session_id,
                        workspace_root=runner.agent.workspace_root,
                    )
                    runner.agent.policy.provenance_tracker.set_on_record(
                        runner.agent.record_provenance
                    )
                active_created_at = target.created_at or datetime.now(UTC).isoformat()
                active_title = target.title
                total_turns = target.turns
                total_in = target.input_tokens
                total_out = target.output_tokens
                total_cache = target.cache_read_tokens
                total_requests = target.requests
                total_compactions = target.compactions
                seed_cost, seed_tok, seed_priced, seed_warn = get_session_usage_totals(
                    "tui",
                    active_session_id,
                    db_path=telemetry_db_path,
                    refresh=True,
                )
                runner.budget_tracker.seed_session_totals(
                    cost_usd=seed_cost,
                    tokens=seed_tok,
                    has_priced_calls=seed_priced,
                    warning=seed_warn,
                )
                total_cost_usd = runner.budget_tracker.session_cost_usd_or_none
                already_persisted = True

                extra_notes: list[str] = []
                if seed_warn:
                    console.print(
                        f"[bold yellow]Warning:[/bold yellow] {rich_escape(seed_warn)}"
                    )
                    runner.budget_tracker.consume_telemetry_warning()
                if stripped:
                    extra_notes.append(f"sanitized {stripped} provider part(s)")
                if prev_mode == "full_access" and restored_mode != "full_access":
                    extra_notes.append(f"permission mode reset to {restored_mode}")
                note_suffix = f" ({'; '.join(extra_notes)})" if extra_notes else ""
                console.print(
                    f"[cyan]Resumed session '{active_session_id}'[/cyan] — "
                    f"{rich_escape(active_title)} "
                    f"({total_turns} turn(s), {len(runner.agent.message_history)} msg(s), "
                    f"mode: {restored_mode}){note_suffix}."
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
                pool = build_model_pool(
                    runner.agent.model_spec, health=runner.provider_health
                )
                runner.model_pool = pool
                avail = pool.all_models
                tbl = Table(title="Available Models")
                tbl.add_column("Provider", style="bold")
                tbl.add_column("Model Spec")
                tbl.add_column("Active")
                for spec in avail:
                    prov = spec.split(":", 1)[0] if ":" in spec else ""
                    active = (
                        "[green]*[/green]" if spec == runner.agent.model_spec else ""
                    )
                    tbl.add_row(prov, spec, active)
                console.print(tbl)
                if pool.unavailable_providers:
                    unavail_txt = "; ".join(
                        f"{p}: {r}" for p, r in pool.unavailable_providers.items()
                    )
                    console.print(f"[dim]Unavailable: {rich_escape(unavail_txt)}[/dim]")
                example = avail[0] if avail else runner.agent.model_spec
                console.print(
                    f"[dim]Switch anytime with: /model <provider:model> (e.g. /model {example})[/dim]"
                )
                continue
            if user_input == "/clear":
                saved_old = _save_current_session()
                old_id = active_session_id
                if active_lock is not None:
                    active_lock.release()
                runner.reset()
                runner.agent.policy.allow_git_viewing_session = False
                active_session_id = manager.generate_session_id()
                runner.session_id = active_session_id
                if runner.agent.policy.provenance_tracker is not None:
                    runner.agent.policy.provenance_tracker.rebind_session(
                        active_session_id,
                        workspace_root=runner.agent.workspace_root,
                    )
                    runner.agent.policy.provenance_tracker.set_on_record(
                        runner.agent.record_provenance
                    )
                active_lock = manager.acquire_lock(active_session_id)
                if runner.agent.output_store.is_disk_backed:
                    base_out = (
                        runner.agent.output_store.base_dir or default_outputs_dir()
                    )
                    runner.agent.output_store.rebind_session_dir(
                        session_outputs_dir(
                            "tui", active_session_id, base_dir=base_out
                        ),
                        base_dir=base_out,
                    )
                active_created_at = datetime.now(UTC).isoformat()
                active_title = ""
                already_persisted = False
                total_turns = 0
                total_in = total_out = total_cache = total_cache_write = (
                    total_requests
                ) = total_compactions = 0
                total_cost_usd = None
                runner.budget_tracker.reset_session()
                if saved_old:
                    console.print(
                        f"[yellow]Saved session '{old_id}' and started new session '{active_session_id}'.[/yellow]"
                    )
                else:
                    console.print(
                        f"[yellow]Conversation history cleared (session '{active_session_id}').[/yellow]"
                    )
                continue
            if user_input == "/compact":
                before, after = runner.compact_now()
                total_compactions += 1
                _save_current_session()
                rep = runner.last_compaction_report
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
                runner.refresh_pool()
                _save_current_session()
                note = (
                    f" (sanitized {stripped} provider-specific part(s))"
                    if stripped
                    else ""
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
                loaded_workers = load_worker_catalog(runner.agent.workspace_root)
                for w in loaded_workers.warnings:
                    console.print(f"[yellow]Warning: {w.format()}[/yellow]")
                parts = user_input.split(maxsplit=1)
                if len(parts) < 2 or parts[1].strip() not in loaded_workers.workers:
                    names = ", ".join(sorted(loaded_workers.workers))
                    console.print(
                        f"[yellow]Usage: /agent <name>  (available: {names})[/yellow]"
                    )
                    continue
                new_name = parts[1].strip()
                # F88: always attach a terminal approver even in full_access mode so
                # plan-mode shell/MCP prompts ask instead of refusing.
                approver = make_terminal_approver(
                    console,
                    runner.agent.policy,
                    before_prompt=_pause_status,
                    async_prompt=True,
                )
                if mcp_session is not None:
                    mcp_session.set_policy(runner.agent.policy)
                    mcp_session.set_approver(approver)
                prev_plan = runner.agent.approved_plan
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
                    catalog=loaded_workers.workers,
                    context_window=runner.agent.context_window,
                    max_context_tokens=runner.agent.max_context_tokens,
                    compaction_target_tokens=runner.agent.compaction_target_tokens,
                    summarizer=runner.agent.summarizer,
                    trace_summaries=runner.agent.trace_summaries,
                    mcp_session=mcp_session,
                    output_store=runner.agent.output_store,
                    cache_ttl=runner.agent.cache_ttl,
                )
                runner.agent.approved_plan = prev_plan
                for warn in runner.agent.worker_warnings:
                    console.print(f"[yellow]Warning: {warn}[/yellow]")
                if runner.agent.policy.provenance_tracker is not None:
                    runner.agent.policy.provenance_tracker.set_on_record(
                        runner.agent.record_provenance
                    )
                _save_current_session()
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
                _save_current_session()
                console.print(f"[cyan]Switched permission mode to '{new_mode}'.[/cyan]")
                continue
            if user_input == "/permissions" or user_input.startswith("/permissions "):
                pol = runner.agent.policy
                store = pol.project_command_store or ProjectCommandStore()
                ws_root = pol.workspace_root or Path.cwd().resolve()
                perm_parts = user_input.split(maxsplit=2)
                sub_cmd = perm_parts[1].lower() if len(perm_parts) > 1 else ""
                sub_val = perm_parts[2].strip() if len(perm_parts) > 2 else ""
                if sub_cmd == "clear":
                    removed = store.clear(project_root=ws_root)
                    console.print(
                        f"[cyan]Removed {removed} allowed command(s) for this project.[/cyan]"
                    )
                    continue
                if sub_cmd == "remove" and sub_val:
                    entries, _warn = store.list_entries(project_root=ws_root)
                    target_id = sub_val
                    if sub_val.isdigit():
                        idx = int(sub_val) - 1
                        if 0 <= idx < len(entries):
                            target_id = entries[idx].id
                    if store.remove(target_id):
                        console.print(
                            f"[cyan]Removed allowed command {rich_escape(target_id)}.[/cyan]"
                        )
                    else:
                        console.print(
                            f"[yellow]Allowed command '{rich_escape(sub_val)}' not found.[/yellow]"
                        )
                    continue
                entries, warn = store.list_entries(project_root=ws_root)
                proj_root = resolve_project_root(ws_root)
                ro_state = (
                    "on"
                    if (
                        pol.allow_project_commands and pol.auto_allow_read_only_commands
                    )
                    else "off"
                )
                console.print(
                    f"[bold cyan]Permissions[/bold cyan]  mode={pol.mode}  "
                    f"read-only commands={ro_state}  "
                    f"project={rich_escape(str(proj_root))}"
                )
                if warn:
                    console.print(f"  [yellow]Warning:[/yellow] {rich_escape(warn)}")
                if entries:
                    console.print("[dim]Always-allowed commands in this project:[/dim]")
                    for idx, entry in enumerate(entries, start=1):
                        console.print(
                            f"  [bold]{idx}.[/bold] [green]{rich_escape(entry.command)}[/green]  "
                            f"[dim](folder: {rich_escape(entry.cwd_rel)}, "
                            f"{entry.sandbox_type}, id: {entry.id})[/dim]"
                        )
                    console.print(
                        "[dim]Use /permissions remove <number|id> or /permissions clear.[/dim]"
                    )
                else:
                    console.print(
                        "[dim]No always-allowed commands saved for this project.[/dim]"
                    )
                continue
            if user_input == "/plan" or user_input.startswith("/plan "):
                pparts = user_input.split(maxsplit=1)
                parg = pparts[1].strip().lower() if len(pparts) > 1 else ""
                if parg == "status":
                    p_state = (
                        "on (planning)" if runner.agent.policy.plan_mode else "off"
                    )
                    has_plan = "yes" if runner.agent.approved_plan else "no"
                    console.print(
                        f"[magenta]Plan mode:[/magenta] {p_state} "
                        f"(approved plan saved: {has_plan})"
                    )
                    continue
                if parg in {"", "toggle"}:
                    target_plan = not runner.agent.policy.plan_mode
                elif parg in {"on", "enter", "start"}:
                    target_plan = True
                elif parg in {"off", "exit", "stop"}:
                    target_plan = False
                else:
                    console.print("[yellow]Usage: /plan [on|off|status][/yellow]")
                    continue
                pm_ev = runner.set_plan_mode(target_plan, source="user")
                if pm_ev is not None:
                    if tracer:
                        tracer.log_event(pm_ev)
                    _save_current_session()
                    if pm_ev.active:
                        console.print(
                            "[bold magenta]Plan mode ON[/bold magenta] — "
                            "file edits are refused and shell/MCP commands will ask. "
                            "Mel will be notified on your next message."
                        )
                    else:
                        console.print(
                            f"[cyan]Plan mode OFF[/cyan] (no plan approved; "
                            f"permission mode: {pm_ev.permission_mode}). "
                            "Mel will be notified on your next message."
                        )
                else:
                    already = "on" if target_plan else "off"
                    console.print(f"[dim]Plan mode is already {already}.[/dim]")
                continue
            if user_input == "/todos" or user_input.startswith("/todos "):
                tparts = user_input.split(maxsplit=1)
                targ = tparts[1].strip().lower() if len(tparts) > 1 else ""
                if targ == "clear":
                    clear_ev = runner.clear_todos()
                    _save_current_session()
                    if tracer:
                        tracer.log_event(clear_ev)
                    console.print("[yellow]Todo list cleared.[/yellow]")
                elif not targ:
                    console.print(
                        Panel.fit(
                            rich_escape(format_todo_list(runner.todos)),
                            title="[bold cyan]Todo List[/bold cyan]",
                            border_style="cyan",
                        )
                    )
                else:
                    console.print("[yellow]Usage: /todos [clear][/yellow]")
                continue
            if user_input == "/budget" or user_input.startswith("/budget "):
                barg = user_input[7:].strip()
                ok, bmsg = apply_budget_slash_command(runner.budget_tracker, barg)
                style = "cyan" if ok else "yellow"
                console.print(f"[{style}]{rich_escape(bmsg)}[/{style}]")
                continue
            if user_input == "/verify" or user_input.startswith("/verify "):
                vparts = user_input.split(maxsplit=1)
                varg = vparts[1].strip().lower() if len(vparts) > 1 else "status"
                if varg == "on":
                    runner.verify_enabled = True
                    console.print(
                        "[cyan]Verify-before-finishing enabled for this session.[/cyan]"
                    )
                elif varg == "off":
                    runner.verify_enabled = False
                    console.print(
                        "[yellow]Verify-before-finishing disabled for this session.[/yellow]"
                    )
                elif varg == "now":

                    async def _run_verify_now_stream() -> None:
                        async for vev in runner.run_verify_now():
                            if tracer:
                                tracer.log_event(vev)
                            if isinstance(vev, VerifyStarted):
                                console.print(
                                    f"  [cyan]🔍 Verifying (attempt {vev.attempt}):[/cyan] "
                                    f"[dim]{rich_escape(vev.command)}[/dim]"
                                )
                            elif isinstance(vev, VerifyFinished):
                                if vev.status == "passed":
                                    console.print(
                                        f"  [green]✓ Verify passed[/green] "
                                        f"[dim]({format_duration(vev.duration_ms)})[/dim]"
                                    )
                                elif vev.status == "timeout":
                                    console.print(
                                        f"  [yellow]⏱ Verify timed out[/yellow] "
                                        f"[dim]({format_duration(vev.duration_ms)})[/dim]"
                                    )
                                elif vev.status in {
                                    "not_approved",
                                    "skipped_no_changes",
                                    "skipped_missing_tool",
                                }:
                                    console.print(
                                        f"  [yellow]⚠ Verify ({vev.status}):[/yellow] "
                                        f"[dim]{rich_escape(vev.output_preview)}[/dim]"
                                    )
                                else:
                                    console.print(
                                        f"  [red]✗ Verify failed[/red] "
                                        f"[dim](exit {vev.exit_code}, {format_duration(vev.duration_ms)})[/dim]"
                                    )
                                if vev.output_preview and vev.status in {
                                    "failed",
                                    "timeout",
                                }:
                                    console.print(
                                        f"[dim]{rich_escape(vev.output_preview)}[/dim]"
                                    )

                    verify_task = asyncio.create_task(_run_verify_now_stream())

                    def _cancel_verify_now(
                        task: asyncio.Task[None] = verify_task,
                    ) -> None:
                        runner.agent.sandbox.cancel_running()
                        if not task.done():
                            task.cancel()

                    session_prompt_state.cancel_active_turn = _cancel_verify_now
                    try:
                        await verify_task
                    except (KeyboardInterrupt, asyncio.CancelledError):
                        _clear_task_cancellation()
                        console.print("\n[yellow]Verify cancelled.[/yellow]")
                    finally:
                        session_prompt_state.cancel_active_turn = None
                elif varg == "status":
                    line = format_verify_status_line(
                        runner.agent.workspace_root,
                        explicit_command=runner.verify_command,
                        enabled=runner.verify_enabled,
                    )
                    console.print(f"[cyan]Verify:[/cyan] {rich_escape(line)}")
                else:
                    console.print("[yellow]Usage: /verify [on|off|now|status][/yellow]")
                continue
            if user_input == "/checks" or user_input.startswith("/checks "):
                cparts = user_input.split(maxsplit=1)
                carg = cparts[1].strip().lower() if len(cparts) > 1 else "status"
                if carg == "on":
                    checks_enabled = True
                    console.print(
                        "[cyan]End-of-turn trace checks enabled for this session.[/cyan]"
                    )
                elif carg == "off":
                    checks_enabled = False
                    console.print(
                        "[yellow]End-of-turn trace checks disabled for this session.[/yellow]"
                    )
                elif carg == "status":
                    state_txt = "on" if checks_enabled else "off"
                    console.print(
                        f"[cyan]Checks:[/cyan] {state_txt} (warn/error note at end of turn)"
                    )
                else:
                    console.print("[yellow]Usage: /checks [on|off|status][/yellow]")
                continue

            if not active_title:
                active_title = redact_session_title(user_input)
            turn_totals = _TuiSessionTotals(
                turns=total_turns,
                input_tokens=total_in,
                output_tokens=total_out,
                cache_read_tokens=total_cache,
                cache_write_tokens=total_cache_write,
                requests=total_requests,
                compactions=total_compactions,
                cost_usd=total_cost_usd,
            )
            try:
                next_idle_default = await _execute_tui_turn(
                    console=console,
                    runner=runner,
                    user_input=user_input,
                    live_input_enabled=live_input_enabled,
                    queued_prompts=queued_prompts,
                    initial_draft=next_idle_default,
                    totals=turn_totals,
                    tracer=tracer,
                    active_status_ref=active_status_ref,
                    print_busy_status=_print_busy_status,
                )
            finally:
                total_turns = turn_totals.turns
                total_in = turn_totals.input_tokens
                total_out = turn_totals.output_tokens
                total_cache = turn_totals.cache_read_tokens
                total_cache_write = turn_totals.cache_write_tokens
                total_requests = turn_totals.requests
                total_compactions = turn_totals.compactions
                total_cost_usd = turn_totals.cost_usd
                _save_current_session()
                if tracer is not None:
                    turn_issues = await asyncio.to_thread(
                        index_and_check_trace_safe,
                        tracer.path,
                        db_path=telemetry_db_path,
                        workspace_root=runner.agent.workspace_root,
                    )
                    if checks_enabled:
                        note = format_turn_issues_note(turn_issues)
                        if note:
                            has_err = any(i.severity == "error" for i in turn_issues)
                            style = "bold red" if has_err else "yellow"
                            console.print(f"  [{style}]⚑ {rich_escape(note)}[/{style}]")
    finally:
        if sigint_loop is not None:
            session_prompt_state.session_sigint_installed = False
            session_prompt_state.cancel_active_turn = None
            with suppress(Exception):
                sigint_loop.remove_signal_handler(signal.SIGINT)
            if prev_sigint_handler is not None:
                with suppress(Exception):
                    signal.signal(signal.SIGINT, prev_sigint_handler)
        with suppress(Exception):
            _save_current_session()
        if active_lock is not None:
            active_lock.release()
        if owned_manager:
            manager.close()
