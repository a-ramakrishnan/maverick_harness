"""Shared per-workspace LSP lifecycle manager: lazy start, idle reaper, and crash recovery (M40 Phase 1)."""

from __future__ import annotations

import asyncio
import atexit
import logging
import threading
import time
from collections.abc import Awaitable, Callable
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypeVar

from maverick_harness.lsp.client import (
    LspClient,
    LspError,
    LspProcessExitedError,
)
from maverick_harness.lsp.config import (
    SUPPORTED_LANGUAGES,
    LspConfig,
    LspLanguage,
    load_lsp_config,
)
from maverick_harness.lsp.protocol import LspDiagnostic, LspLocation
from maverick_harness.lsp.trust import (
    ResolvedLspServer,
    has_any_available_lsp_server,
    has_any_discoverable_lsp_server,
    resolve_lsp_server,
)

logger = logging.getLogger(__name__)

_T = TypeVar("_T")


class LspUnavailableError(LspError):
    """Raised when no language server can handle a request (missing, unapproved, Docker, disabled)."""


@dataclass
class _ManagedServer:
    language: LspLanguage
    client: LspClient | None = None
    crashes: int = 0
    disabled_after_crash: bool = False
    last_used: float = 0.0
    loop: asyncio.AbstractEventLoop | None = None
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    thread_lock: threading.Lock = field(default_factory=threading.Lock)
    idle_task: asyncio.Task[None] | None = None
    start_task: asyncio.Task[LspClient] | None = None
    warmup_tasks: dict[Path, asyncio.Task[None]] = field(default_factory=dict)
    starting_client: LspClient | None = None
    starting_config: (
        tuple[tuple[str, ...] | None, Path | None, Path | None, bool] | None
    ) = None
    active_command: tuple[str, ...] | None = None
    active_python_path: Path | None = None
    active_tsdk_path: Path | None = None
    active_allow_project_paths: bool = False


class LspManager:
    """Manages lazy, shared language server connections for one workspace folder.

    Lifecycle rules (M40):
    - No server process starts until the first lookup or diagnostics call.
    - Idle servers shut down automatically after ``config.idle_timeout_seconds`` (15 min default).
    - After an unexpected crash, the server restarts ONCE (``max_restarts = 1``), then stays off.
    - Disabled completely in the Docker sandbox.
    """

    def __init__(
        self,
        workspace_root: Path,
        *,
        config: LspConfig | None = None,
        approvals_path: Path | None = None,
        search_path: str | None = None,
        is_docker_sandbox: bool = False,
        max_restarts: int = 1,
        env: dict[str, str] | None = None,
    ) -> None:
        self.workspace_root: Path = workspace_root.resolve()
        self.config: LspConfig = (
            config if config is not None else load_lsp_config(self.workspace_root)
        )
        self.approvals_path: Path | None = approvals_path
        self.search_path: str | None = search_path
        self.is_docker_sandbox: bool = is_docker_sandbox
        self.max_restarts: int = max(0, max_restarts)
        self._env_override: dict[str, str] | None = env
        self._session_count: int = 0
        self._shared_key: tuple[Path, bool, Path | None] | None = None
        self._clients_lock: threading.Lock = threading.Lock()
        self._tracked_clients: dict[LspClient, asyncio.AbstractEventLoop] = {}
        self._shutdown_gen: int = 0
        self._servers: dict[LspLanguage, _ManagedServer] = {
            lang: _ManagedServer(language=lang) for lang in SUPPORTED_LANGUAGES
        }
        self._register_for_exit()

    def _track_client(self, client: LspClient, loop: asyncio.AbstractEventLoop) -> int:
        with self._clients_lock:
            self._tracked_clients[client] = loop
            return self._shutdown_gen

    def _untrack_client(self, client: LspClient) -> None:
        with self._clients_lock:
            self._tracked_clients.pop(client, None)

    async def _close_client(self, client: LspClient) -> None:
        try:
            await client.close()
        finally:
            self._untrack_client(client)

    def _force_kill_client(self, client: LspClient) -> None:
        try:
            client.force_kill_sync()
        finally:
            self._untrack_client(client)

    def _reap_closed_loop_clients(self) -> None:
        """Stop any tracked clients whose owning event loop has already closed."""
        stale: list[LspClient] = []
        with self._clients_lock:
            for client, client_loop in list(self._tracked_clients.items()):
                if client_loop.is_closed():
                    stale.append(client)
                    self._tracked_clients.pop(client, None)
        for client in stale:
            with suppress(Exception):
                client.force_kill_sync()

    def _register_for_exit(self) -> None:
        with _REGISTRY_LOCK:
            _LIVE_MANAGERS.add(self)

    def resolve(self, language: LspLanguage) -> ResolvedLspServer:
        """Resolve the current server plan for ``language`` without starting any process."""
        return resolve_lsp_server(
            language,
            self.workspace_root,
            config=self.config,
            approvals_path=self.approvals_path,
            search_path=self.search_path,
            is_docker_sandbox=self.is_docker_sandbox,
        )

    def has_any_available_server(self) -> bool:
        """Return True if at least one language server can start right now."""
        return has_any_available_lsp_server(
            self.workspace_root,
            config=self.config,
            approvals_path=self.approvals_path,
            search_path=self.search_path,
            is_docker_sandbox=self.is_docker_sandbox,
        )

    def has_any_discoverable_server(self) -> bool:
        """Return True if a server is available now OR only waiting for project approval."""
        return has_any_discoverable_lsp_server(
            self.workspace_root,
            config=self.config,
            approvals_path=self.approvals_path,
            search_path=self.search_path,
            is_docker_sandbox=self.is_docker_sandbox,
        )

    @property
    def session_count(self) -> int:
        with _REGISTRY_LOCK:
            return self._session_count

    def acquire_session(self) -> int:
        """Register an active session using this shared manager (F109)."""
        with _REGISTRY_LOCK:
            self._session_count += 1
            return self._session_count

    def _evict_if_shared(self) -> None:
        with _REGISTRY_LOCK:
            if (
                self._shared_key is not None
                and _SHARED_MANAGERS.get(self._shared_key) is self
            ):
                _SHARED_MANAGERS.pop(self._shared_key, None)
            _LIVE_MANAGERS.discard(self)

    def _reset_crash_state(self) -> None:
        for state in self._servers.values():
            state.crashes = 0
            state.disabled_after_crash = False

    def release_session(self) -> int:
        """Release one session synchronously; stops servers when last session closes (F109)."""
        should_stop = False
        with _REGISTRY_LOCK:
            if self._session_count > 0:
                self._session_count -= 1
            remaining = self._session_count
            if remaining == 0:
                should_stop = True
                self._evict_if_shared()
        if should_stop:
            self.force_kill_sync()
            self._reset_crash_state()
        return remaining

    async def release_session_async(self) -> int:
        """Release one session asynchronously; gracefully shuts down when last closes (F109)."""
        should_stop = False
        with _REGISTRY_LOCK:
            if self._session_count > 0:
                self._session_count -= 1
            remaining = self._session_count
            if remaining == 0:
                should_stop = True
                self._evict_if_shared()
        if should_stop:
            await self.shutdown()
            self._reset_crash_state()
        return remaining

    def is_running(self, language: LspLanguage) -> bool:
        state = self._servers[language]
        return state.client is not None and state.client.is_alive

    def running_pids(self) -> dict[LspLanguage, int]:
        out: dict[LspLanguage, int] = {}
        for lang, state in self._servers.items():
            if state.client is not None and state.client.is_alive and state.client.pid:
                out[lang] = state.client.pid
        return out

    def crash_count(self, language: LspLanguage) -> int:
        return self._servers[language].crashes

    def is_disabled_after_crash(self, language: LspLanguage) -> bool:
        return self._servers[language].disabled_after_crash

    def _schedule_idle_shutdown(self, state: _ManagedServer) -> None:
        if state.idle_task is not None and not state.idle_task.done():
            state.idle_task.cancel()
        idle_secs = self.config.idle_timeout_seconds
        if idle_secs <= 0:
            return
        owner_loop = asyncio.get_running_loop()
        owner_lock = state.lock

        async def _reap() -> None:
            try:
                await asyncio.sleep(idle_secs)
                if (
                    state.loop is owner_loop
                    and state.client is not None
                    and state.client.is_alive
                    and (time.monotonic() - state.last_used) >= idle_secs - 0.05
                ):
                    async with owner_lock:
                        client: LspClient | None = None
                        with state.thread_lock:
                            if (
                                state.loop is owner_loop
                                and state.client is not None
                                and (time.monotonic() - state.last_used)
                                >= idle_secs - 0.05
                            ):
                                logger.info(
                                    "Stopping idle %s LSP server for %s.",
                                    state.language,
                                    self.workspace_root,
                                )
                                client = state.client
                                state.client = None
                        if client is not None:
                            await self._close_client(client)
            except asyncio.CancelledError:
                return

        state.idle_task = asyncio.create_task(
            _reap(), name=f"lsp-idle-{state.language}"
        )

    def _reset_for_loop(
        self, state: _ManagedServer, current_loop: asyncio.AbstractEventLoop
    ) -> asyncio.Lock:
        """Drop a server/lock/tasks created on another event loop so the new loop starts cleanly (F111/F123)."""
        to_kill: list[LspClient] = []
        with state.thread_lock:
            if state.loop is current_loop:
                return state.lock
            if state.loop is not None:
                old_loop = state.loop
                old_closed = old_loop.is_closed()
                if old_closed:
                    if state.idle_task is not None and not state.idle_task.done():
                        with suppress(Exception):
                            state.idle_task.cancel()
                    if state.start_task is not None and not state.start_task.done():
                        with suppress(Exception):
                            state.start_task.cancel()
                    for wt in list(state.warmup_tasks.values()):
                        if not wt.done():
                            with suppress(Exception):
                                wt.cancel()
                    if state.starting_client is not None:
                        to_kill.append(state.starting_client)
                    if state.client is not None:
                        to_kill.append(state.client)
                else:
                    # Another thread's event loop is actively running; cancel background
                    # tasks safely on that loop, but keep active clients tracked for
                    # shutdown()/exit cleanup instead of aborting an in-flight RPC.
                    if state.idle_task is not None and not state.idle_task.done():
                        with suppress(Exception):
                            old_loop.call_soon_threadsafe(state.idle_task.cancel)
                    for wt in list(state.warmup_tasks.values()):
                        if not wt.done():
                            with suppress(Exception):
                                old_loop.call_soon_threadsafe(wt.cancel)
                state.idle_task = None
                state.start_task = None
                state.warmup_tasks.clear()
                state.starting_client = None
                state.client = None
                state.starting_config = None
                state.active_command = None
                state.active_python_path = None
                state.active_tsdk_path = None
                state.active_allow_project_paths = False
                state.lock = asyncio.Lock()
            state.loop = current_loop
            loop_lock = state.lock

        for client in to_kill:
            self._force_kill_client(client)
        self._reap_closed_loop_clients()
        return loop_lock

    def get_cached_diagnostics(
        self, language: LspLanguage, path: Path
    ) -> tuple[list[LspDiagnostic], bool] | None:
        """Return cached ``(diags, confirmed)`` if server is alive and file is unchanged."""
        state = self._servers[language]
        if state.loop is not None:
            try:
                if asyncio.get_running_loop() is not state.loop:
                    return None
            except RuntimeError:
                pass
        client = state.client
        if client is None or not client.is_alive:
            return None
        return client.get_cached_diagnostics(path)

    def warm_file_in_background(self, language: LspLanguage, path: Path) -> None:
        """Warm up ``path`` diagnostics in a shielded background task (F114).

        When an edit check times out while the server is starting or analyzing
        a large file for the first time, this task finishes syncing and caching
        confirmed diagnostics in the background so the next edit gets a 0ms
        baseline cache hit.
        """
        state = self._servers[language]
        self._reset_for_loop(state, asyncio.get_running_loop())
        if state.disabled_after_crash or self.is_docker_sandbox:
            return
        resolved = path.resolve()
        existing = state.warmup_tasks.get(resolved)
        if existing is not None and not existing.done():
            return

        async def _warm() -> None:
            try:
                await self.diagnostics_with_status(
                    language,
                    resolved,
                    timeout=max(15.0, float(self.config.request_timeout_seconds)),
                )
            except asyncio.CancelledError:
                return
            except Exception:  # noqa: BLE001
                return
            finally:
                if state.warmup_tasks.get(resolved) is task:
                    state.warmup_tasks.pop(resolved, None)

        task = asyncio.create_task(_warm(), name=f"lsp-warm-{language}")
        state.warmup_tasks[resolved] = task

    async def _ensure_client(self, language: LspLanguage) -> LspClient:
        state = self._servers[language]
        my_loop = asyncio.get_running_loop()
        loop_lock = self._reset_for_loop(state, my_loop)
        start_task: asyncio.Task[LspClient] | None = None
        async with loop_lock:
            resolved = self.resolve(language)
            if resolved.command is None:
                raise LspUnavailableError(resolved.unavailable_reason)
            if state.disabled_after_crash:
                raise LspUnavailableError(
                    f"The {language} language server crashed repeatedly and has been "
                    "disabled for this session. Use grep_search instead."
                )

            allow_project_paths = resolved.approval_state == "approved"
            desired_config = (
                resolved.command,
                resolved.python_path,
                resolved.tsdk_path,
                allow_project_paths,
            )

            # If an existing client on THIS loop matches the resolved command/runtimes and is alive, reuse it.
            with state.thread_lock:
                same_loop = state.loop is my_loop
                existing_client = state.client if same_loop else None
                existing_start_task = state.start_task if same_loop else None
                existing_starting_config = state.starting_config if same_loop else None

            if existing_client is not None and existing_client.is_alive:
                if (
                    state.active_command == resolved.command
                    and state.active_python_path == resolved.python_path
                    and state.active_tsdk_path == resolved.tsdk_path
                    and state.active_allow_project_paths == allow_project_paths
                ):
                    with state.thread_lock:
                        if state.loop is my_loop and state.client is existing_client:
                            state.last_used = time.monotonic()
                            self._schedule_idle_shutdown(state)
                    return existing_client
                # Resolved command or approved runtime changed -> clean restart.
                with state.thread_lock:
                    if state.client is existing_client:
                        state.client = None
                await self._close_client(existing_client)
            elif existing_client is not None and not existing_client.is_alive:
                # Server died between calls: count as a crash.
                with state.thread_lock:
                    if state.client is existing_client:
                        state.client = None
                with suppress(Exception):
                    await self._close_client(existing_client)
                state.crashes += 1
                if state.crashes > self.max_restarts:
                    state.disabled_after_crash = True
                    raise LspUnavailableError(
                        f"The {language} language server crashed repeatedly and has been "
                        "disabled for this session. Use grep_search instead."
                    )

            # F114: Reuse an in-flight background startup if config matches so a
            # short edit-diagnostics timeout never cancels and kills a warming server.
            if (
                existing_start_task is not None
                and not existing_start_task.done()
                and existing_starting_config == desired_config
            ):
                start_task = existing_start_task
            else:
                if existing_start_task is not None and not existing_start_task.done():
                    existing_start_task.cancel()
                    old_starting: LspClient | None = None
                    with state.thread_lock:
                        if state.loop is my_loop:
                            old_starting = state.starting_client
                            state.starting_client = None
                    if old_starting is not None:
                        with suppress(Exception):
                            await self._close_client(old_starting)
                client = LspClient(
                    language=language,
                    command=resolved.command,
                    workspace_root=self.workspace_root,
                    python_path=resolved.python_path,
                    tsdk_path=resolved.tsdk_path,
                    allow_project_paths=allow_project_paths,
                    env=self._env_override,
                    startup_timeout=self.config.startup_timeout_seconds,
                )
                start_gen = self._track_client(client, my_loop)
                with state.thread_lock:
                    if state.loop is my_loop:
                        state.starting_client = client
                        state.starting_config = desired_config

                async def _do_start(
                    c: LspClient = client,
                    gen: int = start_gen,
                    owner_loop: asyncio.AbstractEventLoop = my_loop,
                    owner_lock: asyncio.Lock = loop_lock,
                ) -> LspClient:
                    try:
                        await c.start()
                    except BaseException:
                        with suppress(Exception):
                            await self._close_client(c)
                        raise
                    finally:
                        with state.thread_lock:
                            if state.starting_client is c:
                                state.starting_client = None
                    with self._clients_lock:
                        stale_shutdown = self._shutdown_gen != gen
                    if stale_shutdown:
                        with suppress(Exception):
                            await self._close_client(c)
                        raise LspProcessExitedError(
                            f"{language} language server closed during startup."
                        )
                    async with owner_lock:
                        with state.thread_lock:
                            if state.loop is owner_loop:
                                state.client = c
                                state.active_command = resolved.command
                                state.active_python_path = resolved.python_path
                                state.active_tsdk_path = resolved.tsdk_path
                                state.active_allow_project_paths = allow_project_paths
                                state.last_used = time.monotonic()
                                self._schedule_idle_shutdown(state)
                    return c

                start_task = asyncio.create_task(
                    _do_start(), name=f"lsp-start-{language}"
                )
                # Prevent "Task exception was never retrieved" if a caller times out
                # while awaiting asyncio.shield(start_task).
                start_task.add_done_callback(
                    lambda t: t.exception() if not t.cancelled() else None
                )
                with state.thread_lock:
                    if state.loop is my_loop:
                        state.start_task = start_task

        return await asyncio.shield(start_task)

    async def _run_with_restart(
        self,
        language: LspLanguage,
        op: Callable[[LspClient], Awaitable[_T]],
    ) -> _T:
        state = self._servers[language]
        my_loop = asyncio.get_running_loop()
        for _attempt in range(self.max_restarts + 1):
            client: LspClient | None = None
            try:
                client = await self._ensure_client(language)
                result = await op(client)
                with state.thread_lock:
                    if state.loop is my_loop and state.client is client:
                        state.last_used = time.monotonic()
                        self._schedule_idle_shutdown(state)
                return result
            except LspProcessExitedError as exc:
                should_close = False
                with state.thread_lock:
                    should_count = client is None or state.client is client
                    if client is not None and state.client is client:
                        state.client = None
                        should_close = True
                    if should_count:
                        state.crashes += 1
                    disabled_now = state.crashes > self.max_restarts
                    if disabled_now:
                        state.disabled_after_crash = True
                if should_close and client is not None:
                    with suppress(Exception):
                        await self._close_client(client)
                if disabled_now:
                    raise LspUnavailableError(
                        f"The {language} language server crashed repeatedly and has been "
                        "disabled for this session. Use grep_search instead."
                    ) from exc
                logger.warning(
                    "LSP %s server crashed (%s); restarting once (attempt %d/%d).",
                    language,
                    exc,
                    state.crashes,
                    self.max_restarts,
                )
        raise LspUnavailableError(
            f"The {language} language server crashed repeatedly and has been "
            "disabled for this session. Use grep_search instead."
        )

    async def definition(
        self,
        language: LspLanguage,
        path: Path,
        line_zero: int,
        character_utf16: int,
        *,
        timeout: float | None = None,
    ) -> list[LspLocation]:
        eff_timeout = (
            self.config.request_timeout_seconds if timeout is None else timeout
        )
        return await self._run_with_restart(
            language,
            lambda c: c.definition(
                path, line_zero, character_utf16, timeout=eff_timeout
            ),
        )

    async def references(
        self,
        language: LspLanguage,
        path: Path,
        line_zero: int,
        character_utf16: int,
        *,
        include_declaration: bool = True,
        timeout: float | None = None,
    ) -> list[LspLocation]:
        eff_timeout = (
            self.config.request_timeout_seconds if timeout is None else timeout
        )
        return await self._run_with_restart(
            language,
            lambda c: c.references(
                path,
                line_zero,
                character_utf16,
                include_declaration=include_declaration,
                timeout=eff_timeout,
            ),
        )

    async def hover(
        self,
        language: LspLanguage,
        path: Path,
        line_zero: int,
        character_utf16: int,
        *,
        timeout: float | None = None,
    ) -> str:
        eff_timeout = (
            self.config.request_timeout_seconds if timeout is None else timeout
        )
        return await self._run_with_restart(
            language,
            lambda c: c.hover(path, line_zero, character_utf16, timeout=eff_timeout),
        )

    async def diagnostics(
        self,
        language: LspLanguage,
        path: Path,
        *,
        timeout: float | None = None,
        raise_on_timeout: bool = False,
    ) -> list[LspDiagnostic]:
        eff_timeout = (
            self.config.request_timeout_seconds if timeout is None else timeout
        )
        return await self._run_with_restart(
            language,
            lambda c: c.diagnostics(
                path, timeout=eff_timeout, raise_on_timeout=raise_on_timeout
            ),
        )

    async def diagnostics_with_status(
        self,
        language: LspLanguage,
        path: Path,
        *,
        timeout: float | None = None,
        raise_on_timeout: bool = False,
    ) -> tuple[list[LspDiagnostic], bool]:
        eff_timeout = (
            self.config.request_timeout_seconds if timeout is None else timeout
        )
        return await self._run_with_restart(
            language,
            lambda c: c.diagnostics_with_status(
                path, timeout=eff_timeout, raise_on_timeout=raise_on_timeout
            ),
        )

    async def shutdown(self) -> None:
        """Stop all running language servers owned by this manager (F123: includes all tracked clients)."""
        current_loop = asyncio.get_running_loop()
        for state in self._servers.values():
            same_loop_tasks: list[asyncio.Task[Any]] = []
            same_loop_clients: list[LspClient] = []
            other_loop_clients: list[LspClient] = []
            with state.thread_lock:
                is_same_loop = state.loop is None or state.loop is current_loop
                if is_same_loop:
                    if state.idle_task is not None:
                        same_loop_tasks.append(state.idle_task)
                    if state.start_task is not None:
                        same_loop_tasks.append(state.start_task)
                    same_loop_tasks.extend(state.warmup_tasks.values())
                    if state.starting_client is not None:
                        same_loop_clients.append(state.starting_client)
                    if state.client is not None:
                        same_loop_clients.append(state.client)
                else:
                    if state.starting_client is not None:
                        other_loop_clients.append(state.starting_client)
                    if state.client is not None:
                        other_loop_clients.append(state.client)
                state.idle_task = None
                state.start_task = None
                state.warmup_tasks.clear()
                state.starting_client = None
                state.client = None
                state.starting_config = None
                state.active_command = None
                state.active_python_path = None
                state.active_tsdk_path = None
                state.active_allow_project_paths = False
                state.loop = None
                state.lock = asyncio.Lock()

            for task in same_loop_tasks:
                if not task.done():
                    task.cancel()
                    with suppress(asyncio.CancelledError, Exception):
                        await task
            for c in same_loop_clients:
                with suppress(Exception):
                    await self._close_client(c)
            for c in other_loop_clients:
                self._force_kill_client(c)

        with self._clients_lock:
            self._shutdown_gen += 1
            remaining = list(self._tracked_clients.items())
            self._tracked_clients.clear()
        for c, c_loop in remaining:
            if c_loop is current_loop and not c_loop.is_closed():
                with suppress(Exception):
                    await c.close()
            else:
                with suppress(Exception):
                    c.force_kill_sync()

        with _REGISTRY_LOCK:
            _LIVE_MANAGERS.discard(self)

    def force_kill_sync(self) -> None:
        """Synchronous process cleanup for atexit / last-session close / abrupt exit."""
        to_kill: list[LspClient] = []
        for state in self._servers.values():
            with state.thread_lock:
                if state.idle_task is not None and not state.idle_task.done():
                    with suppress(Exception):
                        state.idle_task.cancel()
                state.idle_task = None
                if state.start_task is not None and not state.start_task.done():
                    with suppress(Exception):
                        state.start_task.cancel()
                state.start_task = None
                for wt in list(state.warmup_tasks.values()):
                    if not wt.done():
                        with suppress(Exception):
                            wt.cancel()
                state.warmup_tasks.clear()
                if state.starting_client is not None:
                    to_kill.append(state.starting_client)
                    state.starting_client = None
                if state.client is not None:
                    to_kill.append(state.client)
                    state.client = None
                state.starting_config = None
                state.active_command = None
                state.active_python_path = None
                state.active_tsdk_path = None
                state.active_allow_project_paths = False
                state.loop = None
                state.lock = asyncio.Lock()

        with self._clients_lock:
            self._shutdown_gen += 1
            for c in self._tracked_clients:
                if c not in to_kill:
                    to_kill.append(c)
            self._tracked_clients.clear()
        for c in to_kill:
            with suppress(Exception):
                c.force_kill_sync()


# ---------------------------------------------------------------------------
# Process-wide shared workspace pool & atexit cleanup
# ---------------------------------------------------------------------------

_REGISTRY_LOCK = threading.RLock()
_SHARED_MANAGERS: dict[tuple[Path, bool, Path | None], LspManager] = {}
_LIVE_MANAGERS: set[LspManager] = set()


def get_shared_lsp_manager(
    workspace_root: Path,
    *,
    is_docker_sandbox: bool = False,
    approvals_path: Path | None = None,
    search_path: str | None = None,
    config: LspConfig | None = None,
) -> LspManager:
    """Return the shared :class:`LspManager` for ``workspace_root``.

    Sessions running in the same workspace folder share one language server instance
    rather than spawning duplicate 200–500 MB server processes.
    """
    resolved_ws = workspace_root.resolve()
    resolved_app = (
        approvals_path.expanduser().resolve() if approvals_path is not None else None
    )
    key = (resolved_ws, is_docker_sandbox, resolved_app)
    with _REGISTRY_LOCK:
        existing = _SHARED_MANAGERS.get(key)
        if existing is not None:
            if config is not None:
                existing.config = config
            if search_path is not None:
                existing.search_path = search_path
            return existing
        mgr = LspManager(
            resolved_ws,
            config=config,
            approvals_path=resolved_app,
            search_path=search_path,
            is_docker_sandbox=is_docker_sandbox,
        )
        mgr._shared_key = key
        _SHARED_MANAGERS[key] = mgr
        return mgr


async def shutdown_all_lsp_managers() -> None:
    """Gracefully shut down every active :class:`LspManager` in this process."""
    with _REGISTRY_LOCK:
        managers = list(_LIVE_MANAGERS)
        _SHARED_MANAGERS.clear()
    for mgr in managers:
        with suppress(Exception):
            await mgr.shutdown()


def _atexit_cleanup() -> None:
    with _REGISTRY_LOCK:
        managers = list(_LIVE_MANAGERS)
        _LIVE_MANAGERS.clear()
        _SHARED_MANAGERS.clear()
    for mgr in managers:
        with suppress(Exception):
            mgr.force_kill_sync()


atexit.register(_atexit_cleanup)
