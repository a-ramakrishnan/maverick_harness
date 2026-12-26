"""Server lifecycle helpers for extension-managed ``mel --serve`` processes (M38).

Provides:
- Atomic loopback socket binding supporting ``--port 0`` (ephemeral port).
- Single-line JSON readiness reporting on stdout (never containing the API token).
- Parent-PID death monitoring so an extension-owned server exits cleanly if the
  host editor crashes or closes.
- Stderr-only uvicorn logging config so stdout remains reserved for the ready line.
"""

from __future__ import annotations

import copy
import errno
import json
import os
import socket
import sys
import threading
from collections.abc import Callable
from contextlib import suppress
from typing import Any

import uvicorn
from uvicorn.config import LOGGING_CONFIG as UVICORN_LOGGING_CONFIG

from maverick_harness.server.workspaces import terminate_active_folder_pickers


def bind_listen_socket(host: str, port: int) -> tuple[socket.socket, int]:
    """Bind a TCP socket on ``(host, port)`` and return ``(sock, actual_port)``.

    Supports ``port == 0`` to ask the OS for an ephemeral free port without a
    TOCTOU race between port probing and server startup.
    """
    if port < 0 or port > 65535:
        raise ValueError(f"Invalid port: {port} (expected 0..65535).")
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    sock = socket.socket(family, socket.SOCK_STREAM)
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((host, port))
        sock.set_inheritable(True)
        actual_port = int(sock.getsockname()[1])
        return sock, actual_port
    except OSError as e:
        sock.close()
        if port == 0:
            raise RuntimeError(
                f"Failed to bind an ephemeral port on {host}: {e}"
            ) from e
        raise RuntimeError(
            f"Port {port} is already in use on {host}. "
            f"Stop the other process or pass --port {port + 1}."
        ) from e


def format_ready_payload(
    *,
    host: str,
    port: int,
    pid: int,
    version: str,
    api_version: int,
) -> dict[str, Any]:
    """Build the JSON readiness payload emitted to stdout (never includes any token)."""
    return {
        "event": "ready",
        "host": host,
        "port": int(port),
        "pid": int(pid),
        "version": str(version),
        "api_version": int(api_version),
    }


def emit_ready_json(
    *,
    host: str,
    port: int,
    pid: int,
    version: str,
    api_version: int,
    stream: Any = None,
) -> dict[str, Any]:
    """Write a single JSON ready line and flush ``stream`` (defaults to ``sys.stdout``)."""
    payload = format_ready_payload(
        host=host,
        port=port,
        pid=pid,
        version=version,
        api_version=api_version,
    )
    out = stream if stream is not None else sys.stdout
    out.write(json.dumps(payload, separators=(",", ":")) + "\n")
    out.flush()
    return payload


def is_process_alive(pid: int) -> bool:
    """Return True if a process with ``pid`` currently exists."""
    if pid <= 0:
        return False
    if os.name == "posix":
        try:
            os.kill(pid, 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            # Process exists but belongs to another user.
            return True
        except OSError as e:
            return e.errno != errno.ESRCH
    # Windows fallback (best-effort)
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def watch_parent_pid(
    parent_pid: int,
    on_parent_dead: Callable[[], None],
    *,
    poll_interval: float = 0.5,
) -> tuple[threading.Event, threading.Thread]:
    """Start a daemon thread that invokes ``on_parent_dead`` once ``parent_pid`` exits."""
    if parent_pid <= 0:
        raise ValueError(f"parent_pid must be positive, got {parent_pid}.")
    stop_event = threading.Event()
    initial_ppid = os.getppid() if os.name == "posix" else None
    interval = max(0.05, float(poll_interval))

    def _loop() -> None:
        while not stop_event.is_set():
            reparented = (
                os.name == "posix"
                and initial_ppid is not None
                and initial_ppid == parent_pid
                and os.getppid() != parent_pid
            )
            if reparented or not is_process_alive(parent_pid):
                on_parent_dead()
                return
            stop_event.wait(interval)

    thread = threading.Thread(
        target=_loop,
        name=f"mel-parent-watch-{parent_pid}",
        daemon=True,
    )
    thread.start()
    return stop_event, thread


def stderr_uvicorn_log_config() -> dict[str, Any]:
    """Return a copy of uvicorn's default logging config routed strictly to stderr."""
    cfg = copy.deepcopy(UVICORN_LOGGING_CONFIG)
    handlers = cfg.get("handlers")
    if isinstance(handlers, dict):
        for handler in handlers.values():
            if isinstance(handler, dict) and "stream" in handler:
                handler["stream"] = "ext://sys.stderr"
    return cfg


class ReadyNotifyingServer(uvicorn.Server):
    """Uvicorn Server subclass that invokes ``on_ready(port)`` right after binding."""

    def __init__(
        self,
        config: uvicorn.Config,
        *,
        on_ready: Callable[[int], None] | None = None,
        on_exit: Callable[[], None] | None = None,
    ) -> None:
        super().__init__(config)
        self._on_ready = on_ready
        self._on_exit = on_exit

    def handle_exit(self, sig: int, frame: Any) -> None:
        # F136 / F139: close any open native folder picker and cancel active tasks
        # immediately so uvicorn shuts down cleanly without tracebacks or a 5s hang.
        terminate_active_folder_pickers()
        if self._on_exit is not None:
            with suppress(Exception):
                self._on_exit()
        super().handle_exit(sig, frame)

    async def startup(self, sockets: list[socket.socket] | None = None) -> None:
        await super().startup(sockets=sockets)
        if self._on_ready is None or self.should_exit:
            return
        actual_port = int(self.config.port)
        if sockets:
            try:
                actual_port = int(sockets[0].getsockname()[1])
            except OSError:
                pass
        elif self.servers:
            for srv in self.servers:
                srv_sockets = getattr(srv, "sockets", None) or ()
                if srv_sockets:
                    try:
                        actual_port = int(srv_sockets[0].getsockname()[1])
                        break
                    except OSError:
                        pass
        self._on_ready(actual_port)
