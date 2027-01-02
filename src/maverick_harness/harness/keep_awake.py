"""macOS idle-sleep prevention while Mel is actively working (M46 PR 3A / F131).

Holds a ``caffeinate -i -w <pid>`` child process on macOS while any chat turn,
delegated helper, verify command, eval suite, or swarm run is actively working.
Releases the assertion whenever everything has finished, is waiting for human
input (approval, question, or plan approval), or when Mel exits or crashes
(``-w <pid>`` causes ``caffeinate`` to exit automatically if Mel dies).

On non-macOS platforms (such as Linux), all operations are harmless no-ops.
Controlled by ``keep_awake`` in ``~/.maverick/config.toml`` (default ``true``).
"""

from __future__ import annotations

import atexit
import logging
import os
import shutil
import subprocess
import sys
import threading
import tomllib
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# Active keep-awake lease for the current async task / thread (if any).
ACTIVE_KEEP_AWAKE_LEASE: ContextVar[str | None] = ContextVar(
    "maverick_active_keep_awake_lease", default=None
)


def default_user_config_path() -> Path:
    return Path.home() / ".maverick" / "config.toml"


def load_keep_awake_setting(
    *,
    user_config_path: Path | None = None,
) -> tuple[bool, list[str]]:
    """Read ``keep_awake`` from ``~/.maverick/config.toml`` (default ``True``)."""
    warnings: list[str] = []
    path = (
        user_config_path if user_config_path is not None else default_user_config_path()
    )
    if not path.is_file():
        return True, warnings
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        warnings.append(f"Ignoring invalid config file '{path}': {exc}")
        return True, warnings
    if not isinstance(data, dict):
        return True, warnings

    raw: Any = data.get("keep_awake")
    if raw is None:
        for section in ("general", "system", "mac"):
            sub = data.get(section)
            if isinstance(sub, dict) and "keep_awake" in sub:
                raw = sub["keep_awake"]
                break
    if raw is None:
        return True, warnings
    if isinstance(raw, bool):
        return raw, warnings
    warnings.append(
        f"Ignoring non-boolean keep_awake in '{path}' (got {raw!r}); defaulting to true."
    )
    return True, warnings


class KeepAwakeManager:
    """Process-wide, lease-based macOS ``caffeinate -i -w <pid>`` manager."""

    def __init__(
        self,
        *,
        platform_provider: Callable[[], str] | None = None,
        caffeinate_finder: Callable[[], str | None] | None = None,
        config_path_provider: Callable[[], Path] | None = None,
        enabled_override: bool | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self._platform_provider = platform_provider or (lambda: sys.platform)
        self._caffeinate_finder = caffeinate_finder or (
            lambda: shutil.which("caffeinate")
        )
        self._config_path_provider = config_path_provider or default_user_config_path
        self._enabled_override = enabled_override
        self._active_leases: set[str] = set()
        self._paused_leases: dict[str, int] = {}
        self._lease_seq = 0
        self._proc: subprocess.Popen[bytes] | None = None

    def set_enabled_override(self, enabled: bool | None) -> None:
        """Override config setting (primarily for tests); updates running assertion immediately."""
        with self._lock:
            self._enabled_override = enabled
            self._sync_locked()

    def is_enabled(self) -> bool:
        if self._enabled_override is not None:
            return self._enabled_override
        enabled, _warns = load_keep_awake_setting(
            user_config_path=self._config_path_provider()
        )
        return enabled

    @property
    def is_supported_platform(self) -> bool:
        return self._platform_provider() == "darwin"

    @property
    def active_lease_count(self) -> int:
        with self._lock:
            return len(self._active_leases)

    @property
    def paused_lease_count(self) -> int:
        with self._lock:
            return len(self._paused_leases)

    @property
    def caffeinate_pid(self) -> int | None:
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                return self._proc.pid
            return None

    @property
    def is_holding_assertion(self) -> bool:
        return self.caffeinate_pid is not None

    def _start_caffeinate_locked(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        if not self.is_supported_platform:
            return
        if not self.is_enabled():
            return
        binary = self._caffeinate_finder()
        if not binary:
            return
        try:
            self._proc = subprocess.Popen(
                [binary, "-i", "-w", str(os.getpid())],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                close_fds=True,
            )
        except OSError as exc:
            logger.debug("Failed to start caffeinate: %s", exc)
            self._proc = None

    def _stop_caffeinate_locked(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        if proc.poll() is None:
            with suppress(OSError):
                proc.terminate()
            try:
                proc.wait(timeout=1.5)
            except subprocess.TimeoutExpired:
                with suppress(OSError):
                    proc.kill()
                with suppress(OSError, subprocess.TimeoutExpired):
                    proc.wait(timeout=1.0)

    def _sync_locked(self) -> None:
        if self._active_leases and self.is_supported_platform and self.is_enabled():
            self._start_caffeinate_locked()
        else:
            self._stop_caffeinate_locked()

    def acquire(self, label: str = "task") -> str:
        """Acquire an active keep-awake lease and start ``caffeinate`` if needed."""
        with self._lock:
            self._lease_seq += 1
            lease_id = f"{label}:{self._lease_seq}"
            self._active_leases.add(lease_id)
            self._sync_locked()
            return lease_id

    def pause(self, lease_id: str) -> None:
        """Pause an active lease (e.g. while awaiting user approval or input)."""
        with self._lock:
            if lease_id in self._paused_leases:
                self._paused_leases[lease_id] += 1
                return
            if lease_id in self._active_leases:
                self._active_leases.remove(lease_id)
                self._paused_leases[lease_id] = 1
                self._sync_locked()

    def resume(self, lease_id: str) -> None:
        """Resume a paused lease (when the user answers an approval or question)."""
        with self._lock:
            depth = self._paused_leases.get(lease_id, 0)
            if depth <= 0:
                return
            if depth > 1:
                self._paused_leases[lease_id] = depth - 1
                return
            del self._paused_leases[lease_id]
            self._active_leases.add(lease_id)
            self._sync_locked()

    def release(self, lease_id: str) -> None:
        """Release a lease and stop ``caffeinate`` if no other active leases remain."""
        with self._lock:
            self._active_leases.discard(lease_id)
            self._paused_leases.pop(lease_id, None)
            self._sync_locked()

    def release_all(self) -> None:
        """Release all leases and stop ``caffeinate`` (called on interpreter exit)."""
        with self._lock:
            self._active_leases.clear()
            self._paused_leases.clear()
            self._stop_caffeinate_locked()

    @contextmanager
    def hold(self, label: str = "task", *, reuse_parent: bool = False) -> Iterator[str]:
        """Context manager that holds an active lease and binds ``ACTIVE_KEEP_AWAKE_LEASE``."""
        existing = ACTIVE_KEEP_AWAKE_LEASE.get()
        if reuse_parent and existing is not None:
            yield existing
            return
        lease_id = self.acquire(label)
        token = ACTIVE_KEEP_AWAKE_LEASE.set(lease_id)
        try:
            yield lease_id
        finally:
            self.release(lease_id)
            with suppress(ValueError):
                ACTIVE_KEEP_AWAKE_LEASE.reset(token)

    @contextmanager
    def pause_active(self) -> Iterator[None]:
        """Pause the current task's keep-awake lease while waiting for user input."""
        lease_id = ACTIVE_KEEP_AWAKE_LEASE.get()
        if lease_id is None:
            yield
            return
        self.pause(lease_id)
        try:
            yield
        finally:
            self.resume(lease_id)


_DEFAULT_MANAGER = KeepAwakeManager()
atexit.register(_DEFAULT_MANAGER.release_all)


def get_keep_awake_manager() -> KeepAwakeManager:
    """Return the process-wide :class:`KeepAwakeManager` singleton."""
    return _DEFAULT_MANAGER
