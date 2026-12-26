"""Workspace discovery, validation helpers, and native macOS folder picker (M46 PR 1)."""

from __future__ import annotations

import asyncio
import atexit
import sys
import threading
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Any

from maverick_harness.store.sessions import StoredSession
from maverick_harness.tools.files import validate_workspace_root

_MACOS_PICK_FOLDER_JXA = r"""
ObjC.import("AppKit");
ObjC.import("Foundation");

function run(argv) {
  const app = $.NSApplication.sharedApplication;
  app.setActivationPolicy($.NSApplicationActivationPolicyAccessory);
  app.activateIgnoringOtherApps(true);

  const panel = $.NSOpenPanel.openPanel;
  panel.setCanChooseDirectories(true);
  panel.setCanChooseFiles(false);
  panel.setAllowsMultipleSelection(false);
  panel.setCanCreateDirectories(true);
  panel.setPrompt($("Choose"));
  panel.setMessage($("Choose a project folder for Mel"));

  const defaultDir = argv && argv.length > 0 ? String(argv[0]) : "";
  if (defaultDir) {
    panel.setDirectoryURL($.NSURL.fileURLWithPath($(defaultDir)));
  }

  panel.orderFrontRegardless;
  const result = panel.runModal;
  let out = "";
  if (Number(result) === Number($.NSModalResponseOK)) {
    const url = panel.URL;
    if (url && !url.isNil()) {
      out = ObjC.unwrap(url.path);
    }
  }
  $.NSFileHandle.fileHandleWithStandardOutput.writeData(
    $(out + "\n").dataUsingEncoding($.NSUTF8StringEncoding)
  );
}
"""

_PICKER_LOCK = threading.Lock()
_ACTIVE_PICKER_PROCS: set[asyncio.subprocess.Process] = set()
_ACTIVE_PICKER_CANCELS: set[Callable[[], None]] = set()


@contextmanager
def register_picker_cancel(cancel_cb: Callable[[], None]) -> Iterator[None]:
    """Register a thread-safe cancel callback invoked when the server exits (F136)."""
    with _PICKER_LOCK:
        _ACTIVE_PICKER_CANCELS.add(cancel_cb)
    try:
        yield
    finally:
        with _PICKER_LOCK:
            _ACTIVE_PICKER_CANCELS.discard(cancel_cb)


def terminate_active_folder_pickers() -> None:
    """Terminate any open macOS folder picker subprocesses and cancel pending waiters (F136).

    Safe to call from signal handlers, background parent-watch threads, ASGI lifespan
    shutdown, and ``atexit``.
    """
    with _PICKER_LOCK:
        procs = list(_ACTIVE_PICKER_PROCS)
        cancels = list(_ACTIVE_PICKER_CANCELS)
    for proc in procs:
        if proc.returncode is None:
            with suppress(ProcessLookupError, OSError):
                proc.terminate()
    for cb in cancels:
        with suppress(Exception):
            cb()


atexit.register(terminate_active_folder_pickers)


def is_git_project(path: Path) -> bool:
    """Return True if ``path`` is inside a Git working tree (without spawning git)."""
    try:
        cur = path.expanduser().resolve()
    except OSError:
        return False
    if not cur.is_dir():
        return False
    for candidate in (cur, *cur.parents):
        if (candidate / ".git").exists():
            return True
    return False


def workspace_entry_dict(
    path: Path,
    *,
    is_current: bool = False,
    session_count: int = 0,
    last_used: str = "",
) -> dict[str, Any]:
    """Serialize a validated workspace folder entry for the Web UI."""
    resolved = path.expanduser().resolve()
    return {
        "path": str(resolved),
        "name": resolved.name or str(resolved),
        "is_git_repo": is_git_project(resolved),
        "is_current": is_current,
        "session_count": session_count,
        "last_used": last_used,
    }


def _try_validate_dir(raw: str | Path | None) -> Path | None:
    if raw is None or not str(raw).strip():
        return None
    try:
        return validate_workspace_root(raw)
    except (ValueError, OSError):
        return None


def collect_recent_workspaces(
    *,
    server_workspace_root: Path,
    stored_sessions: Sequence[StoredSession],
    live_sessions: Mapping[str, Any],
    limit: int = 15,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    """Return ``(current_entry, recent_entries)`` deduplicated by resolved project path.

    Worktree sessions record their original repository root (``worktree_repo_root``)
    so recent folders never show ephemeral ``~/.maverick/worktrees/...`` paths.
    """
    current_valid = _try_validate_dir(server_workspace_root)
    counts: dict[Path, int] = {}
    last_used: dict[Path, str] = {}
    seen_sids: set[str] = set()

    def _record(raw_project: str | Path | None, ts: str) -> None:
        valid = _try_validate_dir(raw_project)
        if valid is None:
            return
        counts[valid] = counts.get(valid, 0) + 1
        prev = last_used.get(valid, "")
        if ts and ts > prev:
            last_used[valid] = ts

    for stored in stored_sessions:
        seen_sids.add(stored.session_id)
        project_raw = (
            stored.worktree_repo_root
            if stored.worktree_repo_root
            else stored.workspace_root
        )
        _record(project_raw, stored.updated_at or stored.created_at)

    for sid, live in live_sessions.items():
        if sid in seen_sids:
            continue
        project_raw = (
            live.worktree_repo_root
            if getattr(live, "worktree_repo_root", None)
            else getattr(live, "workspace_root", None)
        )
        _record(project_raw, getattr(live, "created_at", ""))

    current_entry = (
        workspace_entry_dict(
            current_valid,
            is_current=True,
            session_count=counts.get(current_valid, 0),
            last_used=last_used.get(current_valid, ""),
        )
        if current_valid is not None
        else None
    )

    other_paths = [p for p in counts if p != current_valid]
    other_paths.sort(key=lambda p: (last_used.get(p, ""), str(p)), reverse=True)
    recent_entries = [
        workspace_entry_dict(
            p,
            is_current=False,
            session_count=counts[p],
            last_used=last_used.get(p, ""),
        )
        for p in other_paths[: max(1, limit)]
    ]
    return current_entry, recent_entries


async def pick_macos_folder(initial_dir: Path | None = None) -> str | None:
    """Open the native macOS folder chooser in front of the browser (with New Folder support).

    Returns the chosen POSIX directory path, or ``None`` if the user clicked Cancel
    or the server shut down while the dialog was open.
    """
    if sys.platform != "darwin":
        raise RuntimeError("Native folder picker is only supported on macOS.")
    args = ["osascript", "-l", "JavaScript", "-e", _MACOS_PICK_FOLDER_JXA]
    if initial_dir is not None:
        with suppress(OSError):
            resolved = initial_dir.expanduser().resolve()
            if resolved.is_dir():
                args.append(str(resolved))
    proc = await asyncio.create_subprocess_exec(
        *args,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    with _PICKER_LOCK:
        _ACTIVE_PICKER_PROCS.add(proc)
    try:
        stdout_b, stderr_b = await proc.communicate()
    except asyncio.CancelledError:
        if proc.returncode is None:
            with suppress(ProcessLookupError, OSError):
                proc.terminate()
            try:
                await asyncio.wait_for(proc.wait(), timeout=1.0)
            except TimeoutError:
                with suppress(ProcessLookupError, OSError):
                    proc.kill()
                with suppress(Exception):
                    await asyncio.wait_for(proc.wait(), timeout=0.5)
        return None
    finally:
        with _PICKER_LOCK:
            _ACTIVE_PICKER_PROCS.discard(proc)
    if proc.returncode is not None and proc.returncode < 0:
        # Terminated cleanly by server shutdown (F136).
        return None
    if proc.returncode != 0:
        err = stderr_b.decode("utf-8", errors="replace").strip()
        raise RuntimeError(
            err or f"Folder picker exited with status {proc.returncode}."
        )
    chosen = stdout_b.decode("utf-8", errors="replace").strip()
    return chosen or None
