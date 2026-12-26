"""Async JSON-RPC 2.0 LSP stdio client with parallel lookups, cancellation, and file sync (M40 Phase 1)."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import signal
import sys
import time
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from maverick_harness.lsp.config import (
    LspLanguage,
    extensions_for_language,
    language_id_for_path,
)
from maverick_harness.lsp.protocol import (
    LspDiagnostic,
    LspLocation,
    encode_message,
    format_hover_contents,
    parse_diagnostics,
    parse_locations,
    path_to_uri,
    read_message,
    uri_to_path,
)
from maverick_harness.lsp.trust import build_lsp_env
from maverick_harness.tools.files import IGNORED_DIRS, _is_secret_path

logger = logging.getLogger(__name__)

_READER_LIMIT_BYTES = 8 * 1024 * 1024  # 8 MiB buffer for large references payloads
_MAX_WATCH_SCAN_FILES = 5_000


class LspError(RuntimeError):
    """Base error for LSP client failures."""


class LspTimeoutError(LspError):
    """Raised when an LSP request exceeds its configured timeout."""


class LspProcessExitedError(LspError):
    """Raised when the underlying language server process exits unexpectedly."""


class LspResponseError(LspError):
    """Raised when the language server returns a JSON-RPC error response."""

    def __init__(self, code: int, message: str) -> None:
        super().__init__(f"LSP error {code}: {message}")
        self.code = code
        self.rpc_message = message


@dataclass
class _OpenDocState:
    version: int
    mtime_ns: int
    size: int
    sha256: str


class LspClient:
    """One running language server subprocess speaking LSP JSON-RPC 2.0 over stdio."""

    def __init__(
        self,
        *,
        language: LspLanguage,
        command: tuple[str, ...],
        workspace_root: Path,
        python_path: Path | None = None,
        tsdk_path: Path | None = None,
        allow_project_paths: bool = False,
        env: dict[str, str] | None = None,
        startup_timeout: float = 15.0,
    ) -> None:
        self.language: LspLanguage = language
        self.command: tuple[str, ...] = tuple(command)
        self.workspace_root: Path = workspace_root.resolve()
        self.python_path: Path | None = python_path
        self.tsdk_path: Path | None = tsdk_path
        self.allow_project_paths: bool = allow_project_paths
        self._env: dict[str, str] = build_lsp_env(
            env,
            workspace_root=self.workspace_root,
            allow_project_paths=allow_project_paths,
        )
        self._startup_timeout: float = startup_timeout

        self._proc: asyncio.subprocess.Process | None = None
        self._reader_task: asyncio.Task[None] | None = None
        self._stderr_task: asyncio.Task[None] | None = None
        self._write_lock = asyncio.Lock()
        self._sync_lock = asyncio.Lock()
        self._ready_lock = asyncio.Lock()
        self._next_id: int = 0
        self._pending: dict[int, asyncio.Future[Any]] = {}
        self._server_capabilities: dict[str, Any] = {}
        self._closed: bool = False
        self._initialized: bool = False
        self._workspace_ready: bool = False
        self._pull_diagnostics_supported: bool | None = None

        # Server work-done progress tracking (F107)
        self._active_progress: set[str] = set()
        self._progress_idle_event = asyncio.Event()
        self._progress_idle_event.set()
        self._server_loaded_event = asyncio.Event()

        # Open document & workspace change tracking
        self._extensions: frozenset[str] = extensions_for_language(language)
        self._open_docs: dict[Path, _OpenDocState] = {}
        self._known_files: dict[Path, tuple[int, int]] = {}
        self._has_initial_scan: bool = False

        # Push diagnostics tracking per resolved file path
        self._workspace_rev: int = 0
        self._diagnostics: dict[Path, list[LspDiagnostic]] = {}
        self._diag_confirmed: dict[Path, bool] = {}
        self._diag_workspace_rev: dict[Path, int] = {}
        self._diag_pushes_since_sync: dict[Path, int] = {}
        self._diag_seq: dict[Path, int] = {}
        self._diag_waiters: dict[Path, list[asyncio.Event]] = {}

    @property
    def is_alive(self) -> bool:
        return (
            not self._closed
            and self._initialized
            and self._proc is not None
            and self._proc.returncode is None
        )

    @property
    def pid(self) -> int | None:
        return self._proc.pid if self._proc is not None else None

    @property
    def server_capabilities(self) -> dict[str, Any]:
        return dict(self._server_capabilities)

    async def start(self) -> None:
        """Spawn the language server subprocess and complete the LSP initialize handshake."""
        if self.is_alive:
            return
        self._closed = False
        self._initialized = False
        try:
            kwargs: dict[str, Any] = {
                "stdin": asyncio.subprocess.PIPE,
                "stdout": asyncio.subprocess.PIPE,
                "stderr": asyncio.subprocess.PIPE,
                "cwd": str(self.workspace_root),
                "env": self._env,
                "limit": _READER_LIMIT_BYTES,
            }
            if sys.platform != "win32":
                kwargs["start_new_session"] = True
            self._proc = await asyncio.create_subprocess_exec(*self.command, **kwargs)
        except OSError as exc:
            raise LspProcessExitedError(
                f"Failed to launch {self.language} language server ({self.command[0]}): {exc}"
            ) from exc

        self._reader_task = asyncio.create_task(
            self._read_loop(), name=f"lsp-reader-{self.language}"
        )
        self._stderr_task = asyncio.create_task(
            self._drain_stderr(), name=f"lsp-stderr-{self.language}"
        )

        init_options: dict[str, Any] = {}
        if self.language == "typescript" and self.tsdk_path is not None:
            init_options["tsserver"] = {"path": str(self.tsdk_path / "tsserver.js")}

        root_uri = path_to_uri(self.workspace_root)
        init_params: dict[str, Any] = {
            "processId": os.getpid(),
            "clientInfo": {"name": "mel-harness"},
            "rootUri": root_uri,
            "rootPath": str(self.workspace_root),
            "workspaceFolders": [
                {"uri": root_uri, "name": self.workspace_root.name or "workspace"}
            ],
            "initializationOptions": init_options,
            "capabilities": {
                "window": {
                    "workDoneProgress": True,
                },
                "workspace": {
                    "configuration": True,
                    "workspaceFolders": True,
                    "didChangeConfiguration": {"dynamicRegistration": False},
                    "didChangeWatchedFiles": {"dynamicRegistration": True},
                },
                "textDocument": {
                    "synchronization": {
                        "dynamicRegistration": False,
                        "willSave": False,
                        "willSaveWaitUntil": False,
                        "didSave": True,
                    },
                    "definition": {"dynamicRegistration": False, "linkSupport": True},
                    "references": {"dynamicRegistration": False},
                    "hover": {
                        "dynamicRegistration": False,
                        "contentFormat": ["markdown", "plaintext"],
                    },
                    "publishDiagnostics": {"relatedInformation": True},
                    "diagnostic": {"dynamicRegistration": False},
                },
            },
        }
        try:
            res = await self.request(
                "initialize", init_params, timeout=self._startup_timeout
            )
        except LspTimeoutError as exc:
            await self.close()
            raise LspProcessExitedError(
                f"{self.language} language server timed out during startup "
                f"({self._startup_timeout:.1f}s)."
            ) from exc
        except BaseException:
            await self.close()
            raise

        if isinstance(res, dict) and isinstance(res.get("capabilities"), dict):
            self._server_capabilities = dict(res["capabilities"])
        await self.notify("initialized", {})

        if self.language == "python" and self.python_path is not None:
            await self.notify(
                "workspace/didChangeConfiguration",
                {"settings": {"python": {"pythonPath": str(self.python_path)}}},
            )

        self._initialized = True
        self._known_files = self._scan_workspace_files()
        self._has_initial_scan = True

    async def _send_raw(self, payload: dict[str, Any]) -> None:
        proc = self._proc
        if proc is None or proc.stdin is None or proc.returncode is not None:
            raise LspProcessExitedError(
                f"{self.language} language server is not running."
            )
        data = encode_message(payload)
        async with self._write_lock:
            if proc.stdin.is_closing() or proc.returncode is not None:
                raise LspProcessExitedError(
                    f"{self.language} language server stdin closed."
                )
            proc.stdin.write(data)
            try:
                await proc.stdin.drain()
            except (BrokenPipeError, ConnectionResetError, OSError) as exc:
                raise LspProcessExitedError(
                    f"{self.language} language server pipe closed: {exc}"
                ) from exc

    async def notify(self, method: str, params: Any = None) -> None:
        """Send a JSON-RPC notification (no response expected)."""
        payload: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            payload["params"] = params
        await self._send_raw(payload)

    async def request(
        self,
        method: str,
        params: Any = None,
        *,
        timeout: float = 10.0,
    ) -> Any:
        """Send a JSON-RPC request and await its response with timeout and cancellation."""
        self._next_id += 1
        req_id = self._next_id
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[Any] = loop.create_future()
        self._pending[req_id] = fut

        payload: dict[str, Any] = {"jsonrpc": "2.0", "id": req_id, "method": method}
        if params is not None:
            payload["params"] = params

        try:
            await self._send_raw(payload)
        except BaseException:
            self._pending.pop(req_id, None)
            raise

        try:
            return await asyncio.wait_for(fut, timeout=timeout)
        except TimeoutError as exc:
            self._pending.pop(req_id, None)
            with suppress(Exception):
                await self.notify("$/cancelRequest", {"id": req_id})
            raise LspTimeoutError(
                f"{self.language} language server timed out after {timeout:.1f}s on {method}."
            ) from exc
        except asyncio.CancelledError:
            self._pending.pop(req_id, None)
            with suppress(Exception):
                await self.notify("$/cancelRequest", {"id": req_id})
            raise

    async def _read_loop(self) -> None:
        proc = self._proc
        if proc is None or proc.stdout is None:
            return
        try:
            while True:
                msg = await read_message(proc.stdout)
                if msg is None:
                    break
                await self._dispatch_incoming(msg)
        except asyncio.CancelledError:
            return
        except Exception as exc:  # noqa: BLE001
            logger.debug("LSP reader (%s) stopped: %s", self.language, exc)
        finally:
            if not self._closed:
                self._fail_all_pending(
                    LspProcessExitedError(
                        f"{self.language} language server exited unexpectedly."
                    )
                )

    async def _drain_stderr(self) -> None:
        proc = self._proc
        if proc is None or proc.stderr is None:
            return
        try:
            while True:
                line = await proc.stderr.readline()
                if not line:
                    break
                logger.debug(
                    "LSP[%s] stderr: %s",
                    self.language,
                    line.decode("utf-8", errors="replace").rstrip(),
                )
        except asyncio.CancelledError:
            return
        except Exception:  # noqa: BLE001
            return

    def _fail_all_pending(self, exc: BaseException) -> None:
        pending = list(self._pending.values())
        self._pending.clear()
        for fut in pending:
            if not fut.done():
                fut.set_exception(exc)

    async def _dispatch_incoming(self, msg: dict[str, Any]) -> None:
        has_id = "id" in msg
        has_method = "method" in msg

        # Response to one of our requests
        if has_id and not has_method:
            raw_id = msg.get("id")
            if isinstance(raw_id, int):
                fut = self._pending.pop(raw_id, None)
                if fut is not None and not fut.done():
                    err = msg.get("error")
                    if isinstance(err, dict):
                        fut.set_exception(
                            LspResponseError(
                                int(err.get("code", -1)),
                                str(err.get("message") or "Unknown LSP error"),
                            )
                        )
                    else:
                        fut.set_result(msg.get("result"))
            return

        method = str(msg.get("method") or "")
        params = msg.get("params")

        # Server-to-client request -> must send a response
        if has_id and has_method:
            req_id = msg.get("id")
            result: Any = None
            if method == "workspace/configuration":
                result = self._handle_workspace_configuration(params)
            with suppress(Exception):
                await self._send_raw({"jsonrpc": "2.0", "id": req_id, "result": result})
            return

        # Server notification
        if method == "$/progress" and isinstance(params, dict):
            token = str(params.get("token") or "")
            value = params.get("value")
            if isinstance(value, dict):
                kind = value.get("kind")
                if kind == "begin":
                    self._active_progress.add(token)
                    self._progress_idle_event.clear()
                elif kind == "end":
                    self._active_progress.discard(token)
                    if not self._active_progress:
                        self._progress_idle_event.set()
            return

        if method == "window/logMessage" and isinstance(params, dict):
            log_msg = str(params.get("message") or "")
            if "source file" in log_msg.lower():
                self._server_loaded_event.set()
            return

        if method == "textDocument/publishDiagnostics" and isinstance(params, dict):
            uri = str(params.get("uri") or "")
            path = uri_to_path(uri)
            if path is not None:
                diags = parse_diagnostics(uri, params.get("diagnostics"))
                self._diagnostics[path] = diags
                self._diag_workspace_rev[path] = self._workspace_rev
                pushes = self._diag_pushes_since_sync.get(path, 0) + 1
                self._diag_pushes_since_sync[path] = pushes
                if diags or pushes >= 2:
                    self._diag_confirmed[path] = True
                self._diag_seq[path] = self._diag_seq.get(path, 0) + 1
                for ev in list(self._diag_waiters.get(path, ())):
                    ev.set()

    def _handle_workspace_configuration(self, params: Any) -> list[Any]:
        items = params.get("items") if isinstance(params, dict) else None
        if not isinstance(items, list):
            return []
        out: list[Any] = []
        for item in items:
            section = str(item.get("section") or "") if isinstance(item, dict) else ""
            if self.language == "python" and self.python_path is not None:
                if section == "python":
                    out.append({"pythonPath": str(self.python_path)})
                elif section == "":
                    out.append({"python": {"pythonPath": str(self.python_path)}})
                else:
                    out.append({})
            else:
                out.append({})
        return out

    # ------------------------------------------------------------------
    # Workspace & document sync (catches edits + shell command changes)
    # ------------------------------------------------------------------

    def _scan_workspace_files(self) -> dict[Path, tuple[int, int]]:
        found: dict[Path, tuple[int, int]] = {}
        root = self.workspace_root
        count = 0
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [
                d for d in dirnames if d not in IGNORED_DIRS and not d.startswith(".")
            ]
            for fname in filenames:
                ext = Path(fname).suffix.lower()
                if ext not in self._extensions:
                    continue
                p = Path(dirpath) / fname
                if _is_secret_path(p):
                    continue
                try:
                    st = p.stat()
                except OSError:
                    continue
                found[p.resolve()] = (st.st_mtime_ns, st.st_size)
                count += 1
                if count >= _MAX_WATCH_SCAN_FILES:
                    return found
        return found

    async def sync_workspace_files(self) -> list[Path]:
        """Detect files created, changed, or deleted on disk (e.g. by run_bash) and notify server."""
        async with self._sync_lock:
            return await self._sync_workspace_files_locked()

    async def _sync_workspace_files_locked(self) -> list[Path]:
        current = self._scan_workspace_files()
        watched_changes: list[dict[str, Any]] = []
        changed_paths: list[Path] = []

        created_paths: list[Path] = []
        if self._has_initial_scan:
            for p, sig in current.items():
                old = self._known_files.get(p)
                if old is None:
                    watched_changes.append({"uri": path_to_uri(p), "type": 1})
                    changed_paths.append(p)
                    created_paths.append(p)
                elif old != sig:
                    watched_changes.append({"uri": path_to_uri(p), "type": 2})
                    changed_paths.append(p)
            for p in list(self._known_files):
                if p not in current:
                    watched_changes.append({"uri": path_to_uri(p), "type": 3})
                    changed_paths.append(p)

        self._known_files = current
        self._has_initial_scan = True

        # Open newly created files directly (up to 10) so servers without dynamic
        # file-watcher registration (such as Pyright) immediately index them.
        for new_path in created_paths[:10]:
            if new_path in self._open_docs or not new_path.is_file():
                continue
            try:
                st = new_path.stat()
                raw = new_path.read_bytes()
            except OSError:
                continue
            sha = hashlib.sha256(raw).hexdigest()
            text = raw.decode("utf-8", errors="replace")
            self._open_docs[new_path] = _OpenDocState(
                version=1,
                mtime_ns=st.st_mtime_ns,
                size=st.st_size,
                sha256=sha,
            )
            self._diag_confirmed[new_path] = False
            self._diag_pushes_since_sync[new_path] = 0
            await self.notify(
                "textDocument/didOpen",
                {
                    "textDocument": {
                        "uri": path_to_uri(new_path),
                        "languageId": language_id_for_path(new_path),
                        "version": 1,
                        "text": text,
                    }
                },
            )

        # Sync any already-open documents whose disk contents changed (or vanished).
        for doc_path, state in list(self._open_docs.items()):
            if not doc_path.is_file():
                del self._open_docs[doc_path]
                self._diagnostics.pop(doc_path, None)
                self._diag_confirmed.pop(doc_path, None)
                await self.notify(
                    "textDocument/didClose",
                    {"textDocument": {"uri": path_to_uri(doc_path)}},
                )
                if doc_path not in changed_paths:
                    changed_paths.append(doc_path)
                continue
            try:
                st = doc_path.stat()
                raw = doc_path.read_bytes()
            except OSError:
                continue
            sha = hashlib.sha256(raw).hexdigest()
            if (
                st.st_mtime_ns != state.mtime_ns
                or st.st_size != state.size
                or sha != state.sha256
            ):
                text = raw.decode("utf-8", errors="replace")
                new_ver = state.version + 1
                self._open_docs[doc_path] = _OpenDocState(
                    version=new_ver,
                    mtime_ns=st.st_mtime_ns,
                    size=st.st_size,
                    sha256=sha,
                )
                self._diag_confirmed[doc_path] = False
                self._diag_pushes_since_sync[doc_path] = 0
                uri = path_to_uri(doc_path)
                await self.notify(
                    "textDocument/didChange",
                    {
                        "textDocument": {"uri": uri, "version": new_ver},
                        "contentChanges": [{"text": text}],
                    },
                )
                await self.notify(
                    "textDocument/didSave",
                    {"textDocument": {"uri": uri}, "text": text},
                )
                if doc_path not in changed_paths:
                    changed_paths.append(doc_path)

        if watched_changes:
            await self.notify(
                "workspace/didChangeWatchedFiles",
                {"changes": watched_changes},
            )
        if changed_paths:
            # F121: Any workspace file change can affect diagnostics in other files
            # (for example, editing a.py can break b.py), so bump the revision to
            # invalidate cached diagnostics on unchanged files.
            self._workspace_rev += 1
        return changed_paths

    async def ensure_file_synced(self, path: Path) -> tuple[bool, bool, str]:
        """Ensure ``path`` and any shell-modified workspace files are synced with the server.

        Returns ``(target_opened_or_changed, other_workspace_files_changed, file_text)``.
        """
        resolved = path.resolve()
        async with self._sync_lock:
            changed = await self._sync_workspace_files_locked()
            raw = resolved.read_bytes()
            st = resolved.stat()
            sha = hashlib.sha256(raw).hexdigest()
            text = raw.decode("utf-8", errors="replace")
            if resolved not in self._open_docs:
                self._open_docs[resolved] = _OpenDocState(
                    version=1,
                    mtime_ns=st.st_mtime_ns,
                    size=st.st_size,
                    sha256=sha,
                )
                self._diag_confirmed[resolved] = False
                self._diag_pushes_since_sync[resolved] = 0
                await self.notify(
                    "textDocument/didOpen",
                    {
                        "textDocument": {
                            "uri": path_to_uri(resolved),
                            "languageId": language_id_for_path(resolved),
                            "version": 1,
                            "text": text,
                        }
                    },
                )
                return True, bool(changed), text
            target_changed = resolved in changed
            other_changed = any(p != resolved for p in changed)
            return target_changed, other_changed, text

    # ------------------------------------------------------------------
    # Initial workspace readiness (F107) & high-level LSP queries (F103)
    # ------------------------------------------------------------------

    async def _ensure_workspace_ready(self, path: Path, *, timeout: float) -> None:
        """Wait for initial workspace indexing before the first lookup (F107).

        On a fresh server (especially Pyright), issuing ``textDocument/references``
        immediately after ``initialized`` can run before the server finishes loading
        ``pyproject.toml`` and indexing workspace files, returning incomplete results.
        """
        if self._workspace_ready:
            return
        async with self._ready_lock:
            if self._workspace_ready:
                return
            resolved = path.resolve()
            await self.ensure_file_synced(resolved)

            warmup_timeout = min(timeout, 5.0)
            if self._pull_diagnostics_supported is not False:
                uri = path_to_uri(resolved)
                try:
                    res = await self.request(
                        "textDocument/diagnostic",
                        {"textDocument": {"uri": uri}},
                        timeout=warmup_timeout,
                    )
                    if isinstance(res, dict):
                        self._pull_diagnostics_supported = True
                        if isinstance(res.get("items"), list):
                            self._diagnostics[resolved] = parse_diagnostics(
                                uri, res["items"]
                            )
                            self._diag_workspace_rev[resolved] = self._workspace_rev
                except LspResponseError:
                    self._pull_diagnostics_supported = False
                except LspTimeoutError:
                    pass

            if self._active_progress:
                with suppress(TimeoutError):
                    await asyncio.wait_for(
                        self._progress_idle_event.wait(), timeout=warmup_timeout
                    )

            self._workspace_ready = True

    async def definition(
        self,
        path: Path,
        line_zero: int,
        character_utf16: int,
        *,
        timeout: float = 10.0,
    ) -> list[LspLocation]:
        await self._ensure_workspace_ready(path, timeout=timeout)
        await self.ensure_file_synced(path)
        res = await self.request(
            "textDocument/definition",
            {
                "textDocument": {"uri": path_to_uri(path)},
                "position": {"line": line_zero, "character": character_utf16},
            },
            timeout=timeout,
        )
        return parse_locations(res)

    async def references(
        self,
        path: Path,
        line_zero: int,
        character_utf16: int,
        *,
        include_declaration: bool = True,
        timeout: float = 10.0,
    ) -> list[LspLocation]:
        await self._ensure_workspace_ready(path, timeout=timeout)
        await self.ensure_file_synced(path)
        res = await self.request(
            "textDocument/references",
            {
                "textDocument": {"uri": path_to_uri(path)},
                "position": {"line": line_zero, "character": character_utf16},
                "context": {"includeDeclaration": include_declaration},
            },
            timeout=timeout,
        )
        return parse_locations(res)

    async def hover(
        self,
        path: Path,
        line_zero: int,
        character_utf16: int,
        *,
        timeout: float = 10.0,
    ) -> str:
        await self._ensure_workspace_ready(path, timeout=timeout)
        await self.ensure_file_synced(path)
        res = await self.request(
            "textDocument/hover",
            {
                "textDocument": {"uri": path_to_uri(path)},
                "position": {"line": line_zero, "character": character_utf16},
            },
            timeout=timeout,
        )
        if not isinstance(res, dict):
            return ""
        return format_hover_contents(res.get("contents"))

    def get_cached_diagnostics(
        self, path: Path
    ) -> tuple[list[LspDiagnostic], bool] | None:
        """Return ``(diags, confirmed)`` immediately if ``path`` and workspace are unchanged (F121)."""
        resolved = path.resolve()
        state = self._open_docs.get(resolved)
        if state is None or resolved not in self._diagnostics:
            return None
        if self._diag_workspace_rev.get(resolved) != self._workspace_rev:
            return None
        try:
            st = resolved.stat()
        except OSError:
            return None
        if st.st_mtime_ns != state.mtime_ns or st.st_size != state.size:
            return None
        # Also verify no other open workspace file changed on disk since last sync.
        for other_path, other_state in self._open_docs.items():
            if other_path == resolved:
                continue
            try:
                ost = other_path.stat()
            except OSError:
                return None
            if (
                ost.st_mtime_ns != other_state.mtime_ns
                or ost.st_size != other_state.size
            ):
                return None
        return (
            list(self._diagnostics[resolved]),
            self._diag_confirmed.get(resolved, False),
        )

    async def diagnostics(
        self,
        path: Path,
        *,
        timeout: float = 10.0,
        raise_on_timeout: bool = False,
    ) -> list[LspDiagnostic]:
        diags, _confirmed = await self.diagnostics_with_status(
            path, timeout=timeout, raise_on_timeout=raise_on_timeout
        )
        return diags

    async def diagnostics_with_status(
        self,
        path: Path,
        *,
        timeout: float = 10.0,
        raise_on_timeout: bool = False,
    ) -> tuple[list[LspDiagnostic], bool]:
        """Return ``(diagnostics, confirmed)`` for ``path`` (F103, F115).

        ``confirmed`` is True when diagnostics came from pull diagnostics
        (``textDocument/diagnostic``), a non-empty push list, or a push-only
        server that sent at least two notifications after opening/editing
        (for example, ``tsserver``'s ``syntaxDiag`` followed by ``semanticDiag``).
        When a push-only server sends only a single empty ``[]`` and the settle
        window expires before a second notification arrives, ``confirmed`` is
        False so post-edit diffing will never misreport old errors as new.
        """
        resolved = path.resolve()
        deadline = time.monotonic() + timeout
        waiter = asyncio.Event()
        waiters = self._diag_waiters.setdefault(resolved, [])
        waiters.append(waiter)
        prev_seq = self._diag_seq.get(resolved, 0)
        try:
            target_changed, other_changed, _ = await self.ensure_file_synced(resolved)
            uri = path_to_uri(resolved)

            # F103: Always try pull diagnostics (`textDocument/diagnostic`) directly
            # unless the server explicitly rejected it (e.g. -32601 Method not found).
            # Pyright supports pull diagnostics even though it omits `diagnosticProvider`
            # from initialize capabilities, avoiding the empty-first-push race.
            if self._pull_diagnostics_supported is not False:
                rem = max(0.2, deadline - time.monotonic())
                try:
                    res = await self.request(
                        "textDocument/diagnostic",
                        {"textDocument": {"uri": uri}},
                        timeout=rem,
                    )
                    if isinstance(res, dict):
                        self._pull_diagnostics_supported = True
                        self._workspace_ready = True
                        if isinstance(res.get("items"), list):
                            parsed = parse_diagnostics(uri, res["items"])
                            self._diagnostics[resolved] = parsed
                            self._diag_confirmed[resolved] = True
                            self._diag_workspace_rev[resolved] = self._workspace_rev
                            return parsed, True
                        if (
                            res.get("kind") == "unchanged"
                            and resolved in self._diagnostics
                        ):
                            self._diag_confirmed[resolved] = True
                            self._diag_workspace_rev[resolved] = self._workspace_rev
                            return list(self._diagnostics[resolved]), True
                except LspResponseError:
                    self._pull_diagnostics_supported = False

            # Push diagnostics fallback (servers without `textDocument/diagnostic`)
            got_fresh_push = self._diag_seq.get(resolved, 0) > prev_seq
            if not got_fresh_push:
                # File and workspace unchanged and we already have cached diagnostics
                if (
                    not target_changed
                    and not other_changed
                    and resolved in self._diagnostics
                    and self._diag_workspace_rev.get(resolved) == self._workspace_rev
                ):
                    return (
                        list(self._diagnostics[resolved]),
                        self._diag_confirmed.get(resolved, False),
                    )

                rem = max(0.05, deadline - time.monotonic())
                wait_timeout = (
                    min(rem, 1.5)
                    if (
                        not target_changed
                        and other_changed
                        and resolved in self._diagnostics
                    )
                    else rem
                )
                try:
                    await asyncio.wait_for(waiter.wait(), timeout=wait_timeout)
                except TimeoutError as exc:
                    if raise_on_timeout and resolved not in self._diagnostics:
                        raise LspTimeoutError(
                            f"{self.language} language server timed out waiting for diagnostics ({timeout:.1f}s)."
                        ) from exc
                    if resolved not in self._diagnostics:
                        return [], False

            cur_diags = list(self._diagnostics.get(resolved, []))
            if cur_diags:
                self._diag_confirmed[resolved] = True
                return cur_diags, True

            # F103 + F115: Do not trust an empty first push list immediately after
            # opening or editing a file; some servers (including tsserver's syntaxDiag
            # -> semanticDiag flow) send an initial empty `[]` followed by the real
            # diagnostics. Wait for a second notification; if none arrives, treat the
            # empty first list as unconfirmed so edit diffing won't falsely report
            # pre-existing errors as newly introduced.
            if target_changed and self._diag_seq.get(resolved, 0) == prev_seq + 1:
                rem = deadline - time.monotonic()
                if rem > 0.05:
                    waiter.clear()
                    if self._diag_seq.get(resolved, 0) == prev_seq + 1:
                        with suppress(TimeoutError):
                            await asyncio.wait_for(
                                waiter.wait(), timeout=min(rem, 0.75)
                            )
                cur_diags = list(self._diagnostics.get(resolved, []))
                if cur_diags or self._diag_seq.get(resolved, 0) >= prev_seq + 2:
                    self._diag_confirmed[resolved] = True
                    return cur_diags, True
                self._diag_confirmed[resolved] = False
                return cur_diags, False

            if self._diag_seq.get(resolved, 0) >= prev_seq + 2:
                self._diag_confirmed[resolved] = True
                return cur_diags, True
            return cur_diags, self._diag_confirmed.get(resolved, False)
        finally:
            with suppress(ValueError):
                waiters.remove(waiter)
            if not waiters and self._diag_waiters.get(resolved) is waiters:
                self._diag_waiters.pop(resolved, None)

    # ------------------------------------------------------------------
    # Shutdown & orphan-free cleanup
    # ------------------------------------------------------------------

    async def close(self) -> None:
        """Gracefully shut down the server, then kill its process group if needed."""
        if self._closed:
            return
        was_initialized = self._initialized
        self._closed = True
        self._initialized = False

        proc = self._proc
        if proc is not None and proc.returncode is None:
            if was_initialized:
                with suppress(Exception):
                    await self.request("shutdown", None, timeout=1.0)
                with suppress(Exception):
                    await self.notify("exit", None)
                try:
                    await asyncio.wait_for(proc.wait(), timeout=1.5)
                except TimeoutError:
                    self._terminate_process_group(proc)
                    with suppress(TimeoutError):
                        await asyncio.wait_for(proc.wait(), timeout=1.5)
                    if proc.returncode is None:
                        self._kill_process_group(proc)
                        with suppress(TimeoutError):
                            await asyncio.wait_for(proc.wait(), timeout=1.0)
            else:
                # F108: Never finished initialize (e.g. hung at startup) — terminate immediately.
                self._terminate_process_group(proc)
                with suppress(TimeoutError):
                    await asyncio.wait_for(proc.wait(), timeout=0.3)
                if proc.returncode is None:
                    self._kill_process_group(proc)
                    with suppress(TimeoutError):
                        await asyncio.wait_for(proc.wait(), timeout=0.5)

        self._fail_all_pending(
            LspProcessExitedError(f"{self.language} language server closed.")
        )
        for task in (self._reader_task, self._stderr_task):
            if task is not None and not task.done():
                task.cancel()
                with suppress(asyncio.CancelledError, Exception):
                    await task
        if proc is not None:
            if proc.stdin is not None:
                with suppress(Exception):
                    proc.stdin.close()
            transport = getattr(proc, "_transport", None)
            if transport is not None:
                with suppress(Exception):
                    transport.close()
        self._reader_task = None
        self._stderr_task = None
        self._proc = None

    def force_kill_sync(self) -> None:
        """Best-effort synchronous process-group termination and zombie reap for cleanup."""
        self._closed = True
        self._initialized = False
        proc = self._proc
        if proc is None:
            return
        pid = proc.pid
        if proc.returncode is None:
            self._terminate_process_group(proc)
            self._kill_process_group(proc)
        transport = getattr(proc, "_transport", None)
        popen_proc = (
            getattr(transport, "_proc", None) if transport is not None else None
        )
        if popen_proc is not None:
            with suppress(Exception):
                popen_proc.wait(timeout=1.0)
        elif sys.platform != "win32" and pid:
            with suppress(ChildProcessError, OSError):
                os.waitpid(pid, os.WNOHANG)
        if transport is not None:
            loop = getattr(transport, "_loop", None)
            if loop is not None and loop.is_closed():
                with suppress(Exception):
                    transport._closed = True
            else:
                with suppress(Exception):
                    transport.close()
        self._proc = None

    @staticmethod
    def _terminate_process_group(proc: asyncio.subprocess.Process) -> None:
        if proc.returncode is not None:
            return
        if sys.platform != "win32":
            with suppress(ProcessLookupError, PermissionError, OSError):
                os.killpg(proc.pid, signal.SIGTERM)
                return
        with suppress(ProcessLookupError, OSError):
            proc.terminate()

    @staticmethod
    def _kill_process_group(proc: asyncio.subprocess.Process) -> None:
        if proc.returncode is not None:
            return
        if sys.platform != "win32":
            with suppress(ProcessLookupError, PermissionError, OSError):
                os.killpg(proc.pid, signal.SIGKILL)
                return
        with suppress(ProcessLookupError, OSError):
            proc.kill()
