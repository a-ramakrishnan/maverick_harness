"""Per-session disk-backed (and in-memory) store for full tool outputs (stdlib only)."""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import time
import uuid
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_MAX_STORE_BYTES = 20 * 1024 * 1024  # 20 MB (legacy in-memory cap)
DEFAULT_MAX_OUTPUT_BYTES = 20 * 1024 * 1024  # 20 MB per individual output
DEFAULT_MAX_SESSION_BYTES = 200 * 1024 * 1024  # 200 MB per session folder
DEFAULT_CACHE_BYTES = 8 * 1024 * 1024  # 8 MB in-memory LRU cache when disk-backed
DEFAULT_RETENTION_DAYS = 30
MAX_RECALL_CHARS = 12_000
VALID_SURFACES: tuple[str, ...] = ("tui", "web", "zed", "cli", "eval")

_SAFE_SEGMENT_RE = re.compile(r"[^A-Za-z0-9._-]+")
_MAX_SEGMENT_LEN = 110
_CAP_TRUNCATION_MARKER_RE = re.compile(
    r"\n\n\.\.\. \[[0-9,]+ bytes omitted to stay within "
    r"[0-9,]+-byte per-output cap\] \.\.\.\n\n"
)


def is_cap_truncated_text(text: str) -> bool:
    """Return True if text carries the per-output cap truncation marker."""
    return bool(_CAP_TRUNCATION_MARKER_RE.search(text))


@dataclass(frozen=True)
class OutputRef:
    """Metadata linking a trace ToolCallFinished event to its saved output file."""

    path: str
    size_bytes: int
    line_count: int
    sha256: str
    truncated: bool = False

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "path": self.path,
            "size_bytes": self.size_bytes,
            "line_count": self.line_count,
            "sha256": self.sha256,
        }
        if self.truncated:
            out["truncated"] = True
        return out


@dataclass(frozen=True)
class OutputSessionSummary:
    """Summary of one session's output folder on disk."""

    surface: str
    session_id: str
    path: Path
    file_count: int
    total_bytes: int
    latest_mtime: float


@dataclass(frozen=True)
class OutputsSummary:
    """Aggregated disk usage summary across ~/.maverick/outputs."""

    base_dir: Path
    sessions: list[OutputSessionSummary]
    total_files: int
    total_bytes: int


@dataclass(frozen=True)
class PruneReport:
    """Result of pruning expired or manually selected output session folders."""

    base_dir: Path
    removed_sessions: int
    freed_bytes: int
    removed_paths: list[str]


def default_outputs_dir() -> Path:
    """Default root for saved tool outputs (~/.maverick/outputs)."""
    return Path.home() / ".maverick" / "outputs"


def _ensure_private_dir(path: Path) -> None:
    """Create directory (and parents) and restrict permissions to 0700."""
    path.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(path, 0o700)
    except OSError:
        pass


def safe_segment(value: str, fallback: str = "item") -> str:
    """Convert an arbitrary identifier into a single safe, non-traversal path segment."""
    raw = (value or "").strip()
    if not raw:
        return fallback
    cleaned = _SAFE_SEGMENT_RE.sub("_", raw).lstrip(".")
    while ".." in cleaned:
        cleaned = cleaned.replace("..", "_")
    cleaned = cleaned.strip("._-")
    if not cleaned:
        cleaned = fallback
    if cleaned != raw or len(cleaned) > _MAX_SEGMENT_LEN:
        digest = hashlib.sha256(raw.encode("utf-8", errors="replace")).hexdigest()[:8]
        prefix = cleaned[: _MAX_SEGMENT_LEN - 9].rstrip("._-") or fallback
        return f"{prefix}_{digest}"
    return cleaned


def safe_call_filename(call_id: str) -> str:
    """Map a tool call_id to a deterministic, traversal-proof single-segment `.txt` name."""
    return f"{safe_segment(call_id, 'call')}.txt"


def session_outputs_dir(
    surface: str,
    session_id: str,
    *,
    base_dir: Path | None = None,
) -> Path:
    """Return `<base_dir>/<surface>/<safe_session_id>` with strict surface validation."""
    norm_surface = surface.strip().lower()
    if norm_surface not in VALID_SURFACES:
        raise ValueError(
            f"Invalid output surface '{surface}'. Must be one of: {', '.join(VALID_SURFACES)}"
        )
    root = (base_dir or default_outputs_dir()).expanduser().resolve()
    return root / norm_surface / safe_segment(session_id, "session")


def subagent_outputs_dir(parent_dir: Path, run_id: str) -> Path:
    """Return `<parent_dir>/sub/<safe_run_id>` for a delegated subagent run."""
    return parent_dir / "sub" / safe_segment(run_id, "sub")


def _default_redact(text: str) -> str:
    """Lazily call compaction.redact_secrets without introducing top-level imports."""
    try:
        from maverick_harness.context.compaction import redact_secrets

        return redact_secrets(text)
    except Exception:  # noqa: BLE001
        return text


def _cap_output_bytes(text: str, max_bytes: int) -> tuple[str, bool]:
    """Keep head and tail when UTF-8 size exceeds max_bytes; returns `(text, truncated)`."""
    if max_bytes <= 0:
        return text, False
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text, False

    omitted = len(encoded) - max_bytes
    marker = (
        f"\n\n... [{omitted:,} bytes omitted to stay within "
        f"{max_bytes:,}-byte per-output cap] ...\n\n"
    )
    marker_bytes = len(marker.encode("utf-8"))
    if marker_bytes >= max_bytes:
        # Degenerate tiny cap in tests: keep pure head+tail byte slice
        half = max(1, max_bytes // 2)
        head = encoded[:half].decode("utf-8", errors="ignore")
        tail = encoded[-(max_bytes - half) :].decode("utf-8", errors="ignore")
        return head + tail, True

    remaining = max_bytes - marker_bytes
    head_budget = remaining // 2
    tail_budget = remaining - head_budget
    head = encoded[:head_budget].decode("utf-8", errors="ignore")
    tail = (
        encoded[-tail_budget:].decode("utf-8", errors="ignore")
        if tail_budget > 0
        else ""
    )
    out = f"{head}{marker}{tail}"
    # Guarantee final encoded length <= max_bytes even if omitted digit count grew
    while len(out.encode("utf-8")) > max_bytes and (len(head) > 0 or len(tail) > 0):
        if len(tail) > len(head):
            tail = tail[max(1, len(tail) // 16) :]
        else:
            head = head[: max(0, len(head) - max(1, len(head) // 16))]
        out = f"{head}{marker}{tail}"
    return out, True


def _write_file_atomic(target: Path, data: bytes) -> None:
    """Atomically write bytes to target (0600) so a crash never leaves a half-written file."""
    _ensure_private_dir(target.parent)
    tmp_name = f".{target.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
    tmp_path = target.parent / tmp_name
    fd = os.open(tmp_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        try:
            view = memoryview(data)
            written = 0
            while written < len(view):
                n = os.write(fd, view[written:])
                if n <= 0:
                    raise OSError("short write while saving tool output")
                written += n
            os.fsync(fd)
        finally:
            os.close(fd)
        os.replace(tmp_path, target)
        try:
            os.chmod(target, 0o600)
        except OSError:
            pass
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _dir_stats(directory: Path) -> tuple[int, int, float]:
    """Return `(file_count, total_bytes, latest_mtime)` for non-symlink `.txt` files under directory."""
    files = 0
    total = 0
    try:
        latest = directory.stat().st_mtime
    except OSError:
        latest = 0.0
    if not directory.is_dir() or directory.is_symlink():
        return 0, 0, latest
    for root, dirs, filenames in os.walk(directory, followlinks=False):
        root_path = Path(root)
        dirs[:] = [d for d in dirs if not (root_path / d).is_symlink()]
        for fname in filenames:
            if not fname.endswith(".txt"):
                continue
            fpath = root_path / fname
            if fpath.is_symlink():
                continue
            try:
                st = fpath.stat()
            except OSError:
                continue
            files += 1
            total += st.st_size
            latest = max(latest, st.st_mtime)
    return files, total, latest


def summarize_outputs(
    base_dir: Path | None = None,
    *,
    surface: str | None = None,
) -> OutputsSummary:
    """Scan `<base_dir>/<surface>/<session-id>/` and summarize stored output usage."""
    root = (base_dir or default_outputs_dir()).expanduser().resolve()
    sessions: list[OutputSessionSummary] = []
    total_files = 0
    total_bytes = 0
    if not root.is_dir() or root.is_symlink():
        return OutputsSummary(base_dir=root, sessions=[], total_files=0, total_bytes=0)

    surfaces = (surface.strip().lower(),) if surface is not None else VALID_SURFACES
    for surf in surfaces:
        surf_dir = root / surf
        if not surf_dir.is_dir() or surf_dir.is_symlink():
            continue
        try:
            children = sorted(surf_dir.iterdir(), key=lambda p: p.name)
        except OSError:
            continue
        for child in children:
            if not child.is_dir() or child.is_symlink():
                continue
            fcount, fbytes, lmtime = _dir_stats(child)
            sessions.append(
                OutputSessionSummary(
                    surface=surf,
                    session_id=child.name,
                    path=child,
                    file_count=fcount,
                    total_bytes=fbytes,
                    latest_mtime=lmtime,
                )
            )
            total_files += fcount
            total_bytes += fbytes

    sessions.sort(key=lambda s: s.latest_mtime, reverse=True)
    return OutputsSummary(
        base_dir=root,
        sessions=sessions,
        total_files=total_files,
        total_bytes=total_bytes,
    )


def delete_session_outputs(
    session_dir: Path,
    *,
    base_dir: Path | None = None,
) -> int:
    """Safely remove a session's output folder if it lies strictly inside base_dir. Returns freed bytes."""
    root = (base_dir or default_outputs_dir()).expanduser().resolve()
    if session_dir.is_symlink() or not session_dir.exists():
        return 0
    try:
        resolved = session_dir.resolve()
        resolved.relative_to(root)
    except (OSError, ValueError):
        return 0
    if resolved == root or resolved.parent == root:
        return 0
    _, total_bytes, _ = _dir_stats(resolved)
    shutil.rmtree(resolved, ignore_errors=True)
    return total_bytes


def copy_session_outputs(src_dir: Path, dst_dir: Path) -> int:
    """Copy non-symlink `.txt` outputs from src_dir to dst_dir with private permissions."""
    if not src_dir.is_dir() or src_dir.is_symlink():
        return 0
    copied = 0
    for root, dirs, filenames in os.walk(src_dir, followlinks=False):
        root_path = Path(root)
        dirs[:] = [d for d in dirs if not (root_path / d).is_symlink()]
        rel = root_path.relative_to(src_dir)
        target_dir = dst_dir / rel
        for fname in filenames:
            if not fname.endswith(".txt"):
                continue
            src_file = root_path / fname
            if src_file.is_symlink():
                continue
            try:
                data = src_file.read_bytes()
                _write_file_atomic(target_dir / fname, data)
                copied += 1
            except OSError:
                continue
    return copied


def prune_old_output_dirs(
    base_dir: Path | None = None,
    *,
    older_than_days: int = DEFAULT_RETENTION_DAYS,
    dry_run: bool = False,
    now: float | None = None,
) -> PruneReport:
    """Delete session output folders older than `older_than_days` days (0 removes all)."""
    root = (base_dir or default_outputs_dir()).expanduser().resolve()
    summary = summarize_outputs(root)
    current_ts = now if now is not None else time.time()
    cutoff = current_ts - max(0, older_than_days) * 86_400

    removed_sessions = 0
    freed_bytes = 0
    removed_paths: list[str] = []
    for sess in summary.sessions:
        if older_than_days <= 0 or sess.latest_mtime < cutoff:
            rel = f"{sess.surface}/{sess.session_id}"
            removed_paths.append(rel)
            removed_sessions += 1
            freed_bytes += sess.total_bytes
            if not dry_run:
                delete_session_outputs(sess.path, base_dir=root)

    return PruneReport(
        base_dir=root,
        removed_sessions=removed_sessions,
        freed_bytes=freed_bytes,
        removed_paths=removed_paths,
    )


def build_output_file_index(base_dir: Path | None = None) -> dict[str, Path]:
    """Build a safe `{relative_posix_path: resolved_path}` lookup map under base_dir."""
    root = (base_dir or default_outputs_dir()).expanduser().resolve()
    index: dict[str, Path] = {}
    if not root.is_dir() or root.is_symlink():
        return index
    for fpath in root.rglob("*.txt"):
        if fpath.is_symlink():
            continue
        try:
            resolved = fpath.resolve()
            rel = resolved.relative_to(root).as_posix()
        except (OSError, ValueError):
            continue
        if resolved.is_file():
            index[rel] = resolved
    return index


def _find_child_entry(parent: Path, name: str, *, expect_dir: bool) -> Path | None:
    """Match a single non-symlink child entry by exact name via iterdir (no path join on input)."""
    if not parent.is_dir() or parent.is_symlink():
        return None
    try:
        for entry in parent.iterdir():
            if entry.name != name:
                continue
            if entry.is_symlink():
                return None
            if expect_dir:
                return entry if entry.is_dir() else None
            return entry if entry.is_file() else None
    except OSError:
        return None
    return None


def resolve_output_file(
    relative_path: str,
    *,
    base_dir: Path | None = None,
) -> Path | None:
    """Resolve an output file step-by-step without scanning unrelated session folders.

    Accepts only `<surface>/<session>/<file>.txt` or
    `<surface>/<session>/sub/<run>/<file>.txt` under `base_dir`, refusing symlinks,
    traversal segments, unknown surfaces, or non-`.txt` paths.
    """
    cleaned = (relative_path or "").strip().lstrip("/")
    if not cleaned or "\\" in cleaned:
        return None
    parts = cleaned.split("/")
    if len(parts) not in (3, 5):
        return None
    if any(not seg or seg in (".", "..") for seg in parts):
        return None
    if not parts[-1].endswith(".txt"):
        return None

    matched_surface = next((s for s in VALID_SURFACES if s == parts[0]), None)
    if matched_surface is None:
        return None

    root = (base_dir or default_outputs_dir()).expanduser().resolve()
    if not root.is_dir() or root.is_symlink():
        return None

    surface_dir = root / matched_surface
    session_dir = _find_child_entry(surface_dir, parts[1], expect_dir=True)
    if session_dir is None:
        return None

    if len(parts) == 3:
        target = _find_child_entry(session_dir, parts[2], expect_dir=False)
    else:
        if parts[2] != "sub":
            return None
        sub_root = _find_child_entry(session_dir, "sub", expect_dir=True)
        if sub_root is None:
            return None
        run_dir = _find_child_entry(sub_root, parts[3], expect_dir=True)
        if run_dir is None:
            return None
        target = _find_child_entry(run_dir, parts[4], expect_dir=False)

    if target is None or target.is_symlink():
        return None
    try:
        resolved = target.resolve()
        resolved.relative_to(root)
    except (OSError, ValueError):
        return None
    return resolved if resolved.is_file() else None


class OutputStore:
    """Stores full tool outputs keyed by tool_call_id so results can always be recalled.

    When ``session_dir`` is provided, outputs are redacted, capped, and persisted
    atomically as ``0600`` ``.txt`` files under ``session_dir`` (``0700``), backed
    by a small in-memory LRU cache. When ``session_dir`` is ``None`` (e.g.
    ``--no-trace`` or unit tests), behaves as a pure in-memory store.
    """

    def __init__(
        self,
        *,
        max_bytes: int = DEFAULT_MAX_STORE_BYTES,
        session_dir: Path | None = None,
        base_dir: Path | None = None,
        max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
        max_session_bytes: int = DEFAULT_MAX_SESSION_BYTES,
        cache_bytes: int = DEFAULT_CACHE_BYTES,
        redact: bool = True,
        redactor: Callable[[str], str] | None = None,
    ) -> None:
        self._max_bytes = max(0, max_bytes)
        self._max_output_bytes = max(0, max_output_bytes)
        self._max_session_bytes = max(0, max_session_bytes)
        self._cache_bytes = max(0, cache_bytes)
        self._redact = redact
        self._redactor = redactor
        self._session_dir: Path | None = (
            session_dir.expanduser().resolve() if session_dir is not None else None
        )
        self._base_dir: Path | None = (
            base_dir.expanduser().resolve()
            if base_dir is not None
            else (
                self._infer_base_dir(self._session_dir)
                if self._session_dir is not None
                else None
            )
        )
        # In-memory entries (or LRU cache when disk-backed): call_id -> (text, size, lines, sha256, truncated)
        self._entries: OrderedDict[str, tuple[str, int, int, str, bool]] = OrderedDict()
        self._refs: dict[str, OutputRef] = {}
        self._pre_saved_ids: set[str] = set()
        self._total_bytes = 0  # in-memory entry bytes (or cache bytes when disk-backed)
        self._disk_bytes = 0
        if self._session_dir is not None and self._session_dir.is_dir():
            _, self._disk_bytes, _ = _dir_stats(self._session_dir)

    @staticmethod
    def _infer_base_dir(session_dir: Path) -> Path:
        # Handle <base>/<surface>/<session>/sub/<run> or <base>/<surface>/<session>
        parts = session_dir.parts
        if len(parts) >= 4 and parts[-2] == "sub" and parts[-4] in VALID_SURFACES:
            return session_dir.parents[3]
        if len(parts) >= 2 and parts[-2] in VALID_SURFACES:
            return session_dir.parents[1]
        return session_dir.parent

    @property
    def is_disk_backed(self) -> bool:
        return self._session_dir is not None

    @property
    def session_dir(self) -> Path | None:
        return self._session_dir

    @property
    def base_dir(self) -> Path | None:
        return self._base_dir

    @property
    def total_bytes(self) -> int:
        if self._session_dir is not None:
            return self._disk_bytes
        return self._total_bytes

    def rebind_session_dir(
        self,
        session_dir: Path | None,
        *,
        base_dir: Path | None = None,
    ) -> None:
        """Switch the underlying disk folder in-place (used on TUI /resume and /clear)."""
        self._entries.clear()
        self._refs.clear()
        self._pre_saved_ids.clear()
        self._total_bytes = 0
        self._session_dir = (
            session_dir.expanduser().resolve() if session_dir is not None else None
        )
        self._base_dir = (
            base_dir.expanduser().resolve()
            if base_dir is not None
            else (
                self._infer_base_dir(self._session_dir)
                if self._session_dir is not None
                else None
            )
        )
        self._disk_bytes = 0
        if self._session_dir is not None and self._session_dir.is_dir():
            _, self._disk_bytes, _ = _dir_stats(self._session_dir)

    def make_subagent_store(self, run_id: str) -> OutputStore:
        """Create an isolated child OutputStore under `<session_dir>/sub/<run_id>/`."""
        if self._session_dir is None:
            return OutputStore(
                max_bytes=self._max_bytes,
                redact=self._redact,
                redactor=self._redactor,
            )
        child_dir = subagent_outputs_dir(self._session_dir, run_id)
        return OutputStore(
            max_bytes=self._max_bytes,
            session_dir=child_dir,
            base_dir=self._base_dir,
            max_output_bytes=self._max_output_bytes,
            max_session_bytes=self._max_session_bytes,
            cache_bytes=self._cache_bytes,
            redact=self._redact,
            redactor=self._redactor,
        )

    def _target_path(self, call_id: str) -> Path | None:
        if self._session_dir is None or not call_id:
            return None
        fname = safe_call_filename(call_id)
        target = self._session_dir / fname
        # Fail closed if resolved target escapes session_dir
        try:
            resolved_dir = self._session_dir.resolve()
            if target.parent.resolve() != resolved_dir:
                return None
        except OSError:
            return None
        return target

    def _relative_ref_path(self, target: Path) -> str:
        if self._base_dir is not None:
            try:
                return target.resolve().relative_to(self._base_dir.resolve()).as_posix()
            except (OSError, ValueError):
                pass
        return target.name

    def disk_path(self, call_id: str) -> Path | None:
        """Return the on-disk path for call_id if persisted and present, else None."""
        target = self._target_path(call_id)
        if target is not None and target.is_file() and not target.is_symlink():
            return target
        return None

    def __len__(self) -> int:
        if self._session_dir is not None:
            if not self._session_dir.is_dir():
                return 0
            return sum(
                1
                for p in self._session_dir.iterdir()
                if p.suffix == ".txt" and p.is_file() and not p.is_symlink()
            )
        return len(self._entries)

    def __contains__(self, call_id: str) -> bool:
        if not call_id:
            return False
        if call_id in self._entries:
            if self._session_dir is None:
                return True
            target = self._target_path(call_id)
            if target is not None and target.is_file() and not target.is_symlink():
                return True
            # Evicted or deleted on disk: drop stale cache entry
            self._evict_cache_key(call_id)
            return False
        return self.disk_path(call_id) is not None

    def mark_pre_saved(self, call_id: str) -> None:
        """Mark call_id as already saved uncut during the current tool invocation."""
        if call_id:
            self._pre_saved_ids.add(call_id)

    def consume_pre_saved(self, call_id: str) -> bool:
        """Return True (once) if call_id was pre-saved uncut during this tool invocation."""
        if call_id and call_id in self._pre_saved_ids:
            self._pre_saved_ids.discard(call_id)
            return True
        return False

    def clear_pre_saved(self) -> None:
        """Clear any unconsumed pre-saved markers (e.g. at turn start after cancellation)."""
        self._pre_saved_ids.clear()

    def _evict_cache_key(self, call_id: str) -> None:
        removed = self._entries.pop(call_id, None)
        if removed is not None:
            self._total_bytes = max(0, self._total_bytes - removed[1])
        self._refs.pop(call_id, None)

    def _cache_put(
        self,
        call_id: str,
        text: str,
        size: int,
        total_lines: int,
        digest: str,
        truncated: bool,
    ) -> None:
        limit = self._cache_bytes if self._session_dir is not None else self._max_bytes
        if limit > 0 and size > limit:
            self._evict_cache_key(call_id)
            return
        if call_id in self._entries:
            old = self._entries.pop(call_id)
            self._total_bytes = max(0, self._total_bytes - old[1])
        self._entries[call_id] = (text, size, total_lines, digest, truncated)
        self._total_bytes += size
        while limit > 0 and self._total_bytes > limit and self._entries:
            _, (_, evicted_size, _, _, _) = self._entries.popitem(last=False)
            self._total_bytes -= evicted_size

    def _load_entry(self, call_id: str) -> tuple[str, int, int, str, bool] | None:
        cached = self._entries.get(call_id)
        if cached is not None:
            if self._session_dir is not None:
                target = self._target_path(call_id)
                if target is None or not target.is_file() or target.is_symlink():
                    self._evict_cache_key(call_id)
                    return None
            self._entries.move_to_end(call_id)
            return cached

        target = self.disk_path(call_id)
        if target is None:
            return None
        try:
            raw = target.read_bytes()
        except OSError:
            return None
        text = raw.decode("utf-8", errors="replace")
        size = len(raw)
        total_lines = len(text.splitlines())
        digest = hashlib.sha256(raw).hexdigest()
        truncated = is_cap_truncated_text(text)
        entry = (text, size, total_lines, digest, truncated)
        self._cache_put(call_id, text, size, total_lines, digest, truncated)
        return entry

    def _enforce_session_cap(self, keep_path: Path | None = None) -> None:
        if self._session_dir is None or self._max_session_bytes <= 0:
            return
        if not self._session_dir.is_dir():
            self._disk_bytes = 0
            return
        files: list[tuple[int, str, Path, int]] = []
        total = 0
        for root, dirs, filenames in os.walk(self._session_dir, followlinks=False):
            root_path = Path(root)
            dirs[:] = [d for d in dirs if not (root_path / d).is_symlink()]
            for fname in filenames:
                if not fname.endswith(".txt"):
                    continue
                fpath = root_path / fname
                if fpath.is_symlink():
                    continue
                try:
                    st = fpath.stat()
                except OSError:
                    continue
                total += st.st_size
                files.append((st.st_mtime_ns, fname, fpath, st.st_size))

        if total <= self._max_session_bytes:
            self._disk_bytes = total
            return

        files.sort(key=lambda item: (item[0], item[1]))
        keep_resolved = keep_path.resolve() if keep_path is not None else None
        for _, _, fpath, fsize in files:
            if total <= self._max_session_bytes:
                break
            try:
                if keep_resolved is not None and fpath.resolve() == keep_resolved:
                    continue
            except OSError:
                continue
            try:
                fpath.unlink(missing_ok=True)
                total -= fsize
            except OSError:
                continue
            # Also drop any matching cache entry
            stale_keys = [
                k for k in list(self._entries) if self._target_path(k) == fpath
            ]
            for k in stale_keys:
                self._evict_cache_key(k)
        self._disk_bytes = max(0, total)

    def _apply_redaction(self, text: str) -> str:
        if not self._redact:
            return text
        if self._redactor is not None:
            return self._redactor(text)
        return _default_redact(text)

    def line_count(self, call_id: str) -> int | None:
        """Return the original total line count for a stored call_id, or None."""
        entry = self._load_entry(call_id)
        return entry[2] if entry is not None else None

    def read_text(self, call_id: str) -> str | None:
        """Return the full stored (redacted) text for call_id, or None."""
        entry = self._load_entry(call_id)
        return entry[0] if entry is not None else None

    def get_ref(self, call_id: str) -> OutputRef | None:
        """Return an OutputRef for call_id (disk-backed only), or None if absent."""
        if self._session_dir is None or not call_id:
            return None
        cached_ref = self._refs.get(call_id)
        target = self.disk_path(call_id)
        if target is None:
            self._evict_cache_key(call_id)
            return None
        if cached_ref is not None:
            return cached_ref
        entry = self._load_entry(call_id)
        if entry is None:
            return None
        _, size, total_lines, digest, truncated = entry
        ref = OutputRef(
            path=self._relative_ref_path(target),
            size_bytes=size,
            line_count=total_lines,
            sha256=digest,
            truncated=truncated,
        )
        self._refs[call_id] = ref
        return ref

    def put(
        self,
        call_id: str,
        text: str,
        *,
        overwrite: bool = True,
    ) -> OutputRef | None:
        """Store full text for call_id.

        By default overwrites any previous output under ``call_id`` so reused
        call IDs across turns never return stale output (F48). Pass
        ``overwrite=False`` (e.g. from compaction) to keep an existing full
        output intact.
        """
        if not call_id:
            return None
        if not overwrite and call_id in self:
            return self.get_ref(call_id)

        safe_text = self._apply_redaction(text)

        if self._session_dir is None:
            raw = safe_text.encode("utf-8")
            size = len(raw)
            if self._max_bytes > 0 and size > self._max_bytes:
                self._evict_cache_key(call_id)
                return None
            total_lines = len(safe_text.splitlines())
            digest = hashlib.sha256(raw).hexdigest()
            self._cache_put(call_id, safe_text, size, total_lines, digest, False)
            return None

        target = self._target_path(call_id)
        if target is None:
            return None

        prev_size = 0
        if target.is_file() and not target.is_symlink():
            try:
                prev_size = target.stat().st_size
            except OSError:
                prev_size = 0

        capped_text, truncated = _cap_output_bytes(safe_text, self._max_output_bytes)
        raw = capped_text.encode("utf-8")
        size = len(raw)
        total_lines = len(capped_text.splitlines())
        digest = hashlib.sha256(raw).hexdigest()

        # Ensure ancestor surface / base dirs also have 0700 permissions
        if self._base_dir is not None:
            _ensure_private_dir(self._base_dir)
        _ensure_private_dir(self._session_dir.parent)
        _ensure_private_dir(self._session_dir)

        _write_file_atomic(target, raw)
        self._disk_bytes = max(0, self._disk_bytes - prev_size) + size
        self._evict_cache_key(call_id)
        self._cache_put(call_id, capped_text, size, total_lines, digest, truncated)
        ref = OutputRef(
            path=self._relative_ref_path(target),
            size_bytes=size,
            line_count=total_lines,
            sha256=digest,
            truncated=truncated,
        )
        self._refs[call_id] = ref
        self._enforce_session_cap(keep_path=target)
        return ref

    def get_lines(
        self,
        call_id: str,
        start_line: int = 1,
        end_line: int = 200,
    ) -> str | None:
        """Return 1-based numbered lines [start_line..end_line] within 12,000 chars, or None.

        Adds whole lines until the budget runs out so headers always match the exact
        lines shown, and appends a continuation note when truncated.
        """
        entry = self._load_entry(call_id)
        if entry is None:
            return None
        text, _, total, _, _ = entry
        if total == 0:
            return f"[{call_id} — output is empty (0 lines)]"
        if start_line > total:
            return f"[{call_id} — output has only {total:,} lines]"

        lines = text.splitlines()
        start_idx = max(0, start_line - 1)
        end_idx = min(total, max(start_idx + 1, end_line))

        # Reserve headroom for header + optional truncation trailer
        reserved = 160
        budget = max(200, MAX_RECALL_CHARS - reserved)
        shown: list[str] = []
        used = 0
        for i in range(start_idx, end_idx):
            formatted = f"{i + 1:>4} | {lines[i]}"
            cost = len(formatted) + (1 if shown else 0)
            if shown and used + cost > budget:
                break
            if not shown and len(formatted) > budget:
                formatted = formatted[: budget - 20] + " ... [line cut]"
                shown.append(formatted)
                break
            shown.append(formatted)
            used += cost

        actual_end = start_idx + len(shown)
        header = f"[{call_id} — lines {start_idx + 1}..{actual_end} of {total}]\n"
        body = "\n".join(shown)
        if actual_end < end_idx:
            return (
                f"{header}{body}\n"
                f"... [truncated; continue from line {actual_end + 1}] ..."
            )
        return f"{header}{body}"

    def clear(self) -> None:
        """Clear in-memory entries/cache. Preserves persisted disk files for resume & revert."""
        self._entries.clear()
        self._refs.clear()
        self._pre_saved_ids.clear()
        self._total_bytes = 0
