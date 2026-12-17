import json
import os
import stat
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from maverick_harness.agent.factory import default_traces_dir
from maverick_harness.context.compaction import redact_structure
from maverick_harness.harness.events import HarnessEvent


def default_trace_path(agent_name: str = "build") -> Path:
    """Build a local-time timestamped default trace path under ~/.maverick/traces/."""
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    safe_agent = "".join(c if c.isalnum() or c in "-_" else "_" for c in agent_name)
    return default_traces_dir() / f"{stamp}-{safe_agent}.jsonl"


def default_eval_traces_dir(
    suite_name: str = "eval", *, base_dir: Path | None = None
) -> Path:
    """Build a timestamped default eval traces folder under ~/.maverick/traces/evals/."""
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    safe_suite = (
        "".join(c if c.isalnum() or c in "-_" else "_" for c in suite_name).strip("_")
        or "eval"
    )
    root = base_dir if base_dir is not None else default_traces_dir()
    return root / "evals" / f"{safe_suite}-{stamp}"


def session_trace_path(
    surface: Literal["web", "zed"],
    *,
    agent_name: str = "build",
    session_id: str,
    traces_root: Path | None = None,
) -> Path:
    """Build a UTC-timestamped session trace path under <traces_root>/<surface>/."""
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    safe_agent = (
        "".join(c if c.isalnum() or c in "-_" else "_" for c in agent_name) or "agent"
    )
    safe_id = (
        "".join(c if c.isalnum() or c in "-_" else "_" for c in session_id[:8])
        or "session"
    )
    root = (
        traces_root.resolve()
        if traces_root is not None
        else default_traces_dir().resolve()
    )
    return root / surface / f"{stamp}-{safe_agent}-{safe_id}.jsonl"


def resolve_session_tracer(
    surface: Literal["web", "zed"],
    *,
    agent_name: str,
    session_id: str,
    traces_root: Path | None = None,
    existing_trace_path: str = "",
    enabled: bool = True,
) -> "TraceLogger | None":
    """Return a TraceLogger for a Web UI or Zed session, reusing an existing file on resume."""
    if not enabled:
        return None
    root = (
        traces_root.resolve()
        if traces_root is not None
        else default_traces_dir().resolve()
    )
    if existing_trace_path:
        try:
            candidate = Path(existing_trace_path).expanduser().resolve()
        except OSError:
            candidate = None
        if (
            candidate is not None
            and candidate.is_file()
            and candidate.is_relative_to(root)
        ):
            return TraceLogger(candidate)
    safe_id = (
        "".join(c if c.isalnum() or c in "-_" else "_" for c in session_id[:8])
        or "session"
    )
    surface_dir = root / surface
    if surface_dir.is_dir():
        matches = [
            p.resolve()
            for p in surface_dir.glob(f"*-{safe_id}.jsonl")
            if p.resolve().is_relative_to(root) and p.resolve().is_file()
        ]
        if matches:
            return TraceLogger(max(matches, key=lambda p: p.stat().st_mtime))
    return TraceLogger(
        session_trace_path(
            surface,
            agent_name=agent_name,
            session_id=session_id,
            traces_root=root,
        )
    )


def relative_trace_name(
    trace_path: Path, *, traces_root: Path | None = None
) -> str | None:
    """Return a POSIX path relative to the traces root (for Web UI trace links), or None."""
    resolved = trace_path.resolve()
    roots: list[Path] = []
    if traces_root is not None:
        roots.append(traces_root.resolve())
    roots.append(default_traces_dir().resolve())
    roots.append((Path.cwd() / "traces").resolve())
    for root in roots:
        if resolved.is_relative_to(root):
            return resolved.relative_to(root).as_posix()
    return None


def find_latest_trace(traces_dir: Path | None = None) -> Path | None:
    """Return the most recently modified .jsonl trace file (including subfolders), or None."""
    candidates: list[Path] = []
    search_dirs = (
        [traces_dir]
        if traces_dir is not None
        else [default_traces_dir(), Path.cwd() / "traces"]
    )
    for directory in search_dirs:
        if not directory.is_dir():
            continue
        root = directory.resolve()
        for p in root.rglob("*.jsonl"):
            resolved = p.resolve()
            if resolved.is_relative_to(root) and resolved.is_file():
                candidates.append(resolved)
    if not candidates:
        return None
    return max(candidates, key=lambda p: p.stat().st_mtime)


class TraceLogger:
    """Append-only, secret-redacted JSONL trajectory logger (mode 0600)."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def _ensure_parent(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if os.name == "posix":
            try:
                traces_root = default_traces_dir().resolve()
                parent_resolved = self.path.parent.resolve()
                if parent_resolved == traces_root or parent_resolved.is_relative_to(
                    traces_root
                ):
                    traces_root.parent.chmod(stat.S_IRWXU)
                    traces_root.chmod(stat.S_IRWXU)
                    if parent_resolved != traces_root:
                        parent_resolved.chmod(stat.S_IRWXU)
            except OSError:
                pass

    def log_event(self, event: HarnessEvent) -> None:
        """Append one timestamped, secret-redacted event record as a JSON line."""
        self._ensure_parent()
        record = {
            "ts": datetime.now(UTC).isoformat(),
            "event_type": type(event).__name__,
            **redact_structure(event.model_dump()),
        }
        line = json.dumps(record, ensure_ascii=False) + "\n"
        is_new = not self.path.exists()
        if os.name == "posix":
            fd = os.open(
                self.path,
                os.O_WRONLY | os.O_CREAT | os.O_APPEND,
                stat.S_IRUSR | stat.S_IWUSR,
            )
            with os.fdopen(fd, "a", encoding="utf-8") as f:
                f.write(line)
            if is_new:
                try:
                    self.path.chmod(stat.S_IRUSR | stat.S_IWUSR)
                except OSError:
                    pass
        else:
            with self.path.open("a", encoding="utf-8") as f:
                f.write(line)
