import json
import os
import stat
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from maverick_harness.agent.factory import default_traces_dir
from maverick_harness.context.compaction import redact_secrets
from maverick_harness.harness.events import HarnessEvent


def _redact_value(val: Any) -> Any:
    if isinstance(val, str):
        return redact_secrets(val)
    if isinstance(val, list):
        return [_redact_value(v) for v in val]
    if isinstance(val, dict):
        return {k: _redact_value(v) for k, v in val.items()}
    return val


def default_trace_path(agent_name: str = "build") -> Path:
    """Build a local-time timestamped default trace path under ~/.maverick/traces/."""
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    safe_agent = "".join(c if c.isalnum() or c in "-_" else "_" for c in agent_name)
    return default_traces_dir() / f"{stamp}-{safe_agent}.jsonl"


def find_latest_trace(traces_dir: Path | None = None) -> Path | None:
    """Return the most recently modified .jsonl trace file, or None if none exist."""
    candidates: list[Path] = []
    search_dirs = (
        [traces_dir]
        if traces_dir is not None
        else [default_traces_dir(), Path.cwd() / "traces"]
    )
    for directory in search_dirs:
        if directory.is_dir():
            candidates.extend(directory.glob("*.jsonl"))
    if not candidates:
        return None
    return max(candidates, key=lambda p: p.stat().st_mtime)


class TraceLogger:
    """Append-only, secret-redacted JSONL trajectory logger (mode 0600)."""

    def __init__(self, path: Path) -> None:
        self.path = path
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
            except OSError:
                pass

    def log_event(self, event: HarnessEvent) -> None:
        """Append one timestamped, secret-redacted event record as a JSON line."""
        record = {
            "ts": datetime.now(UTC).isoformat(),
            "event_type": type(event).__name__,
            **_redact_value(event.model_dump()),
        }
        is_new = not self.path.exists()
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        if is_new and os.name == "posix":
            try:
                self.path.chmod(stat.S_IRUSR | stat.S_IWUSR)
            except OSError:
                pass
