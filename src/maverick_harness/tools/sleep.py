"""Built-in ``sleep`` tool for waiting on builds, servers, or polling loops (M39 Phase 4)."""

from __future__ import annotations

import asyncio
import logging
import math
import time
import tomllib
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from maverick_harness.harness.events import SleepFinished, SleepStarted
from maverick_harness.harness.interaction import ACTIVE_HUMAN_INPUT_BRIDGE
from maverick_harness.permissions.gate import ACTIVE_TOOL_CALL_ID
from maverick_harness.tools.web import clear_active_web_fetch_cache

logger = logging.getLogger(__name__)

DEFAULT_MAX_SLEEP_SECONDS = 300.0  # 5 minutes per call
DEFAULT_MAX_TURN_SLEEP_SECONDS = 600.0  # 10 minutes total per turn


@dataclass(frozen=True)
class SleepConfig:
    """Resolved per-call and per-turn sleep limits (in seconds)."""

    max_seconds: float = DEFAULT_MAX_SLEEP_SECONDS
    max_turn_seconds: float = DEFAULT_MAX_TURN_SLEEP_SECONDS


@dataclass
class SleepBudget:
    """Per-turn sleep budget tracker attached to the active turn bridge."""

    max_seconds: float = DEFAULT_MAX_SLEEP_SECONDS
    max_turn_seconds: float = DEFAULT_MAX_TURN_SLEEP_SECONDS
    spent_seconds: float = 0.0

    @property
    def remaining_turn_seconds(self) -> float:
        return max(0.0, self.max_turn_seconds - self.spent_seconds)


def _read_sleep_toml(path: Path) -> tuple[float | None, float | None]:
    if not path.is_file():
        return None, None
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        logger.warning("Ignoring invalid config file '%s': %s", path, exc)
        return None, None
    if not isinstance(data, dict):
        return None, None
    tbl = data.get("sleep")
    if not isinstance(tbl, dict):
        return None, None
    max_call: float | None = None
    max_turn: float | None = None
    raw_call = tbl.get("max_seconds")
    if isinstance(raw_call, (int, float)) and not isinstance(raw_call, bool):
        if raw_call > 0:
            max_call = float(raw_call)
        else:
            logger.warning("Ignoring non-positive [sleep].max_seconds in '%s'.", path)
    raw_turn = tbl.get("max_turn_seconds")
    if isinstance(raw_turn, (int, float)) and not isinstance(raw_turn, bool):
        if raw_turn > 0:
            max_turn = float(raw_turn)
        else:
            logger.warning(
                "Ignoring non-positive [sleep].max_turn_seconds in '%s'.", path
            )
    return max_call, max_turn


def load_sleep_config(
    workspace_root: Path | None = None,
    *,
    user_config_path: Path | None = None,
) -> SleepConfig:
    """Load ``[sleep]`` limits from user and project ``config.toml`` (project can only tighten)."""
    u_path = (
        user_config_path
        if user_config_path is not None
        else Path.home() / ".maverick" / "config.toml"
    )
    u_call, u_turn = _read_sleep_toml(u_path)
    max_call = u_call if u_call is not None else DEFAULT_MAX_SLEEP_SECONDS
    max_turn = u_turn if u_turn is not None else DEFAULT_MAX_TURN_SLEEP_SECONDS

    if workspace_root is not None:
        p_path = workspace_root.resolve() / ".maverick" / "config.toml"
        p_call, p_turn = _read_sleep_toml(p_path)
        if p_call is not None:
            max_call = min(max_call, p_call)
        if p_turn is not None:
            max_turn = min(max_turn, p_turn)

    max_call = min(max_call, max_turn)
    return SleepConfig(max_seconds=max_call, max_turn_seconds=max_turn)


def _format_secs(val: float) -> str:
    if abs(val - round(val)) < 1e-6:
        return f"{round(val)}s"
    return f"{val:.1f}s"


def make_sleep_tool(
    workspace_root: Path | None = None,
) -> Callable[..., Awaitable[str]]:
    """Create the built-in ``sleep(seconds, reason="")`` tool."""

    async def sleep(seconds: float, reason: str = "") -> str:
        """Pause briefly while waiting for a background build, server, or job.

        Prefer this tool over running ``sleep`` in ``run_bash``. It needs no
        approval and can be cancelled immediately with Stop.

        Args:
            seconds: How many seconds to wait (must be > 0; capped at the configured limit).
            reason: Optional short note explaining what you are waiting for.
        """
        if not isinstance(seconds, (int, float)) or isinstance(seconds, bool):
            return "Error: sleep requires a numeric seconds value."
        requested = float(seconds)
        if not math.isfinite(requested) or requested <= 0:
            return "Error: sleep requires a finite seconds value > 0."

        clean_reason = (reason or "").strip()[:200]
        call_id = ACTIVE_TOOL_CALL_ID.get()
        bridge = ACTIVE_HUMAN_INPUT_BRIDGE.get()
        agent_name = bridge.agent_name if bridge is not None else ""

        budget: Any = (
            getattr(bridge, "sleep_budget", None) if bridge is not None else None
        )
        if budget is None:
            cfg = load_sleep_config(workspace_root)
            budget = SleepBudget(
                max_seconds=cfg.max_seconds, max_turn_seconds=cfg.max_turn_seconds
            )

        remaining = budget.remaining_turn_seconds
        if remaining <= 0:
            return (
                f"Error: per-turn sleep limit ({_format_secs(budget.max_turn_seconds)}) "
                "reached. Check the current status or ask the user how to proceed."
            )

        effective = min(requested, budget.max_seconds, remaining)
        cap_notes: list[str] = []
        if requested > budget.max_seconds:
            cap_notes.append(
                f"capped to per-call limit {_format_secs(budget.max_seconds)}"
            )
        if min(requested, budget.max_seconds) > remaining:
            cap_notes.append(
                f"capped to remaining per-turn limit {_format_secs(remaining)}"
            )

        if bridge is not None:
            bridge.emit(
                SleepStarted(
                    seconds=effective,
                    requested_seconds=requested,
                    reason=clean_reason,
                    tool_call_id=call_id,
                    agent_name=agent_name,
                )
            )

        t0 = time.monotonic()
        try:
            await asyncio.sleep(effective)
        except asyncio.CancelledError:
            elapsed = max(0.0, time.monotonic() - t0)
            budget.spent_seconds += elapsed
            if bridge is not None:
                bridge.emit(
                    SleepFinished(
                        seconds_slept=round(elapsed, 2),
                        cancelled=True,
                        tool_call_id=call_id,
                        agent_name=agent_name,
                    )
                )
            raise

        budget.spent_seconds += effective
        clear_active_web_fetch_cache()
        if bridge is not None:
            bridge.emit(
                SleepFinished(
                    seconds_slept=round(effective, 2),
                    cancelled=False,
                    tool_call_id=call_id,
                    agent_name=agent_name,
                )
            )

        reason_part = f" ({clean_reason})" if clean_reason else ""
        cap_part = (
            f" [requested {_format_secs(requested)}; {'; '.join(cap_notes)}]"
            if cap_notes
            else ""
        )
        return f"Waited {_format_secs(effective)}{reason_part}.{cap_part}"

    return sleep
