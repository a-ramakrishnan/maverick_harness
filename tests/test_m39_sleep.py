"""Tests for M39 Phase 4 — sleep tool, config limits, cancellation, and polling loop exemption."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from pydantic_ai.messages import (
    ModelMessage,
    ModelResponse,
    TextPart,
    ToolCallPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel

from maverick_harness.agent.loop import CodingAgent
from maverick_harness.harness.events import (
    AssistantReply,
    RunError,
    SleepFinished,
    SleepStarted,
)
from maverick_harness.harness.loop_tracker import RepeatTracker
from maverick_harness.harness.runner import HarnessRunner
from maverick_harness.permissions.policy import PermissionPolicy
from maverick_harness.sandbox.local import LocalSandbox
from maverick_harness.tools.sleep import load_sleep_config


def _make_agent(
    tmp_path: Path,
    model: FunctionModel,
    *,
    read_only: bool = False,
) -> CodingAgent:
    policy = PermissionPolicy(mode="supervised", workspace_root=tmp_path)
    with patch("maverick_harness.agent.loop.create_model", return_value=model):
        return CodingAgent(
            model_spec="anthropic:claude-sonnet-5-5",
            read_only=read_only,
            policy=policy,
            approver=None,  # sleep must never ask for approval
            sandbox=LocalSandbox(workspace_root=tmp_path),
            workspace_root=tmp_path,
        )


def test_sleep_config_defaults_and_project_tighten_only(tmp_path: Path) -> None:
    user_cfg = tmp_path / "user_config.toml"
    proj_ws = tmp_path / "repo"
    (proj_ws / ".maverick").mkdir(parents=True)

    # Defaults: 5m per call, 10m per turn
    default_cfg = load_sleep_config(proj_ws, user_config_path=user_cfg)
    assert default_cfg.max_seconds == 300.0
    assert default_cfg.max_turn_seconds == 600.0

    # User config sets 120s per call, 240s per turn
    user_cfg.write_text("[sleep]\nmax_seconds = 120\nmax_turn_seconds = 240\n")
    cfg_user = load_sleep_config(proj_ws, user_config_path=user_cfg)
    assert cfg_user.max_seconds == 120.0
    assert cfg_user.max_turn_seconds == 240.0

    # Project tries to raise limits -> ignored (tighten-only)
    (proj_ws / ".maverick" / "config.toml").write_text(
        "[sleep]\nmax_seconds = 999\nmax_turn_seconds = 9999\n"
    )
    cfg_proj_looser = load_sleep_config(proj_ws, user_config_path=user_cfg)
    assert cfg_proj_looser.max_seconds == 120.0
    assert cfg_proj_looser.max_turn_seconds == 240.0

    # Project tightens limits -> applied
    (proj_ws / ".maverick" / "config.toml").write_text(
        "[sleep]\nmax_seconds = 30\nmax_turn_seconds = 90\n"
    )
    cfg_proj_tighter = load_sleep_config(proj_ws, user_config_path=user_cfg)
    assert cfg_proj_tighter.max_seconds == 30.0
    assert cfg_proj_tighter.max_turn_seconds == 90.0


def test_sleep_caps_long_wait_to_config_and_streams_events_without_approval(
    tmp_path: Path,
) -> None:
    (tmp_path / ".maverick").mkdir(parents=True)
    # Tight tiny limits so the test runs instantaneously
    (tmp_path / ".maverick" / "config.toml").write_text(
        "[sleep]\nmax_seconds = 0.05\nmax_turn_seconds = 0.08\n"
    )

    calls = 0
    seen_returns: list[str] = []

    def fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal calls
        calls += 1
        for m in messages:
            for p in getattr(m, "parts", ()):
                if getattr(p, "part_kind", "") == "tool-return":
                    seen_returns.append(str(p.content))
        if calls == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="sleep",
                        args={"seconds": 600, "reason": "waiting for build"},
                        tool_call_id="s1",
                    )
                ]
            )
        if calls == 2:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="sleep",
                        args={"seconds": 600, "reason": "second wait"},
                        tool_call_id="s2",
                    )
                ]
            )
        if calls == 3:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="sleep",
                        args={"seconds": 10},
                        tool_call_id="s3",
                    )
                ]
            )
        return ModelResponse(parts=[TextPart(content="Finished waiting")])

    async def _run() -> list[Any]:
        agent = _make_agent(tmp_path, FunctionModel(fn))
        # Even in plan mode + supervised + no approver, sleep needs no approval
        agent.policy.enter_plan_mode()
        runner = HarnessRunner(agent, verify_enabled=False)
        return [ev async for ev in runner.run_turn("Wait for build")]

    t0 = time.monotonic()
    events = asyncio.run(_run())
    elapsed = time.monotonic() - t0
    assert elapsed < 2.0

    started = [e for e in events if isinstance(e, SleepStarted)]
    finished = [e for e in events if isinstance(e, SleepFinished)]
    assert len(started) == 2
    assert started[0].seconds == pytest.approx(0.05)
    assert started[0].requested_seconds == pytest.approx(600.0)
    assert started[0].reason == "waiting for build"
    assert started[1].seconds == pytest.approx(0.03)
    assert len(finished) == 2
    assert all(not f.cancelled for f in finished)

    # Third sleep hit the per-turn limit
    assert any("per-turn sleep limit" in r for r in seen_returns)
    assert any(isinstance(e, AssistantReply) for e in events)


def test_sleep_stop_cancels_immediately_mid_wait(tmp_path: Path) -> None:
    calls = 0

    def fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal calls
        calls += 1
        if calls == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="sleep",
                        args={"seconds": 60, "reason": "long server boot"},
                        tool_call_id="s-cancel",
                    )
                ]
            )
        return ModelResponse(parts=[TextPart(content="Recovered after stop")])

    async def _run() -> list[Any]:
        agent = _make_agent(tmp_path, FunctionModel(fn))
        runner = HarnessRunner(agent, verify_enabled=False)
        started_ev = asyncio.Event()

        async def run_first() -> None:
            async for ev in runner.run_turn("Boot server"):
                if isinstance(ev, SleepStarted):
                    started_ev.set()

        t0 = time.monotonic()
        task = asyncio.create_task(run_first())
        await asyncio.wait_for(started_ev.wait(), timeout=3.0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert time.monotonic() - t0 < 2.0

        return [ev async for ev in runner.run_turn("Continue")]

    events2 = asyncio.run(_run())
    assert any(
        isinstance(e, AssistantReply) and "Recovered after stop" in e.text
        for e in events2
    )


def test_repeat_tracker_allows_six_polling_cycles_but_stops_repeated_sleeps() -> None:
    # 1. Six polling cycles (sleep -> identical check -> sleep -> identical check) must NOT stop!
    tracker = RepeatTracker()
    for _ in range(6):
        d_sleep = tracker.record_call("sleep", {"seconds": 10})
        assert d_sleep.action == "none"
        d_check = tracker.record_call("read_file", {"path": "status.txt"})
        assert d_check.action == "none"

    # 2. Repeated sleeps alone with nothing between them MUST trigger note then stop!
    tracker2 = RepeatTracker()
    assert tracker2.record_call("sleep", {"seconds": 5}).action == "none"
    assert tracker2.record_call("sleep", {"seconds": 5}).action == "none"
    assert tracker2.record_call("sleep", {"seconds": 5}).action == "note"
    assert tracker2.record_call("sleep", {"seconds": 5}).action == "stop"


def test_polling_six_times_in_runner_not_stopped_and_consecutive_sleeps_stopped(
    tmp_path: Path,
) -> None:
    (tmp_path / "status.txt").write_text("building\n", encoding="utf-8")

    # Part A: 6 polling cycles (sleep + identical read_file) finish cleanly without doom loop
    step = 0

    def poll_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal step
        step += 1
        if step <= 12:
            if step % 2 == 1:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="sleep",
                            args={"seconds": 0.005, "reason": "poll"},
                            tool_call_id=f"ps-{step}",
                        )
                    ]
                )
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="read_file",
                        args={"path": "status.txt"},
                        tool_call_id=f"pr-{step}",
                    )
                ]
            )
        return ModelResponse(parts=[TextPart(content="Polled 6 times and finished!")])

    async def _run_poll() -> list[Any]:
        agent = _make_agent(tmp_path, FunctionModel(poll_fn))
        runner = HarnessRunner(agent, verify_enabled=False)
        return [ev async for ev in runner.run_turn("Poll build")]

    poll_events = asyncio.run(_run_poll())
    assert not any(isinstance(e, RunError) for e in poll_events)
    assert any(
        isinstance(e, AssistantReply) and "Polled 6 times" in e.text
        for e in poll_events
    )

    # Part B: 4 consecutive sleeps with nothing between them -> stopped as doom_loop
    sleep_step = 0

    def stuck_sleep_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal sleep_step
        sleep_step += 1
        if sleep_step <= 5:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="sleep",
                        args={"seconds": 0.005},
                        tool_call_id=f"ss-{sleep_step}",
                    )
                ]
            )
        return ModelResponse(parts=[TextPart(content="Summary of stuck sleeps")])

    async def _run_stuck() -> list[Any]:
        agent = _make_agent(tmp_path, FunctionModel(stuck_sleep_fn))
        runner = HarnessRunner(agent, verify_enabled=False)
        return [ev async for ev in runner.run_turn("Sleep forever")]

    stuck_events = asyncio.run(_run_stuck())
    assert any(isinstance(e, RunError) and e.kind == "doom_loop" for e in stuck_events)


def test_f92_sleep_rejects_nan_and_inf(tmp_path: Path) -> None:
    """F92: sleep must reject NaN and +/-Infinity with a clear validation error."""
    from maverick_harness.tools.sleep import make_sleep_tool

    sleep_fn = make_sleep_tool(tmp_path)

    async def _run() -> list[str]:
        return [
            await sleep_fn(float("nan")),
            await sleep_fn(float("inf")),
            await sleep_fn(float("-inf")),
            await sleep_fn(0.0),
            await sleep_fn(-5.0),
        ]

    results = asyncio.run(_run())
    for res in results:
        assert res.startswith("Error:")
        assert "finite" in res.lower()
