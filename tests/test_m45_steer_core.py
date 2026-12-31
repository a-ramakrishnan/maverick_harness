"""Tests for M45 Phase 1: mid-turn non-cancelling steer in HarnessRunner."""

from __future__ import annotations

import asyncio
import threading
import time
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from pydantic_ai.exceptions import ContentFilterError
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel

from maverick_harness.agent.factory import ModelPool
from maverick_harness.agent.loop import CodingAgent
from maverick_harness.agent.pydantic_adapter import from_pydantic_messages
from maverick_harness.agent.routing import ModelsConfig
from maverick_harness.context.compaction import compact_messages, is_date_note
from maverick_harness.harness.events import (
    AssistantReply,
    ModelSwitch,
    RepeatedCall,
    RunError,
    SteerDelivered,
    SteerQueued,
    VerifyFinished,
)
from maverick_harness.harness.interaction import HumanInputRequest, HumanInputResponse
from maverick_harness.harness.runner import HarnessRunner
from maverick_harness.permissions.policy import PermissionMode, build_policy
from maverick_harness.sandbox.local import LocalSandbox


def _make_agent(
    tmp_path: Path,
    model: FunctionModel,
    *,
    mode: PermissionMode = "full_access",
    approver: Any = None,
    model_spec: str = "anthropic:claude-sonnet-5-5",
    context_window: int | None = None,
) -> CodingAgent:
    policy = build_policy(
        mode=mode,
        workspace_root=tmp_path,
        load_user_file=False,
        load_plugins=False,
    )
    with patch("maverick_harness.agent.loop.create_model", return_value=model):
        return CodingAgent(
            model_spec=model_spec,
            policy=policy,
            approver=approver,
            sandbox=LocalSandbox(workspace_root=tmp_path),
            workspace_root=tmp_path,
            context_window=context_window,
        )


def _user_texts(messages: list[ModelMessage]) -> list[str]:
    out: list[str] = []
    for msg in messages:
        if isinstance(msg, ModelRequest):
            for part in msg.parts:
                if (
                    isinstance(part, UserPromptPart)
                    and isinstance(part.content, str)
                    and not is_date_note(part.content)
                ):
                    out.append(part.content)
    return out


def test_steer_during_long_command_keeps_running_and_delivers_at_next_step(
    tmp_path: Path,
) -> None:
    """Steer during a long run_bash must NOT cancel it; Mel sees steer on the next step."""
    marker = tmp_path / "finished.txt"
    started_marker = tmp_path / "started.txt"
    seen_prompts: list[list[str]] = []
    step = 0

    def model_fn(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal step
        step += 1
        seen_prompts.append(_user_texts(messages))
        if step == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="run_bash",
                        args={
                            "command": (
                                f"echo started > {started_marker} && "
                                f"sleep 0.25 && echo ok > {marker}"
                            )
                        },
                        tool_call_id="bash-slow",
                    )
                ]
            )
        return ModelResponse(parts=[TextPart(content="Steered cleanly after bash.")])

    async def _run() -> list[Any]:
        agent = _make_agent(tmp_path, FunctionModel(model_fn))
        runner = HarnessRunner(agent, verify_enabled=False)
        events: list[Any] = []

        async def _steer_mid_cmd() -> None:
            deadline = time.monotonic() + 5.0
            while not started_marker.exists():
                assert time.monotonic() < deadline
                await asyncio.sleep(0.01)
            st = runner.steer("Also include unit tests")
            assert st is not None

        steer_task = asyncio.create_task(_steer_mid_cmd())
        async for ev in runner.run_turn("Run the build"):
            events.append(ev)
        await steer_task
        return events

    events = asyncio.run(_run())
    assert marker.read_text(encoding="utf-8").strip() == "ok"
    assert sum(isinstance(e, SteerQueued) for e in events) == 1
    assert sum(isinstance(e, SteerDelivered) for e in events) == 1
    assert not any(isinstance(e, RunError) for e in events)
    replies = [e for e in events if isinstance(e, AssistantReply)]
    assert len(replies) == 1
    assert replies[0].text == "Steered cleanly after bash."
    assert len(seen_prompts) == 2
    assert seen_prompts[1].count("Also include unit tests") == 1


def test_steer_at_last_moment_delivered_exactly_once(tmp_path: Path) -> None:
    """A steer arriving right as the model produces its final answer is delivered once."""
    seen_by_step: list[list[str]] = []
    step = 0
    runner_holder: list[HarnessRunner] = []

    def model_fn(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal step
        step += 1
        seen_by_step.append(_user_texts(messages))
        if step == 1:
            # Steer arrives right as step 1 returns its final text response!
            assert (
                runner_holder[0].steer("One more detail before finishing") is not None
            )
            return ModelResponse(parts=[TextPart(content="First draft done.")])
        return ModelResponse(parts=[TextPart(content="Final reply with detail.")])

    async def _run() -> list[Any]:
        agent = _make_agent(tmp_path, FunctionModel(model_fn))
        runner = HarnessRunner(agent, verify_enabled=False)
        runner_holder.append(runner)
        return [ev async for ev in runner.run_turn("Start task")]

    events = asyncio.run(_run())
    assert sum(isinstance(e, SteerDelivered) for e in events) == 1
    assert len(seen_by_step) == 2
    assert seen_by_step[1].count("One more detail before finishing") == 1
    replies = [e for e in events if isinstance(e, AssistantReply)]
    assert len(replies) == 1
    assert replies[0].text == "Final reply with detail."


def test_steer_survives_model_fallback_and_delivered_once(tmp_path: Path) -> None:
    """A waiting steer must survive a 5xx model fallback and be seen exactly once."""
    seen_on_fallback: list[list[str]] = []
    runner_holder: list[HarnessRunner] = []
    step = 0

    def primary_fn(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal step
        step += 1
        if step == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="read_file",
                        args={"path": "hello.txt"},
                        tool_call_id="r1",
                    )
                ]
            )
        # Steer arrives right before primary fails with 503
        runner_holder[0].steer("Use concise output on fallback")
        raise RuntimeError("HTTP 503 Service Unavailable")

    def fallback_fn(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        seen_on_fallback.append(_user_texts(messages))
        return ModelResponse(parts=[TextPart(content="Fallback handled steer.")])

    (tmp_path / "hello.txt").write_text("hi\n", encoding="utf-8")
    (tmp_path / ".maverick").mkdir(exist_ok=True)
    (tmp_path / ".maverick" / "config.toml").write_text(
        '[models]\nfallback = ["openai:gpt-6.1-terra"]\n', encoding="utf-8"
    )

    pool = ModelPool(
        models_by_provider={
            "anthropic": ["anthropic:claude-sonnet-5-5"],
            "openai": ["openai:gpt-6.1-terra"],
        },
        unavailable_providers={},
    )

    def _create_model(spec: str, **_kwargs: Any) -> FunctionModel:
        if "openai" in spec:
            return FunctionModel(fallback_fn)
        return FunctionModel(primary_fn)

    async def _run() -> list[Any]:
        with (
            patch(
                "maverick_harness.agent.loop.create_model", side_effect=_create_model
            ),
            patch(
                "maverick_harness.harness.runner.build_model_pool", return_value=pool
            ),
            patch(
                "maverick_harness.harness.runner.load_models_config",
                return_value=ModelsConfig(fallback=("openai:gpt-6.1-terra",)),
            ),
        ):
            agent = CodingAgent(
                model_spec="anthropic:claude-sonnet-5-5",
                policy=build_policy(
                    mode="full_access",
                    workspace_root=tmp_path,
                    load_user_file=False,
                    load_plugins=False,
                ),
                sandbox=LocalSandbox(workspace_root=tmp_path),
                workspace_root=tmp_path,
            )
            runner = HarnessRunner(agent, verify_enabled=False)
            runner_holder.append(runner)
            return [ev async for ev in runner.run_turn("Read hello.txt")]

    events = asyncio.run(_run())
    assert any(isinstance(e, ModelSwitch) and e.reason == "fallback" for e in events)
    assert len(seen_on_fallback) == 1
    assert seen_on_fallback[0].count("Use concise output on fallback") == 1
    assert sum(isinstance(e, SteerDelivered) for e in events) == 1


def test_steer_survives_failed_verify_and_late_verify_arrival(tmp_path: Path) -> None:
    """A steer arriving during a verify run must survive into the next model step (once)."""
    flag_file = tmp_path / "ok.flag"
    verify_started = tmp_path / "v_started.txt"
    seen_texts: list[list[str]] = []
    step = 0

    def model_fn(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal step
        step += 1
        seen_texts.append(_user_texts(messages))
        if step == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="write_file",
                        args={"path": "code.txt", "content": "v1\n"},
                        tool_call_id="w1",
                    )
                ]
            )
        if step == 2:
            return ModelResponse(parts=[TextPart(content="Wrote v1.")])
        if step == 3:
            flag_file.write_text("pass\n", encoding="utf-8")
            return ModelResponse(
                parts=[TextPart(content="Fixed after verify + steer.")]
            )
        return ModelResponse(parts=[TextPart(content="Done.")])

    verify_cmd = (
        f'python3 -c "import pathlib, time; '
        f"pathlib.Path('{verify_started}').write_text('1'); "
        f"time.sleep(0.2); "
        f"raise SystemExit(0 if pathlib.Path('{flag_file}').exists() else 1)\""
    )

    async def _run() -> list[Any]:
        agent = _make_agent(tmp_path, FunctionModel(model_fn))
        runner = HarnessRunner(
            agent, verify_enabled=True, verify_command=verify_cmd, verify_source="flag"
        )

        async def _send_during_verify() -> None:
            deadline = time.monotonic() + 5.0
            while not verify_started.exists():
                assert time.monotonic() < deadline
                await asyncio.sleep(0.01)
            assert runner.steer("Steer during failing verify") is not None

        t = asyncio.create_task(_send_during_verify())
        evs = [ev async for ev in runner.run_turn("Write code")]
        await t
        return evs

    events = asyncio.run(_run())
    assert any(isinstance(e, VerifyFinished) and e.status == "failed" for e in events)
    assert any(isinstance(e, VerifyFinished) and e.status == "passed" for e in events)
    assert sum(isinstance(e, SteerDelivered) for e in events) == 1
    assert seen_texts[2].count("Steer during failing verify") == 1


def test_steer_survives_context_upgrade_and_compaction_summary(tmp_path: Path) -> None:
    """A delivered steer survives context upgrade and appears in compaction summaries."""
    seen_on_big: list[list[str]] = []
    runner_holder: list[HarnessRunner] = []
    step = 0

    def small_fn(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal step
        step += 1
        if step == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="read_file",
                        args={"path": "big.txt"},
                        tool_call_id="r-big",
                    )
                ]
            )
        return ModelResponse(parts=[TextPart(content="small done")])

    def big_fn(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        seen_on_big.append(_user_texts(messages))
        return ModelResponse(parts=[TextPart(content="Big model saw steer.")])

    # Large file pushes context past the small model's window
    (tmp_path / "big.txt").write_text(("x" * 200 + "\n") * 250, encoding="utf-8")
    (tmp_path / ".maverick").mkdir(exist_ok=True)
    (tmp_path / ".maverick" / "config.toml").write_text(
        '[models]\nfallback = ["anthropic:claude-sonnet-5-5"]\n', encoding="utf-8"
    )

    pool = ModelPool(
        models_by_provider={
            "ollama": ["ollama:qwen3.5:4b"],
            "anthropic": ["anthropic:claude-sonnet-5-5"],
        },
        unavailable_providers={},
    )

    def _create_model(spec: str, **_kwargs: Any) -> FunctionModel:
        if "sonnet" in spec:
            return FunctionModel(big_fn)
        return FunctionModel(small_fn)

    async def _run() -> tuple[list[Any], CodingAgent]:
        with (
            patch(
                "maverick_harness.agent.loop.create_model", side_effect=_create_model
            ),
            patch(
                "maverick_harness.harness.runner.build_model_pool", return_value=pool
            ),
            patch(
                "maverick_harness.harness.runner.load_models_config",
                return_value=ModelsConfig(fallback=("anthropic:claude-sonnet-5-5",)),
            ),
        ):
            agent = CodingAgent(
                model_spec="ollama:qwen3.5:4b",
                policy=build_policy(
                    mode="full_access",
                    workspace_root=tmp_path,
                    load_user_file=False,
                    load_plugins=False,
                ),
                sandbox=LocalSandbox(workspace_root=tmp_path),
                workspace_root=tmp_path,
            )
            # Start at ~20K tokens (< 24K threshold on 32K window); read_file pushes past 24K!
            agent.message_history = [
                ModelRequest(parts=[UserPromptPart(content="M" * 40_000)]),
                ModelResponse(parts=[TextPart(content="N" * 40_000)]),
            ]
            runner = HarnessRunner(agent, verify_enabled=False)
            runner_holder.append(runner)
            events: list[Any] = []
            async for ev in runner.run_turn("Inspect big.txt"):
                events.append(ev)
                if (
                    getattr(ev, "tool_name", "") == "read_file"
                    and type(ev).__name__ == "ToolCallStarted"
                ):
                    runner.steer("Summarize big.txt in 2 bullets")
            return events, agent

    events, agent = asyncio.run(_run())
    assert any(
        isinstance(e, ModelSwitch) and e.reason == "context_window" for e in events
    )
    assert len(seen_on_big) == 1
    assert seen_on_big[0].count("Summarize big.txt in 2 bullets") == 1
    assert sum(isinstance(e, SteerDelivered) for e in events) == 1

    # Compaction counts delivered steer as a real user request in summary sections
    transcript = from_pydantic_messages(agent.message_history)
    compacted = compact_messages(transcript, keep_recent=1)
    summary_text = str(compacted[0].parts[0].content)
    assert "Summarize big.txt in 2 bullets" in summary_text


def test_steer_resets_repeat_tracker_so_fourth_call_is_not_doom_loop(
    tmp_path: Path,
) -> None:
    """Delivering a steer resets the repeated-call counter."""
    (tmp_path / "a.txt").write_text("hello\n", encoding="utf-8")
    step = 0
    runner_holder: list[HarnessRunner] = []

    def model_fn(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal step
        step += 1
        if step <= 4:
            if step == 4:
                # 3rd read already triggered the repeat note; steer now resets counter
                # so this 4th identical call is NOT stopped as a doom loop.
                runner_holder[0].steer("Check a.txt one more time now")
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="read_file",
                        args={"path": "a.txt"},
                        tool_call_id=f"r-{step}",
                    )
                ]
            )
        return ModelResponse(parts=[TextPart(content="Completed 4 reads after steer.")])

    async def _run() -> list[Any]:
        agent = _make_agent(tmp_path, FunctionModel(model_fn))
        runner = HarnessRunner(agent, verify_enabled=False)
        runner_holder.append(runner)
        return [ev async for ev in runner.run_turn("Read a.txt")]

    events = asyncio.run(_run())
    assert any(isinstance(e, RepeatedCall) and e.action == "noted" for e in events)
    assert not any(isinstance(e, RunError) and e.kind == "doom_loop" for e in events)
    assert any(isinstance(e, SteerDelivered) for e in events)
    assert any(
        isinstance(e, AssistantReply) and "Completed 4 reads" in e.text for e in events
    )


def test_steer_during_open_question_and_approval_does_not_answer_them(
    tmp_path: Path,
) -> None:
    """A steer sent while a question or approval is open never answers it; arrives afterwards."""
    seen_after_question: list[str] = []
    seen_after_approval: list[str] = []
    step = 0
    question_opened = asyncio.Event()
    release_question = asyncio.Event()
    approval_opened = asyncio.Event()
    release_approval = asyncio.Event()

    def model_fn(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal step
        step += 1
        if step == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="ask_user",
                        args={
                            "question": "Which DB?",
                            "options": ["SQLite", "Postgres"],
                        },
                        tool_call_id="q1",
                    )
                ]
            )
        if step == 2:
            seen_after_question.extend(_user_texts(messages))
            # Check tool return received the real question answer, not the steer
            rets = [
                str(p.content)
                for m in messages
                if isinstance(m, ModelRequest)
                for p in m.parts
                if isinstance(p, ToolReturnPart) and p.tool_call_id == "q1"
            ]
            assert any("SQLite" in r for r in rets)
            assert not any("Steer while asking" in r for r in rets)
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="write_file",
                        args={"path": "out.txt", "content": "db=sqlite\n"},
                        tool_call_id="w1",
                    )
                ]
            )
        seen_after_approval.extend(_user_texts(messages))
        return ModelResponse(
            parts=[TextPart(content="Both steers arrived after prompts.")]
        )

    async def input_handler(_req: HumanInputRequest) -> HumanInputResponse:
        question_opened.set()
        await release_question.wait()
        return HumanInputResponse(
            answer="SQLite", selected_option="SQLite", answered_by="user_terminal"
        )

    async def async_approver(_tool: str, _args: dict[str, Any], **_kw: Any) -> bool:
        approval_opened.set()
        await release_approval.wait()
        return True

    async def _run() -> list[Any]:
        agent = _make_agent(
            tmp_path,
            FunctionModel(model_fn),
            mode="supervised",
            approver=async_approver,
        )
        runner = HarnessRunner(
            agent, verify_enabled=False, human_input_handler=input_handler
        )

        async def _drive_steers() -> None:
            await asyncio.wait_for(question_opened.wait(), timeout=5.0)
            assert runner.steer("Steer while asking") is not None
            release_question.set()

            await asyncio.wait_for(approval_opened.wait(), timeout=5.0)
            assert runner.steer("Steer while approving") is not None
            release_approval.set()

        driver = asyncio.create_task(_drive_steers())
        evs = [ev async for ev in runner.run_turn("Set up DB")]
        await driver
        return evs

    events = asyncio.run(_run())
    assert "Steer while asking" in seen_after_question
    assert "Steer while approving" in seen_after_approval
    assert (tmp_path / "out.txt").read_text(encoding="utf-8") == "db=sqlite\n"
    assert sum(isinstance(e, SteerDelivered) for e in events) == 2


def test_drain_undelivered_steers_on_cancel_returns_order_and_runs_nothing(
    tmp_path: Path,
) -> None:
    """Cancelling a turn returns undelivered steers in FIFO order and runs nothing."""
    block_started = threading.Event()
    release_block = threading.Event()

    def model_fn(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="run_bash",
                    args={"command": "sleep 5"},
                    tool_call_id="slow-1",
                )
            ]
        )

    async def _run() -> list[str]:
        agent = _make_agent(tmp_path, FunctionModel(model_fn))
        runner = HarnessRunner(agent, verify_enabled=False)

        async def _consume() -> None:
            async for ev in runner.run_turn("Run slow"):
                if type(ev).__name__ == "ToolCallStarted":
                    block_started.set()

        turn_task = asyncio.create_task(_consume())
        deadline = time.monotonic() + 5.0
        while not block_started.is_set():
            assert time.monotonic() < deadline
            await asyncio.sleep(0.01)

        runner.steer("first steer")
        runner.steer("second steer")
        returned = runner.drain_undelivered_steers()
        turn_task.cancel()
        try:
            await turn_task
        except asyncio.CancelledError:
            pass
        release_block.set()
        return returned

    returned = asyncio.run(_run())
    assert returned == ["first steer", "second steer"]


def test_steer_remains_recoverable_after_model_error(tmp_path: Path) -> None:
    """If the model request containing a drained steer errors, drain_undelivered_steers still recovers it."""
    calls = 0

    def model_fn(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal calls
        calls += 1
        if calls == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="run_bash",
                        args={"command": "sleep 0.25 && echo ok"},
                        tool_call_id="b1",
                    )
                ]
            )
        # Step 2 receives the steer in messages and fails before responding.
        raise RuntimeError("upstream model failure")

    async def _run() -> tuple[list[Any], list[str], bool]:
        agent = _make_agent(tmp_path, FunctionModel(model_fn))
        runner = HarnessRunner(agent, verify_enabled=False)
        events: list[Any] = []
        active_at_error = True
        async for ev in runner.run_turn("Start work"):
            events.append(ev)
            if type(ev).__name__ == "ToolCallStarted":
                assert runner.steer("recover me after error") is not None
            if type(ev).__name__ == "RunError":
                active_at_error = runner.turn_active
        return events, runner.drain_undelivered_steers(), active_at_error

    events, recovered, active_at_error = asyncio.run(_run())
    assert any(type(e).__name__ == "RunError" for e in events)
    assert active_at_error is False
    assert recovered == ["recover me after error"]


def test_steer_remains_recoverable_after_max_steps_error(tmp_path: Path) -> None:
    """When a turn hits max_steps while a steer is waiting, the steer is recoverable."""

    def model_fn(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="run_bash",
                    args={"command": "sleep 0.2 && echo step1"},
                    tool_call_id="s1",
                )
            ]
        )

    async def _run() -> tuple[list[Any], list[str]]:
        agent = _make_agent(tmp_path, FunctionModel(model_fn))
        agent.max_steps = 1
        runner = HarnessRunner(agent, verify_enabled=False)
        events: list[Any] = []
        async for ev in runner.run_turn("Only one step"):
            events.append(ev)
            if type(ev).__name__ == "ToolCallStarted":
                assert runner.steer("recover on step limit") is not None
        return events, runner.drain_undelivered_steers()

    events, recovered = asyncio.run(_run())
    errs = [e for e in events if type(e).__name__ == "RunError"]
    assert errs and errs[0].kind == "max_steps"
    assert recovered == ["recover on step limit"]


def test_runner_stops_accepting_steers_before_final_reply(tmp_path: Path) -> None:
    """Once the final AssistantReply is yielded, runner.steer() must return None instead of accepting and losing it."""

    def model_fn(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart(content="All done.")])

    async def _run() -> tuple[bool, Any, list[str]]:
        agent = _make_agent(tmp_path, FunctionModel(model_fn))
        runner = HarnessRunner(agent, verify_enabled=False)
        active_on_reply = True
        late_result: Any = "unset"
        async for ev in runner.run_turn("Quick turn"):
            if isinstance(ev, AssistantReply):
                active_on_reply = runner.turn_active
                late_result = runner.steer("arrived with final reply")
        return active_on_reply, late_result, runner.drain_undelivered_steers()

    active_on_reply, late_result, leftover = asyncio.run(_run())
    assert active_on_reply is False
    assert late_result is None
    assert leftover == []


def _user_prompt_texts(messages: list[ModelMessage]) -> list[str]:
    out: list[str] = []
    for msg in messages:
        if isinstance(msg, ModelRequest):
            for part in msg.parts:
                if (
                    isinstance(part, UserPromptPart)
                    and isinstance(part.content, str)
                    and not is_date_note(part.content)
                ):
                    out.append(part.content)
    return out


@pytest.mark.parametrize("drain_before_cancel", [False, True])
def test_drain_strips_unanswered_steer_on_cancel_mid_request_and_keeps_earlier_identical(
    tmp_path: Path, drain_before_cancel: bool
) -> None:
    """Cancelling while the model is reading a steer must strip that steer from saved history
    (whether drained before or after cancel) while preserving an identical earlier message."""
    in_step2 = asyncio.Event()
    turn2_step = 0
    seen_on_turn3: list[str] = []

    async def model_fn(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal turn2_step
        prompts = _user_prompt_texts(messages)
        if prompts == ["repeat me"]:
            return ModelResponse(parts=[TextPart(content="Turn 1 done.")])
        if prompts[-1] == "Turn 3 new question":
            seen_on_turn3.extend(prompts)
            return ModelResponse(parts=[TextPart(content="Turn 3 done.")])
        turn2_step += 1
        if turn2_step == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="run_bash",
                        args={"command": "sleep 0.2 && echo ok"},
                        tool_call_id="c1",
                    )
                ]
            )
        in_step2.set()
        await asyncio.sleep(10)
        return ModelResponse(parts=[TextPart(content="unreachable")])

    async def _run() -> tuple[list[str], list[str]]:
        agent = _make_agent(tmp_path, FunctionModel(model_fn))
        runner = HarnessRunner(agent, verify_enabled=False)

        # Turn 1: earlier message with identical text "repeat me"
        _ = [ev async for ev in runner.run_turn("repeat me")]

        # Turn 2: steer "repeat me", let model start reading it, then cancel
        async def _consume_t2() -> None:
            async for ev in runner.run_turn("Start turn 2"):
                if type(ev).__name__ == "ToolCallStarted":
                    assert runner.steer("repeat me") is not None

        t2 = asyncio.create_task(_consume_t2())
        await asyncio.wait_for(in_step2.wait(), timeout=5.0)
        if drain_before_cancel:
            returned = runner.drain_undelivered_steers()
            t2.cancel()
            try:
                await t2
            except asyncio.CancelledError:
                pass
        else:
            t2.cancel()
            try:
                await t2
            except asyncio.CancelledError:
                pass
            returned = runner.drain_undelivered_steers()

        history_prompts_after_cancel = _user_prompt_texts(agent.message_history)
        _ = [ev async for ev in runner.run_turn("Turn 3 new question")]
        return returned, history_prompts_after_cancel

    returned, hist_prompts = asyncio.run(_run())
    assert returned == ["repeat me"]
    # Earlier Turn 1 "repeat me" stays; cancelled Turn 2 steer "repeat me" was removed
    assert hist_prompts.count("repeat me") == 1
    assert seen_on_turn3.count("repeat me") == 1
    assert seen_on_turn3[-1] == "Turn 3 new question"


def test_drain_strips_verify_steer_from_history_when_followup_model_fails(
    tmp_path: Path,
) -> None:
    """A steer arriving during verify that fails on the follow-up model call is returned
    by drain_undelivered_steers() AND removed from saved history (never both)."""
    verify_started = tmp_path / "verify_started"
    calls = 0

    def model_fn(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal calls
        calls += 1
        if calls == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="write_file",
                        args={"path": "app.py", "content": "x = 1\n"},
                        tool_call_id="w1",
                    )
                ]
            )
        if calls == 2:
            return ModelResponse(parts=[TextPart(content="Edited app.py.")])
        # Step 3 is the follow-up run for the verify steer; simulate a model error
        raise RuntimeError("model failed on verify steer")

    async def _run() -> tuple[list[Any], list[str], list[str]]:
        agent = _make_agent(tmp_path, FunctionModel(model_fn))
        runner = HarnessRunner(
            agent,
            verify_enabled=True,
            verify_command=f"echo go > {verify_started} && sleep 0.3 && echo pass",
        )
        events: list[Any] = []

        async def _consume() -> None:
            async for ev in runner.run_turn("Edit app.py"):
                events.append(ev)

        task = asyncio.create_task(_consume())
        deadline = time.monotonic() + 5.0
        while not verify_started.exists():
            assert time.monotonic() < deadline
            await asyncio.sleep(0.01)

        assert runner.steer("also add unit tests") is not None
        await task
        returned = runner.drain_undelivered_steers()
        hist_prompts = _user_prompt_texts(agent.message_history)
        return events, returned, hist_prompts

    events, returned, hist_prompts = asyncio.run(_run())
    assert any(type(e).__name__ == "RunError" for e in events)
    assert returned == ["also add unit tests"]
    assert "also add unit tests" not in hist_prompts


def test_f97_provider_error_on_third_request_preserves_prompt_and_finished_work_for_continue(
    tmp_path: Path,
) -> None:
    """F97: a provider error on request 3 must keep the original prompt and finished tool work
    in history so a follow-up 'continue' turn has full context."""
    calls = 0
    seen_on_continue: list[ModelMessage] = []

    def model_fn(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal calls
        calls += 1
        if calls == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="write_file",
                        args={"path": "step1.txt", "content": "one\n"},
                        tool_call_id="f97-1",
                    )
                ]
            )
        if calls == 2:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="write_file",
                        args={"path": "step2.txt", "content": "two\n"},
                        tool_call_id="f97-2",
                    )
                ]
            )
        if calls == 3:
            raise RuntimeError("503 upstream provider error")
        seen_on_continue.extend(messages)
        return ModelResponse(parts=[TextPart(content="Continued and finished.")])

    async def _run() -> tuple[list[Any], list[ModelMessage], list[Any]]:
        agent = _make_agent(tmp_path, FunctionModel(model_fn))
        runner = HarnessRunner(agent, verify_enabled=False)
        t1_events = [ev async for ev in runner.run_turn("Create step1 and step2")]
        saved_after_error = list(agent.message_history)
        t2_events = [ev async for ev in runner.run_turn("continue")]
        return t1_events, saved_after_error, t2_events

    t1_events, saved_after_error, t2_events = asyncio.run(_run())
    assert any(isinstance(e, RunError) for e in t1_events)
    assert len(saved_after_error) > 0
    assert "Create step1 and step2" in _user_prompt_texts(saved_after_error)

    tool_returns = [
        p.tool_call_id
        for m in saved_after_error
        if isinstance(m, ModelRequest)
        for p in m.parts
        if isinstance(p, ToolReturnPart)
    ]
    assert "f97-1" in tool_returns
    assert "f97-2" in tool_returns

    # Follow-up "continue" turn sees both the original prompt and the completed tool work
    assert "Create step1 and step2" in _user_prompt_texts(seen_on_continue)
    assert "continue" in _user_prompt_texts(seen_on_continue)
    replies = [e for e in t2_events if isinstance(e, AssistantReply)]
    assert replies and replies[-1].text == "Continued and finished."


def test_f97_max_steps_error_preserves_completed_steps_and_strips_drained_steer(
    tmp_path: Path,
) -> None:
    """F97 + M45: hitting max_steps preserves completed tool work while still stripping
    a drained unanswered steer from saved history."""
    calls = 0

    def model_fn(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal calls
        calls += 1
        if calls == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="write_file",
                        args={"path": "part1.txt", "content": "ok\n"},
                        tool_call_id="ms-1",
                    )
                ]
            )
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="run_bash",
                    args={"command": "sleep 0.15 && echo done_step2"},
                    tool_call_id="ms-2",
                )
            ]
        )

    async def _run() -> tuple[list[Any], list[str], list[ModelMessage]]:
        agent = _make_agent(tmp_path, FunctionModel(model_fn))
        agent.max_steps = 2
        runner = HarnessRunner(agent, verify_enabled=False)
        events: list[Any] = []
        async for ev in runner.run_turn("Do two steps"):
            events.append(ev)
            if type(ev).__name__ == "ToolCallStarted" and ev.tool_name == "run_bash":
                assert runner.steer("extra detail on step 3") is not None
        returned = runner.drain_undelivered_steers()
        return events, returned, list(agent.message_history)

    events, returned, history = asyncio.run(_run())
    errs = [e for e in events if isinstance(e, RunError)]
    assert errs and errs[0].kind == "max_steps"
    assert returned == ["extra detail on step 3"]
    prompts = _user_prompt_texts(history)
    assert "Do two steps" in prompts
    assert "extra detail on step 3" not in prompts
    returned_ids = [
        p.tool_call_id
        for m in history
        if isinstance(m, ModelRequest)
        for p in m.parts
        if isinstance(p, ToolReturnPart)
    ]
    assert "ms-1" in returned_ids
    assert "ms-2" in returned_ids


@pytest.mark.parametrize(
    "rejection_kind",
    ["content_filter", "http_400", "http_413", "http_422"],
)
def test_f98_rejected_tool_result_is_withheld_so_later_turns_succeed(
    tmp_path: Path, rejection_kind: str
) -> None:
    """F98: when the provider rejects a request (content filter / 400 / 413 / 422),
    only the newest unanswered tool results are replaced with a withheld note so
    subsequent 'continue' and unrelated turns succeed with earlier work preserved."""
    (tmp_path / "ok.txt").write_text("SAFE_FIRST_CONTENT\n", encoding="utf-8")
    (tmp_path / "bad.txt").write_text("FORBIDDEN_POISON_PAYLOAD\n", encoding="utf-8")

    class _HttpErr(RuntimeError):
        def __init__(self, msg: str, status_code: int) -> None:
            super().__init__(msg)
            self.status_code = status_code

    step = 0
    seen_on_continue: list[ModelMessage] = []

    def _has_poison(messages: list[ModelMessage]) -> bool:
        for m in messages:
            if isinstance(m, ModelRequest):
                for p in m.parts:
                    if isinstance(
                        p, ToolReturnPart
                    ) and "FORBIDDEN_POISON_PAYLOAD" in str(p.content):
                        return True
        return False

    def model_fn(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal step
        if _has_poison(messages):
            if rejection_kind == "content_filter":
                raise ContentFilterError("Blocked by content filter")
            if rejection_kind == "http_400":
                raise _HttpErr("HTTP 400 bad request: invalid content", 400)
            if rejection_kind == "http_413":
                raise _HttpErr("HTTP 413 payload too large", 413)
            raise _HttpErr("HTTP 422 unprocessable entity", 422)
        step += 1
        if step == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="read_file",
                        args={"path": "ok.txt"},
                        tool_call_id="r-ok",
                    )
                ]
            )
        if step == 2:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="read_file",
                        args={"path": "bad.txt"},
                        tool_call_id="r-bad",
                    )
                ]
            )
        prompts = _user_prompt_texts(messages)
        if prompts[-1] == "continue":
            seen_on_continue.extend(messages)
            return ModelResponse(parts=[TextPart(content="Continued cleanly.")])
        return ModelResponse(parts=[TextPart(content=f"Answered: {prompts[-1]}")])

    async def _run() -> tuple[list[Any], list[ModelMessage], list[Any], list[Any]]:
        agent = _make_agent(tmp_path, FunctionModel(model_fn))
        runner = HarnessRunner(agent, verify_enabled=False)
        t1 = [ev async for ev in runner.run_turn("Read both files")]
        hist_after_err = list(agent.message_history)
        t2 = [ev async for ev in runner.run_turn("continue")]
        t3 = [ev async for ev in runner.run_turn("unrelated question")]
        return t1, hist_after_err, t2, t3

    t1, hist_after_err, t2, t3 = asyncio.run(_run())
    assert any(isinstance(e, RunError) for e in t1)

    returns_by_id = {
        p.tool_call_id: str(p.content)
        for m in hist_after_err
        if isinstance(m, ModelRequest)
        for p in m.parts
        if isinstance(p, ToolReturnPart)
    }
    assert "Read both files" in _user_prompt_texts(hist_after_err)
    assert "SAFE_FIRST_CONTENT" in returns_by_id["r-ok"]
    assert "FORBIDDEN_POISON_PAYLOAD" not in returns_by_id["r-bad"]
    assert "withheld" in returns_by_id["r-bad"].lower()

    # Follow-up "continue" and unrelated turns both succeed without error
    assert not any(isinstance(e, RunError) for e in t2)
    assert any(
        isinstance(e, AssistantReply) and e.text == "Continued cleanly." for e in t2
    )
    assert "Read both files" in _user_prompt_texts(seen_on_continue)
    continue_returns = {
        p.tool_call_id: str(p.content)
        for m in seen_on_continue
        if isinstance(m, ModelRequest)
        for p in m.parts
        if isinstance(p, ToolReturnPart)
    }
    assert "SAFE_FIRST_CONTENT" in continue_returns["r-ok"]

    assert not any(isinstance(e, RunError) for e in t3)
    assert any(
        isinstance(e, AssistantReply) and e.text == "Answered: unrelated question"
        for e in t3
    )


@pytest.mark.parametrize(
    ("status_code", "err_msg"),
    [
        (503, "503 service unavailable"),
        (429, "429 rate limit exceeded"),
        (401, "401 unauthorized api key"),
        (
            400,
            "Error code: 400 - Your credit balance is too low to access the Anthropic API",
        ),
    ],
)
def test_f98_transient_and_auth_errors_keep_both_tool_results_unchanged(
    tmp_path: Path, status_code: int, err_msg: str
) -> None:
    """F98/F99: after transient (503/429), auth (401), or billing (400 credit balance)
    errors, both tool results stay unchanged."""
    (tmp_path / "ok.txt").write_text("SAFE_FIRST_CONTENT\n", encoding="utf-8")
    (tmp_path / "second.txt").write_text("SECOND_RESULT_CONTENT\n", encoding="utf-8")

    class _StatusErr(RuntimeError):
        def __init__(self, msg: str, code: int) -> None:
            super().__init__(msg)
            self.status_code = code

    calls = 0
    seen_on_continue: list[ModelMessage] = []

    def model_fn(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal calls
        calls += 1
        if calls == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="read_file",
                        args={"path": "ok.txt"},
                        tool_call_id="t-1",
                    )
                ]
            )
        if calls == 2:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="read_file",
                        args={"path": "second.txt"},
                        tool_call_id="t-2",
                    )
                ]
            )
        if calls == 3:
            raise _StatusErr(err_msg, status_code)
        seen_on_continue.extend(messages)
        return ModelResponse(
            parts=[TextPart(content="Recovered after transient error.")]
        )

    async def _run() -> tuple[list[Any], list[ModelMessage], list[Any]]:
        agent = _make_agent(tmp_path, FunctionModel(model_fn))
        runner = HarnessRunner(agent, verify_enabled=False)
        t1 = [ev async for ev in runner.run_turn("Read two files")]
        hist_after_err = list(agent.message_history)
        t2 = [ev async for ev in runner.run_turn("continue")]
        return t1, hist_after_err, t2

    t1, hist_after_err, t2 = asyncio.run(_run())
    assert any(isinstance(e, RunError) for e in t1)
    returns_by_id = {
        p.tool_call_id: str(p.content)
        for m in hist_after_err
        if isinstance(m, ModelRequest)
        for p in m.parts
        if isinstance(p, ToolReturnPart)
    }
    assert "SAFE_FIRST_CONTENT" in returns_by_id["t-1"]
    assert "SECOND_RESULT_CONTENT" in returns_by_id["t-2"]
    assert any(
        isinstance(e, AssistantReply) and e.text == "Recovered after transient error."
        for e in t2
    )
    continue_returns = {
        p.tool_call_id: str(p.content)
        for m in seen_on_continue
        if isinstance(m, ModelRequest)
        for p in m.parts
        if isinstance(p, ToolReturnPart)
    }
    assert "SAFE_FIRST_CONTENT" in continue_returns["t-1"]
    assert "SECOND_RESULT_CONTENT" in continue_returns["t-2"]
