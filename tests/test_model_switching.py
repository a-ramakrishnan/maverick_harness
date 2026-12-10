import asyncio
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.openai import OpenAIChatModel

import maverick_harness.agents.delegate as delegate_mod
from maverick_harness.agent.factory import create_model
from maverick_harness.agent.pydantic_adapter import (
    from_pydantic_messages,
    to_pydantic_messages,
)
from maverick_harness.agents.delegate import build_agent_from_spec
from maverick_harness.context.portable import sanitize_history_for_model_switch
from maverick_harness.harness.events import AssistantReply, TurnStarted
from maverick_harness.harness.runner import HarnessRunner
from maverick_harness.permissions.policy import PermissionPolicy
from maverick_harness.sandbox.local import RESTART_NOTICE, LocalSandbox


def test_local_providers_ollama_and_lmstudio_require_no_api_keys(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

    ollama_model = create_model("ollama:qwen3-coder")
    lm_model = create_model("lmstudio:local-model")
    assert isinstance(ollama_model, OpenAIChatModel)
    assert isinstance(lm_model, OpenAIChatModel)


def test_sanitize_history_strips_thinking_and_preserves_retried_tool_returns() -> None:
    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart(content="Check app.py")]),
        ModelResponse(
            parts=[
                ThinkingPart(content="secret chain of thought", signature="sig_123"),
                ToolCallPart(
                    tool_name="read_file",
                    args={"path": "app.py"},
                    tool_call_id="call_1",
                    id="tc_vendor_id",
                    provider_name="openai",
                    provider_details={"encrypted": "xyz"},
                ),
            ],
            provider_name="openai",
            provider_response_id="resp_abc",
        ),
        ModelRequest(
            parts=[
                ToolReturnPart(
                    tool_name="read_file",
                    content="Validation error: missing path",
                    tool_call_id="call_1",
                    outcome="retried",
                )
            ]
        ),
        ModelResponse(
            parts=[
                ThinkingPart(content="more thinking"),
                TextPart(
                    content="app.py looks good.",
                    id="txt_vendor_id",
                    provider_name="openai",
                ),
            ],
            provider_name="openai",
        ),
    ]

    cleaned_t, stripped = sanitize_history_for_model_switch(
        from_pydantic_messages(history)
    )
    cleaned = to_pydantic_messages(cleaned_t)
    assert stripped == 2
    assert len(cleaned) == 4
    assert all(not isinstance(p, ThinkingPart) for msg in cleaned for p in msg.parts)
    assert isinstance(cleaned[1], ModelResponse)
    assert cleaned[1].provider_response_id is None
    tc = cleaned[1].parts[0]
    assert isinstance(tc, ToolCallPart)
    assert tc.id is None and tc.provider_name is None and tc.provider_details is None

    # Critical: retried ToolReturnPart must keep outcome="retried"
    tr = cleaned[2].parts[0]
    assert isinstance(tr, ToolReturnPart)
    assert tr.outcome == "retried"

    txt = cleaned[3].parts[0]
    assert isinstance(txt, TextPart)
    assert txt.content == "app.py looks good."
    assert txt.id is None and txt.provider_name is None


def test_switch_model_normalizes_sanitizes_same_provider_and_updates_subagents(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-called")
    agent = build_agent_from_spec(
        "build",
        model_spec="openai:gpt-6.1-terra",
        policy=PermissionPolicy(auto_approve=True),
    )
    agent.message_history = [
        ModelRequest(parts=[UserPromptPart(content="Remember code 999")]),
        ModelResponse(
            parts=[
                ThinkingPart(content="vendor thought"),
                TextPart(content="Noted 999."),
            ],
            provider_name="openai",
        ),
    ]

    # 1. Invalid switch leaves existing model and history untouched
    with pytest.raises(ValueError, match="Unsupported provider"):
        agent.switch_model("unknown:foo")
    assert agent.model_spec == "openai:gpt-6.1-terra"

    # 2. Same-provider switch (gpt-6.1-terra -> gpt-6.2-sol) ALSO sanitizes thinking blocks
    stripped_same = agent.switch_model("openai:gpt-6.2-sol")
    assert stripped_same == 1
    assert agent.model_spec == "openai:gpt-6.2-sol"

    # 3. Case-insensitive provider is normalized (OLLAMA:qwen3 -> ollama:qwen3)
    agent.switch_model("OLLAMA:qwen3")
    assert agent.model_spec == "ollama:qwen3"

    # 4. Delegated subagent must inherit the live switched model (ollama:qwen3, NOT gpt-6.1-terra!)
    captured_models: list[str] = []
    real_coding_agent = delegate_mod.CodingAgent

    class SpySubagent(real_coding_agent):  # type: ignore[misc, valid-type]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            captured_models.append(kwargs.get("model_spec", args[0] if args else ""))
            super().__init__(*args, **kwargs)
            self._agent.model = FunctionModel(
                lambda _m, _i: ModelResponse(parts=[TextPart(content="subagent ok")])
            )

    monkeypatch.setattr(delegate_mod, "CodingAgent", SpySubagent)

    step = 0

    def parent_fn(_m: list[ModelMessage], _i: AgentInfo) -> ModelResponse:
        nonlocal step
        step += 1
        if step == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="delegate_task",
                        args={"agent_name": "explore", "task": "Inspect files"},
                        tool_call_id="del_1",
                    )
                ]
            )
        return ModelResponse(parts=[TextPart(content="Done on ollama.")])

    agent._agent.model = FunctionModel(parent_fn)
    runner = HarnessRunner(agent)

    async def collect() -> list:
        return [ev async for ev in runner.run_turn("Delegate something")]

    events = asyncio.run(collect())
    assert captured_models == ["ollama:qwen3"]
    turn_started = next(e for e in events if isinstance(e, TurnStarted))
    reply = next(e for e in events if isinstance(e, AssistantReply))
    assert turn_started.model_spec == "ollama:qwen3"
    assert reply.model_spec == "ollama:qwen3"
    agent.close()


def test_persistent_shell_handles_cat_concurrency_and_restart_notice(
    tmp_path: Path,
) -> None:
    sb = LocalSandbox(
        workspace_root=tmp_path,
        allow_outside_workspace=True,
        persistent=True,
    )
    try:
        # 1. `cat` reads /dev/null EOF instead of swallowing wrapper stdin
        r_cat = sb.run("cat")
        assert r_cat.exit_code == 0
        assert r_cat.stdout == ""
        assert sb.run("echo still_alive").stdout == "still_alive"

        # 2. Concurrent calls are serialized cleanly with no output mixing
        with ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(sb.run, "sleep 0.2 && echo AAA")
            f2 = pool.submit(sb.run, "echo BBB")
            res1, res2 = f1.result(), f2.result()
        assert res1.stdout == "AAA"
        assert res2.stdout == "BBB"

        # 3. After timeout restart, next call notifies the agent that cwd/env were reset
        r_to = sb.run("sleep 5", timeout_seconds=1)
        assert r_to.timed_out is True
        r_after = sb.run("echo fresh")
        assert r_after.stdout == "fresh"
        assert RESTART_NOTICE in r_after.stderr
        # Notice is emitted once, not repeated on subsequent calls
        assert RESTART_NOTICE not in sb.run("echo second").stderr
    finally:
        sb.close()
