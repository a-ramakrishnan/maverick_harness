import json
from pathlib import Path

import pytest

from maverick_harness.agent.loop import CodingAgent
from maverick_harness.agent.prompts import build_system_prompt
from maverick_harness.harness.events import (
    AssistantReply,
    ContextCompacted,
    RunError,
    ToolCallFinished,
    ToolCallStarted,
)
from maverick_harness.harness.runner import HarnessRunner
from maverick_harness.harness.trace import TraceLogger
from maverick_harness.permissions.policy import PermissionPolicy


def test_system_prompt_integrates_memory_skills_and_autonomy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "AGENTS.md").write_text("Use strict typing.", encoding="utf-8")
    skill_dir = tmp_path / ".maverick" / "skills" / "check-all"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        "---\nname: check-all\ndescription: Run full checks.\n---\nBody text.\n",
        encoding="utf-8",
    )

    prompt = build_system_prompt(tmp_path, read_only=False, autonomous=True)
    assert "Use strict typing." in prompt
    assert "`check-all`: Run full checks." in prompt
    assert "Body text." not in prompt
    assert "AUTONOMOUS" in prompt


def test_trace_logger_serializes_all_harness_events(tmp_path: Path) -> None:
    trace_file = tmp_path / "traces" / "session.jsonl"
    tracer = TraceLogger(trace_file)

    events = [
        ToolCallStarted(tool_name="read_file", args='{"path": "a.py"}'),
        ToolCallFinished(tool_name="read_file", output_preview="1 | x = 1"),
        ContextCompacted(before_messages=30, after_messages=7, tokens_before=35000, tokens_after=5000),
        AssistantReply(text="Done.", input_tokens=1200, output_tokens=50, requests=2),
        RunError(message="Sample error"),
    ]
    for ev in events:
        tracer.log_event(ev)

    lines = trace_file.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 5
    parsed = [json.loads(line) for line in lines]
    assert [r["event_type"] for r in parsed] == [
        "ToolCallStarted",
        "ToolCallFinished",
        "ContextCompacted",
        "AssistantReply",
        "RunError",
    ]
    assert all("ts" in r for r in parsed)


def test_domain_agnostic_agent_wiring(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-called")

    def get_quote(ticker: str) -> str:
        """Fetch latest quote."""
        return f"{ticker}: 100"

    policy = PermissionPolicy(auto_approve=False, read_only_tools={"get_quote"})
    agent = CodingAgent(
        model_spec="openai:gpt-5-mini",
        tools=[get_quote],
        system_prompt="You are a financial research assistant.",
        policy=policy,
    )
    assert agent.policy.read_only_tools == {"get_quote"}
    agent.close()

def test_harness_runner_exposes_core_methods(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-called")
    runner = HarnessRunner(CodingAgent(model_spec="openai:gpt-5-mini"))
    assert callable(runner.run_turn)
    assert callable(runner.compact_now)
    assert callable(runner.reset)
    runner.agent.close()
