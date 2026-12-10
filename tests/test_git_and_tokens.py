import io
import json
import subprocess
import sys
from pathlib import Path
from typing import Self

import pytest
from pydantic_ai.messages import (
    ModelRequest,
    ModelResponse,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)

from maverick_harness.agent.factory import fetch_openrouter_context_windows
from maverick_harness.agent.loop import CodingAgent
from maverick_harness.context.compaction import (
    DEFAULT_OVERHEAD_TOKENS,
    chars_per_token_counter,
    compact_messages,
    compute_token_scale,
    context_window_for_model,
    estimate_text_tokens,
    make_tiktoken_counter,
    maybe_compact_with_report,
    measure_overhead_tokens,
    parse_git_status_porcelain,
    parse_summary_block,
    register_model_context_window,
    set_token_counter,
)
from maverick_harness.context.transcript import (
    TextItem,
    ToolCallItem,
    ToolResultItem,
    TranscriptMessage,
)
from maverick_harness.evals.replay import analyze_trace
from maverick_harness.harness.runner import HarnessRunner
from maverick_harness.permissions.policy import PermissionPolicy
from maverick_harness.sandbox.local import LocalSandbox


def test_item4_parse_git_status_porcelain() -> None:
    sample = (
        " M src/app.py\n"
        "M  src/lib.py\n"
        "?? untracked.txt\n"
        "R  old_name.py -> new_name.py\n"
        '?? "dir with spaces/file.py"\n'
        " M src/app.py\n"
    )
    assert parse_git_status_porcelain(sample) == [
        "src/app.py",
        "src/lib.py",
        "untracked.txt",
        "new_name.py",
        "dir with spaces/file.py",
    ]


def test_item4_git_appends_after_tool_edits_caps_at_50_and_is_lazy() -> None:
    msgs = [
        TranscriptMessage(role="request", parts=[TextItem(content="Refactor code")]),
        TranscriptMessage(
            role="response",
            parts=[
                ToolCallItem(
                    tool_name="write_file",
                    args={"path": "agent_edit.py", "content": "x = 1"},
                    tool_call_id="c1",
                )
            ],
        ),
        TranscriptMessage(
            role="request",
            parts=[
                ToolResultItem(
                    tool_name="write_file",
                    content="Wrote agent_edit.py",
                    tool_call_id="c1",
                )
            ],
        ),
        TranscriptMessage(
            role="response",
            parts=[
                ToolCallItem(
                    tool_name="read_file",
                    args={"path": "agent_edit.py"},
                    tool_call_id="c2",
                )
            ],
        ),
        TranscriptMessage(
            role="request",
            parts=[
                ToolResultItem(
                    tool_name="read_file", content="x = 1", tool_call_id="c2"
                )
            ],
        ),
    ]

    # Lazy callable: NOT invoked when history is under max_tokens
    git_calls = 0

    def lazy_git() -> list[str]:
        nonlocal git_calls
        git_calls += 1
        return ["agent_edit.py", "bash_edit.py"]

    _, rep_no = maybe_compact_with_report(
        msgs, max_tokens=50_000, overhead_tokens=0, git_changed_files=lazy_git
    )
    assert rep_no.did_compact is False
    assert git_calls == 0

    # Appends git-only paths after editing-tool paths, deduplicated
    compacted = compact_messages(msgs, keep_recent=2, git_changed_files=lazy_git)
    assert git_calls == 1
    head_text = str(compacted[0].parts[0].content)  # type: ignore[union-attr]
    assert "### Files changed (editing tools + git)" in head_text
    parsed = parse_summary_block(head_text)
    assert parsed is not None
    assert parsed.files_changed == ["agent_edit.py", "bash_edit.py (git)"]
    assert parsed.files_changed_source == "git"

    # Later compaction: new tool edit comes BEFORE git-only entries, and reverted git file clears
    msgs2 = [
        *compacted,
        TranscriptMessage(
            role="response",
            parts=[
                ToolCallItem(
                    tool_name="edit_file",
                    args={"path": "later_tool.py"},
                    tool_call_id="c3",
                )
            ],
        ),
        TranscriptMessage(
            role="request",
            parts=[
                ToolResultItem(
                    tool_name="edit_file", content="Edited", tool_call_id="c3"
                )
            ],
        ),
        msgs[3],
        msgs[4],
    ]
    compacted2 = compact_messages(
        msgs2, keep_recent=2, git_changed_files=["still_dirty.py"]
    )
    parsed2 = parse_summary_block(str(compacted2[0].parts[0].content))  # type: ignore[union-attr]
    assert parsed2 is not None
    assert parsed2.files_changed == [
        "agent_edit.py",
        "later_tool.py",
        "still_dirty.py (git)",
    ]

    # Clean git tree clears all git-only entries while preserving tool edits
    compacted3 = compact_messages(msgs2, keep_recent=2, git_changed_files=[])
    parsed3 = parse_summary_block(str(compacted3[0].parts[0].content))  # type: ignore[union-attr]
    assert parsed3 is not None
    assert parsed3.files_changed == ["agent_edit.py", "later_tool.py"]

    # Capped at 50 plus "+N more"
    many_git = [f"file_{i:03d}.py" for i in range(60)]
    compacted_many = compact_messages(msgs, keep_recent=2, git_changed_files=many_git)
    head_many = str(compacted_many[0].parts[0].content)  # type: ignore[union-attr]
    assert "- ... (+11 more)" in head_many
    parsed_many = parse_summary_block(head_many)
    assert parsed_many is not None
    assert len(parsed_many.files_changed) == 50
    assert parsed_many.files_changed[0] == "agent_edit.py"


def test_item4_detect_git_changed_files_in_real_repo_and_readonly_skip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-called")
    monkeypatch.chdir(tmp_path)

    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(
        ["git", "config", "user.email", "test@example.com"], cwd=tmp_path, check=True
    )
    subprocess.run(["git", "config", "user.name", "Test"], cwd=tmp_path, check=True)
    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "a.py"], cwd=tmp_path, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=tmp_path, check=True)

    # Modify a.py and create b.py outside write_file/edit_file (simulating run_bash)
    (tmp_path / "a.py").write_text("x = 2\n", encoding="utf-8")
    (tmp_path / "b.py").write_text("y = 3\n", encoding="utf-8")

    build_agent = CodingAgent(
        model_spec="openai:gpt-6.1-terra",
        read_only=False,
        sandbox=LocalSandbox(),
        policy=PermissionPolicy(auto_approve=True),
    )
    detected = build_agent.detect_git_changed_files()
    assert detected is not None
    assert set(detected) == {"a.py", "b.py"}

    # Read-only agent skips git detection
    ro_agent = CodingAgent(
        model_spec="openai:gpt-6.1-terra",
        read_only=True,
        sandbox=LocalSandbox(),
    )
    assert ro_agent.detect_git_changed_files() is None

    # Runner compact_now includes git-detected files in summary block
    runner = HarnessRunner(build_agent, max_context_tokens=10_000)
    build_agent.message_history = [
        ModelRequest(parts=[UserPromptPart(content="Edit via bash")]),
        ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="run_bash", args={"command": "echo hi"}, tool_call_id="b1"
                )
            ]
        ),
        ModelRequest(
            parts=[
                ToolReturnPart(
                    tool_name="run_bash", content="exit_code: 0", tool_call_id="b1"
                )
            ]
        ),
    ]
    for i in range(6):
        build_agent.message_history.append(
            ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="read_file",
                        args={"path": "a.py"},
                        tool_call_id=f"pad_{i}",
                    )
                ]
            )
        )
        build_agent.message_history.append(
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name="read_file",
                        content="x = 2",
                        tool_call_id=f"pad_{i}",
                    )
                ]
            )
        )
    runner.compact_now()
    head = str(build_agent.message_history[0].parts[0].content)  # type: ignore[union-attr]
    assert "### Files changed (editing tools + git)" in head
    assert "- a.py (git)" in head
    assert "- b.py (git)" in head


def test_item6_swappable_token_counter_measured_overhead_and_downward_scale(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-called")

    # Default counter is fast chars // 4
    plain = "a" * 4_000
    assert estimate_text_tokens(plain) == 1_000
    assert chars_per_token_counter(plain) == 1_000

    # Swappable hash-cached tiktoken counter works when installed and restores cleanly
    tik = make_tiktoken_counter("o200k_base")
    if tik is not None:
        try:
            set_token_counter(tik)
            c1 = estimate_text_tokens("def hello(): return 42")
            c2 = estimate_text_tokens("def hello(): return 42")
            assert c1 == c2 and c1 > 0
        finally:
            set_token_counter(None)

    # Scale stays >= 1.0 when heuristic is already above real count, and scales up when real is higher
    sample_msgs = [
        TranscriptMessage(role="request", parts=[TextItem(content="x" * 40_000)])
    ]
    assert compute_token_scale(sample_msgs, actual_input_tokens=6_000) == 1.0
    assert compute_token_scale(sample_msgs, actual_input_tokens=20_000) == 2.0

    # Empty overhead falls back to DEFAULT_OVERHEAD_TOKENS
    assert measure_overhead_tokens("", None) == DEFAULT_OVERHEAD_TOKENS

    # Measured agent overhead reflects actual prompt + tool schemas (within 10% of tiktoken)
    build_agent = CodingAgent(model_spec="openai:gpt-6.1-terra", read_only=False)
    explore_agent = CodingAgent(model_spec="openai:gpt-6.1-terra", read_only=True)
    build_ov = build_agent.measured_overhead_tokens()
    explore_ov = explore_agent.measured_overhead_tokens()
    assert 200 <= explore_ov < build_ov < 3_000

    # Explicit max_context_tokens still yields 0 overhead
    explicit = CodingAgent(model_spec="openai:gpt-6.1-terra", max_context_tokens=10_000)
    assert explicit.measured_overhead_tokens() == 0

    # CompactionReport records estimated_tokens alongside decision_tokens
    _, rep = maybe_compact_with_report(
        sample_msgs,
        max_tokens=5_000,
        overhead_tokens=0,
        actual_input_tokens=15_000,
    )
    assert rep.estimated_tokens == 10_000
    assert rep.decision_tokens == 15_000
    assert rep.decision_source == "real"


def test_item6_context_window_priority_openrouter_and_replay_ratios(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OLLAMA_NUM_CTX", raising=False)
    monkeypatch.delenv("LMSTUDIO_CONTEXT_LENGTH", raising=False)

    assert context_window_for_model("openai:gpt-4.1") == 1_000_000
    assert context_window_for_model("openai:gpt-4o") == 128_000
    assert context_window_for_model("anthropic:claude-sonnet-4") == 200_000

    # Dynamic registration & OpenRouter catalog fetch (mocked offline)
    register_model_context_window("openrouter:custom/test-model", 164_000)
    assert context_window_for_model("openrouter:custom/test-model") == 164_000

    fake_catalog = json.dumps(
        {"data": [{"id": "acme/big-model", "context_length": 300_000}]}
    ).encode("utf-8")

    class _FakeResp(io.BytesIO):
        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_a: object) -> None:
            self.close()

    monkeypatch.setattr(
        "urllib.request.urlopen", lambda _req, timeout=3.0: _FakeResp(fake_catalog)
    )
    assert fetch_openrouter_context_windows() == 1
    assert context_window_for_model("openrouter:acme/big-model") == 300_000

    # Provider-specific env vars apply only to their own provider (never clobber cloud models)
    monkeypatch.setenv("OLLAMA_NUM_CTX", "8192")
    monkeypatch.setenv("LMSTUDIO_CONTEXT_LENGTH", "16384")
    assert context_window_for_model("ollama:qwen3-coder") == 8_192
    assert context_window_for_model("lmstudio:qwen3-coder") == 16_384
    assert context_window_for_model("openai:gpt-4.1") == 1_000_000

    # Explicit context_window_override beats everything
    assert (
        context_window_for_model("ollama:qwen3-coder", context_window_override=50_000)
        == 50_000
    )

    # Replay computes min/median/max estimate accuracy ratios from real ContextCompacted events
    trace_events = [
        {"event_type": "TurnStarted", "prompt": "Work", "agent_name": "build"},
        {
            "event_type": "ContextCompacted",
            "decision_source": "real",
            "decision_tokens": 12_000,
            "estimated_tokens": 10_000,
        },
        {
            "event_type": "ContextCompacted",
            "decision_source": "real",
            "decision_tokens": 15_000,
            "estimated_tokens": 10_000,
        },
        {
            "event_type": "ContextCompacted",
            "decision_source": "real",
            "decision_tokens": 20_000,
            "estimated_tokens": 10_000,
        },
        {"event_type": "AssistantReply", "text": "Done", "requests": 5},
    ]
    summary = analyze_trace(trace_events)
    assert summary.estimate_accuracy_min == 1.2
    assert summary.estimate_accuracy_median == 1.5
    assert summary.estimate_accuracy_max == 2.0

    # context.compaction remains 100% free of pydantic_ai imports
    code = (
        "import sys; sys.modules['pydantic_ai'] = None; "
        "import maverick_harness.context.compaction; print('OK')"
    )
    res = subprocess.run(
        [sys.executable, "-B", "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0
    assert "OK" in res.stdout
