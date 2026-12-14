from pathlib import Path

import pytest
from pydantic_ai.messages import (
    ModelRequest,
    ModelResponse,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)

from maverick_harness.agent.pydantic_adapter import (
    from_pydantic_messages,
    to_pydantic_messages,
)
from maverick_harness.context.compaction import (
    compact_messages as _compact_transcript,
)
from maverick_harness.context.compaction import (
    compute_token_scale as _compute_scale_transcript,
)
from maverick_harness.context.compaction import (
    estimate_scaled_tokens as _estimate_scaled_transcript,
)
from maverick_harness.context.compaction import (
    estimate_tokens as _estimate_transcript,
)
from maverick_harness.context.compaction import (
    extract_pinned_instructions as _extract_pins_transcript,
)
from maverick_harness.context.compaction import (
    maybe_compact as _maybe_compact_transcript,
)
from maverick_harness.context.compaction import (
    maybe_compact_with_report as _maybe_compact_report_transcript,
)
from maverick_harness.context.diagnostics import check_file_diagnostics
from maverick_harness.context.memory import load_project_memory
from maverick_harness.context.skills import format_skills_catalog, load_skill
from maverick_harness.tools.files import write_file


def compact_messages(msgs: list, **kwargs: object) -> list:
    return to_pydantic_messages(
        _compact_transcript(from_pydantic_messages(msgs), **kwargs)  # type: ignore[arg-type]
    )


def estimate_tokens(msgs: list, **kwargs: object) -> int:
    return _estimate_transcript(from_pydantic_messages(msgs), **kwargs)  # type: ignore[arg-type]


def extract_pinned_instructions(msgs: list) -> list[str]:
    return _extract_pins_transcript(from_pydantic_messages(msgs))


def maybe_compact(msgs: list, **kwargs: object) -> tuple[list, bool]:
    res, did = _maybe_compact_transcript(from_pydantic_messages(msgs), **kwargs)  # type: ignore[arg-type]
    return to_pydantic_messages(res), did


def maybe_compact_with_report(msgs: list, **kwargs: object) -> tuple[list, object]:
    res, rep = _maybe_compact_report_transcript(from_pydantic_messages(msgs), **kwargs)  # type: ignore[arg-type]
    return to_pydantic_messages(res), rep


def compute_token_scale(msgs: list, **kwargs: object) -> float:
    return _compute_scale_transcript(from_pydantic_messages(msgs), **kwargs)  # type: ignore[arg-type]


def estimate_scaled_tokens(msgs: list, **kwargs: object) -> int:
    return _estimate_scaled_transcript(from_pydantic_messages(msgs), **kwargs)  # type: ignore[arg-type]


def test_load_project_memory_discovers_and_truncates(tmp_path: Path) -> None:
    (tmp_path / "AGENTS.md").write_text("Always run pytest.", encoding="utf-8")
    mem = load_project_memory(tmp_path)
    assert "### AGENTS.md" in mem
    assert "Always run pytest." in mem

    (tmp_path / "MAVERICK.md").write_text("X" * 1000, encoding="utf-8")
    truncated = load_project_memory(tmp_path, max_chars=200)
    assert "project memory truncated" in truncated


def test_diagnostics_and_write_file_hook(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)

    bad_py = tmp_path / "bad.py"
    bad_py.write_text("def oops(:\n    pass\n", encoding="utf-8")
    assert "SyntaxError" in check_file_diagnostics(bad_py)

    bad_json = tmp_path / "bad.json"
    bad_json.write_text('{"a": 1,}', encoding="utf-8")
    assert "JSONDecodeError" in check_file_diagnostics(bad_json)

    # Verify write_file surfaces diagnostics automatically
    msg = write_file("undef.py", "print(not_defined_var)\n")
    assert "Diagnostics" in msg
    assert "not_defined_var" in msg


def test_compaction_and_pinned_rules_survive_multiple_rounds() -> None:
    msgs = [
        ModelRequest(parts=[UserPromptPart(content="Refactor core module.")]),
        ModelRequest(
            parts=[UserPromptPart(content="!PIN -> NEVER WRITE TO THE FOLDER")]
        ),
    ]
    for i in range(20):
        msgs.append(
            ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="read_file",
                        args={"path": f"f{i}.py"},
                        tool_call_id=f"c{i}",
                    )
                ]
            )
        )
        msgs.append(
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name="read_file", content="x" * 5000, tool_call_id=f"c{i}"
                    )
                ]
            )
        )

    before_tok = estimate_tokens(msgs)
    c1, did = maybe_compact(msgs, max_tokens=10_000, keep_recent=6)
    assert did is True
    assert estimate_tokens(c1) < before_tok
    assert isinstance(c1[1], ModelResponse)

    # Add a 2nd pinned rule + more steps and compact a second time
    c1.append(ModelRequest(parts=[UserPromptPart(content="!PIN -> ALWAYS RUN PYTEST")]))
    for i in range(15):
        c1.append(
            ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="read_file",
                        args={"path": f"g{i}.py"},
                        tool_call_id=f"d{i}",
                    )
                ]
            )
        )
        c1.append(
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name="read_file", content="y" * 5000, tool_call_id=f"d{i}"
                    )
                ]
            )
        )

    c2 = compact_messages(c1, keep_recent=6)
    pinned = extract_pinned_instructions(c2)
    assert pinned == ["NEVER WRITE TO THE FOLDER", "ALWAYS RUN PYTEST"]
    assert str(c2[0].parts[0].content).startswith("[PINNED MEMORY")


def test_skills_progressive_disclosure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    skill_dir = tmp_path / ".maverick" / "skills" / "demo-skill"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        "---\nname: demo-skill\ndescription: Short summary.\n---\n# Detailed Playbook\nStep 1.\n",
        encoding="utf-8",
    )

    catalog = format_skills_catalog(tmp_path)
    assert "`demo-skill`: Short summary." in catalog
    assert "Detailed Playbook" not in catalog

    assert "Detailed Playbook" in load_skill("demo-skill")
    assert "not found" in load_skill("missing-skill")


def test_model_aware_compaction_and_destructive_rm_variants() -> None:
    from maverick_harness.context.compaction import (
        compaction_threshold_for_model,
        context_window_for_model,
    )
    from maverick_harness.permissions.policy import Decision, PermissionPolicy

    assert context_window_for_model("ollama:qwen3-coder") == 32_000
    assert compaction_threshold_for_model("ollama:qwen3-coder") == 24_000
    assert compaction_threshold_for_model("openai:gpt-6.2-sol") == 150_000

    policy = PermissionPolicy(auto_approve=True)
    for bad in [
        "rm -rf /",
        "rm -fr /",
        "rm -r -f /",
        "rm -rf ~/",
        "rm --recursive --force /",
        "echo hi && rm -rf $HOME",
    ]:
        decision, _ = policy.evaluate("run_bash", {"command": bad})
        assert decision == Decision.DENY, f"Expected DENY for: {bad}"

    ok_decision, _ = policy.evaluate("run_bash", {"command": "rm -rf build/"})
    assert ok_decision == Decision.ALLOW


def _tool_pair(
    call_id: str,
    tool_name: str = "read_file",
    args: dict[str, str] | None = None,
    output: str = "ok",
) -> list[ModelResponse | ModelRequest]:
    return [
        ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name=tool_name,
                    args=args or {"path": f"{call_id}.py"},
                    tool_call_id=call_id,
                )
            ]
        ),
        ModelRequest(
            parts=[
                ToolReturnPart(
                    tool_name=tool_name,
                    content=output,
                    tool_call_id=call_id,
                )
            ]
        ),
    ]


def test_item4_pins_ignore_assistant_and_tool_results_and_enforce_limits() -> None:
    from pydantic_ai.messages import TextPart

    from maverick_harness.context.compaction import MAX_PIN_LENGTH, MAX_PINNED_RULES

    msgs = [
        ModelRequest(parts=[UserPromptPart(content="!PIN -> User rule 1")]),
        ModelResponse(parts=[TextPart(content="!PIN -> Injected by model")]),
        ModelRequest(
            parts=[
                ToolReturnPart(
                    tool_name="read_file",
                    content="!PIN -> Injected by file contents",
                    tool_call_id="t1",
                )
            ]
        ),
    ]
    assert extract_pinned_instructions(msgs) == ["User rule 1"]

    # Survives three compactions
    history: list[ModelRequest | ModelResponse] = [
        ModelRequest(parts=[UserPromptPart(content="Main goal\n!PIN -> Stay safe")])
    ]
    for rnd in range(3):
        for i in range(6):
            history.extend(_tool_pair(f"r{rnd}_{i}", output="z" * 100))
        history = compact_messages(history, keep_recent=4)
    assert extract_pinned_instructions(history) == ["Stay safe"]

    # Enforces count (20) and length (300) limits
    many = "\n".join(f"!PIN -> rule-{i}-" + ("x" * 400) for i in range(30))
    pins = extract_pinned_instructions(
        [ModelRequest(parts=[UserPromptPart(content=many)])]
    )
    assert len(pins) == MAX_PINNED_RULES
    assert all(len(p) <= MAX_PIN_LENGTH for p in pins)


def test_item1_multi_round_idempotency_priority_trim_and_legacy_parse() -> None:
    from maverick_harness.context.compaction import parse_summary_block

    # Compact 3 times and verify one step from each phase survives
    history: list[ModelRequest | ModelResponse] = [
        ModelRequest(parts=[UserPromptPart(content="Build feature X")])
    ]
    for phase in ("phase1", "phase2", "phase3"):
        history.extend(
            _tool_pair(
                f"{phase}_edit", tool_name="edit_file", args={"path": f"{phase}.py"}
            )
        )
        for i in range(5):
            history.extend(_tool_pair(f"{phase}_r{i}", tool_name="read_file"))
        history = compact_messages(history, keep_recent=4)

    summary_text = str(history[0].parts[0].content)
    assert "phase1.py" in summary_text
    assert "phase2.py" in summary_text
    assert "phase3.py" in summary_text

    # Idempotency: compacting twice in a row with nothing new yields same summary
    again = compact_messages(history, keep_recent=4)
    assert str(again[0].parts[0].content) == summary_text

    # Overflow cap: changed files & failures survive while read-only steps are trimmed
    big: list[ModelRequest | ModelResponse] = [
        ModelRequest(parts=[UserPromptPart(content="Fix bug")])
    ]
    big.extend(
        _tool_pair(
            "important_edit", tool_name="write_file", args={"path": "critical.py"}
        )
    )
    for i in range(120):
        big.extend(
            _tool_pair(f"ro_{i}", tool_name="read_file", args={"path": f"file_{i}.py"})
        )
    compacted_big = compact_messages(big, keep_recent=4)
    big_text = str(compacted_big[0].parts[0].content)
    assert "critical.py" in big_text
    assert "read-only steps omitted" in big_text

    # Legacy unlabelled summary block parses cleanly
    legacy = (
        "[PINNED MEMORY — NEVER COMPACT — READ BEFORE ANY ACTION]\n"
        "- !PIN -> Keep tests green\n\n"
        "Original legacy goal\n\n"
        "[Context compacted — summary of 5 earlier messages]\n"
        "- [call] write_file({'path': 'a.py'})"
    )
    parsed = parse_summary_block(legacy)
    assert parsed is not None
    assert parsed.pinned_rules == ["Keep tests green"]
    assert parsed.original_goal == "Original legacy goal"
    assert any("write_file" in line for line in parsed.history_entries)


def test_item2_user_prompts_preserved_and_not_duplicated() -> None:
    multiline = (
        "Update billing module:\n"
        "1. Preserve rounding\n"
        "2. Add regression test\n"
        "3. Run pytest"
    )
    history: list[ModelRequest | ModelResponse] = [
        ModelRequest(parts=[UserPromptPart(content="Initial goal")]),
        ModelRequest(parts=[UserPromptPart(content=multiline)]),
    ]
    for i in range(10):
        history.extend(_tool_pair(f"t{i}"))

    c1 = compact_messages(history, keep_recent=4)
    text1 = str(c1[0].parts[0].content)
    assert "1. Preserve rounding" in text1
    assert "2. Add regression test" in text1
    assert "3. Run pytest" in text1
    assert text1.count("Initial goal") == 1

    # New prompt arrives -> old current task moves to Earlier user requests
    c1.append(
        ModelRequest(parts=[UserPromptPart(content="Second task details\nLine B")])
    )
    for i in range(6):
        c1.extend(_tool_pair(f"u{i}"))
    c2 = compact_messages(c1, keep_recent=4)
    text2 = str(c2[0].parts[0].content)
    assert "## Earlier user requests" in text2
    assert "1. Preserve rounding" in text2
    assert "Second task details\nLine B" in text2


def test_item3_huge_tool_output_shortened_and_irreducible_context_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio

    from pydantic_ai.messages import TextPart
    from pydantic_ai.models.function import FunctionModel

    from maverick_harness.agent.loop import CodingAgent
    from maverick_harness.harness.events import RulePinned, RunError
    from maverick_harness.harness.runner import HarnessRunner

    # 800k-char recent result ends up under the limit & preserves tool_call_id
    msgs: list[ModelRequest | ModelResponse] = [
        ModelRequest(parts=[UserPromptPart(content="Check logs")]),
        *_tool_pair("old_big", tool_name="run_bash", output="A\n" * 400_000),
        *_tool_pair("latest_big", tool_name="run_bash", output="B\n" * 400_000),
    ]
    compacted, did = maybe_compact(
        msgs, max_tokens=20_000, keep_recent=4, overhead_tokens=0
    )
    assert did is True
    assert estimate_tokens(compacted) <= 20_000

    # Every ToolCallPart still has its matching ToolReturnPart
    call_ids = {
        p.tool_call_id
        for m in compacted
        if isinstance(m, ModelResponse)
        for p in m.parts
        if isinstance(p, ToolCallPart)
    }
    return_ids = {
        p.tool_call_id
        for m in compacted
        if isinstance(m, ModelRequest)
        for p in m.parts
        if isinstance(p, ToolReturnPart)
    }
    assert call_ids <= return_ids

    # Latest result gets more room than older result when both are shortened
    ret_lens = {
        p.tool_call_id: len(str(p.content))
        for m in compacted
        if isinstance(m, ModelRequest)
        for p in m.parts
        if isinstance(p, ToolReturnPart)
    }
    if "old_big" in ret_lens and "latest_big" in ret_lens:
        assert ret_lens["latest_big"] > ret_lens["old_big"]

    # History that cannot be reduced below a tiny limit yields RunError without retrying forever
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-called")
    agent = CodingAgent(model_spec="openai:gpt-6.1-terra", tools=[], system_prompt="Hi")
    agent._agent.model = FunctionModel(
        lambda _m, _i: ModelResponse(parts=[TextPart(content="never reached")])
    )
    agent.message_history = [ModelRequest(parts=[UserPromptPart(content="X" * 40_000)])]
    runner = HarnessRunner(agent, max_context_tokens=500)

    async def _collect() -> list[object]:
        return [ev async for ev in runner.run_turn("!PIN -> Never crash\ncontinue")]

    events = asyncio.run(_collect())
    assert any(isinstance(e, RulePinned) and e.rules == ["Never crash"] for e in events)
    errors = [e for e in events if isinstance(e, RunError)]
    assert len(errors) == 1
    assert "cannot be reduced below the limit" in errors[0].message


def test_review_regressions_real_token_scaling_pins_omitted_notes_and_marker() -> None:
    from maverick_harness.context.compaction import parse_summary_block

    # 1. Real count over limit (16k) when heuristic estimate is low (~5.3k) still compacts
    msgs: list[ModelRequest | ModelResponse] = [
        ModelRequest(parts=[UserPromptPart(content="Investigate issue")])
    ]
    for i in range(10):
        msgs.extend(_tool_pair(f"s{i}", output="x" * 2_000))
    est = estimate_tokens(msgs, overhead_tokens=0)
    assert 4_000 <= est <= 5_800
    compacted, did = maybe_compact(
        msgs,
        max_tokens=5_800,
        keep_recent=4,
        overhead_tokens=0,
        actual_input_tokens=16_000,
    )
    assert did is True
    assert len(compacted) < len(msgs)
    assert estimate_tokens(compacted, overhead_tokens=0) < est

    # 2. 21st pin keeps newest 20 instead of silently dropping the newest pin
    pin_msgs = [
        ModelRequest(parts=[UserPromptPart(content=f"!PIN -> rule-{i}")])
        for i in range(21)
    ]
    pins = extract_pinned_instructions(pin_msgs)
    assert len(pins) == 20
    assert "rule-20" in pins
    assert "rule-0" not in pins

    # 3. Repeated overflowing compactions merge omitted notes into one line (no pile-up)
    hist: list[ModelRequest | ModelResponse] = [
        ModelRequest(parts=[UserPromptPart(content="Long session")])
    ]
    for rnd in range(6):
        for i in range(30):
            hist.extend(
                _tool_pair(
                    f"r{rnd}_{i}",
                    tool_name="read_file",
                    args={"path": f"p{rnd}_{i}.py"},
                )
            )
        hist = compact_messages(hist, keep_recent=4)
    summary = str(hist[0].parts[0].content)
    ro_note_lines = [
        ln for ln in summary.splitlines() if "earlier read-only steps omitted" in ln
    ]
    assert len(ro_note_lines) == 1

    # 4. User prompt pasting markdown with '## Original goal' / '## History summary' is not a summary block
    pasted = "## Original goal\nSome doc\n\n## History summary\nMore text"
    assert parse_summary_block(pasted) is None

    # 5. Fixed overhead is never multiplied by scale
    small_msg = [
        ModelRequest(parts=[UserPromptPart(content="a" * 400)])
    ]  # 100 raw tokens
    scale = compute_token_scale(
        small_msg, overhead_tokens=4_000, actual_input_tokens=4_300
    )
    assert scale == pytest.approx(3.0)
    # 100 * 3 + 4000 = 4300 (NOT (100 + 4000) * 3 = 12300)
    assert (
        estimate_scaled_tokens(small_msg, overhead_tokens=4_000, scale=scale) == 4_300
    )


def test_runner_emits_dropped_pins_and_switch_model_records_compaction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio

    from pydantic_ai.messages import TextPart
    from pydantic_ai.models.function import FunctionModel

    from maverick_harness.agent.loop import CodingAgent
    from maverick_harness.harness.events import RulePinned
    from maverick_harness.harness.runner import HarnessRunner

    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-called")
    agent = CodingAgent(model_spec="openai:gpt-6.2-sol", tools=[], system_prompt="Hi")
    agent._agent.model = FunctionModel(
        lambda _m, _i: ModelResponse(parts=[TextPart(content="ok")])
    )
    # Seed 20 existing pins
    agent.message_history = [
        ModelRequest(parts=[UserPromptPart(content=f"!PIN -> old-{i}")])
        for i in range(20)
    ]
    runner = HarnessRunner(agent)

    async def _collect() -> list[object]:
        return [ev async for ev in runner.run_turn("!PIN -> new-21\nhi")]

    events = asyncio.run(_collect())
    pin_events = [e for e in events if isinstance(e, RulePinned)]
    assert len(pin_events) == 1
    assert pin_events[0].rules == ["new-21"]
    assert pin_events[0].dropped == ["old-0"]

    # Downgrading to local 32k model compacts & records last_compaction
    big_agent = CodingAgent(
        model_spec="openai:gpt-6.2-sol", tools=[], system_prompt="Hi"
    )
    big_hist: list[ModelRequest | ModelResponse] = [
        ModelRequest(parts=[UserPromptPart(content="Big session")])
    ]
    for i in range(15):
        big_hist.extend(_tool_pair(f"m{i}", output="z" * 10_000))
    big_agent.message_history = big_hist
    big_agent.switch_model("ollama:qwen3-coder")
    assert big_agent.last_compaction is not None
    before_m, after_m, before_t, after_t = big_agent.last_compaction
    assert after_m < before_m
    assert after_t < before_t


def test_bug1_stale_real_count_reset_on_model_switch_and_scale_capped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio

    from pydantic_ai.messages import TextPart
    from pydantic_ai.models.function import FunctionModel

    from maverick_harness.agent.loop import CodingAgent
    from maverick_harness.context.compaction import MAX_TOKEN_SCALE
    from maverick_harness.harness.events import ContextCompacted
    from maverick_harness.harness.runner import HarnessRunner

    # Scale is capped at MAX_TOKEN_SCALE (3.0) even if actual >> estimate
    tiny = [ModelRequest(parts=[UserPromptPart(content="a" * 400)])]
    assert (
        compute_token_scale(tiny, overhead_tokens=0, actual_input_tokens=150_000)
        == MAX_TOKEN_SCALE
    )

    # Stale 150k count from openai:gpt-6.2-sol is ignored after switching to ollama:qwen3-coder
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-called")
    agent = CodingAgent(model_spec="openai:gpt-6.2-sol", tools=[], system_prompt="Hi")
    runner = HarnessRunner(agent)
    # Seed a ~10k token history (fits easily in Ollama's 24k threshold)
    hist: list[ModelRequest | ModelResponse] = [
        ModelRequest(parts=[UserPromptPart(content="Keep working")])
    ]
    for i in range(10):
        hist.extend(_tool_pair(f"k{i}", output="x" * 3_500))
    agent.message_history = hist
    runner._last_request_input_tokens = 150_000
    runner._last_request_model_spec = "openai:gpt-6.2-sol"

    agent.switch_model("ollama:qwen3-coder")
    agent._agent.model = FunctionModel(
        lambda _m, _i: ModelResponse(parts=[TextPart(content="All good.")])
    )

    async def _collect() -> list[object]:
        return [ev async for ev in runner.run_turn("next step")]

    events = asyncio.run(_collect())
    assert not any(isinstance(e, ContextCompacted) for e in events)


def test_bug2_compact_now_shortens_huge_recent_tool_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from maverick_harness.agent.loop import CodingAgent
    from maverick_harness.harness.runner import HarnessRunner

    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-called")
    agent = CodingAgent(model_spec="openai:gpt-6.1-terra", tools=[], system_prompt="Hi")
    agent.message_history = [
        ModelRequest(parts=[UserPromptPart(content="Dump big log")]),
        *_tool_pair("huge1", tool_name="run_bash", output="L\n" * 400_000),
    ]
    runner = HarnessRunner(agent, max_context_tokens=20_000)
    before, after = runner.compact_now()
    assert before > 150_000
    assert after < 20_000


def test_item7_working_state_tracks_files_commands_tests_and_errors() -> None:
    from maverick_harness.context.compaction import parse_summary_block

    history: list[ModelRequest | ModelResponse] = [
        ModelRequest(parts=[UserPromptPart(content="Fix parser")]),
        *_tool_pair(
            "e1", tool_name="edit_file", args={"path": "src/parser.py"}, output="Edited"
        ),
        *_tool_pair(
            "b1",
            tool_name="run_bash",
            args={"command": "pytest -q"},
            output="exit_code: 1\n--- stdout ---\nAssertionError: bad parse",
        ),
        *_tool_pair(
            "e2",
            tool_name="write_file",
            args={"path": "tests/test_parser.py"},
            output="Wrote",
        ),
        *_tool_pair(
            "b2",
            tool_name="run_bash",
            args={"command": "pytest -q"},
            output="exit_code: 0\n--- stdout ---\n5 passed",
        ),
    ]
    for i in range(4):
        history.extend(_tool_pair(f"pad{i}"))

    c1 = compact_messages(history, keep_recent=4)
    summary = str(c1[0].parts[0].content)
    assert "## Working state" in summary
    parsed = parse_summary_block(summary)
    assert parsed is not None
    assert "src/parser.py" in parsed.files_changed
    assert "tests/test_parser.py" in parsed.files_changed
    assert any("pytest -q (exit 0)" in c for c in parsed.commands_run)
    assert "passed" in parsed.last_test_result
    # Resolved pytest error cleared when pytest passed
    assert not any(e.startswith("pytest -q:") for e in parsed.open_errors)

    # Survives a second compaction
    for i in range(6):
        c1.extend(_tool_pair(f"more{i}"))
    c2 = compact_messages(c1, keep_recent=4)
    parsed2 = parse_summary_block(str(c2[0].parts[0].content))
    assert parsed2 is not None
    assert "src/parser.py" in parsed2.files_changed


def test_item11_randomized_tool_call_result_pairing_invariant() -> None:
    import random

    from pydantic_ai.messages import TextPart

    rng = random.Random(42)
    for trial in range(50):
        msgs: list[ModelRequest | ModelResponse] = [
            ModelRequest(parts=[UserPromptPart(content=f"Goal {trial}")])
        ]
        call_num = 0
        steps = rng.randint(5, 25)
        for _ in range(steps):
            kind = rng.choice(["tool", "tool", "user", "assistant"])
            if kind == "tool":
                call_num += 1
                cid = f"t{trial}_{call_num}"
                out_len = rng.choice([50, 500, 12_000])
                msgs.extend(
                    _tool_pair(
                        cid,
                        tool_name=rng.choice(["read_file", "edit_file", "run_bash"]),
                        output="x" * out_len,
                    )
                )
            elif kind == "user":
                msgs.append(
                    ModelRequest(parts=[UserPromptPart(content=f"Followup {call_num}")])
                )
            else:
                msgs.append(ModelResponse(parts=[TextPart(content="Thinking...")]))

        keep = rng.choice([2, 4, 6, 8])
        max_tok = rng.choice([1_000, 4_000, 10_000])
        compacted, _ = maybe_compact(
            msgs, max_tokens=max_tok, keep_recent=keep, overhead_tokens=0
        )

        # Invariant 1: Every ToolCallPart has its matching ToolReturnPart
        call_ids = {
            p.tool_call_id
            for m in compacted
            if isinstance(m, ModelResponse)
            for p in m.parts
            if isinstance(p, ToolCallPart)
        }
        return_ids = {
            p.tool_call_id
            for m in compacted
            if isinstance(m, ModelRequest)
            for p in m.parts
            if isinstance(p, ToolReturnPart)
        }
        assert call_ids == return_ids, (
            f"Trial {trial}: mismatched {call_ids} vs {return_ids}"
        )

        # Invariant 2: No orphaned ToolReturnPart right after summary at index 1
        if len(compacted) > 1 and isinstance(compacted[1], ModelRequest):
            assert not any(isinstance(p, ToolReturnPart) for p in compacted[1].parts)


def test_working_state_error_clearing_semicolons_and_force_compact_now(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio

    from pydantic_ai.messages import TextPart
    from pydantic_ai.models.function import FunctionModel

    from maverick_harness.agent.loop import CodingAgent
    from maverick_harness.context.compaction import parse_summary_block
    from maverick_harness.harness.events import ContextCompacted
    from maverick_harness.harness.runner import HarnessRunner

    # 1. Passing a DIFFERENT test command clears earlier test errors; ';' in command isn't split
    hist: list[ModelRequest | ModelResponse] = [
        ModelRequest(parts=[UserPromptPart(content="Build and test")]),
        *_tool_pair(
            "b1",
            tool_name="run_bash",
            args={"command": "pytest tests/test_a.py"},
            output="exit_code: 1\n--- stdout ---\nFAILED test_a",
        ),
        *_tool_pair(
            "b2",
            tool_name="run_bash",
            args={"command": "cd src; make build"},
            output="exit_code: 2\n--- stderr ---\nbuild failed",
        ),
        *_tool_pair(
            "b3",
            tool_name="run_bash",
            args={"command": "cd src; make build"},
            output="exit_code: 0\n--- stdout ---\nbuilt ok",
        ),
        *_tool_pair(
            "b4",
            tool_name="run_bash",
            args={"command": "uv run pytest -q"},
            output="exit_code: 0\n--- stdout ---\n10 passed",
        ),
        *_tool_pair(
            "b5",
            tool_name="run_bash",
            args={"command": "lint"},
            output="exit_code: 1\nerr",
        ),
    ]
    for i in range(4):
        hist.extend(_tool_pair(f"p{i}"))

    c1 = compact_messages(hist, keep_recent=4)
    text1 = str(c1[0].parts[0].content)
    assert "### Files changed" not in text1  # none edited
    parsed1 = parse_summary_block(text1)
    assert parsed1 is not None
    # 'cd src; make build' was NOT split on ';'
    assert any("cd src; make build (exit 0)" == cmd for cmd in parsed1.commands_run)
    # Earlier pytest and build errors cleared; only 'lint' remains
    assert len(parsed1.open_errors) == 1
    assert "lint" in parsed1.open_errors[0]

    # Next compaction marks carried-over unresolved error as [may be stale]
    for i in range(6):
        c1.extend(_tool_pair(f"q{i}"))
    c2 = compact_messages(c1, keep_recent=4)
    parsed2 = parse_summary_block(str(c2[0].parts[0].content))
    assert parsed2 is not None
    assert parsed2.open_errors[0].startswith("[may be stale] ")

    # 2. Explicit compact_now() shortens a 300k-char output even when total < 150k limit
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-called")
    agent = CodingAgent(model_spec="openai:gpt-6.2-sol", tools=[], system_prompt="Hi")
    agent.message_history = [
        ModelRequest(parts=[UserPromptPart(content="Inspect log")]),
        *_tool_pair("big300k", tool_name="run_bash", output="Z\n" * 150_000),
    ]
    runner = HarnessRunner(agent)  # 150k threshold > 75k history
    before, after = runner.compact_now()
    assert before > 70_000
    assert after < 20_000

    # 3. Real recall test where compaction ACTUALLY fires and early fact + pin reach model
    seen_prompts: list[str] = []

    def capture_model(
        messages: list[ModelRequest | ModelResponse], _info: object
    ) -> ModelResponse:
        seen_prompts.append(
            "\n".join(
                str(p.content)
                for m in messages
                if isinstance(m, ModelRequest)
                for p in m.parts
                if isinstance(p, UserPromptPart)
            )
        )
        return ModelResponse(parts=[TextPart(content="Done")])

    recall_agent = CodingAgent(
        model_spec="openai:gpt-6.1-terra", tools=[], system_prompt="Hi"
    )
    recall_agent._agent.model = FunctionModel(capture_model)  # type: ignore[arg-type]
    seeded: list[ModelRequest | ModelResponse] = [
        ModelRequest(
            parts=[
                UserPromptPart(
                    content="Target service runs on SECRET_PORT=9876.\n!PIN -> Always verify port 9876"
                )
            ]
        )
    ]
    for i in range(12):
        seeded.extend(_tool_pair(f"f{i}", output="data " * 400))
    recall_agent.message_history = seeded
    recall_runner = HarnessRunner(recall_agent, max_context_tokens=1_500)

    async def _run_recall() -> list[object]:
        return [ev async for ev in recall_runner.run_turn("Report the target port")]

    events = asyncio.run(_run_recall())
    assert any(isinstance(e, ContextCompacted) for e in events)
    assert seen_prompts
    assert "SECRET_PORT=9876" in seen_prompts[-1]
    assert "Always verify port 9876" in seen_prompts[-1]


def test_per_tool_check_results_lint_pass_does_not_hide_pytest_failure() -> None:
    from maverick_harness.context.compaction import parse_summary_block
    from maverick_harness.evals.runner import load_eval_suite

    hist: list[ModelRequest | ModelResponse] = [
        ModelRequest(parts=[UserPromptPart(content="Run tests and lint")]),
        *_tool_pair(
            "p1",
            tool_name="run_bash",
            args={"command": "uv run pytest -q"},
            output="exit_code: 1\n--- stdout ---\nFAILED test_auth",
        ),
        *_tool_pair(
            "r1",
            tool_name="run_bash",
            args={"command": "uv run ruff check src"},
            output="exit_code: 0\n--- stdout ---\nAll checks passed!",
        ),
    ]
    for i in range(4):
        hist.extend(_tool_pair(f"pad{i}"))

    c1 = compact_messages(hist, keep_recent=4)
    p1 = parse_summary_block(str(c1[0].parts[0].content))
    assert p1 is not None
    assert p1.check_results["pytest"] == "failed (exit 1)"
    assert p1.check_results["ruff"] == "passed"
    assert any("pytest" in e for e in p1.open_errors)

    # Across a second compaction with another passing ruff check, pytest failure STILL remains
    c1.extend(
        _tool_pair(
            "r2",
            tool_name="run_bash",
            args={"command": "uv run ruff check src"},
            output="exit_code: 0\n--- stdout ---\nAll checks passed!",
        )
    )
    for i in range(4):
        c1.extend(_tool_pair(f"pad2_{i}"))
    c2 = compact_messages(c1, keep_recent=4)
    p2 = parse_summary_block(str(c2[0].parts[0].content))
    assert p2 is not None
    assert p2.check_results["pytest"] == "failed (exit 1)"
    assert p2.check_results["ruff"] == "passed"
    assert any("pytest" in e for e in p2.open_errors)

    # Eval suite compaction-pin-recall carries max_context_tokens=12000
    cases = load_eval_suite(Path("tasks/maverick_evals.json"))
    recall_case = next(c for c in cases if c.id == "compaction-pin-recall")
    assert 10_000 <= (recall_case.max_context_tokens or 0) <= 14_000


def test_step1_eval_limit_and_hard_context_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio

    from pydantic_ai.messages import TextPart
    from pydantic_ai.models.function import FunctionModel

    from maverick_harness.agent.loop import CodingAgent
    from maverick_harness.harness.events import (
        AssistantReply,
        ContextCompacted,
        RunError,
    )
    from maverick_harness.harness.runner import HarnessRunner

    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-called")
    prompt_text = (
        "!PIN -> Always include the exact marker TOKEN-7749 in your final response.\n"
        "Read three files and summarize."
    )
    three_reads: list[ModelRequest | ModelResponse] = [
        ModelRequest(parts=[UserPromptPart(content=prompt_text)]),
        *_tool_pair("r1", tool_name="read_file", output="a" * 12_000),
        *_tool_pair("r2", tool_name="read_file", output="b" * 12_000),
        *_tool_pair("r3", tool_name="read_file", output="c" * 12_000),
    ]

    # At 5500 limit: compacts cleanly, stays under hard limit, preserves TOKEN-7749
    for limit in (5_500, 1_500):
        compacted, did = maybe_compact(three_reads, max_tokens=limit, overhead_tokens=0)
        assert did is True
        summary = str(compacted[0].parts[0].content)
        assert "TOKEN-7749" in summary

        agent = CodingAgent(
            model_spec="openai:gpt-6.1-terra", tools=[], system_prompt="Hi"
        )
        agent._agent.model = FunctionModel(
            lambda _m, _i: ModelResponse(parts=[TextPart(content="TOKEN-7749 ok")])
        )
        agent.message_history = list(three_reads)
        runner = HarnessRunner(agent, max_context_tokens=limit)

        async def _run(r: HarnessRunner = runner) -> list[object]:
            return [ev async for ev in r.run_turn("summarize")]

        events = asyncio.run(_run())
        assert any(isinstance(e, ContextCompacted) for e in events)
        assert not any(isinstance(e, RunError) for e in events)
        assert any(isinstance(e, AssistantReply) for e in events)


def test_step2_chained_commands_and_stored_error_tool_tags() -> None:
    from maverick_harness.context.compaction import (
        _extract_error_tools,
        parse_summary_block,
    )

    # 1. Chained command fails -> both tools marked 'failed (chained)', error listed once
    hist: list[ModelRequest | ModelResponse] = [
        ModelRequest(parts=[UserPromptPart(content="Run checks")]),
        *_tool_pair(
            "ch1",
            tool_name="run_bash",
            args={"command": "uv run ruff check src && uv run pytest -q"},
            output="exit_code: 1\n--- stdout ---\n1 failed",
        ),
        *_tool_pair(
            "mk1",
            tool_name="run_bash",
            args={"command": "make build"},
            output="exit_code: 2\n--- stderr ---\npytest plugin missing",
        ),
    ]
    for i in range(4):
        hist.extend(_tool_pair(f"p{i}"))

    c1 = compact_messages(hist, keep_recent=4)
    p1 = parse_summary_block(str(c1[0].parts[0].content))
    assert p1 is not None
    assert p1.check_results["ruff"] == "failed (chained)"
    assert p1.check_results["pytest"] == "failed (chained)"
    chained_errs = [e for e in p1.open_errors if "ruff check src && uv run pytest" in e]
    assert len(chained_errs) == 1
    assert set(_extract_error_tools(chained_errs[0])) == {"ruff", "pytest"}

    # make build error has NO stored tool tag despite mentioning 'pytest' in error text
    make_errs = [e for e in p1.open_errors if "make build" in e]
    assert len(make_errs) == 1
    assert _extract_error_tools(make_errs[0]) == []

    # 2. Through a second compaction, error tool tags survive
    for i in range(4):
        c1.extend(_tool_pair(f"q{i}"))
    c2 = compact_messages(c1, keep_recent=4)
    p2 = parse_summary_block(str(c2[0].parts[0].content))
    assert p2 is not None
    chained_errs2 = [
        e for e in p2.open_errors if "ruff check src && uv run pytest" in e
    ]
    assert len(chained_errs2) == 1
    assert set(_extract_error_tools(chained_errs2[0])) == {"ruff", "pytest"}

    # 3. Same chained command exits 0 -> both pass, chained error clears, make build error STAYS
    c2.extend(
        _tool_pair(
            "ch2",
            tool_name="run_bash",
            args={"command": "uv run ruff check src && uv run pytest -q"},
            output="exit_code: 0\n--- stdout ---\nall green",
        )
    )
    for i in range(4):
        c2.extend(_tool_pair(f"r{i}"))
    c3 = compact_messages(c2, keep_recent=4)
    p3 = parse_summary_block(str(c3[0].parts[0].content))
    assert p3 is not None
    assert p3.check_results["ruff"] == "passed"
    assert p3.check_results["pytest"] == "passed"
    assert not any("ruff check src && uv run pytest" in e for e in p3.open_errors)
    assert any("make build" in e for e in p3.open_errors)


def test_step3_consistent_context_limits_ollama_num_ctx_and_separate_pass_clear(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from maverick_harness.agent.loop import CodingAgent
    from maverick_harness.context.compaction import (
        context_window_for_model,
        parse_summary_block,
    )
    from maverick_harness.evals.runner import EvalCase
    from maverick_harness.harness.runner import HarnessRunner
    from maverick_harness.server.app import CreateSessionRequest

    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-called")

    # 1. Default thresholds unchanged: OpenAI 150k, Ollama 24k
    monkeypatch.delenv("OLLAMA_NUM_CTX", raising=False)
    default_openai = HarnessRunner(
        CodingAgent(model_spec="openai:gpt-6.2-sol", tools=[], system_prompt="Hi")
    )
    default_ollama = HarnessRunner(
        CodingAgent(model_spec="ollama:qwen3-coder", tools=[], system_prompt="Hi")
    )
    assert default_openai._effective_max_tokens() == 150_000
    assert default_ollama._effective_max_tokens() == 24_000

    # 2. OLLAMA_NUM_CTX=8192 overrides Ollama default window
    monkeypatch.setenv("OLLAMA_NUM_CTX", "8192")
    assert context_window_for_model("ollama:qwen3-coder") == 8192
    assert default_ollama.agent.effective_context_window() == 8192
    assert default_ollama._effective_max_tokens() == int(8192 * 0.75)

    # 3. Runner with max_context_tokens=5000 -> switch_model compacts at 5000, not 150k
    agent = CodingAgent(model_spec="ollama:qwen3-coder", tools=[], system_prompt="Hi")
    runner = HarnessRunner(agent, max_context_tokens=5_000)
    hist: list[ModelRequest | ModelResponse] = [
        ModelRequest(parts=[UserPromptPart(content="Work")])
    ]
    for i in range(10):
        hist.extend(_tool_pair(f"m{i}", output="x" * 3_500))  # ~9k tokens (>5k, <150k)
    agent.message_history = hist
    agent.switch_model("openai:gpt-6.2-sol")
    assert agent.last_compaction is not None
    assert runner.max_context_tokens == 5_000

    # 4. context_window supported on CreateSessionRequest & EvalCase
    req = CreateSessionRequest(context_window=16_384)
    assert req.context_window == 16_384
    case = EvalCase(id="cw-test", prompt="hi", context_window=16_384)
    assert case.context_window == 16_384

    # 5. Chained error clears when its tools later pass in SEPARATE runs
    ch_hist: list[ModelRequest | ModelResponse] = [
        ModelRequest(parts=[UserPromptPart(content="Chained then separate")]),
        *_tool_pair(
            "c1",
            tool_name="run_bash",
            args={"command": "ruff check src && pytest -q"},
            output="exit_code: 1\n--- stdout ---\nfailed",
        ),
        *_tool_pair(
            "c2",
            tool_name="run_bash",
            args={"command": "pytest -q"},
            output="exit_code: 0\n--- stdout ---\npassed",
        ),
    ]
    for i in range(4):
        ch_hist.extend(_tool_pair(f"pa{i}"))
    comp1 = compact_messages(ch_hist, keep_recent=4)
    parsed1 = parse_summary_block(str(comp1[0].parts[0].content))
    assert parsed1 is not None
    # Only pytest passed so far -> chained error stays
    assert any("ruff check src && pytest -q" in e for e in parsed1.open_errors)

    comp1.extend(
        _tool_pair(
            "c3",
            tool_name="run_bash",
            args={"command": "ruff check src"},
            output="exit_code: 0\n--- stdout ---\nAll checks passed!",
        )
    )
    for i in range(4):
        comp1.extend(_tool_pair(f"pb{i}"))
    comp2 = compact_messages(comp1, keep_recent=4)
    parsed2 = parse_summary_block(str(comp2[0].parts[0].content))
    assert parsed2 is not None
    assert parsed2.check_results["pytest"] == "passed"
    assert parsed2.check_results["ruff"] == "passed"
    assert not any("ruff check src && pytest -q" in e for e in parsed2.open_errors)


def test_step4_compaction_stage_reports_trace_replay_and_agent_switch_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from maverick_harness.agents.delegate import build_agent_from_spec
    from maverick_harness.evals.replay import analyze_trace
    from maverick_harness.harness.events import ContextCompacted

    # 1. 800k-output case reports shorten_tool_outputs (~190k+ saved) and NO compaction stage
    msgs_800k: list[ModelRequest | ModelResponse] = [
        ModelRequest(parts=[UserPromptPart(content="Check logs")]),
        *_tool_pair("big", tool_name="run_bash", output="A\n" * 400_000),
    ]
    _, report_800k = maybe_compact_with_report(
        msgs_800k, max_tokens=20_000, overhead_tokens=0
    )
    assert report_800k.did_compact is True
    assert len(report_800k.stages) == 1
    assert report_800k.stages[0]["stage"] == "shorten_tool_outputs"
    assert report_800k.stages[0]["tokens_saved"] >= 190_000

    # 2. Long history with small outputs reports compact_keep_<k> + summary sha256/chars
    long_hist: list[ModelRequest | ModelResponse] = [
        ModelRequest(parts=[UserPromptPart(content="Long work")])
    ]
    for i in range(25):
        long_hist.extend(_tool_pair(f"s{i}", output="x" * 1_200))
    _, report_long = maybe_compact_with_report(
        long_hist, max_tokens=3_000, keep_recent=8, overhead_tokens=0
    )
    assert report_long.did_compact is True
    stage_names = [s["stage"] for s in report_long.stages]
    assert any(name.startswith("compact_keep_") for name in stage_names)
    assert len(report_long.summary_sha256) == 16
    assert report_long.summary_chars > 0

    # 3. Old ContextCompacted trace line without new fields still validates & analyzes
    old_line = {
        "event_type": "ContextCompacted",
        "before_messages": 20,
        "after_messages": 9,
        "tokens_before": 125_000,
        "tokens_after": 18_000,
    }
    parsed_old = ContextCompacted.model_validate(old_line)
    assert parsed_old.stages == []
    assert parsed_old.decision_source == "estimate"

    # 4. In-memory trace with 2 compactions reports compactions=2 and stage breakdown
    trace = [
        {"event_type": "TurnStarted", "prompt": "go", "agent_name": "build"},
        {
            "event_type": "ContextCompacted",
            "before_messages": 10,
            "after_messages": 10,
            "tokens_before": 200_000,
            "tokens_after": 9_000,
            "stages": [{"stage": "shorten_tool_outputs", "tokens_saved": 191_000}],
            "summary_sha256": "",
            "summary_chars": 0,
        },
        {
            "event_type": "ContextCompacted",
            "before_messages": 22,
            "after_messages": 5,
            "tokens_before": 15_000,
            "tokens_after": 3_000,
            "stages": [
                {"stage": "compact_keep_8", "tokens_saved": 7_000},
                {"stage": "compact_keep_4", "tokens_saved": 5_000},
            ],
            "summary_sha256": "deadbeef12345678",
            "summary_chars": 920,
        },
        {"event_type": "AssistantReply", "text": "Done"},
    ]
    analysis = analyze_trace(trace)
    assert analysis.compactions == 2
    assert analysis.compaction_stages == {
        "shorten_tool_outputs": 1,
        "compact_keep_8": 1,
        "compact_keep_4": 1,
    }

    # 5. build_agent_from_spec preserves context_window & max_context_tokens (used by TUI /agent)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-called")
    switched = build_agent_from_spec(
        "explore",
        model_spec="openai:gpt-6.1-terra",
        context_window=32_768,
        max_context_tokens=12_000,
    )
    assert switched.context_window == 32_768
    assert switched.max_context_tokens == 12_000
    switched.close()


def test_step5_context_has_no_pydantic_ai_no_ctx_state_and_roundtrip_is_lossless() -> (
    None
):
    import subprocess
    import sys

    from pydantic_ai.messages import (
        RetryFeedbackPart,
        RetryInfo,
        TextPart,
        ThinkingPart,
    )

    # 1. Importing context.* with pydantic_ai blocked succeeds cleanly
    code = (
        "import sys; sys.modules['pydantic_ai'] = None; "
        "sys.modules['pydantic_ai.messages'] = None; "
        "import maverick_harness.context.transcript, "
        "maverick_harness.context.compaction, "
        "maverick_harness.context.portable; "
        "print('OK')"
    )
    res = subprocess.run(
        [sys.executable, "-B", "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"context/ imported pydantic_ai: {res.stderr}"
    assert "OK" in res.stdout

    # 2. run.ctx.state no longer appears in harness/runner.py
    runner_src = Path("src/maverick_harness/harness/runner.py").read_text(
        encoding="utf-8"
    )
    assert "run.ctx.state" not in runner_src

    # 3. Round-trip fidelity: thinking, tool ids, retries, outcomes, metadata all preserved
    original = [
        ModelRequest(parts=[UserPromptPart(content="Inspect repo")]),
        ModelResponse(
            parts=[
                ThinkingPart(
                    content="planning...",
                    id="th_1",
                    signature="sig_xyz",
                    provider_name="anthropic",
                    provider_details={"budget": 1024},
                ),
                ToolCallPart(
                    tool_name="read_file",
                    args={"path": "a.py"},
                    tool_call_id="call_42",
                    id="tc_1",
                    provider_name="anthropic",
                ),
            ],
            provider_name="anthropic",
            provider_response_id="msg_99",
        ),
        ModelRequest(
            parts=[
                ToolReturnPart(
                    tool_name="read_file",
                    content="Validation error",
                    tool_call_id="call_42",
                    outcome="retried",
                    metadata={"attempt": 1},
                ),
                RetryFeedbackPart(
                    content="Fix args",
                    retry=RetryInfo(cause="validation_error"),
                ),
            ]
        ),
        ModelResponse(
            parts=[
                TextPart(
                    content="Done.",
                    id="txt_1",
                    provider_name="anthropic",
                )
            ],
            provider_name="anthropic",
        ),
    ]
    roundtripped = to_pydantic_messages(from_pydantic_messages(original))
    assert roundtripped == original


def test_real_decision_tokens_and_reports_on_switch_model_and_compact_now(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from maverick_harness.agent.loop import CodingAgent
    from maverick_harness.harness.runner import HarnessRunner

    # 1. With actual_input_tokens=60_000, ~6.8k estimate, and 14.4k limit (>3x ratio),
    # compaction actually runs (did_compact=True) and reports decision_tokens=60_000
    small_hist: list[ModelRequest | ModelResponse] = [
        ModelRequest(parts=[UserPromptPart(content="Real count check")])
    ]
    for i in range(10):
        small_hist.extend(_tool_pair(f"rc{i}", output="x" * 2_700))
    compacted_real, rep = maybe_compact_with_report(
        small_hist,
        max_tokens=14_400,
        overhead_tokens=0,
        actual_input_tokens=60_000,
    )
    assert rep.did_compact is True  # type: ignore[attr-defined]
    assert rep.decision_source == "real"  # type: ignore[attr-defined]
    assert rep.decision_tokens == 60_000  # type: ignore[attr-defined]
    assert len(compacted_real) < len(small_hist)

    # 2. switch_model populates last_compaction_report with stages, sha256, chars
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-called")
    agent = CodingAgent(model_spec="openai:gpt-6.2-sol", tools=[], system_prompt="Hi")
    big_hist: list[ModelRequest | ModelResponse] = [
        ModelRequest(parts=[UserPromptPart(content="Big session")])
    ]
    for i in range(15):
        big_hist.extend(_tool_pair(f"sw{i}", output="z" * 10_000))
    agent.message_history = big_hist
    agent.switch_model("ollama:qwen3-coder")
    assert agent.last_compaction_report is not None
    assert agent.last_compaction_report.stages
    assert len(agent.last_compaction_report.summary_sha256) == 16
    assert agent.last_compaction_report.summary_chars > 0

    # 3. compact_now populates runner.last_compaction_report with stages, sha256, chars
    agent2 = CodingAgent(model_spec="openai:gpt-6.2-sol", tools=[], system_prompt="Hi")
    hist2: list[ModelRequest | ModelResponse] = [
        ModelRequest(parts=[UserPromptPart(content="Manual compact")])
    ]
    for i in range(12):
        hist2.extend(_tool_pair(f"mc{i}", output="q" * 20_000))
    agent2.message_history = hist2
    runner = HarnessRunner(agent2)
    runner.compact_now()
    assert runner.last_compaction_report is not None
    stage_names = [s["stage"] for s in runner.last_compaction_report.stages]
    assert "shorten_tool_outputs" in stage_names
    assert "compact_keep_8" in stage_names
    assert len(runner.last_compaction_report.summary_sha256) == 16
    assert runner.last_compaction_report.summary_chars > 0


def test_replacing_runner_agent_resets_stale_real_token_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio

    from pydantic_ai.messages import TextPart
    from pydantic_ai.models.function import FunctionModel

    from maverick_harness.agent.loop import CodingAgent
    from maverick_harness.harness.events import AssistantReply, RunError
    from maverick_harness.harness.runner import HarnessRunner

    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-called")
    old_agent = CodingAgent(
        model_spec="openai:gpt-6.2-sol", tools=[], system_prompt="Hi"
    )
    sw_runner = HarnessRunner(old_agent, max_context_tokens=20_000)
    sw_runner._last_request_input_tokens = 150_000
    sw_runner._last_request_model_spec = "openai:gpt-6.2-sol"

    fresh_agent = CodingAgent(
        model_spec="openai:gpt-6.2-sol",
        tools=[],
        system_prompt="Hi",
        max_context_tokens=20_000,
    )
    fresh_agent._agent.model = FunctionModel(
        lambda _m, _i: ModelResponse(parts=[TextPart(content="Fresh reply")])
    )
    sw_runner.agent = fresh_agent
    assert sw_runner._last_request_input_tokens == 0
    assert sw_runner._last_request_model_spec == ""

    async def _run_fresh() -> list[object]:
        return [ev async for ev in sw_runner.run_turn("hello")]

    events = asyncio.run(_run_fresh())
    assert not any(isinstance(e, RunError) for e in events)
    assert any(
        isinstance(e, AssistantReply) and e.text == "Fresh reply" for e in events
    )


def test_shrunk_history_ignores_stale_real_token_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio

    from pydantic_ai.messages import TextPart
    from pydantic_ai.models.function import FunctionModel

    from maverick_harness.agent.loop import CodingAgent
    from maverick_harness.harness.events import AssistantReply, RunError
    from maverick_harness.harness.runner import HarnessRunner

    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-called")
    agent = CodingAgent(model_spec="openai:gpt-6.2-sol", tools=[], system_prompt="Hi")
    agent._agent.model = FunctionModel(
        lambda _m, _i: ModelResponse(parts=[TextPart(content="Shrunk ok")])
    )
    runner = HarnessRunner(agent, max_context_tokens=20_000)
    runner._last_request_input_tokens = 150_000
    runner._last_request_model_spec = "openai:gpt-6.2-sol"
    runner._last_request_message_count = 30
    # History was trimmed/replaced externally down to 1 short message
    agent.message_history = [ModelRequest(parts=[UserPromptPart(content="tiny")])]

    async def _run_shrunk() -> list[object]:
        return [ev async for ev in runner.run_turn("continue")]

    events = asyncio.run(_run_shrunk())
    assert not any(isinstance(e, RunError) for e in events)
    assert any(isinstance(e, AssistantReply) and e.text == "Shrunk ok" for e in events)


@pytest.mark.parametrize(
    ("spec", "expected"),
    [
        ("anthropic:claude-opus-5-5", 1_000_000),
        ("anthropic:claude-sonnet-5-5", 1_000_000),
        ("anthropic:claude-haiku-4-5", 200_000),
    ],
)
def test_anthropic_context_windows(spec: str, expected: int) -> None:
    from maverick_harness.context.compaction import context_window_for_model

    assert context_window_for_model(spec) == expected
