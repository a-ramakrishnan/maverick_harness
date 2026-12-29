import asyncio
import re
import subprocess
import sys
from pathlib import Path

import pytest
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

from maverick_harness.agent.loop import CodingAgent
from maverick_harness.agent.prompts import build_system_prompt
from maverick_harness.context.compaction import (
    READ_ONLY_TOOLS,
    maybe_compact_with_report,
    shorten_tool_outputs,
)
from maverick_harness.context.output_store import OutputStore
from maverick_harness.context.transcript import (
    TextItem,
    ToolCallItem,
    ToolResultItem,
    TranscriptMessage,
)
from maverick_harness.harness.events import AssistantReply, ToolCallStarted
from maverick_harness.harness.runner import HarnessRunner
from maverick_harness.permissions.policy import Decision, PermissionPolicy
from maverick_harness.tools.recall import make_recall_tool
from maverick_harness.tools.registry import get_tools


def test_step1_output_store_slices_immutability_eviction_and_isolation() -> None:
    store = OutputStore()
    lines = [f"line-{i:04d}-payload" for i in range(1, 5001)]
    full = "\n".join(lines)
    store.put("c1", full)

    sliced = store.get_lines("c1", start_line=2000, end_line=2010)
    assert sliced is not None
    assert "[c1 — lines 2000..2010 of 5000]" in sliced
    for n in range(2000, 2011):
        assert f"{n:>4} | line-{n:04d}-payload" in sliced

    # overwrite=False keeps the first full text unchanged (used by compaction)
    store.put("c1", "shortened copy", overwrite=False)
    assert "line-2005-payload" in (store.get_lines("c1", 2005, 2005) or "")

    # Default put() overwrites when a call_id is reused across turns (F48)
    store.put("c1", "fresh turn payload")
    assert "fresh turn payload" in (store.get_lines("c1", 1, 1) or "")

    # Size cap drops the oldest id first
    tiny = OutputStore(max_bytes=50)
    tiny.put("old", "a" * 30)
    tiny.put("mid", "b" * 30)
    assert tiny.get_lines("old") is None
    assert tiny.get_lines("mid") is not None

    # Importing context.output_store with pydantic_ai blocked succeeds
    code = (
        "import sys; sys.modules['pydantic_ai'] = None; "
        "import maverick_harness.context.output_store; print('OK')"
    )
    res = subprocess.run(
        [sys.executable, "-B", "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0
    assert "OK" in res.stdout


def test_step2_shorten_stores_original_and_preserves_nostore_format() -> None:
    body = "\n".join(f"row-{i:05d} " + ("x" * 100) for i in range(1, 8001))
    transcript = [
        TranscriptMessage(role="request", parts=[TextItem(content="Check logs")]),
        TranscriptMessage(
            role="response",
            parts=[ToolCallItem(tool_name="run_bash", args={}, tool_call_id="c17")],
        ),
        TranscriptMessage(
            role="request",
            parts=[
                ToolResultItem(tool_name="run_bash", content=body, tool_call_id="c17")
            ],
        ),
    ]

    # Without store: legacy note preserved
    no_store_msgs, rep_no = maybe_compact_with_report(
        transcript, max_tokens=20_000, overhead_tokens=0
    )
    assert rep_no.did_compact is True
    no_store_text = str(no_store_msgs[2].parts[0].content)  # type: ignore[union-attr]
    assert "rerun the command to see them" in no_store_text

    # With store: original stored, note names call_id and total lines, slice matches original
    store = OutputStore()
    with_store_msgs = shorten_tool_outputs(
        transcript, max_tokens=20_000, overhead_tokens=0, store=store
    )
    with_store_text = str(with_store_msgs[2].parts[0].content)  # type: ignore[union-attr]
    assert "recall_output('c17', start_line, end_line)" in with_store_text
    assert "of 8,000 lines cut" in with_store_text
    assert "c17" in store
    mid = store.get_lines("c17", 4000, 4002)
    assert mid is not None
    assert "row-04000" in mid
    assert "row-04002" in mid

    # Call and result remain paired
    call_part = with_store_msgs[1].parts[0]
    res_part = with_store_msgs[2].parts[0]
    assert isinstance(call_part, ToolCallItem)
    assert isinstance(res_part, ToolResultItem)
    assert call_part.tool_call_id == res_part.tool_call_id == "c17"


def test_step3_recall_tool_registry_policy_and_prompts() -> None:
    store = OutputStore()
    store.put("abc", "alpha\nbeta\ngamma")
    recall_fn = make_recall_tool(store)
    assert "beta" in recall_fn("abc", 2, 2)
    assert "no longer available" in recall_fn("missing", 1, 10)

    # Registry includes recall_output only when store is passed
    without_store = [fn.__name__ for fn in get_tools(read_only=True)]
    with_store = [fn.__name__ for fn in get_tools(read_only=True, store=store)]
    assert "recall_output" not in without_store
    assert "recall_output" in with_store

    # Default policy allows recall_output without prompting
    policy = PermissionPolicy(auto_approve=False)
    decision, _ = policy.evaluate("recall_output", {"call_id": "abc"})
    assert decision == Decision.ALLOW

    # System prompts mention recall_output for both build and explore
    assert "recall_output" in build_system_prompt(read_only=False)
    assert "recall_output" in build_system_prompt(read_only=True)


def test_step4_e2e_recall_after_shortening_compact_now_reset_and_agent_swap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-called")

    big_lines = [
        f"entry-{i:04d}-" + ("SECRET_MIDDLE_MARKER_99" if i == 1500 else ("x" * 60))
        for i in range(1, 3001)
    ]
    big_payload = "\n".join(big_lines)  # ~210k chars (> 50k tokens)

    def dump_log() -> str:
        """Emit a very large log."""
        return big_payload

    def _run_e2e(disable_put: bool = False) -> tuple[list[object], CodingAgent]:
        store = OutputStore()
        if disable_put:
            monkeypatch.setattr(store, "put", lambda _cid, _txt: None)
        recall_fn = make_recall_tool(store)
        agent = CodingAgent(
            model_spec="openai:gpt-6.1-terra",
            tools=[dump_log, recall_fn],
            system_prompt="Inspect log.",
            policy=PermissionPolicy(auto_approve=True),
        )
        agent.output_store = store

        step = 0

        def fake_model(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
            nonlocal step
            step += 1
            if step == 1:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="dump_log", args={}, tool_call_id="log_call_1"
                        )
                    ]
                )
            if step == 2:
                # Extract call_id from shortened output note and call recall_output
                last_req = messages[-1]
                assert isinstance(last_req, ModelRequest)
                ret = last_req.parts[0]
                assert isinstance(ret, ToolReturnPart)
                m = re.search(r"recall_output\('([^']+)'", str(ret.content))
                if m is None:
                    return ModelResponse(
                        parts=[TextPart(content=f"No recall note: {ret.content[:120]}")]
                    )
                cid = m.group(1)
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="recall_output",
                            args={"call_id": cid, "start_line": 1499, "end_line": 1501},
                            tool_call_id="recall_1",
                        )
                    ]
                )
            # Echo the recalled snippet in the final reply
            last_req = messages[-1]
            assert isinstance(last_req, ModelRequest)
            ret = last_req.parts[0]
            assert isinstance(ret, ToolReturnPart)
            return ModelResponse(parts=[TextPart(content=f"Found: {ret.content}")])

        agent._agent.model = FunctionModel(fake_model)
        runner = HarnessRunner(agent, max_context_tokens=12_000)

        async def _collect() -> list[object]:
            return [ev async for ev in runner.run_turn("Find line 1500")]

        return asyncio.run(_collect()), agent

    events, agent = _run_e2e(disable_put=False)
    replies = [e for e in events if isinstance(e, AssistantReply)]
    assert len(replies) == 1
    assert "SECRET_MIDDLE_MARKER_99" in replies[0].text

    # No rerun of dump_log: called once, recall_output called once
    tool_names = [e.tool_name for e in events if isinstance(e, ToolCallStarted)]
    assert tool_names == ["dump_log", "recall_output"]

    # Mutation check: with store.put disabled, recall_output is not promised and marker is not recovered
    mutated_events, _ = _run_e2e(disable_put=True)
    mutated_replies = [e for e in mutated_events if isinstance(e, AssistantReply)]
    assert "SECRET_MIDDLE_MARKER_99" not in mutated_replies[0].text
    assert "No recall note:" in mutated_replies[0].text

    # compact_now() also stores outputs it cuts
    runner2 = HarnessRunner(agent, max_context_tokens=12_000)
    agent.message_history = [
        ModelRequest(parts=[UserPromptPart(content="Manual compact")]),
        ModelResponse(
            parts=[ToolCallPart(tool_name="dump_log", args={}, tool_call_id="mc_99")]
        ),
        ModelRequest(
            parts=[
                ToolReturnPart(
                    tool_name="dump_log", content=big_payload, tool_call_id="mc_99"
                )
            ]
        ),
    ]
    runner2.compact_now()
    assert "SECRET_MIDDLE_MARKER_99" in (
        agent.output_store.get_lines("mc_99", 1500, 1500) or ""
    )

    # After reset(), old ids are no longer available
    runner2.reset()
    assert agent.output_store.get_lines("mc_99", 1, 5) is None
    assert "no longer available" in make_recall_tool(agent.output_store)("mc_99")

    # After /agent swap (runner.agent = fresh_agent), new agent's store starts empty
    fresh_agent = CodingAgent(
        model_spec="openai:gpt-6.1-terra", tools=[], system_prompt="Hi"
    )
    runner2.agent = fresh_agent
    assert len(runner2.agent.output_store) == 0
    assert "no longer available" in make_recall_tool(runner2.agent.output_store)(
        "log_call_1"
    )


def test_output_store_polish_fixes() -> None:
    # 1. Wide-line 12,000-char cap stops on whole lines with accurate header & continue note
    store = OutputStore()
    wide_lines = [f"row-{i:03d}-" + ("W" * 240) for i in range(1, 301)]
    store.put("wide", "\n".join(wide_lines))
    sliced = store.get_lines("wide", 1, 200)
    assert sliced is not None
    assert "[truncated; continue from line " in sliced
    first_header = sliced.splitlines()[0]
    m_hdr = re.match(r"\[wide — lines 1\.\.(\d+) of 300\]", first_header)
    assert m_hdr is not None
    last_shown = int(m_hdr.group(1))
    assert last_shown < 200
    assert f"continue from line {last_shown + 1}]" in sliced

    # 2. start_line past the end returns a clear message instead of an empty inverted range
    past = store.get_lines("wide", 6000, 6100)
    assert past is not None
    assert "output has only 300 lines" in past

    # 3. Over-size output (> store cap) does NOT promise recall_output
    tiny_store = OutputStore(max_bytes=1024)
    big_text = "\n".join(f"line-{i:04d} " + ("z" * 100) for i in range(1, 501))
    transcript = [
        TranscriptMessage(role="request", parts=[TextItem(content="Check")]),
        TranscriptMessage(
            role="response",
            parts=[
                ToolCallItem(tool_name="run_bash", args={}, tool_call_id="oversize")
            ],
        ),
        TranscriptMessage(
            role="request",
            parts=[
                ToolResultItem(
                    tool_name="run_bash", content=big_text, tool_call_id="oversize"
                )
            ],
        ),
    ]
    out_tiny = shorten_tool_outputs(
        transcript, max_tokens=2_000, overhead_tokens=0, force=True, store=tiny_store
    )
    assert "oversize" not in tiny_store
    tiny_note = str(out_tiny[2].parts[0].content)  # type: ignore[union-attr]
    assert "recall_output" not in tiny_note
    assert "rerun the command to see them" in tiny_note

    # 4. Second shortening (32k -> 8k) keeps the original total line count from the store
    full_store = OutputStore()
    very_big = "\n".join(f"orig-{i:04d} " + ("q" * 80) for i in range(1, 1201))
    t2 = [
        TranscriptMessage(role="request", parts=[TextItem(content="Check")]),
        TranscriptMessage(
            role="response",
            parts=[ToolCallItem(tool_name="run_bash", args={}, tool_call_id="c_two")],
        ),
        TranscriptMessage(
            role="request",
            parts=[
                ToolResultItem(
                    tool_name="run_bash", content=very_big, tool_call_id="c_two"
                )
            ],
        ),
    ]
    first_pass = shorten_tool_outputs(
        t2, max_tokens=5_000, overhead_tokens=0, force=True, store=full_store
    )
    # Now add a newer tool call so c_two becomes an older result (8k char cap)
    first_pass.extend(
        [
            TranscriptMessage(
                role="response",
                parts=[
                    ToolCallItem(tool_name="read_file", args={}, tool_call_id="c_new")
                ],
            ),
            TranscriptMessage(
                role="request",
                parts=[
                    ToolResultItem(
                        tool_name="read_file", content="ok", tool_call_id="c_new"
                    )
                ],
            ),
        ]
    )
    second_pass = shorten_tool_outputs(
        first_pass, max_tokens=1_000, overhead_tokens=0, force=True, store=full_store
    )
    second_note = str(second_pass[2].parts[0].content)  # type: ignore[union-attr]
    assert "of 1,200 lines cut; use recall_output('c_two'" in second_note

    # 5. recall_output is treated as a read-only tool in compaction summary trimming
    assert "recall_output" in READ_ONLY_TOOLS


def test_f207_read_file_directs_saved_output_id_to_recall_output(
    tmp_path: Path,
) -> None:
    from maverick_harness.tools.files import make_file_tools
    from maverick_harness.tools.registry import get_tools

    # 1. In-memory store via make_file_tools
    store = OutputStore()
    store.put("call_saved_42", "line one\nline two\nline three")
    ro_tools, _ = make_file_tools(workspace_root=tmp_path, store=store)
    read_fn = next(fn for fn in ro_tools if fn.__name__ == "read_file")

    err = read_fn("call_saved_42", start_line=10, end_line=50)
    assert err.startswith("Error:")
    assert "recall_output('call_saved_42', start_line=10, end_line=50)" in err

    # Also recognizes "<id>.txt" variant and points to the real id
    err_txt = read_fn("call_saved_42.txt")
    assert err_txt.startswith("Error:")
    assert "recall_output('call_saved_42', start_line=1, end_line=200)" in err_txt

    # Unrelated missing file keeps the normal error
    missing = read_fn("does_not_exist.py")
    assert missing == "Error: file not found: does_not_exist.py"

    # Real workspace file with the same name as a saved output id still reads the file
    (tmp_path / "call_saved_42").write_text("workspace content\n", encoding="utf-8")
    real_out = read_fn("call_saved_42")
    assert "workspace content" in real_out

    # Secret files and path traversal remain blocked even if stored
    store.put(".env", "fake")
    assert "blocked" in read_fn(".env").lower()
    assert "escapes workspace root" in read_fn("../call_saved_42").lower()

    # 2. Disk-backed store after simulated restart + get_tools integration
    session_dir = tmp_path / "outputs" / "web" / "sess-f207"
    writer_store = OutputStore(session_dir=session_dir)
    writer_store.put("web_abcdef1234", "saved web payload line 1\nline 2")

    reloaded_store = OutputStore(session_dir=session_dir)
    tools = get_tools(
        read_only=True,
        workspace_root=tmp_path,
        store=reloaded_store,
        include_lsp=False,
    )
    reg_read = next(fn for fn in tools if fn.__name__ == "read_file")
    reg_recall = next(fn for fn in tools if fn.__name__ == "recall_output")

    hint = reg_read("web_abcdef1234")
    assert hint.startswith("Error:")
    assert "recall_output('web_abcdef1234'" in hint
    recalled = reg_recall("web_abcdef1234", start_line=1, end_line=20)
    assert "saved web payload line 1" in recalled
