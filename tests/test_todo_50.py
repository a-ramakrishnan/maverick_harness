"""Tests for TODO #50: ACP load_session replays tool calls, diffs, statuses, and stops."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest
from acp import schema as s
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import FunctionModel

from maverick_harness.acp.server import _REPLAY_OUTPUT_CHARS, MelAcpAgent
from maverick_harness.store.sessions import (
    SessionStore,
    StoredSession,
    serialize_messages,
)


class _FakeConn:
    """Minimal ACP client connection capturing session_update calls in order."""

    def __init__(self) -> None:
        self.updates: list[tuple[str, Any]] = []

    async def session_update(self, session_id: str, update: Any, **kwargs: Any) -> None:
        del kwargs
        self.updates.append((session_id, update))


def _load_replayed_updates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    history: list[ModelMessage],
    *,
    session_id: str = "acp-replay-1",
    workspace: Path | None = None,
) -> list[Any]:
    ws = workspace or (tmp_path / "ws")
    ws.mkdir(parents=True, exist_ok=True)
    db_path = tmp_path / "acp_replay.db"

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda _spec: FunctionModel(
            lambda _m, _i: ModelResponse(parts=[TextPart(content="ok")])
        ),
    )

    store = SessionStore(db_path=db_path, exclusive_lock=False)
    try:
        store.save_session(
            StoredSession(
                session_id=session_id,
                title="Replay test",
                agent_name="build",
                model_spec="openai:gpt-6.1-terra",
                sandbox_type="local",
                workspace_root=str(ws),
                turns=1,
                conversation_json=serialize_messages(history),
            )
        )
    finally:
        store.close()

    async def _run() -> list[Any]:
        agent = MelAcpAgent(acp_db_path=db_path)
        conn = _FakeConn()
        agent.on_connect(conn)  # type: ignore[arg-type]
        try:
            await agent.load_session(cwd=str(ws), session_id=session_id, mcp_servers=[])
            return [u for _sid, u in conn.updates]
        finally:
            await agent.close_all()

    return asyncio.run(_run())


def test_50_replays_tool_calls_completed_and_cancelled_between_prompts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart(content="Can you add Hello World")]),
        ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="write_file",
                    args={"path": "hello.txt", "content": "Hello World\n"},
                    tool_call_id="tc_write",
                ),
                ToolCallPart(
                    tool_name="run_bash",
                    args={"command": "cat hello.txt"},
                    tool_call_id="tc_bash",
                ),
            ]
        ),
        ModelRequest(
            parts=[
                ToolReturnPart(
                    tool_name="write_file",
                    content="Wrote 12 chars",
                    tool_call_id="tc_write",
                ),
                ToolReturnPart(
                    tool_name="run_bash",
                    content="Cancelled by user.",
                    tool_call_id="tc_bash",
                ),
            ]
        ),
        ModelRequest(parts=[UserPromptPart(content="create bye.txt")]),
    ]

    updates = _load_replayed_updates(tmp_path, monkeypatch, history)
    assert len(updates) == 6
    assert isinstance(updates[0], s.UserMessageChunk)
    assert isinstance(updates[0].content, s.TextContentBlock)
    assert updates[0].content.text == "Can you add Hello World"

    assert isinstance(updates[1], s.ToolCallStart)
    assert updates[1].tool_call_id == "tc_write"
    assert updates[1].content is None  # write_file skips diff on replay

    assert isinstance(updates[2], s.ToolCallProgress)
    assert updates[2].tool_call_id == "tc_write"
    assert updates[2].status == "completed"
    assert updates[2].raw_output == "Wrote 12 chars"

    assert isinstance(updates[3], s.ToolCallStart)
    assert updates[3].tool_call_id == "tc_bash"

    assert isinstance(updates[4], s.ToolCallProgress)
    assert updates[4].tool_call_id == "tc_bash"
    assert updates[4].status == "failed"
    assert updates[4].raw_output == "Cancelled by user."

    assert isinstance(updates[5], s.UserMessageChunk)
    assert isinstance(updates[5].content, s.TextContentBlock)
    assert updates[5].content.text == "create bye.txt"


def test_50_inserts_stopped_separator_for_empty_stopped_turn_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Back-to-back user messages with no output at all -> _(stopped)_ separator
    history_empty_turn: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart(content="first stopped prompt")]),
        ModelRequest(parts=[UserPromptPart(content="second prompt")]),
    ]
    updates_empty = _load_replayed_updates(
        tmp_path / "empty", monkeypatch, history_empty_turn
    )
    assert len(updates_empty) == 3
    assert isinstance(updates_empty[0], s.UserMessageChunk)
    assert isinstance(updates_empty[1], s.AgentMessageChunk)
    assert isinstance(updates_empty[1].content, s.TextContentBlock)
    assert updates_empty[1].content.text == "_(stopped)_"
    assert isinstance(updates_empty[2], s.UserMessageChunk)

    # Turn with normal text reply -> no _(stopped)_ separator
    history_normal: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart(content="hi")]),
        ModelResponse(parts=[TextPart(content="hello!")]),
        ModelRequest(parts=[UserPromptPart(content="bye")]),
    ]
    updates_normal = _load_replayed_updates(
        tmp_path / "normal", monkeypatch, history_normal
    )
    assert len(updates_normal) == 3
    assert isinstance(updates_normal[0], s.UserMessageChunk)
    assert isinstance(updates_normal[1], s.AgentMessageChunk)
    assert isinstance(updates_normal[1].content, s.TextContentBlock)
    assert updates_normal[1].content.text == "hello!"
    assert isinstance(updates_normal[2], s.UserMessageChunk)


def test_50_edit_file_carries_diff_and_write_file_omits_diff(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "ws_diff"
    ws.mkdir()
    # Even if today's file on disk differs, write_file must NOT synthesize a diff
    (ws / "written.txt").write_text("today's newer content\n", encoding="utf-8")

    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart(content="edit and write")]),
        ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="edit_file",
                    args={
                        "path": "app.py",
                        "old_text": "x = 1",
                        "new_text": "x = 2",
                    },
                    tool_call_id="tc_edit",
                ),
                ToolCallPart(
                    tool_name="write_file",
                    args={"path": "written.txt", "content": "historical content\n"},
                    tool_call_id="tc_write",
                ),
            ]
        ),
        ModelRequest(
            parts=[
                ToolReturnPart(
                    tool_name="edit_file",
                    content="Edited app.py",
                    tool_call_id="tc_edit",
                ),
                ToolReturnPart(
                    tool_name="write_file",
                    content="Wrote 19 chars",
                    tool_call_id="tc_write",
                ),
            ]
        ),
    ]

    updates = _load_replayed_updates(tmp_path, monkeypatch, history, workspace=ws)
    starts = {u.tool_call_id: u for u in updates if isinstance(u, s.ToolCallStart)}
    progresses = {
        u.tool_call_id: u for u in updates if isinstance(u, s.ToolCallProgress)
    }

    edit_start = starts["tc_edit"]
    assert edit_start.content is not None and len(edit_start.content) == 1
    diff_block = edit_start.content[0]
    assert isinstance(diff_block, s.FileEditToolCallContent)
    assert diff_block.old_text == "x = 1"
    assert diff_block.new_text == "x = 2"

    write_start = starts["tc_write"]
    assert write_start.content is None
    write_prog = progresses["tc_write"]
    assert write_prog.content is not None
    assert not any(isinstance(b, s.FileEditToolCallContent) for b in write_prog.content)


def test_50_truncates_long_output_and_marks_missing_result_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    huge_output = "Z" * 10_000
    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart(content="check tools")]),
        ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="read_file",
                    args={"path": "big.log"},
                    tool_call_id="tc_huge",
                ),
                ToolCallPart(
                    tool_name="run_bash",
                    args={"command": "echo orphan"},
                    tool_call_id="tc_missing",
                ),
            ]
        ),
        ModelRequest(
            parts=[
                ToolReturnPart(
                    tool_name="read_file",
                    content=huge_output,
                    tool_call_id="tc_huge",
                ),
            ]
        ),
    ]

    updates = _load_replayed_updates(tmp_path, monkeypatch, history)
    progresses = {
        u.tool_call_id: u for u in updates if isinstance(u, s.ToolCallProgress)
    }

    huge_prog = progresses["tc_huge"]
    assert huge_prog.status == "completed"
    assert isinstance(huge_prog.raw_output, str)
    assert huge_prog.raw_output.endswith("… (truncated)")
    assert (
        _REPLAY_OUTPUT_CHARS <= len(huge_prog.raw_output) <= _REPLAY_OUTPUT_CHARS + 20
    )

    missing_prog = progresses["tc_missing"]
    assert missing_prog.status == "failed"
    assert missing_prog.raw_output == "No result was recorded."
