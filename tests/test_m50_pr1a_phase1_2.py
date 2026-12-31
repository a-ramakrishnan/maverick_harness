"""Tests for M50 PR 1A Phases 1 & 2: live text, stages, streaming redaction, and F233 local date."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import threading
import time
from collections.abc import AsyncIterator
from datetime import date
from pathlib import Path
from typing import Any
from unittest.mock import patch

from fastapi.testclient import TestClient
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    UserPromptPart,
)
from pydantic_ai.models.function import (
    AgentInfo,
    DeltaThinkingPart,
    DeltaToolCall,
    FunctionModel,
)

from maverick_harness.agent.loop import CodingAgent
from maverick_harness.agent.prompts import build_system_prompt
from maverick_harness.agent.pydantic_adapter import from_pydantic_messages
from maverick_harness.agent.routing import ModelsConfig
from maverick_harness.context.compaction import (
    DATE_NOTE_PREFIX,
    StreamingSecretRedactor,
    compact_messages,
    extract_pinned_instructions,
    format_date_note,
    is_date_note,
    redact_secrets,
)
from maverick_harness.harness.events import (
    AssistantNote,
    AssistantReply,
    AssistantTextDelta,
    TurnStage,
)
from maverick_harness.harness.runner import HarnessRunner
from maverick_harness.permissions.policy import PermissionPolicy
from maverick_harness.sandbox.local import LocalSandbox
from maverick_harness.server.app import create_app
from maverick_harness.store.sessions import SessionStore
from maverick_harness.store.tui_sessions import (
    build_ui_events_from_history,
    derive_title_from_history,
)

_GIT_ENV = {
    **os.environ,
    "GIT_AUTHOR_NAME": "Test",
    "GIT_AUTHOR_EMAIL": "test@example.com",
    "GIT_COMMITTER_NAME": "Test",
    "GIT_COMMITTER_EMAIL": "test@example.com",
}


def _init_git_repo(repo: Path) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    (repo / "app.py").write_text("x = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(
        ["git", "commit", "-q", "-m", "init"],
        cwd=repo,
        env=_GIT_ENV,
        check=True,
    )


def _parse_sse_events(body: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for line in body.splitlines():
        if line.startswith("data: "):
            out.append(json.loads(line[6:]))
    return out


def _make_client(
    tmp_path: Path,
    repo: Path,
    *,
    live_text_flush_seconds: float = 0.01,
) -> tuple[TestClient, dict[str, str], Path]:
    db_path = tmp_path / "sessions.db"
    app = create_app(
        default_workspace_root=repo,
        api_token="m50-tok",
        sessions_db_path=db_path,
        telemetry_db_path=tmp_path / "telemetry.db",
        provenance_db_path=tmp_path / "provenance.db",
        traces_dir=tmp_path / "traces",
        outputs_dir=tmp_path / "outputs",
        allow_api_auto_approve=True,
        mcp_enabled=False,
        live_text_flush_seconds=live_text_flush_seconds,
    )
    return (
        TestClient(app, base_url="http://127.0.0.1:8000"),
        {"Authorization": "Bearer m50-tok"},
        db_path,
    )


def _create_session(
    client: TestClient,
    headers: dict[str, str],
    *,
    permission_mode: str = "full_access",
    auto_approve: bool = True,
) -> str:
    resp = client.post(
        "/api/sessions",
        json={
            "agent_name": "build",
            "model_spec": "openai:gpt-5",
            "permission_mode": permission_mode,
            "auto_approve": auto_approve,
        },
        headers=headers,
    )
    assert resp.status_code == 200, resp.text
    return str(resp.json()["session_id"])


def _has_tool_return(messages: list[ModelMessage]) -> bool:
    return any(
        getattr(part, "part_kind", "") == "tool-return"
        for msg in messages[-1:]
        for part in getattr(msg, "parts", ())
    )


# ---------------------------------------------------------------------------
# 1. StreamingSecretRedactor unit tests
# ---------------------------------------------------------------------------


def test_streaming_secret_redactor_blocks_split_secrets_across_chunks() -> None:
    cases = [
        ("Key is ", "sk-ant-", "1234567890abcdef1234", " ok."),
        ("GH: ", "ghp_123456", "7890abcdefghijklmnop", "\nDone"),
        ("AWS ", "AKIAIOSFOD", "NN7EXAMPLE", " end"),
        (
            "Auth ",
            "Bearer ",
            "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.abc1234567890",
            " ok",
        ),
        ("Authorization", ": ", "Bearer ", "supersecrettoken123456", "\nnext"),
        ("API_KEY", " = ", "topsecretvalue999", " done"),
        ('"password": ', '"my secret ', 'pass value"', ", ok"),
        ("URL https://alice:my", "secretpw@db.internal/app", " ready"),
        ("Visit https://ex.com?api_key=", "abc987654", " now"),
    ]
    forbidden_substrings = [
        "1234567890abcdef1234",
        "7890abcdefghijklmnop",
        "NN7EXAMPLE",
        "eyJhbGciOiJIUzI1NiJ9",
        "supersecrettoken123456",
        "topsecretvalue999",
        "my secret pass value",
        "secretpw",
        "abc987654",
    ]
    for chunks, secret in zip(cases, forbidden_substrings, strict=True):
        redactor = StreamingSecretRedactor()
        emitted: list[str] = []
        for ch in chunks:
            piece = redactor.feed(ch)
            assert secret not in piece, f"Leaked {secret!r} in live piece {piece!r}"
            emitted.append(piece)
        tail = redactor.flush()
        assert secret not in tail, f"Leaked {secret!r} in flush {tail!r}"
        emitted.append(tail)
        combined = "".join(emitted)
        assert "[REDACTED]" in combined
        assert secret not in combined

    # Ordinary prose streams smoothly word-by-word before newline.
    prose = StreamingSecretRedactor()
    assert prose.feed("Hello ") == "Hello "
    assert prose.feed("wor") == ""
    assert prose.feed("ld ") == "world "
    assert prose.flush() == ""


# ---------------------------------------------------------------------------
# 2. Live text pieces, rate limiting, no persistence of live events, opt-in
# ---------------------------------------------------------------------------


def test_phase1_live_text_pieces_redaction_coalescing_and_opt_in(
    tmp_path: Path,
) -> None:
    """Live text arrives in pieces, equals saved answer, redacts split secrets,
    is not saved/counted on reload, coalesces bursts, and is omitted for legacy clients."""
    repo = tmp_path / "repo"
    _init_git_repo(repo)

    async def stream_fn(
        messages: list[ModelMessage], _info: AgentInfo
    ) -> AsyncIterator[str | dict[int, DeltaToolCall] | dict[int, DeltaThinkingPart]]:
        yield {0: DeltaThinkingPart(content="Considering the answer...")}
        # Emit a split secret + several small prose chunks.
        for piece in [
            "Here ",
            "is ",
            "the ",
            "key ",
            "sk-ant-",
            "secret1234567890abcd",
            " and ",
            "all ",
            "is ",
            "done.",
        ]:
            yield piece
            await asyncio.sleep(0.015)

    with patch(
        "maverick_harness.agent.loop.create_model",
        return_value=FunctionModel(stream_function=stream_fn),
    ):
        client, headers, db_path = _make_client(
            tmp_path, repo, live_text_flush_seconds=0.06
        )
        with client:
            sid = _create_session(client, headers)

            # 1. Opt-in live request receives TurnStage + AssistantTextDelta pieces + AssistantReply.
            resp = client.post(
                f"/api/sessions/{sid}/turns",
                json={"prompt": "explain", "include_live": True},
                headers=headers,
            )
            assert resp.status_code == 200, resp.text
            events = _parse_sse_events(resp.text)

            deltas = [e for e in events if e["event_type"] == "AssistantTextDelta"]
            stages = [e["stage"] for e in events if e["event_type"] == "TurnStage"]
            replies = [e for e in events if e["event_type"] == "AssistantReply"]

            assert len(replies) == 1
            assert len(deltas) >= 2, f"Expected multiple streamed pieces, got {deltas}"
            assert len(deltas) < 10, (
                f"Expected coalescing to cap burst, got {len(deltas)}"
            )
            assert all("seq" not in d for d in deltas)
            assert all("seq" not in e for e in events if e["event_type"] == "TurnStage")
            assert stages == ["reading", "thinking", "writing"]

            # Live text never leaked the split secret and matches the saved reply verbatim.
            for d in deltas:
                assert "secret1234567890abcd" not in d["text"]
            combined_live = "".join(d["text"] for d in deltas)
            assert combined_live == replies[0]["text"]
            assert "[REDACTED]" in combined_live
            assert "secret1234567890abcd" not in replies[0]["text"]

            # 2. Reload (/events and SQLite) contains ZERO live events and contiguous seqs.
            saved = client.get(f"/api/sessions/{sid}/events", headers=headers).json()
            saved_types = [e["event_type"] for e in saved]
            assert "AssistantTextDelta" not in saved_types
            assert "TurnStage" not in saved_types
            assert "LiveTextReset" not in saved_types
            assert saved_types == ["TurnStarted", "AssistantReply"]
            assert [e["seq"] for e in saved] == [1, 2]

            store = SessionStore(db_path)
            try:
                persisted_types = [e["event_type"] for e in store.load_events(sid)]
            finally:
                store.close()
            assert persisted_types == ["TurnStarted", "AssistantReply"]

            # 3. Legacy client (no include_live / no ?live=true) gets ONLY saved events.
            legacy_resp = client.post(
                f"/api/sessions/{sid}/turns",
                json={"prompt": "explain again"},
                headers=headers,
            )
            assert legacy_resp.status_code == 200
            legacy_events = _parse_sse_events(legacy_resp.text)
            legacy_types = [e["event_type"] for e in legacy_events]
            assert legacy_types == ["TurnStarted", "AssistantReply"]


# ---------------------------------------------------------------------------
# 3. Multi-step stages (with waiting/approval), intermediate AssistantNote,
#    and non-streaming model compatibility
# ---------------------------------------------------------------------------


def test_phase1_stages_order_assistant_note_and_non_streaming_model(
    tmp_path: Path,
) -> None:
    """Stages flow reading -> thinking -> writing -> preparing_step -> running_step
    -> waiting -> running_step -> reading -> writing; intermediate text becomes a
    saved AssistantNote; non-streaming FunctionModel still works cleanly."""
    repo = tmp_path / "repo"
    _init_git_repo(repo)

    async def multi_step_stream(
        messages: list[ModelMessage], _info: AgentInfo
    ) -> AsyncIterator[str | dict[int, DeltaToolCall] | dict[int, DeltaThinkingPart]]:
        if _has_tool_return(messages):
            yield {0: DeltaThinkingPart(content="Summarizing result")}
            yield "All "
            yield "edited."
            return
        yield {0: DeltaThinkingPart(content="Need to update app.py")}
        yield "Updating "
        yield "app.py now."
        yield {
            1: DeltaToolCall(
                name="write_file",
                json_args=json.dumps({"path": "app.py", "content": "x = 2\n"}),
                tool_call_id="c-edit-1",
            )
        }

    with patch(
        "maverick_harness.agent.loop.create_model",
        return_value=FunctionModel(stream_function=multi_step_stream),
    ):
        client, headers, _ = _make_client(tmp_path / "stream", repo)
        with client:
            sid = _create_session(
                client, headers, permission_mode="supervised", auto_approve=False
            )
            sse_chunks: list[dict[str, Any]] = []
            turn_err: list[BaseException] = []

            def _run_bg() -> None:
                try:
                    resp = client.post(
                        f"/api/sessions/{sid}/turns",
                        json={"prompt": "update app.py", "include_live": True},
                        headers=headers,
                    )
                    assert resp.status_code == 200
                    sse_chunks.extend(_parse_sse_events(resp.text))
                except BaseException as exc:  # noqa: BLE001
                    turn_err.append(exc)

            t = threading.Thread(target=_run_bg, daemon=True)
            t.start()

            # Wait for the approval request and approve it.
            call_id = ""
            deadline = time.monotonic() + 10.0
            while time.monotonic() < deadline:
                evs = client.get(f"/api/sessions/{sid}/events", headers=headers).json()
                for ev in evs:
                    if ev["event_type"] == "ApprovalRequired":
                        call_id = ev["call_id"]
                        break
                if call_id:
                    break
                time.sleep(0.05)
            assert call_id, "Expected ApprovalRequired"

            approve_resp = client.post(
                f"/api/sessions/{sid}/approvals/{call_id}",
                json={"decision": "allow"},
                headers=headers,
            )
            assert approve_resp.status_code == 200
            t.join(timeout=15)
            assert not turn_err

            stage_events = [e for e in sse_chunks if e["event_type"] == "TurnStage"]
            stages = [e["stage"] for e in stage_events]
            assert stages == [
                "reading",
                "thinking",
                "writing",
                "preparing_step",
                "running_step",
                "waiting",
                "running_step",
                "reading",
                "thinking",
                "writing",
                "running_step",
            ]
            assert stage_events[-1].get("tool_name") == "verify"

            notes = [e for e in sse_chunks if e["event_type"] == "AssistantNote"]
            replies = [e for e in sse_chunks if e["event_type"] == "AssistantReply"]
            assert len(notes) == 1
            assert notes[0]["text"] == "Updating app.py now."
            assert len(replies) == 1
            assert replies[0]["text"] == "All edited."

            # Req 2 live text had NO "\n\n" prefix and matches AssistantReply verbatim.
            req2_deltas = "".join(
                e["text"]
                for e in sse_chunks
                if e["event_type"] == "AssistantTextDelta"
                and e.get("request_index") == 2
            )
            assert req2_deltas == "All edited."

            # Reload preserves AssistantNote + AssistantReply, zero live events.
            saved = client.get(f"/api/sessions/{sid}/events", headers=headers).json()
            saved_types = [e["event_type"] for e in saved]
            assert "AssistantNote" in saved_types
            assert "AssistantReply" in saved_types
            assert "AssistantTextDelta" not in saved_types
            assert "TurnStage" not in saved_types

    # Non-streaming model (FunctionModel with function only, stream_function=None) still works.
    def non_streaming_fn(
        messages: list[ModelMessage], _info: AgentInfo
    ) -> ModelResponse:
        if _has_tool_return(messages):
            return ModelResponse(parts=[TextPart(content="Non-stream final.")])
        return ModelResponse(
            parts=[
                TextPart(content="Non-stream note."),
                ToolCallPart("read_file", {"path": "app.py"}, tool_call_id="c-ns"),
            ]
        )

    with patch(
        "maverick_harness.agent.loop.create_model",
        return_value=FunctionModel(non_streaming_fn),
    ):
        client2, headers2, _ = _make_client(tmp_path / "nonstream", repo)
        with client2:
            sid2 = _create_session(client2, headers2)
            resp2 = client2.post(
                f"/api/sessions/{sid2}/turns",
                json={"prompt": "check app", "include_live": True},
                headers=headers2,
            )
            assert resp2.status_code == 200
            evs2 = _parse_sse_events(resp2.text)
            assert [e["stage"] for e in evs2 if e["event_type"] == "TurnStage"] == [
                "reading",
                "running_step",
                "reading",
            ]
            assert [e["text"] for e in evs2 if e["event_type"] == "AssistantNote"] == [
                "Non-stream note."
            ]
            assert [e["text"] for e in evs2 if e["event_type"] == "AssistantReply"] == [
                "Non-stream final."
            ]


# ---------------------------------------------------------------------------
# 4. Reload in the middle & two windows on one chat
# ---------------------------------------------------------------------------


def test_phase1_mid_stream_reconnect_and_two_live_windows(tmp_path: Path) -> None:
    """Reconnecting mid-stream receives text so far as a snapshot plus remaining deltas
    with no duplicates or gaps, and two live windows both receive the complete output."""
    repo = tmp_path / "repo"
    _init_git_repo(repo)

    first_part_sent = threading.Event()
    release_rest = threading.Event()

    async def paused_stream(
        _messages: list[ModelMessage], _info: AgentInfo
    ) -> AsyncIterator[str]:
        yield "Part one is ready. "
        await asyncio.sleep(0.05)
        first_part_sent.set()
        await asyncio.to_thread(release_rest.wait, 10)
        yield "Part two follows. "
        await asyncio.sleep(0.02)
        yield "Part three finishes."

    with patch(
        "maverick_harness.agent.loop.create_model",
        return_value=FunctionModel(stream_function=paused_stream),
    ):
        client, headers, _ = _make_client(tmp_path, repo, live_text_flush_seconds=0.0)
        with client:
            sid = _create_session(client, headers)
            win1_events: list[dict[str, Any]] = []
            win2_events: list[dict[str, Any]] = []
            legacy_win_events: list[dict[str, Any]] = []
            errs: list[BaseException] = []

            def _win1() -> None:
                try:
                    resp = client.post(
                        f"/api/sessions/{sid}/turns",
                        json={"prompt": "stream long", "include_live": True},
                        headers=headers,
                    )
                    win1_events.extend(_parse_sse_events(resp.text))
                except BaseException as exc:  # noqa: BLE001
                    errs.append(exc)

            t1 = threading.Thread(target=_win1, daemon=True)
            t1.start()
            assert first_part_sent.wait(timeout=10), "First chunk did not stream"

            win2_connected = threading.Event()

            def _win2() -> None:
                try:
                    with client.stream(
                        "GET",
                        f"/api/sessions/{sid}/stream?after_seq=0&live=true",
                        headers=headers,
                    ) as s:
                        win2_connected.set()
                        for line in s.iter_lines():
                            if line.startswith("data: "):
                                win2_events.append(json.loads(line[6:]))
                except BaseException as exc:  # noqa: BLE001
                    errs.append(exc)

            def _legacy_win() -> None:
                try:
                    with client.stream(
                        "GET",
                        f"/api/sessions/{sid}/stream?after_seq=0",
                        headers=headers,
                    ) as s:
                        for line in s.iter_lines():
                            if line.startswith("data: "):
                                legacy_win_events.append(json.loads(line[6:]))
                except BaseException as exc:  # noqa: BLE001
                    errs.append(exc)

            t2 = threading.Thread(target=_win2, daemon=True)
            t3 = threading.Thread(target=_legacy_win, daemon=True)
            t2.start()
            t3.start()
            assert win2_connected.wait(timeout=10)
            time.sleep(0.1)
            release_rest.set()

            t1.join(timeout=10)
            t2.join(timeout=10)
            t3.join(timeout=10)
            assert not errs

            expected = "Part one is ready. Part two follows. Part three finishes."
            win1_text = "".join(
                e["text"]
                for e in win1_events
                if e["event_type"] == "AssistantTextDelta"
            )
            win2_deltas = [
                e for e in win2_events if e["event_type"] == "AssistantTextDelta"
            ]
            win2_text = "".join(e["text"] for e in win2_deltas)

            assert win1_text == expected
            assert win2_text == expected
            assert any(e.get("snapshot") is True for e in win2_deltas)
            assert any(
                e["event_type"] == "TurnStage" and e.get("snapshot") is True
                for e in win2_events
            )
            # Legacy follower got ZERO live events.
            assert [e["event_type"] for e in legacy_win_events] == [
                "TurnStarted",
                "AssistantReply",
            ]


# ---------------------------------------------------------------------------
# 5. Stop while writing keeps partial text; model failure drops half text
# ---------------------------------------------------------------------------


def test_phase1_stop_while_writing_keeps_redacted_partial_text(
    tmp_path: Path,
) -> None:
    """Pressing Stop while writing keeps the text written so far (redacted) as a saved note."""
    repo = tmp_path / "repo"
    _init_git_repo(repo)

    started_writing = threading.Event()

    async def slow_writing_stream(
        _messages: list[ModelMessage], _info: AgentInfo
    ) -> AsyncIterator[str]:
        yield "Partial findings: "
        yield "sk-ant-1234567890abcdef1234"
        await asyncio.sleep(0.02)
        started_writing.set()
        await asyncio.sleep(30)
        yield " never reached"

    with patch(
        "maverick_harness.agent.loop.create_model",
        return_value=FunctionModel(stream_function=slow_writing_stream),
    ):
        client, headers, _ = _make_client(tmp_path, repo, live_text_flush_seconds=0.0)
        with client:
            sid = _create_session(client, headers)
            events: list[dict[str, Any]] = []
            errs: list[BaseException] = []

            def _run_bg() -> None:
                try:
                    resp = client.post(
                        f"/api/sessions/{sid}/turns",
                        json={"prompt": "write report", "include_live": True},
                        headers=headers,
                    )
                    events.extend(_parse_sse_events(resp.text))
                except BaseException as exc:  # noqa: BLE001
                    errs.append(exc)

            t = threading.Thread(target=_run_bg, daemon=True)
            t.start()
            assert started_writing.wait(timeout=10)

            cancel_resp = client.post(f"/api/sessions/{sid}/cancel", headers=headers)
            assert cancel_resp.status_code == 200
            t.join(timeout=10)
            assert not errs

            # Live stream never leaked the secret held in the unfinished tail.
            for d in events:
                if d["event_type"] == "AssistantTextDelta":
                    assert "1234567890abcdef1234" not in d["text"]

            # Saved events keep the partial text with the secret redacted!
            saved = client.get(f"/api/sessions/{sid}/events", headers=headers).json()
            notes = [e for e in saved if e["event_type"] == "AssistantNote"]
            assert len(notes) == 1
            assert notes[0]["partial"] is True
            assert notes[0]["text"] == "Partial findings: [REDACTED]"
            assert any(e["event_type"] == "TurnStopped" for e in saved)


def test_phase1_model_failure_drops_half_text_on_fallback_and_terminal_error(
    tmp_path: Path,
) -> None:
    """When a model fails mid-stream, half text is dropped via LiveTextReset both on
    fallback switch and on terminal RunError."""
    repo = tmp_path / "repo"
    _init_git_repo(repo)
    (repo / ".maverick").mkdir(exist_ok=True)
    (repo / ".maverick" / "models.toml").write_text(
        '[models]\nfallback = ["openai:gpt-4o-mini"]\n',
        encoding="utf-8",
    )

    attempt = {"n": 0}

    class _Http503(RuntimeError):
        status_code = 503

    async def failing_then_fallback_stream(
        _messages: list[ModelMessage], _info: AgentInfo
    ) -> AsyncIterator[str]:
        attempt["n"] += 1
        if attempt["n"] == 1:
            yield "Half broken text "
            raise _Http503("HTTP 503 service unavailable")
        yield "Clean fallback answer."

    from maverick_harness.agent.factory import build_model_pool as real_build_model_pool

    fake_pool = real_build_model_pool(default_model="openai:gpt-5")

    with (
        patch(
            "maverick_harness.agent.loop.create_model",
            return_value=FunctionModel(stream_function=failing_then_fallback_stream),
        ),
        patch(
            "maverick_harness.harness.runner.load_models_config",
            return_value=ModelsConfig(fallback=("openai:gpt-4o-mini",)),
        ),
        patch(
            "maverick_harness.harness.runner.build_model_pool",
            return_value=fake_pool,
        ),
        patch(
            "maverick_harness.harness.runner.select_fallback_model",
            return_value=("openai:gpt-4o-mini", []),
        ),
    ):
        client, headers, _ = _make_client(
            tmp_path / "fb", repo, live_text_flush_seconds=0.0
        )
        with client:
            sid = _create_session(client, headers)
            resp = client.post(
                f"/api/sessions/{sid}/turns",
                json={"prompt": "answer", "include_live": True},
                headers=headers,
            )
            assert resp.status_code == 200
            events = _parse_sse_events(resp.text)
            resets = [e for e in events if e["event_type"] == "LiveTextReset"]
            switches = [e for e in events if e["event_type"] == "ModelSwitch"]
            replies = [e for e in events if e["event_type"] == "AssistantReply"]

            assert len(switches) == 1
            assert any(r["reason"] == "model_switch" for r in resets)
            assert len(replies) == 1
            assert replies[0]["text"] == "Clean fallback answer."
            # Half text was NOT saved as an AssistantNote!
            saved = client.get(f"/api/sessions/{sid}/events", headers=headers).json()
            assert not any(e["event_type"] == "AssistantNote" for e in saved)

    # Terminal failure (no fallback): half text is dropped via LiveTextReset(reason="error").
    async def always_failing_stream(
        _messages: list[ModelMessage], _info: AgentInfo
    ) -> AsyncIterator[str]:
        yield "Doomed half text "
        raise RuntimeError("boom fatal error")

    with patch(
        "maverick_harness.agent.loop.create_model",
        return_value=FunctionModel(stream_function=always_failing_stream),
    ):
        client2, headers2, _ = _make_client(
            tmp_path / "err", repo, live_text_flush_seconds=0.0
        )
        with client2:
            sid2 = _create_session(client2, headers2)
            resp2 = client2.post(
                f"/api/sessions/{sid2}/turns",
                json={"prompt": "fail", "include_live": True},
                headers=headers2,
            )
            assert resp2.status_code == 200
            events2 = _parse_sse_events(resp2.text)
            assert any(
                e["event_type"] == "LiveTextReset" and e["reason"] == "error"
                for e in events2
            )
            assert any(e["event_type"] == "RunError" for e in events2)
            saved2 = client2.get(
                f"/api/sessions/{sid2}/events", headers=headers2
            ).json()
            assert not any(e["event_type"] == "AssistantNote" for e in saved2)


# ---------------------------------------------------------------------------
# 6. Queued message and mid-turn correction (steer) with live text
# ---------------------------------------------------------------------------


def test_phase1_queued_message_and_steer_stream_live_cleanly(
    tmp_path: Path,
) -> None:
    """Queued follow-up turns and mid-turn steers both stream live cleanly."""
    repo = tmp_path / "repo"
    _init_git_repo(repo)

    in_tool = threading.Event()
    release_tool = threading.Event()
    call_idx = {"n": 0}

    async def queue_and_steer_stream(
        messages: list[ModelMessage], _info: AgentInfo
    ) -> AsyncIterator[str | dict[int, DeltaToolCall]]:
        call_idx["n"] += 1
        user_texts = [
            str(p.content)
            for m in messages
            if isinstance(m, ModelRequest)
            for p in m.parts
            if isinstance(p, UserPromptPart)
            and isinstance(p.content, str)
            and not is_date_note(p.content)
        ]
        if call_idx["n"] == 1:
            yield "Checking app.py."
            yield {
                0: DeltaToolCall(
                    name="read_file",
                    json_args=json.dumps({"path": "app.py"}),
                    tool_call_id="c-q1",
                )
            }
            return
        if call_idx["n"] == 2:
            in_tool.set()
            await asyncio.to_thread(release_tool.wait, 10)
            yield "First turn done."
            return
        if any("steer correction" in t for t in user_texts) and call_idx["n"] == 3:
            yield "Applied steer correction."
            return
        yield "Queued second turn done."

    with patch(
        "maverick_harness.agent.loop.create_model",
        return_value=FunctionModel(stream_function=queue_and_steer_stream),
    ):
        client, headers, _ = _make_client(tmp_path, repo, live_text_flush_seconds=0.0)
        with client:
            sid = _create_session(client, headers)
            events: list[dict[str, Any]] = []
            errs: list[BaseException] = []

            def _run_bg() -> None:
                try:
                    resp = client.post(
                        f"/api/sessions/{sid}/turns",
                        json={"prompt": "first prompt", "include_live": True},
                        headers=headers,
                    )
                    events.extend(_parse_sse_events(resp.text))
                except BaseException as exc:  # noqa: BLE001
                    errs.append(exc)

            t = threading.Thread(target=_run_bg, daemon=True)
            t.start()
            assert in_tool.wait(timeout=10)
            try:
                steer_resp = client.post(
                    f"/api/sessions/{sid}/steer",
                    json={"prompt": "steer correction"},
                    headers=headers,
                )
                assert steer_resp.status_code == 200
                q_resp = client.post(
                    f"/api/sessions/{sid}/queue",
                    json={"prompt": "second queued prompt"},
                    headers=headers,
                )
                assert q_resp.status_code == 200
            finally:
                release_tool.set()

            t.join(timeout=15)
            assert not errs

            replies = [e["text"] for e in events if e["event_type"] == "AssistantReply"]
            assert replies == ["Applied steer correction.", "Queued second turn done."]
            assert any(e["event_type"] == "SteerDelivered" for e in events)
            # Every streamed turn emitted live deltas without duplicating saved events.
            deltas_text = "".join(
                e["text"] for e in events if e["event_type"] == "AssistantTextDelta"
            )
            assert "Applied steer correction." in deltas_text
            assert "Queued second turn done." in deltas_text


# ---------------------------------------------------------------------------
# 7. Phase 2 (F233): local date on every user message, never in system prompt,
#    chat UI, titles, pinned rules, compaction goal, or restored Zed history
# ---------------------------------------------------------------------------


def test_phase2_f233_local_date_on_messages_only_and_stable_across_midnight(
    tmp_path: Path,
) -> None:
    """F233: every user message carries today's local date; system prompt stays fixed
    across midnight; older messages keep their original date; chat/title/pins/Zed hide it."""
    repo = tmp_path / "repo"
    _init_git_repo(repo)

    seen_requests: list[list[ModelMessage]] = []

    def inspect_model(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        seen_requests.append(list(messages))
        return ModelResponse(parts=[TextPart(content="noted")])

    with patch(
        "maverick_harness.agent.loop.create_model",
        return_value=FunctionModel(inspect_model),
    ):
        agent = CodingAgent(
            model_spec="openai:gpt-5",
            policy=PermissionPolicy(mode="full_access", workspace_root=repo),
            sandbox=LocalSandbox(workspace_root=repo),
            workspace_root=repo,
            include_lsp=False,
        )
        runner = HarnessRunner(agent)

        # Day 1: 2026-12-30
        with patch(
            "maverick_harness.harness.runner.format_date_note",
            return_value=format_date_note(date(2026, 12, 30)),
        ):
            fp_day1 = agent.prefix_fingerprint()
            sys_day1 = agent._instructions
            assert DATE_NOTE_PREFIX not in sys_day1
            assert "2026-12-30" not in sys_day1
            assert build_system_prompt(workspace=repo) == sys_day1

            events_day1 = asyncio.run(
                _collect_events(runner, "!PIN -> Always use pytest\nCheck exam dates")
            )

        # Day 2 (after midnight): 2026-12-31
        with patch(
            "maverick_harness.harness.runner.format_date_note",
            return_value=format_date_note(date(2026, 12, 31)),
        ):
            fp_day2 = agent.prefix_fingerprint()
            sys_day2 = build_system_prompt(workspace=repo)
            assert sys_day2 == sys_day1
            assert fp_day2 == fp_day1

            events_day2 = asyncio.run(_collect_events(runner, "Follow up question"))

    # 1. Model saw Day 1 date on Turn 1, and BOTH Day 1 (unchanged!) + Day 2 date on Turn 2.
    assert len(seen_requests) == 2
    req1_parts = [
        p.content
        for p in seen_requests[0][0].parts
        if isinstance(p, UserPromptPart) and isinstance(p.content, str)
    ]
    assert req1_parts == [
        "!PIN -> Always use pytest\nCheck exam dates",
        "[Current date: 2026-12-30]",
    ]

    req2_user_msgs = [m for m in seen_requests[1] if isinstance(m, ModelRequest)]
    assert len(req2_user_msgs) == 2
    old_parts = [
        p.content
        for p in req2_user_msgs[0].parts
        if isinstance(p, UserPromptPart) and isinstance(p.content, str)
    ]
    new_parts = [
        p.content
        for p in req2_user_msgs[1].parts
        if isinstance(p, UserPromptPart) and isinstance(p.content, str)
    ]
    assert old_parts == [
        "!PIN -> Always use pytest\nCheck exam dates",
        "[Current date: 2026-12-30]",
    ]
    assert new_parts == ["Follow up question", "[Current date: 2026-12-31]"]

    # 2. Chat TurnStarted events and RulePinned never include the date note.
    for ev in [*events_day1, *events_day2]:
        if hasattr(ev, "prompt"):
            assert DATE_NOTE_PREFIX not in ev.prompt
        if hasattr(ev, "rules"):
            assert all(DATE_NOTE_PREFIX not in r for r in ev.rules)

    # 3. Title derivation, UI history rebuild, pinned extraction, and compaction exclude date notes.
    title = derive_title_from_history(agent.message_history)
    assert DATE_NOTE_PREFIX not in title
    assert "2026-12-30" not in title

    ui_events = build_ui_events_from_history(
        agent.message_history, agent_name="build", model_spec="openai:gpt-5"
    )
    assert all(DATE_NOTE_PREFIX not in json.dumps(e) for e in ui_events), (
        f"Date leaked into UI events: {ui_events}"
    )

    pins = extract_pinned_instructions(from_pydantic_messages(agent.message_history))
    assert pins == ["Always use pytest"]

    # Compaction summary must not include date notes in Original goal or Earlier requests.
    long_history = list(agent.message_history)
    for i in range(10):
        long_history.append(
            ModelRequest(
                parts=[
                    UserPromptPart(content=f"Extra turn {i}"),
                    UserPromptPart(content=format_date_note(date(2026, 12, 31))),
                ]
            )
        )
        long_history.append(ModelResponse(parts=[TextPart(content=f"Answer {i}")]))
    compacted = compact_messages(from_pydantic_messages(long_history), keep_recent=2)
    summary_text = "\n".join(str(p.content) for p in compacted[0].parts)
    assert DATE_NOTE_PREFIX not in summary_text

    # 4. Zed (ACP) restored history omits date notes completely.
    from maverick_harness.acp.server import MelAcpAgent

    sent_updates: list[Any] = []

    class _FakeAcp(MelAcpAgent):
        def __init__(self) -> None:
            pass

        async def _send_update(self, _sid: str, update: Any) -> None:
            sent_updates.append(update)

    fake_acp = _FakeAcp()
    asyncio.run(fake_acp._replay_history("s1", agent.message_history))
    replayed_texts = [
        getattr(getattr(u, "content", None), "text", "") for u in sent_updates
    ]
    assert any("Check exam dates" in t for t in replayed_texts)
    assert any("Follow up question" in t for t in replayed_texts)
    assert all(DATE_NOTE_PREFIX not in t for t in replayed_texts)


def test_phase1_zed_and_terminal_runner_defaults_unchanged(tmp_path: Path) -> None:
    """Default HarnessRunner (terminal/evals) emits no TurnStage/AssistantNote, and
    stream_text=True without emit_live_stages (Zed) preserves '\\n\\n' multi-step separation."""
    repo = tmp_path / "repo"
    _init_git_repo(repo)

    async def two_step_stream(
        messages: list[ModelMessage], _info: AgentInfo
    ) -> AsyncIterator[str | dict[int, DeltaToolCall]]:
        if _has_tool_return(messages):
            yield "Second step."
            return
        yield "First step."
        yield {
            0: DeltaToolCall(
                name="read_file",
                json_args=json.dumps({"path": "app.py"}),
                tool_call_id="c-z1",
            )
        }

    def two_step_sync(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        if _has_tool_return(messages):
            return ModelResponse(parts=[TextPart(content="Second step.")])
        return ModelResponse(
            parts=[
                TextPart(content="First step."),
                ToolCallPart("read_file", {"path": "app.py"}, tool_call_id="c-z1"),
            ]
        )

    with patch(
        "maverick_harness.agent.loop.create_model",
        return_value=FunctionModel(two_step_sync, stream_function=two_step_stream),
    ):
        agent_zed = CodingAgent(
            model_spec="openai:gpt-5",
            policy=PermissionPolicy(mode="full_access", workspace_root=repo),
            sandbox=LocalSandbox(workspace_root=repo),
            workspace_root=repo,
            include_lsp=False,
        )
        zed_runner = HarnessRunner(agent_zed, stream_text=True)
        zed_events = asyncio.run(_collect_events(zed_runner, "run"))
        assert not any(isinstance(e, (TurnStage, AssistantNote)) for e in zed_events)
        zed_deltas = [e.text for e in zed_events if isinstance(e, AssistantTextDelta)]
        assert "".join(zed_deltas) == "First step.\n\nSecond step."

        agent_tui = CodingAgent(
            model_spec="openai:gpt-5",
            policy=PermissionPolicy(mode="full_access", workspace_root=repo),
            sandbox=LocalSandbox(workspace_root=repo),
            workspace_root=repo,
            include_lsp=False,
        )
        tui_runner = HarnessRunner(agent_tui, stream_text=False)
        tui_events = asyncio.run(_collect_events(tui_runner, "run"))
        assert not any(
            isinstance(e, (TurnStage, AssistantNote, AssistantTextDelta))
            for e in tui_events
        )
        assert any(isinstance(e, AssistantReply) for e in tui_events)


async def _collect_events(runner: HarnessRunner, prompt: str) -> list[Any]:
    out: list[Any] = []
    async for ev in runner.run_turn(prompt):
        out.append(ev)
    return out


# ---------------------------------------------------------------------------
# 8. VerifyStarted flushes held-back live text and sets stage to running_step (verify)
# ---------------------------------------------------------------------------


def test_phase1_verify_started_flushes_last_word_and_sets_verify_stage(
    tmp_path: Path,
) -> None:
    """When the answer ends without trailing space/newline and verify starts, the held-back
    last word must flush immediately and TurnStage must switch to running_step (verify)."""
    repo = tmp_path / "repo"
    _init_git_repo(repo)

    async def edit_then_answer_no_trailing_ws(
        messages: list[ModelMessage], _info: AgentInfo
    ) -> AsyncIterator[str | dict[int, DeltaToolCall]]:
        if _has_tool_return(messages):
            # Answer deliberately does NOT end in a space or newline!
            yield "Updated "
            yield "app.py"
            return
        yield {
            0: DeltaToolCall(
                name="write_file",
                json_args=json.dumps({"path": "app.py", "content": "x = 99\n"}),
                tool_call_id="c-ver-1",
            )
        }

    verify_started_ev = threading.Event()
    release_verify = threading.Event()

    def slow_verify_command(cfg: Any, _sandbox: Any, *, workspace_root: Path) -> Any:
        from maverick_harness.harness.verify import VerifyRunResult

        verify_started_ev.set()
        assert release_verify.wait(timeout=10), (
            "Timed out waiting to release slow verify"
        )
        return VerifyRunResult(
            command=cfg.command,
            status="passed",
            exit_code=0,
            duration_ms=50,
            output="ok",
            output_preview="ok",
        )

    with (
        patch(
            "maverick_harness.agent.loop.create_model",
            return_value=FunctionModel(stream_function=edit_then_answer_no_trailing_ws),
        ),
        patch(
            "maverick_harness.harness.runner.run_verify_command",
            side_effect=slow_verify_command,
        ),
    ):
        db_path = tmp_path / "sessions.db"
        app = create_app(
            default_workspace_root=repo,
            api_token="m50-tok",
            sessions_db_path=db_path,
            telemetry_db_path=tmp_path / "telemetry.db",
            provenance_db_path=tmp_path / "provenance.db",
            traces_dir=tmp_path / "traces",
            outputs_dir=tmp_path / "outputs",
            allow_api_auto_approve=True,
            mcp_enabled=False,
            verify_command="pytest -q",
            live_text_flush_seconds=0.0,
        )
        client = TestClient(app, base_url="http://127.0.0.1:8000")
        headers = {"Authorization": "Bearer m50-tok"}
        with client:
            sid = _create_session(client, headers)

            received_live: list[dict[str, Any]] = []
            received_lock = threading.Lock()
            errs: list[BaseException] = []

            def _run_bg() -> None:
                try:
                    with client.stream(
                        "POST",
                        f"/api/sessions/{sid}/turns",
                        json={"prompt": "update app", "include_live": True},
                        headers=headers,
                    ) as resp:
                        assert resp.status_code == 200
                        for line in resp.iter_lines():
                            if line.startswith("data: "):
                                with received_lock:
                                    received_live.append(json.loads(line[6:]))
                except BaseException as exc:  # noqa: BLE001
                    errs.append(exc)

            t = threading.Thread(target=_run_bg, daemon=True)
            t.start()
            assert verify_started_ev.wait(timeout=10), "Verify did not start"
            try:
                # Wait briefly for SSE events already emitted before verify finishes.
                deadline = time.monotonic() + 3.0
                while time.monotonic() < deadline:
                    with received_lock:
                        has_verify_stage = any(
                            e["event_type"] == "TurnStage"
                            and e["stage"] == "running_step"
                            and e.get("tool_name") == "verify"
                            for e in received_live
                        )
                        live_text = "".join(
                            e["text"]
                            for e in received_live
                            if e["event_type"] == "AssistantTextDelta"
                        )
                    if has_verify_stage and live_text == "Updated app.py":
                        break
                    time.sleep(0.02)

                with received_lock:
                    snapshot = list(received_live)
                live_text = "".join(
                    e["text"]
                    for e in snapshot
                    if e["event_type"] == "AssistantTextDelta"
                )
                assert live_text == "Updated app.py"
                verify_stages = [
                    e
                    for e in snapshot
                    if e["event_type"] == "TurnStage"
                    and e["stage"] == "running_step"
                    and e.get("tool_name") == "verify"
                ]
                assert len(verify_stages) == 1
                assert not any(e["event_type"] == "VerifyFinished" for e in snapshot), (
                    "Expected flush and stage update BEFORE VerifyFinished"
                )
            finally:
                release_verify.set()
            t.join(timeout=10)
            assert not errs


# ---------------------------------------------------------------------------
# 9. F238: private key blocks redacted in saved & live text at every split
# ---------------------------------------------------------------------------


def test_f238_private_key_blocks_redacted_saved_and_live_at_every_split(
    tmp_path: Path,
) -> None:
    """F238: RSA, EC, and OpenSSH private key blocks (complete and missing END) are
    redacted in saved and live text at every split position; public keys stay intact."""
    rsa_body = "MIIEpAIBAAKCAQEA7VJTUt9Us8cKjMzEfYyjiWA4R4/M2bS1"
    ec_body = "MHcCAQEEIPf5w4Y3vH8sK2bN9qL1rT6yU8vW0xZ3aB5cD7eF"
    openssh_body = "b3BlbnNzaC1rZXktdjEAAAAABG5vbmUAAAAEbm9uZQAAAAAAAAAB"

    blocks = [
        (
            f"Before RSA\n-----BEGIN RSA PRIVATE KEY-----\n{rsa_body}\n-----END RSA PRIVATE KEY-----\nAfter RSA",
            rsa_body,
        ),
        (
            f"Before EC\n-----BEGIN EC PRIVATE KEY-----\n{ec_body}\n-----END EC PRIVATE KEY-----\nAfter EC",
            ec_body,
        ),
        (
            f"Before SSH\n-----BEGIN OPENSSH PRIVATE KEY-----\n{openssh_body}\n-----END OPENSSH PRIVATE KEY-----\nAfter SSH",
            openssh_body,
        ),
        # Truncated block with missing END line
        (
            f"Truncated:\n-----BEGIN OPENSSH PRIVATE KEY-----\n{openssh_body}\nmorekeydata==",
            openssh_body,
        ),
    ]

    for text, secret in blocks:
        # 1. Saved redaction
        redacted = redact_secrets(text)
        assert secret not in redacted
        assert "PRIVATE KEY" not in redacted
        assert "[REDACTED]" in redacted
        if "After " in text:
            assert text.splitlines()[-1] in redacted

        # 2. Live streaming redaction split at EVERY character boundary
        for pos in range(1, len(text)):
            redactor = StreamingSecretRedactor()
            p1 = redactor.feed(text[:pos])
            p2 = redactor.feed(text[pos:])
            p3 = redactor.flush()
            for piece in (p1, p2, p3):
                assert secret not in piece, f"Leaked secret at split {pos}: {piece!r}"
                assert "PRIVATE KEY" not in piece, (
                    f"Leaked header at split {pos}: {piece!r}"
                )
            combined = p1 + p2 + p3
            assert "[REDACTED]" in combined
            assert secret not in combined
            if "After " in text:
                assert text.splitlines()[-1] in combined

    # 3. Public keys stay untouched in both saved and live text
    pub_blocks = [
        "-----BEGIN PUBLIC KEY-----\nMIIBIjANBgkqhkiG9w0BAQEFAAOCAQ8AMIIBCgKCAQEA\n-----END PUBLIC KEY-----\n",
        "-----BEGIN RSA PUBLIC KEY-----\nMIGJAoGBAL1234567890abcdef\n-----END RSA PUBLIC KEY-----\n",
    ]
    for pub in pub_blocks:
        assert redact_secrets(pub) == pub
        redactor = StreamingSecretRedactor()
        streamed = "".join(redactor.feed(pub[i : i + 7]) for i in range(0, len(pub), 7))
        streamed += redactor.flush()
        assert streamed == pub

    # 4. End-to-end server live + saved redaction for a streamed OpenSSH private key block
    repo = tmp_path / "repo"
    _init_git_repo(repo)
    raw_reply = (
        f"Here is the key:\n-----BEGIN OPENSSH PRIVATE KEY-----\n"
        f"{openssh_body}\n-----END OPENSSH PRIVATE KEY-----\nDone."
    )

    async def key_stream(
        _messages: list[ModelMessage], _info: AgentInfo
    ) -> AsyncIterator[str]:
        for i in range(0, len(raw_reply), 9):
            yield raw_reply[i : i + 9]

    with patch(
        "maverick_harness.agent.loop.create_model",
        return_value=FunctionModel(stream_function=key_stream),
    ):
        client, headers, _ = _make_client(tmp_path, repo, live_text_flush_seconds=0.0)
        with client:
            sid = _create_session(client, headers)
            resp = client.post(
                f"/api/sessions/{sid}/turns",
                json={"prompt": "dump key", "include_live": True},
                headers=headers,
            )
            assert resp.status_code == 200
            events = _parse_sse_events(resp.text)
            deltas = [
                e["text"] for e in events if e["event_type"] == "AssistantTextDelta"
            ]
            for d in deltas:
                assert openssh_body not in d
                assert "PRIVATE KEY" not in d
            assert "".join(deltas) == "Here is the key:\n[REDACTED]\nDone."
            saved = client.get(f"/api/sessions/{sid}/events", headers=headers).json()
            replies = [e for e in saved if e["event_type"] == "AssistantReply"]
            assert len(replies) == 1
            assert replies[0]["text"] == "Here is the key:\n[REDACTED]\nDone."
            assert openssh_body not in json.dumps(saved)


def test_f238_missing_end_keeps_normal_text_and_matches_saved_at_every_split() -> None:
    """F238: private keys in all real-world formats (read_file, JSON, .env, grep,
    quotes, code strings, one-line, diff, YAML, CRLF, encrypted headers, cut off
    before END) are redacted in both saved and live text at every split; normal text
    before/after and header-only mentions stay intact; 300k repeated BEGINs stay fast."""
    rsa_1 = "MIIEpAIBAAKCAQEA7VJTUt9Us8cKjMzEfYyjiWA4R4/M2bS1"
    rsa_2 = "KCAQEA7VJTUt9Us8cKjMzEfYyjiWA4R4/M2bS1abcdef1234"
    ec_1 = "MHcCAQEEIPf5w4Y3vH8sK2bN9qL1rT6yU8vW0xZ3aB5cD7eF"
    openssh_1 = "b3BlbnNzaC1rZXktdjEAAAAABG5vbmUAAAAEbm9uZQAAAAAAAAAB"

    cases: list[tuple[str, str, list[str], list[str]]] = [
        # (name, raw_text, must_not_contain, must_contain)
        (
            "header_mention_only",
            (
                "Look for -----BEGIN RSA PRIVATE KEY----- in your files and remove it.\n"
                "Then rotate the credentials and rerun pytest."
            ),
            ["PRIVATE KEY"],
            [
                "Look for [REDACTED] in your files and remove it.",
                "Then rotate the credentials and rerun pytest.",
            ],
        ),
        (
            "numbered_read_file",
            (
                "File contents:\n"
                "   1 | -----BEGIN RSA PRIVATE KEY-----\n"
                f"   2 | {rsa_1}\n"
                f"   3 | {rsa_2}\n"
                "   4 | -----END RSA PRIVATE KEY-----\n"
                "   5 | # normal comment after key\n"
            ),
            [rsa_1, rsa_2, "PRIVATE KEY"],
            [
                "File contents:",
                "   1 | [REDACTED]",
                "   5 | # normal comment after key",
            ],
        ),
        (
            "json_arguments",
            (
                '{"path": "key.pem", "content": '
                f'"-----BEGIN RSA PRIVATE KEY-----\\n{rsa_1}\\n{rsa_2}\\n-----END RSA PRIVATE KEY-----"'
                ', "note": "keep me"}'
            ),
            [rsa_1, rsa_2, "PRIVATE KEY"],
            ['{"path": "key.pem", "content": "[REDACTED]", "note": "keep me"}'],
        ),
        (
            "env_one_line_with_escaped_newlines",
            (
                'APP_CERT="-----BEGIN RSA PRIVATE KEY-----\\n'
                f"{rsa_1}\\nmorekeydata==\\n-----END RSA PRIVATE KEY-----"
                '"\nAPP_NAME=mel\n'
            ),
            [rsa_1, "morekeydata==", "PRIVATE KEY"],
            ['APP_CERT="[REDACTED]"', "APP_NAME=mel"],
        ),
        (
            "grep_output",
            (
                "keys/id_ed25519:1:-----BEGIN OPENSSH PRIVATE KEY-----\n"
                f"keys/id_ed25519:2:{openssh_1}\n"
                "keys/id_ed25519:3:-----END OPENSSH PRIVATE KEY-----\n"
                "README.md:1:normal line\n"
            ),
            [openssh_1, "PRIVATE KEY"],
            ["keys/id_ed25519:1:[REDACTED]", "README.md:1:normal line"],
        ),
        (
            "markdown_blockquote",
            (
                "Quoted:\n"
                "> -----BEGIN EC PRIVATE KEY-----\n"
                f"> {ec_1}\n"
                "> -----END EC PRIVATE KEY-----\n"
                "Summary after quote."
            ),
            [ec_1, "PRIVATE KEY"],
            ["Quoted:\n> [REDACTED]", "Summary after quote."],
        ),
        (
            "code_strings",
            (
                'k = (\n    "-----BEGIN RSA PRIVATE KEY-----\\n"\n'
                f'    "{rsa_1}\\n"\n'
                '    "-----END RSA PRIVATE KEY-----"\n)\nprint("ok")\n'
            ),
            [rsa_1, "PRIVATE KEY"],
            ['k = (\n    "[REDACTED]"\n)\nprint("ok")'],
        ),
        (
            "single_line_key",
            (
                f"Prefix -----BEGIN RSA PRIVATE KEY----- {rsa_1} "
                "-----END RSA PRIVATE KEY----- suffix."
            ),
            [rsa_1, "PRIVATE KEY"],
            ["Prefix [REDACTED] suffix."],
        ),
        (
            "diff_lines",
            (
                "@@ -1,3 +1,4 @@\n"
                "+-----BEGIN RSA PRIVATE KEY-----\n"
                f"+{rsa_1}\n"
                "+-----END RSA PRIVATE KEY-----\n"
                " unchanged_line = 1\n"
            ),
            [rsa_1, "PRIVATE KEY"],
            ["+[REDACTED]", " unchanged_line = 1"],
        ),
        (
            "indented_yaml",
            (
                "tls:\n"
                "  cert: |\n"
                "    -----BEGIN RSA PRIVATE KEY-----\n"
                f"    {rsa_1}\n"
                "    -----END RSA PRIVATE KEY-----\n"
                "  port: 443\n"
            ),
            [rsa_1, "PRIVATE KEY"],
            ["    [REDACTED]", "  port: 443"],
        ),
        (
            "windows_crlf",
            (
                "Before\r\n"
                "-----BEGIN EC PRIVATE KEY-----\r\n"
                f"{ec_1}\r\n"
                "-----END EC PRIVATE KEY-----\r\n"
                "After\r\n"
            ),
            [ec_1, "PRIVATE KEY"],
            ["Before\r\n[REDACTED]\r\nAfter\r\n"],
        ),
        (
            "encrypted_key_with_headers",
            (
                "Encrypted:\n"
                "-----BEGIN RSA PRIVATE KEY-----\n"
                "Proc-Type: 4,ENCRYPTED\n"
                "DEK-Info: AES-128-CBC,1234567890ABCDEF\n"
                "\n"
                f"{rsa_1}\n"
                "-----END RSA PRIVATE KEY-----\n"
                "Rotate this key."
            ),
            [rsa_1, "DEK-Info", "PRIVATE KEY"],
            ["Encrypted:\n[REDACTED]\nRotate this key."],
        ),
        (
            "cut_off_before_end_with_prose",
            (
                "Found a cut-off key:\n"
                "-----BEGIN RSA PRIVATE KEY-----\n"
                "Proc-Type: 4,ENCRYPTED\n"
                "DEK-Info: AES-128-CBC,1234567890ABCDEF\n"
                "\n"
                f"{rsa_1}\n"
                "morekeydata==\n"
                "\n"
                "Please rotate this key and delete the file."
            ),
            [rsa_1, "DEK-Info", "morekeydata==", "PRIVATE KEY"],
            [
                "Found a cut-off key:\n[REDACTED]",
                "Please rotate this key and delete the file.",
            ],
        ),
        (
            "cut_off_before_end_eof",
            f"Truncated:\n-----BEGIN OPENSSH PRIVATE KEY-----\n{openssh_1}\nmorekeydata==",
            [openssh_1, "morekeydata==", "PRIVATE KEY"],
            ["Truncated:\n[REDACTED]"],
        ),
    ]

    for name, raw, forbidden, required in cases:
        saved = redact_secrets(raw)
        for secret in forbidden:
            assert secret not in saved, f"[{name}] saved leaked {secret!r}: {saved!r}"
        for expected in required:
            assert expected in saved, f"[{name}] saved missing {expected!r}: {saved!r}"

        # Live streaming output must equal saved output identically at EVERY split position,
        # and never leak any key material in any intermediate chunk.
        for pos in range(1, len(raw)):
            redactor = StreamingSecretRedactor()
            p1 = redactor.feed(raw[:pos])
            p2 = redactor.feed(raw[pos:])
            p3 = redactor.flush()
            for piece in (p1, p2, p3):
                for secret in forbidden:
                    assert secret not in piece, (
                        f"[{name}] leaked {secret!r} at split {pos}: {piece!r}"
                    )
            assert (p1 + p2 + p3) == saved, (
                f"[{name}] live != saved at split {pos}: {(p1 + p2 + p3)!r} != {saved!r}"
            )

    # ReDoS / CodeQL performance check: 300,000 chars of repeated "-----BEGIN " under 1s.
    repeated_begin = ("-----BEGIN " * 28000)[:300_000]
    t0 = time.monotonic()
    out_saved = redact_secrets(repeated_begin)
    redactor = StreamingSecretRedactor()
    out_live = ""
    for i in range(0, len(repeated_begin), 4096):
        out_live += redactor.feed(repeated_begin[i : i + 4096])
    out_live += redactor.flush()
    elapsed = time.monotonic() - t0
    assert elapsed < 1.0, (
        f"Redacting 300k repeated BEGIN took {elapsed:.2f}s (expected < 1.0s)"
    )
    assert out_saved == repeated_begin
    assert out_live == repeated_begin
