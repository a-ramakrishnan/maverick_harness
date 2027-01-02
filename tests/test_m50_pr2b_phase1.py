"""Tests for M50 PR 2B Phase 1: waiting message edit/reorder/hold/send-now,
mid-turn model selection, and @ workspace file mentions.
"""

from __future__ import annotations

import asyncio
import json
import subprocess
from pathlib import Path
from typing import Any
from unittest.mock import patch

import httpx
import pytest
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel

from maverick_harness.context.compaction import is_date_note
from maverick_harness.server.app import create_app


def _init_git_repo(repo: Path) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(
        ["git", "config", "user.email", "test@example.com"], cwd=repo, check=True
    )
    subprocess.run(["git", "config", "user.name", "Test User"], cwd=repo, check=True)
    (repo / "README.md").write_text("# Demo\n", encoding="utf-8")
    subprocess.run(["git", "add", "README.md"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=repo, check=True)


async def _collect_sse(resp: httpx.Response) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    async for line in resp.aiter_lines():
        if line.startswith("data: "):
            events.append(json.loads(line[6:]))
    return events


def _user_texts(messages: list[ModelMessage]) -> list[str]:
    out: list[str] = []
    for m in messages:
        if isinstance(m, ModelRequest):
            for p in m.parts:
                if (
                    isinstance(p, UserPromptPart)
                    and isinstance(p.content, str)
                    and not is_date_note(p.content)
                ):
                    out.append(p.content)
    return out


def _make_app(tmp_path: Path, workspace: Path | None = None) -> Any:
    ws = workspace or tmp_path
    return create_app(
        default_workspace_root=ws,
        sessions_db_path=tmp_path / "sessions.db",
        provenance_db_path=tmp_path / "prov.db",
        telemetry_db_path=tmp_path / "telemetry.db",
        trace_sessions=False,
        mcp_enabled=False,
        allow_api_auto_approve=True,
    )


def test_queue_edit_reorder_hold_paused_and_send_once(tmp_path: Path) -> None:
    """Holding a waiting message pauses it and later items across turn end/reload,
    keeps order, counts as open work in /health and /release, and Send starts it once.
    """
    ws = tmp_path / "ws"
    ws.mkdir()
    turn1_gate = asyncio.Event()
    turn1_entered = asyncio.Event()
    executed_prompts: list[str] = []

    async def model_fn(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        texts = _user_texts(messages)
        latest = texts[-1] if texts else ""
        executed_prompts.append(latest)
        if latest == "First turn":
            turn1_entered.set()
            await turn1_gate.wait()
        return ModelResponse(parts=[TextPart(content=f"Done: {latest}")])

    app = _make_app(tmp_path, ws)

    async def _run() -> None:
        transport = httpx.ASGITransport(app=app)
        headers = {"Authorization": f"Bearer {app.state.api_token}"}
        async with httpx.AsyncClient(
            transport=transport, base_url="http://127.0.0.1:8420", headers=headers
        ) as client:
            with patch(
                "maverick_harness.agent.loop.create_model",
                return_value=FunctionModel(model_fn),
            ):
                created = await client.post(
                    "/api/sessions",
                    json={"workspace_root": str(ws), "permission_mode": "full_access"},
                )
                assert created.status_code == 200
                sid = created.json()["session_id"]

                async def _stream_first() -> list[dict[str, Any]]:
                    async with client.stream(
                        "POST",
                        f"/api/sessions/{sid}/turns",
                        json={"prompt": "First turn", "include_live": True},
                    ) as resp:
                        assert resp.status_code == 200
                        return await _collect_sse(resp)

                t1 = asyncio.create_task(_stream_first())
                await asyncio.wait_for(turn1_entered.wait(), timeout=5.0)

                # Queue two messages: Q1 and Q2
                r1 = await client.post(
                    f"/api/sessions/{sid}/queue", json={"prompt": "Original Q1"}
                )
                r2 = await client.post(
                    f"/api/sessions/{sid}/queue", json={"prompt": "Original Q2"}
                )
                assert r1.status_code == 200 and r2.status_code == 200
                q1_id = r1.json()["queue_id"]
                q2_id = r2.json()["queue_id"]

                # Reorder so Q2 is before Q1, then verify duplicate IDs rejected
                bad_re = await client.post(
                    f"/api/sessions/{sid}/queue/reorder",
                    json={"queue_ids": [q1_id, q1_id]},
                )
                assert bad_re.status_code == 400
                re_resp = await client.post(
                    f"/api/sessions/{sid}/queue/reorder",
                    json={"queue_ids": [q2_id, q1_id]},
                )
                assert re_resp.status_code == 200
                assert [q["queue_id"] for q in re_resp.json()["queued"]] == [
                    q2_id,
                    q1_id,
                ]

                # Hold Q2 (now first in queue) while editing it
                hold_resp = await client.patch(
                    f"/api/sessions/{sid}/queue/{q2_id}",
                    json={"held": True},
                )
                assert hold_resp.status_code == 200
                assert hold_resp.json()["item"]["held"] is True

                # Finish turn 1 while Q2 is held
                turn1_gate.set()
                await asyncio.wait_for(t1, timeout=5.0)

                # Neither Q2 nor Q1 should have started!
                assert executed_prompts == ["First turn"]

                # Simulate page reload: session is idle, both items survive as paused in order
                info_resp = await client.get(f"/api/sessions/{sid}")
                assert info_resp.status_code == 200
                info = info_resp.json()
                assert info["status"] == "idle"
                queued = info["queued_prompts"]
                assert [q["queue_id"] for q in queued] == [q2_id, q1_id]
                assert all(q["paused"] is True for q in queued)
                assert queued[0]["held"] is True

                # Held/paused items count as open work in /health and block /release
                health = (await client.get("/api/health")).json()
                assert health["active_turns"] >= 1
                rel = await client.post(f"/api/sessions/{sid}/release")
                assert rel.status_code == 409

                # Edit Q2's text and unhold; stays paused until explicitly sent
                edit_resp = await client.patch(
                    f"/api/sessions/{sid}/queue/{q2_id}",
                    json={"prompt": "Edited Q2", "held": False},
                )
                assert edit_resp.status_code == 200
                assert edit_resp.json()["item"]["prompt"] == "Edited Q2"
                assert edit_resp.json()["item"]["held"] is False
                assert edit_resp.json()["item"]["paused"] is True
                assert executed_prompts == ["First turn"]

                # Two concurrent Send clicks on Q2: exactly one succeeds, the other gets 404
                s_a, s_b = await asyncio.gather(
                    client.post(f"/api/sessions/{sid}/queue/{q2_id}/send"),
                    client.post(f"/api/sessions/{sid}/queue/{q2_id}/send"),
                )
                codes = sorted([s_a.status_code, s_b.status_code])
                assert codes == [200, 404]

                # Wait for both Edited Q2 and Original Q1 to finish in order
                for _ in range(100):
                    st = (await client.get(f"/api/sessions/{sid}")).json()
                    if st["status"] == "idle" and st["queued_prompts"] == []:
                        break
                    await asyncio.sleep(0.05)

                assert executed_prompts == ["First turn", "Edited Q2", "Original Q1"]
                health_done = (await client.get("/api/health")).json()
                assert health_done["active_turns"] == 0

    try:
        asyncio.run(_run())
    finally:
        app.state.session_store.close()


def test_queue_hold_second_item_runs_first_then_pauses_second(tmp_path: Path) -> None:
    """When item 2 is held and item 1 is not, item 1 runs when turn 1 ends and item 2 stays paused."""
    ws = tmp_path / "ws"
    ws.mkdir()
    turn1_gate = asyncio.Event()
    turn1_entered = asyncio.Event()
    executed: list[str] = []

    async def model_fn(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        latest = _user_texts(messages)[-1]
        executed.append(latest)
        if latest == "T1":
            turn1_entered.set()
            await turn1_gate.wait()
        return ModelResponse(parts=[TextPart(content=f"ok {latest}")])

    app = _make_app(tmp_path, ws)

    async def _run() -> None:
        transport = httpx.ASGITransport(app=app)
        headers = {"Authorization": f"Bearer {app.state.api_token}"}
        async with httpx.AsyncClient(
            transport=transport, base_url="http://127.0.0.1:8420", headers=headers
        ) as client:
            with patch(
                "maverick_harness.agent.loop.create_model",
                return_value=FunctionModel(model_fn),
            ):
                sid = (
                    await client.post("/api/sessions", json={"workspace_root": str(ws)})
                ).json()["session_id"]

                async def _stream() -> None:
                    async with client.stream(
                        "POST",
                        f"/api/sessions/{sid}/turns",
                        json={"prompt": "T1"},
                    ) as resp:
                        await _collect_sse(resp)

                task = asyncio.create_task(_stream())
                await asyncio.wait_for(turn1_entered.wait(), timeout=5.0)

                await client.post(f"/api/sessions/{sid}/queue", json={"prompt": "Q1"})
                q2 = (
                    await client.post(
                        f"/api/sessions/{sid}/queue", json={"prompt": "Q2"}
                    )
                ).json()["queue_id"]
                await client.patch(
                    f"/api/sessions/{sid}/queue/{q2}", json={"held": True}
                )

                turn1_gate.set()
                await asyncio.wait_for(task, timeout=5.0)

                assert executed == ["T1", "Q1"]
                st = (await client.get(f"/api/sessions/{sid}")).json()
                assert len(st["queued_prompts"]) == 1
                assert st["queued_prompts"][0]["queue_id"] == q2
                assert st["queued_prompts"][0]["paused"] is True

                # Stop returns paused texts back to the input box
                cancel_resp = await client.post(f"/api/sessions/{sid}/cancel")
                assert cancel_resp.status_code == 200
                assert cancel_resp.json()["returned_messages"] == ["Q2"]
                assert cancel_resp.json()["queued"] == []

    try:
        asyncio.run(_run())
    finally:
        app.state.session_store.close()


def test_queue_send_now_while_busy_steers_without_duplicating(tmp_path: Path) -> None:
    """POST /queue/{id}/send while busy atomically removes the item and injects it as a steer."""
    ws = tmp_path / "ws"
    ws.mkdir()
    tool_started = asyncio.Event()
    tool_gate = asyncio.Event()
    seen_steps: list[list[str]] = []
    step = 0

    async def model_fn(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal step
        step += 1
        seen_steps.append(_user_texts(messages))
        if step == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="glob_files",
                        args={"pattern": "*"},
                        tool_call_id="c1",
                    )
                ]
            )
        return ModelResponse(parts=[TextPart(content=f"finished step {step}")])

    app = _make_app(tmp_path, ws)

    async def _run() -> None:
        transport = httpx.ASGITransport(app=app)
        headers = {"Authorization": f"Bearer {app.state.api_token}"}
        async with httpx.AsyncClient(
            transport=transport, base_url="http://127.0.0.1:8420", headers=headers
        ) as client:
            with patch(
                "maverick_harness.agent.loop.create_model",
                return_value=FunctionModel(model_fn),
            ):
                sid = (
                    await client.post(
                        "/api/sessions",
                        json={
                            "workspace_root": str(ws),
                            "permission_mode": "full_access",
                        },
                    )
                ).json()["session_id"]

                # Hook into turn via slow model call on step 1
                orig_fn = model_fn

                async def gated_model_fn(
                    messages: list[ModelMessage], info: AgentInfo
                ) -> ModelResponse:
                    if step == 0:
                        tool_started.set()
                        await tool_gate.wait()
                    return await orig_fn(messages, info)

                with patch(
                    "maverick_harness.agent.loop.create_model",
                    return_value=FunctionModel(gated_model_fn),
                ):
                    sid2 = (
                        await client.post(
                            "/api/sessions",
                            json={
                                "workspace_root": str(ws),
                                "permission_mode": "full_access",
                            },
                        )
                    ).json()["session_id"]

                    async def _stream() -> list[dict[str, Any]]:
                        async with client.stream(
                            "POST",
                            f"/api/sessions/{sid2}/turns",
                            json={"prompt": "Start"},
                        ) as resp:
                            return await _collect_sse(resp)

                    task = asyncio.create_task(_stream())
                    await asyncio.wait_for(tool_started.wait(), timeout=5.0)

                    q_resp = await client.post(
                        f"/api/sessions/{sid2}/queue",
                        json={"prompt": "Actually do X instead"},
                    )
                    qid = q_resp.json()["queue_id"]

                    send_resp = await client.post(
                        f"/api/sessions/{sid2}/queue/{qid}/send"
                    )
                    assert send_resp.status_code == 200
                    assert send_resp.json()["status"] == "steering"
                    assert send_resp.json()["queued"] == []

                    # Second send gets 404 (already popped)
                    second_send = await client.post(
                        f"/api/sessions/{sid2}/queue/{qid}/send"
                    )
                    assert second_send.status_code == 404

                    tool_gate.set()
                    events = await asyncio.wait_for(task, timeout=5.0)

                    # Delivered as a steer, NOT as a second separate turn
                    replies = [
                        e for e in events if e.get("event_type") == "AssistantReply"
                    ]
                    assert len(replies) == 1
                    steers = [
                        e for e in events if e.get("event_type") == "SteerDelivered"
                    ]
                    assert any(e.get("text") == "Actually do X instead" for e in steers)
                    assert sid != sid2

    try:
        asyncio.run(_run())
    finally:
        app.state.session_store.close()


def test_mid_turn_model_switch_applies_to_next_and_queued_turns_and_handles_failure(
    tmp_path: Path,
) -> None:
    """Model picked mid-turn never affects the running turn, applies to a queued or next turn,
    and keeps the old model with a clear notice when the picked model cannot be used.
    """
    ws = tmp_path / "ws"
    ws.mkdir()
    turn1_entered = asyncio.Event()
    turn1_gate = asyncio.Event()
    models_used: list[tuple[str, str]] = []

    def fake_create_model(model_spec: str) -> FunctionModel:
        if model_spec == "openai:broken-model":
            raise RuntimeError("Missing API key for openai:broken-model")

        async def _fn(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
            latest = _user_texts(messages)[-1]
            models_used.append((model_spec, latest))
            if latest in {"Turn 1", "Turn 3"}:
                turn1_entered.set()
                await turn1_gate.wait()
            return ModelResponse(parts=[TextPart(content=f"{model_spec}: {latest}")])

        return FunctionModel(_fn)

    app = _make_app(tmp_path, ws)

    async def _run() -> None:
        transport = httpx.ASGITransport(app=app)
        headers = {"Authorization": f"Bearer {app.state.api_token}"}
        async with httpx.AsyncClient(
            transport=transport, base_url="http://127.0.0.1:8420", headers=headers
        ) as client:
            with patch(
                "maverick_harness.agent.loop.create_model",
                side_effect=fake_create_model,
            ):
                created = await client.post(
                    "/api/sessions",
                    json={"workspace_root": str(ws), "model_spec": "ollama:model-a"},
                )
                assert created.status_code == 200
                sid = created.json()["session_id"]

                # 1. Start Turn 1 on ollama:model-a, pick ollama:model-b mid-turn, queue Turn 2
                async def _stream_turn(prompt: str) -> list[dict[str, Any]]:
                    async with client.stream(
                        "POST",
                        f"/api/sessions/{sid}/turns",
                        json={"prompt": prompt, "include_live": True},
                    ) as resp:
                        assert resp.status_code == 200
                        return await _collect_sse(resp)

                t1 = asyncio.create_task(_stream_turn("Turn 1"))
                await asyncio.wait_for(turn1_entered.wait(), timeout=5.0)

                patch_resp = await client.patch(
                    f"/api/sessions/{sid}", json={"model_spec": "ollama:model-b"}
                )
                assert patch_resp.status_code == 200
                body = patch_resp.json()
                assert body["model_spec"] == "ollama:model-a"
                assert body["pending_model_spec"] == "ollama:model-b"

                # Selecting current model clears pending, then re-select model-b
                clear_resp = await client.patch(
                    f"/api/sessions/{sid}", json={"model_spec": "ollama:model-a"}
                )
                assert clear_resp.json()["pending_model_spec"] is None
                re_resp = await client.patch(
                    f"/api/sessions/{sid}", json={"model_spec": "ollama:model-b"}
                )
                assert re_resp.json()["pending_model_spec"] == "ollama:model-b"

                await client.post(
                    f"/api/sessions/{sid}/queue", json={"prompt": "Turn 2"}
                )

                turn1_gate.set()
                events1 = await asyncio.wait_for(t1, timeout=5.0)
                assert models_used == [
                    ("ollama:model-a", "Turn 1"),
                    ("ollama:model-b", "Turn 2"),
                ]
                assert any(
                    e.get("event_type") == "ModelSwitched"
                    and e.get("model_spec") == "ollama:model-b"
                    for e in events1
                )
                st_after = (await client.get(f"/api/sessions/{sid}")).json()
                assert st_after["model_spec"] == "ollama:model-b"
                assert st_after["pending_model_spec"] is None

                # 2. Start Turn 3 on ollama:model-b, pick unusable model mid-turn (no queue)
                turn1_entered.clear()
                turn1_gate.clear()
                t3 = asyncio.create_task(_stream_turn("Turn 3"))
                await asyncio.wait_for(turn1_entered.wait(), timeout=5.0)

                bad_patch = await client.patch(
                    f"/api/sessions/{sid}", json={"model_spec": "openai:broken-model"}
                )
                assert bad_patch.status_code == 200
                assert bad_patch.json()["pending_model_spec"] == "openai:broken-model"

                turn1_gate.set()
                events3 = await asyncio.wait_for(t3, timeout=5.0)
                failed_evs = [
                    e for e in events3 if e.get("event_type") == "ModelSwitchFailed"
                ]
                assert len(failed_evs) == 1
                assert failed_evs[0]["requested_model_spec"] == "openai:broken-model"
                assert failed_evs[0]["model_spec"] == "ollama:model-b"
                assert "Keeping ollama:model-b" in failed_evs[0]["error"]

                st_final = (await client.get(f"/api/sessions/{sid}")).json()
                assert st_final["model_spec"] == "ollama:model-b"
                assert st_final["pending_model_spec"] is None

    try:
        asyncio.run(_run())
    finally:
        app.state.session_store.close()


@pytest.mark.parametrize("use_git", [True, False])
def test_workspace_files_endpoint_excludes_ignored_secrets_and_outside_symlinks(
    tmp_path: Path, use_git: bool
) -> None:
    """GET /api/sessions/{id}/files returns only non-ignored, non-secret files inside the
    workspace (blocking symlinks outside the folder), supports query filtering and limit.
    """
    outside = tmp_path / "outside"
    outside.mkdir()
    outside_secret = outside / "top_secret.txt"
    outside_secret.write_text("do not leak\n", encoding="utf-8")

    ws = tmp_path / "project"
    if use_git:
        _init_git_repo(ws)
    else:
        ws.mkdir()
        (ws / "README.md").write_text("# Demo\n", encoding="utf-8")

    (ws / ".gitignore").write_text("ignored.log\nbuild_out/\n", encoding="utf-8")
    (ws / "ignored.log").write_text("ignored\n", encoding="utf-8")
    (ws / "build_out").mkdir()
    (ws / "build_out" / "artifact.js").write_text("compiled\n", encoding="utf-8")
    (ws / "src").mkdir()
    (ws / "src" / "app.py").write_text("print('hi')\n", encoding="utf-8")
    (ws / "src" / "utils.py").write_text("x = 1\n", encoding="utf-8")
    (ws / ".env").write_text("SECRET=123\n", encoding="utf-8")
    (ws / "node_modules").mkdir()
    (ws / "node_modules" / "pkg.js").write_text("module\n", encoding="utf-8")

    # Symlinks pointing outside the project (file symlink and directory symlink)
    (ws / "escape_file.txt").symlink_to(outside_secret)
    (ws / "escape_dir").symlink_to(outside)

    app = _make_app(tmp_path, ws)

    async def _run() -> None:
        transport = httpx.ASGITransport(app=app)
        headers = {"Authorization": f"Bearer {app.state.api_token}"}
        async with httpx.AsyncClient(
            transport=transport, base_url="http://127.0.0.1:8420", headers=headers
        ) as client:
            with patch(
                "maverick_harness.agent.loop.create_model",
                return_value=FunctionModel(
                    lambda _m, _i: ModelResponse(parts=[TextPart(content="ok")])
                ),
            ):
                sid = (
                    await client.post("/api/sessions", json={"workspace_root": str(ws)})
                ).json()["session_id"]

                resp = await client.get(f"/api/sessions/{sid}/files")
                assert resp.status_code == 200
                files = resp.json()["files"]
                assert "README.md" in files
                assert "src/app.py" in files
                assert "src/utils.py" in files
                assert "ignored.log" not in files
                assert "build_out/artifact.js" not in files
                assert ".env" not in files
                assert "node_modules/pkg.js" not in files
                assert "escape_file.txt" not in files
                assert not any(f.startswith("escape_dir") for f in files)
                assert not any(f.startswith(".git/") for f in files)

                # Query filtering
                q_resp = await client.get(
                    f"/api/sessions/{sid}/files", params={"q": "app"}
                )
                assert q_resp.status_code == 200
                assert q_resp.json()["files"] == ["src/app.py"]

                # Limit + truncated flag
                lim_resp = await client.get(
                    f"/api/sessions/{sid}/files", params={"limit": 2}
                )
                assert lim_resp.status_code == 200
                assert len(lim_resp.json()["files"]) == 2
                assert lim_resp.json()["truncated"] is True

    try:
        asyncio.run(_run())
    finally:
        app.state.session_store.close()


def test_queued_behind_paused_runs_in_order_on_new_turn_and_never_autostarts_on_reload(
    tmp_path: Path,
) -> None:
    """Check 1 fix: saving a paused message leaves it idle across reloads; starting a new turn
    unpauses non-held paused messages so they and newly queued items run after it in order.
    """
    ws = tmp_path / "ws"
    ws.mkdir()
    turn_entered = asyncio.Event()
    turn_gate = asyncio.Event()
    executed: list[str] = []

    async def model_fn(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        latest = _user_texts(messages)[-1]
        executed.append(latest)
        if latest in {"Turn 1", "New turn"}:
            turn_entered.set()
            await turn_gate.wait()
        return ModelResponse(parts=[TextPart(content=f"ok: {latest}")])

    app = _make_app(tmp_path, ws)

    async def _run() -> None:
        transport = httpx.ASGITransport(app=app)
        headers = {"Authorization": f"Bearer {app.state.api_token}"}
        async with httpx.AsyncClient(
            transport=transport, base_url="http://127.0.0.1:8420", headers=headers
        ) as client:
            with patch(
                "maverick_harness.agent.loop.create_model",
                return_value=FunctionModel(model_fn),
            ):
                sid = (
                    await client.post("/api/sessions", json={"workspace_root": str(ws)})
                ).json()["session_id"]

                async def _stream_turn(prompt: str) -> list[dict[str, Any]]:
                    async with client.stream(
                        "POST", f"/api/sessions/{sid}/turns", json={"prompt": prompt}
                    ) as resp:
                        assert resp.status_code == 200
                        return await _collect_sse(resp)

                t1 = asyncio.create_task(_stream_turn("Turn 1"))
                await asyncio.wait_for(turn_entered.wait(), timeout=5.0)

                q1_id = (
                    await client.post(
                        f"/api/sessions/{sid}/queue", json={"prompt": "Paused Q1"}
                    )
                ).json()["queue_id"]
                await client.patch(
                    f"/api/sessions/{sid}/queue/{q1_id}", json={"held": True}
                )

                turn_gate.set()
                await asyncio.wait_for(t1, timeout=5.0)
                assert executed == ["Turn 1"]

                # Save Q1 (unheld, still paused while idle)
                save_resp = await client.patch(
                    f"/api/sessions/{sid}/queue/{q1_id}",
                    json={"prompt": "Saved Q1", "held": False},
                )
                assert save_resp.status_code == 200
                assert save_resp.json()["item"]["paused"] is True
                assert save_resp.json()["item"]["held"] is False

                # Reload while idle: nothing starts by itself
                reloaded = (await client.get(f"/api/sessions/{sid}")).json()
                assert reloaded["status"] == "idle"
                assert [q["prompt"] for q in reloaded["queued_prompts"]] == ["Saved Q1"]
                assert executed == ["Turn 1"]

                # Start a new turn and queue Q2 while it runs -> Saved Q1 then Q2 run in order
                turn_entered.clear()
                turn_gate.clear()
                t2 = asyncio.create_task(_stream_turn("New turn"))
                await asyncio.wait_for(turn_entered.wait(), timeout=5.0)

                await client.post(
                    f"/api/sessions/{sid}/queue", json={"prompt": "Queued Q2"}
                )
                turn_gate.set()
                await asyncio.wait_for(t2, timeout=5.0)

                assert executed == ["Turn 1", "New turn", "Saved Q1", "Queued Q2"]

    try:
        asyncio.run(_run())
    finally:
        app.state.session_store.close()


def test_workspace_files_finds_last_file_in_9000_file_project(tmp_path: Path) -> None:
    """Check 1 fix: list_workspace_files searches all file names before limiting, so a
    9,000-file project finds the last file by name.
    """
    from maverick_harness.tools.files import list_workspace_files

    ws = tmp_path / "big_project"
    ws.mkdir()
    # Create 9,000 files across 90 subdirectories (100 files per dir)
    for d in range(90):
        sub = ws / f"dir_{d:02d}"
        sub.mkdir()
        for f in range(100):
            idx = d * 100 + f
            (sub / f"file_{idx:04d}.txt").write_text("", encoding="utf-8")

    files, truncated = list_workspace_files(ws, query="file_8999.txt", limit=20)
    assert files == ["dir_89/file_8999.txt"]
    assert truncated is False

    # Unfiltered query still respects the cap and sets truncated=True
    top, top_trunc = list_workspace_files(ws, query="", limit=25)
    assert len(top) == 25
    assert top_trunc is True
