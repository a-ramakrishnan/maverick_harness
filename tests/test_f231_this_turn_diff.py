"""F231 tests: "This turn" diff shows only Mel's changes via per-turn start copies."""

from __future__ import annotations

import asyncio
import os
import subprocess
import threading
import time
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any
from unittest.mock import patch

from fastapi.testclient import TestClient
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from maverick_harness.server.app import create_app
from maverick_harness.vcs.checkpoints import (
    CheckpointError,
    create_checkpoint,
    create_turn_start,
    list_checkpoints,
    list_turn_starts,
)
from maverick_harness.vcs.diffs import compute_session_diff

_GIT_ENV = {
    **os.environ,
    "GIT_AUTHOR_NAME": "Test",
    "GIT_AUTHOR_EMAIL": "test@example.com",
    "GIT_COMMITTER_NAME": "Test",
    "GIT_COMMITTER_EMAIL": "test@example.com",
}


def _init_git_repo(repo: Path) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    (repo / "README.md").write_text("# Demo\n", encoding="utf-8")
    (repo / "shared.py").write_text(
        "line1 = 'orig'\nline2 = 'orig'\nline3 = 'orig'\n", encoding="utf-8"
    )
    subprocess.run(["git", "add", "."], cwd=repo, check=True, capture_output=True)
    subprocess.run(
        ["git", "commit", "-m", "initial"],
        cwd=repo,
        env=_GIT_ENV,
        check=True,
        capture_output=True,
    )


def _list_all_mel_refs(repo: Path) -> list[str]:
    proc = subprocess.run(
        ["git", "for-each-ref", "--format=%(refname)", "refs/mel/"],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    )
    return [line.strip() for line in proc.stdout.splitlines() if line.strip()]


def _make_client(tmp_path: Path, repo: Path) -> tuple[TestClient, dict[str, str]]:
    app = create_app(
        default_workspace_root=repo,
        api_token="f231-tok",
        sessions_db_path=tmp_path / "sessions.db",
        telemetry_db_path=tmp_path / "telemetry.db",
        provenance_db_path=tmp_path / "provenance.db",
        traces_dir=tmp_path / "traces",
        outputs_dir=tmp_path / "outputs",
        allow_api_auto_approve=True,
    )
    return TestClient(app, base_url="http://127.0.0.1:8000"), {
        "Authorization": "Bearer f231-tok"
    }


def _create_session(client: TestClient, headers: dict[str, str]) -> str:
    resp = client.post(
        "/api/sessions",
        json={
            "agent_name": "build",
            "model_spec": "openai:gpt-5",
            "permission_mode": "full_access",
            "auto_approve": True,
        },
        headers=headers,
    )
    assert resp.status_code == 200, resp.text
    return str(resp.json()["session_id"])


def _run_turn(
    client: TestClient, headers: dict[str, str], sid: str, prompt: str
) -> str:
    resp = client.post(
        f"/api/sessions/{sid}/turns",
        json={"prompt": prompt},
        headers=headers,
    )
    assert resp.status_code == 200, resp.text
    return resp.text


def _get_turn_diff(client: TestClient, headers: dict[str, str], sid: str) -> dict:
    resp = client.get(
        f"/api/sessions/{sid}/diff",
        params={"scope": "turn"},
        headers=headers,
    )
    assert resp.status_code == 200, resp.text
    return resp.json()


def test_f231_turn_diff_isolates_mel_changes_across_user_edits_slash_commands_and_commits(
    tmp_path: Path,
) -> None:
    """Covers: edit before turn 1, edit after turn, edit between turns, same-file edit,
    turn without changes, /verify status after turn, and commit after turn."""
    repo = tmp_path / "repo"
    _init_git_repo(repo)

    call_counts: dict[str, int] = {}

    def model_fn(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        # Find latest user prompt
        user_text = ""
        for msg in reversed(messages):
            for part in getattr(msg, "parts", ()):
                if getattr(part, "part_kind", "") == "user-prompt":
                    user_text = str(getattr(part, "content", ""))
                    break
            if user_text:
                break

        seen_tool_return = any(
            getattr(part, "part_kind", "") == "tool-return"
            for msg in messages[-1:]
            for part in getattr(msg, "parts", ())
        )
        if seen_tool_return:
            return ModelResponse(parts=[TextPart(content=f"done: {user_text}")])

        call_counts[user_text] = call_counts.get(user_text, 0) + 1
        if user_text == "turn1-shared":
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="edit_file",
                        args={
                            "path": "shared.py",
                            "old_text": "line2 = 'orig'",
                            "new_text": "line2 = 'mel-turn1'",
                        },
                        tool_call_id="c-t1",
                    )
                ]
            )
        if user_text == "turn2-new-file":
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="write_file",
                        args={"path": "mel_t2.py", "content": "x = 2\n"},
                        tool_call_id="c-t2",
                    )
                ]
            )
        # turn3-no-changes: answer without editing anything
        return ModelResponse(parts=[TextPart(content="no edits needed")])

    with patch(
        "maverick_harness.agent.loop.create_model",
        return_value=FunctionModel(model_fn),
    ):
        client, headers = _make_client(tmp_path, repo)
        with client:
            sid = _create_session(client, headers)

            # 1. Edit before the first turn -> "This turn" returns NO files!
            (repo / "user_before_t1.txt").write_text(
                "before turn 1\n", encoding="utf-8"
            )
            (repo / "shared.py").write_text(
                "line1 = 'user-before'\nline2 = 'orig'\nline3 = 'orig'\n",
                encoding="utf-8",
            )
            diff0 = _get_turn_diff(client, headers, sid)
            assert diff0["is_git_repo"] is True
            assert diff0["files"] == []
            assert diff0["head_object"] == ""

            # 2. Turn 1: Mel edits line2 of shared.py (same file user edited before turn 1!)
            _run_turn(client, headers, sid, "turn1-shared")
            diff1 = _get_turn_diff(client, headers, sid)
            assert diff1["base_ref"] == f"refs/mel/turn-starts/{sid}/1"
            assert diff1["head_object"] != ""
            assert [f["path"] for f in diff1["files"]] == ["shared.py"]
            assert "+line2 = 'mel-turn1'" in diff1["raw_diff"]
            assert "user-before" not in diff1["raw_diff"].split("@@", 2)[-1] or (
                "+line1 = 'user-before'" not in diff1["raw_diff"]
            )
            assert "+line1 = 'user-before'" not in diff1["raw_diff"]

            # 3. Edit AFTER turn 1 (both a separate file AND line3 of the SAME file shared.py!)
            (repo / "user_after_t1.txt").write_text("after turn 1\n", encoding="utf-8")
            (repo / "shared.py").write_text(
                "line1 = 'user-before'\nline2 = 'mel-turn1'\nline3 = 'user-after'\n",
                encoding="utf-8",
            )
            diff1_after_user = _get_turn_diff(client, headers, sid)
            assert [f["path"] for f in diff1_after_user["files"]] == ["shared.py"]
            assert "+line2 = 'mel-turn1'" in diff1_after_user["raw_diff"]
            assert "user-after" not in diff1_after_user["raw_diff"]
            # head_object snapshot has Mel's end-of-turn content, NOT the user's later line3 edit
            head_show = subprocess.run(
                ["git", "show", f"{diff1_after_user['head_object']}:shared.py"],
                cwd=repo,
                check=True,
                capture_output=True,
                text=True,
            )
            assert "line2 = 'mel-turn1'" in head_show.stdout
            assert "line3 = 'orig'" in head_show.stdout
            assert "user-after" not in head_show.stdout

            # 4. /verify status after a turn saves NO start copy and preserves turn 1's diff
            starts_before_verify = [c.turn for c in list_turn_starts(repo, sid)]
            _run_turn(client, headers, sid, "/verify status")
            assert [c.turn for c in list_turn_starts(repo, sid)] == starts_before_verify
            diff_after_verify = _get_turn_diff(client, headers, sid)
            assert diff_after_verify["base_ref"] == f"refs/mel/turn-starts/{sid}/1"
            assert [f["path"] for f in diff_after_verify["files"]] == ["shared.py"]

            # 5. User commits after turn 1 -> "This turn" STILL shows Mel's turn 1 diff
            subprocess.run(
                ["git", "add", "-A"], cwd=repo, check=True, capture_output=True
            )
            subprocess.run(
                ["git", "commit", "-m", "user commit after turn 1"],
                cwd=repo,
                env=_GIT_ENV,
                check=True,
                capture_output=True,
            )
            diff_after_commit = _get_turn_diff(client, headers, sid)
            assert diff_after_commit["base_ref"] == f"refs/mel/turn-starts/{sid}/1"
            assert [f["path"] for f in diff_after_commit["files"]] == ["shared.py"]
            assert "+line2 = 'mel-turn1'" in diff_after_commit["raw_diff"]

            # 6. Edit BETWEEN turns (after turn 1, before turn 2), then Mel runs turn 2
            (repo / "user_between.txt").write_text("between turns\n", encoding="utf-8")
            _run_turn(client, headers, sid, "turn2-new-file")
            diff2 = _get_turn_diff(client, headers, sid)
            assert diff2["base_ref"] == f"refs/mel/turn-starts/{sid}/2"
            assert diff2["head_object"] != ""
            assert [f["path"] for f in diff2["files"]] == ["mel_t2.py"]

            # 7. Turn 3 without changes -> returns 0 files (even though user_between.txt is uncommitted!)
            _run_turn(client, headers, sid, "turn3-no-changes")
            diff3 = _get_turn_diff(client, headers, sid)
            assert diff3["base_ref"] == f"refs/mel/turn-starts/{sid}/3"
            assert diff3["files"] == []


def test_f231_revert_outside_changes_clear_delete_and_uncounted_turn_cleanup(
    tmp_path: Path,
) -> None:
    """Covers: Revert + outside-changes warning + turn-start pruning, uncounted turn cleanup,
    Clear (/reset), and Delete leaving zero refs/mel/ refs."""
    repo = tmp_path / "repo"
    _init_git_repo(repo)

    def model_fn(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        user_text = ""
        for msg in reversed(messages):
            for part in getattr(msg, "parts", ()):
                if getattr(part, "part_kind", "") == "user-prompt":
                    user_text = str(getattr(part, "content", ""))
                    break
            if user_text:
                break
        if any(
            getattr(part, "part_kind", "") == "tool-return"
            for msg in messages[-1:]
            for part in getattr(msg, "parts", ())
        ):
            return ModelResponse(parts=[TextPart(content=f"ok:{user_text}")])
        if user_text == "t1":
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="write_file",
                        args={"path": "t1.txt", "content": "one\n"},
                        tool_call_id="ct1",
                    )
                ]
            )
        if user_text == "t2":
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="write_file",
                        args={"path": "t2.txt", "content": "two\n"},
                        tool_call_id="ct2",
                    )
                ]
            )
        if user_text == "boom":
            raise RuntimeError("immediate model failure")
        return ModelResponse(parts=[TextPart(content="ok")])

    with patch(
        "maverick_harness.agent.loop.create_model",
        return_value=FunctionModel(model_fn),
    ):
        client, headers = _make_client(tmp_path, repo)
        with client:
            sid = _create_session(client, headers)

            _run_turn(client, headers, sid, "t1")
            _run_turn(client, headers, sid, "t2")
            assert [c.turn for c in list_checkpoints(repo, sid)] == [0, 1, 2]
            assert [c.turn for c in list_turn_starts(repo, sid)] == [1, 2]

            # Uncounted turn (immediate model error before any tool) deletes its start copy (turn 3)
            _run_turn(client, headers, sid, "boom")
            assert [c.turn for c in list_checkpoints(repo, sid)] == [0, 1, 2]
            assert [c.turn for c in list_turn_starts(repo, sid)] == [1, 2]

            # User modifies a file outside Mel -> Revert without force MUST still warn (409)
            (repo / "outside.txt").write_text("edited by hand\n", encoding="utf-8")
            rev_warn = client.post(
                f"/api/sessions/{sid}/revert/1",
                json={"force": False},
                headers=headers,
            )
            assert rev_warn.status_code == 409
            assert "outside.txt" in rev_warn.text

            # Revert with force=True -> deletes turn 2's checkpoint AND turn-start; "This turn" shows turn 1!
            rev_ok = client.post(
                f"/api/sessions/{sid}/revert/1",
                json={"force": True},
                headers=headers,
            )
            assert rev_ok.status_code == 200, rev_ok.text
            assert [c.turn for c in list_checkpoints(repo, sid)] == [0, 1]
            assert [c.turn for c in list_turn_starts(repo, sid)] == [1]
            diff_after_rev = _get_turn_diff(client, headers, sid)
            assert diff_after_rev["base_ref"] == f"refs/mel/turn-starts/{sid}/1"
            assert [f["path"] for f in diff_after_rev["files"]] == ["t1.txt"]

            # Clear (/reset) removes all turn-start refs
            reset_resp = client.post(f"/api/sessions/{sid}/reset", headers=headers)
            assert reset_resp.status_code == 200
            assert list_turn_starts(repo, sid) == []
            assert _get_turn_diff(client, headers, sid)["files"] == []

            # Run a turn after reset, then Delete session -> ZERO refs/mel/ refs remain!
            _run_turn(client, headers, sid, "t1")
            assert any(
                f"refs/mel/turn-starts/{sid}/" in r for r in _list_all_mel_refs(repo)
            )
            del_resp = client.delete(f"/api/sessions/{sid}", headers=headers)
            assert del_resp.status_code == 200
            assert _list_all_mel_refs(repo) == []


def test_f231_running_turn_diff_and_failed_start_copy_never_blocks_turn(
    tmp_path: Path,
) -> None:
    """Covers: running turn compares start copy to live files (head_object=''),
    and a failing or timed-out start copy / checkpoint never blocks the turn."""
    repo = tmp_path / "repo"
    _init_git_repo(repo)

    in_tool = threading.Event()
    release_tool = threading.Event()

    def running_model_fn(
        messages: list[ModelMessage], _info: AgentInfo
    ) -> ModelResponse:
        if any(
            getattr(part, "part_kind", "") == "tool-return"
            for msg in messages[-1:]
            for part in getattr(msg, "parts", ())
        ):
            in_tool.set()
            assert release_tool.wait(timeout=10), (
                "Timed out waiting for test to inspect live diff"
            )
            return ModelResponse(parts=[TextPart(content="live turn finished")])
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="write_file",
                    args={"path": "live_edit.py", "content": "live = True\n"},
                    tool_call_id="c-live",
                )
            ]
        )

    with patch(
        "maverick_harness.agent.loop.create_model",
        return_value=FunctionModel(running_model_fn),
    ):
        client, headers = _make_client(tmp_path, repo)
        with client:
            sid = _create_session(client, headers)

            # User edit before turn 1 must NOT appear in live turn 1 diff either!
            (repo / "pre_user.txt").write_text("user pre\n", encoding="utf-8")

            turn_err: list[BaseException] = []

            def _bg_turn() -> None:
                try:
                    _run_turn(client, headers, sid, "do live edit")
                except BaseException as exc:  # noqa: BLE001
                    turn_err.append(exc)

            t = threading.Thread(target=_bg_turn, daemon=True)
            t.start()
            assert in_tool.wait(timeout=10), "Turn did not reach live state"
            try:
                live_diff = _get_turn_diff(client, headers, sid)
                assert live_diff["base_ref"] == f"refs/mel/turn-starts/{sid}/1"
                assert live_diff["head_object"] == ""
                assert [f["path"] for f in live_diff["files"]] == ["live_edit.py"]
            finally:
                release_tool.set()
            t.join(timeout=10)
            assert not turn_err

            # After turn finishes, head_object is populated!
            done_diff = _get_turn_diff(client, headers, sid)
            assert done_diff["head_object"] != ""
            assert [f["path"] for f in done_diff["files"]] == ["live_edit.py"]

    # Failed / timed-out start copy and timed-out checkpoint never block a turn!
    def simple_model_fn(
        _messages: list[ModelMessage], _info: AgentInfo
    ) -> ModelResponse:
        return ModelResponse(parts=[TextPart(content="still succeeded")])

    with patch(
        "maverick_harness.agent.loop.create_model",
        return_value=FunctionModel(simple_model_fn),
    ):
        client2, headers2 = _make_client(tmp_path / "c2", repo)
        with client2:
            sid2 = _create_session(client2, headers2)
            with (
                patch(
                    "maverick_harness.server.app.create_turn_start",
                    side_effect=subprocess.TimeoutExpired(["git", "add", "-A"], 30),
                ),
                patch(
                    "maverick_harness.server.app.create_checkpoint",
                    side_effect=subprocess.TimeoutExpired(["git", "add", "-A"], 30),
                ),
            ):
                body = _run_turn(client2, headers2, sid2, "timeout test")
            assert "still succeeded" in body

            with patch(
                "maverick_harness.server.app.create_turn_start",
                side_effect=CheckpointError("disk full"),
            ):
                body2 = _run_turn(client2, headers2, sid2, "error test")
            assert "still succeeded" in body2


def test_f231_legacy_chat_without_turn_starts_keeps_existing_behaviour(
    tmp_path: Path,
) -> None:
    """Old chats created before F231 (checkpoints only, no refs/mel/turn-starts) keep today's behaviour."""
    repo = tmp_path / "repo"
    _init_git_repo(repo)

    cp0 = create_checkpoint(repo, "legacy-sess", turn=0)
    assert cp0 is not None
    (repo / "legacy.py").write_text("v = 1\n", encoding="utf-8")
    cp1 = create_checkpoint(repo, "legacy-sess", turn=1)
    assert cp1 is not None
    assert list_turn_starts(repo, "legacy-sess") == []

    # Clean worktree after legacy turn 1 -> compares checkpoint:0 to checkpoint:1 with head_object=cp1.tree_sha
    diff_clean = compute_session_diff(repo, "legacy-sess", "turn", turn_active=False)
    assert diff_clean.base_ref == "checkpoint:0"
    assert diff_clean.base_object == cp0.tree_sha
    assert diff_clean.head_object == cp1.tree_sha
    assert [f.path for f in diff_clean.files] == ["legacy.py"]

    # Dirty worktree after legacy turn 1 -> falls back to checkpoint:1 -> working tree (head_object="")
    (repo / "after_legacy.py").write_text("v = 2\n", encoding="utf-8")
    diff_dirty = compute_session_diff(repo, "legacy-sess", "turn", turn_active=False)
    assert diff_dirty.base_ref == "checkpoint:1"
    assert diff_dirty.base_object == cp1.tree_sha
    assert diff_dirty.head_object == ""
    assert [f.path for f in diff_dirty.files] == ["after_legacy.py"]


def test_f231_turn_diff_after_checkpoint_before_turn_marked_finished(
    tmp_path: Path,
) -> None:
    """Asking for scope='turn' after the end checkpoint is saved while active_turn is still True
    (e.g. during post-turn index_and_check_trace_safe) must still list Mel's edited file."""
    repo = tmp_path / "repo"
    _init_git_repo(repo)

    def model_fn(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        if any(
            getattr(part, "part_kind", "") == "tool-return"
            for msg in messages[-1:]
            for part in getattr(msg, "parts", ())
        ):
            return ModelResponse(parts=[TextPart(content="done")])
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="write_file",
                    args={"path": "mel_finished.py", "content": "ok = True\n"},
                    tool_call_id="c-fin",
                )
            ]
        )

    entered_post_check = threading.Event()
    release_post_check = threading.Event()

    def slow_index_and_check(*_args: Any, **_kwargs: Any) -> list[Any]:
        entered_post_check.set()
        assert release_post_check.wait(timeout=10), (
            "Timed out waiting to inspect mid-finalization diff"
        )
        return []

    with (
        patch(
            "maverick_harness.agent.loop.create_model",
            return_value=FunctionModel(model_fn),
        ),
        patch(
            "maverick_harness.server.app.index_and_check_trace_safe",
            side_effect=slow_index_and_check,
        ),
    ):
        client, headers = _make_client(tmp_path, repo)
        with client:
            sid = _create_session(client, headers)
            turn_err: list[BaseException] = []

            def _bg_turn() -> None:
                try:
                    _run_turn(client, headers, sid, "edit file")
                except BaseException as exc:  # noqa: BLE001
                    turn_err.append(exc)

            t = threading.Thread(target=_bg_turn, daemon=True)
            t.start()
            assert entered_post_check.wait(timeout=10), (
                "Turn did not reach index_and_check_trace_safe"
            )
            try:
                # Confirm the turn is still marked running while checkpoint 1 is already saved.
                sess_resp = client.get(f"/api/sessions/{sid}", headers=headers)
                assert sess_resp.status_code == 200
                assert sess_resp.json()["status"] == "running"
                assert [c.turn for c in list_checkpoints(repo, sid)] == [0, 1]

                mid_diff = _get_turn_diff(client, headers, sid)
                assert mid_diff["base_ref"] == f"refs/mel/turn-starts/{sid}/1"
                assert mid_diff["head_object"] != ""
                assert [f["path"] for f in mid_diff["files"]] == ["mel_finished.py"]
            finally:
                release_post_check.set()
            t.join(timeout=10)
            assert not turn_err


def test_f231_slash_command_running_after_user_edit_shows_only_mels_last_turn(
    tmp_path: Path,
) -> None:
    """While a slash command runs (active_turn=True, no new start copy) after the user edited
    a file, 'This turn' must still show only Mel's last turn and not the user's edit."""
    repo = tmp_path / "repo"
    _init_git_repo(repo)

    def model_fn(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        if any(
            getattr(part, "part_kind", "") == "tool-return"
            for msg in messages[-1:]
            for part in getattr(msg, "parts", ())
        ):
            return ModelResponse(parts=[TextPart(content="mel edited")])
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="write_file",
                    args={"path": "mel_only.py", "content": "mel = 1\n"},
                    tool_call_id="c-mel",
                )
            ]
        )

    in_slash = threading.Event()
    release_slash = threading.Event()

    async def slow_run_verify_now(_self: Any) -> AsyncIterator[Any]:
        in_slash.set()
        await asyncio.to_thread(release_slash.wait, 10)
        if False:  # pragma: no cover
            yield None

    with (
        patch(
            "maverick_harness.agent.loop.create_model",
            return_value=FunctionModel(model_fn),
        ),
        patch(
            "maverick_harness.harness.runner.HarnessRunner.run_verify_now",
            new=slow_run_verify_now,
        ),
    ):
        client, headers = _make_client(tmp_path, repo)
        with client:
            sid = _create_session(client, headers)
            _run_turn(client, headers, sid, "create mel_only.py")

            # User edits a file outside Mel after turn 1.
            (repo / "user_outside.py").write_text("user = 1\n", encoding="utf-8")

            slash_err: list[BaseException] = []

            def _bg_slash() -> None:
                try:
                    _run_turn(client, headers, sid, "/verify now")
                except BaseException as exc:  # noqa: BLE001
                    slash_err.append(exc)

            t = threading.Thread(target=_bg_slash, daemon=True)
            t.start()
            assert in_slash.wait(timeout=10), "Slash command did not start"
            try:
                sess_resp = client.get(f"/api/sessions/{sid}", headers=headers)
                assert sess_resp.status_code == 200
                assert sess_resp.json()["status"] == "running"

                during_slash = _get_turn_diff(client, headers, sid)
                assert during_slash["base_ref"] == f"refs/mel/turn-starts/{sid}/1"
                assert during_slash["head_object"] != ""
                assert [f["path"] for f in during_slash["files"]] == ["mel_only.py"]
            finally:
                release_slash.set()
            t.join(timeout=10)
            assert not slash_err

            after_slash = _get_turn_diff(client, headers, sid)
            assert [f["path"] for f in after_slash["files"]] == ["mel_only.py"]


def test_f234_stop_during_slow_start_copy_waits_and_deletes_ref(
    tmp_path: Path,
) -> None:
    """F234: if Stop is pressed while the start copy is being made, Mel waits for the copy
    to finish and then deletes it, leaving no refs/mel/turn-starts/ for the chat."""
    repo = tmp_path / "repo"
    _init_git_repo(repo)

    model_called: list[bool] = []

    def model_fn(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        model_called.append(True)
        return ModelResponse(parts=[TextPart(content="should not run")])

    in_start_copy = threading.Event()
    release_start_copy = threading.Event()
    copy_finished = threading.Event()

    def slow_create_turn_start(workspace_root: Path, session_id: str, turn: int) -> Any:
        in_start_copy.set()
        assert release_start_copy.wait(timeout=10), (
            "Timed out waiting to release slow start copy"
        )
        cp = create_turn_start(workspace_root, session_id, turn)
        copy_finished.set()
        return cp

    with (
        patch(
            "maverick_harness.agent.loop.create_model",
            return_value=FunctionModel(model_fn),
        ),
        patch(
            "maverick_harness.server.app.create_turn_start",
            side_effect=slow_create_turn_start,
        ),
    ):
        client, headers = _make_client(tmp_path, repo)
        with client:
            sid = _create_session(client, headers)
            turn_err: list[BaseException] = []

            def _bg_turn() -> None:
                try:
                    _run_turn(client, headers, sid, "stopped during start copy")
                except BaseException as exc:  # noqa: BLE001
                    turn_err.append(exc)

            t = threading.Thread(target=_bg_turn, daemon=True)
            t.start()
            assert in_start_copy.wait(timeout=10), "Did not enter create_turn_start"
            try:
                cancel_resp = client.post(
                    f"/api/sessions/{sid}/cancel", headers=headers
                )
                assert cancel_resp.status_code == 200, cancel_resp.text
                # Give cancel time to reach _run_single_turn while start copy is still blocked.
                time.sleep(0.1)
                assert not copy_finished.is_set()
            finally:
                release_start_copy.set()

            t.join(timeout=10)
            assert not turn_err

            # Wait briefly for the background producer task to finish its finally block if needed.
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                s = client.get(f"/api/sessions/{sid}", headers=headers).json()
                if s["status"] != "running":
                    break
                time.sleep(0.05)

            assert copy_finished.is_set(), (
                "Expected slow start copy to finish before cleanup"
            )
            assert model_called == []
            assert list_turn_starts(repo, sid) == []
            assert not any(
                r.startswith(f"refs/mel/turn-starts/{sid}/")
                for r in _list_all_mel_refs(repo)
            )
            assert (
                client.get(f"/api/sessions/{sid}", headers=headers).json()["turns"] == 0
            )
