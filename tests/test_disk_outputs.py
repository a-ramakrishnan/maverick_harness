"""Tests for M7: Disk-backed tool outputs, recall after resume/revert, API, CLI, and evals."""

from __future__ import annotations

import asyncio
import hashlib
import os
import stat
import subprocess
import time
from pathlib import Path
from typing import Any

import pytest
from click.testing import CliRunner
from fastapi.testclient import TestClient
from pydantic_ai.messages import (
    ModelMessage,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel

from maverick_harness.acp.server import MelAcpAgent
from maverick_harness.agent.loop import CodingAgent
from maverick_harness.agents.delegate import build_agent_from_spec
from maverick_harness.cli import main as cli_main
from maverick_harness.context.output_store import (
    DEFAULT_MAX_OUTPUT_BYTES,
    DEFAULT_MAX_SESSION_BYTES,
    OutputStore,
    delete_session_outputs,
    prune_old_output_dirs,
    resolve_output_file,
    session_outputs_dir,
)
from maverick_harness.evals.replay import analyze_trace, load_trace
from maverick_harness.evals.runner import (
    EvalRunner,
    load_eval_suite,
    make_reference_model,
)
from maverick_harness.harness.events import ToolCallFinished
from maverick_harness.harness.runner import HarnessRunner
from maverick_harness.harness.swarm import SwarmTask
from maverick_harness.harness.trace import TraceLogger
from maverick_harness.permissions.policy import PermissionPolicy
from maverick_harness.sandbox.local import LocalSandbox
from maverick_harness.server.app import create_app
from maverick_harness.store.sessions import (
    SessionStore,
    StoredSession,
    serialize_messages,
)
from maverick_harness.store.tui_sessions import TuiSessionManager, load_session_history
from maverick_harness.tools.recall import make_recall_tool
from maverick_harness.tools.shell import make_bash_tool


@pytest.fixture(autouse=True)
def _fake_openai_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")


def _make_agent(
    tmp_path: Path,
    model_fn: Any,
    *,
    agent_name: str = "build",
    read_only: bool = False,
    output_store: OutputStore | None = None,
    max_steps: int = 12,
) -> CodingAgent:
    policy = PermissionPolicy(mode="full_access", workspace_root=tmp_path)
    ag = build_agent_from_spec(
        agent_name,
        model_spec="openai:gpt-4o-mini",
        read_only_override=read_only,
        max_steps_override=max_steps,
        policy=policy,
        workspace_root=tmp_path,
        autonomous=True,
        output_store=output_store,
    )
    ag._agent.model = FunctionModel(model_fn)
    return ag


def _collect_turn(runner: HarnessRunner, prompt: str) -> list[Any]:
    async def _run() -> list[Any]:
        out: list[Any] = []
        async for ev in runner.run_turn(prompt):
            out.append(ev)
        return out

    return asyncio.run(_run())


# ---------------------------------------------------------------------------
# 1. Store: permissions, atomic crash safety, redaction, caps, pruning, traversal
# ---------------------------------------------------------------------------


def test_disk_store_permissions_redaction_and_traversal_guard(tmp_path: Path) -> None:
    base = tmp_path / "outputs"
    sess_dir = session_outputs_dir("tui", "sess-perm-1", base_dir=base)
    store = OutputStore(session_dir=sess_dir, base_dir=base)

    secret_text = (
        "line 1: ok\n"
        "API_KEY=sk-ant-1234567890abcdefghij\n"
        "PGPASSWORD=hunter2 psql https://admin:s3cr3t@db.internal/app\n"
    )
    ref = store.put("call_sec_1", secret_text)
    assert ref is not None
    assert ref.path == "tui/sess-perm-1/call_sec_1.txt"

    fpath = store.disk_path("call_sec_1")
    assert fpath is not None
    assert fpath.is_file()

    # Folder 0700, file 0600 (POSIX)
    assert stat.S_IMODE(sess_dir.stat().st_mode) == 0o700
    assert stat.S_IMODE(fpath.stat().st_mode) == 0o600

    # Secrets redacted on disk AND when recalled
    on_disk = fpath.read_text(encoding="utf-8")
    assert "sk-ant-1234567890" not in on_disk
    assert "hunter2" not in on_disk
    assert "s3cr3t" not in on_disk
    assert "[REDACTED]" in on_disk

    recalled = store.get_lines("call_sec_1", 1, 10)
    assert recalled is not None
    assert "sk-ant-1234567890" not in recalled
    assert "hunter2" not in recalled
    assert "s3cr3t" not in recalled

    # SHA-256 and size match file on disk exactly
    raw_bytes = fpath.read_bytes()
    assert ref.size_bytes == len(raw_bytes)
    assert ref.sha256 == hashlib.sha256(raw_bytes).hexdigest()

    # Crafted traversal call_ids stay strictly inside sess_dir
    for bad_id in ("../x", "../../etc/passwd", "/tmp/evil", "..\\win"):
        bad_ref = store.put(bad_id, f"payload for {bad_id}")
        assert bad_ref is not None
        bad_path = store.disk_path(bad_id)
        assert bad_path is not None
        assert bad_path.resolve().parent == sess_dir.resolve()
        assert not (sess_dir.parent / "x.txt").exists()
        assert "payload for" in (store.get_lines(bad_id, 1, 5) or "")


def test_disk_store_crash_mid_write_leaves_no_partial_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    base = tmp_path / "outputs"
    sess_dir = session_outputs_dir("cli", "sess-crash", base_dir=base)
    store = OutputStore(session_dir=sess_dir, base_dir=base)

    real_write = os.write

    def _boom_write(fd: int, data: Any) -> int:
        # Write first 5 bytes then simulate crash
        real_write(fd, bytes(data)[:5])
        raise OSError("simulated power loss mid-write")

    monkeypatch.setattr(os, "write", _boom_write)
    with pytest.raises(OSError, match="simulated power loss"):
        store.put("crash_call", "hello world this should not half-land")

    # Neither final .txt nor temporary .tmp file should remain
    leftovers = list(sess_dir.iterdir()) if sess_dir.exists() else []
    assert leftovers == []
    assert store.get_lines("crash_call") is None


def test_disk_store_per_output_cap_per_session_cap_and_30_day_prune(
    tmp_path: Path,
) -> None:
    assert DEFAULT_MAX_OUTPUT_BYTES == 20 * 1024 * 1024
    assert DEFAULT_MAX_SESSION_BYTES == 200 * 1024 * 1024

    base = tmp_path / "outputs"
    sess_dir = session_outputs_dir("tui", "sess-caps", base_dir=base)
    store = OutputStore(
        session_dir=sess_dir,
        base_dir=base,
        max_output_bytes=1000,
        max_session_bytes=1800,
        cache_bytes=512,
    )

    # Per-output cap keeps start and end
    huge = "START_MARKER\n" + ("M" * 4000) + "\nEND_MARKER"
    ref_huge = store.put("huge_1", huge)
    assert ref_huge is not None
    assert ref_huge.truncated is True
    assert ref_huge.size_bytes <= 1000
    stored_huge = store.read_text("huge_1") or ""
    assert "START_MARKER" in stored_huge
    assert "END_MARKER" in stored_huge
    assert "omitted to stay within" in stored_huge

    # Per-session cap evicts oldest files first
    sess_dir2 = session_outputs_dir("tui", "sess-evict", base_dir=base)
    store2 = OutputStore(
        session_dir=sess_dir2,
        base_dir=base,
        max_output_bytes=1000,
        max_session_bytes=1200,
        cache_bytes=0,
    )
    store2.put("first", "A" * 500)
    time.sleep(0.02)
    store2.put("second", "B" * 500)
    time.sleep(0.02)
    store2.put("third", "C" * 500)
    # Total would be 1500 > 1200 -> "first" evicted, "second" and "third" remain
    assert store2.get_lines("first") is None
    assert "no longer available" in make_recall_tool(store2)("first")
    assert store2.get_lines("second") is not None
    assert store2.get_lines("third") is not None

    # 30-day pruning removes stale session folders and keeps fresh ones
    old_dir = session_outputs_dir("web", "old-sess", base_dir=base)
    old_store = OutputStore(session_dir=old_dir, base_dir=base)
    old_store.put("c_old", "stale data")
    old_ts = time.time() - (35 * 86_400)
    for f in old_dir.rglob("*"):
        os.utime(f, (old_ts, old_ts))
    os.utime(old_dir, (old_ts, old_ts))

    report = prune_old_output_dirs(base, older_than_days=30)
    assert report.removed_sessions == 1
    assert "web/old-sess" in report.removed_paths
    assert not old_dir.exists()
    assert sess_dir2.exists()


# ---------------------------------------------------------------------------
# 2. Saving: every tool type, 50,000-line run_bash middle recall, --no-trace
# ---------------------------------------------------------------------------


def test_every_tool_saved_50k_bash_middle_recall_and_no_trace(tmp_path: Path) -> None:
    (tmp_path / "hello.txt").write_text("hello small file\n", encoding="utf-8")

    # Direct 50,000-line run_bash test: middle line 25,000 is recallable from disk
    base = tmp_path / "outputs"
    sess_dir = session_outputs_dir("cli", "sess-50k", base_dir=base)
    store = OutputStore(session_dir=sess_dir, base_dir=base, cache_bytes=1024)
    bash_tool = make_bash_tool(LocalSandbox(workspace_root=tmp_path), store=store)

    cmd = (
        'python3 -c "'
        "for i in range(1, 50001): "
        "print(f'L{i:05d} ' + ('NEEDLE_25000=MEL_50K_OK' if i == 25000 else 'pad-12345'))"
        '"'
    )
    out = bash_tool(command=cmd)
    assert "recall_output('" in out
    assert "MEL_50K_OK" not in out  # truly cut from the middle

    start = out.index("recall_output('") + len("recall_output('")
    ref_id = out[start : out.index("'", start)]

    # Recall works from disk even after clearing the small cache
    store.clear()
    recalled = store.get_lines(ref_id, start_line=24998, end_line=25005)
    assert recalled is not None
    assert "NEEDLE_25000=MEL_50K_OK" in recalled

    # Every tool type (including small read_file, glob_files, todo_write) is saved + output_ref matches
    step = 0

    def model_fn(_msgs: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal step
        step += 1
        if step == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="read_file",
                        args={"path": "hello.txt"},
                        tool_call_id="c_read",
                    )
                ]
            )
        if step == 2:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="glob_files",
                        args={"pattern": "*.txt"},
                        tool_call_id="c_glob",
                    )
                ]
            )
        if step == 3:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="run_bash",
                        args={"command": "echo small-bash-out"},
                        tool_call_id="c_bash_small",
                    )
                ]
            )
        if step == 4:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="todo_write",
                        args={"items": [{"text": "Done", "status": "completed"}]},
                        tool_call_id="c_todo",
                    )
                ]
            )
        return ModelResponse(parts=[TextPart(content="All tools checked")])

    run_dir = session_outputs_dir("tui", "sess-all-tools", base_dir=base)
    run_store = OutputStore(session_dir=run_dir, base_dir=base)
    agent = _make_agent(tmp_path, model_fn, output_store=run_store)
    runner = HarnessRunner(agent)
    events = _collect_turn(runner, "Inspect workspace")

    finished = [e for e in events if isinstance(e, ToolCallFinished)]
    assert len(finished) == 4
    for ev in finished:
        assert ev.output_ref is not None
        fpath = resolve_output_file(ev.output_ref["path"], base_dir=base)
        assert fpath is not None and fpath.is_file()
        raw = fpath.read_bytes()
        assert ev.output_ref["size_bytes"] == len(raw)
        assert ev.output_ref["sha256"] == hashlib.sha256(raw).hexdigest()

    # In-memory (--no-trace) mode writes nothing to disk and emits output_ref=None
    step = 0
    mem_agent = _make_agent(tmp_path, model_fn, output_store=OutputStore())
    mem_runner = HarnessRunner(mem_agent)
    mem_events = _collect_turn(mem_runner, "Inspect without disk")
    mem_finished = [e for e in mem_events if isinstance(e, ToolCallFinished)]
    assert len(mem_finished) == 4
    assert all(e.output_ref is None for e in mem_finished)


# ---------------------------------------------------------------------------
# 3. Subagent isolation + Prompt cache prefix stability
# ---------------------------------------------------------------------------


def test_subagent_outputs_isolated_and_prompt_cache_stable(tmp_path: Path) -> None:
    (tmp_path / "secret_note.txt").write_text("PARENT_ONLY_DATA\n", encoding="utf-8")
    (tmp_path / "sub_note.txt").write_text("SUBAGENT_ONLY_DATA\n", encoding="utf-8")
    base = tmp_path / "outputs"
    parent_dir = session_outputs_dir("tui", "sess-parent", base_dir=base)
    parent_store = OutputStore(session_dir=parent_dir, base_dir=base)
    parent_store.put("parent_call_1", "PARENT_ONLY_DATA")

    # Spawn a real subagent through build_agent_from_spec's delegate_task
    sub_results: list[str] = []
    sub_step = 0

    def sub_model_fn(msgs: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal sub_step
        sub_step += 1
        if sub_step == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="read_file",
                        args={"path": "sub_note.txt"},
                        tool_call_id="sub_read_1",
                    )
                ]
            )
        if sub_step == 2:
            # Try recalling parent's output -> MUST fail (isolated!)
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="recall_output",
                        args={"call_id": "parent_call_1"},
                        tool_call_id="sub_recall_parent",
                    )
                ]
            )
        if sub_step == 3:
            # Capture the parent recall error, then recall own output -> MUST succeed!
            for m in reversed(msgs):
                for p in getattr(m, "parts", []):
                    if (
                        isinstance(p, ToolReturnPart)
                        and p.tool_call_id == "sub_recall_parent"
                    ):
                        sub_results.append(str(p.content))
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="recall_output",
                        args={"call_id": "sub_read_1"},
                        tool_call_id="sub_recall_own",
                    )
                ]
            )
        for m in reversed(msgs):
            for p in getattr(m, "parts", []):
                if isinstance(p, ToolReturnPart) and p.tool_call_id == "sub_recall_own":
                    sub_results.append(str(p.content))
        return ModelResponse(parts=[TextPart(content="sub-finished")])

    from maverick_harness.agents import delegate as delegate_mod

    orig_init = delegate_mod.CodingAgent.__init__

    def _patched_init(self: CodingAgent, *args: Any, **kwargs: Any) -> None:
        orig_init(self, *args, **kwargs)
        if kwargs.get("include_todo") is False:
            self._agent.model = FunctionModel(sub_model_fn)

    parent_step = 0

    def parent_fn(_msgs: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal parent_step
        parent_step += 1
        if parent_step == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="delegate_task",
                        args={"agent_name": "explore", "task": "Read sub_note.txt"},
                        tool_call_id="del_1",
                    )
                ]
            )
        return ModelResponse(parts=[TextPart(content="Parent done")])

    parent_agent = _make_agent(tmp_path, parent_fn, output_store=parent_store)
    delegate_mod.CodingAgent.__init__ = _patched_init  # type: ignore[method-assign]
    try:
        _collect_turn(HarnessRunner(parent_agent), "Delegate work")
    finally:
        delegate_mod.CodingAgent.__init__ = orig_init  # type: ignore[method-assign]

    assert len(sub_results) == 2
    assert "no longer available" in sub_results[0]
    assert "SUBAGENT_ONLY_DATA" in sub_results[1]
    # Subagent outputs landed under <parent_dir>/sub/<run-id>/
    sub_files = list((parent_dir / "sub").rglob("*.txt"))
    assert len(sub_files) >= 1

    # Prompt cache stability: identical prefix sent to model with disk store vs in-memory
    seen_disk: list[list[tuple[str, Any]]] = []
    seen_mem: list[list[tuple[str, Any]]] = []

    def _signature(msgs: list[ModelMessage]) -> list[tuple[str, Any]]:
        sig: list[tuple[str, Any]] = []
        for m in msgs:
            for p in getattr(m, "parts", []):
                sig.append(
                    (
                        type(p).__name__,
                        getattr(p, "content", getattr(p, "args", "")),
                    )
                )
        return sig

    def _run_two_turns(store: OutputStore, sink: list[list[tuple[str, Any]]]) -> None:
        c = 0

        def fn(msgs: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
            nonlocal c
            c += 1
            if c == 1:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="read_file",
                            args={"path": "sub_note.txt"},
                            tool_call_id="stable_1",
                        )
                    ]
                )
            if c == 2:
                return ModelResponse(parts=[TextPart(content="T1 done")])
            sink.append(_signature(list(msgs)))
            return ModelResponse(parts=[TextPart(content="T2 done")])

        ag = _make_agent(tmp_path, fn, output_store=store)
        r = HarnessRunner(ag)
        _collect_turn(r, "Turn 1")
        _collect_turn(r, "Turn 2")

    _run_two_turns(
        OutputStore(
            session_dir=session_outputs_dir("tui", "cache-a", base_dir=base),
            base_dir=base,
        ),
        seen_disk,
    )
    _run_two_turns(OutputStore(), seen_mem)
    assert len(seen_disk) == 1 and len(seen_mem) == 1
    assert seen_disk[0] == seen_mem[0]


# ---------------------------------------------------------------------------
# 4. Recall after resume (TUI, Web UI, Zed), checkpoint revert, API security, session delete
# ---------------------------------------------------------------------------


def test_recall_survives_tui_resume_web_hydration_revert_zed_and_api_security(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "repo"
    ws.mkdir()
    # Initialize a tiny git repo so Web UI checkpoints & revert work!
    subprocess.run(["git", "init", "-q"], cwd=ws, check=True)
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=ws, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=ws, check=True)
    (ws / "data.txt").write_text("ALPHA_LINE\nBETA_SECRET_LINE\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=ws, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=ws, check=True)

    outputs_root = tmp_path / "outputs"

    # --- A. TUI resume recall ---
    tui_mgr = TuiSessionManager(db_path=tmp_path / "tui.db")
    tui_sid = tui_mgr.generate_session_id()
    tui_store = OutputStore(
        session_dir=session_outputs_dir("tui", tui_sid, base_dir=outputs_root),
        base_dir=outputs_root,
    )
    t_step = 0

    def tui_fn(_msgs: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal t_step
        t_step += 1
        if t_step == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="read_file",
                        args={"path": "data.txt"},
                        tool_call_id="tui_c1",
                    )
                ]
            )
        return ModelResponse(parts=[TextPart(content="Read done")])

    tui_agent = _make_agent(ws, tui_fn, output_store=tui_store)
    _collect_turn(HarnessRunner(tui_agent), "Read data.txt")
    tui_mgr.save_session(
        StoredSession(
            session_id=tui_sid,
            title="Read data",
            agent_name="build",
            model_spec="openai:gpt-4o-mini",
            sandbox_type="local",
            workspace_root=str(ws),
            permission_mode="supervised",
            turns=1,
            conversation_json=serialize_messages(tui_agent.message_history),
        )
    )
    tui_agent.close()  # Must NOT delete disk outputs!

    loaded = tui_mgr.get_session(tui_sid)
    assert loaded is not None
    resumed_store = OutputStore(
        session_dir=session_outputs_dir("tui", tui_sid, base_dir=outputs_root),
        base_dir=outputs_root,
    )
    assert "BETA_SECRET_LINE" in (resumed_store.get_lines("tui_c1", 1, 10) or "")
    assert len(load_session_history(loaded)) > 0
    tui_mgr.close()

    # --- B. Web UI hydration, checkpoint revert, /api/outputs security, and session delete ---
    w_step = 0

    def web_fn(msgs: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal w_step
        w_step += 1
        if w_step == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="read_file",
                        args={"path": "data.txt"},
                        tool_call_id="web_c1",
                    )
                ]
            )
        if w_step == 2:
            return ModelResponse(parts=[TextPart(content="Turn 1 done")])
        if w_step == 3:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="write_file",
                        args={"path": "extra.txt", "content": "temp\n"},
                        tool_call_id="web_c2",
                    )
                ]
            )
        if w_step == 4:
            return ModelResponse(parts=[TextPart(content="Turn 2 done")])
        if w_step == 5:
            # Recall web_c1 after hydration + revert!
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="recall_output",
                        args={"call_id": "web_c1", "start_line": 1, "end_line": 10},
                        tool_call_id="web_recall_1",
                    )
                ]
            )
        recalled_txt = ""
        for m in reversed(msgs):
            for p in getattr(m, "parts", []):
                if isinstance(p, ToolReturnPart) and p.tool_call_id == "web_recall_1":
                    recalled_txt = str(p.content)
        return ModelResponse(parts=[TextPart(content=f"RECALLED:{recalled_txt}")])

    def web_builder(agent_name: str, **kwargs: Any) -> CodingAgent:
        return _make_agent(
            kwargs.get("workspace_root") or ws,
            web_fn,
            agent_name=agent_name,
        )

    db_path = tmp_path / "web_sessions.db"
    headers = {"Authorization": "Bearer tok-m7"}

    store1 = SessionStore(db_path)
    app1 = create_app(
        traces_dir=tmp_path / "traces",
        outputs_dir=outputs_root,
        agent_builder=web_builder,
        api_token="tok-m7",
        default_workspace_root=ws,
        session_store=store1,
        mcp_enabled=False,
        trace_sessions=True,
    )
    with TestClient(app1, base_url="http://127.0.0.1:8420") as c1:
        sid = c1.post(
            "/api/sessions",
            json={"agent_name": "build", "auto_approve": False},
            headers=headers,
        ).json()["session_id"]

        t1 = c1.post(
            f"/api/sessions/{sid}/turns",
            json={"prompt": "Read data.txt"},
            headers=headers,
        )
        assert t1.status_code == 200
        assert "output_ref" in t1.text

        t2 = c1.post(
            f"/api/sessions/{sid}/turns",
            json={"prompt": "Write extra.txt"},
            headers=headers,
        )
        assert t2.status_code == 200

        # /api/outputs serves saved file & refuses escapes + symlinks
        valid_rel = f"web/{sid}/web_c1.txt"
        r_ok = c1.get(f"/api/outputs/{valid_rel}", headers=headers)
        assert r_ok.status_code == 200
        body = r_ok.json()
        assert "BETA_SECRET_LINE" in body["content"]
        assert body["path"] == valid_rel

        # Escape attempts return 404 (use %2e%2e so httpx doesn't normalize path before server)
        for escape in (
            "%2e%2e/tui.db",
            "%2e%2e/%2e%2e/etc/passwd",
            f"web/{sid}/%2e%2e/%2e%2e/tui.db",
            "web/nonexistent/foo.txt",
        ):
            r_esc = c1.get(f"/api/outputs/{escape}", headers=headers)
            assert r_esc.status_code == 404

        # Symlink pointing outside outputs_root is refused (404)
        outside_secret = tmp_path / "outside.txt"
        outside_secret.write_text("DO_NOT_SERVE\n", encoding="utf-8")
        sym_path = outputs_root / "web" / sid / "evil_link.txt"
        sym_path.symlink_to(outside_secret)
        assert (
            c1.get(f"/api/outputs/web/{sid}/evil_link.txt", headers=headers).status_code
            == 404
        )
    store1.close()

    # Reopen in a fresh app instance (hydration), revert to turn 1, then recall web_c1!
    store2 = SessionStore(db_path)
    app2 = create_app(
        traces_dir=tmp_path / "traces",
        outputs_dir=outputs_root,
        agent_builder=web_builder,
        api_token="tok-m7",
        default_workspace_root=ws,
        session_store=store2,
        mcp_enabled=False,
        trace_sessions=True,
    )
    with TestClient(app2, base_url="http://127.0.0.1:8420") as c2:
        r_rev = c2.post(
            f"/api/sessions/{sid}/revert/1",
            json={"force": True},
            headers=headers,
        )
        assert r_rev.status_code == 200

        t3 = c2.post(
            f"/api/sessions/{sid}/turns",
            json={"prompt": "Recall web_c1"},
            headers=headers,
        )
        assert t3.status_code == 200
        assert "BETA_SECRET_LINE" in t3.text

        # Deleting the Web session removes its outputs folder
        sess_out_dir = session_outputs_dir("web", sid, base_dir=outputs_root)
        assert sess_out_dir.is_dir()
        r_del = c2.delete(f"/api/sessions/{sid}", headers=headers)
        assert r_del.status_code == 200
        assert not sess_out_dir.exists()
    store2.close()

    # --- C. Zed ACP resume recall ---
    z_step = 0

    def zed_fn(_msgs: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal z_step
        z_step += 1
        if z_step == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="read_file",
                        args={"path": "data.txt"},
                        tool_call_id="zed_c1",
                    )
                ]
            )
        return ModelResponse(parts=[TextPart(content="Zed ok")])

    def zed_builder(agent_name: str, **kwargs: Any) -> CodingAgent:
        return _make_agent(
            kwargs.get("workspace_root") or ws,
            zed_fn,
            agent_name=agent_name,
        )

    acp_db = tmp_path / "acp.db"

    async def _run_zed() -> None:
        from acp import schema as s

        class _NoopConn:
            async def session_update(self, session_id: str, update: Any) -> None:
                del session_id, update

        a1 = MelAcpAgent(
            default_model="openai:gpt-4o-mini",
            agent_builder=zed_builder,
            acp_db_path=acp_db,
            outputs_dir=outputs_root,
            traces_dir=tmp_path / "traces",
            mcp_enabled=False,
            trace_sessions=True,
        )
        a1.on_connect(_NoopConn())  # type: ignore[arg-type]
        created = await a1.new_session(cwd=str(ws), mcp_servers=[])
        zsid = created.session_id
        await a1.prompt(
            prompt=[s.TextContentBlock(type="text", text="Read")], session_id=zsid
        )
        await a1.close_all()

        # Reopen in fresh ACP agent and verify disk output recall works
        a2 = MelAcpAgent(
            default_model="openai:gpt-4o-mini",
            agent_builder=zed_builder,
            acp_db_path=acp_db,
            outputs_dir=outputs_root,
            traces_dir=tmp_path / "traces",
            mcp_enabled=False,
            trace_sessions=True,
        )
        a2.on_connect(_NoopConn())  # type: ignore[arg-type]
        await a2.load_session(cwd=str(ws), session_id=zsid, mcp_servers=[])
        recalled_z = a2._sessions[zsid].runner.agent.output_store.get_lines(
            "zed_c1", 1, 10
        )
        assert recalled_z is not None and "BETA_SECRET_LINE" in recalled_z
        await a2.close_all()

    asyncio.run(_run_zed())


# ---------------------------------------------------------------------------
# 5. CLI `mel outputs show|prune` + Evals fixture & metrics
# ---------------------------------------------------------------------------


def test_cli_outputs_show_and_prune(tmp_path: Path) -> None:
    out_root = tmp_path / "outputs"
    s1 = OutputStore(
        session_dir=session_outputs_dir("tui", "sess-a", base_dir=out_root),
        base_dir=out_root,
    )
    s1.put("c1", "hello world\n" * 10)

    runner = CliRunner()
    res_show = runner.invoke(
        cli_main, ["outputs", "show", "--outputs-dir", str(out_root)]
    )
    assert res_show.exit_code == 0
    assert "sess-a" in res_show.output
    assert "tui" in res_show.output

    res_dry = runner.invoke(
        cli_main,
        ["outputs", "prune", "--all", "--dry-run", "--outputs-dir", str(out_root)],
    )
    assert res_dry.exit_code == 0
    assert "[dry-run]" in res_dry.output
    assert (out_root / "tui" / "sess-a").is_dir()

    res_prune = runner.invoke(
        cli_main,
        ["outputs", "prune", "--all", "--outputs-dir", str(out_root)],
    )
    assert res_prune.exit_code == 0
    assert "Removed 1 session folder(s)" in res_prune.output
    assert not (out_root / "tui" / "sess-a").exists()
    # Clean helper check on non-existent dir
    assert delete_session_outputs(out_root / "tui" / "sess-a", base_dir=out_root) == 0


def test_eval_output_fixture_metrics_and_no_trace_behavior(tmp_path: Path) -> None:
    fixture_path = Path(__file__).parent / "fixtures" / "output_evals.json"
    cases = load_eval_suite(fixture_path)
    assert len(cases) == 1
    case = cases[0]
    assert case.reference is not None
    by_id = {c.id: c for c in cases}

    def _factory(
        task: SwarmTask,
        *,
        policy: PermissionPolicy | None = None,
        approver: Any = None,
        mcp_session: Any = None,
        workspace_root: Path | None = None,
    ) -> CodingAgent:
        c = by_id[task.id]
        assert c.reference is not None
        ag = build_agent_from_spec(
            task.agent_name,
            model_spec="openai:gpt-4o-mini",
            max_steps_override=task.max_steps,
            policy=policy,
            approver=approver,
            workspace_root=workspace_root,
            autonomous=True,
            mcp_session=mcp_session,
        )
        ag._agent.model = make_reference_model(c.reference)
        return ag

    out_root = tmp_path / "eval_outputs"
    traces_dir = tmp_path / "eval_traces"
    runner = EvalRunner(
        suite_name="output_evals",
        default_model="openai:gpt-4o-mini",
        workspace=Path.cwd(),
        traces_dir=traces_dir,
        outputs_dir=out_root,
        agent_factory=_factory,
        mcp_enabled=False,
        isolation="copy",
    )
    report = asyncio.run(runner.run(cases))
    assert report.passed_count == 1
    assert report.regression_broken is False
    assert report.total_recall_calls == 1
    assert report.total_recall_misses == 0
    assert report.total_outputs_bytes > 50_000

    res = report.results[0]
    assert res.passed is True
    assert res.recall_calls == 1
    assert res.recall_misses == 0
    assert res.outputs_bytes > 50_000
    assert res.trace_path is not None

    # TraceAnalysis also counts recall_calls, recall_misses, and outputs_bytes
    analysis = analyze_trace(load_trace(Path(res.trace_path)))
    assert analysis.recall_calls == 1
    assert analysis.recall_misses == 0
    assert analysis.outputs_bytes > 50_000

    # Verify recall_misses counter on a synthetic missed recall trace
    miss_trace = tmp_path / "miss.jsonl"
    tl = TraceLogger(miss_trace)
    tl.log_event(
        ToolCallFinished(
            tool_name="recall_output",
            output_preview="Output for gone_1 is no longer available (it may have been pruned or deleted).",
            tool_call_id="r_miss",
        )
    )
    assert analyze_trace(load_trace(miss_trace)).recall_misses == 1

    # With traces_dir=None (--no-trace), eval writes NO output files to disk
    no_trace_out = tmp_path / "no_trace_outputs"
    runner_nt = EvalRunner(
        suite_name="output_evals",
        default_model="openai:gpt-4o-mini",
        workspace=Path.cwd(),
        traces_dir=None,
        outputs_dir=no_trace_out,
        agent_factory=_factory,
        mcp_enabled=False,
        isolation="copy",
    )
    rep_nt = asyncio.run(runner_nt.run(cases))
    assert rep_nt.passed_count == 1
    assert rep_nt.total_outputs_bytes == 0
    assert not no_trace_out.exists()


def test_f48_reused_call_id_overwrites_across_turns_and_preserves_uncut(
    tmp_path: Path,
) -> None:
    """F48: reusing a call_id across turns replaces the old output; uncut run_bash & compaction stay intact."""
    base = tmp_path / "outputs"
    sess_dir = session_outputs_dir("tui", "sess-f48", base_dir=base)
    store = OutputStore(session_dir=sess_dir, base_dir=base)

    ref1 = store.put("dup_1", "OLD_OUTPUT_VALUE")
    assert ref1 is not None
    assert store.read_text("dup_1") == "OLD_OUTPUT_VALUE"

    # overwrite=False (compaction) preserves existing full text
    ref_keep = store.put("dup_1", "SHORTENED_COPY", overwrite=False)
    assert ref_keep == ref1
    assert store.read_text("dup_1") == "OLD_OUTPUT_VALUE"

    # Default put() overwrites when a call_id is reused
    ref2 = store.put("dup_1", "NEW_OUTPUT_VALUE_LONGER")
    assert ref2 is not None
    assert ref2.sha256 != ref1.sha256
    assert ref2.size_bytes == len(b"NEW_OUTPUT_VALUE_LONGER")
    assert store.total_bytes == ref2.size_bytes
    assert store.read_text("dup_1") == "NEW_OUTPUT_VALUE_LONGER"
    assert "NEW_OUTPUT_VALUE_LONGER" in (store.get_lines("dup_1", 1, 5) or "")

    # Fresh reloaded store also reads the newer output
    reloaded = OutputStore(session_dir=sess_dir, base_dir=base)
    assert reloaded.read_text("dup_1") == "NEW_OUTPUT_VALUE_LONGER"

    # End-to-end 2-turn HarnessRunner:
    # Turn 1: long run_bash with call_id="shared_call" -> uncut middle saved on disk
    # Turn 2: read_file reuses call_id="shared_call" -> recall returns Turn 2's file content
    ws = tmp_path / "ws_f48"
    ws.mkdir()
    (ws / "note.txt").write_text("FRESH_TURN2_FILE_CONTENT\n", encoding="utf-8")

    turn2_store_dir = session_outputs_dir("tui", "sess-f48-runner", base_dir=base)
    runner_store = OutputStore(session_dir=turn2_store_dir, base_dir=base)

    import sys

    long_cmd = (
        f'{sys.executable} -c "'
        "for i in range(1, 2001): "
        "print(f'line-{i:04d} ' + ('TURN1_MIDDLE_NEEDLE' if i == 1000 else 'x'*30))"
        '"'
    )
    phase = {"turn": 1, "step": 0}

    def _model(_msgs: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        phase["step"] += 1
        if phase["turn"] == 1:
            if phase["step"] == 1:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="run_bash",
                            args={"command": long_cmd},
                            tool_call_id="shared_call",
                        )
                    ]
                )
            return ModelResponse(parts=[TextPart(content="turn1 done")])
        if phase["step"] == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="read_file",
                        args={"path": "note.txt"},
                        tool_call_id="shared_call",
                    )
                ]
            )
        return ModelResponse(parts=[TextPart(content="turn2 done")])

    agent = _make_agent(ws, _model, output_store=runner_store)
    runner = HarnessRunner(agent)

    async def _run_turn(prompt: str) -> None:
        async for _ in runner.run_turn(prompt):
            pass

    asyncio.run(_run_turn("run long command"))
    # Turn 1 kept the full uncut bash output (runner did not overwrite with the cut result)
    t1_recalled = runner_store.get_lines("shared_call", 998, 1005) or ""
    assert "TURN1_MIDDLE_NEEDLE" in t1_recalled

    phase["turn"] = 2
    phase["step"] = 0
    asyncio.run(_run_turn("read note with reused call id"))
    t2_recalled = runner_store.get_lines("shared_call", 1, 10) or ""
    assert "FRESH_TURN2_FILE_CONTENT" in t2_recalled
    assert "TURN1_MIDDLE_NEEDLE" not in t2_recalled


def test_f49_resolve_output_file_no_tree_scan_and_api_422_line_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F49: resolve_output_file does not rglob the whole tree, and /api/outputs rejects invalid line bounds with 422."""
    import maverick_harness.context.output_store as output_store_mod

    base = tmp_path / "outputs"
    target_dir = session_outputs_dir("web", "sess-target", base_dir=base)
    sibling_dir = session_outputs_dir("web", "sess-sibling", base_dir=base)
    store = OutputStore(session_dir=target_dir, base_dir=base)
    ref = store.put("c1", "line1\nline2\nline3\nline4\n")
    assert ref is not None

    sub_store = store.make_subagent_store("run-abc")
    sub_ref = sub_store.put("sc1", "sub_line1\nsub_line2\n")
    assert sub_ref is not None

    sib_store = OutputStore(session_dir=sibling_dir, base_dir=base)
    sib_store.put("other_1", "sibling payload")

    # Guard: neither build_output_file_index nor Path.rglob may be invoked by resolve_output_file
    def _forbid_full_scan(*_a: Any, **_kw: Any) -> Any:
        raise AssertionError("resolve_output_file must not scan the whole outputs tree")

    monkeypatch.setattr(output_store_mod, "build_output_file_index", _forbid_full_scan)
    monkeypatch.setattr(Path, "rglob", _forbid_full_scan)

    resolved_main = resolve_output_file(ref.path, base_dir=base)
    assert resolved_main is not None
    assert resolved_main.read_text(encoding="utf-8") == "line1\nline2\nline3\nline4\n"

    resolved_sub = resolve_output_file(sub_ref.path, base_dir=base)
    assert resolved_sub is not None
    assert resolved_sub.read_text(encoding="utf-8") == "sub_line1\nsub_line2\n"

    # Rejects traversal, bad surface, wrong depth, non-.txt, and symlinks
    assert resolve_output_file("unknown/sess-target/c1.txt", base_dir=base) is None
    assert resolve_output_file("web/sess-target/sub/c1.txt", base_dir=base) is None
    assert resolve_output_file("web/../web/sess-target/c1.txt", base_dir=base) is None
    assert resolve_output_file("web/sess-target/c1.json", base_dir=base) is None

    outside = tmp_path / "secret.txt"
    outside.write_text("TOP_SECRET", encoding="utf-8")
    link = target_dir / "escape.txt"
    link.symlink_to(outside)
    assert resolve_output_file("web/sess-target/escape.txt", base_dir=base) is None

    # API 422 validation for start_line / end_line
    app = create_app(
        api_token="tok-f49",
        default_workspace_root=tmp_path,
        outputs_dir=base,
        session_store=SessionStore(tmp_path / "web_f49.db"),
    )
    client = TestClient(app, base_url="http://127.0.0.1:8420")
    headers = {"Authorization": "Bearer tok-f49"}

    for query in (
        "start_line=0",
        "start_line=-2",
        "end_line=0",
        "end_line=-1",
        "start_line=4&end_line=2",
    ):
        resp = client.get(f"/api/outputs/{ref.path}?{query}", headers=headers)
        assert resp.status_code == 422, (
            f"Expected 422 for {query}, got {resp.status_code}"
        )

    # Valid line range returns exact slice
    ok_resp = client.get(
        f"/api/outputs/{ref.path}?start_line=2&end_line=3", headers=headers
    )
    assert ok_resp.status_code == 200
    assert ok_resp.json()["content"] == "line2\nline3"


def test_f50_truncated_flag_survives_reload_and_api_read(tmp_path: Path) -> None:
    """F50: truncated=True on outputs cut by the per-output cap survives OutputStore reload and API read."""
    base = tmp_path / "outputs"
    sess_dir = session_outputs_dir("web", "sess-f50", base_dir=base)
    store1 = OutputStore(session_dir=sess_dir, base_dir=base, max_output_bytes=1000)

    huge = "HEAD_F50\n" + ("Z" * 4000) + "\nTAIL_F50"
    ref_huge = store1.put("huge_f50", huge)
    ref_small = store1.put("small_f50", "short output")
    assert ref_huge is not None and ref_huge.truncated is True
    assert ref_small is not None and ref_small.truncated is False

    # Reload with a brand-new OutputStore (empty in-memory cache and refs)
    store2 = OutputStore(session_dir=sess_dir, base_dir=base, max_output_bytes=1000)
    reloaded_huge = store2.get_ref("huge_f50")
    reloaded_small = store2.get_ref("small_f50")
    assert reloaded_huge is not None
    assert reloaded_huge.truncated is True
    assert reloaded_huge.to_dict().get("truncated") is True
    assert reloaded_small is not None
    assert reloaded_small.truncated is False
    assert "truncated" not in reloaded_small.to_dict()

    # Web API also reports truncated=True for the cap-truncated file and False for the normal file
    app = create_app(
        api_token="tok-f50",
        default_workspace_root=tmp_path,
        outputs_dir=base,
        session_store=SessionStore(tmp_path / "web_f50.db"),
    )
    client = TestClient(app, base_url="http://127.0.0.1:8420")
    headers = {"Authorization": "Bearer tok-f50"}

    r_huge = client.get(f"/api/outputs/{reloaded_huge.path}", headers=headers)
    assert r_huge.status_code == 200
    assert r_huge.json()["truncated"] is True

    r_small = client.get(f"/api/outputs/{reloaded_small.path}", headers=headers)
    assert r_small.status_code == 200
    assert r_small.json()["truncated"] is False
