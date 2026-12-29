"""Tests for M40 PR 2: F108–F110, edit diagnostics, approval screens/CLI, and LSP evals."""

from __future__ import annotations

import asyncio
import os
import shutil
import sys
import textwrap
import time
from pathlib import Path
from typing import Any

import pytest
from click.testing import CliRunner
from fastapi.testclient import TestClient
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from rich.console import Console

from maverick_harness.agent.loop import CodingAgent
from maverick_harness.cli import _resolve_project_lsp_approval_for_cli
from maverick_harness.cli import main as cli_main
from maverick_harness.evals.runner import (
    EvalRunner,
    load_eval_suite,
    make_reference_model,
)
from maverick_harness.harness.swarm import SwarmTask
from maverick_harness.lsp.config import LspConfig
from maverick_harness.lsp.edit_diagnostics import diff_new_edit_errors
from maverick_harness.lsp.manager import (
    LspManager,
    get_shared_lsp_manager,
    shutdown_all_lsp_managers,
)
from maverick_harness.lsp.protocol import LspDiagnostic
from maverick_harness.lsp.trust import (
    approval_state_for_workspace,
    build_project_lsp_approval_info,
    record_lsp_approval,
)
from maverick_harness.server.app import create_app
from maverick_harness.tools.files import make_file_tools
from maverick_harness.tools.lsp import make_lsp_tool
from maverick_harness.tools.registry import get_tools

_REPO_ROOT = Path(__file__).resolve().parent.parent
_VENV_PYRIGHT = _REPO_ROOT / ".venv" / "bin" / "pyright-langserver"


def _make_executable(path: Path, body: str = "#!/bin/sh\nexit 0\n") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")
    path.chmod(0o755)
    return path


_SILENT_SERVER_SCRIPT = textwrap.dedent(
    """
    import os
    import time

    state = os.environ.get("SILENT_COUNT_FILE", "")
    if state:
        try:
            n = int(open(state, encoding="utf-8").read().strip())
        except Exception:
            n = 0
        with open(state, "w", encoding="utf-8") as fh:
            fh.write(str(n + 1))
    # Never answer `initialize`
    time.sleep(30)
    """
).strip()

_SLOW_DIAG_SERVER_SCRIPT = textwrap.dedent(
    """
    import json
    import sys
    import time

    def read_msg():
        headers = {}
        while True:
            line = sys.stdin.buffer.readline()
            if not line:
                return None
            if line in (b"\\r\\n", b"\\n"):
                break
            if b":" in line:
                k, v = line.decode("ascii", errors="replace").split(":", 1)
                headers[k.strip().lower()] = v.strip()
        length = int(headers.get("content-length", "0"))
        if length <= 0:
            return None
        body = sys.stdin.buffer.read(length)
        return json.loads(body.decode("utf-8"))

    def send_msg(payload):
        raw = json.dumps(payload).encode("utf-8")
        sys.stdout.buffer.write(f"Content-Length: {len(raw)}\\r\\n\\r\\n".encode("ascii") + raw)
        sys.stdout.buffer.flush()

    while True:
        msg = read_msg()
        if msg is None:
            break
        method = msg.get("method", "")
        req_id = msg.get("id")
        if method == "initialize":
            send_msg({"jsonrpc": "2.0", "id": req_id, "result": {"capabilities": {"textDocumentSync": 1}}})
        elif method == "textDocument/diagnostic":
            time.sleep(10.0)
        elif method == "shutdown":
            send_msg({"jsonrpc": "2.0", "id": req_id, "result": None})
        elif method == "exit":
            break
        elif req_id is not None:
            send_msg({"jsonrpc": "2.0", "id": req_id, "result": None})
    """
).strip()


# ---------------------------------------------------------------------------
# Phase 1: F108, F109, F110, and approval-ready lsp tool
# ---------------------------------------------------------------------------


def test_f108_silent_startup_server_retries_once_then_returns_immediately(
    tmp_path: Path,
) -> None:
    async def _run() -> None:
        silent_script = tmp_path / "silent_lsp.py"
        silent_script.write_text(_SILENT_SERVER_SCRIPT, encoding="utf-8")
        count_file = tmp_path / "spawns.txt"
        ws = tmp_path / "ws"
        ws.mkdir()
        (ws / "a.py").write_text("x = 1\n", encoding="utf-8")

        cfg = LspConfig(
            startup_timeout_seconds=0.25,
            request_timeout_seconds=2.0,
            custom_commands={"python": (sys.executable, str(silent_script))},
        )
        env = dict(os.environ, SILENT_COUNT_FILE=str(count_file))
        mgr = LspManager(ws, config=cfg, max_restarts=1, env=env)
        lsp = make_lsp_tool(mgr, workspace_root=ws)
        try:
            out1 = await lsp("definition", "a.py", line=1, symbol="x")
            assert "disabled" in out1.lower() or "crashed" in out1.lower()
            assert "grep_search" in out1
            assert mgr.is_disabled_after_crash("python")
            spawns_after_1 = int(count_file.read_text(encoding="utf-8").strip())
            assert spawns_after_1 == 2  # initial try + 1 retry

            # Second and third lookups must return immediately (< 0.1s) with no new spawns
            _out2 = await lsp("definition", "a.py", line=1, symbol="x")
            t0 = time.monotonic()
            out3 = await lsp("definition", "a.py", line=1, symbol="x")
            dt3 = time.monotonic() - t0
            assert dt3 < 0.1, f"Third lookup took {dt3:.2f}s (expected instant)"
            assert "disabled" in out3.lower()
            assert int(count_file.read_text(encoding="utf-8").strip()) == spawns_after_1
        finally:
            await mgr.shutdown()

    asyncio.run(_run())


def test_f109_last_session_close_stops_server_and_resets_crash_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def _run() -> None:
        from tests.test_m40_lsp_client_and_tool import _write_fake_lsp

        fake_script = _write_fake_lsp(tmp_path)
        ws = tmp_path / "shared_f109"
        ws.mkdir()
        (ws / "a.py").write_text("def foo():\n    return 1\n", encoding="utf-8")

        monkeypatch.setattr(
            "maverick_harness.agent.loop.create_model",
            lambda *_a, **_kw: FunctionModel(
                lambda _m, _i: ModelResponse(parts=[TextPart(content="ok")])
            ),
        )

        cfg = LspConfig(custom_commands={"python": (sys.executable, str(fake_script))})
        shared = get_shared_lsp_manager(ws, config=cfg)
        a1 = CodingAgent(
            model_spec="openai:gpt-4o-mini",
            read_only=True,
            workspace_root=ws,
            lsp_manager=shared,
        )
        a2 = CodingAgent(
            model_spec="openai:gpt-4o-mini",
            read_only=True,
            workspace_root=ws,
            lsp_manager=shared,
        )
        assert shared.session_count == 2

        try:
            lsp = make_lsp_tool(shared, workspace_root=ws)
            await lsp("definition", "a.py", line=1, symbol="foo")
            pid = shared.running_pids()["python"]
            assert shared.is_running("python")

            # Simulate a prior crash on this shared session
            shared._servers["python"].crashes = 2
            shared._servers["python"].disabled_after_crash = True

            # Closing ONE of two sessions keeps the server alive!
            await a1.aclose()
            assert shared.session_count == 1
            assert shared.is_running("python")
            assert shared.running_pids()["python"] == pid

            # Closing the LAST session stops the server immediately!
            await a2.aclose()
            assert shared.session_count == 0
            assert not shared.is_running("python")
            if sys.platform != "win32":
                with pytest.raises(ProcessLookupError):
                    os.kill(pid, 0)

            # A brand-new session starts with a fresh manager and clean crash count!
            fresh_mgr = get_shared_lsp_manager(ws, config=cfg)
            assert fresh_mgr is not shared
            assert fresh_mgr.crash_count("python") == 0
            assert not fresh_mgr.is_disabled_after_crash("python")
        finally:
            await shutdown_all_lsp_managers()

    asyncio.run(_run())


@pytest.mark.skipif(
    not _VENV_PYRIGHT.is_file(),
    reason="Dev .venv/bin/pyright-langserver not installed",
)
def test_f110_unapproved_project_python_shows_note_and_disappears_after_approval(
    tmp_path: Path,
) -> None:
    async def _run() -> None:
        ws = tmp_path / "f110_ws"
        ws.mkdir()
        _make_executable(ws / ".venv" / "bin" / "python")
        (ws / "app.py").write_text(
            "import totally_nonexistent_pkg_xyz\n", encoding="utf-8"
        )
        approvals = tmp_path / "approvals.json"

        cfg = LspConfig(custom_commands={"python": (str(_VENV_PYRIGHT), "--stdio")})
        mgr = LspManager(ws, config=cfg, approvals_path=approvals)
        lsp = make_lsp_tool(mgr, workspace_root=ws)
        try:
            before = await lsp("diagnostics", "app.py")
            assert "package missing" in before.lower()
            assert "not approved" in before.lower()

            record_lsp_approval(ws, "approved", approvals_path=approvals)
            after = await lsp("diagnostics", "app.py")
            assert "package missing" not in after.lower()
        finally:
            await mgr.shutdown()

    asyncio.run(_run())


def test_lsp_tool_is_offered_when_project_server_awaits_approval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "proj_only"
    _make_executable(ws / ".venv" / "bin" / "pyright-langserver")
    empty_bin = tmp_path / "empty_bin"
    empty_bin.mkdir()
    monkeypatch.setenv("PATH", str(empty_bin))

    # Even before approval, `lsp` tool MUST be offered so the agent knows it exists.
    tools = get_tools(workspace_root=ws, read_only=True)
    assert "lsp" in [t.__name__ for t in tools]


# ---------------------------------------------------------------------------
# Phase 2: Post-edit new type errors
# ---------------------------------------------------------------------------


def test_diff_new_edit_errors_ignores_moved_errors_and_caps_at_10() -> None:
    old = [
        LspDiagnostic(
            path=Path("a.py"),
            line=5,
            character=0,
            severity="error",
            source="Pyright",
            code="reportAssignmentType",
            message="Type str is not assignable to int",
        ),
        LspDiagnostic(
            path=Path("a.py"),
            line=2,
            character=0,
            severity="warning",
            source="Pyright",
            code="reportUnusedVariable",
            message="unused",
        ),
    ]
    # Old error shifted from line 5 -> line 12, plus 12 brand-new errors + 1 missing import
    after = [
        LspDiagnostic(
            path=Path("a.py"),
            line=12,
            character=0,
            severity="error",
            source="Pyright",
            code="reportAssignmentType",
            message="Type str is not assignable to int",
        ),
        LspDiagnostic(
            path=Path("a.py"),
            line=1,
            character=0,
            severity="error",
            source="Pyright",
            code="reportMissingImports",
            message='Import "foo" could not be resolved',
        ),
        *[
            LspDiagnostic(
                path=Path("a.py"),
                line=20 + i,
                character=0,
                severity="error",
                source="Pyright",
                code="reportArgumentType",
                message=f"Bad argument #{i}",
            )
            for i in range(12)
        ],
    ]

    # Hiding missing packages: moved error ignored, missing import ignored, 12 new capped to 10
    capped, total = diff_new_edit_errors(old, after, hide_missing_packages=True)
    assert total == 12
    assert len(capped) == 10
    assert all(d.code == "reportArgumentType" for d in capped)


@pytest.mark.skipif(
    not _VENV_PYRIGHT.is_file(),
    reason="Dev .venv/bin/pyright-langserver not installed",
)
def test_real_pyright_post_edit_diagnostics_clean_moved_new_and_hidden_missing_pkg(
    tmp_path: Path,
) -> None:
    async def _run() -> None:
        ws = tmp_path / "edit_py"
        ws.mkdir()
        _make_executable(ws / ".venv" / "bin" / "python")
        (ws / "app.py").write_text(
            "def add(a: int, b: int) -> int:\n"
            "    return a + b\n"
            "\n"
            "old_bad: int = 'preexisting'\n"
            "ok = add(1, 2)\n",
            encoding="utf-8",
        )
        approvals = tmp_path / "approvals.json"
        cfg = LspConfig(
            edit_diagnostics_timeout_seconds=3.0,
            custom_commands={"python": (str(_VENV_PYRIGHT), "--stdio")},
        )
        mgr = LspManager(ws, config=cfg, approvals_path=approvals)
        _ro, rw = make_file_tools(workspace_root=ws, lsp_manager=mgr)
        write_tool, edit_tool = rw
        try:
            # Warm up once
            await mgr.diagnostics("python", ws / "app.py")

            # 1. Clean edit that shifts the pre-existing error down by 2 lines -> NO new LSP errors!
            res_clean = await edit_tool(
                "app.py",
                "def add(a: int, b: int) -> int:\n",
                "# header 1\n# header 2\ndef add(a: int, b: int) -> int:\n",
            )
            assert "Successfully edited app.py" in res_clean
            assert "New LSP errors" not in res_clean

            # 2. Edit introducing a new type error -> reports ONLY the new error (not old_bad!)
            res_bad = await edit_tool(
                "app.py",
                "ok = add(1, 2)\n",
                "ok = add('wrong', 2)\n",
            )
            assert "New LSP errors" in res_bad
            assert "wrong" in res_bad or "reportArgumentType" in res_bad
            assert "preexisting" not in res_bad

            # 3. Unapproved project Python hides "package missing" errors after edits!
            res_missing = await write_tool(
                "uses_pkg.py",
                "import some_unapproved_venv_pkg_xyz\nval: int = 1\n",
            )
            assert "Wrote" in res_missing
            assert "New LSP errors" not in res_missing

            # 4. Disabled via diagnostics_on_edit=False adds nothing
            mgr_off = LspManager(
                ws,
                config=LspConfig(
                    diagnostics_on_edit=False,
                    custom_commands={"python": (str(_VENV_PYRIGHT), "--stdio")},
                ),
            )
            _, rw_off = make_file_tools(workspace_root=ws, lsp_manager=mgr_off)
            res_off = await rw_off[0]("broken_off.py", "x: int = 'still_bad'\n")
            assert "New LSP errors" not in res_off
            await mgr_off.shutdown()
        finally:
            await mgr.shutdown()

    asyncio.run(_run())


def test_slow_lsp_server_never_blocks_or_fails_edit(tmp_path: Path) -> None:
    async def _run() -> None:
        slow_script = tmp_path / "slow_lsp.py"
        slow_script.write_text(_SLOW_DIAG_SERVER_SCRIPT, encoding="utf-8")
        ws = tmp_path / "slow_ws"
        ws.mkdir()
        (ws / "a.py").write_text("x = 1\n", encoding="utf-8")

        cfg = LspConfig(
            edit_diagnostics_timeout_seconds=0.35,
            custom_commands={"python": (sys.executable, str(slow_script))},
        )
        mgr = LspManager(ws, config=cfg)
        _, rw = make_file_tools(workspace_root=ws, lsp_manager=mgr)
        edit_tool = rw[1]
        try:
            t0 = time.monotonic()
            out = await edit_tool("a.py", "x = 1", "x = 2")
            elapsed = time.monotonic() - t0
            assert "Successfully edited a.py" in out
            assert (ws / "a.py").read_text(encoding="utf-8").strip() == "x = 2"
            assert elapsed < 1.5, f"Slow LSP held up edit for {elapsed:.2f}s"
        finally:
            await mgr.shutdown()

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# Phase 3: Approval on every screen + CLI commands + mel doctor
# ---------------------------------------------------------------------------


def test_cli_lsp_status_approve_revoke_and_doctor_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "cli_lsp_ws"
    _make_executable(ws / ".venv" / "bin" / "pyright-langserver")
    _make_executable(ws / ".venv" / "bin" / "python")
    approvals = tmp_path / "lsp_approvals.json"

    monkeypatch.setattr(
        "maverick_harness.lsp.trust.default_lsp_approvals_path", lambda: approvals
    )
    monkeypatch.setattr(
        "maverick_harness.cli.default_lsp_approvals_path", lambda: approvals
    )
    monkeypatch.chdir(ws)

    runner = CliRunner()
    # 1. status before approval
    r_status = runner.invoke(cli_main, ["lsp", "status"])
    assert r_status.exit_code == 0, r_status.output
    assert "Project approval:    unknown" in r_status.output
    assert "pyright-langserver" in r_status.output

    # 2. approve --yes
    r_approve = runner.invoke(cli_main, ["lsp", "approve", "--yes"])
    assert r_approve.exit_code == 0, r_approve.output
    assert "Approved project LSP" in r_approve.output
    assert approval_state_for_workspace(ws, approvals_path=approvals) == "approved"

    # 3. status after approval
    r_status2 = runner.invoke(cli_main, ["lsp", "status"])
    assert r_status2.exit_code == 0, r_status2.output
    assert "Project approval:    approved" in r_status2.output

    # 4. doctor shows LSP row cleanly
    monkeypatch.setenv("COLUMNS", "160")
    monkeypatch.setattr("maverick_harness.cli.load_harness_env", lambda: None)
    monkeypatch.setattr("maverick_harness.cli.detect_local_ollama_models", list)
    monkeypatch.setattr("maverick_harness.cli.detect_ollama_running_models", list)
    r_doc = runner.invoke(cli_main, ["doctor", "--no-mcp"])
    norm_doc = " ".join(r_doc.output.replace("│", " ").split())
    assert "LSP" in norm_doc
    assert "pyright-langserver" in norm_doc

    # 5. revoke removes stored approval
    r_revoke = runner.invoke(cli_main, ["lsp", "revoke"])
    assert r_revoke.exit_code == 0, r_revoke.output
    assert "Revoked" in r_revoke.output
    assert approval_state_for_workspace(ws, approvals_path=approvals) == "unknown"


def test_terminal_and_headless_lsp_approval_helper(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    ws = tmp_path / "term_ws"
    _make_executable(ws / ".venv" / "bin" / "pyright-langserver")
    approvals = tmp_path / "lsp_approvals.json"
    monkeypatch.setattr(
        "maverick_harness.lsp.trust.default_lsp_approvals_path", lambda: approvals
    )

    console = Console(record=True)
    # Headless skips without prompting and prints a note
    st_headless = _resolve_project_lsp_approval_for_cli(
        ws, interactive=False, is_docker_sandbox=False, console=console
    )
    assert st_headless == "unknown"
    captured = capsys.readouterr()
    assert "mel lsp approve" in captured.err

    # Interactive approve records approval
    monkeypatch.setattr(console, "input", lambda _prompt="": "a")
    st_approved = _resolve_project_lsp_approval_for_cli(
        ws, interactive=True, is_docker_sandbox=False, console=console
    )
    assert st_approved == "approved"
    assert approval_state_for_workspace(ws, approvals_path=approvals) == "approved"


def test_server_project_lsp_approval_endpoint_and_change_reask(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "srv_lsp_ws"
    srv_bin = _make_executable(ws / ".venv" / "bin" / "pyright-langserver")
    approvals = tmp_path / "lsp_approvals.json"
    monkeypatch.setattr(
        "maverick_harness.lsp.trust.default_lsp_approvals_path", lambda: approvals
    )
    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda *_a, **_kw: FunctionModel(
            lambda _m, _i: ModelResponse(parts=[TextPart(content="ok")])
        ),
    )

    app = create_app(
        api_token="tok-lsp",
        default_model="openai:gpt-4o-mini",
        sessions_db_path=tmp_path / "sessions.db",
    )
    client = TestClient(app, base_url="http://127.0.0.1:8420")
    headers = {"Authorization": "Bearer tok-lsp"}

    health = client.get("/api/health", headers=headers).json()
    assert health["capabilities"]["lsp_approval"] is True

    sess = client.post(
        "/api/sessions",
        headers=headers,
        json={"workspace_root": str(ws), "model_spec": "openai:gpt-4o-mini"},
    ).json()
    sid = sess["session_id"]
    lsp_info = sess["project_lsp_approval"]
    assert lsp_info is not None
    assert lsp_info["needs_approval"] is True
    assert lsp_info["status"] == "unknown"
    fp1 = lsp_info["fingerprint"]

    # Mutate server binary before approval -> 409 conflict with fresh fingerprint!
    srv_bin.write_text("#!/bin/sh\n# modified\nexit 0\n", encoding="utf-8")
    r_conflict = client.post(
        f"/api/sessions/{sid}/lsp/project-approval",
        headers=headers,
        json={"decision": "approve", "fingerprint": fp1},
    )
    assert r_conflict.status_code == 409
    fresh_info = r_conflict.json()["project_lsp_approval"]
    assert fresh_info["fingerprint"] != fp1

    # Approve with fresh fingerprint -> succeeds!
    r_ok = client.post(
        f"/api/sessions/{sid}/lsp/project-approval",
        headers=headers,
        json={"decision": "approve", "fingerprint": fresh_info["fingerprint"]},
    )
    assert r_ok.status_code == 200
    updated_info = r_ok.json()["project_lsp_approval"]
    assert updated_info["status"] == "approved"
    assert updated_info["needs_approval"] is False

    # Mutating binary again flips session back to needs_approval=True (status='changed')
    srv_bin.write_text("#!/bin/sh\n# modified v2\nexit 0\n", encoding="utf-8")
    sess_after = client.get(f"/api/sessions/{sid}", headers=headers).json()
    assert sess_after["project_lsp_approval"]["status"] == "changed"
    assert sess_after["project_lsp_approval"]["needs_approval"] is True

    client.delete(f"/api/sessions/{sid}", headers=headers)


def test_acp_zed_project_lsp_approval_prompts_and_reasks_on_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from acp import schema as acp_schema

    from maverick_harness.acp.server import MelAcpAgent
    from tests.test_acp import _RecordingClient, _wire_acp_pair

    ws = tmp_path / "acp_lsp_ws"
    srv_bin = _make_executable(ws / ".venv" / "bin" / "pyright-langserver")
    approvals = tmp_path / "lsp_approvals.json"
    monkeypatch.setattr(
        "maverick_harness.lsp.trust.default_lsp_approvals_path", lambda: approvals
    )
    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda *_a, **_kw: FunctionModel(
            lambda _m, _i: ModelResponse(parts=[TextPart(content="ok")])
        ),
    )

    class _ApprovingClient(_RecordingClient):
        def __init__(self) -> None:
            super().__init__()
            self.permission_requests: list[dict[str, Any]] = []
            self.next_option_id: str = "approve"

        async def request_permission(
            self,
            options: list[Any],
            session_id: str,
            tool_call: Any,
            **kwargs: Any,
        ) -> acp_schema.RequestPermissionResponse:
            del kwargs
            self.permission_requests.append(
                {
                    "session_id": session_id,
                    "tool_call": tool_call,
                    "options": options,
                }
            )
            return acp_schema.RequestPermissionResponse(
                outcome=acp_schema.AllowedOutcome(
                    outcome="selected",
                    option_id=self.next_option_id,
                )
            )

    async def _run() -> None:
        agent = MelAcpAgent(
            default_model="openai:gpt-4o-mini",
            acp_db_path=tmp_path / "acp.db",
        )
        client = _ApprovingClient()
        # First prompt approves project LSP
        client.next_option_id = "approve"
        client_conn, agent_conn = await _wire_acp_pair(agent, client)
        try:
            await client_conn.initialize(protocol_version=1)
            sess_resp = await client_conn.new_session(cwd=str(ws))
            await client_conn.prompt(
                session_id=sess_resp.session_id,
                prompt=[acp_schema.TextContentBlock(type="text", text="hi")],
            )
            lsp_prompts = [
                r
                for r in client.permission_requests
                if getattr(r["tool_call"], "name", "") == "lsp_project_approval"
            ]
            assert len(lsp_prompts) == 1
            assert (
                approval_state_for_workspace(ws, approvals_path=approvals) == "approved"
            )

            # Second prompt with unchanged server does NOT re-prompt
            await client_conn.prompt(
                session_id=sess_resp.session_id,
                prompt=[acp_schema.TextContentBlock(type="text", text="hi2")],
            )
            lsp_prompts_2 = [
                r
                for r in client.permission_requests
                if getattr(r["tool_call"], "name", "") == "lsp_project_approval"
            ]
            assert len(lsp_prompts_2) == 1

            # Mutating project server causes Zed to ask AGAIN on next prompt!
            srv_bin.write_text("#!/bin/sh\n# changed\nexit 0\n", encoding="utf-8")
            await client_conn.prompt(
                session_id=sess_resp.session_id,
                prompt=[acp_schema.TextContentBlock(type="text", text="hi3")],
            )
            lsp_prompts_3 = [
                r
                for r in client.permission_requests
                if getattr(r["tool_call"], "name", "") == "lsp_project_approval"
            ]
            assert len(lsp_prompts_3) == 2
        finally:
            await client_conn.close()
            await agent_conn.close()
            await agent.close_all()

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# Phase 4: LSP eval suite (offline scripted + real Pyright)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not _VENV_PYRIGHT.is_file(),
    reason="Dev .venv/bin/pyright-langserver not installed",
)
def test_lsp_eval_suite_all_three_cases_pass(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    suite_path = _REPO_ROOT / "tasks" / "lsp_evals.json"
    cases = load_eval_suite(suite_path)
    assert [c.id for c in cases] == [
        "lsp-find-all-callers",
        "lsp-fix-type-error",
        "lsp-no-server-fallback",
        "lsp-disambiguate-method-callers",
        "lsp-multifile-type-error",
        "lsp-aliased-import-callers",
    ]
    cases_by_id = {c.id: c for c in cases}

    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda *_a, **_kw: FunctionModel(
            lambda _m, _i: ModelResponse(parts=[TextPart(content="ok")])
        ),
    )

    def _factory(task: SwarmTask, *, workspace_root: Path | None = None) -> CodingAgent:
        ws = (workspace_root or Path.cwd()).resolve()
        is_ro = task.agent_name != "build"
        # Respect [lsp] enabled = false in workspace config (case 3), otherwise point to dev Pyright.
        from maverick_harness.lsp.config import load_lsp_config

        loaded_cfg = load_lsp_config(ws)
        lsp_cfg = (
            LspConfig(
                enabled=loaded_cfg.enabled,
                custom_commands={"python": (str(_VENV_PYRIGHT), "--stdio")},
            )
            if loaded_cfg.enabled
            else loaded_cfg
        )
        mgr = LspManager(ws, config=lsp_cfg)
        step: dict[str, int] = {"n": 0}

        def _scripted(_msgs: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            n = step["n"]
            step["n"] = n + 1
            if task.id == "lsp-find-all-callers":
                if n == 0 and any(t.name == "lsp" for t in info.function_tools):
                    return ModelResponse(
                        parts=[
                            ToolCallPart(
                                tool_name="lsp",
                                args={
                                    "action": "references",
                                    "path": "src/calc.py",
                                    "line": 1,
                                    "symbol": "compute_discount",
                                },
                                tool_call_id="c1",
                            )
                        ]
                    )
                return ModelResponse(
                    parts=[
                        TextPart(
                            content="Callers: src/checkout.py, src/invoice.py, tests/test_calc.py"
                        )
                    ]
                )
            if task.id == "lsp-fix-type-error":
                if n == 0 and any(t.name == "lsp" for t in info.function_tools):
                    return ModelResponse(
                        parts=[
                            ToolCallPart(
                                tool_name="lsp",
                                args={"action": "diagnostics", "path": "src/main.py"},
                                tool_call_id="d1",
                            )
                        ]
                    )
                if n == 1:
                    return ModelResponse(
                        parts=[
                            ToolCallPart(
                                tool_name="edit_file",
                                args={
                                    "path": "src/main.py",
                                    "old_text": 'return format_count("items", "three")',
                                    "new_text": 'return format_count("items", 3)',
                                },
                                tool_call_id="e1",
                            )
                        ]
                    )
                return ModelResponse(
                    parts=[TextPart(content="Fixed type error in src/main.py.")]
                )
            # lsp-no-server-fallback: lsp tool must NOT be offered when [lsp] enabled = false
            assert all(t.name != "lsp" for t in info.function_tools)
            if n == 0:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="grep_search",
                            args={"pattern": "compute_rate"},
                            tool_call_id="g1",
                        )
                    ]
                )
            return ModelResponse(
                parts=[
                    TextPart(
                        content="Defined in src/helper.py and called in src/consumer.py."
                    )
                ]
            )

        from maverick_harness.permissions.policy import build_policy

        agent = CodingAgent(
            model_spec="openai:gpt-4o-mini",
            read_only=is_ro,
            policy=build_policy(mode="full_access", workspace_root=ws),
            workspace_root=ws,
            autonomous=True,
            max_steps=task.max_steps if task.max_steps is not None else 15,
            lsp_manager=mgr,
        )
        case_obj = cases_by_id[task.id]
        if task.id in {
            "lsp-disambiguate-method-callers",
            "lsp-multifile-type-error",
            "lsp-aliased-import-callers",
        }:
            assert case_obj.reference is not None
            agent._agent.model = make_reference_model(case_obj.reference)
        else:
            agent._agent.model = FunctionModel(_scripted)
        return agent

    runner = EvalRunner(
        suite_name="lsp-evals-offline",
        max_concurrency=1,
        agent_factory=_factory,
    )
    report = asyncio.run(runner.run(cases))
    assert report.total == 6
    for res in report.results:
        assert res.passed is True, (
            f"Eval '{res.case_id}' failed: "
            f"{[(c.name, c.detail) for c in res.checks if not c.passed]}"
        )


# ---------------------------------------------------------------------------
# F114, F115, F116, F117 regressions
# ---------------------------------------------------------------------------

_SLOW_START_PULL_SERVER_SCRIPT = textwrap.dedent(
    """
    import json
    import os
    import sys
    import time

    count_file = os.environ.get("SLOW_START_COUNT_FILE", "")
    if count_file:
        try:
            n = int(open(count_file, encoding="utf-8").read().strip())
        except Exception:
            n = 0
        with open(count_file, "w", encoding="utf-8") as fh:
            fh.write(str(n + 1))

    docs = {}

    def read_msg():
        headers = {}
        while True:
            line = sys.stdin.buffer.readline()
            if not line:
                return None
            if line in (b"\\r\\n", b"\\n"):
                break
            if b":" in line:
                k, v = line.decode("ascii", errors="replace").split(":", 1)
                headers[k.strip().lower()] = v.strip()
        length = int(headers.get("content-length", "0"))
        if length <= 0:
            return None
        body = sys.stdin.buffer.read(length)
        return json.loads(body.decode("utf-8"))

    def send_msg(payload):
        raw = json.dumps(payload).encode("utf-8")
        sys.stdout.buffer.write(f"Content-Length: {len(raw)}\\r\\n\\r\\n".encode("ascii") + raw)
        sys.stdout.buffer.flush()

    def compute_diags(uri):
        text = docs.get(uri, "")
        items = []
        for idx, line in enumerate(text.splitlines()):
            if "TYPE_ERROR" in line:
                items.append({
                    "range": {
                        "start": {"line": idx, "character": 0},
                        "end": {"line": idx, "character": len(line)},
                    },
                    "severity": 1,
                    "source": "FakePull",
                    "code": "TS2322",
                    "message": "Type mismatch on line",
                })
        return items

    while True:
        msg = read_msg()
        if msg is None:
            break
        method = msg.get("method", "")
        req_id = msg.get("id")
        params = msg.get("params") or {}
        if method == "initialize":
            time.sleep(0.9)
            send_msg({"jsonrpc": "2.0", "id": req_id, "result": {"capabilities": {"textDocumentSync": 1}}})
        elif method == "textDocument/didOpen":
            td = params.get("textDocument") or {}
            docs[td.get("uri", "")] = td.get("text", "")
        elif method == "textDocument/didChange":
            td = params.get("textDocument") or {}
            changes = params.get("contentChanges") or []
            if changes:
                docs[td.get("uri", "")] = changes[-1].get("text", "")
        elif method == "textDocument/diagnostic":
            uri = (params.get("textDocument") or {}).get("uri", "")
            send_msg({"jsonrpc": "2.0", "id": req_id, "result": {"kind": "full", "items": compute_diags(uri)}})
        elif method == "shutdown":
            send_msg({"jsonrpc": "2.0", "id": req_id, "result": None})
        elif method == "exit":
            break
        elif req_id is not None:
            send_msg({"jsonrpc": "2.0", "id": req_id, "result": None})
    """
).strip()

_DELAYED_PUSH_SERVER_SCRIPT = textwrap.dedent(
    """
    import json
    import sys
    import threading
    import time

    write_lock = threading.Lock()
    docs = {}

    def read_msg():
        headers = {}
        while True:
            line = sys.stdin.buffer.readline()
            if not line:
                return None
            if line in (b"\\r\\n", b"\\n"):
                break
            if b":" in line:
                k, v = line.decode("ascii", errors="replace").split(":", 1)
                headers[k.strip().lower()] = v.strip()
        length = int(headers.get("content-length", "0"))
        if length <= 0:
            return None
        body = sys.stdin.buffer.read(length)
        return json.loads(body.decode("utf-8"))

    def send_msg(payload):
        raw = json.dumps(payload).encode("utf-8")
        with write_lock:
            sys.stdout.buffer.write(f"Content-Length: {len(raw)}\\r\\n\\r\\n".encode("ascii") + raw)
            sys.stdout.buffer.flush()

    def compute_diags(uri):
        text = docs.get(uri, "")
        items = []
        for idx, line in enumerate(text.splitlines()):
            if "OLD_ERROR" in line:
                items.append({
                    "range": {
                        "start": {"line": idx, "character": 0},
                        "end": {"line": idx, "character": len(line)},
                    },
                    "severity": 1,
                    "source": "FakePush",
                    "code": "TS2322",
                    "message": "Pre-existing type error",
                })
            if "NEW_ERROR" in line:
                items.append({
                    "range": {
                        "start": {"line": idx, "character": 0},
                        "end": {"line": idx, "character": len(line)},
                    },
                    "severity": 1,
                    "source": "FakePush",
                    "code": "TS2345",
                    "message": "Newly introduced type error",
                })
        return items

    while True:
        msg = read_msg()
        if msg is None:
            break
        method = msg.get("method", "")
        req_id = msg.get("id")
        params = msg.get("params") or {}
        if method == "initialize":
            send_msg({"jsonrpc": "2.0", "id": req_id, "result": {"capabilities": {"textDocumentSync": 1}}})
        elif method == "textDocument/diagnostic":
            send_msg({
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32601, "message": "Method not found"},
            })
        elif method == "textDocument/didOpen":
            td = params.get("textDocument") or {}
            uri = td.get("uri", "")
            docs[uri] = td.get("text", "")
            # First push is immediately empty; real diagnostics arrive 0.95s later (> 0.75s settle window)
            send_msg({"jsonrpc": "2.0", "method": "textDocument/publishDiagnostics", "params": {"uri": uri, "diagnostics": []}})
            def _delayed(u=uri):
                time.sleep(0.95)
                send_msg({"jsonrpc": "2.0", "method": "textDocument/publishDiagnostics", "params": {"uri": u, "diagnostics": compute_diags(u)}})
            threading.Thread(target=_delayed, daemon=True).start()
        elif method == "textDocument/didChange":
            td = params.get("textDocument") or {}
            uri = td.get("uri", "")
            changes = params.get("contentChanges") or []
            if changes:
                docs[uri] = changes[-1].get("text", "")
            send_msg({"jsonrpc": "2.0", "method": "textDocument/publishDiagnostics", "params": {"uri": uri, "diagnostics": compute_diags(uri)}})
        elif method == "shutdown":
            send_msg({"jsonrpc": "2.0", "id": req_id, "result": None})
        elif method == "exit":
            break
        elif req_id is not None:
            send_msg({"jsonrpc": "2.0", "id": req_id, "result": None})
    """
).strip()


def test_f114_slow_starting_server_runs_in_background_and_reports_errors_once_warm(
    tmp_path: Path,
) -> None:
    async def _run() -> None:
        script = tmp_path / "slow_start_lsp.py"
        script.write_text(_SLOW_START_PULL_SERVER_SCRIPT, encoding="utf-8")
        count_file = tmp_path / "spawns.txt"
        ws = tmp_path / "f114_ws"
        ws.mkdir()
        (ws / "a.py").write_text("x = 1\ny = 2\n", encoding="utf-8")

        # pre_budget = 0.36s < 0.9s server startup: Edit 1 & Edit 2 time out while starting,
        # but MUST NOT cancel/kill the background startup task!
        cfg = LspConfig(
            edit_diagnostics_timeout_seconds=0.6,
            startup_timeout_seconds=5.0,
            custom_commands={"python": (sys.executable, str(script))},
        )
        env = dict(os.environ, SLOW_START_COUNT_FILE=str(count_file))
        mgr = LspManager(ws, config=cfg, env=env)
        _, rw = make_file_tools(workspace_root=ws, lsp_manager=mgr)
        edit_tool = rw[1]
        try:
            out1 = await edit_tool("a.py", "x = 1", "x = 10")
            assert "Successfully edited a.py" in out1
            assert "warming up" in out1.lower()
            assert int(count_file.read_text(encoding="utf-8").strip()) == 1

            # Second edit while still warming up reuses the SAME in-flight startup task
            out2 = await edit_tool("a.py", "x = 10", "x = 20")
            assert "Successfully edited a.py" in out2
            assert int(count_file.read_text(encoding="utf-8").strip()) == 1

            # Wait for the single background startup to finish
            await asyncio.sleep(0.75)
            assert mgr.is_running("python")

            # Third edit introduces a type error -> reported cleanly!
            out3 = await edit_tool("a.py", "y = 2", "y = 'bad'  # TYPE_ERROR")
            assert "New LSP errors" in out3
            assert "TS2322" in out3

            # Fourth clean edit -> no errors, no warming-up note, STILL only 1 server start!
            out4 = await edit_tool("a.py", "x = 20", "x = 30")
            assert "Successfully edited a.py" in out4
            assert "New LSP errors" not in out4
            assert "warming up" not in out4.lower()
            assert int(count_file.read_text(encoding="utf-8").strip()) == 1
        finally:
            await mgr.shutdown()

    asyncio.run(_run())


@pytest.mark.skipif(
    not _VENV_PYRIGHT.is_file(),
    reason="Dev .venv/bin/pyright-langserver not installed",
)
def test_f114_real_pyright_large_file_edit_warms_up_and_reports_errors(
    tmp_path: Path,
) -> None:
    async def _run() -> None:
        ws = tmp_path / "f114_large_ws"
        ws.mkdir()
        # Generate a 2,000-line typed Python module (pure stdlib so CI doesn't spend
        # >15s indexing FastAPI/Pydantic under pytest -n auto CPU contention).
        chunks = [
            f"def compute_{i}(x: int, y: int) -> int:\n"
            f"    total: int = x + y + {i}\n"
            f"    if total > 100:\n"
            f"        return total - 1\n"
            f"    return total\n"
            for i in range(400)
        ]
        dst_app = ws / "large_mod.py"
        dst_app.write_text(
            "\n".join(chunks) + "\n_f114_anchor_1 = 1\n_f114_anchor_2 = 2\n",
            encoding="utf-8",
        )
        cfg = LspConfig(
            edit_diagnostics_timeout_seconds=3.0,
            custom_commands={"python": (str(_VENV_PYRIGHT), "--stdio")},
        )
        mgr = LspManager(ws, config=cfg)
        _, rw = make_file_tools(workspace_root=ws, lsp_manager=mgr)
        edit_tool = rw[1]
        try:
            # Cold edit on a 2,000+ line file: must either report the error OR print a warming-up note
            out1 = await edit_tool(
                "large_mod.py",
                "_f114_anchor_1 = 1",
                "_f114_anchor_1: int = 'wrong_type_1'",
            )
            assert "Successfully edited large_mod.py" in out1
            assert ("New LSP errors" in out1) or ("LSP note:" in out1)

            # F141: Wait until background warmup actually finishes analyzing edit 1
            # (confirmed cache containing edit 1's diagnostic, not a stale pre-edit empty list).
            if "LSP note:" in out1:
                warm_deadline = time.monotonic() + 15.0
                cached = None
                while time.monotonic() < warm_deadline:
                    cached = mgr.get_cached_diagnostics("python", dst_app)
                    if cached is not None and cached[1] and len(cached[0]) >= 1:
                        break
                    await asyncio.sleep(0.1)
                assert cached is not None and cached[1] and len(cached[0]) >= 1
            out2 = await edit_tool(
                "large_mod.py",
                "_f114_anchor_2 = 2",
                "_f114_anchor_2: int = 'wrong_type_2'",
            )
            assert "New LSP errors" in out2
            assert "reportAssignmentType" in out2 or "str" in out2
        finally:
            await mgr.shutdown()

    asyncio.run(_run())


def test_f115_unconfirmed_empty_first_push_never_reports_old_error_as_new(
    tmp_path: Path,
) -> None:
    async def _run() -> None:
        script = tmp_path / "delayed_push_lsp.py"
        script.write_text(_DELAYED_PUSH_SERVER_SCRIPT, encoding="utf-8")
        ws = tmp_path / "f115_ws"
        ws.mkdir()
        (ws / "app.ts").write_text(
            'const existing: number = "old"; // OLD_ERROR\nconst ok = 1;\n',
            encoding="utf-8",
        )

        cfg = LspConfig(
            edit_diagnostics_timeout_seconds=3.0,
            custom_commands={"typescript": (sys.executable, str(script))},
        )
        mgr = LspManager(ws, config=cfg)
        _, rw = make_file_tools(workspace_root=ws, lsp_manager=mgr)
        edit_tool = rw[1]
        try:
            # Edit 1: baseline push is only an unconfirmed empty [] -> must skip comparison
            # and NEVER report OLD_ERROR as a new error!
            out1 = await edit_tool("app.ts", "const ok = 1;", "const ok = 2;")
            assert "Successfully edited app.ts" in out1
            assert "New LSP errors" not in out1
            assert "Pre-existing type error" not in out1

            # Once the delayed OLD_ERROR push arrives, baseline is confirmed so a genuinely
            # NEW error IS reported while OLD_ERROR is still excluded!
            await asyncio.sleep(0.5)
            out2 = await edit_tool(
                "app.ts",
                "const ok = 2;",
                'const ok: number = "bad"; // NEW_ERROR',
            )
            assert "New LSP errors" in out2
            assert "Newly introduced type error" in out2
            assert "Pre-existing type error" not in out2
        finally:
            await mgr.shutdown()

    asyncio.run(_run())


@pytest.mark.skipif(
    shutil.which("typescript-language-server") is None,
    reason="typescript-language-server not installed on PATH",
)
def test_f115_real_typescript_language_server_post_edit_diagnostics(
    tmp_path: Path,
) -> None:
    async def _run() -> None:
        ws = tmp_path / "ts_edit_ws"
        ws.mkdir()
        (ws / "tsconfig.json").write_text(
            '{"compilerOptions": {"target": "ES2020", "strict": true, "noEmit": true}}\n',
            encoding="utf-8",
        )
        (ws / "app.ts").write_text(
            "export function add(a: number, b: number): number {\n"
            "  return a + b;\n"
            "}\n"
            'export const oldBad: number = "preexisting";\n'
            "export const ok = add(1, 2);\n",
            encoding="utf-8",
        )
        (ws / "clean.ts").write_text(
            "export const value: number = 42;\n",
            encoding="utf-8",
        )

        cfg = LspConfig(edit_diagnostics_timeout_seconds=5.0)
        mgr = LspManager(ws, config=cfg, approvals_path=tmp_path / "approvals.json")
        _, rw = make_file_tools(workspace_root=ws, lsp_manager=mgr)
        edit_tool = rw[1]
        try:
            # Warm up tsserver on app.ts
            before = await mgr.diagnostics("typescript", ws / "app.ts", timeout=10.0)
            assert any(d.severity == "error" for d in before)

            # 1. Clean edit shifting the pre-existing error down by 2 lines -> NO new LSP errors!
            res_clean = await edit_tool(
                "app.ts",
                "export function add(a: number, b: number): number {\n",
                "// header 1\n// header 2\nexport function add(a: number, b: number): number {\n",
            )
            assert "Successfully edited app.ts" in res_clean
            assert "New LSP errors" not in res_clean

            # 2. Edit introducing a brand-new type error -> reports ONLY the new error!
            res_bad = await edit_tool(
                "app.ts",
                "export const ok = add(1, 2);",
                'export const ok = add("wrong", 2);',
            )
            assert "New LSP errors" in res_bad
            assert "2345" in res_bad or "not assignable" in res_bad
            assert "preexisting" not in res_bad

            # 3. Fixing the new error -> NO new LSP errors!
            res_fixed = await edit_tool(
                "app.ts",
                'export const ok = add("wrong", 2);',
                "export const ok = add(3, 4);",
            )
            assert "Successfully edited app.ts" in res_fixed
            assert "New LSP errors" not in res_fixed

            # 4. Introducing a new error into a previously clean .ts file -> reports it!
            res_clean_to_bad = await edit_tool(
                "clean.ts",
                "export const value: number = 42;",
                'export const value: number = "oops";',
            )
            assert "New LSP errors" in res_clean_to_bad
            assert "2322" in res_clean_to_bad or "not assignable" in res_clean_to_bad
        finally:
            await mgr.shutdown()

    asyncio.run(_run())


def test_f116_plain_venv_without_language_server_does_not_prompt_for_approval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "plain_venv_ws"
    _make_executable(ws / ".venv" / "bin" / "python")
    empty_bin = tmp_path / "empty_bin"
    empty_bin.mkdir()
    approvals = tmp_path / "lsp_approvals.json"

    monkeypatch.setenv("PATH", str(empty_bin))
    monkeypatch.setattr(
        "maverick_harness.lsp.trust.default_lsp_approvals_path", lambda: approvals
    )

    # 1. No language server anywhere -> no approval info at all
    assert (
        build_project_lsp_approval_info(
            ws, approvals_path=approvals, search_path=str(empty_bin)
        )
        is None
    )

    # 2. Interactive CLI startup must NOT prompt when no server exists
    console = Console(record=True)

    def _must_not_prompt(_prompt: str = "") -> str:
        raise AssertionError("Should not prompt for LSP approval without a server")

    monkeypatch.setattr(console, "input", _must_not_prompt)
    assert (
        _resolve_project_lsp_approval_for_cli(
            ws, interactive=True, is_docker_sandbox=False, console=console
        )
        is None
    )

    # 3. Server session creation returns project_lsp_approval = None
    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda *_a, **_kw: FunctionModel(
            lambda _m, _i: ModelResponse(parts=[TextPart(content="ok")])
        ),
    )
    app = create_app(
        api_token="tok-f116",
        default_model="openai:gpt-4o-mini",
        sessions_db_path=tmp_path / "sessions.db",
    )
    client = TestClient(app, base_url="http://127.0.0.1:8420")
    headers = {"Authorization": "Bearer tok-f116"}
    sess = client.post(
        "/api/sessions",
        headers=headers,
        json={"workspace_root": str(ws), "model_spec": "openai:gpt-4o-mini"},
    ).json()
    assert sess["project_lsp_approval"] is None
    client.delete(f"/api/sessions/{sess['session_id']}", headers=headers)

    # 4. Once a global pyright-langserver IS on PATH, .venv/bin/python DOES ask for approval
    global_bin = tmp_path / "global_bin"
    _make_executable(global_bin / "pyright-langserver")
    info_with_server = build_project_lsp_approval_info(
        ws, approvals_path=approvals, search_path=str(global_bin)
    )
    assert info_with_server is not None
    assert info_with_server["needs_approval"] is True
    assert any(a["kind"] == "python" for a in info_with_server["artifacts"])


def test_f117_doctor_does_not_mark_typescript_awaiting_approval_in_python_only_repo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "py_only_ws"
    _make_executable(ws / ".venv" / "bin" / "pyright-langserver")
    _make_executable(ws / ".venv" / "bin" / "python")
    empty_bin = tmp_path / "empty_bin"
    empty_bin.mkdir()
    approvals = tmp_path / "lsp_approvals.json"

    monkeypatch.setenv("PATH", str(empty_bin))
    monkeypatch.setenv("COLUMNS", "200")
    monkeypatch.setattr(
        "maverick_harness.lsp.trust.default_lsp_approvals_path", lambda: approvals
    )
    monkeypatch.setattr(
        "maverick_harness.cli.default_lsp_approvals_path", lambda: approvals
    )
    monkeypatch.setattr("maverick_harness.cli.load_harness_env", lambda: None)
    monkeypatch.setattr("maverick_harness.cli.detect_local_ollama_models", list)
    monkeypatch.setattr("maverick_harness.cli.detect_ollama_running_models", list)
    monkeypatch.chdir(ws)

    runner = CliRunner()
    res = runner.invoke(cli_main, ["doctor", "--no-mcp"])
    assert res.exit_code in (0, 1), res.output
    norm = " ".join(res.output.replace("│", " ").split()).lower()
    assert "python: awaiting project approval" in norm
    assert "typescript: missing" in norm
    assert "typescript: awaiting project approval" not in norm


def test_f119_headless_prompt_closes_lsp_cleanly_without_event_loop_traceback(
    tmp_path: Path,
) -> None:
    import subprocess

    from tests.test_m40_lsp_client_and_tool import _write_fake_lsp

    fake_script = _write_fake_lsp(tmp_path)
    ws = tmp_path / "f119_ws"
    ws.mkdir()
    (ws / "a.py").write_text("x: int = 1\n", encoding="utf-8")
    (ws / ".maverick").mkdir()
    # Configure the fake LSP server via user home config (project config can't override command)
    fake_home = tmp_path / "home"
    (fake_home / ".maverick").mkdir(parents=True)
    cmd_json = f'["{sys.executable}", "{fake_script}"]'
    (fake_home / ".maverick" / "config.toml").write_text(
        f"[lsp.servers]\npython = {cmd_json}\n",
        encoding="utf-8",
    )

    driver = textwrap.dedent(
        """
        import sys
        from pathlib import Path
        from unittest.mock import patch
        from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart
        from pydantic_ai.models.function import FunctionModel
        from maverick_harness.cli import main as cli_main

        step = {"n": 0}
        def _scripted(_msgs, _info):
            n = step["n"]
            step["n"] = n + 1
            if n == 0:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="lsp",
                            args={"action": "diagnostics", "path": "a.py"},
                            tool_call_id="c1",
                        )
                    ]
                )
            return ModelResponse(parts=[TextPart(content="all clean")])

        with patch(
            "maverick_harness.agent.loop.create_model",
            return_value=FunctionModel(_scripted),
        ):
            try:
                cli_main.main(
                    args=[
                        "--model",
                        "openai:gpt-4o-mini",
                        "--no-mcp",
                        "--no-trace",
                        "--prompt",
                        "check a.py",
                    ],
                    standalone_mode=False,
                )
            except SystemExit as exc:
                sys.exit(exc.code)
        """
    ).strip()

    env = dict(os.environ)
    env["HOME"] = str(fake_home)
    env["OPENAI_API_KEY"] = "sk-test-f119"
    env["PYTHONPATH"] = str(_REPO_ROOT / "src") + os.pathsep + str(_REPO_ROOT)

    proc = subprocess.run(
        [sys.executable, "-c", driver],
        cwd=str(ws),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert "Event loop is closed" not in proc.stderr
    assert "Traceback" not in proc.stderr


def test_f120_lsp_warmup_and_timeout_hints_use_subfolder_relative_path(
    tmp_path: Path,
) -> None:
    from maverick_harness.lsp.edit_diagnostics import (
        PreEditDiagnosticsState,
        collect_post_edit_diagnostics,
    )

    async def _run() -> None:
        slow_start = tmp_path / "slow_start_f120.py"
        slow_start.write_text(_SLOW_START_PULL_SERVER_SCRIPT, encoding="utf-8")
        slow_diag = tmp_path / "slow_diag_f120.py"
        slow_diag.write_text(_SLOW_DIAG_SERVER_SCRIPT, encoding="utf-8")

        ws = tmp_path / "f120_ws"
        sub = ws / "src" / "pkg"
        sub.mkdir(parents=True)
        target = sub / "a.py"
        target.write_text("x = 1\n", encoding="utf-8")

        # 1. warming_up hint uses 'src/pkg/a.py' (not just 'a.py')
        mgr1 = LspManager(
            ws,
            config=LspConfig(
                edit_diagnostics_timeout_seconds=0.5,
                startup_timeout_seconds=5.0,
                custom_commands={"python": (sys.executable, str(slow_start))},
            ),
        )
        _, rw1 = make_file_tools(workspace_root=ws, lsp_manager=mgr1)
        try:
            out_warm = await rw1[1]("src/pkg/a.py", "x = 1", "x = 2")
            assert "path='src/pkg/a.py'" in out_warm
            assert "path='a.py'" not in out_warm

            # 2. remaining <= 0.05 timeout hint uses 'src/pkg/a.py'
            expired_state = PreEditDiagnosticsState(
                language="python",
                before_diags=[],
                deadline=time.monotonic() - 1.0,
                status="ready",
            )
            out_budget = await collect_post_edit_diagnostics(
                mgr1, target, expired_state
            )
            assert "path='src/pkg/a.py'" in out_budget
            assert "path='a.py'" not in out_budget
        finally:
            await mgr1.shutdown()

        # 3. post-edit TimeoutError hint on a new subfolder file uses 'src/pkg/new_mod.py'
        mgr2 = LspManager(
            ws,
            config=LspConfig(
                edit_diagnostics_timeout_seconds=0.4,
                custom_commands={"python": (sys.executable, str(slow_diag))},
            ),
        )
        _, rw2 = make_file_tools(workspace_root=ws, lsp_manager=mgr2)
        try:
            out_timeout = await rw2[0]("src/pkg/new_mod.py", "y: int = 1\n")
            assert "path='src/pkg/new_mod.py'" in out_timeout
            assert "path='new_mod.py'" not in out_timeout
        finally:
            await mgr2.shutdown()

    asyncio.run(_run())


@pytest.mark.skipif(
    not _VENV_PYRIGHT.is_file(),
    reason="Dev .venv/bin/pyright-langserver not installed",
)
def test_f118_lsp_references_optional_line_and_in_scope_decoy_filtering(
    tmp_path: Path,
) -> None:
    async def _run() -> None:
        ws = tmp_path / "f118_ws"
        (ws / "src").mkdir(parents=True)
        (ws / "tests").mkdir(parents=True)
        (ws / "pyrightconfig.json").write_text(
            '{"include": ["src"]}\n', encoding="utf-8"
        )
        (ws / "src" / "billing.py").write_text(
            "class BillingEngine:\n    def dispatch(self) -> str:\n        return 'bill'\n",
            encoding="utf-8",
        )
        (ws / "src" / "audit.py").write_text(
            "class AuditEngine:\n    def dispatch(self) -> str:\n        return 'audit'\n",
            encoding="utf-8",
        )
        (ws / "src" / "good_caller.py").write_text(
            "from billing import BillingEngine\ndef run(): return BillingEngine().dispatch()\n",
            encoding="utf-8",
        )
        (ws / "src" / "decoy_caller.py").write_text(
            "from audit import AuditEngine\ndef run(): return AuditEngine().dispatch()\n",
            encoding="utf-8",
        )
        (ws / "tests" / "test_billing.py").write_text(
            "from billing import BillingEngine\ndef test_x(): assert BillingEngine().dispatch() == 'bill'\n",
            encoding="utf-8",
        )

        mgr = LspManager(
            ws,
            config=LspConfig(
                custom_commands={"python": (str(_VENV_PYRIGHT), "--stdio")}
            ),
        )
        lsp = make_lsp_tool(mgr, workspace_root=ws)
        try:
            # Calling without `line` auto-locates `def dispatch` on line 2!
            refs = await lsp("references", "src/billing.py", symbol="dispatch")
            assert "src/good_caller.py:2" in refs
            # Out-of-scope tests/ file IS still surfaced as text-only fallback
            assert "tests/test_billing.py" in refs
            # In-scope decoys inside `src/` are summarized as a count (F122), NOT dumped as file noise!
            assert "src/decoy_caller.py" not in refs
            assert "src/audit.py" not in refs
            assert (
                "2 more file(s) mention 'dispatch' but weren't confirmed by LSP" in refs
            )
        finally:
            await mgr.shutdown()

    asyncio.run(_run())


@pytest.mark.skipif(
    not _VENV_PYRIGHT.is_file(),
    reason="Dev .venv/bin/pyright-langserver not installed",
)
def test_f121_edit_to_a_breaking_b_is_not_labeled_new_on_harmless_edit_to_b(
    tmp_path: Path,
) -> None:
    async def _run() -> None:
        ws = tmp_path / "f121_ws"
        ws.mkdir()
        (ws / "a.py").write_text(
            "def greet(x: int) -> str:\n    return str(x)\n",
            encoding="utf-8",
        )
        (ws / "b.py").write_text(
            "from a import greet\n\nval = greet(1)\n",
            encoding="utf-8",
        )
        cfg = LspConfig(
            edit_diagnostics_timeout_seconds=5.0,
            custom_commands={"python": (str(_VENV_PYRIGHT), "--stdio")},
        )
        mgr = LspManager(ws, config=cfg)
        _, rw = make_file_tools(workspace_root=ws, lsp_manager=mgr)
        edit_tool = rw[1]
        lsp = make_lsp_tool(mgr, workspace_root=ws)
        try:
            # 1. Cache clean diagnostics for b.py
            diags_b0 = await mgr.diagnostics("python", ws / "b.py")
            assert not any(d.severity == "error" for d in diags_b0)
            assert mgr.get_cached_diagnostics("python", ws / "b.py") is not None

            # 2. Edit a.py in a way that breaks b.py's call `greet(1)`
            res_a = await edit_tool("a.py", "def greet(x: int)", "def greet(x: str)")
            assert "Successfully edited a.py" in res_a

            # Cached diagnostics for b.py MUST be invalidated by a.py's edit!
            assert mgr.get_cached_diagnostics("python", ws / "b.py") is None

            # 3. Harmless comment edit to b.py must NOT label a.py's breakage as a "new" error!
            res_b = await edit_tool(
                "b.py",
                "from a import greet\n",
                "# harmless comment\nfrom a import greet\n",
            )
            assert "Successfully edited b.py" in res_b
            assert "New LSP errors" not in res_b

            # 4. The real error in b.py is still visible via lsp(diagnostics)
            diag_out = await lsp("diagnostics", "b.py")
            assert "error" in diag_out.lower()
        finally:
            await mgr.shutdown()

    asyncio.run(_run())


def test_f111_shared_server_works_across_two_asyncio_run_event_loops_with_no_leaks(
    tmp_path: Path,
) -> None:
    from tests.test_m40_lsp_client_and_tool import _write_fake_lsp

    fake_script = _write_fake_lsp(tmp_path)
    ws = tmp_path / "f111_ws"
    ws.mkdir()
    (ws / "a.py").write_text("def foo():\n    return 1\n", encoding="utf-8")

    cfg = LspConfig(custom_commands={"python": (sys.executable, str(fake_script))})
    mgr = get_shared_lsp_manager(ws, config=cfg)

    pids: list[int] = []

    async def _loop_one() -> str:
        lsp = make_lsp_tool(mgr, workspace_root=ws)
        out = await lsp("definition", "a.py", line=1, symbol="foo")
        pids.append(mgr.running_pids()["python"])
        return out

    async def _loop_two() -> str:
        try:
            lsp = make_lsp_tool(mgr, workspace_root=ws)
            out = await lsp("definition", "a.py", line=1, symbol="foo")
            pids.append(mgr.running_pids()["python"])
            return out
        finally:
            await shutdown_all_lsp_managers()

    try:
        out1 = asyncio.run(_loop_one())
        out2 = asyncio.run(_loop_two())
    finally:
        mgr.force_kill_sync()

    assert "a.py:1" in out1
    assert "a.py:1" in out2
    assert len(pids) == 2
    assert pids[0] != pids[1]
    assert mgr.running_pids() == {}

    if sys.platform != "win32":
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            alive = False
            for pid in pids:
                try:
                    os.kill(pid, 0)
                    alive = True
                except ProcessLookupError:
                    pass
            if not alive:
                break
            time.sleep(0.05)
        for pid in pids:
            with pytest.raises(ProcessLookupError):
                os.kill(pid, 0)


def test_f123_concurrent_threads_sequential_loops_and_parallel_lookups_leave_no_leaks(
    tmp_path: Path,
) -> None:
    """F123: 3 threads running asyncio.run concurrently on one manager return correct answers
    and leave 0 servers after shutdown(); 3 sequential loops leave 0 servers; 4 parallel
    lookups on one loop share 1 server."""
    import threading

    from tests.test_m40_lsp_client_and_tool import _write_fake_lsp

    fake_script = _write_fake_lsp(tmp_path)
    pid_log = tmp_path / "f123_pids.txt"
    wrapper = tmp_path / "f123_pid_wrapper.py"
    wrapper.write_text(
        f"""\
import os, runpy, sys, time
with open({str(pid_log)!r}, "a", encoding="utf-8") as fh:
    fh.write(f"{{os.getpid()}}\\n")
    fh.flush()
time.sleep(0.05)
sys.argv = [{str(fake_script)!r}, *sys.argv[1:]]
runpy.run_path({str(fake_script)!r}, run_name="__main__")
""",
        encoding="utf-8",
    )

    ws = tmp_path / "f123_ws"
    ws.mkdir()
    (ws / "a.py").write_text("def foo():\n    return 1\n", encoding="utf-8")

    def _read_pids() -> list[int]:
        if not pid_log.exists():
            return []
        return [
            int(line.strip())
            for line in pid_log.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    def _assert_all_dead(pids: list[int]) -> None:
        if sys.platform == "win32":
            return
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            alive = False
            for pid in pids:
                try:
                    os.kill(pid, 0)
                    alive = True
                except ProcessLookupError:
                    pass
            if not alive:
                break
            time.sleep(0.05)
        for pid in pids:
            with pytest.raises(ProcessLookupError):
                os.kill(pid, 0)

    cfg = LspConfig(custom_commands={"python": (sys.executable, str(wrapper))})

    # Case 1: 3 concurrent threads, each with its own asyncio.run on one shared manager
    mgr_threads = get_shared_lsp_manager(ws, config=cfg)
    barrier = threading.Barrier(3)
    thread_results: list[str] = ["", "", ""]
    thread_errors: list[BaseException] = []

    def _worker(idx: int) -> None:
        try:
            barrier.wait(timeout=5.0)

            async def _run_one() -> str:
                lsp = make_lsp_tool(mgr_threads, workspace_root=ws)
                return await lsp("definition", "a.py", line=1, symbol="foo")

            thread_results[idx] = asyncio.run(_run_one())
        except BaseException as exc:  # noqa: BLE001
            thread_errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(i,)) for i in range(3)]
    try:
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=20.0)
        assert not thread_errors, f"Thread errors: {thread_errors!r}"
        for out in thread_results:
            assert "a.py:1" in out
        asyncio.run(mgr_threads.shutdown())
    finally:
        mgr_threads.force_kill_sync()
        asyncio.run(shutdown_all_lsp_managers())

    pids_case1 = _read_pids()
    assert len(pids_case1) >= 1
    assert mgr_threads.running_pids() == {}
    assert mgr_threads._tracked_clients == {}
    _assert_all_dead(pids_case1)

    # Case 2: 3 loops in a row on one manager leave no servers behind
    pid_log.write_text("", encoding="utf-8")
    mgr_seq = get_shared_lsp_manager(ws, config=cfg)
    try:
        for _ in range(3):

            async def _seq_once() -> str:
                lsp = make_lsp_tool(mgr_seq, workspace_root=ws)
                return await lsp("definition", "a.py", line=1, symbol="foo")

            assert "a.py:1" in asyncio.run(_seq_once())
        asyncio.run(mgr_seq.shutdown())
    finally:
        mgr_seq.force_kill_sync()
        asyncio.run(shutdown_all_lsp_managers())

    pids_case2 = _read_pids()
    assert len(pids_case2) == 3
    assert mgr_seq.running_pids() == {}
    assert mgr_seq._tracked_clients == {}
    _assert_all_dead(pids_case2)

    # Case 3: 4 parallel lookups on one loop share exactly 1 server
    pid_log.write_text("", encoding="utf-8")
    mgr_par = get_shared_lsp_manager(ws, config=cfg)

    async def _four_parallel() -> list[str]:
        try:
            lsp = make_lsp_tool(mgr_par, workspace_root=ws)
            return list(
                await asyncio.gather(
                    *(lsp("definition", "a.py", line=1, symbol="foo") for _ in range(4))
                )
            )
        finally:
            await mgr_par.shutdown()

    try:
        outs = asyncio.run(_four_parallel())
    finally:
        mgr_par.force_kill_sync()
        asyncio.run(shutdown_all_lsp_managers())

    assert len(outs) == 4
    assert all("a.py:1" in o for o in outs)
    pids_case3 = _read_pids()
    assert len(pids_case3) == 1
    assert mgr_par.running_pids() == {}
    assert mgr_par._tracked_clients == {}
    _assert_all_dead(pids_case3)


def test_f126_edit_timeout_followed_by_immediate_shutdown_starts_only_one_server(
    tmp_path: Path,
) -> None:
    """F126: with a slow server, an edit check that times out (scheduling warmup) followed
    immediately by shutdown() must start only 1 server and leave 0 processes running."""
    slow_script = tmp_path / "slow_f126.py"
    slow_script.write_text(_SLOW_START_PULL_SERVER_SCRIPT, encoding="utf-8")
    pid_log = tmp_path / "f126_pids.txt"
    wrapper = tmp_path / "f126_wrapper.py"
    wrapper.write_text(
        f"""\
import os, runpy, sys
with open({str(pid_log)!r}, "a", encoding="utf-8") as fh:
    fh.write(f"{{os.getpid()}}\\n")
    fh.flush()
sys.argv = [{str(slow_script)!r}, *sys.argv[1:]]
runpy.run_path({str(slow_script)!r}, run_name="__main__")
""",
        encoding="utf-8",
    )

    ws = tmp_path / "f126_ws"
    ws.mkdir()
    target = ws / "a.py"
    target.write_text("x = 1\n", encoding="utf-8")

    async def _once(run_idx: int) -> None:
        mgr = LspManager(
            ws,
            config=LspConfig(
                edit_diagnostics_timeout_seconds=0.35,
                startup_timeout_seconds=5.0,
                custom_commands={"python": (sys.executable, str(wrapper))},
            ),
        )
        _, rw = make_file_tools(workspace_root=ws, lsp_manager=mgr)
        # Edit times out while slow server is starting and queues warm_file_in_background(),
        # then shutdown() runs IMMEDIATELY on the very next statement with zero gap.
        out = await rw[1]("a.py", f"x = {run_idx}", f"x = {run_idx + 1}")
        await mgr.shutdown()
        assert "warming up" in out.lower() or "Successfully edited" in out
        assert mgr.running_pids() == {}
        assert mgr._tracked_clients == {}

    for idx in range(1, 4):
        pid_log.write_text("", encoding="utf-8")
        asyncio.run(_once(idx))
        pids = [
            int(line.strip())
            for line in pid_log.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert len(pids) == 1, (
            f"Expected exactly 1 server start on run {idx}, got {pids}"
        )
        if sys.platform != "win32":
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline:
                try:
                    os.kill(pids[0], 0)
                    time.sleep(0.05)
                except ProcessLookupError:
                    break
            with pytest.raises(ProcessLookupError):
                os.kill(pids[0], 0)


def test_f127_two_live_event_loops_alternating_calls_reuse_at_most_two_servers(
    tmp_path: Path,
) -> None:
    """F127: 8 alternating calls across 2 live event loops reuse one server per loop
    (at most 2 servers started total) and leave 0 servers after shutdown()."""
    import threading

    from tests.test_m40_lsp_client_and_tool import _write_fake_lsp

    fake_script = _write_fake_lsp(tmp_path)
    pid_log = tmp_path / "f127_pids.txt"
    wrapper = tmp_path / "f127_wrapper.py"
    wrapper.write_text(
        f"""\
import os, runpy, sys
with open({str(pid_log)!r}, "a", encoding="utf-8") as fh:
    fh.write(f"{{os.getpid()}}\\n")
    fh.flush()
sys.argv = [{str(fake_script)!r}, *sys.argv[1:]]
runpy.run_path({str(fake_script)!r}, run_name="__main__")
""",
        encoding="utf-8",
    )

    ws = tmp_path / "f127_ws"
    ws.mkdir()
    (ws / "a.py").write_text("def foo():\n    return 1\n", encoding="utf-8")

    loop_a = asyncio.new_event_loop()
    loop_b = asyncio.new_event_loop()
    t_a = threading.Thread(target=loop_a.run_forever, daemon=True)
    t_b = threading.Thread(target=loop_b.run_forever, daemon=True)
    t_a.start()
    t_b.start()

    cfg = LspConfig(custom_commands={"python": (sys.executable, str(wrapper))})
    mgr = get_shared_lsp_manager(ws, config=cfg)

    try:
        for i in range(8):
            target_loop = loop_a if i % 2 == 0 else loop_b

            async def _lookup() -> str:
                lsp = make_lsp_tool(mgr, workspace_root=ws)
                return await lsp("definition", "a.py", line=1, symbol="foo")

            out = asyncio.run_coroutine_threadsafe(_lookup(), target_loop).result(
                timeout=15.0
            )
            assert "a.py:1" in out

        pids = [
            int(line.strip())
            for line in pid_log.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert len(pids) <= 2, (
            f"Expected at most 2 servers across 8 alternating calls, got {len(pids)}: {pids}"
        )
        assert len(pids) == 2

        asyncio.run_coroutine_threadsafe(mgr.shutdown(), loop_a).result(timeout=15.0)
        assert mgr.running_pids() == {}
        assert mgr._tracked_clients == {}
    finally:
        mgr.force_kill_sync()
        loop_a.call_soon_threadsafe(loop_a.stop)
        loop_b.call_soon_threadsafe(loop_b.stop)
        t_a.join(timeout=5.0)
        t_b.join(timeout=5.0)
        loop_a.close()
        loop_b.close()
        asyncio.run(shutdown_all_lsp_managers())

    if sys.platform != "win32":
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            alive = False
            for pid in pids:
                try:
                    os.kill(pid, 0)
                    alive = True
                except ProcessLookupError:
                    pass
            if not alive:
                break
            time.sleep(0.05)
        for pid in pids:
            with pytest.raises(ProcessLookupError):
                os.kill(pid, 0)
