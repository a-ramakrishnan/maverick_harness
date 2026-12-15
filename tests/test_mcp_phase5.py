"""Phase 5 tests for MCP client: MCP eval suite wiring, trust gating, and README CLI flag checks."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Any

import pytest
from click.testing import CliRunner
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel

from maverick_harness.acp.server import build_acp_available_commands
from maverick_harness.cli import main
from maverick_harness.commands import TUI_COMMANDS
from maverick_harness.evals.runner import EvalRunner, load_eval_suite
from maverick_harness.mcp.config import load_mcp_config

REPO_ROOT = Path(__file__).resolve().parent.parent
MCP_EVAL_SUITE = REPO_ROOT / "tasks" / "mcp_evals.json"
MCP_EVAL_SERVERS = REPO_ROOT / "tasks" / "mcp_eval_servers.json"
README_PATH = REPO_ROOT / "README.md"


def _run_tool_once_model(tool_name: str, args: dict[str, Any]) -> FunctionModel:
    step = 0

    def _fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal step
        step += 1
        available = {t.name for t in info.function_tools}
        if step == 1:
            if tool_name not in available:
                return ModelResponse(
                    parts=[TextPart(content=f"Tool '{tool_name}' is not available.")]
                )
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name=tool_name,
                        args=args,
                        tool_call_id=f"tc_{tool_name}_{step}",
                    )
                ]
            )
        last_req = messages[-1]
        assert isinstance(last_req, ModelRequest)
        returns = [p for p in last_req.parts if isinstance(p, ToolReturnPart)]
        content = str(returns[-1].content) if returns else ""
        return ModelResponse(parts=[TextPart(content=content)])

    return FunctionModel(_fn)


def test_mcp_eval_suite_and_server_config_load_cleanly() -> None:
    cases = load_eval_suite(MCP_EVAL_SUITE)
    assert len(cases) == 1
    case = cases[0]
    assert case.id == "mcp-fixture-ping"
    assert "fixture_ping" in case.must_call_tools
    assert "run_bash" in case.must_not_call_tools
    assert "stdio-pong:mel-mcp-eval" in case.must_contain

    cfg = load_mcp_config(explicit_config_path=MCP_EVAL_SERVERS)
    assert cfg.errors == []
    assert len(cfg.servers) == 1
    srv = cfg.servers[0]
    assert srv.name == "fixture"
    assert srv.status == "ready"
    assert srv.trust == "read_only_hints"
    assert srv.read_only is True
    assert srv.cwd is not None
    assert Path(srv.cwd).resolve() == REPO_ROOT.resolve()


def test_mcp_eval_scripted_run_passes_with_trusted_readonly_and_fails_with_default_trust(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-called")
    cases = load_eval_suite(MCP_EVAL_SUITE)

    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda _s: _run_tool_once_model("fixture_ping", {"text": "mel-mcp-eval"}),
    )

    # 1. Real suite + real server config passes in supervised mode (auto_approve=False)
    #    because fixture_ping has readOnlyHint=True and trust="read_only_hints".
    runner = EvalRunner(
        suite_name="mcp-evals",
        default_model="openai:gpt-6.1-terra",
        auto_approve=False,
        workspace=REPO_ROOT,
        mcp_config_path=MCP_EVAL_SERVERS,
        mcp_enabled=True,
    )
    report = asyncio.run(runner.run(cases))
    assert report.passed_count == 1, report.results[0].checks
    res = report.results[0]
    assert res.passed is True
    assert "fixture_ping" in res.task_result.tool_calls
    assert "run_bash" not in res.task_result.tool_calls
    assert "stdio-pong:mel-mcp-eval" in res.task_result.output

    # 2. Same config with trust="default" denies the call in unattended supervised mode.
    raw_cfg = json.loads(MCP_EVAL_SERVERS.read_text(encoding="utf-8"))
    raw_cfg["mcpServers"]["fixture"]["trust"] = "default"
    raw_cfg["mcpServers"]["fixture"]["command"] = sys.executable
    raw_cfg["mcpServers"]["fixture"]["args"] = [
        str(REPO_ROOT / "tests" / "fixtures" / "mcp_stdio_server.py")
    ]
    raw_cfg["mcpServers"]["fixture"]["cwd"] = str(REPO_ROOT)
    untrusted_cfg = tmp_path / "untrusted_mcp.json"
    untrusted_cfg.write_text(json.dumps(raw_cfg), encoding="utf-8")

    untrusted_runner = EvalRunner(
        suite_name="mcp-evals-untrusted",
        default_model="openai:gpt-6.1-terra",
        auto_approve=False,
        workspace=REPO_ROOT,
        mcp_config_path=untrusted_cfg,
        mcp_enabled=True,
    )
    untrusted_report = asyncio.run(untrusted_runner.run(cases))
    assert untrusted_report.passed_count == 0
    assert untrusted_report.results[0].passed is False
    assert "Permission denied" in untrusted_report.results[0].task_result.output


def test_mcp_eval_without_mcp_config_fails_cleanly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-called")
    cases = load_eval_suite(MCP_EVAL_SUITE)

    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda _s: _run_tool_once_model("fixture_ping", {"text": "mel-mcp-eval"}),
    )

    runner = EvalRunner(
        suite_name="mcp-evals-disabled",
        default_model="openai:gpt-6.1-terra",
        auto_approve=False,
        workspace=REPO_ROOT,
        mcp_enabled=False,
    )
    report = asyncio.run(runner.run(cases))
    assert report.passed_count == 0
    failed_checks = {c.name for c in report.results[0].checks if not c.passed}
    assert "must_call_tool:fixture_ping" in failed_checks


def test_readme_mcp_commands_and_flags_exist_in_cli_help() -> None:
    cli = CliRunner()
    main_help = cli.invoke(main, ["--help"]).output
    acp_help = cli.invoke(main, ["acp", "--help"]).output
    doctor_help = cli.invoke(main, ["doctor", "--help"]).output
    mcp_help = cli.invoke(main, ["mcp", "--help"]).output

    for flag in ("--mcp-config", "--no-mcp", "--eval-file"):
        assert flag in main_help
    for flag in ("--mcp-config", "--no-mcp"):
        assert flag in acp_help
        assert flag in doctor_help
    assert "mcp" in main_help
    for subcmd in ("status", "approve", "revoke"):
        assert subcmd in mcp_help

    tui_names = {cmd for cmd, _, _ in TUI_COMMANDS}
    assert {"/status", "/mcp"}.issubset(tui_names)
    acp_names = {c.name for c in build_acp_available_commands()}
    assert {"status", "mcp"}.issubset(acp_names)
