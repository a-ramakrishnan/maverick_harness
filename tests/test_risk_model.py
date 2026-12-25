"""Tests for M2 Phase 1: tool risk classification model."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from pydantic_ai.messages import ModelResponse, TextPart
from pydantic_ai.models.function import FunctionModel

from maverick_harness.agents.catalog import BUILTIN_AGENTS
from maverick_harness.agents.delegate import build_agent_from_spec
from maverick_harness.context.output_store import OutputStore
from maverick_harness.mcp.toolsets import BUILTIN_TOOL_NAMES
from maverick_harness.permissions import (
    BUILTIN_TOOL_RISK,
    DEFAULT_UNKNOWN_RISK,
    EDIT_TOOL_NAMES,
    READ_ONLY_TOOL_NAMES,
    Decision,
    PermissionMode,
    PermissionPolicy,
    RiskClass,
    ToolRiskRegistry,
    classify_tool,
)
from maverick_harness.tools.registry import get_tools


def test_risk_class_enum_values() -> None:
    assert [r.value for r in RiskClass] == [
        "read",
        "write_local",
        "exec",
        "egress",
        "external",
    ]
    assert DEFAULT_UNKNOWN_RISK is RiskClass.EXTERNAL


@pytest.mark.parametrize(
    ("tool_name", "expected"),
    [
        ("read_file", RiskClass.READ),
        ("glob_files", RiskClass.READ),
        ("grep_search", RiskClass.READ),
        ("load_skill", RiskClass.READ),
        ("recall_output", RiskClass.READ),
        ("lsp", RiskClass.READ),
        ("write_file", RiskClass.WRITE_LOCAL),
        ("edit_file", RiskClass.WRITE_LOCAL),
        ("run_bash", RiskClass.EXEC),
        ("delegate_task", RiskClass.EXEC),
    ],
)
def test_builtin_tool_risk_table(tool_name: str, expected: RiskClass) -> None:
    registry = ToolRiskRegistry()
    assert BUILTIN_TOOL_RISK[tool_name] is expected
    assert classify_tool(tool_name) is expected
    assert registry.classify(tool_name) is expected


def test_unknown_and_mcp_names_fail_closed_to_external() -> None:
    registry = ToolRiskRegistry()
    for name in ("unknown_tool", "github_create_issue", "slack_post_message", ""):
        assert classify_tool(name) is RiskClass.EXTERNAL
        assert registry.classify(name) is RiskClass.EXTERNAL


def test_registry_register_custom_tool_and_lookup() -> None:
    registry = ToolRiskRegistry()
    registry.register("webhook_notify", RiskClass.EGRESS)
    assert registry.classify("webhook_notify") is RiskClass.EGRESS
    assert registry.custom_entries == {"webhook_notify": RiskClass.EGRESS}

    from_initial = ToolRiskRegistry({"http_post": RiskClass.EGRESS})
    assert from_initial.classify("http_post") is RiskClass.EGRESS


@pytest.mark.parametrize("builtin_name", sorted(BUILTIN_TOOL_RISK))
def test_registry_rejects_reclassifying_builtins(builtin_name: str) -> None:
    registry = ToolRiskRegistry()
    original = BUILTIN_TOOL_RISK[builtin_name]
    with pytest.raises(ValueError, match="Cannot reclassify built-in tool"):
        registry.register(builtin_name, RiskClass.READ)
    assert registry.classify(builtin_name) is original

    with pytest.raises(ValueError, match="Cannot reclassify built-in tool"):
        ToolRiskRegistry({builtin_name: RiskClass.READ})


def test_registry_rejects_empty_tool_name_and_table_is_immutable() -> None:
    registry = ToolRiskRegistry()
    with pytest.raises(ValueError, match="non-empty"):
        registry.register("", RiskClass.READ)
    with pytest.raises(ValueError, match="non-empty"):
        registry.register("   ", RiskClass.READ)

    with pytest.raises(TypeError):
        BUILTIN_TOOL_RISK["run_bash"] = RiskClass.READ  # type: ignore[index]


def test_completeness_guard_all_builtin_tools_classified(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Make a dummy global LSP server discoverable so the conditional `lsp` tool
    # is included in the completeness audit regardless of host PATH.
    fake_bin_dir = tmp_path / "_fake_global_bin"
    fake_bin_dir.mkdir()
    fake_pyright = fake_bin_dir / "pyright-langserver"
    fake_pyright.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fake_pyright.chmod(0o755)
    monkeypatch.setenv("PATH", str(fake_bin_dir))

    ws = tmp_path / "ws"
    ws.mkdir()

    stub_model = FunctionModel(
        lambda _messages, _info: ModelResponse(parts=[TextPart(content="ok")])
    )
    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model", lambda _spec: stub_model
    )

    discovered_all: set[str] = set()
    discovered_ro: set[str] = set()
    for agent_name, spec in BUILTIN_AGENTS.items():
        agent = build_agent_from_spec(agent_name, workspace_root=ws)
        try:
            toolset = agent._agent._function_toolset
            agent_tool_names = set(toolset.tools.keys())
            assert agent_tool_names, f"Agent '{agent_name}' registered no tools"
            discovered_all |= agent_tool_names
            if spec.read_only:
                discovered_ro |= agent_tool_names
        finally:
            agent.close()

    # Also cross-check get_tools() directly so tools outside agent specs can't slip through.
    store = OutputStore()
    registry_all = {
        fn.__name__ for fn in get_tools(read_only=False, store=store, workspace_root=ws)
    }
    registry_ro = {
        fn.__name__ for fn in get_tools(read_only=True, store=store, workspace_root=ws)
    }
    discovered_all |= registry_all
    discovered_ro |= registry_ro

    assert "recall_output" in discovered_ro
    assert "delegate_task" in discovered_all
    assert discovered_all <= set(BUILTIN_TOOL_RISK.keys())
    assert set(BUILTIN_TOOL_RISK.keys()) == discovered_all
    assert frozenset(BUILTIN_TOOL_RISK.keys()) == BUILTIN_TOOL_NAMES

    for name in discovered_ro:
        assert BUILTIN_TOOL_RISK[name] in {RiskClass.READ, RiskClass.EGRESS}


def test_legacy_tool_name_sets_match_exact_members() -> None:
    assert READ_ONLY_TOOL_NAMES == {
        "read_file",
        "glob_files",
        "grep_search",
        "load_skill",
        "recall_output",
        "todo_write",
        "ask_user",
        "enter_plan_mode",
        "exit_plan_mode",
        "sleep",
        "lsp",
    }
    assert EDIT_TOOL_NAMES == {
        "write_file",
        "edit_file",
    }


def test_policy_classify_builtin_mcp_and_custom_registry() -> None:
    default_policy = PermissionPolicy()
    assert default_policy.classify("run_bash") is RiskClass.EXEC
    assert default_policy.classify("github_create_issue") is RiskClass.EXTERNAL
    assert default_policy.classify("read_file") is RiskClass.READ

    registry = ToolRiskRegistry({"telemetry_send": RiskClass.EGRESS})
    custom_policy = PermissionPolicy(mode="supervised", risk_registry=registry)
    assert custom_policy.classify("telemetry_send") is RiskClass.EGRESS
    assert custom_policy.classify("run_bash") is RiskClass.EXEC
    assert custom_policy.classify("github_create_issue") is RiskClass.EXTERNAL


@pytest.mark.parametrize(
    ("mode", "expected"),
    [
        ("supervised", Decision.ASK),
        ("auto_edits", Decision.ASK),
        ("full_access", Decision.ALLOW),
    ],
)
def test_delegate_task_decision_unchanged(
    mode: PermissionMode, expected: Decision
) -> None:
    policy = PermissionPolicy(mode=mode)
    args: dict[str, Any] = {"agent": "explore", "task": "Inspect files"}
    decision, _reason = policy.evaluate("delegate_task", args)
    assert decision is expected
    assert policy.classify("delegate_task") is RiskClass.EXEC
