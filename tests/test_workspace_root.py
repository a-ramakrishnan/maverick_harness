import asyncio
import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel

from maverick_harness.agent.loop import CodingAgent
from maverick_harness.agents.catalog import AgentSpec
from maverick_harness.agents.delegate import make_delegate_tool
from maverick_harness.harness.swarm import SwarmRunner, SwarmTask
from maverick_harness.permissions.policy import PermissionPolicy
from maverick_harness.sandbox.local import LocalSandbox
from maverick_harness.server.app import create_app


def _make_scripted_agent(
    *,
    workspace_root: Path,
    tool_calls: list[tuple[str, dict[str, Any]]],
    monkeypatch: pytest.MonkeyPatch,
) -> CodingAgent:
    """Create a CodingAgent with real tools bound to workspace_root and a scripted FunctionModel."""
    call_idx = 0
    tool_results: list[str] = []

    def fake_model(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal call_idx
        last = messages[-1]
        if isinstance(last, ModelRequest):
            for part in last.parts:
                if isinstance(part, ToolReturnPart):
                    tool_results.append(str(part.content))
        if call_idx < len(tool_calls):
            name, args = tool_calls[call_idx]
            call_idx += 1
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name=name,
                        args=args,
                        tool_call_id=f"c_{call_idx}",
                    )
                ]
            )
        return ModelResponse(parts=[TextPart(content=json.dumps(tool_results))])

    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda _spec: FunctionModel(fake_model),
    )
    return CodingAgent(
        model_spec="openai:gpt-6.1-terra",
        policy=PermissionPolicy(auto_approve=True),
        workspace_root=workspace_root,
    )


def test_two_sessions_write_and_escape_check_in_own_roots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root_a = tmp_path / "ws_a"
    root_b = tmp_path / "ws_b"
    other_cwd = tmp_path / "process_cwd"
    for d in (root_a, root_b, other_cwd):
        d.mkdir()
    monkeypatch.chdir(other_cwd)

    agent_a = _make_scripted_agent(
        workspace_root=root_a,
        tool_calls=[
            ("write_file", {"path": "a.txt", "content": "from-A"}),
            ("write_file", {"path": "../escape.txt", "content": "bad"}),
            ("glob_files", {"pattern": "*.txt"}),
            ("grep_search", {"pattern": "from-A"}),
            ("run_bash", {"command": "pwd"}),
        ],
        monkeypatch=monkeypatch,
    )
    agent_b = _make_scripted_agent(
        workspace_root=root_b,
        tool_calls=[
            ("write_file", {"path": "a.txt", "content": "from-B"}),
            ("write_file", {"path": "../escape.txt", "content": "bad"}),
            ("read_file", {"path": str(root_a / "a.txt")}),
            ("run_bash", {"command": "pwd"}),
        ],
        monkeypatch=monkeypatch,
    )

    res_a = json.loads(agent_a.run_turn("work in A"))
    res_b = json.loads(agent_b.run_turn("work in B"))

    # Each write landed strictly in its own root; process cwd untouched
    assert (root_a / "a.txt").read_text(encoding="utf-8") == "from-A"
    assert (root_b / "a.txt").read_text(encoding="utf-8") == "from-B"
    assert not (other_cwd / "a.txt").exists()
    assert not (tmp_path / "escape.txt").exists()

    # Path escapes blocked in both sessions
    assert "escapes workspace root" in res_a[1]
    assert "escapes workspace root" in res_b[1]
    assert "escapes workspace root" in res_b[2]

    # Glob & grep operate in session A's root
    assert "a.txt" in res_a[2]
    assert "a.txt:1: from-A" in res_a[3]

    # Bash commands run in each session's own root
    assert str(root_a.resolve()) in res_a[4]
    assert str(root_b.resolve()) in res_b[3]


def test_subagent_writes_file_into_session_b_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root_b = tmp_path / "session_b"
    other_cwd = tmp_path / "process_cwd"
    root_b.mkdir()
    other_cwd.mkdir()
    monkeypatch.chdir(other_cwd)

    step = 0

    def sub_model(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal step
        step += 1
        if step == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="write_file",
                        args={"path": "sub_out.txt", "content": "written-by-subagent"},
                        tool_call_id="sub_1",
                    )
                ]
            )
        return ModelResponse(parts=[TextPart(content="subagent done")])

    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda _spec: FunctionModel(sub_model),
    )

    writer_spec = AgentSpec(
        name="writer",
        description="Test mutating subagent",
        role_instructions="Write requested files.",
        read_only=False,
        can_delegate=False,
        max_steps=5,
    )
    sandbox_b = LocalSandbox(workspace_root=root_b)
    delegate_fn = make_delegate_tool(
        default_model="openai:gpt-6.1-terra",
        catalog={"writer": writer_spec},
        sandbox=sandbox_b,
        workspace_root=root_b,
        allow_mutating_subagents=True,
    )

    out = asyncio.run(delegate_fn("writer", "write sub_out.txt"))
    assert "subagent done" in out
    assert (root_b / "sub_out.txt").read_text(encoding="utf-8") == "written-by-subagent"
    assert not (other_cwd / "sub_out.txt").exists()


def test_swarm_runner_and_server_sessions_honor_workspace_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root_a = tmp_path / "srv_a"
    root_b = tmp_path / "srv_b"
    other_cwd = tmp_path / "srv_cwd"
    for d in (root_a, root_b, other_cwd):
        d.mkdir()
    (root_a / "AGENTS.md").write_text("Rule A", encoding="utf-8")
    skill_b = root_b / ".maverick" / "skills" / "demo-b"
    skill_b.mkdir(parents=True)
    (skill_b / "SKILL.md").write_text(
        "---\nname: demo-b\ndescription: Skill in B\n---\nBody B\n", encoding="utf-8"
    )
    monkeypatch.chdir(other_cwd)

    # 1. SwarmRunner passes workspace_root to default sandbox and agent
    captured_roots: list[tuple[Path, Path]] = []

    def stub_model(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart(content="ok")])

    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda _spec: FunctionModel(stub_model),
    )
    swarm = SwarmRunner(
        default_model="openai:gpt-6.1-terra",
        workspace_root=root_b,
        read_only=True,
    )
    built = swarm._default_agent_factory(
        SwarmTask(id="t1", prompt="hi", agent_name="explore")
    )
    captured_roots.append((built.workspace_root, built.sandbox.workspace_root))  # type: ignore[attr-defined]
    assert captured_roots == [(root_b.resolve(), root_b.resolve())]

    # 2. Server API tracks per-session workspace_root, /api/workspace?session_id=..., and agent switches
    def fake_builder(agent_name: str = "build", **kwargs: Any) -> CodingAgent:
        return CodingAgent(
            model_spec=kwargs["model_spec"],
            tools=[],
            policy=kwargs.get("policy"),
            approver=kwargs.get("approver"),
            sandbox=kwargs.get("sandbox"),
            workspace_root=kwargs.get("workspace_root"),
            agent_name=agent_name,
        )

    app = create_app(
        api_token="ws-tok",
        agent_builder=fake_builder,
        default_workspace_root=other_cwd,
    )
    client = TestClient(app, base_url="http://127.0.0.1:8420")
    headers = {"Authorization": "Bearer ws-tok"}

    r_bad = client.post(
        "/api/sessions",
        headers=headers,
        json={"workspace_root": str(tmp_path / "does_not_exist")},
    )
    assert r_bad.status_code == 400
    r_root = client.post("/api/sessions", headers=headers, json={"workspace_root": "/"})
    assert r_root.status_code == 400
    r_home = client.post(
        "/api/sessions", headers=headers, json={"workspace_root": str(Path.home())}
    )
    assert r_home.status_code == 400

    s_a = client.post(
        "/api/sessions",
        headers=headers,
        json={"workspace_root": str(root_a)},
    )
    s_b = client.post(
        "/api/sessions",
        headers=headers,
        json={"workspace_root": str(root_b)},
    )
    assert s_a.status_code == 200
    assert s_b.status_code == 200
    assert s_a.json()["workspace_root"] == str(root_a.resolve())
    assert s_b.json()["workspace_root"] == str(root_b.resolve())

    ws_a = client.get(
        f"/api/workspace?session_id={s_a.json()['session_id']}", headers=headers
    ).json()
    ws_b = client.get(
        f"/api/workspace?session_id={s_b.json()['session_id']}", headers=headers
    ).json()
    assert ws_a["workspace"] == str(root_a.resolve())
    assert any(
        f["name"] == "AGENTS.md" and f["detected"] for f in ws_a["instruction_files"]
    )
    assert ws_a["skills"] == []
    assert ws_b["workspace"] == str(root_b.resolve())
    assert ws_b["skills"] == ["demo-b"]

    # Switching agent preserves session workspace_root
    patched = client.patch(
        f"/api/sessions/{s_b.json()['session_id']}",
        headers=headers,
        json={"agent_name": "explore"},
    )
    assert patched.status_code == 200
    assert patched.json()["workspace_root"] == str(root_b.resolve())


def test_load_skill_reads_session_root_not_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from maverick_harness.tools.registry import get_tools

    root = tmp_path / "proj"
    skill_dir = root / ".maverick" / "skills" / "demo"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        "---\nname: demo\ndescription: Demo skill\n---\nDEMO BODY\n", encoding="utf-8"
    )
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)

    tools = get_tools(read_only=True, workspace_root=root)
    load_skill = next(t for t in tools if t.__name__ == "load_skill")
    assert "DEMO BODY" in load_skill("demo")
    assert "not found" in load_skill("missing")
