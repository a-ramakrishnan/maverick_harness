"""Tests for F162: lazy imports for provider SDKs, MCP, and LSP libraries."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


def _run_fresh_python(code: str, *, extra_env: dict[str, str] | None = None) -> None:
    env = {
        "PATH": os.environ.get("PATH", ""),
        "HOME": os.environ.get("HOME", ""),
        **(extra_env or {}),
    }
    proc = subprocess.run(
        [sys.executable, "-c", code],
        check=False,
        capture_output=True,
        text=True,
        env=env,
        timeout=30,
    )
    assert proc.returncode == 0, (
        f"Subprocess failed (rc={proc.returncode}):\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )


def test_f162_startup_does_not_load_anthropic_openai_mcp_or_lsp_client(
    tmp_path: Path,
) -> None:
    """Importing CLI + server and instantiating the FastAPI app must not load heavy optional libs."""
    script = """
import sys

import maverick_harness.cli
from maverick_harness.server.app import create_app

app = create_app(
    default_model="ollama:qwen3.5:9b",
)
assert app is not None

forbidden = (
    "anthropic",
    "openai",
    "fastmcp",
    "mcp",
    "pydantic_ai.mcp",
    "maverick_harness.lsp.client",
    "maverick_harness.lsp.manager",
)
loaded = [m for m in forbidden if m in sys.modules]
assert not loaded, f"Heavy modules loaded eagerly at startup: {loaded}"
"""
    _run_fresh_python(script, extra_env={"HOME": str(tmp_path)})


def test_f162_first_use_of_every_provider_mcp_helpers_and_lsp(tmp_path: Path) -> None:
    """Every provider, MCP toolset construction, delegated helpers, and LSP work on first use."""
    script = f"""
import sys
from pathlib import Path
from unittest.mock import patch

from maverick_harness.agent.factory import create_model
from maverick_harness.agents.delegate import build_agent_from_spec
from maverick_harness.lsp import get_shared_lsp_manager
from maverick_harness.mcp import McpServerEntry, build_raw_mcp_toolset
from maverick_harness.permissions.policy import build_policy
from maverick_harness.tools.lsp import make_lsp_tool

assert "anthropic" not in sys.modules
assert "openai" not in sys.modules
assert "fastmcp" not in sys.modules
assert "mcp" not in sys.modules

# 1. Local OpenAI-compatible providers (Ollama & LM Studio) load openai lazily, not anthropic.
m_ollama = create_model("ollama:qwen3.5:9b")
m_lm = create_model("lmstudio:qwen3.5:9b")
assert m_ollama.model_name == "qwen3.5:9b"
assert m_lm.model_name == "qwen3.5:9b"
assert "anthropic" not in sys.modules

# 2. OpenAI Responses provider
m_openai = create_model("openai:gpt-6.1-terra")
assert m_openai.model_name == "gpt-6.1-terra"
assert "anthropic" not in sys.modules

# 3. OpenRouter provider (skip network window fetch in unit test)
with patch("maverick_harness.agent.factory.fetch_openrouter_context_windows", return_value=0):
    m_or = create_model("openrouter:anthropic/claude-sonnet-4")
assert m_or.model_name == "anthropic/claude-sonnet-4"

# 4. Anthropic provider loads anthropic on first use
m_claude = create_model("anthropic:claude-sonnet-5-5", cache_ttl="5m")
assert m_claude.model_name == "claude-sonnet-5-5"
assert "anthropic" in sys.modules

# 5. MCP toolset construction loads fastmcp / pydantic_ai.mcp on first use
assert "fastmcp" not in sys.modules
entry = McpServerEntry(
    name="demo",
    source="user",
    transport="stdio",
    command="echo",
    args=["hi"],
    status="ready",
)
policy = build_policy(workspace_root=Path({str(tmp_path)!r}))
toolset = build_raw_mcp_toolset(
    entry,
    policy_getter=lambda: policy,
    approver_getter=lambda: None,
    readonly_hints={{}},
)
assert toolset is not None
assert "fastmcp" in sys.modules

# 6. Helper agent creation works cleanly
helper = build_agent_from_spec(
    "explore",
    model_spec="ollama:qwen3.5:9b",
    workspace_root=Path({str(tmp_path)!r}),
    policy=policy,
)
assert helper is not None
helper.close()

# 7. LSP manager & tool load cleanly on first use
mgr = get_shared_lsp_manager(Path({str(tmp_path)!r}), is_docker_sandbox=False)
lsp_fn = make_lsp_tool(mgr, workspace_root=Path({str(tmp_path)!r}))
assert callable(lsp_fn)
"""
    _run_fresh_python(
        script,
        extra_env={
            "OPENAI_API_KEY": "sk-test-openai",
            "ANTHROPIC_API_KEY": "sk-test-anthropic",
            "OPENROUTER_API_KEY": "sk-test-openrouter",
        },
    )


def test_f162_concurrent_two_chats_first_use_providers_mcp_and_lsp(
    tmp_path: Path,
) -> None:
    """Two chats racing on first use of providers, MCP, and LSP succeed cleanly."""
    ws_a = tmp_path / "chat_a"
    ws_b = tmp_path / "chat_b"
    ws_a.mkdir()
    ws_b.mkdir()
    script = f"""
import asyncio
from pathlib import Path
from unittest.mock import patch

from maverick_harness.agent.factory import create_model
from maverick_harness.lsp import get_shared_lsp_manager
from maverick_harness.mcp import McpServerEntry, build_raw_mcp_toolset
from maverick_harness.permissions.policy import build_policy
from maverick_harness.tools.lsp import make_lsp_tool

async def run_chat(name: str, ws: Path, model_spec: str) -> tuple[str, str]:
    def _work() -> tuple[str, str]:
        model = create_model(model_spec)
        policy = build_policy(workspace_root=ws)
        entry = McpServerEntry(
            name=f"srv_{{name}}",
            source="user",
            transport="stdio",
            command="echo",
            args=[name],
            status="ready",
        )
        ts = build_raw_mcp_toolset(
            entry,
            policy_getter=lambda: policy,
            approver_getter=lambda: None,
            readonly_hints={{}},
        )
        mgr = get_shared_lsp_manager(ws, is_docker_sandbox=False)
        tool = make_lsp_tool(mgr, workspace_root=ws)
        assert ts is not None and callable(tool)
        return name, model.model_name
    return await asyncio.to_thread(_work)

async def main() -> None:
    with patch("maverick_harness.agent.factory.fetch_openrouter_context_windows", return_value=0):
        results = await asyncio.gather(
            run_chat("a", Path({str(ws_a)!r}), "anthropic:claude-sonnet-5-5"),
            run_chat("b", Path({str(ws_b)!r}), "openai:gpt-6.1-terra"),
            run_chat("c", Path({str(ws_a)!r}), "ollama:qwen3.5:9b"),
            run_chat("d", Path({str(ws_b)!r}), "openrouter:anthropic/claude-sonnet-4"),
        )
    assert dict(results) == {{
        "a": "claude-sonnet-5-5",
        "b": "gpt-6.1-terra",
        "c": "qwen3.5:9b",
        "d": "anthropic/claude-sonnet-4",
    }}

asyncio.run(main())
"""
    _run_fresh_python(
        script,
        extra_env={
            "OPENAI_API_KEY": "sk-test-openai",
            "ANTHROPIC_API_KEY": "sk-test-anthropic",
            "OPENROUTER_API_KEY": "sk-test-openrouter",
        },
    )
