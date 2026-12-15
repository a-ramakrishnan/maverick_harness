"""In-process MCP fixture server and counting transport for Phase 2 tests (no network)."""

from __future__ import annotations

import base64
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastmcp.client.transports import FastMCPTransport
from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ImageContent, ToolAnnotations


class CountingFastMCPTransport(FastMCPTransport):
    """FastMCPTransport subclass that counts how many sessions (initialize handshakes) open."""

    def __init__(self, mcp: Any) -> None:
        super().__init__(mcp)
        self.init_count: int = 0

    @asynccontextmanager
    async def connect_session(self, **session_kwargs: Any) -> AsyncIterator[Any]:
        self.init_count += 1
        async with super().connect_session(**session_kwargs) as session:
            yield session


def make_fixture_mcp_server(
    name: str = "demo",
) -> tuple[MCPServer, CountingFastMCPTransport]:
    """Build an in-process MCPServer exposing text, dict, list, binary, large, and error tools."""
    srv = MCPServer(name)

    @srv.tool(annotations=ToolAnnotations(read_only_hint=True))
    def ping(text: str) -> str:
        """Return a simple pong response with the given text."""
        return f"pong:{text}"

    @srv.tool(annotations=ToolAnnotations(read_only_hint=False))
    def mutate(value: str) -> str:
        """Simulate a mutating tool call."""
        return f"mutated:{value}"

    @srv.tool(annotations=ToolAnnotations(read_only_hint=True))
    def json_dict(key: str) -> dict[str, Any]:
        """Return a structured dictionary result."""
        return {"key": key, "ok": True, "count": 3}

    @srv.tool(annotations=ToolAnnotations(read_only_hint=True))
    def json_list(count: int = 3) -> list[int]:
        """Return a JSON list of integers."""
        return list(range(count))

    @srv.tool(annotations=ToolAnnotations(read_only_hint=True))
    def binary_image(size_bytes: int = 12_288) -> ImageContent:
        """Return binary image content of the requested byte size."""
        payload = base64.b64encode(
            b"\x89PNG" + b"\x00" * max(0, size_bytes - 4)
        ).decode("ascii")
        return ImageContent(type="image", data=payload, mime_type="image/png")

    @srv.tool(annotations=ToolAnnotations(read_only_hint=True))
    def big_output(num_lines: int = 750) -> str:
        """Return a ~50 KB multi-line output with a needle near the middle."""
        lines: list[str] = []
        mid = num_lines // 2
        for i in range(1, num_lines + 1):
            marker = "MCP-NEEDLE-4242" if i == mid else ("z" * 56)
            lines.append(f"mcp-line-{i:04d}: {marker}")
        return "\n".join(lines)

    @srv.tool(annotations=ToolAnnotations(read_only_hint=True))
    def boom(message: str = "synthetic mcp failure") -> str:
        """Always raise an error to verify error-to-text recovery."""
        raise ToolError(message)

    return srv, CountingFastMCPTransport(srv)


def make_collision_mcp_server(
    name: str, tool_names: list[str]
) -> tuple[MCPServer, CountingFastMCPTransport]:
    """Build an in-process MCPServer with custom tool names (for collision / count tests)."""
    srv = MCPServer(name)

    for tname in tool_names:

        def _make_fn(captured: str) -> Any:
            def _fn(arg: str = "") -> str:
                return f"{name}:{captured}:{arg}"

            _fn.__name__ = captured
            return _fn

        srv.tool(name=tname)(_make_fn(tname))

    return srv, CountingFastMCPTransport(srv)
