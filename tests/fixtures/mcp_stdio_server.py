"""Minimal real stdio MCP fixture server for Phase 2 subprocess & env-safety tests."""

from __future__ import annotations

import os

from mcp.server import MCPServer
from mcp.types import ToolAnnotations

server = MCPServer("stdio_fixture")


@server.tool(annotations=ToolAnnotations(read_only_hint=True))
def echo_env(var_name: str) -> str:
    """Return the value of an environment variable, or '<unset>' if absent."""
    return os.environ.get(var_name, "<unset>")


@server.tool(annotations=ToolAnnotations(read_only_hint=True))
def get_pid() -> str:
    """Return this stdio MCP server process's OS PID."""
    return str(os.getpid())


@server.tool(annotations=ToolAnnotations(read_only_hint=True))
def ping(text: str) -> str:
    """Echo text back over stdio."""
    return f"stdio-pong:{text}"


if __name__ == "__main__":
    server.run(transport="stdio")
