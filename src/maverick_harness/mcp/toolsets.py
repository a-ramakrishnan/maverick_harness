"""MCP toolset construction, permission gating, result formatting, and collision resolution."""

from __future__ import annotations

import json
import logging
import os
import sys
from collections.abc import Callable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fastmcp.client.transports import (
    SSETransport,
    StdioTransport,
    StreamableHttpTransport,
)
from pydantic_ai import RunContext
from pydantic_ai.mcp import CallToolFunc, MCPToolset
from pydantic_ai.messages import BinaryContent
from pydantic_ai.toolsets import AbstractToolset
from pydantic_ai.toolsets.wrapper import WrapperToolset

from maverick_harness.mcp.config import McpServerEntry
from maverick_harness.permissions.gate import Approver, _check_permission_async
from maverick_harness.permissions.policy import Decision, PermissionPolicy

logger = logging.getLogger(__name__)

BUILTIN_TOOL_NAMES: frozenset[str] = frozenset(
    {
        "read_file",
        "write_file",
        "edit_file",
        "glob_files",
        "grep_search",
        "run_bash",
        "load_skill",
        "recall_output",
        "delegate_task",
    }
)

MAX_RECOMMENDED_MCP_TOOLS: int = 128


@dataclass(frozen=True)
class ToolCollision:
    """Record of an MCP tool dropped because its prefixed name collided."""

    tool_name: str
    server_name: str
    reason: str


@dataclass
class SchemaAwareToolset(WrapperToolset[Any]):
    """WrapperToolset carrying pre-extracted JSON schemas for synchronous overhead measurement."""

    tool_schemas: list[dict[str, Any]] = field(default_factory=list)


def extract_toolset_schemas(
    toolsets: Sequence[AbstractToolset[Any]] | None,
) -> list[dict[str, Any]]:
    """Collect tool schemas exposed by any SchemaAwareToolset in ``toolsets``."""
    if not toolsets:
        return []
    schemas: list[dict[str, Any]] = []
    for ts in toolsets:
        if isinstance(ts, SchemaAwareToolset):
            schemas.extend(ts.tool_schemas)
    return schemas


def _format_byte_size(num_bytes: int) -> str:
    if num_bytes >= 1024:
        kb = max(1, round(num_bytes / 1024))
        return f"{kb} KB"
    return f"{num_bytes} B"


def _format_binary_placeholder(media_type: str, size_bytes: int) -> str:
    clean_media = media_type.strip() if media_type else "application/octet-stream"
    return f"[{clean_media}, {_format_byte_size(size_bytes)} omitted]"


def format_mcp_tool_result(result: Any) -> str:
    """Convert any MCP tool result (text, dict, list, binary/image) into a string for Mel."""
    if result is None:
        return ""
    if isinstance(result, str):
        return result
    if isinstance(result, BinaryContent):
        return _format_binary_placeholder(
            getattr(result, "media_type", "application/octet-stream"),
            len(result.data),
        )
    if isinstance(result, (bytes, bytearray)):
        return _format_binary_placeholder("application/octet-stream", len(result))
    if isinstance(result, dict):
        return json.dumps(result, ensure_ascii=False)
    if isinstance(result, (list, tuple)):
        if any(isinstance(item, (BinaryContent, bytes, bytearray)) for item in result):
            return "\n".join(format_mcp_tool_result(item) for item in result)
        return json.dumps(list(result), ensure_ascii=False)
    return str(result)


def resolve_tool_collisions(
    server_tools: Sequence[tuple[str, Sequence[str]]],
    *,
    builtin_names: AbstractSet[str] = BUILTIN_TOOL_NAMES,
    max_recommended_tools: int = MAX_RECOMMENDED_MCP_TOOLS,
) -> tuple[dict[str, set[str]], list[ToolCollision], list[str]]:
    """Compute final prefixed tool names, dropping collisions with built-ins or earlier servers.

    Returns ``(kept_unprefixed_by_server, collisions, final_prefixed_names)``.
    Logs a warning if the total surviving MCP tools exceed ``max_recommended_tools``.
    """
    kept_by_server: dict[str, set[str]] = {}
    collisions: list[ToolCollision] = []
    final_prefixed: list[str] = []
    claimed_by: dict[str, str] = {}

    for server_name, raw_names in server_tools:
        kept = kept_by_server.setdefault(server_name, set())
        for raw_name in raw_names:
            prefixed = f"{server_name}_{raw_name}"
            if prefixed in builtin_names:
                collisions.append(
                    ToolCollision(
                        tool_name=prefixed,
                        server_name=server_name,
                        reason=f"Tool '{prefixed}' collides with built-in Mel tool.",
                    )
                )
                continue
            if prefixed in claimed_by:
                other = claimed_by[prefixed]
                collisions.append(
                    ToolCollision(
                        tool_name=prefixed,
                        server_name=server_name,
                        reason=f"Tool '{prefixed}' collides with server '{other}'.",
                    )
                )
                continue
            kept.add(raw_name)
            claimed_by[prefixed] = server_name
            final_prefixed.append(prefixed)

    if len(final_prefixed) > max_recommended_tools:
        logger.warning(
            "Connected MCP servers expose %d tools (recommended ceiling: %d). "
            "Use the per-server 'tools' allow list in mcp.json to narrow exposed tools.",
            len(final_prefixed),
            max_recommended_tools,
        )

    return kept_by_server, collisions, final_prefixed


def extract_mcp_tool_readonly_hint(mcp_tool: Any) -> bool:
    """Return True iff the MCP tool carries a truthy read-only hint annotation."""
    ann = getattr(mcp_tool, "annotations", None)
    if ann is None:
        return False
    if hasattr(ann, "read_only_hint"):
        return bool(getattr(ann, "read_only_hint", False))
    return bool(getattr(ann, "readOnlyHint", False))


def extract_mcp_tool_schema(prefixed_name: str, mcp_tool: Any) -> dict[str, Any]:
    """Build a normalized tool schema dict matching CodingAgent.measured_overhead_tokens."""
    if hasattr(mcp_tool, "input_schema"):
        input_schema = getattr(mcp_tool, "input_schema", None)
    else:
        input_schema = getattr(mcp_tool, "inputSchema", None)
    return {
        "name": prefixed_name,
        "description": getattr(mcp_tool, "description", "") or "",
        "parameters": input_schema if isinstance(input_schema, dict) else {},
    }


def _stdio_log_file() -> Path | None:
    """Return os.devnull when sys.stderr lacks a real OS file descriptor."""
    try:
        sys.stderr.fileno()
    except (AttributeError, OSError, ValueError):
        return Path(os.devnull)
    return None


def _build_transport(entry: McpServerEntry) -> Any:
    if entry.transport == "stdio":
        if not entry.command:
            raise ValueError(f"MCP server '{entry.name}' has no stdio command.")
        # Keep MCP SDK's safe default environment (PATH, HOME, etc.) plus entry.env only.
        # keep_alive=False ensures exiting the session's AsyncExitStack terminates the process.
        return StdioTransport(
            command=entry.command,
            args=list(entry.args),
            env=dict(entry.env) if entry.env else None,
            cwd=entry.cwd,
            keep_alive=False,
            log_file=_stdio_log_file(),
        )
    if entry.transport == "sse":
        if not entry.url:
            raise ValueError(f"MCP server '{entry.name}' has no SSE URL.")
        return SSETransport(
            url=entry.url,
            headers=dict(entry.headers) if entry.headers else None,
            sse_read_timeout=entry.timeout,
        )
    if entry.transport == "http":
        if not entry.url:
            raise ValueError(f"MCP server '{entry.name}' has no HTTP URL.")
        return StreamableHttpTransport(
            url=entry.url,
            headers=dict(entry.headers) if entry.headers else None,
        )
    raise ValueError(
        f"Unsupported MCP transport {entry.transport!r} for server '{entry.name}'."
    )


def build_raw_mcp_toolset(
    entry: McpServerEntry,
    *,
    policy_getter: Callable[[], PermissionPolicy],
    approver_getter: Callable[[], Approver | None],
    readonly_hints: Mapping[str, bool],
    client_override: Any | None = None,
) -> MCPToolset[Any]:
    """Construct an unconnected MCPToolset with permission gating and result formatting."""
    if entry.status != "ready":
        raise ValueError(
            f"Cannot build toolset for non-ready server '{entry.name}': {entry.reason}"
        )

    client = client_override if client_override is not None else _build_transport(entry)

    async def _process_tool_call(
        ctx: RunContext[Any],
        call_tool: CallToolFunc,
        name: str,
        tool_args: dict[str, Any],
    ) -> str:
        del ctx
        prefixed_name = f"{entry.name}_{name}"
        policy = policy_getter()
        approver = approver_getter()
        trusted_readonly = entry.trust == "read_only_hints" and bool(
            readonly_hints.get(name, False)
        )

        if trusted_readonly:
            result = policy.evaluate_detailed(prefixed_name, tool_args)
            if result.decision is Decision.DENY:
                return f"Permission denied for '{prefixed_name}': {result.reason}"
            if result.decision is Decision.ASK and result.source != "mode":
                denied = await _check_permission_async(
                    prefixed_name,
                    tool_args,
                    policy,
                    approver,
                    precomputed=result,
                )
                if denied is not None:
                    return denied
        else:
            denied = await _check_permission_async(
                prefixed_name, tool_args, policy, approver
            )
            if denied is not None:
                return denied

        try:
            raw_result = await call_tool(name, tool_args, metadata=None)
        except Exception as exc:  # noqa: BLE001
            return f"Error calling MCP tool '{prefixed_name}': {exc}"
        return format_mcp_tool_result(raw_result)

    return MCPToolset(
        client,
        id=entry.name,
        tool_error_behavior="failed",
        process_tool_call=_process_tool_call,
        init_timeout=entry.timeout,
        read_timeout=entry.timeout,
        cache_tools=True,
    )


def wrap_mcp_toolset(
    raw_toolset: MCPToolset[Any],
    *,
    server_name: str,
    allowed_unprefixed: AbstractSet[str],
    tool_schemas: list[dict[str, Any]],
) -> SchemaAwareToolset:
    """Filter to surviving unprefixed tool names, apply `<server>_` prefix, and attach schemas."""
    allowed_frozen = frozenset(allowed_unprefixed)
    filtered = raw_toolset.filtered(
        lambda _ctx, tool_def: tool_def.name in allowed_frozen
    )
    prefixed = filtered.prefixed(server_name)
    return SchemaAwareToolset(wrapped=prefixed, tool_schemas=list(tool_schemas))
