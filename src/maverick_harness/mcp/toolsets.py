"""MCP toolset construction, permission gating, result formatting, and collision resolution."""

from __future__ import annotations

import json
import logging
import os
import sys
from collections.abc import Callable, Collection, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pydantic_ai import RunContext
from pydantic_ai.messages import BinaryContent
from pydantic_ai.toolsets import AbstractToolset, ToolsetTool
from pydantic_ai.toolsets.wrapper import WrapperToolset

if TYPE_CHECKING:
    from pydantic_ai.mcp import CallToolFunc, MCPToolset

from maverick_harness.mcp.config import McpServerEntry
from maverick_harness.permissions.gate import Approver, _check_permission_async
from maverick_harness.permissions.policy import PermissionPolicy
from maverick_harness.permissions.risk import BUILTIN_TOOL_RISK, RiskClass

logger = logging.getLogger(__name__)

BUILTIN_TOOL_NAMES: frozenset[str] = frozenset(BUILTIN_TOOL_RISK.keys())

MAX_RECOMMENDED_MCP_TOOLS: int = 128


@dataclass(frozen=True)
class ToolCollision:
    """Record of an MCP tool dropped because its prefixed name collided."""

    tool_name: str
    server_name: str
    reason: str


@dataclass
class SchemaAwareToolset(WrapperToolset[Any]):
    """WrapperToolset carrying pre-extracted JSON schemas in deterministic sorted order."""

    tool_schemas: list[dict[str, Any]] = field(default_factory=list)
    server_name: str = ""

    async def get_tools(self, ctx: RunContext[Any]) -> dict[str, ToolsetTool[Any]]:
        tools = await self.wrapped.get_tools(ctx)
        return dict(sorted(tools.items(), key=lambda kv: kv[0]))


def filter_toolsets_by_names(
    toolsets: Sequence[AbstractToolset[Any]] | None,
    allowed_tools: Collection[str] | None,
) -> list[AbstractToolset[Any]]:
    """Narrow MCP / external toolsets to tool names listed in ``allowed_tools`` (F62).

    When ``allowed_tools`` is ``None``, returns ``list(toolsets)`` unchanged.
    Otherwise preserves ``SchemaAwareToolset`` schema filtering so M18 prefix
    fingerprints and overhead measurements reflect the narrowed MCP tool list.
    """
    if not toolsets:
        return []
    if allowed_tools is None:
        return list(toolsets)
    allowed_set = frozenset(allowed_tools)

    def _keep(_ctx: RunContext[Any], tool_def: Any) -> bool:
        return getattr(tool_def, "name", "") in allowed_set

    filtered: list[AbstractToolset[Any]] = []
    for ts in toolsets:
        if isinstance(ts, SchemaAwareToolset):
            kept_schemas = [
                s for s in ts.tool_schemas if str(s.get("name", "")) in allowed_set
            ]
            filtered.append(
                SchemaAwareToolset(
                    wrapped=ts.wrapped.filtered(_keep),
                    tool_schemas=kept_schemas,
                    server_name=ts.server_name,
                )
            )
        else:
            filtered.append(ts.filtered(_keep))
    return filtered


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


def resolve_mcp_tool_risk(
    entry: McpServerEntry,
    unprefixed_name: str,
    *,
    has_readonly_hint: bool = False,
) -> RiskClass:
    """Resolve an MCP tool's RiskClass using the Phase 4 precedence order.

    1. Explicit per-tool entry under ``entry.risk_tools``.
    2. ``RiskClass.READ`` when ``entry.trust == "read_only_hints"`` and the tool is hinted read-only.
    3. Server-level ``entry.risk_default`` (from ``risk`` string or ``risk.default``).
    4. ``RiskClass.EXTERNAL`` fallback.
    """
    explicit = entry.risk_tools.get(unprefixed_name)
    if explicit is not None:
        return explicit
    if entry.trust == "read_only_hints" and has_readonly_hint:
        return RiskClass.READ
    if entry.risk_default is not None:
        return entry.risk_default
    return RiskClass.EXTERNAL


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
        from fastmcp.client.transports import StdioTransport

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
        from fastmcp.client.transports import SSETransport

        return SSETransport(
            url=entry.url,
            headers=dict(entry.headers) if entry.headers else None,
            sse_read_timeout=entry.timeout,
        )
    if entry.transport == "http":
        if not entry.url:
            raise ValueError(f"MCP server '{entry.name}' has no HTTP URL.")
        from fastmcp.client.transports import StreamableHttpTransport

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
    tool_risks: Mapping[str, RiskClass] | None = None,
    always_ask_tools: AbstractSet[str] | None = None,
    client_override: Any | None = None,
) -> MCPToolset[Any]:
    """Construct an unconnected MCPToolset with permission gating and result formatting."""
    if entry.status != "ready":
        raise ValueError(
            f"Cannot build toolset for non-ready server '{entry.name}': {entry.reason}"
        )

    client = client_override if client_override is not None else _build_transport(entry)
    entry_always_ask = frozenset(entry.always_ask)

    async def _process_tool_call(
        ctx: RunContext[Any],
        call_tool: CallToolFunc,
        name: str,
        tool_args: dict[str, Any],
    ) -> str:
        call_id = str(getattr(ctx, "tool_call_id", "") or "")
        prefixed_name = f"{entry.name}_{name}"
        policy = policy_getter()
        approver = approver_getter()

        risk = (
            tool_risks[prefixed_name]
            if (tool_risks is not None and prefixed_name in tool_risks)
            else resolve_mcp_tool_risk(
                entry,
                name,
                has_readonly_hint=bool(readonly_hints.get(name, False)),
            )
        )
        is_always_ask = (
            always_ask_tools is not None and prefixed_name in always_ask_tools
        ) or (name in entry_always_ask)

        # Register the tool's risk class and always_ask flag on the live policy just before
        # evaluating, so replaced policies (Zed switch, reopened Web UI, subagents) stay current.
        if prefixed_name not in BUILTIN_TOOL_RISK:
            policy.risk_registry.register(
                prefixed_name,
                risk,
                always_ask=(
                    is_always_ask or policy.risk_registry.is_always_ask(prefixed_name)
                ),
            )

        denied = await _check_permission_async(
            prefixed_name, tool_args, policy, approver, tool_call_id=call_id
        )
        if denied is not None:
            return denied

        try:
            raw_result = await call_tool(name, tool_args, metadata=None)
        except Exception as exc:  # noqa: BLE001
            return f"Error calling MCP tool '{prefixed_name}': {exc}"
        return format_mcp_tool_result(raw_result)

    from pydantic_ai.mcp import MCPToolset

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
    sorted_schemas = sorted(tool_schemas, key=lambda s: str(s.get("name", "")))
    return SchemaAwareToolset(
        wrapped=prefixed,
        tool_schemas=sorted_schemas,
        server_name=server_name,
    )
