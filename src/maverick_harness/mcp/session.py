"""Session-scoped MCP server lifecycle manager.

Connects each ready MCP server once per session on the session's event loop,
keeps connections alive across turns, model switches, agent switches, and
delegated subagents, and closes all transports cleanly via ``aclose()``.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Mapping, Sequence
from contextlib import AsyncExitStack, suppress
from dataclasses import dataclass, field
from typing import Any, Literal, Self

from pydantic_ai.mcp import MCPToolset
from pydantic_ai.toolsets import AbstractToolset

from maverick_harness.mcp.config import (
    McpConfigError,
    McpConfigLoadResult,
    McpServerEntry,
    McpServerSource,
    McpTransportKind,
)
from maverick_harness.mcp.toolsets import (
    SchemaAwareToolset,
    build_raw_mcp_toolset,
    extract_mcp_tool_readonly_hint,
    extract_mcp_tool_schema,
    resolve_tool_collisions,
    wrap_mcp_toolset,
)
from maverick_harness.permissions.gate import Approver
from maverick_harness.permissions.policy import PermissionPolicy

logger = logging.getLogger(__name__)

McpLiveState = Literal["connected", "skipped", "failed"]


@dataclass
class McpServerStatus:
    """Live runtime status of one configured MCP server."""

    name: str
    state: McpLiveState
    reason: str = ""
    source: McpServerSource = "user"
    transport: McpTransportKind | None = None
    read_only: bool = False
    runs_on_host: bool = False
    tool_count: int = 0
    tools: list[str] = field(default_factory=list)
    dropped_tools: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "state": self.state,
            "reason": self.reason,
            "source": self.source,
            "transport": self.transport,
            "read_only": self.read_only,
            "runs_on_host": self.runs_on_host,
            "tool_count": self.tool_count,
            "tools": list(self.tools),
            "dropped_tools": list(self.dropped_tools),
        }


@dataclass
class _ConnectedServer:
    entry: McpServerEntry
    raw_toolset: MCPToolset[Any]
    toolset: SchemaAwareToolset
    exit_stack: AsyncExitStack
    status: McpServerStatus


class McpSession:
    """Owns live MCP toolset connections for a single Mel session."""

    def __init__(
        self,
        entries: Sequence[McpServerEntry],
        *,
        policy: PermissionPolicy,
        approver: Approver | None = None,
        config_errors: Sequence[McpConfigError] = (),
        allow_project_servers: bool = False,
        client_overrides: Mapping[str, Any] | None = None,
    ) -> None:
        self._entries: list[McpServerEntry] = list(entries)
        self._policy: PermissionPolicy = policy
        self._approver: Approver | None = approver
        self._config_errors: list[McpConfigError] = list(config_errors)
        self._allow_project_servers = allow_project_servers
        self._client_overrides: dict[str, Any] = (
            dict(client_overrides) if client_overrides is not None else {}
        )
        self._connected: list[_ConnectedServer] = []
        self._statuses: list[McpServerStatus] = []
        self._is_connected = False
        self._is_closed = False

    @classmethod
    def from_config(
        cls,
        config_result: McpConfigLoadResult,
        *,
        policy: PermissionPolicy,
        approver: Approver | None = None,
        allow_project_servers: bool = False,
        client_overrides: Mapping[str, Any] | None = None,
    ) -> McpSession:
        """Create an McpSession from a loaded McpConfigLoadResult."""
        return cls(
            config_result.servers,
            policy=policy,
            approver=approver,
            config_errors=config_result.errors,
            allow_project_servers=allow_project_servers,
            client_overrides=client_overrides,
        )

    @property
    def config_errors(self) -> list[McpConfigError]:
        return list(self._config_errors)

    def set_policy(self, policy: PermissionPolicy) -> None:
        """Update the active PermissionPolicy used by live MCP tool hooks."""
        self._policy = policy

    def set_approver(self, approver: Approver | None) -> None:
        """Update the active Approver used by live MCP tool hooks."""
        self._approver = approver

    def _get_policy(self) -> PermissionPolicy:
        return self._policy

    def _get_approver(self) -> Approver | None:
        return self._approver

    async def __aenter__(self) -> Self:
        await self.connect()
        return self

    async def __aexit__(self, *args: object) -> None:
        await self.aclose()

    async def connect(self) -> None:
        """Connect all eligible ready servers once. Failing servers are recorded and skipped."""
        if self._is_connected or self._is_closed:
            return
        self._is_connected = True

        # Preserve config order in self._statuses via index placeholders.
        statuses_by_idx: dict[int, McpServerStatus] = {}
        eligible_entries: list[tuple[int, McpServerEntry]] = []

        for idx, entry in enumerate(self._entries):
            if entry.status != "ready":
                statuses_by_idx[idx] = McpServerStatus(
                    name=entry.name,
                    state="skipped",
                    reason=entry.reason,
                    source=entry.source,
                    transport=entry.transport,
                    read_only=entry.read_only,
                    runs_on_host=entry.runs_on_host,
                )
                continue

            if entry.source == "project" and not self._allow_project_servers:
                statuses_by_idx[idx] = McpServerStatus(
                    name=entry.name,
                    state="skipped",
                    reason="Project MCP config is not approved yet.",
                    source=entry.source,
                    transport=entry.transport,
                    read_only=entry.read_only,
                    runs_on_host=entry.runs_on_host,
                )
                continue

            eligible_entries.append((idx, entry))

        async def _connect_one(
            idx: int, entry: McpServerEntry
        ) -> (
            tuple[int, McpServerEntry, MCPToolset[Any], AsyncExitStack, list[Any]]
            | tuple[int, McpServerStatus]
        ):
            readonly_hints: dict[str, bool] = {}
            override = self._client_overrides.get(entry.name)
            server_stack = AsyncExitStack()
            try:
                raw_toolset = build_raw_mcp_toolset(
                    entry,
                    policy_getter=self._get_policy,
                    approver_getter=self._get_approver,
                    readonly_hints=readonly_hints,
                    client_override=override,
                )
                await server_stack.enter_async_context(raw_toolset)
                raw_tools = await raw_toolset.list_tools()
            except Exception as exc:  # noqa: BLE001
                with suppress(Exception):
                    await server_stack.aclose()
                reason = f"Failed to connect: {exc}"
                logger.warning("MCP server '%s' failed to start: %s", entry.name, exc)
                return (
                    idx,
                    McpServerStatus(
                        name=entry.name,
                        state="failed",
                        reason=reason,
                        source=entry.source,
                        transport=entry.transport,
                        read_only=entry.read_only,
                        runs_on_host=entry.runs_on_host,
                    ),
                )

            for tool in raw_tools:
                readonly_hints[tool.name] = extract_mcp_tool_readonly_hint(tool)

            # Apply per-server tools allow list before collision resolution.
            if entry.tools is not None:
                allow_set = set(entry.tools)
                eligible_tools = [t for t in raw_tools if t.name in allow_set]
            else:
                eligible_tools = list(raw_tools)

            return (idx, entry, raw_toolset, server_stack, eligible_tools)

        # Connect all eligible servers concurrently; gather preserves config order.
        outcomes = await asyncio.gather(
            *(_connect_one(idx, entry) for idx, entry in eligible_entries)
        )
        pending_connected: list[
            tuple[int, McpServerEntry, MCPToolset[Any], AsyncExitStack, list[Any]]
        ] = []
        for outcome in outcomes:
            if len(outcome) == 2:
                idx, failed_status = outcome
                statuses_by_idx[idx] = failed_status
            else:
                pending_connected.append(outcome)

        # Resolve tool-name collisions across all connected servers + built-ins.
        kept_by_server, collisions, _ = resolve_tool_collisions(
            [
                (entry.name, [t.name for t in eligible_tools])
                for _, entry, _, _, eligible_tools in pending_connected
            ]
        )
        dropped_by_server: dict[str, list[str]] = {}
        for col in collisions:
            logger.warning("%s", col.reason)
            dropped_by_server.setdefault(col.server_name, []).append(col.reason)

        for idx, entry, raw_toolset, server_stack, eligible_tools in pending_connected:
            kept_unprefixed = kept_by_server.get(entry.name, set())
            surviving_tools = [t for t in eligible_tools if t.name in kept_unprefixed]
            prefixed_names = [f"{entry.name}_{t.name}" for t in surviving_tools]
            schemas = [
                extract_mcp_tool_schema(f"{entry.name}_{t.name}", t)
                for t in surviving_tools
            ]
            wrapped = wrap_mcp_toolset(
                raw_toolset,
                server_name=entry.name,
                allowed_unprefixed=kept_unprefixed,
                tool_schemas=schemas,
            )
            srv_status = McpServerStatus(
                name=entry.name,
                state="connected",
                source=entry.source,
                transport=entry.transport,
                read_only=entry.read_only,
                runs_on_host=entry.runs_on_host,
                tool_count=len(prefixed_names),
                tools=prefixed_names,
                dropped_tools=dropped_by_server.get(entry.name, []),
            )
            statuses_by_idx[idx] = srv_status
            self._connected.append(
                _ConnectedServer(
                    entry=entry,
                    raw_toolset=raw_toolset,
                    toolset=wrapped,
                    exit_stack=server_stack,
                    status=srv_status,
                )
            )

        self._statuses = [
            statuses_by_idx[i]
            for i in range(len(self._entries))
            if i in statuses_by_idx
        ]

    def toolsets_for(self, *, read_only: bool) -> list[AbstractToolset[Any]]:
        """Return live wrapped toolsets visible to an agent (read-only agents get read_only servers only)."""
        if self._is_closed:
            return []
        if read_only:
            return [c.toolset for c in self._connected if c.entry.read_only]
        return [c.toolset for c in self._connected]

    def status(self) -> list[McpServerStatus]:
        """Return the status list for all configured servers in config order."""
        return list(self._statuses)

    async def aclose(self) -> None:
        """Close all live MCP server connections cleanly. Safe to call multiple times."""
        if self._is_closed:
            return
        self._is_closed = True
        connected = list(self._connected)
        self._connected.clear()
        for conn in reversed(connected):
            with suppress(Exception):
                await conn.exit_stack.aclose()


def format_mcp_status(
    statuses: Sequence[McpServerStatus],
    sandbox_type: str = "local",
    *,
    include_tools: bool = False,
) -> list[str]:
    """Format MCP server statuses as plain text lines shared by CLI, TUI, ACP, and doctor."""
    lines: list[str] = []
    is_docker = sandbox_type == "docker"
    for st in statuses:
        host_note = " (runs on this machine)" if (is_docker and st.runs_on_host) else ""
        if st.state == "connected":
            noun = "tool" if st.tool_count == 1 else "tools"
            lines.append(f"- {st.name}: connected ({st.tool_count} {noun}){host_note}")
        elif st.state == "skipped":
            reason = st.reason or "skipped"
            lines.append(f"- {st.name}: skipped — {reason}{host_note}")
        else:
            reason = st.reason or "failed"
            lines.append(f"- {st.name}: failed — {reason}{host_note}")

        if st.dropped_tools:
            lines.append(f"  dropped: {'; '.join(st.dropped_tools)}")
        if include_tools and st.state == "connected":
            tools_text = ", ".join(st.tools) if st.tools else "(none)"
            lines.append(f"  tools: {tools_text}")
    return lines
