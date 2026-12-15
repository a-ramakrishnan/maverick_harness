"""Session-scoped MCP server lifecycle manager.

Connects each ready MCP server once per session on the session's event loop,
keeps connections alive across turns, model switches, agent switches, and
delegated subagents, supports live ``add_entries`` after mid-session project
approval, and closes all transports cleanly via ``aclose()``.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Mapping, Sequence
from contextlib import AsyncExitStack, suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Self

from pydantic_ai.mcp import MCPToolset
from pydantic_ai.toolsets import AbstractToolset

from maverick_harness.mcp.approval import ApprovalState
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

McpLiveState = Literal["connected", "skipped", "failed", "pending_approval"]

UNAPPROVED_UNATTENDED_REASON = "Project MCP config not approved; run `mel mcp approve`."
PENDING_APPROVAL_REASON = "Project MCP config awaiting approval."
DECLINED_APPROVAL_REASON = "Project MCP config declined."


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
    order_idx: int
    entry: McpServerEntry
    raw_toolset: MCPToolset[Any]
    eligible_tools: list[Any]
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
        allow_project_servers: bool | None = None,
        project_approval: ApprovalState | None = None,
        interactive_project_approval: bool = False,
        replaced_user_servers: Mapping[str, McpServerEntry] | None = None,
        project_config_path: Path | None = None,
        client_overrides: Mapping[str, Any] | None = None,
    ) -> None:
        self._entries: list[McpServerEntry] = list(entries)
        self._policy: PermissionPolicy = policy
        self._approver: Approver | None = approver
        self._config_errors: list[McpConfigError] = list(config_errors)
        if project_approval is not None:
            self._project_approval: ApprovalState = project_approval
        elif allow_project_servers is True:
            self._project_approval = "approved"
        else:
            self._project_approval = "unknown"
        self._interactive_project_approval = interactive_project_approval
        self._replaced_user_servers: dict[str, McpServerEntry] = (
            dict(replaced_user_servers) if replaced_user_servers is not None else {}
        )
        self._project_config_path: Path | None = project_config_path
        self._client_overrides: dict[str, Any] = (
            dict(client_overrides) if client_overrides is not None else {}
        )
        self._connected: list[_ConnectedServer] = []
        self._statuses_by_idx: dict[int, McpServerStatus] = {}
        self._statuses: list[McpServerStatus] = []
        self._pending_project_entries: list[tuple[int, McpServerEntry]] = []
        self._is_connected = False
        self._is_closed = False

    @classmethod
    def from_config(
        cls,
        config_result: McpConfigLoadResult,
        *,
        policy: PermissionPolicy,
        approver: Approver | None = None,
        allow_project_servers: bool | None = None,
        project_approval: ApprovalState | None = None,
        interactive_project_approval: bool = False,
        client_overrides: Mapping[str, Any] | None = None,
    ) -> McpSession:
        """Create an McpSession from a loaded McpConfigLoadResult."""
        return cls(
            config_result.servers,
            policy=policy,
            approver=approver,
            config_errors=config_result.errors,
            allow_project_servers=allow_project_servers,
            project_approval=project_approval,
            interactive_project_approval=interactive_project_approval,
            replaced_user_servers=config_result.replaced_user_servers,
            project_config_path=config_result.project_config_path,
            client_overrides=client_overrides,
        )

    @property
    def config_errors(self) -> list[McpConfigError]:
        return list(self._config_errors)

    @property
    def project_approval(self) -> ApprovalState:
        return self._project_approval

    @property
    def project_config_path(self) -> Path | None:
        return self._project_config_path

    @property
    def pending_project_entries(self) -> list[McpServerEntry]:
        """Project-config servers held back awaiting user approval."""
        return [entry for _, entry in self._pending_project_entries]

    @property
    def has_pending_project_approval(self) -> bool:
        return bool(self._pending_project_entries)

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

    def _unapproved_state_and_reason(self) -> tuple[McpLiveState, str]:
        if self._project_approval == "declined":
            return "skipped", DECLINED_APPROVAL_REASON
        if self._interactive_project_approval and self._project_approval in {
            "unknown",
            "changed",
        }:
            return "pending_approval", PENDING_APPROVAL_REASON
        return "skipped", UNAPPROVED_UNATTENDED_REASON

    async def _connect_one(
        self, idx: int, entry: McpServerEntry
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

        if entry.tools is not None:
            allow_set = set(entry.tools)
            eligible_tools = [t for t in raw_tools if t.name in allow_set]
        else:
            eligible_tools = list(raw_tools)

        return (idx, entry, raw_toolset, server_stack, eligible_tools)

    def _rebuild_collisions_and_statuses(self) -> None:
        """Recompute collision filtering and ordered status snapshots across live connections."""
        self._connected.sort(key=lambda c: c.order_idx)
        kept_by_server, collisions, _ = resolve_tool_collisions(
            [
                (conn.entry.name, [t.name for t in conn.eligible_tools])
                for conn in self._connected
            ]
        )
        dropped_by_server: dict[str, list[str]] = {}
        for col in collisions:
            logger.warning("%s", col.reason)
            dropped_by_server.setdefault(col.server_name, []).append(col.reason)

        for conn in self._connected:
            kept_unprefixed = kept_by_server.get(conn.entry.name, set())
            surviving_tools = [
                t for t in conn.eligible_tools if t.name in kept_unprefixed
            ]
            prefixed_names = [f"{conn.entry.name}_{t.name}" for t in surviving_tools]
            schemas = [
                extract_mcp_tool_schema(f"{conn.entry.name}_{t.name}", t)
                for t in surviving_tools
            ]
            conn.toolset = wrap_mcp_toolset(
                conn.raw_toolset,
                server_name=conn.entry.name,
                allowed_unprefixed=kept_unprefixed,
                tool_schemas=schemas,
            )
            srv_status = McpServerStatus(
                name=conn.entry.name,
                state="connected",
                source=conn.entry.source,
                transport=conn.entry.transport,
                read_only=conn.entry.read_only,
                runs_on_host=conn.entry.runs_on_host,
                tool_count=len(prefixed_names),
                tools=prefixed_names,
                dropped_tools=dropped_by_server.get(conn.entry.name, []),
            )
            conn.status = srv_status
            self._statuses_by_idx[conn.order_idx] = srv_status

        self._statuses = [
            self._statuses_by_idx[i] for i in sorted(self._statuses_by_idx)
        ]

    async def connect(self) -> None:
        """Connect all eligible ready servers once. Failing servers are recorded and skipped."""
        if self._is_connected or self._is_closed:
            return
        self._is_connected = True

        eligible_entries: list[tuple[int, McpServerEntry]] = []

        for idx, entry in enumerate(self._entries):
            if entry.source == "project" and self._project_approval != "approved":
                state, reason = self._unapproved_state_and_reason()
                # Track pending ready project servers when interactive approval is possible.
                if (
                    self._interactive_project_approval
                    and self._project_approval in {"unknown", "changed"}
                    and entry.status == "ready"
                ):
                    self._pending_project_entries.append((idx, entry))

                # While the project config isn't approved, fall back to any user server it replaced.
                fallback_user = self._replaced_user_servers.get(entry.name)
                if fallback_user is not None:
                    if fallback_user.status == "ready":
                        eligible_entries.append((idx, fallback_user))
                    else:
                        self._statuses_by_idx[idx] = McpServerStatus(
                            name=fallback_user.name,
                            state="skipped",
                            reason=fallback_user.reason,
                            source=fallback_user.source,
                            transport=fallback_user.transport,
                            read_only=fallback_user.read_only,
                            runs_on_host=fallback_user.runs_on_host,
                        )
                    continue

                if entry.status != "ready":
                    self._statuses_by_idx[idx] = McpServerStatus(
                        name=entry.name,
                        state="skipped",
                        reason=entry.reason,
                        source=entry.source,
                        transport=entry.transport,
                        read_only=entry.read_only,
                        runs_on_host=entry.runs_on_host,
                    )
                    continue

                self._statuses_by_idx[idx] = McpServerStatus(
                    name=entry.name,
                    state=state,
                    reason=reason,
                    source=entry.source,
                    transport=entry.transport,
                    read_only=entry.read_only,
                    runs_on_host=entry.runs_on_host,
                )
                continue

            if entry.status != "ready":
                self._statuses_by_idx[idx] = McpServerStatus(
                    name=entry.name,
                    state="skipped",
                    reason=entry.reason,
                    source=entry.source,
                    transport=entry.transport,
                    read_only=entry.read_only,
                    runs_on_host=entry.runs_on_host,
                )
                continue

            eligible_entries.append((idx, entry))

        outcomes = await asyncio.gather(
            *(self._connect_one(idx, entry) for idx, entry in eligible_entries)
        )
        for outcome in outcomes:
            if len(outcome) == 2:
                idx, failed_status = outcome
                self._statuses_by_idx[idx] = failed_status
            else:
                idx, entry, raw_toolset, server_stack, eligible_tools = outcome
                placeholder_status = McpServerStatus(name=entry.name, state="connected")
                placeholder_wrap = wrap_mcp_toolset(
                    raw_toolset,
                    server_name=entry.name,
                    allowed_unprefixed=set(),
                    tool_schemas=[],
                )
                self._connected.append(
                    _ConnectedServer(
                        order_idx=idx,
                        entry=entry,
                        raw_toolset=raw_toolset,
                        eligible_tools=eligible_tools,
                        toolset=placeholder_wrap,
                        exit_stack=server_stack,
                        status=placeholder_status,
                    )
                )

        self._rebuild_collisions_and_statuses()

    async def add_entries(
        self, entries: Sequence[McpServerEntry]
    ) -> list[McpServerStatus]:
        """Connect additional servers into a live session (parallel, same collision rules).

        If a newly added server replaces a fallback user server with the same name,
        the previous connection is closed cleanly before connecting the new server.
        """
        if self._is_closed or not entries:
            return self.status()

        # Map each incoming server to its original config slot when known.
        slot_by_name: dict[str, int] = {
            e.name: idx for idx, e in enumerate(self._entries)
        }
        next_idx = max(self._statuses_by_idx.keys(), default=-1) + 1

        incoming_names = {e.name for e in entries}
        # Remove approved names from pending list and mark approval approved if project entries added.
        self._pending_project_entries = [
            (idx, e)
            for idx, e in self._pending_project_entries
            if e.name not in incoming_names
        ]
        if any(e.source == "project" for e in entries):
            self._project_approval = "approved"

        # Close any existing connection with the same name (e.g. fallback user server).
        remaining: list[_ConnectedServer] = []
        to_close: list[_ConnectedServer] = []
        for conn in self._connected:
            if conn.entry.name in incoming_names:
                to_close.append(conn)
            else:
                remaining.append(conn)
        self._connected = remaining
        for old_conn in to_close:
            with suppress(Exception):
                await old_conn.exit_stack.aclose()

        to_connect: list[tuple[int, McpServerEntry]] = []
        for entry in entries:
            if entry.name in slot_by_name:
                idx = slot_by_name[entry.name]
            else:
                idx = next_idx
                next_idx += 1
                self._entries.append(entry)

            if entry.status != "ready":
                self._statuses_by_idx[idx] = McpServerStatus(
                    name=entry.name,
                    state="skipped",
                    reason=entry.reason,
                    source=entry.source,
                    transport=entry.transport,
                    read_only=entry.read_only,
                    runs_on_host=entry.runs_on_host,
                )
                continue
            to_connect.append((idx, entry))

        outcomes = await asyncio.gather(
            *(self._connect_one(idx, entry) for idx, entry in to_connect)
        )
        for outcome in outcomes:
            if len(outcome) == 2:
                idx, failed_status = outcome
                self._statuses_by_idx[idx] = failed_status
            else:
                idx, entry, raw_toolset, server_stack, eligible_tools = outcome
                placeholder_status = McpServerStatus(name=entry.name, state="connected")
                placeholder_wrap = wrap_mcp_toolset(
                    raw_toolset,
                    server_name=entry.name,
                    allowed_unprefixed=set(),
                    tool_schemas=[],
                )
                self._connected.append(
                    _ConnectedServer(
                        order_idx=idx,
                        entry=entry,
                        raw_toolset=raw_toolset,
                        eligible_tools=eligible_tools,
                        toolset=placeholder_wrap,
                        exit_stack=server_stack,
                        status=placeholder_status,
                    )
                )

        self._rebuild_collisions_and_statuses()
        return self.status()

    def decline_pending_project_servers(self) -> list[McpServerStatus]:
        """Mark pending project servers as declined without connecting them."""
        self._project_approval = "declined"
        pending_slots = {idx for idx, _ in self._pending_project_entries}
        self._pending_project_entries.clear()
        for idx in pending_slots:
            cur = self._statuses_by_idx.get(idx)
            if cur is not None and cur.state == "pending_approval":
                self._statuses_by_idx[idx] = McpServerStatus(
                    name=cur.name,
                    state="skipped",
                    reason=DECLINED_APPROVAL_REASON,
                    source=cur.source,
                    transport=cur.transport,
                    read_only=cur.read_only,
                    runs_on_host=cur.runs_on_host,
                )
        self._statuses = [
            self._statuses_by_idx[i] for i in sorted(self._statuses_by_idx)
        ]
        return self.status()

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
        elif st.state == "pending_approval":
            reason = st.reason or PENDING_APPROVAL_REASON
            lines.append(f"- {st.name}: awaiting approval — {reason}{host_note}")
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
