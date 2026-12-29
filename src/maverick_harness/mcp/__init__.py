"""MCP (Model Context Protocol) client configuration and integration."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

from maverick_harness.mcp.approval import (
    APPROVAL_MISMATCH_DETAIL,
    DYNAMIC_RUNNER_PROGRAMS,
    REPO_CODE_WARNING,
    ApprovalDecision,
    ApprovalFingerprintMismatchError,
    ApprovalState,
    ProjectApprovalSummary,
    ProjectMcpFingerprint,
    RawServerPromptInfo,
    approval_state,
    approval_state_for_config,
    build_project_approval_summary,
    compute_project_mcp_fingerprint,
    default_mcp_approvals_path,
    is_sensitive_env_var,
    list_project_approvals,
    record_project_approval,
    revoke_project_approval,
)
from maverick_harness.mcp.config import (
    DEFAULT_MCP_TIMEOUT,
    VALID_RISK_VALUES,
    VALID_TRUST_VALUES,
    McpConfigError,
    McpConfigLoadResult,
    McpConfigStatus,
    McpServerEntry,
    McpServerSource,
    McpTransportKind,
    McpTrustMode,
    clean_acp_server_name,
    config_file_sha256,
    convert_acp_mcp_servers,
    default_user_mcp_config_path,
    format_mcp_config_warnings,
    load_mcp_config,
    merge_mcp_config_with_acp,
    parse_mcp_server_entry,
    project_mcp_config_path,
    resolve_mcp_config,
)

if TYPE_CHECKING:
    from maverick_harness.mcp.session import (
        McpLiveState,
        McpServerStatus,
        McpSession,
        format_mcp_status,
    )
    from maverick_harness.mcp.toolsets import (
        BUILTIN_TOOL_NAMES,
        MAX_RECOMMENDED_MCP_TOOLS,
        SchemaAwareToolset,
        ToolCollision,
        build_raw_mcp_toolset,
        extract_toolset_schemas,
        format_mcp_tool_result,
        resolve_mcp_tool_risk,
        resolve_tool_collisions,
        wrap_mcp_toolset,
    )

_LAZY_EXPORTS: dict[str, str] = {
    "McpLiveState": "maverick_harness.mcp.session",
    "McpServerStatus": "maverick_harness.mcp.session",
    "McpSession": "maverick_harness.mcp.session",
    "format_mcp_status": "maverick_harness.mcp.session",
    "BUILTIN_TOOL_NAMES": "maverick_harness.mcp.toolsets",
    "MAX_RECOMMENDED_MCP_TOOLS": "maverick_harness.mcp.toolsets",
    "SchemaAwareToolset": "maverick_harness.mcp.toolsets",
    "ToolCollision": "maverick_harness.mcp.toolsets",
    "build_raw_mcp_toolset": "maverick_harness.mcp.toolsets",
    "extract_toolset_schemas": "maverick_harness.mcp.toolsets",
    "format_mcp_tool_result": "maverick_harness.mcp.toolsets",
    "resolve_mcp_tool_risk": "maverick_harness.mcp.toolsets",
    "resolve_tool_collisions": "maverick_harness.mcp.toolsets",
    "wrap_mcp_toolset": "maverick_harness.mcp.toolsets",
}


def __getattr__(name: str) -> Any:
    module_name = _LAZY_EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod = import_module(module_name)
    val = getattr(mod, name)
    globals()[name] = val
    return val


__all__ = [
    "APPROVAL_MISMATCH_DETAIL",
    "BUILTIN_TOOL_NAMES",
    "DEFAULT_MCP_TIMEOUT",
    "DYNAMIC_RUNNER_PROGRAMS",
    "MAX_RECOMMENDED_MCP_TOOLS",
    "REPO_CODE_WARNING",
    "VALID_RISK_VALUES",
    "VALID_TRUST_VALUES",
    "ApprovalDecision",
    "ApprovalFingerprintMismatchError",
    "ApprovalState",
    "McpConfigError",
    "McpConfigLoadResult",
    "McpConfigStatus",
    "McpLiveState",
    "McpServerEntry",
    "McpServerSource",
    "McpServerStatus",
    "McpSession",
    "McpTransportKind",
    "McpTrustMode",
    "ProjectApprovalSummary",
    "ProjectMcpFingerprint",
    "RawServerPromptInfo",
    "SchemaAwareToolset",
    "ToolCollision",
    "approval_state",
    "approval_state_for_config",
    "build_project_approval_summary",
    "build_raw_mcp_toolset",
    "clean_acp_server_name",
    "compute_project_mcp_fingerprint",
    "config_file_sha256",
    "convert_acp_mcp_servers",
    "default_mcp_approvals_path",
    "default_user_mcp_config_path",
    "extract_toolset_schemas",
    "format_mcp_config_warnings",
    "format_mcp_status",
    "format_mcp_tool_result",
    "is_sensitive_env_var",
    "list_project_approvals",
    "load_mcp_config",
    "merge_mcp_config_with_acp",
    "parse_mcp_server_entry",
    "project_mcp_config_path",
    "record_project_approval",
    "resolve_mcp_config",
    "resolve_mcp_tool_risk",
    "resolve_tool_collisions",
    "revoke_project_approval",
    "wrap_mcp_toolset",
]
