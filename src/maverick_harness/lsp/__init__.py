"""Language Server Protocol (LSP) support for Mel Harness (M40)."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

from maverick_harness.lsp.config import (
    DEFAULT_EDIT_DIAGNOSTICS_TIMEOUT_SECONDS,
    DEFAULT_IDLE_TIMEOUT_SECONDS,
    DEFAULT_MAX_RESULTS,
    DEFAULT_REQUEST_TIMEOUT_SECONDS,
    DEFAULT_STARTUP_TIMEOUT_SECONDS,
    INSTALL_HINTS,
    SUPPORTED_LANGUAGES,
    LspConfig,
    LspLanguage,
    extensions_for_language,
    language_for_path,
    language_id_for_path,
    load_lsp_config,
)
from maverick_harness.lsp.trust import (
    LspApprovalDecision,
    LspApprovalFingerprintMismatchError,
    LspApprovalState,
    ProjectLspArtifacts,
    ProjectLspFingerprint,
    ResolvedLspServer,
    approval_state_for_workspace,
    build_lsp_env,
    build_project_lsp_approval_info,
    build_project_lsp_approval_summary,
    compute_project_lsp_fingerprint,
    default_lsp_approvals_path,
    discover_project_lsp_artifacts,
    find_global_tsdk,
    has_any_available_lsp_server,
    has_any_discoverable_lsp_server,
    record_lsp_approval,
    resolve_lsp_server,
    revoke_lsp_approval,
)

if TYPE_CHECKING:
    from maverick_harness.lsp.client import (
        LspClient,
        LspError,
        LspProcessExitedError,
        LspResponseError,
        LspTimeoutError,
    )
    from maverick_harness.lsp.edit_diagnostics import (
        MAX_EDIT_DIAGNOSTICS,
        PreEditDiagnosticsState,
        capture_pre_edit_diagnostics,
        collect_post_edit_diagnostics,
        diff_new_edit_errors,
        has_unapproved_project_python,
        is_missing_package_diagnostic,
    )
    from maverick_harness.lsp.manager import (
        LspManager,
        LspUnavailableError,
        get_shared_lsp_manager,
        shutdown_all_lsp_managers,
    )
    from maverick_harness.lsp.protocol import (
        LspDiagnostic,
        LspLocation,
        find_symbol_utf16_col,
        py_col_to_utf16,
        utf16_col_to_py,
    )

_LAZY_EXPORTS: dict[str, str] = {
    "LspClient": "maverick_harness.lsp.client",
    "LspError": "maverick_harness.lsp.client",
    "LspProcessExitedError": "maverick_harness.lsp.client",
    "LspResponseError": "maverick_harness.lsp.client",
    "LspTimeoutError": "maverick_harness.lsp.client",
    "MAX_EDIT_DIAGNOSTICS": "maverick_harness.lsp.edit_diagnostics",
    "PreEditDiagnosticsState": "maverick_harness.lsp.edit_diagnostics",
    "capture_pre_edit_diagnostics": "maverick_harness.lsp.edit_diagnostics",
    "collect_post_edit_diagnostics": "maverick_harness.lsp.edit_diagnostics",
    "diff_new_edit_errors": "maverick_harness.lsp.edit_diagnostics",
    "has_unapproved_project_python": "maverick_harness.lsp.edit_diagnostics",
    "is_missing_package_diagnostic": "maverick_harness.lsp.edit_diagnostics",
    "LspManager": "maverick_harness.lsp.manager",
    "LspUnavailableError": "maverick_harness.lsp.manager",
    "get_shared_lsp_manager": "maverick_harness.lsp.manager",
    "shutdown_all_lsp_managers": "maverick_harness.lsp.manager",
    "LspDiagnostic": "maverick_harness.lsp.protocol",
    "LspLocation": "maverick_harness.lsp.protocol",
    "find_symbol_utf16_col": "maverick_harness.lsp.protocol",
    "py_col_to_utf16": "maverick_harness.lsp.protocol",
    "utf16_col_to_py": "maverick_harness.lsp.protocol",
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
    "DEFAULT_EDIT_DIAGNOSTICS_TIMEOUT_SECONDS",
    "DEFAULT_IDLE_TIMEOUT_SECONDS",
    "DEFAULT_MAX_RESULTS",
    "DEFAULT_REQUEST_TIMEOUT_SECONDS",
    "DEFAULT_STARTUP_TIMEOUT_SECONDS",
    "INSTALL_HINTS",
    "MAX_EDIT_DIAGNOSTICS",
    "SUPPORTED_LANGUAGES",
    "LspApprovalDecision",
    "LspApprovalFingerprintMismatchError",
    "LspApprovalState",
    "LspClient",
    "LspConfig",
    "LspDiagnostic",
    "LspError",
    "LspLanguage",
    "LspLocation",
    "LspManager",
    "LspProcessExitedError",
    "LspResponseError",
    "LspTimeoutError",
    "LspUnavailableError",
    "PreEditDiagnosticsState",
    "ProjectLspArtifacts",
    "ProjectLspFingerprint",
    "ResolvedLspServer",
    "approval_state_for_workspace",
    "build_lsp_env",
    "build_project_lsp_approval_info",
    "build_project_lsp_approval_summary",
    "capture_pre_edit_diagnostics",
    "collect_post_edit_diagnostics",
    "compute_project_lsp_fingerprint",
    "default_lsp_approvals_path",
    "diff_new_edit_errors",
    "discover_project_lsp_artifacts",
    "extensions_for_language",
    "find_global_tsdk",
    "find_symbol_utf16_col",
    "get_shared_lsp_manager",
    "has_any_available_lsp_server",
    "has_any_discoverable_lsp_server",
    "has_unapproved_project_python",
    "is_missing_package_diagnostic",
    "language_for_path",
    "language_id_for_path",
    "load_lsp_config",
    "py_col_to_utf16",
    "record_lsp_approval",
    "resolve_lsp_server",
    "revoke_lsp_approval",
    "shutdown_all_lsp_managers",
    "utf16_col_to_py",
]
