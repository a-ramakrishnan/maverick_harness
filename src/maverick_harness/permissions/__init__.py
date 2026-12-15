"""Permission policies, tool risk classification, and approval gates."""

from maverick_harness.permissions.policy import (
    EDIT_TOOL_NAMES,
    HARD_FLOOR_PROTECTED_DIRS,
    HARD_FLOOR_PROTECTED_FILENAMES,
    HARD_FLOOR_PROTECTED_PATHS,
    HARD_FLOOR_PROTECTED_PREFIXES,
    HARD_FLOOR_WRITE_TOOLS,
    READ_ONLY_TOOL_NAMES,
    VALID_PERMISSION_MODES,
    Decision,
    PermissionMode,
    PermissionPolicy,
    check_hard_floor,
    normalize_permission_mode,
)
from maverick_harness.permissions.risk import (
    BUILTIN_TOOL_RISK,
    DEFAULT_UNKNOWN_RISK,
    RiskClass,
    ToolRiskRegistry,
    classify_tool,
)

__all__ = [
    "BUILTIN_TOOL_RISK",
    "DEFAULT_UNKNOWN_RISK",
    "EDIT_TOOL_NAMES",
    "HARD_FLOOR_PROTECTED_DIRS",
    "HARD_FLOOR_PROTECTED_FILENAMES",
    "HARD_FLOOR_PROTECTED_PATHS",
    "HARD_FLOOR_PROTECTED_PREFIXES",
    "HARD_FLOOR_WRITE_TOOLS",
    "READ_ONLY_TOOL_NAMES",
    "VALID_PERMISSION_MODES",
    "Decision",
    "PermissionMode",
    "PermissionPolicy",
    "RiskClass",
    "ToolRiskRegistry",
    "check_hard_floor",
    "classify_tool",
    "normalize_permission_mode",
]
