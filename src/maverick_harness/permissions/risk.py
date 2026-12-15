"""Tool risk classification model for permission policies (M2 Phase 1)."""

from __future__ import annotations

from collections.abc import Mapping
from enum import StrEnum
from types import MappingProxyType


class RiskClass(StrEnum):
    """Side-effect risk class assigned to a tool."""

    READ = "read"
    WRITE_LOCAL = "write_local"
    EXEC = "exec"
    EGRESS = "egress"
    EXTERNAL = "external"


DEFAULT_UNKNOWN_RISK: RiskClass = RiskClass.EXTERNAL

BUILTIN_TOOL_RISK: Mapping[str, RiskClass] = MappingProxyType(
    {
        "read_file": RiskClass.READ,
        "glob_files": RiskClass.READ,
        "grep_search": RiskClass.READ,
        "load_skill": RiskClass.READ,
        "recall_output": RiskClass.READ,
        "write_file": RiskClass.WRITE_LOCAL,
        "edit_file": RiskClass.WRITE_LOCAL,
        "run_bash": RiskClass.EXEC,
        "delegate_task": RiskClass.EXEC,
    }
)


class ToolRiskRegistry:
    """Maps tool names to their :class:`RiskClass`, failing closed to ``external``.

    Lookup order:
    1. Built-in tool table (:data:`BUILTIN_TOOL_RISK`), which cannot be overridden.
    2. Custom entries registered on this registry instance.
    3. :data:`DEFAULT_UNKNOWN_RISK` (``RiskClass.EXTERNAL``) for unknown names.
    """

    def __init__(self, initial: Mapping[str, RiskClass] | None = None) -> None:
        self._custom: dict[str, RiskClass] = {}
        if initial is not None:
            for tool_name, risk in initial.items():
                self.register(tool_name, risk)

    def register(self, tool_name: str, risk: RiskClass) -> None:
        """Register a risk class for a non-built-in tool name."""
        if not tool_name or not tool_name.strip():
            raise ValueError("Tool name must be a non-empty string.")
        if tool_name in BUILTIN_TOOL_RISK:
            raise ValueError(
                f"Cannot reclassify built-in tool '{tool_name}' "
                f"(fixed at '{BUILTIN_TOOL_RISK[tool_name].value}')."
            )
        self._custom[tool_name] = RiskClass(risk)

    def classify(self, tool_name: str) -> RiskClass:
        """Return the :class:`RiskClass` for ``tool_name``, failing closed to ``external``."""
        builtin = BUILTIN_TOOL_RISK.get(tool_name)
        if builtin is not None:
            return builtin
        return self._custom.get(tool_name, DEFAULT_UNKNOWN_RISK)

    @property
    def custom_entries(self) -> Mapping[str, RiskClass]:
        """Read-only view of custom registered tool risk classifications."""
        return MappingProxyType(self._custom)


def classify_tool(tool_name: str) -> RiskClass:
    """Classify ``tool_name`` against built-in tools, failing closed to ``external``."""
    return BUILTIN_TOOL_RISK.get(tool_name, DEFAULT_UNKNOWN_RISK)
