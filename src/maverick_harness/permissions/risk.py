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
        "todo_write": RiskClass.READ,
        "ask_user": RiskClass.READ,
        "enter_plan_mode": RiskClass.READ,
        "exit_plan_mode": RiskClass.READ,
        "sleep": RiskClass.READ,
        "lsp": RiskClass.READ,
        "write_file": RiskClass.WRITE_LOCAL,
        "edit_file": RiskClass.WRITE_LOCAL,
        "run_bash": RiskClass.EXEC,
        "delegate_task": RiskClass.EXEC,
        "web_fetch": RiskClass.EGRESS,
        "web_search": RiskClass.EGRESS,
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
        self._always_ask: set[str] = set()
        if initial is not None:
            for tool_name, risk in initial.items():
                self.register(tool_name, risk)

    def register(
        self, tool_name: str, risk: RiskClass, *, always_ask: bool = False
    ) -> None:
        """Register a risk class (and optional always-ask floor) for a non-built-in tool."""
        if not tool_name or not tool_name.strip():
            raise ValueError("Tool name must be a non-empty string.")
        if tool_name in BUILTIN_TOOL_RISK:
            raise ValueError(
                f"Cannot reclassify built-in tool '{tool_name}' "
                f"(fixed at '{BUILTIN_TOOL_RISK[tool_name].value}')."
            )
        self._custom[tool_name] = RiskClass(risk)
        if always_ask:
            self._always_ask.add(tool_name)
        else:
            self._always_ask.discard(tool_name)

    def classify(self, tool_name: str) -> RiskClass:
        """Return the :class:`RiskClass` for ``tool_name``, failing closed to ``external``."""
        builtin = BUILTIN_TOOL_RISK.get(tool_name)
        if builtin is not None:
            return builtin
        return self._custom.get(tool_name, DEFAULT_UNKNOWN_RISK)

    def is_always_ask(self, tool_name: str) -> bool:
        """Return True iff ``tool_name`` is a registered non-built-in tool marked always_ask."""
        if tool_name in BUILTIN_TOOL_RISK:
            return False
        return tool_name in self._always_ask

    @property
    def custom_entries(self) -> Mapping[str, RiskClass]:
        """Read-only view of custom registered tool risk classifications."""
        return MappingProxyType(self._custom)

    @property
    def always_ask_tools(self) -> frozenset[str]:
        """Read-only view of custom tool names flagged always_ask."""
        return frozenset(self._always_ask)

    def clone(self) -> ToolRiskRegistry:
        """Return an independent copy of this registry (custom entries and always_ask flags)."""
        copy = ToolRiskRegistry()
        copy._custom = dict(self._custom)
        copy._always_ask = set(self._always_ask)
        return copy


def classify_tool(tool_name: str) -> RiskClass:
    """Classify ``tool_name`` against built-in tools, failing closed to ``external``."""
    return BUILTIN_TOOL_RISK.get(tool_name, DEFAULT_UNKNOWN_RISK)
