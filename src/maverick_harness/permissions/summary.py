"""Shared policy inspection summary and ACP/UI risk-display helpers (M2 Phase 5)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

from maverick_harness.permissions.evaluators import (
    PermissionMode,
    format_policy_status,
)
from maverick_harness.permissions.project_commands import (
    AllowedCommandEntry,
    resolve_project_root,
)
from maverick_harness.permissions.provenance import ProvenanceCheckSetting
from maverick_harness.permissions.risk import BUILTIN_TOOL_RISK, RiskClass

if TYPE_CHECKING:
    from maverick_harness.permissions.policy import PermissionPolicy

AcpToolKind = Literal["read", "edit", "execute", "fetch", "other"]
ClassAction = Literal["allow", "ask"]

_RISK_CLASS_ORDER: tuple[RiskClass, ...] = (
    RiskClass.READ,
    RiskClass.WRITE_LOCAL,
    RiskClass.EXEC,
    RiskClass.EGRESS,
    RiskClass.EXTERNAL,
)

_ACP_KIND_BY_RISK: dict[RiskClass, AcpToolKind] = {
    RiskClass.READ: "read",
    RiskClass.WRITE_LOCAL: "edit",
    RiskClass.EXEC: "execute",
    RiskClass.EGRESS: "fetch",
    RiskClass.EXTERNAL: "other",
}


def risk_kind_for_acp(risk: RiskClass | str) -> AcpToolKind:
    """Map a tool's :class:`RiskClass` to the corresponding ACP ``ToolKind``."""
    try:
        resolved = risk if isinstance(risk, RiskClass) else RiskClass(risk)
    except ValueError:
        return "other"
    return _ACP_KIND_BY_RISK.get(resolved, "other")


def class_actions_for_mode(mode: PermissionMode) -> dict[str, ClassAction]:
    """Return the per-risk-class default action (``allow`` or ``ask``) for ``mode``."""
    actions: dict[str, ClassAction] = {}
    for cls in _RISK_CLASS_ORDER:
        if cls is RiskClass.READ:
            actions[cls.value] = "allow"
        elif cls is RiskClass.WRITE_LOCAL:
            actions[cls.value] = (
                "allow" if mode in {"auto_edits", "full_access"} else "ask"
            )
        else:
            actions[cls.value] = "allow" if mode == "full_access" else "ask"
    return actions


def format_policy_why(source: str, mode: PermissionMode | None = None) -> str:
    """Format a :class:`PolicyResult` ``source`` into a short human-readable 'why' label."""
    if source == "hard_floor":
        return "hard floor"
    if source == "hard_deny":
        return "hard deny"
    if source == "provenance":
        return "agent-written file"
    if source == "mode":
        return f"mode ({mode})" if mode else "mode"
    if source == "read":
        return "read-only"
    if source == "allowed_tools":
        return "allowed for session"
    if source == "project_allowlist":
        return "allowed for this project"
    if source == "read_only_command":
        return "read-only command"
    if source == "git_viewing_session":
        return "Git viewing (session)"
    if source.startswith("evaluator:"):
        rest = source[len("evaluator:") :]
        if rest.startswith("broken:"):
            return f"policy error ({rest[len('broken:') :]})"
        if ":" in rest:
            _, rule_name = rest.split(":", 1)
            return f"rule {rule_name}"
        return f"evaluator {rest}"
    return source or "policy"


@dataclass(frozen=True)
class PolicyToolEntry:
    """One available tool and its effective risk classification."""

    name: str
    risk_class: str
    builtin: bool
    always_ask: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "risk_class": self.risk_class,
            "builtin": self.builtin,
            "always_ask": self.always_ask,
        }


@dataclass(frozen=True)
class PolicyEvaluatorEntry:
    """Summary of one loaded policy evaluator (rules file, plugin, or Python hook)."""

    name: str
    origin: str
    detail: str

    def to_dict(self) -> dict[str, str]:
        return {
            "name": self.name,
            "origin": self.origin,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class PolicySummary:
    """Structured snapshot of a session's active permission policy."""

    mode: PermissionMode
    class_actions: dict[str, ClassAction]
    allowed_tools: list[str] = field(default_factory=list)
    always_ask: list[str] = field(default_factory=list)
    tools: list[PolicyToolEntry] = field(default_factory=list)
    evaluators: list[PolicyEvaluatorEntry] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    provenance_check: ProvenanceCheckSetting = "default"
    project_root: str = ""
    allowed_commands: list[AllowedCommandEntry] = field(default_factory=list)
    auto_allow_read_only_commands: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "class_actions": dict(self.class_actions),
            "allowed_tools": list(self.allowed_tools),
            "always_ask": list(self.always_ask),
            "tools": [t.to_dict() for t in self.tools],
            "evaluators": [e.to_dict() for e in self.evaluators],
            "warnings": list(self.warnings),
            "provenance_check": self.provenance_check,
            "project_root": self.project_root,
            "allowed_commands": [c.to_dict() for c in self.allowed_commands],
            "auto_allow_read_only_commands": self.auto_allow_read_only_commands,
        }


def describe_policy(
    policy: PermissionPolicy,
    tool_names: Sequence[str] | None = None,
) -> PolicySummary:
    """Build a :class:`PolicySummary` describing ``policy`` and available ``tool_names``.

    When ``tool_names`` is omitted, lists all built-in tools followed by any custom
    (e.g. MCP) tools registered on ``policy.risk_registry``.
    """
    if tool_names is None:
        ordered_names: list[str] = list(BUILTIN_TOOL_RISK.keys())
        for custom_name in sorted(policy.risk_registry.custom_entries.keys()):
            if custom_name not in ordered_names:
                ordered_names.append(custom_name)
    else:
        seen: set[str] = set()
        ordered_names = []
        for name in tool_names:
            if name and name not in seen:
                seen.add(name)
                ordered_names.append(name)

    tools = [
        PolicyToolEntry(
            name=name,
            risk_class=policy.classify(name).value,
            builtin=name in BUILTIN_TOOL_RISK,
            always_ask=policy.risk_registry.is_always_ask(name),
        )
        for name in ordered_names
    ]

    evaluators = [
        PolicyEvaluatorEntry(
            name=ev.name,
            origin=ev.origin,
            detail=ev.detail,
        )
        for ev in policy.evaluators
    ]

    warnings = list(policy.warnings)
    project_root_str = ""
    allowed_commands: list[AllowedCommandEntry] = []
    if policy.workspace_root is not None:
        project_root_str = str(resolve_project_root(policy.workspace_root))
        if policy.allow_project_commands and policy.project_command_store is not None:
            cmds, store_warn = policy.project_command_store.list_entries(
                project_root=policy.workspace_root
            )
            allowed_commands = cmds
            if store_warn and store_warn not in warnings:
                warnings.append(store_warn)

    return PolicySummary(
        mode=policy.mode,
        class_actions=class_actions_for_mode(policy.mode),
        allowed_tools=sorted(policy.allowed_tools),
        always_ask=sorted(policy.risk_registry.always_ask_tools),
        tools=tools,
        evaluators=evaluators,
        warnings=warnings,
        provenance_check=policy.provenance_check,
        project_root=project_root_str,
        allowed_commands=allowed_commands,
        auto_allow_read_only_commands=(
            policy.allow_project_commands and policy.auto_allow_read_only_commands
        ),
    )


def format_permissions_block(
    policy: PermissionPolicy,
    tool_names: Sequence[str] | None = None,
) -> list[str]:
    """Render a compact plain-text 'Permissions' block shared by TUI and ACP ``/status``."""
    summary = describe_policy(policy, tool_names)
    class_parts = [f"{cls}: {act}" for cls, act in summary.class_actions.items()]
    lines: list[str] = [
        f"Mode: {summary.mode} ({' · '.join(class_parts)})",
        f"Provenance check: {summary.provenance_check}",
        f"Read-only commands: {'on' if summary.auto_allow_read_only_commands else 'off'}",
    ]
    if summary.allowed_tools:
        lines.append(f"Allow always: {', '.join(summary.allowed_tools)}")
    if summary.always_ask:
        lines.append(f"Always ask: {', '.join(summary.always_ask)}")
    rule_lines = format_policy_status(policy.evaluators, policy.warnings)
    if rule_lines:
        lines.append("Policy rules:")
        lines.extend(rule_lines)
    return lines


_DECISION_OUTCOME_ORDER: tuple[str, ...] = (
    "allowed_auto",
    "approved_once",
    "approved_session",
    "rejected",
    "denied_rule",
    "denied_unattended",
)


def format_decision_counts(counts: Mapping[str, int]) -> str:
    """Format a compact summary of permission decisions by outcome for /status."""
    total = sum(v for v in counts.values() if v > 0)
    if total <= 0:
        return "(none)"
    parts: list[str] = []
    seen: set[str] = set()
    for key in _DECISION_OUTCOME_ORDER:
        val = counts.get(key, 0)
        if val > 0:
            parts.append(f"{key}: {val}")
            seen.add(key)
    for key in sorted(counts):
        if key not in seen and counts[key] > 0:
            parts.append(f"{key}: {counts[key]}")
    return f"{total} total ({', '.join(parts)})"
