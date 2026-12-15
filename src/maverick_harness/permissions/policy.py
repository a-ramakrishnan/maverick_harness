import re
import shlex
from enum import StrEnum
from typing import Any, Literal, cast

from maverick_harness.permissions.risk import (
    BUILTIN_TOOL_RISK,
    RiskClass,
    ToolRiskRegistry,
)

PermissionMode = Literal["supervised", "auto_edits", "full_access"]
VALID_PERMISSION_MODES: frozenset[str] = frozenset(
    {"supervised", "auto_edits", "full_access"}
)


def normalize_permission_mode(value: str | None) -> PermissionMode:
    """Validate and return a PermissionMode, falling back to 'supervised' if None."""
    if value is None:
        return "supervised"
    if value in VALID_PERMISSION_MODES:
        return cast(PermissionMode, value)
    raise ValueError(
        f"Unknown permission_mode '{value}'. Expected one of: supervised, auto_edits, full_access."
    )


class Decision(StrEnum):
    """Outcome of evaluating a tool call against the permission policy."""

    ALLOW = "allow"
    ASK = "ask"
    DENY = "deny"


READ_ONLY_TOOL_NAMES: set[str] = {
    name for name, risk in BUILTIN_TOOL_RISK.items() if risk is RiskClass.READ
}

EDIT_TOOL_NAMES: set[str] = {
    name for name, risk in BUILTIN_TOOL_RISK.items() if risk is RiskClass.WRITE_LOCAL
}

# Defense-in-depth denylist only. Pattern matching cannot stop every dangerous
# shell command; real protection comes from interactive approvals and Docker.
ALWAYS_DENY_BASH_PATTERNS = [
    (re.compile(r"\b(mkfs|dd\s+if=|shutdown|reboot)\b"), "destructive system command"),
    (re.compile(r":\(\)\s*\{\s*:\|:&\s*\};:"), "fork bomb"),
]

HOST_ONLY_DENY_BASH_PATTERNS = [
    (re.compile(r"\bsudo\b"), "privilege escalation via sudo"),
    (
        re.compile(r"(curl|wget)\b.*\|\s*(sh|bash|zsh)\b"),
        "piping remote script directly into shell",
    ),
]

_SHELL_SPLIT_RE = re.compile(r"(?:&&|\|\||[;\n|])")
_DANGEROUS_RM_TARGETS = frozenset(
    {
        "/",
        "/*",
        "~",
        "~/",
        "~/*",
        "$HOME",
        "${HOME}",
        "$HOME/",
        "${HOME}/",
        ".",
        "..",
        "*",
    }
)


def _has_destructive_rm(command: str) -> bool:
    """Detect recursive+force rm targeting root, home, or wildcard paths regardless of flag order."""
    for segment in _SHELL_SPLIT_RE.split(command):
        segment = segment.strip()
        if not segment:
            continue
        try:
            tokens = shlex.split(segment)
        except ValueError:
            tokens = segment.split()
        if not tokens:
            continue

        # Skip leading env assignments or command/sudo wrappers
        idx = 0
        while idx < len(tokens) and (
            tokens[idx] in {"sudo", "command", "env"} or "=" in tokens[idx]
        ):
            idx += 1
        if idx >= len(tokens):
            continue

        cmd = tokens[idx].rsplit("/", 1)[-1]
        if cmd != "rm":
            continue

        has_recursive = False
        has_force = False
        targets: list[str] = []
        end_of_flags = False

        for tok in tokens[idx + 1 :]:
            if end_of_flags:
                targets.append(tok)
                continue
            if tok == "--":
                end_of_flags = True
                continue
            if tok.startswith("--"):
                if tok == "--recursive":
                    has_recursive = True
                elif tok == "--force":
                    has_force = True
            elif tok.startswith("-") and len(tok) > 1:
                flags = tok[1:]
                if "r" in flags or "R" in flags:
                    has_recursive = True
                if "f" in flags:
                    has_force = True
            else:
                targets.append(tok)

        if has_recursive and has_force:
            for target in targets:
                norm = (
                    target.rstrip("/")
                    if target not in {"/", "~/", "$HOME/", "${HOME}/"}
                    else target
                )
                if target in _DANGEROUS_RM_TARGETS or norm in _DANGEROUS_RM_TARGETS:
                    return True
    return False


class PermissionPolicy:
    """Evaluates whether a tool call should be auto-allowed, prompted, or denied.

    Supports three modes:
    - ``supervised``: ask before every mutating tool (edits and bash).
    - ``auto_edits``: auto-approve ``write_file`` and ``edit_file``; ask before ``run_bash``.
    - ``full_access``: auto-approve all tools except hard denies.

    Hard deny rules always take precedence in every mode.

    Risk classes (:class:`RiskClass`) are exposed via :meth:`classify`, backed by
    a :class:`ToolRiskRegistry` that fails closed to ``external``. Mode decisions
    in :meth:`evaluate` still use ``read_only_tools`` and ``edit_tools`` until
    Phase 2 switches evaluation over to risk classes.
    """

    def __init__(
        self,
        *,
        mode: PermissionMode | None = None,
        auto_approve: bool = False,
        container_mode: bool = False,
        read_only_tools: set[str] | None = None,
        edit_tools: set[str] | None = None,
        allowed_tools: set[str] | None = None,
        risk_registry: ToolRiskRegistry | None = None,
    ) -> None:
        if mode is not None:
            self.mode: PermissionMode = normalize_permission_mode(mode)
        else:
            self.mode = "full_access" if auto_approve else "supervised"
        self.container_mode = container_mode
        self.read_only_tools = (
            set(read_only_tools)
            if read_only_tools is not None
            else set(READ_ONLY_TOOL_NAMES)
        )
        self.edit_tools = (
            set(edit_tools) if edit_tools is not None else set(EDIT_TOOL_NAMES)
        )
        self.allowed_tools: set[str] = (
            set(allowed_tools) if allowed_tools is not None else set()
        )
        self.risk_registry: ToolRiskRegistry = (
            risk_registry if risk_registry is not None else ToolRiskRegistry()
        )

    def classify(self, tool_name: str) -> RiskClass:
        """Return the :class:`RiskClass` for ``tool_name`` (failing closed to ``external``)."""
        return self.risk_registry.classify(tool_name)

    @property
    def auto_approve(self) -> bool:
        """Backward-compatible boolean view: True iff mode is ``full_access``."""
        return self.mode == "full_access"

    @auto_approve.setter
    def auto_approve(self, value: bool) -> None:
        self.mode = "full_access" if value else "supervised"

    def evaluate(self, tool_name: str, args: dict[str, Any]) -> tuple[Decision, str]:
        """Return (Decision, reason) for a proposed tool call."""
        # 1. Hard deny checks run FIRST (defense-in-depth, even in full_access mode)
        if tool_name == "run_bash":
            command = str(args.get("command", ""))
            if _has_destructive_rm(command):
                return (
                    Decision.DENY,
                    "Blocked dangerous shell command (destructive recursive rm).",
                )
            patterns = (
                ALWAYS_DENY_BASH_PATTERNS
                if self.container_mode
                else [*ALWAYS_DENY_BASH_PATTERNS, *HOST_ONLY_DENY_BASH_PATTERNS]
            )
            for pattern, label in patterns:
                if pattern.search(command):
                    return Decision.DENY, f"Blocked dangerous shell command ({label})."

        # 2. Read-only tools and per-tool session allowances are safe to run without prompting
        if tool_name in self.read_only_tools:
            return Decision.ALLOW, "Read-only tool."
        if tool_name in self.allowed_tools:
            return Decision.ALLOW, "Allowed for this session."

        # 3. Mutating tools (write_file, edit_file, run_bash)
        if self.mode == "full_access":
            return Decision.ALLOW, "Auto-approved."
        if self.mode == "auto_edits" and tool_name in self.edit_tools:
            return Decision.ALLOW, "Auto-approved file edit."
        return (
            Decision.ASK,
            f"Tool '{tool_name}' modifies workspace or executes shell commands.",
        )
