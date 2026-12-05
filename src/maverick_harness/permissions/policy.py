import re
from enum import StrEnum
from typing import Any


class Decision(StrEnum):
    """Outcome of evaluating a tool call against the permission policy."""

    ALLOW = "allow"
    ASK = "ask"
    DENY = "deny"


READ_ONLY_TOOL_NAMES = {
    "read_file",
    "glob_files",
    "grep_search",
    "load_skill",
}

# DANGEROUS_BASH_PATTERNS = [
#     (re.compile(r"\brm\s+-[a-zA-Z]*r[a-zA-Z]*f[a-zA-Z]*\s+(/|~|\$HOME|\*)\b"), "destructive recursive rm"),
#     (re.compile(r"\bsudo\b"), "privilege escalation via sudo"),
#     (re.compile(r"\b(mkfs|dd\s+if=|shutdown|reboot)\b"), "destructive system command"),
#     (re.compile(r"(curl|wget)\b.*\|\s*(sh|bash|zsh)\b"), "piping remote script directly into shell"),
#     (re.compile(r":\(\)\s*\{\s*:\|:&\s*\};:"), "fork bomb"),
# ]
ALWAYS_DENY_BASH_PATTERNS = [
    (
        re.compile(r"\brm\s+-[a-zA-Z]*r[a-zA-Z]*f[a-zA-Z]*\s+(/|~|\$HOME|\*)(?:\s|$)"),
        "destructive recursive rm",
    ),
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


class PermissionPolicy:
    """Evaluates whether a tool call should be auto-allowed, prompted, or denied."""

    def __init__(
        self,
        *,
        auto_approve: bool = False,
        container_mode: bool = False,
        read_only_tools: set[str] | None = None,
    ) -> None:
        self.auto_approve = auto_approve
        self.container_mode = container_mode
        self.read_only_tools = (
            set(read_only_tools)
            if read_only_tools is not None
            else set(READ_ONLY_TOOL_NAMES)
        )

    def evaluate(self, tool_name: str, args: dict[str, Any]) -> tuple[Decision, str]:
        """Return (Decision, reason) for a proposed tool call."""
        # 1. Hard deny checks run FIRST (even when auto_approve=True)
        if tool_name == "run_bash":
            command = str(args.get("command", ""))
            patterns = (
                ALWAYS_DENY_BASH_PATTERNS
                if self.container_mode
                else [*ALWAYS_DENY_BASH_PATTERNS, *HOST_ONLY_DENY_BASH_PATTERNS]
            )
            for pattern, label in patterns:
                if pattern.search(command):
                    return Decision.DENY, f"Blocked dangerous shell command ({label})."

        # 2. Read-only tools are always safe to run without interrupting the user
        if tool_name in self.read_only_tools:
            return Decision.ALLOW, "Read-only tool."

        # 3. Mutating tools (write_file, edit_file, run_bash)
        if self.auto_approve:
            return Decision.ALLOW, "Auto-approved."
        return (
            Decision.ASK,
            f"Tool '{tool_name}' modifies workspace or executes shell commands.",
        )
