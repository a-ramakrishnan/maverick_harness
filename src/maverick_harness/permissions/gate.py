from collections.abc import Callable
from functools import wraps
from typing import Any

from maverick_harness.permissions.policy import Decision, PermissionPolicy

Approver = Callable[[str, dict[str, Any]], bool]


def wrap_tool_with_permission(
    tool_fn: Callable[..., str],
    policy: PermissionPolicy,
    approver: Approver | None = None,
) -> Callable[..., str]:
    """Wrap a tool function so every call passes through PermissionPolicy first."""

    @wraps(tool_fn)
    def gated_tool(*args: Any, **kwargs: Any) -> str:
        tool_name = tool_fn.__name__
        decision, reason = policy.evaluate(tool_name, kwargs)

        if decision is Decision.DENY:
            return f"Permission denied for '{tool_name}': {reason}"

        if decision is Decision.ASK:
            if approver is None:
                return (
                    f"Permission denied for '{tool_name}': approval required "
                    "but running non-interactively without --auto-approve."
                )
            approved = approver(tool_name, kwargs)
            if not approved:
                return (
                    f"Permission denied: user rejected '{tool_name}'. "
                    "Ask the user how they would like to proceed or choose a safer approach."
                )

        return tool_fn(*args, **kwargs)

    return gated_tool
