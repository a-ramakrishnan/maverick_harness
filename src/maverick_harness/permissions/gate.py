import inspect
from collections.abc import Callable
from functools import wraps
from typing import Any

from maverick_harness.permissions.policy import Decision, PermissionPolicy

Approver = Callable[[str, dict[str, Any]], bool]


def _check_permission(
    tool_name: str,
    kwargs: dict[str, Any],
    policy: PermissionPolicy,
    approver: Approver | None,
) -> str | None:
    """Return a denial message string if blocked, or None if execution is allowed."""
    decision, reason = policy.evaluate(tool_name, kwargs)

    if decision is Decision.DENY:
        return f"Permission denied for '{tool_name}': {reason}"

    if decision is Decision.ASK:
        if approver is None:
            return (
                f"Permission denied for '{tool_name}': approval required "
                "but running non-interactively without --auto-approve."
            )
        if not approver(tool_name, kwargs):
            return (
                f"Permission denied: user rejected '{tool_name}'. "
                "Ask the user how they would like to proceed or choose a safer approach."
            )

    return None


def wrap_tool_with_permission(
    tool_fn: Callable[..., Any],
    policy: PermissionPolicy,
    approver: Approver | None = None,
) -> Callable[..., Any]:
    """Wrap a sync or async tool function so every call passes through PermissionPolicy first."""
    if inspect.iscoroutinefunction(tool_fn):

        @wraps(tool_fn)
        async def gated_async_tool(*args: Any, **kwargs: Any) -> Any:
            denied = _check_permission(tool_fn.__name__, kwargs, policy, approver)
            if denied is not None:
                return denied
            return await tool_fn(*args, **kwargs)

        return gated_async_tool

    @wraps(tool_fn)
    def gated_tool(*args: Any, **kwargs: Any) -> Any:
        denied = _check_permission(tool_fn.__name__, kwargs, policy, approver)
        if denied is not None:
            return denied
        return tool_fn(*args, **kwargs)

    return gated_tool
