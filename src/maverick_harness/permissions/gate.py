import asyncio
import inspect
from collections.abc import Awaitable, Callable
from functools import wraps
from typing import Any

from maverick_harness.permissions.policy import Decision, PermissionPolicy

Approver = Callable[[str, dict[str, Any]], bool | Awaitable[bool]]


def _check_permission_sync(
    tool_name: str,
    kwargs: dict[str, Any],
    policy: PermissionPolicy,
    approver: Approver | None,
) -> str | None:
    """Return a denial message string if blocked, or None if execution is allowed."""
    result = policy.evaluate_detailed(tool_name, kwargs)

    if result.decision is Decision.DENY:
        return f"Permission denied for '{tool_name}': {result.reason}"

    if result.decision is Decision.ASK:
        if approver is None:
            if result.once_only:
                return (
                    f"Permission denied for '{tool_name}': {result.reason} "
                    "(unattended runs cannot approve once-only policy prompts)."
                )
            return (
                f"Permission denied for '{tool_name}': approval required "
                "but running non-interactively without --auto-approve."
            )
        approved = approver(tool_name, kwargs)
        if inspect.isawaitable(approved):
            raise TypeError(
                "Async approver cannot be used in a synchronous tool wrapper."
            )
        if not approved:
            return (
                f"Permission denied: user rejected '{tool_name}'. "
                "Ask the user how they would like to proceed or choose a safer approach."
            )

    return None


async def _check_permission_async(
    tool_name: str,
    kwargs: dict[str, Any],
    policy: PermissionPolicy,
    approver: Approver | None,
) -> str | None:
    """Async version of _check_permission supporting both sync and async approvers."""
    result = policy.evaluate_detailed(tool_name, kwargs)

    if result.decision is Decision.DENY:
        return f"Permission denied for '{tool_name}': {result.reason}"

    if result.decision is Decision.ASK:
        if approver is None:
            if result.once_only:
                return (
                    f"Permission denied for '{tool_name}': {result.reason} "
                    "(unattended runs cannot approve once-only policy prompts)."
                )
            return (
                f"Permission denied for '{tool_name}': approval required "
                "but running non-interactively without --auto-approve."
            )
        approved = approver(tool_name, kwargs)
        if inspect.isawaitable(approved):
            approved = await approved
        if not approved:
            return (
                f"Permission denied: user rejected '{tool_name}'. "
                "Ask the user how they would like to proceed or choose a safer approach."
            )

    return None


def wrap_tool_with_permission(
    tool_fn: Callable[..., Any],
    policy: PermissionPolicy,
    approver: Approver | None = None,
    on_late_result: Callable[[str, dict[str, Any], Any], None] | None = None,
) -> Callable[..., Any]:
    """Wrap a sync or async tool function so every call passes through PermissionPolicy first."""
    is_async_tool = inspect.iscoroutinefunction(tool_fn)
    is_async_approver = approver is not None and inspect.iscoroutinefunction(approver)

    if is_async_tool or is_async_approver:

        @wraps(tool_fn)
        async def gated_async_tool(*args: Any, **kwargs: Any) -> Any:
            denied = await _check_permission_async(
                tool_fn.__name__, kwargs, policy, approver
            )
            if denied is not None:
                return denied
            if is_async_tool:
                return await tool_fn(*args, **kwargs)
            fut = asyncio.ensure_future(asyncio.to_thread(tool_fn, *args, **kwargs))
            try:
                return await asyncio.shield(fut)
            except asyncio.CancelledError:
                if tool_fn.__name__ in {"write_file", "edit_file"}:
                    try:
                        result = await fut  # the thread is already writing; let it land
                    except Exception as e:  # noqa: BLE001
                        result = f"Error: {e}"
                    if on_late_result is not None:
                        on_late_result(tool_fn.__name__, dict(kwargs), result)
                raise

        return gated_async_tool

    @wraps(tool_fn)
    def gated_tool(*args: Any, **kwargs: Any) -> Any:
        denied = _check_permission_sync(
            tool_name=tool_fn.__name__, kwargs=kwargs, policy=policy, approver=approver
        )
        if denied is not None:
            return denied
        return tool_fn(*args, **kwargs)

    return gated_tool
