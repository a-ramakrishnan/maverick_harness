from __future__ import annotations

from collections.abc import Callable, Collection
from pathlib import Path
from typing import TYPE_CHECKING

from maverick_harness.context.output_store import OutputStore
from maverick_harness.context.skills import make_load_skill_tool
from maverick_harness.sandbox.base import SandboxBackend
from maverick_harness.sandbox.local import LocalSandbox
from maverick_harness.tools.files import make_file_tools
from maverick_harness.tools.interaction import make_ask_user_tool, make_plan_mode_tools
from maverick_harness.tools.recall import make_recall_tool
from maverick_harness.tools.shell import make_bash_tool
from maverick_harness.tools.sleep import make_sleep_tool
from maverick_harness.tools.todo import make_todo_write_tool
from maverick_harness.tools.web import (
    DownloadFn,
    SearchFn,
    WebTurnState,
    make_web_fetch_tool,
    make_web_search_tool,
)

if TYPE_CHECKING:
    from maverick_harness.lsp.manager import LspManager


def get_tools(
    *,
    read_only: bool = False,
    sandbox: SandboxBackend | None = None,
    container_mode: bool = False,
    store: OutputStore | None = None,
    workspace_root: Path | None = None,
    no_workspace: bool = False,
    web_download_fn: DownloadFn | None = None,
    web_search_fn: SearchFn | None = None,
    include_todo: bool = True,
    include_ask_user: bool = True,
    include_plan_mode: bool = True,
    include_sleep: bool = True,
    include_lsp: bool = True,
    lsp_manager: LspManager | None = None,
    allowed_tools: Collection[str] | None = None,
) -> list[Callable]:
    """Return the tool functions to expose to an agent.

    When ``no_workspace`` is True (M50 PR 2B), no file, command, code, or
    project tools are registered at all — only web and chat/control tools.

    When ``allowed_tools`` is provided (M8 worker profiles), it strictly narrows
    the tools that would otherwise be offered and never grants tools outside the
    normal read-only/full set.
    """
    fallback_web_state = WebTurnState()
    if no_workspace:
        offered: list[Callable] = [
            make_web_fetch_tool(
                store=store,
                download_fn=web_download_fn,
                turn_state=fallback_web_state,
            )
        ]
        search_tool = make_web_search_tool(
            search_fn=web_search_fn,
            turn_state=fallback_web_state,
        )
        if search_tool is not None:
            offered.append(search_tool)
        if store is not None:
            offered.append(make_recall_tool(store))
        if include_todo:
            offered.append(make_todo_write_tool())
        if include_ask_user:
            offered.append(make_ask_user_tool())
        if include_sleep:
            offered.append(make_sleep_tool(workspace_root=None))
        if not read_only and include_plan_mode:
            offered.extend(make_plan_mode_tools())
        if allowed_tools is not None:
            allowed_set = set(allowed_tools)
            return [fn for fn in offered if getattr(fn, "__name__", "") in allowed_set]
        return offered

    effective_root: Path | None = (
        workspace_root.resolve()
        if workspace_root is not None
        else getattr(sandbox, "workspace_root", None)
    )
    active_lsp_mgr: LspManager | None = None
    if include_lsp and effective_root is not None:
        is_docker = getattr(sandbox, "name", "") == "docker"
        if not is_docker:
            if lsp_manager is not None:
                active_lsp_mgr = lsp_manager
            else:
                from maverick_harness.lsp.manager import get_shared_lsp_manager

                active_lsp_mgr = get_shared_lsp_manager(
                    effective_root, is_docker_sandbox=False
                )
    ro_file_tools, rw_file_tools = make_file_tools(
        allow_outside_workspace=container_mode,
        workspace_root=effective_root,
        lsp_manager=active_lsp_mgr,
        store=store,
    )
    read_only_tools: list[Callable] = [
        *ro_file_tools,
        make_load_skill_tool(effective_root),
        make_web_fetch_tool(
            store=store,
            download_fn=web_download_fn,
            turn_state=fallback_web_state,
        ),
    ]
    search_tool = make_web_search_tool(
        search_fn=web_search_fn,
        turn_state=fallback_web_state,
    )
    if search_tool is not None:
        read_only_tools.append(search_tool)
    if store is not None:
        read_only_tools.append(make_recall_tool(store))
    if include_todo:
        read_only_tools.append(make_todo_write_tool())
    if include_ask_user:
        read_only_tools.append(make_ask_user_tool())
    if include_sleep:
        read_only_tools.append(make_sleep_tool(workspace_root=effective_root))
    if (
        active_lsp_mgr is not None
        and effective_root is not None
        and active_lsp_mgr.has_any_discoverable_server()
    ):
        from maverick_harness.tools.lsp import make_lsp_tool

        read_only_tools.append(
            make_lsp_tool(
                active_lsp_mgr,
                workspace_root=effective_root,
                allow_outside_workspace=container_mode,
            )
        )

    if read_only:
        offered: list[Callable] = read_only_tools
    else:
        backend = sandbox or LocalSandbox(
            workspace_root=effective_root,
            allow_outside_workspace=container_mode,
        )
        plan_tools: list[Callable] = (
            list(make_plan_mode_tools()) if include_plan_mode else []
        )
        offered = [
            *read_only_tools,
            *plan_tools,
            *rw_file_tools,
            make_bash_tool(backend, store=store),
        ]

    if allowed_tools is not None:
        allowed_set = set(allowed_tools)
        return [fn for fn in offered if getattr(fn, "__name__", "") in allowed_set]
    return offered
