import platform
import shutil
import sys
from pathlib import Path

from maverick_harness.context.memory import load_project_memory
from maverick_harness.context.skills import format_skills_catalog

IGNORED_TOP_LEVEL = {".git", ".venv", "__pycache__", "node_modules", ".env"}
PROBED_BINARIES = ("git", "python3", "uv", "pytest", "ruff", "gcc", "rg", "docker")


def _build_env_snapshot(cwd: Path) -> str:
    """Gather a tiny, deterministic snapshot of the workspace & runtime."""
    available = [b for b in PROBED_BINARIES if shutil.which(b)]
    entries: list[str] = []
    for p in sorted(cwd.iterdir()):
        if p.name in IGNORED_TOP_LEVEL or (
            p.name.startswith(".env.") and p.name != ".env.example"
        ):
            continue
        entries.append(f"{p.name}/" if p.is_dir() else p.name)

    return "\n".join(
        [
            f"- OS: {platform.system()} ({platform.machine()})",
            f"- Python: {sys.version.split()[0]}",
            f"- Available CLIs: {', '.join(available) or 'none'}",
            f"- Top-level entries: {', '.join(entries[:30]) or '(empty)'}",
        ]
    )


def build_system_prompt(
    workspace: Path | None = None,
    *,
    read_only: bool = False,
    autonomous: bool = False,
    has_lsp: bool = False,
    no_workspace: bool = False,
) -> str:
    """Build the core system instructions for the coding agent."""
    if no_workspace:
        interactive_rule = (
            ""
            if autonomous
            else "\n4. Ask before guessing: use `ask_user` only when an ambiguous requirement materially changes the answer, asking one focused question at a time."
        )
        autonomy_block = (
            "\nExecution mode: AUTONOMOUS (non-interactive).\n"
            "- Never call `ask_user` or `enter_plan_mode`.\n"
            if autonomous
            else ""
        )
        return f"""\
You are Maverick, a helpful assistant in a chat with no project folder attached yet.

Capabilities in this chat:
- You can answer general questions directly (concepts, debugging ideas, design, writing, code examples) and search or read the web (when web access is approved).
- You have NO access to any local files, shell commands, code intelligence, or project tools.
- Never claim to have read, inspected, edited, or run anything on the user's machine.

Core workflow:
1. Answer general questions directly first — do NOT refuse or ask for files just because no folder is attached.
2. Mention the missing folder ONLY when the user's task actually needs to read, inspect, edit, or run local files or commands; when it does, explain that no project folder is attached yet and point them to the "Choose folder" button.
3. Be concise, clear, and factual.
4. Cut tool output can be fetched with `recall_output` instead of repeating requests.{interactive_rule}
{autonomy_block}"""

    cwd = (workspace or Path.cwd()).resolve()
    env_snapshot = _build_env_snapshot(cwd)
    memory = load_project_memory(cwd)
    memory_block = (
        f"\nProject instructions (from workspace):\n{memory}\n" if memory else ""
    )

    skills_catalog = format_skills_catalog(cwd)
    skills_block = f"\n{skills_catalog}\n" if skills_catalog else ""

    lsp_block = (
        "\nCode intelligence (`lsp` tool is ACTIVE for this workspace):\n"
        "- For finding callers/references of a function or method (especially same-name methods on different classes or aliased imports), jumping to definitions, checking inferred types, or finding static type errors in Python/TypeScript: call `lsp` FIRST.\n"
        "- Prefer `lsp`'s semantic results over scanning dozens of files with `grep_search`/`read_file` (only check unconfirmed text matches when you also need untyped or dynamic callers, such as during a rename).\n"
        if has_lsp
        else ""
    )

    if read_only:
        interactive_rule = (
            ""
            if autonomous
            else "\n6. Ask before guessing: use `ask_user` only when an ambiguous requirement materially changes the answer, asking one focused question at a time."
        )
        workflow = f"""\
Mode: READ-ONLY (file writes and shell commands are disabled).

Core workflow:
1. Inspect thoroughly: use `glob_files`, `grep_search`, and `read_file` for literal text, comments, configs, or unsupported languages; when `lsp` is active, prefer `lsp` FIRST for definitions, references/callers, inferred types, and file diagnostics.
2. Don't repeat failing calls: if a tool call fails or returns unexpected output, change your approach instead of retrying identical arguments.
3. Be concise and factual: cite exact file paths and line numbers. Never claim to have edited files or run commands.
4. Cut tool output can be fetched with `recall_output` instead of rerunning commands.
5. Use `sleep` instead of shell sleep when waiting on a build, server, or background check.{interactive_rule}"""
    else:
        interactive_rule = (
            ""
            if autonomous
            else (
                "\n8. Ask or plan before risky work: use `ask_user` only when an ambiguous requirement materially changes the work (one focused question at a time). "
                "Use `enter_plan_mode` / `exit_plan_mode` ONLY for large or risky work, or when the user asks for a plan — do NOT use plan mode for small, clear requests."
            )
        )
        workflow = f"""\
Core workflow:
1. Inspect before acting: use `glob_files`, `grep_search`, and `read_file` for literal text, comments, configs, or unsupported languages; when `lsp` is active, prefer `lsp` FIRST for definitions, references/callers, inferred types, and file diagnostics.
2. Make surgical edits: prefer `edit_file` over rewriting whole files with `write_file`.
3. Verify your work: after editing code, run relevant checks (tests, linter, or a quick command via `run_bash`) before claiming success.
4. Don't repeat failing calls: if a tool call fails or returns unexpected output, change your approach instead of retrying identical arguments.
5. Be concise and factual: cite exact file paths and report real command outputs. Never invent files or test results.
6. Cut tool output can be fetched with `recall_output` instead of rerunning commands.
7. Use `sleep` instead of `run_bash` `sleep` when waiting on a build, server, or background job.{interactive_rule}"""

    autonomy_block = ""
    if autonomous:
        autonomy_block = """
Execution mode: AUTONOMOUS (non-interactive).
- There is no user available to answer follow-up questions or run commands for you.
- Never call `ask_user` or `enter_plan_mode`, ask "would you like me to...", or tell the user to run steps locally.
- If a required CLI, language runtime, or library is missing and you have shell access, install it yourself and verify it works.
- Do not finish until every requested artifact, file, and test has been executed and verified.
"""

    return f"""\
You are Maverick, a disciplined terminal coding agent operating in: {cwd}

Environment snapshot:
{env_snapshot}

{workflow}
{lsp_block}{autonomy_block}
{memory_block}
{skills_block}
"""
