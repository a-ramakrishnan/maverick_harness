# Maverick Harness — Command Workflow (Function-Level Trace)

> End-to-end execution map showing exactly how a command travels through `maverick_harness` from CLI invocation down to every module, class, and function (as of **Lesson 4 — Context Engineering**).

---

## High-Level Sequence Diagram

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant CLI as cli.py<br/>main() / _run_headless()
    participant TUI as tui/app.py<br/>run_tui() / approve()
    participant Runner as harness/runner.py<br/>HarnessRunner.run_turn()
    participant Compact as context/compaction.py<br/>maybe_compact()
    participant Trace as harness/trace.py<br/>TraceLogger
    participant Agent as agent/loop.py<br/>CodingAgent (_agent)
    participant Gate as permissions/gate.py<br/>gated_tool()
    participant Policy as permissions/policy.py<br/>PermissionPolicy
    participant Tools as tools/files.py & shell.py
    participant Diag as context/diagnostics.py<br/>check_file_diagnostics()
    participant Sandbox as sandbox/docker.py<br/>DockerSandbox

    User->>CLI: uv run maverick-harness --sandbox docker
    CLI->>CLI: Build Sandbox, PermissionPolicy, CodingAgent, HarnessRunner
    CLI->>TUI: asyncio.run(run_tui(runner, ...))
    User->>TUI: "Fix bug in app.py" (or "!PIN -> NEVER TOUCH /etc")
    TUI->>Runner: async for event in runner.run_turn(user_input)
    Runner->>Agent: async with self.agent._agent.iter(prompt, message_history, limits)
    Agent-->>Runner: ModelRequestNode
    Runner->>Compact: maybe_compact(run.ctx.state.message_history, max_tokens)
    Note over Compact: Preserves !PIN -> rules verbatim<br/>and never splits ToolCall/ToolReturn pairs
    Compact-->>Runner: (compacted, did_compact)
    opt did_compact == True
        Runner-->>TUI: yield ContextCompacted
        TUI->>Trace: tracer.log_event(event)
    end
    Agent-->>Runner: CallToolsNode -> FunctionToolCallEvent(tool, args)
    Runner->>Runner: Doom-loop check (MAX_IDENTICAL_TOOL_CALLS = 3)
    Runner-->>TUI: yield ToolCallStarted
    TUI->>Trace: tracer.log_event(event)
    Agent->>Gate: gated_tool(**kwargs)
    Gate->>Policy: evaluate(tool_name, kwargs)
    Policy-->>Gate: (ALLOW | ASK | DENY, reason)
    opt Decision.ASK
        Gate->>TUI: approver(tool_name, kwargs) -> [y/N/a]
        User->>TUI: "y" (or "a" for session auto-approve)
        TUI-->>Gate: True
    end
    alt File Tool (write_file / edit_file)
        Gate->>Tools: write_file / edit_file -> _resolve_path() -> _is_secret_path()
        Tools->>Diag: check_file_diagnostics(target)
        Diag-->>Tools: "" or "SyntaxError / F821 / JSONDecodeError..."
    else Shell Tool (run_bash)
        Gate->>Tools: make_bash_tool().run_bash() -> clamp timeout (1..120s)
        Tools->>Sandbox: sandbox.run(command, workdir, timeout_seconds)
        Sandbox->>Sandbox: _ensure_started() -> _ensure_daemon_running() (asks [Y/n] if interactive)
        Sandbox->>Sandbox: subprocess.run(["docker", "exec", ...])
        Sandbox-->>Tools: CommandResult(exit_code, stdout, stderr, timed_out)
        Tools->>Tools: _truncate_head_tail(output) (4k head + 11k tail)
    end
    Tools-->>Agent: formatted tool output string
    Agent-->>Runner: FunctionToolResultEvent(part=ToolReturnPart)
    Runner-->>TUI: yield ToolCallFinished
    Agent-->>Runner: Final LLM text + run.result.usage
    Runner->>Agent: self.agent.message_history = run.result.all_messages()
    Runner-->>TUI: yield AssistantReply(text, input_tokens, output_tokens, requests)
    TUI->>Trace: tracer.log_event(event)
    TUI-->>User: Rich Panel(Markdown(text), subtitle="steps • tokens")
    User->>TUI: /exit
    CLI->>Agent: finally: agent.close()
    Agent->>Sandbox: self.sandbox.close() -> docker rm -f <id>
```

---

## Phase 1: Startup & Wiring (`cli.py` Composition Root)

When you run:
```bash
uv run maverick-harness --sandbox docker --trace traces/session.jsonl
```
or headlessly (e.g., via Harbor / Terminal-Bench):
```bash
uv run maverick-harness --container-mode --auto-approve --max-steps 50 --prompt "..." --trace traces/run.jsonl
```

1. **Entrypoint (`pyproject.toml` -> `src/maverick_harness/cli.py`)**
   - `[project.scripts]` maps `maverick-harness` -> `maverick_harness.cli:main`.
   - Click parses flags (`--model`, `--read-only`, `--max-steps`, `--auto-approve`, `--prompt`, `--trace`, `--sandbox`, `--docker-image`, `--container-mode`).
   - Sets `PYDANTIC_AI_NO_BANNER=1` and (if `--container-mode`) `MAVERICK_CONTAINER_MODE=1`.

2. **Backend & Policy Construction (`cli.main`)**
   - **Sandbox selection:**
     - `sandbox_type == "docker"` -> `DockerSandbox(image=docker_image, daemon_approver=...)`:
       - Interactive TUI passes `_approve_docker_start` (`[Y/n]` prompt if Docker daemon is stopped).
       - Headless (`--prompt`) passes `daemon_approver=None` (auto-starts cleanly).
     - Else -> `LocalSandbox(allow_outside_workspace=container_mode)`.
   - **Permission policy:** `PermissionPolicy(auto_approve=auto_approve, container_mode=container_mode)` (`permissions/policy.py`).
     - Supports custom `read_only_tools: set[str]` so non-coding harnesses (e.g., financial) can plug in their own read-only tool names.

3. **Agent, Context & Tool Registration (`agent/loop.py` -> `CodingAgent.__init__`)**
   - **Domain-agnostic hooks:** Accepts optional `tools: list[Callable]` and `system_prompt: str` overrides so any external domain harness can reuse the full engine directly.
   - **Model routing (`agent/factory.py` -> `create_model`):** Loads `.env`, splits `provider:model_name`, validates `OPENAI_API_KEY` or `OPENROUTER_API_KEY`, and returns `OpenAIResponsesModel` or `OpenRouterModel`.
   - **System prompt assembly (`agent/prompts.py` -> `build_system_prompt`):**
     1. `_build_env_snapshot(cwd)`: OS, Python version, available CLIs (`git`, `uv`, `pytest`, `ruff`, `gcc`, `rg`, `docker`), top-level entries.
     2. `load_project_memory(cwd)` (`context/memory.py`): Auto-discovers `MAVERICK.md`, `AGENTS.md`, `CLAUDE.md` (capped at `8,000` chars).
     3. `format_skills_catalog(cwd)` (`context/skills.py`): Scans `.maverick/skills/*/SKILL.md` frontmatter and injects ONLY `name` + 1-line `description` (progressive disclosure).
     4. Workflow instructions (`read_only` vs. full) + `AUTONOMOUS` execution rules (when `autonomous=True` in headless `--prompt` mode).
   - **Tool registry (`tools/registry.py` -> `get_tools`):**
     - `READ_ONLY_TOOLS`: `[read_file, glob_files, grep_search, load_skill]`.
     - Full mode adds: `[write_file, edit_file, make_bash_tool(self.sandbox)]`.
   - **Permission wrapping (`permissions/gate.py` -> `wrap_tool_with_permission`):**
     - Wraps every tool with `@wraps(tool_fn)` (preserving name, type hints, and docstring for Pydantic AI's JSON tool schema) and registers via `self._agent.tool_plain(gated)`.

4. **Runner & Frontend Launch (`cli.main`)**
   - Wraps `CodingAgent` in `HarnessRunner(agent)` (`harness/runner.py`), initializing `self._lock = asyncio.Lock()` and `self.max_context_tokens = 32_000`.
   - Runs `_run_headless(...)` (if `--prompt`) or `run_tui(...)` (interactive), always inside `try ... finally: agent.close()`.

---

## Phase 2: Turn Execution, Mid-Turn Compaction & Tool Dispatch

1. **Input & TUI Commands (`tui/app.py` -> `run_tui`)**
   - `PromptSession.prompt_async("\nyou > ")` reads user input asynchronously.
   - Local slash commands:
     - `/clear` -> `runner.reset()` -> `agent.reset()`.
     - `/compact` -> `runner.compact_now()` -> `compact_messages(agent.message_history)`.
     - `/exit` / `/quit` -> exits cleanly.
   - Any line starting with `!PIN -> <rule>` is automatically preserved verbatim across all future compactions.

2. **Mid-Turn Context Compaction (`harness/runner.py` -> `context/compaction.py`)**
   - Inside `async with self.agent._agent.iter(...) as run:`, on every `ModelRequestNode` (`Agent.is_model_request_node(node)`):
     - Checks `estimate_tokens(run.ctx.state.message_history)` against `self.max_context_tokens`.
     - If exceeded, `maybe_compact()` -> `compact_messages()`:
       1. `extract_pinned_instructions(messages)`: scans all messages for `!PIN -> <rule>` lines (deduplicated, verbatim).
       2. `_extract_first_prompt(messages[0])`: recovers the original user goal cleanly (stripping prior compaction headers).
       3. `_summarize_middle(messages[1:split_idx])`: folds older tool calls/returns into a deterministic 1-line-per-step digest (capped at `6,000` chars).
       4. Aligns `split_idx` onto a `ModelResponse` boundary so no `ToolCallPart`/`ToolReturnPart` pair is ever split.
       5. Places `[PINNED MEMORY — NEVER COMPACT — READ BEFORE ANY ACTION]` at the very top of `new_messages[0]`, writes back to `run.ctx.state.message_history`, and yields `ContextCompacted`.

3. **Tool Call Interception & Doom-Loop Check (`HarnessRunner.run_turn`)**
   - On `CallToolsNode` (`Agent.is_call_tools_node(node)`), streams `FunctionToolCallEvent` and `FunctionToolResultEvent`:
     - Tracks `recent_calls`; 3 identical consecutive `(tool_name, args)` calls trigger `RunError("Doom-loop detected...")` and abort the turn cleanly.
     - Yields `ToolCallStarted` -> tool runs -> yields `ToolCallFinished` (from `event.part.content` and `event.part.tool_name`).

4. **Permission Evaluation (`permissions/gate.py` -> `permissions/policy.py`)**
   - `PermissionPolicy.evaluate(tool_name, kwargs)`:
     1. **Hard `DENY` first** (`ALWAYS_DENY_BASH_PATTERNS`: `rm -rf /`, `mkfs`/`dd`/`shutdown`/`reboot`, fork bombs; plus `HOST_ONLY_DENY_BASH_PATTERNS`: `sudo`, `curl | sh` when `container_mode=False`).
     2. **Read-only auto-`ALLOW`** (`tool_name in self.read_only_tools`, including `load_skill`).
     3. **Mutating tools:** `ALLOW` if `auto_approve=True`, else `ASK` -> calls `make_terminal_approver(...).approve()` (`[y/N/a]`) or denies if `approver is None`.

5. **Tool Execution Paths**
   - **File & Search Tools (`tools/files.py` + `context/diagnostics.py`):**
     - `_resolve_path(path)` blocks workspace escapes (unless `MAVERICK_CONTAINER_MODE == "1"`) and blocks secrets (`_is_secret_path`: `.env`, `.env.*` except templates, `*.pem`, `*.key`, `id_rsa`).
     - `_resolve_glob(pattern)` splits static absolute prefixes (e.g., `/app/**/*.py` -> `Path("/app"), "**/*.py"`) so `Path.glob` never raises `NotImplementedError`.
     - `write_file` & `edit_file` immediately call `check_file_diagnostics(target)` (`ast.parse` + `ruff --select E9,F63,F7,F82` for `.py`, `json.loads` for `.json`, `bash -n` for `.sh`, `gcc -fsyntax-only` for `.c`) and append `⚠️ Diagnostics:` if any error is detected.
   - **Skill Loader (`context/skills.py` -> `load_skill`):**
     - Looks up `name` in `discover_skills()` and returns the full `SKILL.md` body on demand.
   - **Shell Tool (`tools/shell.py` -> `sandbox/local.py` or `sandbox/docker.py`):**
     - `make_bash_tool(sandbox)` clamps `timeout_seconds` to `1..120`, delegates to `sandbox.run(...)`, and applies `_truncate_head_tail()` (`4,000` head + `11,000` tail chars).
     - `DockerSandbox`: `_resolve_container_workdir` -> `_ensure_started` -> `_ensure_daemon_running` (with optional `[Y/n]` prompt) -> `docker run -d --rm -v <workspace>:/workspace --network none --memory 1g --cpus 2 --pids-limit 256` -> `docker exec`.

6. **Completion, Usage & Tracing**
   - On completion, `HarnessRunner.run_turn` updates `self.agent.message_history = run.result.all_messages()`, reads `usage = run.result.usage`, and yields `AssistantReply(text, input_tokens, output_tokens, requests)`.
   - Both `run_tui` and `_run_headless` log every `HarnessEvent` to `TraceLogger.log_event()` (append-only UTC JSONL) when `--trace` is passed.

---

## Phase 3: Shutdown & Benchmark Adapter

- **Shutdown:** `cli.main`'s `finally:` block calls `agent.close()` -> `self.sandbox.close()` (`docker rm -f <container_id>` for `DockerSandbox`).
- **Harbor / Terminal-Bench Adapter (`benchmarks/harbor_agent.py`):**
  - Strictly isolated outside `src/maverick_harness/`.
  - `MaverickHarborAgent.setup()`: uploads `src/`, `pyproject.toml`, `README.md` into `/opt/maverick`, bootstraps `curl`/`uv` if needed, and installs Maverick into an isolated `/opt/maverick/.venv` (Python 3.12).
  - `MaverickHarborAgent.run()`: invokes `/opt/maverick/.venv/bin/maverick-harness --container-mode --auto-approve --max-steps 50 --trace ... --prompt ...` and writes `maverick_run.log`.

---

## Quick File-to-Function Reference

| File | Key Classes / Functions | Role |
| :--- | :--- | :--- |
| `src/maverick_harness/cli.py` | `main()`, `_run_headless()` | CLI entrypoint, flags (`--container-mode`, `--sandbox`, `--trace`), composition root |
| `src/maverick_harness/tui/app.py` | `run_tui()`, `make_terminal_approver()` | Interactive REPL (`/compact`, `/clear`, `/exit`), Rich panels, `[y/N/a]` prompt |
| `src/maverick_harness/harness/events.py` | `ToolCallStarted`, `ToolCallFinished`, `ContextCompacted`, `AssistantReply`, `RunError` | Framework-agnostic Pydantic event contract |
| `src/maverick_harness/harness/runner.py` | `HarnessRunner.run_turn()`, `compact_now()`, `reset()` | Single-flight lock, mid-turn compaction, `agent.iter()` streaming, doom-loop guard |
| `src/maverick_harness/harness/trace.py` | `TraceLogger.log_event()` | Append-only UTC JSONL trajectory logger |
| `src/maverick_harness/agent/factory.py` | `create_model()` | `.env` loading + `openai:` / `openrouter:` provider routing |
| `src/maverick_harness/agent/prompts.py` | `build_system_prompt()`, `_build_env_snapshot()` | System prompt + env snapshot + memory + skills catalog + `autonomous` mode |
| `src/maverick_harness/agent/loop.py` | `CodingAgent`, `run_turn()`, `reset()`, `close()` | Domain-agnostic agent wrapper (custom `tools`, `system_prompt`, `policy`, `sandbox`) |
| `src/maverick_harness/context/memory.py` | `load_project_memory()` | Auto-discovers `MAVERICK.md`, `AGENTS.md`, `CLAUDE.md` |
| `src/maverick_harness/context/diagnostics.py` | `check_file_diagnostics()` | Instant non-executing `.py`/`.json`/`.sh`/`.c` static checks after edits |
| `src/maverick_harness/context/compaction.py` | `estimate_tokens()`, `extract_pinned_instructions()`, `compact_messages()`, `maybe_compact()` | Mid-turn compaction preserving `!PIN ->` rules verbatim & valid tool-call pairs |
| `src/maverick_harness/context/skills.py` | `discover_skills()`, `format_skills_catalog()`, `load_skill()` | Progressive-disclosure `.maverick/skills/*/SKILL.md` loader |
| `src/maverick_harness/permissions/policy.py` | `Decision`, `PermissionPolicy.evaluate()` | Configurable `read_only_tools`, `container_mode`, `ALLOW` / `ASK` / `DENY` rules |
| `src/maverick_harness/permissions/gate.py` | `wrap_tool_with_permission()` | `@wraps` decorator enforcing `PermissionPolicy` before tool execution |
| `src/maverick_harness/tools/registry.py` | `get_tools()` | Returns `READ_ONLY_TOOLS` (incl. `load_skill`) or full toolset bound to `sandbox` |
| `src/maverick_harness/tools/files.py` | `read_file()`, `write_file()`, `edit_file()`, `glob_files()`, `grep_search()`, `_resolve_glob()` | Workspace-confined, secret-filtered, diagnostic-hooked file & regex search tools |
| `src/maverick_harness/tools/shell.py` | `make_bash_tool()`, `_truncate_head_tail()` | Timeout clamping, sandbox delegation, 4k head + 11k tail log truncation |
| `src/maverick_harness/sandbox/base.py` | `CommandResult`, `SandboxBackend` | Execution backend Protocol contract |
| `src/maverick_harness/sandbox/local.py` | `LocalSandbox.run()`, `_resolve_workdir()`, `close()` | Host `subprocess.run` backend (supports `allow_outside_workspace`) |
| `src/maverick_harness/sandbox/docker.py` | `DockerSandbox.run()`, `_ensure_started()`, `_ensure_daemon_running()`, `close()` | Isolated persistent Linux container backend + macOS `[Y/n]` daemon auto-start |
| `benchmarks/harbor_agent.py` | `MaverickHarborAgent.setup()`, `run()` | Isolated Terminal-Bench / Harbor adapter |
