# Maverick Harness — Command Workflow (Function-Level Trace)

> End-to-end execution map showing exactly how a command travels through `maverick_harness` from CLI invocation down to every module, class, and function (as of **Lesson 3**).

---

## High-Level Sequence Diagram

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant CLI as cli.py<br/>main() / _run_headless()
    participant TUI as tui/app.py<br/>run_tui() / approve()
    participant Runner as harness/runner.py<br/>HarnessRunner.run_turn()
    participant Trace as harness/trace.py<br/>TraceLogger
    participant Agent as agent/loop.py<br/>CodingAgent (_agent)
    participant Gate as permissions/gate.py<br/>gated_tool()
    participant Policy as permissions/policy.py<br/>PermissionPolicy
    participant Tool as tools/shell.py<br/>make_bash_tool().run_bash()
    participant Sandbox as sandbox/docker.py<br/>DockerSandbox

    User->>CLI: uv run maverick-harness --sandbox docker
    CLI->>CLI: Build Sandbox, PermissionPolicy, CodingAgent, HarnessRunner
    CLI->>TUI: asyncio.run(run_tui(runner, ...))
    User->>TUI: "Run 'uname -a && pwd'"
    TUI->>Runner: async for event in runner.run_turn(user_input)
    Runner->>Agent: async with self.agent._agent.iter(prompt, message_history, limits)
    Agent-->>Runner: CallToolsNode -> FunctionToolCallEvent(run_bash, args)
    Runner->>Runner: Doom-loop check (MAX_IDENTICAL_TOOL_CALLS = 3)
    Runner-->>TUI: yield ToolCallStarted
    TUI->>Trace: tracer.log_event(event)
    Agent->>Gate: gated_tool(command="uname -a && pwd")
    Gate->>Policy: evaluate("run_bash", kwargs)
    Policy-->>Gate: (Decision.ASK, reason)
    Gate->>TUI: approver("run_bash", kwargs) -> [y/N/a]
    User->>TUI: "y"
    TUI-->>Gate: True
    Gate->>Tool: run_bash(command="uname -a && pwd", workdir=".", timeout_seconds=30)
    Tool->>Tool: clamp timeout_seconds (1..120)
    Tool->>Sandbox: sandbox.run(command, workdir, timeout_seconds)
    Sandbox->>Sandbox: _resolve_container_workdir(".") -> "/workspace"
    Sandbox->>Sandbox: _ensure_started() -> _ensure_daemon_running() -> docker run -d
    Sandbox->>Sandbox: subprocess.run(["docker", "exec", ...])
    Sandbox-->>Tool: CommandResult(exit_code=0, stdout="Linux ...", stderr="")
    Tool->>Tool: _truncate_head_tail(output)
    Tool-->>Agent: formatted string ("exit_code: 0\n--- stdout ---\n...")
    Agent-->>Runner: FunctionToolResultEvent
    Runner-->>TUI: yield ToolCallFinished
    Agent-->>Runner: Final LLM text + RunUsage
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

1. **Entrypoint (`pyproject.toml` -> `src/maverick_harness/cli.py`)**
   - `[project.scripts]` maps `maverick-harness` -> `maverick_harness.cli:main`.
   - Click parses flags (`--model`, `--read-only`, `--max-steps`, `--auto-approve`, `--prompt`, `--trace`, `--sandbox`, `--docker-image`) and calls `cli.main(...)`.
   - Sets `PYDANTIC_AI_NO_BANNER=1`.

2. **Backend & Policy Construction (`cli.main`)**
   - **Sandbox selection:**
     - If `sandbox_type == "docker"` -> `DockerSandbox(image=docker_image)` (`sandbox/docker.py`: verifies `docker` CLI exists via `shutil.which("docker")`; does **not** start a container yet—lazy startup).
     - Else -> `LocalSandbox()` (`sandbox/local.py`: stores `self.workspace_root = Path.cwd().resolve()`).
   - **Permission policy:** `PermissionPolicy(auto_approve=auto_approve)` (`permissions/policy.py`).
   - **Approver callback:**
     - Headless (`--prompt` set): `approver = None` (mutating tools require `--auto-approve`).
     - Interactive TUI: `approver = None if auto_approve else make_terminal_approver(console, policy)` (`tui/app.py`).

3. **Agent & Tool Registration (`agent/loop.py` -> `CodingAgent.__init__`)**
   - `create_model(model_spec)` (`agent/factory.py`):
     - Calls `load_dotenv()`.
     - Splits `"provider:model_name"` (e.g. `"openai:gpt-5-mini"` or `"openrouter:anthropic/claude-sonnet-4"`).
     - Validates `OPENAI_API_KEY` or `OPENROUTER_API_KEY` and returns `OpenAIChatModel(OpenAIProvider)` or `OpenRouterModel(OpenRouterProvider)`.
   - `build_system_prompt(read_only=read_only)` (`agent/prompts.py`):
     - Calls `_build_env_snapshot(cwd)` (OS, Python version, `shutil.which` CLI probe, top-level entries excluding `.env` / `.git` / `.venv`).
     - Selects `read_only` or full workflow instructions.
   - `get_tools(read_only=read_only, sandbox=self.sandbox)` (`tools/registry.py`):
     - Always includes `READ_ONLY_TOOLS`: `[read_file, glob_files, grep_search]`.
     - If `not read_only`: adds `[write_file, edit_file, make_bash_tool(self.sandbox)]`.
   - **Permission wrapping loop:**
     - For each `tool_fn`, calls `wrap_tool_with_permission(tool_fn, self.policy, approver)` (`permissions/gate.py`).
     - `@wraps(tool_fn)` preserves `__name__`, type annotations, and `__doc__` so Pydantic AI generates the exact original JSON tool schema.
     - Registers each `gated_tool` onto `self._agent.tool_plain(gated)`.

4. **Runner & Frontend Launch (`cli.main`)**
   - Wraps `CodingAgent` in `HarnessRunner(agent)` (`harness/runner.py`), initializing `self._lock = asyncio.Lock()`.
   - Branches on `prompt`:
     - **Headless:** `asyncio.run(_run_headless(runner, prompt, trace_path=trace))` -> exits with `0` (success) or `1` (`RunError`).
     - **Interactive TUI:** `asyncio.run(run_tui(runner, read_only=read_only, trace_path=trace, console=console))`.
   - Both paths are wrapped in `try ... finally: agent.close()`.

---

## Phase 2: Turn Execution & Event Streaming (Function-Level Trace)

Suppose the user enters: `"Run 'uname -a && pwd' using run_bash"`.

1. **Input Capture (`tui/app.py` -> `run_tui`)**
   - `PromptSession.prompt_async("\nyou > ")` reads user input without blocking the event loop.
   - Checks local slash commands (`/exit`, `/quit`, `/clear` -> `runner.reset()` -> `agent.reset()`).
   - Iterates `async for event in runner.run_turn(user_input):`.

2. **Single-Flight Graph Iteration (`harness/runner.py` -> `HarnessRunner.run_turn`)**
   - Acquires `async with self._lock:` (prevents concurrent turns from corrupting `message_history`).
   - Creates `UsageLimits(request_limit=self.agent.max_steps)` and `recent_calls = []`.
   - Enters `async with self.agent._agent.iter(user_prompt, message_history=..., usage_limits=limits) as run:`.
   - Pydantic AI sends the system prompt + `message_history` + tool JSON schemas + user prompt to the LLM.
   - LLM responds with a tool call request: `run_bash(command="uname -a && pwd")`.
   - Graph enters `CallToolsNode` (`Agent.is_call_tools_node(node)` is `True`).

3. **Tool Call Interception & Doom-Loop Check (`HarnessRunner.run_turn`)**
   - Opens `async with node.stream(run.ctx) as stream:`.
   - Receives `FunctionToolCallEvent`:
     - Builds signature `sig = (event.part.tool_name, str(event.part.args))`.
     - Appends to `recent_calls`. If the last `3` signatures are identical (`MAX_IDENTICAL_TOOL_CALLS = 3`), yields `RunError("Doom-loop detected...")` and returns early.
     - Otherwise yields `ToolCallStarted(tool_name=sig[0], args=sig[1])`.
   - `run_tui` / `_run_headless` receives `ToolCallStarted`:
     - If `tracer` is active -> `TraceLogger.log_event(event)` appends a timestamped JSON line to `--trace`.
     - Prints `⚡ run_bash {"command": "uname -a && pwd"}`.

4. **Permission Evaluation (`permissions/gate.py` -> `gated_tool`)**
   - Pydantic AI invokes the registered `gated_tool(**kwargs)` in a worker thread.
   - Calls `policy.evaluate("run_bash", kwargs)` (`permissions/policy.py`):
     1. **Hard `DENY` check first** (runs even if `auto_approve=True`): tests `command` against `DANGEROUS_BASH_PATTERNS` (`rm -rf /`, `sudo`, `mkfs`/`dd`, `curl | sh`, fork bomb). If matched -> returns `(Decision.DENY, reason)` -> `gated_tool` returns `"Permission denied..."` string to the LLM.
     2. **Read-only check:** if `tool_name in READ_ONLY_TOOL_NAMES` -> `(Decision.ALLOW, ...)`.
     3. **Mutating tool check:** if `self.auto_approve` -> `(Decision.ALLOW, ...)`, else -> `(Decision.ASK, ...)`.
   - On `Decision.ASK`:
     - If `approver is None` (headless without `--auto-approve`) -> returns `"Permission denied..."`.
     - Otherwise calls `make_terminal_approver(...).approve("run_bash", kwargs)` (`tui/app.py`):
       - Renders yellow Rich `Panel` (`Approval Required`) and prompts `[y/N/a (always)]`.
       - `'a'` sets `policy.auto_approve = True` and returns `True`; `'y'`/`'yes'` returns `True`; anything else returns `False` (returning a denial string to the LLM).

5. **Shell Tool Adapter (`tools/shell.py` -> `make_bash_tool().run_bash`)**
   - Clamps `timeout_seconds` into `[MIN_TIMEOUT_SECONDS=1, MAX_TIMEOUT_SECONDS=120]`.
   - Calls `sandbox.run(command=command, workdir=workdir, timeout_seconds=clamped)`.

6. **Sandbox Execution**
   - **If `DockerSandbox` (`sandbox/docker.py`):**
     1. `_resolve_container_workdir(workdir)`: verifies `(workspace_root / workdir).resolve().is_relative_to(workspace_root)` and maps it to POSIX `/workspace/<rel>`.
     2. `_ensure_started()`: if `_container_id is None`, calls `_ensure_daemon_running()`:
        - `_is_daemon_ready()` checks `docker info`.
        - On macOS (`Darwin`), wakes Docker Desktop (`open -a Docker`) or `colima start` and polls up to `30s`.
        - Launches `docker run -d --rm -v <workspace>:/workspace -w /workspace --memory 1g --cpus 2 --pids-limit 256 --network none <image> sleep infinity` and caches `_container_id`.
     3. Executes `subprocess.run(["docker", "exec", "-w", container_cwd, container_id, "sh", "-c", command], timeout=timeout_seconds)`.
     4. Returns `CommandResult(exit_code, stdout, stderr, timed_out)`.
   - **If `LocalSandbox` (`sandbox/local.py`):**
     1. `_resolve_workdir(workdir)`: verifies workspace confinement and directory existence.
     2. Executes `subprocess.run(command, shell=True, cwd=cwd, timeout=timeout_seconds)`.
     3. Returns `CommandResult`.

7. **Output Formatting & Tool Result Streaming**
   - `make_bash_tool().run_bash` formats `exit_code`, `stdout`, `stderr` and applies `_truncate_head_tail()` (keeps first `4,000` chars + last `11,000` chars so bottom tracebacks are never lost).
   - Pydantic AI emits `FunctionToolResultEvent(part=ToolReturnPart(...))`.
   - `HarnessRunner.run_turn` yields `ToolCallFinished(tool_name=event.part.tool_name, output_preview=content[:200])`.
   - `run_tui` logs to `TraceLogger` and prints `✓ run_bash ...`.

8. **Next LLM Iteration & Final Reply**
   - Pydantic AI feeds the tool output back to the LLM (`ModelRequestNode`).
   - The LLM either calls another tool (repeating steps 3–7) or produces a final text response (`End` node).
   - `HarnessRunner.run_turn` updates `self.agent.message_history = run.result.all_messages()`, reads `usage = run.result.usage`, and yields `AssistantReply(text, input_tokens, output_tokens, requests)`.
   - `run_tui` logs to `TraceLogger` and prints the Rich `Panel(Markdown(event.text), subtitle="steps • tokens")`.
   - `_run_headless` logs to `TraceLogger`, writes `event.text` to `stdout`, and writes `[usage]` to `stderr`.

---

## Phase 3: File & Search Tool Path (`tools/files.py`)

When the LLM calls `read_file`, `write_file`, `edit_file`, `glob_files`, or `grep_search`:
1. Passes through `gated_tool` -> `PermissionPolicy.evaluate()`:
   - `read_file`, `glob_files`, `grep_search` -> `Decision.ALLOW` (no prompt).
   - `write_file`, `edit_file` -> `Decision.ASK` (prompts `[y/N/a]` unless `auto_approve=True`).
2. Inside `tools/files.py`:
   - `_resolve_path(path)` resolves `(Path.cwd() / path).resolve()`, rejects escapes (`not target.is_relative_to(root)`), and rejects secrets via `_is_secret_path(target)` (`.env`, `.env.*` except templates, `*.pem`, `*.key`, `id_rsa`, etc.).
   - `edit_file` checks exact match count (`0` -> scans for first non-empty line and returns nearby line numbers as a hint; `>1` -> asks for more context; `1` -> replaces in place).
   - `grep_search` compiles Python regex (`re.compile`), skips `IGNORED_DIRS` and `_is_secret_path`, and caps at 100 matches.

---

## Phase 4: Shutdown & Cleanup

When the user types `/exit`, presses `Ctrl+C` / `Ctrl+D`, or a headless `--prompt` run finishes:
1. `cli.main`'s `finally:` block calls `agent.close()` (`agent/loop.py`).
2. `CodingAgent.close()` calls `self.sandbox.close()`.
3. For `DockerSandbox`: runs `docker rm -f <self._container_id>` and resets `_container_id = None` (leaving zero orphaned containers).

---

## Quick File-to-Function Reference

| File | Key Classes / Functions | Role |
| :--- | :--- | :--- |
| `src/maverick_harness/cli.py` | `main()`, `_run_headless()` | CLI entrypoint, flag parsing, composition root, `finally: agent.close()` |
| `src/maverick_harness/tui/app.py` | `run_tui()`, `make_terminal_approver()` | Interactive REPL, Rich panels, `[y/N/a]` approval prompt |
| `src/maverick_harness/harness/events.py` | `ToolCallStarted`, `ToolCallFinished`, `AssistantReply`, `RunError` | Framework-agnostic Pydantic event contract |
| `src/maverick_harness/harness/runner.py` | `HarnessRunner.run_turn()`, `reset()` | Single-flight lock, `agent.iter()` streaming, doom-loop guard, usage extraction |
| `src/maverick_harness/harness/trace.py` | `TraceLogger.log_event()` | Append-only UTC JSONL trajectory logger |
| `src/maverick_harness/agent/factory.py` | `create_model()` | `.env` loading + `openai:` / `openrouter:` model routing |
| `src/maverick_harness/agent/prompts.py` | `build_system_prompt()`, `_build_env_snapshot()` | System instructions + OS/CLI/workspace snapshot |
| `src/maverick_harness/agent/loop.py` | `CodingAgent`, `run_turn()`, `reset()`, `close()` | Wires model + prompt + permission-gated tools + `message_history` |
| `src/maverick_harness/permissions/policy.py` | `Decision`, `PermissionPolicy.evaluate()` | `ALLOW` / `ASK` / `DENY` rules + dangerous bash regexes |
| `src/maverick_harness/permissions/gate.py` | `wrap_tool_with_permission()` | `@wraps` decorator enforcing `PermissionPolicy` before tool execution |
| `src/maverick_harness/tools/registry.py` | `get_tools()` | Returns `READ_ONLY_TOOLS` or full tool set bound to `sandbox` |
| `src/maverick_harness/tools/files.py` | `read_file()`, `write_file()`, `edit_file()`, `glob_files()`, `grep_search()` | Workspace-confined, secret-filtered file & regex search tools |
| `src/maverick_harness/tools/shell.py` | `make_bash_tool()`, `_truncate_head_tail()` | Timeout clamping, sandbox delegation, head+tail log truncation |
| `src/maverick_harness/sandbox/base.py` | `CommandResult`, `SandboxBackend` | Execution backend Protocol contract |
| `src/maverick_harness/sandbox/local.py` | `LocalSandbox.run()`, `_resolve_workdir()`, `close()` | Host `subprocess.run` backend |
| `src/maverick_harness/sandbox/docker.py` | `DockerSandbox.run()`, `_ensure_started()`, `_ensure_daemon_running()`, `close()` | Isolated persistent Linux container backend + macOS auto-start |
