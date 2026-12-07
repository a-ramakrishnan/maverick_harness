# Maverick Harness — Command Workflow (Function-Level Trace)

> End-to-end execution map showing how a command travels through `maverick_harness` from CLI invocation down to every module, class, and function (**Lessons 1–8 Complete**).

---

## High-Level Sequence Diagram

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant CLI as cli.py<br/>main() / _run_headless() / _run_swarm_cli() / _run_eval_cli()
    participant TUI as tui/app.py<br/>run_tui() / approve()
    participant Runner as harness/runner.py<br/>HarnessRunner.run_turn()
    participant Compact as context/compaction.py<br/>maybe_compact()
    participant Trace as harness/trace.py<br/>TraceLogger
    participant Agent as agent/loop.py<br/>CodingAgent (_agent)
    participant Delegate as agents/delegate.py<br/>delegate_task()
    participant Gate as permissions/gate.py<br/>wrap_tool_with_permission()
    participant Policy as permissions/policy.py<br/>PermissionPolicy
    participant Tools as tools/files.py & shell.py
    participant Diag as context/diagnostics.py<br/>check_file_diagnostics()
    participant Sandbox as sandbox/docker.py<br/>DockerSandbox

    User->>CLI: uv run maverick-harness --agent build --sandbox docker
    CLI->>CLI: Build Sandbox, PermissionPolicy, build_agent_from_spec(), HarnessRunner
    CLI->>TUI: asyncio.run(run_tui(runner, ...))
    User->>TUI: "Fix bug in app.py" (or "!PIN -> NEVER TOUCH /etc")
    TUI->>Runner: async for event in runner.run_turn(user_input)
    Runner-->>TUI: yield TurnStarted(prompt, agent_name)
    TUI->>Trace: tracer.log_event(event)
    Runner->>Agent: async with self.agent._agent.iter(prompt, message_history, limits, usage)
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
    alt Subagent Delegation (delegate_task)
        Gate->>Delegate: await delegate_task(agent_name, task)
        Delegate->>Delegate: Isolated CodingAgent.run_turn_async(task) (no recursion)
        Delegate-->>Agent: Summary (capped at 6,000 chars) + usage rollup
    else File Tool (write_file / edit_file)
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
    Runner-->>TUI: yield ToolCallFinished(output_preview, full_output, usage)
    Agent-->>Runner: Final LLM text + combined RunUsage (parent + subagents)
    Runner->>Agent: self.agent.message_history = run.result.all_messages()
    Runner-->>TUI: yield AssistantReply(text, input/output/cache_read tokens, requests)
    TUI->>Trace: tracer.log_event(event)
    TUI-->>User: Rich Panel(Markdown(text), subtitle="steps • tokens")
    User->>TUI: /exit
    CLI->>Agent: finally: agent.close()
    Agent->>Sandbox: self.sandbox.close() -> docker rm -f <id>
```

---

## Phase 1: Startup & Modes (`cli.py` Composition Root)

`maverick-harness` supports four mutually exclusive execution modes:
- **Interactive TUI** (default): `uv run maverick-harness --agent build --sandbox docker`
- **Headless Single-Turn** (`--prompt`): `uv run maverick-harness --container-mode --auto-approve --max-steps 80 --prompt "..." --trace traces/run.jsonl`
- **Parallel Swarm** (`--swarm-file`): `uv run maverick-harness --swarm-file tasks.json --concurrency 4 --trace traces/`
- **Graded Eval Suite** (`--eval-file`): `uv run maverick-harness --eval-file tasks/maverick_evals.json --eval-output report.json`

1. **Backend & Policy Construction (`cli.main`)**
   - `PermissionPolicy(auto_approve=..., container_mode=...)` is the single source of truth for workspace/container guards (no global env vars). Supports custom `read_only_tools: set[str]` for non-coding domains.
   - `DockerSandbox` (isolated `--network none`, `--memory 1g`, `--cpus 2`, `--pids-limit 256`, macOS `[Y/n]` daemon auto-start) or `LocalSandbox(allow_outside_workspace=container_mode)`.

2. **Agent Construction (`agents/delegate.py` -> `build_agent_from_spec` -> `CodingAgent`)**
   - Resolves `AgentSpec` from `BUILTIN_AGENTS` (`build`, `plan`, `explore`, `reviewer`) or a custom domain catalog.
   - Wires `delegate_task` only when `spec.can_delegate` and not read-only (blocks recursion & mutating subagents by default).
   - **Model routing (`agent/factory.py` -> `create_model`)**: routes `openai:` to `OpenAIResponsesModel` (default `openai:gpt-6.1-terra`) and `openrouter:` to `OpenRouterModel`.
   - **System prompt (`agent/prompts.py`)**: environment snapshot + `load_project_memory` (`MAVERICK.md`/`AGENTS.md`/`CLAUDE.md`) + progressive-disclosure skills catalog (`.maverick/skills/*/SKILL.md`) + role & subagent catalog.
   - **Tools (`tools/registry.py`)**: `make_file_tools(allow_outside_workspace=policy.container_mode)`, `load_skill`, and `make_bash_tool(sandbox)`, all wrapped with sync/async `wrap_tool_with_permission`.

---

## Phase 2: Turn Execution, Compaction, Delegation & Tracing

1. **Turn Lifecycle (`harness/runner.py` -> `HarnessRunner.run_turn`)**
   - Emits `TurnStarted(prompt, agent_name)` first so every JSONL trace is self-contained for replay and eval promotion.
   - Runs `self.agent._agent.iter(..., usage=run_usage)` under a single-flight `asyncio.Lock` and rolls up parent + subagent usage (`input_tokens`, `output_tokens`, `cache_read_tokens`, `requests`) on `ToolCallFinished`, `AssistantReply`, and `RunError`.
   - **Mid-turn compaction (`context/compaction.py`)**: runs on `ModelRequestNode`, preserves `!PIN -> <rule>` lines verbatim across multiple rounds, and aligns splits on `ModelResponse` boundaries.
   - **Doom-loop guard**: aborts cleanly with `RunError` after 3 identical consecutive `(tool_name, args)` calls.
   - **Delegation trace fidelity**: `ToolCallFinished.full_output` records the complete (6,000-char capped) `delegate_task` result while keeping regular tool logs compact at 200-char previews.

2. **Parallel Swarm & Evals (`harness/swarm.py`, `evals/runner.py`, `evals/replay.py`)**
   - `SwarmRunner`: bounded `asyncio.Semaphore` concurrency, per-task fault isolation & JSONL traces, safe unique ID validation, and full usage aggregation (including `cache_read_tokens`).
   - `EvalRunner` + `grade_case`: declarative checks (`worker_ok`, `must_contain`, `must_not_contain`, `regex_match`, `expected_files`, `verify_command` with 60s timeout) + pluggable `custom_grader`.
   - `evals/replay.py`: `classify_error_message` (shared with Harbor), `analyze_trace`, `replay_trace` (missing-tool check, `LocalSandbox` mutation guard, offline `delegate_task` stubbing, `finally:` model/tool restoration), and `trace_to_eval_case`.

---

## Phase 3: Harbor / Terminal-Bench Adapter (`benchmarks/harbor_agent.py`)

Strictly isolated outside `src/maverick_harness/`:
- `setup()`: uploads `src/`, `pyproject.toml`, `README.md` into `/opt/maverick`, bootstraps `curl`/`uv` if needed, and installs Maverick into `/opt/maverick/.venv` (Python 3.12).
- `run()`: invokes `maverick-harness --container-mode --auto-approve --max-steps 80` via pure POSIX `sh` redirection (`PYTHONUNBUFFERED=1`, `exit=$rc`, `timeout_sec=900`).
- `populate_context_post_run()`: parses `maverick_trace.jsonl` with `extract_trace_summary()` (using shared `classify_error_message`) to report `n_input_tokens`, `n_output_tokens`, `n_cache_tokens`, `requests`, and `error_kind` back to Harbor.

---

## Quick File-to-Function Reference

| File | Key Classes / Functions | Role |
| :--- | :--- | :--- |
| `src/maverick_harness/cli.py` | `main()`, `_run_headless()`, `_run_swarm_cli()`, `_run_eval_cli()` | CLI entrypoint, mode routing, composition root |
| `src/maverick_harness/tui/app.py` | `run_tui()`, `make_terminal_approver()` | Interactive REPL (`/agent`, `/compact`, `/clear`, `/exit`), `[y/N/a]` prompt |
| `src/maverick_harness/harness/events.py` | `TurnStarted`, `ToolCallStarted`, `ToolCallFinished`, `ContextCompacted`, `AssistantReply`, `RunError` | Framework-agnostic Pydantic event contract |
| `src/maverick_harness/harness/runner.py` | `HarnessRunner.run_turn()`, `compact_now()`, `reset()` | Single-flight lock, mid-turn compaction, live usage, doom-loop guard |
| `src/maverick_harness/harness/swarm.py` | `SwarmTask`, `SwarmRunner`, `SwarmReport`, `load_swarm_tasks()` | Bounded parallel worker orchestration & fault isolation |
| `src/maverick_harness/harness/trace.py` | `TraceLogger.log_event()` | Append-only UTC JSONL trajectory logger |
| `src/maverick_harness/agent/factory.py` | `DEFAULT_MODEL`, `create_model()` | `.env` loading + `OpenAIResponsesModel` / `OpenRouterModel` routing |
| `src/maverick_harness/agent/prompts.py` | `build_system_prompt()`, `_build_env_snapshot()` | System prompt + env snapshot + memory + skills + `autonomous` mode |
| `src/maverick_harness/agent/loop.py` | `CodingAgent`, `run_turn()`, `run_turn_async()`, `reset()`, `close()` | Domain-agnostic agent wrapper with sync/async turns & usage tracking |
| `src/maverick_harness/agents/catalog.py` | `AgentSpec`, `BUILTIN_AGENTS`, `get_agent_spec()`, `format_subagent_catalog()` | Swappable agent persona registry (`build`, `plan`, `explore`, `reviewer`) |
| `src/maverick_harness/agents/delegate.py` | `make_delegate_tool()`, `build_agent_from_spec()` | Async isolated subagent delegation with recursion/mutation guards & usage rollup |
| `src/maverick_harness/context/memory.py` | `load_project_memory()` | Auto-discovers `MAVERICK.md`, `AGENTS.md`, `CLAUDE.md` |
| `src/maverick_harness/context/diagnostics.py` | `check_file_diagnostics()` | Instant non-executing `.py`/`.json`/`.sh`/`.c` static checks after edits |
| `src/maverick_harness/context/compaction.py` | `estimate_tokens()`, `extract_pinned_instructions()`, `compact_messages()`, `maybe_compact()` | Mid-turn compaction preserving `!PIN ->` rules verbatim & valid tool-call pairs |
| `src/maverick_harness/context/skills.py` | `discover_skills()`, `format_skills_catalog()`, `load_skill()` | Progressive-disclosure `.maverick/skills/*/SKILL.md` loader |
| `src/maverick_harness/evals/runner.py` | `EvalCase`, `EvalRunner`, `EvalReport`, `grade_case()`, `load_eval_suite()` | Declarative eval suite execution & deterministic + custom grading |
| `src/maverick_harness/evals/replay.py` | `classify_error_message()`, `analyze_trace()`, `replay_trace()`, `trace_to_eval_case()` | Failure classification, safe offline trajectory replay, regression promotion |
| `src/maverick_harness/permissions/policy.py` | `Decision`, `PermissionPolicy.evaluate()` | Configurable `read_only_tools`, `container_mode`, `ALLOW` / `ASK` / `DENY` |
| `src/maverick_harness/permissions/gate.py` | `wrap_tool_with_permission()` | Sync/async `@wraps` decorator enforcing `PermissionPolicy` |
| `src/maverick_harness/tools/registry.py` | `get_tools()` | Returns read-only or full toolset bound to `sandbox` & `container_mode` |
| `src/maverick_harness/tools/files.py` | `make_file_tools()`, `_resolve_glob()`, `_is_secret_path()` | Workspace-confined, secret-filtered, diagnostic-hooked file & regex tools |
| `src/maverick_harness/tools/shell.py` | `make_bash_tool()`, `_truncate_head_tail()` | Timeout clamping, sandbox delegation, 4k head + 11k tail truncation |
| `src/maverick_harness/sandbox/base.py` | `CommandResult`, `SandboxBackend` | Execution backend Protocol contract |
| `src/maverick_harness/sandbox/local.py` | `LocalSandbox.run()`, `_resolve_workdir()`, `close()` | Host `subprocess.run` backend |
| `src/maverick_harness/sandbox/docker.py` | `DockerSandbox.run()`, `_ensure_started()`, `_ensure_daemon_running()`, `close()` | Isolated persistent Linux container backend + macOS `[Y/n]` daemon auto-start |
| `benchmarks/harbor_agent.py` | `MaverickHarborAgent`, `extract_trace_summary()` | Isolated Terminal-Bench / Harbor adapter |
