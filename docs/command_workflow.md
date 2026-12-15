# Mel Harness (`maverick_harness`) — Command Workflow (v0.4.0)

> End-to-end execution map showing how a command travels through `maverick_harness` across the Terminal UI, headless CLI, Web Control Plane (`--serve`), Zed / ACP (`mel acp`), Swarm/Evals, and MCP servers.

---

## High-Level Sequence Diagram

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant Entry as Entry Point<br/>cli.py / server/app.py / acp/server.py
    participant MCP as mcp/ (config, approval, session, toolsets)
    participant Runner as harness/runner.py<br/>HarnessRunner.run_turn()
    participant Compact as context/compaction.py<br/>maybe_compact_with_report()
    participant Trace as harness/trace.py<br/>TraceLogger (0600)
    participant Agent as agent/loop.py<br/>CodingAgent (_agent)
    participant Delegate as agents/delegate.py<br/>delegate_task()
    participant Gate as permissions/gate.py & policy.py
    participant Tools as tools/ (files, shell) & MCPToolset
    participant Diag as context/diagnostics.py
    participant Sandbox as sandbox/ (local / docker)
    participant VCS as vcs/ & store/sessions.py

    User->>Entry: mel | mel --serve | mel acp | mel --prompt | mel --eval-file
    Entry->>MCP: resolve_mcp_config() + approval_state_for_config()
    opt Project .maverick/mcp.json awaiting approval (interactive)
        MCP-->>User: Raw unexpanded summary (env var names, host/runner warnings)
        User->>MCP: Approve / Not now / Decline -> ~/.maverick/mcp_approvals.json (0600)
    end
    Entry->>MCP: McpSession.connect() (parallel, collision filtering)
    Entry->>Agent: build_agent_from_spec(..., mcp_session=mcp_session)
    User->>Entry: Prompt (or "!PIN -> <rule>", or slash command /status, /mcp, /model, /agent, /mode, /compact)
    Entry->>Runner: async for event in runner.run_turn(prompt)
    Runner-->>Entry: yield TurnStarted
    Runner->>Agent: async with self.agent._agent.iter(prompt, message_history, usage)
    Agent-->>Runner: ModelRequestNode
    Runner->>Compact: maybe_compact_with_report(history, max_tokens, overhead_tokens)
    Note over Compact: Preserves !PIN -> rules, shortens tool outputs into OutputStore<br/>(recoverable via recall_output), adaptive shrinkage on tight budgets
    opt did_compact == True
        Runner-->>Entry: yield ContextCompacted
    end
    Agent-->>Runner: CallToolsNode -> FunctionToolCallEvent(tool, args)
    Runner->>Runner: Doom-loop check (MAX_IDENTICAL_TOOL_CALLS = 3)
    Runner-->>Entry: yield ToolCallStarted
    Agent->>Gate: evaluate(tool_name, args) -> ALLOW | ASK | DENY
    opt Decision.ASK
        Gate->>Entry: approver(tool_name, args) (TUI [y/N/a], Web UI banner, or ACP request_permission)
        User->>Entry: Allow once / Allow edits or tool / Deny
        Entry-->>Gate: bool
    end
    alt Subagent Delegation (delegate_task)
        Gate->>Delegate: Isolated CodingAgent reusing parent McpSession (read_only servers only)
        Delegate-->>Agent: Summary (capped at 6,000 chars) + usage rollup
    else Built-in File Tool (read_file / write_file / edit_file / glob / grep / recall_output)
        Gate->>Tools: workspace-confined, secret-filtered file operation
        Tools->>Diag: check_file_diagnostics(target)
    else Built-in Shell Tool (run_bash)
        Gate->>Tools: clamp timeout (1..120s) -> Sandbox.run()
        Tools->>Sandbox: LocalSandbox or DockerSandbox (cancellable process group)
        Sandbox-->>Tools: CommandResult -> head/tail truncation
    else MCP Server Tool (<server>_<tool>)
        Gate->>Tools: MCPToolset.process_tool_call -> format_mcp_tool_result() (text / JSON / binary placeholder)
    end
    Tools-->>Agent: tool return string
    Agent-->>Runner: FunctionToolResultEvent -> yield ToolCallFinished
    Agent-->>Runner: Final reply + RunUsage + duration_ms
    Runner->>Agent: update message_history
    Runner-->>Entry: yield AssistantReply (or AssistantTextDelta stream in ACP)
    Entry->>Trace: TraceLogger.log_event() (secret-redacted JSONL)
    Entry->>VCS: Turn checkpoint (refs/mel/checkpoints/...) & SQLite SessionStore persist
    Entry-->>User: Rich Panel / SSE Web UI card / ACP AgentMessageChunk
    User->>Entry: Exit / delete session / shutdown
    Entry->>MCP: await mcp_session.aclose()
    Entry->>Agent: agent.close() -> sandbox.close()
```

---

## Phase 1: Startup, CLI Commands & Modes (`cli.py`)

`mel` (alias `maverick-harness`) provides four mutually exclusive execution modes plus utility subcommands:

- **Interactive TUI** (default): `mel --agent build --sandbox docker`
- **Web Control Plane & Embedded UI** (`--serve`): `mel --serve` (binds `127.0.0.1:8420`, opens `#token=...` URL; `--no-browser`, `--port`, `--allow-api-auto-approve`)
- **Headless Single-Turn** (`--prompt`): `mel --prompt "..." --auto-approve --yes`
- **Parallel Swarm** (`--swarm-file`): `mel --swarm-file tasks.json --concurrency 4`
- **Graded Eval Suite** (`--eval-file`): `mel --eval-file tasks/maverick_evals.json` or `mel --eval-file tasks/mcp_evals.json --mcp-config tasks/mcp_eval_servers.json`
- **Editor ACP stdio agent**: `mel acp [--model ...] [--sandbox local|docker] [--mcp-config ... | --no-mcp]`
- **MCP project approval management**: `mel mcp status`, `mel mcp approve`, `mel mcp revoke`
- **Onboarding, diagnostics & replay**: `mel init`, `mel doctor`, `mel replay --last [--show-summaries | --diff-summaries]`

### Composition & Policy Setup
1. **Model resolution (`agent/factory.py`)**: Resolves explicit `--model`, cloud keys in `~/.maverick/.env` (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `OPENROUTER_API_KEY`), or local Ollama/LM Studio models. Supports live mid-session switching (`/model`) with portable history sanitization (`agent/pydantic_adapter.py`).
2. **Permission policy (`permissions/policy.py`)**: Three session modes — `supervised` (default), `auto_edits`, and `full_access` — plus hard-deny patterns (never bypassed) and per-tool `allowed_tools` (so "Allow always" on an MCP tool never escalates to full access).
3. **MCP lifecycle (`mcp/`)**:
   - `resolve_mcp_config()` loads `~/.maverick/mcp.json` + `<workspace>/.maverick/mcp.json` (or only `--mcp-config PATH`; disabled by `--no-mcp`), expanding `${VAR}` / `${VAR:-default}` from `~/.maverick/.env` + `os.environ` without mutating `os.environ`.
   - `approval_state_for_config()` hashes the exact parsed config bytes plus any referenced workspace scripts (relative to entry `cwd`, then `workspace_root`) against `~/.maverick/mcp_approvals.json` (`0600`). Unapproved project configs fall back to any same-name user server and never start unattended; interactive UIs prompt with a raw unexpanded summary and verify the displayed fingerprint inside the store lock.
   - `McpSession` connects ready servers in parallel once per session, filters collisions against built-in tools and earlier servers, survives `/agent` and `/model` switches, shares `read_only` connections with subagents, and closes cleanly via `aclose()`.
4. **Agent construction (`agents/delegate.py` -> `CodingAgent`)**:
   - Resolves `AgentSpec` (`build`, `plan`, `explore`, `reviewer`).
   - Builds system prompt (`agent/prompts.py`) with environment snapshot, project memory (`MAVERICK.md`/`AGENTS.md`/`CLAUDE.md`), progressive-disclosure skills (`.maverick/skills/*/SKILL.md`), and subagent catalog.
   - Measures system prompt + built-in tool + connected MCP tool schema overhead (`measured_overhead_tokens()`) for accurate compaction triggers.

---

## Phase 2: Turn Execution, Compaction, Queue/Steer & Persistence

1. **Turn Lifecycle (`harness/runner.py` -> `HarnessRunner.run_turn`)**:
   - Emits `TurnStarted`, streams `AssistantTextDelta` (ACP), tool events (`ToolCallStarted`, `ToolCallFinished`), `RulePinned`, `ContextCompacted`, and `AssistantReply`/`RunError` with `duration_ms` and cumulative turn token/request usage.
   - **Adaptive compaction (`context/compaction.py`)**: Shortens large tool outputs into `OutputStore` (recoverable via `recall_output`), preserves `!PIN ->` rules verbatim, optionally summarizes with a cheap model (`agent/summarizer.py`), and adaptively shrinks kept tool outputs (`4000 → 2000 → 1200` chars) to prevent per-step compaction loops.
   - **Cancellation & repair**: `SandboxBackend.cancel_running()` terminates active command process groups; `repair_dangling_tool_calls()` injects synthetic cancelled results so the next turn never hits orphaned tool calls.
2. **Control Plane Server (`server/app.py`, `store/sessions.py`, `vcs/`)**:
   - Loopback-only Host check, exact CORS origins, Bearer auth on `/api/*`, exclusive DB lock on `~/.maverick/sessions.db` (`0600`).
   - Supports per-session `git worktree` isolation (`vcs/worktree.py`), hidden turn checkpoints & rollback (`vcs/checkpoints.py`), unified diffs (`vcs/diffs.py`), confirmed commit/push/PR drafting (`vcs/git_pr.py`), FIFO message queue & live turn steering, and mid-session project MCP approval (`POST /api/sessions/{id}/mcp/project-approval`).
3. **ACP Editor Server (`acp/server.py`)**:
   - Persists threads to `~/.maverick/acp_sessions.db` with `session/list`, `session/load` (full tool-call & diff replay), and `session/delete`.
   - Advertises HTTP/SSE MCP capabilities, ingests Zed-supplied `mcp_servers` (Zed wins on name clash), and prompts once via `request_permission` before the first turn for unapproved project configs.
4. **Swarm, Evals & Replay (`harness/swarm.py`, `evals/runner.py`, `evals/replay.py`)**:
   - Each task/case gets its own `McpSession` bound to that task's `PermissionPolicy` and closes it in `finally:`.
   - `tasks/maverick_evals.json` (core + compaction recall) and `tasks/mcp_evals.json` (MCP discovery & `trust: "read_only_hints"` verification).

---

## Phase 3: Harbor / Terminal-Bench Adapter (`benchmarks/harbor_agent.py`)

Strictly isolated outside `src/maverick_harness/`:
- `setup()`: uploads `src/`, `pyproject.toml`, `README.md` into `/opt/maverick`, bootstraps `uv`, and installs Mel into `/opt/maverick/.venv`.
- `run()`: invokes `maverick-harness --container-mode --auto-approve --max-steps 80` via POSIX `sh` redirection (`timeout_sec=900`).
- `populate_context_post_run()`: parses `maverick_trace.jsonl` via `extract_trace_summary()` to report tokens, requests, and `error_kind` in ATIF-v1.8 format.

---

## Quick File-to-Function Reference

| File | Key Classes / Functions | Role |
| :--- | :--- | :--- |
| `src/maverick_harness/cli.py` | `main()`, `acp_cmd()`, `doctor_cmd()`, `mcp_group()` (`status`/`approve`/`revoke`), `init_cmd()`, `replay_cmd()` | CLI entrypoint, flag parsing (`--mcp-config`, `--no-mcp`, `--serve`), composition root |
| `src/maverick_harness/commands.py` | `TUI_COMMANDS` | Shared slash-command metadata (`/help`, `/status`, `/mcp`, `/models`, `/model`, `/agent`, `/mode`, `/compact`, `/clear`) |
| `src/maverick_harness/tui/app.py` | `run_tui()`, `make_terminal_approver()` | Interactive Rich REPL with live turn timer, `/status`, `/mcp`, per-tool `[y/N/a]` approvals |
| `src/maverick_harness/server/app.py` | `create_app()`, `SessionInfo`, `resolve_project_mcp_approval()` | Secured FastAPI Control Plane, SSE turns, queue/steer, worktrees/diffs/revert/git-PR, embedded static UI |
| `src/maverick_harness/acp/server.py` | `MelAcpAgent`, `run_acp_stdio()`, `build_acp_available_commands()` | ACP stdio server for Zed (streaming, tool-call replay, thread persistence, Zed & project MCP) |
| `src/maverick_harness/mcp/config.py` | `load_mcp_config()`, `resolve_mcp_config()`, `convert_acp_mcp_servers()`, `merge_mcp_config_with_acp()` | `mcpServers` JSON loader, `${VAR}` expansion from `~/.maverick/.env`, ACP server conversion |
| `src/maverick_harness/mcp/approval.py` | `compute_project_mcp_fingerprint()`, `approval_state_for_config()`, `record_project_approval()`, `build_project_approval_summary()` | Locked `0600` project approval store, script-aware fingerprinting, TOCTOU guard, raw prompt summaries |
| `src/maverick_harness/mcp/session.py` | `McpSession`, `McpServerStatus`, `format_mcp_status()` | Session-scoped parallel MCP connection manager, fallback user servers, live `add_entries()`, shared status formatter |
| `src/maverick_harness/mcp/toolsets.py` | `build_raw_mcp_toolset()`, `wrap_mcp_toolset()`, `resolve_tool_collisions()`, `format_mcp_tool_result()` | Per-server `MCPToolset` builder, permission hook, collision dropping, result formatting |
| `src/maverick_harness/harness/events.py` | `TurnStarted`, `ToolCallStarted`, `ToolCallFinished`, `AssistantTextDelta`, `ContextCompacted`, `RulePinned`, `AssistantReply`, `RunError` | Framework-agnostic Pydantic event contract (with `duration_ms` and `still_over_budget`) |
| `src/maverick_harness/harness/runner.py` | `HarnessRunner.run_turn()`, `repair_dangling_tool_calls()`, `compact_now()`, `reset()` | Single-flight turn loop, streaming, mid-turn compaction, live usage/duration, doom-loop guard |
| `src/maverick_harness/harness/swarm.py` | `SwarmTask`, `SwarmRunner`, `SwarmReport`, `load_swarm_tasks()` | Bounded concurrent worker runner with per-task `PermissionPolicy` & `McpSession` lifecycle |
| `src/maverick_harness/harness/trace.py` | `TraceLogger`, `default_trace_path()`, `find_latest_trace()` | Append-only secret-redacted UTC JSONL logger (`~/.maverick/traces/`, mode `0600`) |
| `src/maverick_harness/agent/factory.py` | `create_model()`, `list_available_models()`, `load_harness_env()`, `estimate_cost_usd()` | Multi-provider routing (`openai:`, `anthropic:`, `openrouter:`, `ollama:`, `lmstudio:`) & pricing |
| `src/maverick_harness/agent/loop.py` | `CodingAgent`, `switch_model()`, `measured_overhead_tokens()`, `close()` | Domain-agnostic agent wrapper supporting live model switching and MCP toolsets |
| `src/maverick_harness/agent/pydantic_adapter.py` | `from_pydantic_messages()`, `sanitize_messages_for_model()` | Portable cross-provider history conversion and sanitization |
| `src/maverick_harness/agents/catalog.py` & `delegate.py` | `BUILTIN_AGENTS`, `build_agent_from_spec()`, `make_delegate_tool()` | Persona registry (`build`, `plan`, `explore`, `reviewer`) and isolated subagent delegation |
| `src/maverick_harness/context/compaction.py` | `maybe_compact_with_report()`, `shorten_tool_outputs()`, `OutputStore`, `context_window_for_model()` | Adaptive compaction, `!PIN` extraction, retrievable tool outputs, model context windows |
| `src/maverick_harness/context/memory.py`, `skills.py`, `diagnostics.py` | `load_project_memory()`, `discover_skills()`, `check_file_diagnostics()` | Project instructions, progressive-disclosure skills, and post-edit static diagnostics |
| `src/maverick_harness/permissions/policy.py` & `gate.py` | `PermissionPolicy`, `PermissionMode`, `wrap_tool_with_permission()` | `supervised`/`auto_edits`/`full_access` modes, hard denies, per-tool `allowed_tools` |
| `src/maverick_harness/store/sessions.py` | `SessionStore`, `StoredSession`, `serialize_messages()`, `deserialize_messages()` | SQLite session/event/checkpoint persistence with schema checks and exclusive locking |
| `src/maverick_harness/vcs/` | `worktree.py`, `checkpoints.py`, `diffs.py`, `git_pr.py` | Linked worktrees, hidden turn checkpoints & revert, structured diffs, confirmed commit/push/PR |
| `src/maverick_harness/tools/` | `registry.py`, `files.py`, `shell.py` | Workspace-confined file/search/recall tools and cancellable sandboxed bash tool |
| `src/maverick_harness/sandbox/` | `base.py`, `local.py`, `docker.py` | `LocalSandbox` and isolated `DockerSandbox` with process-group cancellation |
| `src/maverick_harness/evals/` | `runner.py`, `replay.py` | Declarative eval runner/grader and offline trace replay & failure classification |
| `benchmarks/harbor_agent.py` | `MaverickHarborAgent`, `extract_trace_summary()` | Isolated Terminal-Bench / Harbor adapter |
