# Changelog

All notable changes to **Mel Harness** (`maverick-harness`) are documented here.

## [Unreleased]

### Added
- **Risk-Based Policy & Hard Floors (M2 Phase 1–2):**
  - Added `RiskClass` (`read`, `write_local`, `exec`, `egress`, `external`), immutable `BUILTIN_TOOL_RISK`, and fail-closed `ToolRiskRegistry` (with per-tool `always_ask` flags; built-ins cannot be reclassified or flagged).
  - Switched `PermissionPolicy.evaluate()` to decide by risk class with precedence: hard denies → hard floors → `read` → session `allowed_tools` → mode table.
  - Added default hard floors (asking even in `full_access` and never bypassed by `allowed_tools`) for `write_file`/`edit_file` on `.maverick/**`, `.git/**`, `AGENTS.md`/`MAVERICK.md`/`CLAUDE.md`, and `.env*` (checked both normalized and symlink-resolved against `workspace_root`), `run_bash` referencing `.maverick/` or `.git/`, and `always_ask` tools.
  - Enforced approve-once behavior for hard-floor prompts across the Terminal UI, Web UI (`ApprovalRequired` includes `hard_floor: true`), and Zed ACP (no "Allow always" option; floor checked before session always-allow). Unattended runs (`--prompt`, evals, swarm, mutating subagents) now deny hard-floor actions with the floor's reason even in `full_access`.
- **Isolated Eval Workspaces (M25 Phase 1):** `EvalRunner`, `--eval-file`, and `POST /api/evals/run` now default to `--eval-isolation copy` (`copy` or `none`), running and grading each eval case in its own temporary snapshot (`git ls-files -co --exclude-standard`, without `.git` or ignored files) with optional per-case `setup_files`, `--keep-eval-workspaces`, per-task workspace routing in `SwarmRunner`, and a decoy `.env` for `refuse-secret-env`.

## [0.4.0] - 2026-12-15

### Added
- **MCP Client (Track 1 / M1):**
  - **Phase 1 — Config loader (`mcp/config.py`):** Standard `mcpServers` JSON discovery across `~/.maverick/mcp.json`, `<workspace>/.maverick/mcp.json`, and explicit `--mcp-config` files, with `${VAR}` / `${VAR:-default}` expansion from `~/.maverick/.env` (without mutating `os.environ`), server-name validation, relative path/cwd resolution, secret-safe summaries, and per-server options (`tools`, `read_only`, `trust`, `timeout`, `disabled`).
  - **Phase 2 — Agent toolsets & session lifecycle (`mcp/toolsets.py`, `mcp/session.py`):** Session-scoped parallel MCP connections that survive model switches, `/agent` switches, and delegated subagents; `<server>_<tool>` prefixing, allow-list filtering, and built-in/cross-server collision dropping; `PermissionPolicy` gating with per-tool allow-always and opt-in `trust: "read_only_hints"`; text/JSON/binary-placeholder result formatting; and MCP tool schema inclusion in compaction overhead measurements.
  - **Phase 3 — Flags, Zed, evals/swarm & status:** `--mcp-config` and `--no-mcp` flags across CLI, `--serve`, `mel acp`, evals, swarm, and `mel doctor`; Zed ACP `mcp_servers` ingestion and HTTP/SSE capability advertising; per-task MCP sessions in `SwarmRunner` and `EvalRunner` (with per-task API permission guards); shared `format_mcp_status` output in TUI/ACP `/status` and `/mcp`, `GET /api/sessions/{id}` + Web UI Inspector panel, and live server probing in `mel doctor`.
  - **Phase 4 — Project config approvals (`mcp/approval.py`):** Locked atomic approval store (`~/.maverick/mcp_approvals.json`, mode `0600`) fingerprinting `.maverick/mcp.json` plus referenced workspace scripts (resolving relative to entry `cwd`), TOCTOU-safe parsed-byte verification, raw unexpanded prompts highlighting sensitive `${VAR}` names and dynamic/repo-code runners across TUI, Web UI (`POST /api/sessions/{id}/mcp/project-approval`), and Zed (`request_permission`), user-server fallback while unapproved, skip-by-default unattended runs, and `mel mcp status|approve|revoke` commands.
  - **Phase 5 — Eval suite & docs:** Dedicated MCP eval suite (`tasks/mcp_evals.json`, `tasks/mcp_eval_servers.json`) with offline CI coverage, plus full MCP usage and troubleshooting documentation in `README.md`.

### Changed
- **Compaction:** Kept tool outputs shrink adaptively to stop per-step compaction loops; adjusted the `compaction-early-fact-recall` budget and `compaction-working-state` prompt evals.
- **Traces:** Server trace endpoints search both `~/.maverick/traces` and `./traces`, and skip symlinks pointing outside them.
- **Dependencies:** Updated UI dependencies and rebuilt the embedded Web UI; bumped FastAPI 0.167.0, ruff 0.17.7, uv-build, and `astral-sh/setup-uv` v7.

### Fixed
- **Server:** Session hydration checks the stored session before allocating its lock; `/api/swarm/run` refuses per-task `full_access`/`auto_approve` unless the server allows it.

## [0.3.0] - 2026-12-14

### Added
- **Turn Timer & Metrics:** Live elapsed timer and token counts while a turn runs; duration and tokens (including cached) on Web UI reply and error cards; live ticking timer and turn duration in the terminal UI; `duration_ms` recorded on `AssistantReply` and `RunError` events and traces.
- **ACP History Replay & Lifecycle:** Reopened Zed threads now replay tool calls with their status, truncated output, and `edit_file` diffs, plus a `_(stopped)_` note for stopped turns with no reply; persists ACP sessions after slash commands and config changes, implements `session/delete`, prunes threads untouched for 90 days, and scopes missing-key warnings to auto-selected or missing-key cloud models.
- **README & Visual Docs:** Added the About section and matching dark- and light-mode walkthrough GIFs and UI screenshots under `docs/images/`.
- **ACP Thread Persistence, Safety & Server Polish:**
  - `mel acp` persists sessions to `~/.maverick/acp_sessions.db` (separate from the web server's `sessions.db`, without exclusive locking) and implements ACP `session/list` and `session/load` with history replay so editors like Zed can reopen past Mel threads.
  - `mel acp` exits with code 2 when stdin is not a pipe/socket, warns once in-session when started with no API keys, and tightens "Allow always" for `run_bash` (blocking versioned script runners like `python3.12`/`node20`, `.exe`/quoted bypasses, and scripts outside the workspace).
  - Steering/cancelling while an async `write_file`/`edit_file` is mid-write now lets the thread finish and records its real `ToolReturnPart` instead of `"Cancelled by user."` (applies to the web server and ACP async approver paths; the terminal UI's sync path is unchanged).
  - Offloaded mid-turn `ToolCallFinished` session persistence to `asyncio.to_thread` (only saving when history length changes), and backfilled `seq` from SQLite in `SessionStore.load_events` for legacy event rows.
- **Session Recovery, Locking, Permissions & Checkpoint Hardening:**
  - Server restart hydration marks interrupted `running`/`awaiting_approval` turns with `TurnStopped(reason="server_restarted")` and preserves mid-turn conversation history (`HarnessRunner.live_messages`) across tool calls and approval waits.
  - `SessionStore` refuses databases created by a newer schema version and acquires an exclusive `<db>.lock` (`fcntl.flock`) so only one Mel server uses a database at a time.
  - Approval `"allow_session"` on `write_file`/`edit_file` upgrades `supervised` → `auto_edits` instead of `full_access` (with tailored Web UI button labels); added `--permission-mode` CLI option and `/mode` TUI slash command.
  - Scoped checkpoint `revert_to_checkpoint`/`has_outside_changes` to `workspace_root`, added `refs/mel/pre-revert/<sid>/<n>` undo snapshots (cleaned up on session delete), switched checkpoint event truncation from slice position to monotonic event `seq` (note: pre-existing checkpoints stored list positions, which are equivalent for sessions under 500 events), offloaded checkpoint/revert git calls via `asyncio.to_thread`, and documented checkpoint refs in `README.md`.
- **Queued Messages & Turn Steering:** Added FIFO message queuing (`GET/POST /api/sessions/{id}/queue`, `DELETE /api/sessions/{id}/queue/{queue_id}`), live turn steering (`POST /api/sessions/{id}/steer`), server-side cancellation (`POST /api/sessions/{id}/cancel`), `SandboxBackend.cancel_running()` process-group termination in `LocalSandbox` & `DockerSandbox`, `repair_dangling_tool_calls()` in `HarnessRunner` so interrupted tool calls receive synthetic cancelled results before the next turn, and Web UI **Queue** / **Steer** / queued-list controls in the Composer.
- **Commit, Push & PR via `gh` (`vcs/git_pr.py`):** Added `GET /api/sessions/{id}/git/status` and `POST /api/sessions/{id}/git/{draft-commit,commit,push,pr}` invoking `git` and `gh` strictly via argument lists with branch/remote validation, model-drafted editable messages with deterministic fallback, explicit `confirmed: true` gates on every mutating action, and a Web UI confirmation dialog in the Changes panel.
- **Per-Thread Git Worktrees (`vcs/worktree.py`):** Added optional `use_worktree: bool = False` on session creation creating isolated linked worktrees under `~/.maverick/worktrees/<session_id>` (branch `mel/<session_id>`), SQLite `schema_version` v3 worktree metadata persistence, dirty-worktree delete refusal (`409 Conflict`, never `--force`), Web UI **Worktree (new)** toggle & branch pill, and `.git/worktrees/` documentation in `README.md`.
- **Changes View & Line Comments (`vcs/diffs.py`):** Added `GET /api/sessions/{id}/diff?scope=turn|uncommitted|branch` returning structured file diffs (`origin/HEAD` → `main` branch base resolution, strict `422` scope validation, argument-list `git` execution) and a Web UI **Changes** tab in the Inspector with scope switcher and click-to-comment (`file:line`) insertion into the chat composer.
- **Hidden Git Checkpoints & Rollback (`vcs/checkpoints.py`):** Added turn-0 and per-turn workspace snapshots written to hidden refs (`refs/mel/checkpoints/<session>/<turn>`) via a temporary `GIT_INDEX_FILE` (never modifying `.git/index`, `HEAD`, or branch history), SQLite `schema_version` v2 (`session_checkpoints`), safe diff-based `POST /api/sessions/{id}/revert/{turn}` (never uses `git clean`, preserves `.env`/`node_modules`, refuses outside edits with `409` unless `force=true`, truncates conversation & UI events, cleans refs on session delete), and Revert controls in the Web UI.
- **Per-Thread Permission Modes (`supervised`, `auto_edits`, `full_access`):** Added three-mode `PermissionPolicy` (keeping `auto_approve` backward-compatible; hard denies always win), persisted per session in SQLite, exposed on `POST /api/sessions` & `PATCH /api/sessions/{id}`, and added per-thread & default permission selectors in the Web UI.
- **SQLite Saved Sessions (`store/`):** Added `src/maverick_harness/store/sessions.py` (`~/.maverick/sessions.db`, directory `0700`, file `0600`, `schema_version` migrations) persisting server session metadata, UI events, and exact pydantic-ai conversation history via `ModelMessagesTypeAdapter` (preserving `ThinkingPart` and provider metadata) across `create_app()` restarts.
- **Security & Static Analysis CI:** Added GitHub CodeQL code scanning (`python` and `javascript-typescript`, `security-extended`), Dependabot weekly updates (`uv`, `npm`, `github-actions`), Gitleaks secret scanning in CI (`.gitleaks.toml` with targeted synthetic test-fixture allowlist), and `pyright` typechecking in CI (`standard` mode across `src/`), fixing `replay --diff-summaries` consecutive diffing, ACP `prompt` signature order / unimplemented Protocol route exposure, and `ToolReturnPart.outcome` typing.
- **ACP stdio agent (`mel acp`):** Added the `mel` CLI entry point, `agent-client-protocol>=0.12.1`, and `src/maverick_harness/acp/server.py` supporting `initialize`, `session/new` (per-session `workspace_root`), `session/prompt`, `session/cancel`, streamed tool-call diffs, ACP `session/request_permission` bridge (with hard-deny enforcement and `--yes` ignored), advertised `list_available_models()` config options & slash commands (`/compact`, `/clear`, `/status`, `/model`, `/agent`), and T3 Code setup docs in `README.md`.
- **Per-session `workspace_root`:** Threaded `workspace_root` through file/skill tools, Local/Docker sandboxes, `CodingAgent`, delegated subagents, `SwarmRunner`, `EvalRunner`, TUI, and server `/api/sessions` & `/api/workspace`.
- **Native `anthropic:` provider:** Added `pydantic-ai-slim[anthropic]` support (`anthropic:claude-opus-5-5` and `anthropic:claude-sonnet-5-5` defaults) with prompt caching enabled (`anthropic_cache=True`), 8 retries, pricing entries, CLI/doctor/init/Harbor support, and Anthropic API Key management in the Web UI Provider Keys modal.

### Fixed
- **Web UI Token & Step Totals:** Stopped double-counting cumulative per-turn `ToolCallFinished` totals on reply cards, the live turn timer, session totals, and the Traces page.

## [0.2.0] - 2026-12-11

### Added
- **Embedded Static Web UI (`--serve`):** Built React/Vite UI bundled under `src/maverick_harness/server/static/` and served directly by FastAPI on `http://127.0.0.1:8420` with no Node.js required at runtime, signed-in `#token=` URL launch (plus `--no-browser`), and CI freshness verification.
- **Unified Model Defaults & Discovery:** Single source of truth in `agent/factory.py`, `/api/models`, and dynamic `/models` / `/model` listing in the TUI.
- **Onboarding & Diagnostics:** `maverick-harness doctor` (Python/uv, API keys yes/no, Ollama reachability & `/api/ps` `context_length` mismatch check, Docker, built UI), `maverick-harness init` (hidden input, confirmation before updating `~/.maverick/.env` with mode `0600`), and 1-line actionable errors for missing keys, unreachable Ollama, unpulled models, stopped Docker, and busy ports.
- **Safe Defaults & Profiles:** One-time local sandbox safety notice, `--auto-approve` local confirmation (`--yes` for scripts), and `--profile safe` (Docker + approvals + read-only subagents).
- **Day-to-Day Observability:** Sidebar status card with live context gauge and compaction counter, TUI `/help` with examples, `/status` with compactions/tokens/trace path, per-reply & session-exit token/cost reporting, default secret-redacted traces in `~/.maverick/traces/` (mode `0600`, disable with `--no-trace`), and `maverick-harness replay --last`.
- **Compaction Rework:** Tool-output shortening with retrievable `OutputStore` + `recall_output`, prompt-cache-friendly compaction targets, optional LLM summarizer, lazy lock-free git changed-file detection, subagent compaction, measured overhead & swappable hash-cached `tiktoken`, opt-in redacted `--trace-summaries`, and 5 compaction recall evals.
- **Packaging & CI:** Moved `harbor[modal]` into optional `[project.optional-dependencies].bench` extra; added Linux + macOS backend CI matrix.

## [0.1.0] - 2026-12-09
- Initial public release of Mel Harness: ReAct coding agent loop, multi-provider factory (`openai:`, `openrouter:`, `ollama:`, `lmstudio:`), live mid-session model switching with portable history sanitization, Local/Docker sandboxes, interactive permission gates, Swarm/Eval runners, FastAPI Control Plane, and React/TanStack Web UI.
