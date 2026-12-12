# Changelog

All notable changes to **Mel Harness** (`maverick-harness`) are documented here.

## [Unreleased]

### Added
- **Changes View & Line Comments (`vcs/diffs.py`):** Added `GET /api/sessions/{id}/diff?scope=turn|uncommitted|branch` returning structured file diffs (`origin/HEAD` → `main` branch base resolution, strict `422` scope validation, argument-list `git` execution) and a Web UI **Changes** tab in the Inspector with scope switcher and click-to-comment (`file:line`) insertion into the chat composer.
- **Hidden Git Checkpoints & Rollback (`vcs/checkpoints.py`):** Added turn-0 and per-turn workspace snapshots written to hidden refs (`refs/mel/checkpoints/<session>/<turn>`) via a temporary `GIT_INDEX_FILE` (never modifying `.git/index`, `HEAD`, or branch history), SQLite `schema_version` v2 (`session_checkpoints`), safe diff-based `POST /api/sessions/{id}/revert/{turn}` (never uses `git clean`, preserves `.env`/`node_modules`, refuses outside edits with `409` unless `force=true`, truncates conversation & UI events, cleans refs on session delete), and Revert controls in the Web UI.
- **Per-Thread Permission Modes (`supervised`, `auto_edits`, `full_access`):** Added three-mode `PermissionPolicy` (keeping `auto_approve` backward-compatible; hard denies always win), persisted per session in SQLite, exposed on `POST /api/sessions` & `PATCH /api/sessions/{id}`, and added per-thread & default permission selectors in the Web UI.
- **SQLite Saved Sessions (`store/`):** Added `src/maverick_harness/store/sessions.py` (`~/.maverick/sessions.db`, directory `0700`, file `0600`, `schema_version` migrations) persisting server session metadata, UI events, and exact pydantic-ai conversation history via `ModelMessagesTypeAdapter` (preserving `ThinkingPart` and provider metadata) across `create_app()` restarts.
- **Security & Static Analysis CI:** Added GitHub CodeQL code scanning (`python` and `javascript-typescript`, `security-extended`), Dependabot weekly updates (`uv`, `npm`, `github-actions`), Gitleaks secret scanning in CI (`.gitleaks.toml` with targeted synthetic test-fixture allowlist), and `pyright` typechecking in CI (`standard` mode across `src/`), fixing `replay --diff-summaries` consecutive diffing, ACP `prompt` signature order / unimplemented Protocol route exposure, and `ToolReturnPart.outcome` typing.
- **ACP stdio agent (`mel acp`):** Added the `mel` CLI entry point, `agent-client-protocol>=0.12.1`, and `src/maverick_harness/acp/server.py` supporting `initialize`, `session/new` (per-session `workspace_root`), `session/prompt`, `session/cancel`, streamed tool-call diffs, ACP `session/request_permission` bridge (with hard-deny enforcement and `--yes` ignored), advertised `list_available_models()` config options & slash commands (`/compact`, `/clear`, `/status`, `/model`, `/agent`), and T3 Code setup docs in `README.md`.
- **Per-session `workspace_root`:** Threaded `workspace_root` through file/skill tools, Local/Docker sandboxes, `CodingAgent`, delegated subagents, `SwarmRunner`, `EvalRunner`, TUI, and server `/api/sessions` & `/api/workspace`.
- **Native `anthropic:` provider:** Added `pydantic-ai-slim[anthropic]` support (`anthropic:claude-opus-5-5` and `anthropic:claude-sonnet-5-5` defaults) with prompt caching enabled (`anthropic_cache=True`), 8 retries, pricing entries, CLI/doctor/init/Harbor support, and Anthropic API Key management in the Web UI Provider Keys modal.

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
