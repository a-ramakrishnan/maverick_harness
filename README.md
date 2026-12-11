# Mel Harness

[![CI](https://github.com/a-ramakrishnan/maverick_harness/actions/workflows/ci.yml/badge.svg)](https://github.com/a-ramakrishnan/maverick_harness/actions/workflows/ci.yml)
[![Pages](https://github.com/a-ramakrishnan/maverick_harness/actions/workflows/pages.yml/badge.svg)](https://a-ramakrishnan.github.io/maverick_harness/)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

**Mel Harness** is a transparent, domain-agnostic coding agent harness built from scratch in Python on top of `pydantic-ai`, paired with a secured local Control Plane API (`--serve`) and a React/Vite web workspace (`ui/`).

Designed to be **model-switchable mid-conversation** across cloud and local providers, pilot-tested on **Terminal-Bench 2.0 & 4.1**, and architected with clean boundaries between the agent loop, sandboxes, permission gates, observability, and UI.

> **Naming:** **Mel Harness** is the project name; the repository (`maverick_harness`), Python package (`maverick_harness`), and CLI command (`maverick-harness`) keep their original `maverick` identifiers for compatibility.
>
> **Project Showcase:** [a-ramakrishnan.github.io/maverick_harness](https://a-ramakrishnan.github.io/maverick_harness/)

---

## Core Capabilities

- **Live Mid-Session Model Switching (`Track 0`):** Hot-swap between `openai:`, `openrouter:`, `ollama:`, and `lmstudio:` mid-conversation without losing context. `context/portable.py` strips vendor-specific reasoning metadata (OpenAI Responses IDs, thinking signatures) while preserving retried tool outcomes, and subagents inherit the parent's active model at call time.
- **Secured Local Control Plane API (`--serve`) + Web UI (`ui/`):** Per-launch Bearer token auth, loopback-only `Host` header DNS-rebinding protection, exact CORS origins, non-blocking async tool approvals (`asyncio.to_thread`), SSE turn streaming, session history replay, and a live React 19 / TanStack Start Control Plane with Chat, Swarm, Evals, and Trace Analyzer views.
- **Sandboxed Execution & Permission Gates:** Local or Docker sandbox backends, hardened persistent container shell (`LocalSandbox(persistent=True)` with script-file isolation, stdin cutoff, thread lock, and restart notices), and interactive approval prompts (`allow` / `allow_session` / `deny`) with read-only tools auto-allowed.
- **Context Engineering:** Automatic `AGENTS.md` / instruction-file discovery, progressive-disclosure skills, model-aware adaptive context compaction with `!PIN -> <rule>` preservation, retrievable shortened tool outputs via `recall_output`, and doom-loop detection.
- **Multi-Agent Swarm, Evals & Offline Replay:** Concurrent `SwarmRunner`, declarative `EvalRunner`, JSONL trace logging + failure classification (`ok`, `no_reply`, `doom_loop`, `max_steps_exceeded`, `policy_refusal`, `runtime_error`), offline trace replay, and Harbor `ATIF-v1.8` trajectory export.

---

## Architecture

```mermaid
flowchart LR
    UI["Control Plane UI\n(ui/ · React + Vite)"] <-->|Bearer Auth + SSE| API["FastAPI Control Plane\n(maverick-harness --serve)"]
    TUI["Interactive TUI\n(Rich + prompt-toolkit)"] --> Runner["HarnessRunner\n(Events · Compaction · Traces)"]
    API --> Runner
    Runner --> Agent["CodingAgent\n(switch_model · portable history)"]
    Agent --> Factory["Multi-Provider Factory\n(openai · openrouter · ollama · lmstudio)"]
    Agent --> Gate["Async Permission Gate\n(allow / deny / policy)"]
    Gate --> Tools["Tools & Subagents\n(file · grep · glob · bash · delegate_task)"]
    Tools --> Sandbox["Sandbox Backend\n(LocalSandbox · DockerSandbox)"]
```

---

## Terminal-Bench Pilot Runs

Small-sample pilot runs on `v1.0-terminal-bench` using [Harbor](https://github.com/laude-institute/harbor) with `ATIF-v1.8` trajectory validation *(sample sizes are small — full-dataset runs are pending)*:

| Benchmark | Model | Environment | Pilot Result | Notes |
|---|---|---|---:|---|
| **Terminal-Bench 2.0** | `openai/gpt-6.1-terra` | Docker | **4 / 5 tasks** | 5-task pilot slice (1 task refused by model policy) |
| **Terminal-Bench 4.1** | `openai/gpt-6.1-terra` | Modal | **3 / 12 tasks** | 12-task baseline pilot slice |
| **Terminal-Bench 4.1** | `openai/gpt-6.2-sol` | Modal | **5 / 9 tasks** | 9-task pilot slice · 97.2% prompt cache hit · 10/10 valid `ATIF-v1.8` · H100 GPU `fp8-rmsnorm-gemm` passed in 28 steps |

---

## Quickstart

> **Safety:** By default (`--sandbox local`), shell commands run directly on your machine (behind an interactive approval prompt unless `--auto-approve` is passed). Use `--sandbox docker` for untrusted tasks or automated eval suites.

### Prerequisites
- **Platform:** Tested on **macOS**. Linux should work; Windows is currently untested (the local sandbox invokes `sh`).
- Python **3.12+** and [`uv`](https://docs.astral.sh/uv/)
- Node.js **22+** (only required for the web Control Plane UI)
- A running local **Ollama** / **LM Studio** server, or an **OpenAI** / **OpenRouter** API key in `.env` (or entered interactively on first launch):

```bash
cp .env.example .env
# Edit .env with your provider keys or local server settings:
# OPENAI_API_KEY=sk-...
# OPENROUTER_API_KEY=sk-or-...
# OLLAMA_BASE_URL=http://localhost:11434/v1
# OLLAMA_NUM_CTX=16384
# LMSTUDIO_BASE_URL=http://localhost:1234/v1
# LMSTUDIO_CONTEXT_LENGTH=16384
```

> **Ollama context length:** `OLLAMA_NUM_CTX` tells Mel Harness what window size to assume for compaction, but Ollama itself serves models at its server default (often `4096`) unless you also set `OLLAMA_CONTEXT_LENGTH` on the Ollama server (e.g. `OLLAMA_CONTEXT_LENGTH=16384 ollama serve`).

### Install

```bash
git clone https://github.com/a-ramakrishnan/maverick_harness.git
cd maverick_harness
uv sync
```

---

## Usability Guide

### 1. Interactive Terminal UI (TUI)

Start a coding session in the current workspace (auto-detects local Ollama if running, or prompts to enter an OpenAI / OpenRouter key on first launch):

```bash
# Auto-detect local Ollama (or prompt for API key if none is set)
uv run maverick-harness

# Explicit local Ollama model (no API key required)
uv run maverick-harness --model ollama:qwen3.5:4b

# Explicit cloud model
uv run maverick-harness --model openai:gpt-6.1-terra
```

Useful CLI flags:
- `--agent build|plan|explore|reviewer` — select the agent role (default: `build`).
- `--sandbox local|docker` — run shell commands locally or inside Docker.
- `--model <provider:model>` — e.g. `openai:gpt-6.2-sol`, `openrouter:anthropic/claude-sonnet-4.5`, `ollama:qwen3-coder`, `lmstudio:qwen2.5-coder`.
- `--trace traces/` — write JSONL session traces for later analysis/replay.
- `--auto-approve` — skip interactive tool confirmation prompts in trusted environments.

In-session slash commands:
- `/model <provider:model>` — hot-swap the active model mid-conversation while preserving history.
- `!PIN -> <rule>` — pin a constraint inside any prompt so it survives context compaction.
- `/compact` — manually compact conversation history.
- `/reset` — clear conversation history and counters.

### 2. Local Control Plane API + Web UI

Start the secured local API server (binds to `127.0.0.1:8420` and prints a per-launch Bearer token):

```bash
uv run maverick-harness --serve
```

In a second terminal, launch the Control Plane UI:

```bash
cd ui
npm install
echo "VITE_USE_MOCK=false" > .env.local
npm run dev
```

Open `http://localhost:5173`, paste the printed Bearer token into the sidebar token field, and press **Enter**.

> **Security defaults:** `--serve` enforces loopback-only `Host` headers, exact CORS origins, Bearer authentication on all `/api/*` routes, and disables API-driven `auto_approve` / `allow_session` / shell eval `verify_command` unless you explicitly pass `--allow-api-auto-approve`. Note that shell command blocklists are defense-in-depth only; the real protection against destructive commands is keeping interactive approvals enabled and running untrusted tasks inside `--sandbox docker`.

> **Demo / Offline UI mode:** Run `VITE_USE_MOCK=true npm run dev` inside `ui/` to explore the full UI with mock sessions, approvals, swarm runs, evals, and traces using zero API credits.

### 3. Swarm, Evals & Trace Analysis

- **Swarm:** Run multiple specialized workers concurrently via the **Swarm** tab in the UI or `POST /api/swarm/run`.
- **Evals:** Run declarative JSON eval suites (`tasks/maverick_evals.json`) via the **Evals** tab, `EvalRunner`, or `--eval-file tasks/maverick_evals.json --auto-approve --sandbox docker` (required for `build` cases that execute `run_bash`).
- **Traces:** Inspect token usage, cache hit rates, tool frequency, compactions, and failure classifications in the **Traces** tab or via `maverick_harness.evals.replay`.

---

## Development & Verification

Run the full backend and UI test suites:

```bash
# Backend (Python)
uv run ruff format --check src tests benchmarks
uv run ruff check src tests benchmarks
PYTHONPATH=. uv run pytest -q

# Control Plane UI (TypeScript / React)
cd ui
npx tsc --noEmit
npx eslint .
npm test
npm run build
```

---

## Roadmap (Mel 2.0)

- [x] **Baseline (`v1.0-terminal-bench`):** ReAct loop, sandboxes, compaction + `!PIN`, skills, subagents, Swarm, Evals, offline replay, Harbor `ATIF-v1.8`.
- [x] **Track 0:** Live mid-session model switching, multi-provider factory, portable history sanitizer, hardened persistent shell.
- [x] **Control Plane (`v2.0-ui`):** Secured `--serve` FastAPI API + live React/TanStack Control Plane UI.
- [ ] **Track 2 (T3 Code):** Provider Keys management from UI + `anthropic:` provider, isolated `git worktree` per session/worker, per-turn checkpoints, Diff & Rollback UI panel.
- [ ] **Track 1 (OpenWorker):** Durable SQLite/JSONL `SessionStore`, MCP client (`.maverick/mcp.json`), declarative worker profiles (`.maverick/workers/*.toml`), trace redaction & pluggable policy evaluators.
- [ ] **Track 3:** Domain-specific harness extensions built cleanly on top of the domain-agnostic core.

---

## License

Released under the [MIT License](LICENSE).
