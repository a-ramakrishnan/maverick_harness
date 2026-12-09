# Maverick Harness — Coding Agent Control Plane

A dark-mode web app with four views (Chat, Swarm, Evals, Traces), fully interactive on realistic mock data, with a typed API client ready to point at `maverick-harness serve` on `localhost:8420` later.

## What you will get

### App shell
- Left sidebar (240px, collapsible to icons): Maverick logo mark, `● Engine Ready · :8420` badge, the four views, and a footer with the `Local | Docker` sandbox toggle and the `Auto-Approve` switch.
- Under Chat: `+ New Session` and the session list, each row showing title, agent badge, model badge, status dot (running / awaiting approval / idle / error) and turn count.
- Each view has its own address (`/`, `/swarm`, `/evals`, `/traces`) so it can be linked and reloaded.

### Chat (default view)
- Sticky control bar: agent persona dropdown (build, plan, explore, reviewer with their descriptions), model switcher with the five listed models, `Compact` and `Clear`, and the live usage pill.
- Timeline:
  - User prompt cards, with `!PIN -> rule` lines shown with a violet `PINNED` badge.
  - Collapsible tool call cards: status icon, monospace tool name, one-line summary; expanded shows formatted JSON arguments and output, with `⚠️ Diagnostics:` lines highlighted.
  - Indigo subagent delegation cards (target subagent, task, returned summary).
  - Magenta context compaction pill.
  - Assistant replies in rich Markdown with syntax-highlighted code and a model / steps / tokens footer.
  - Red run error card with failure badge (doom_loop, max_steps_exceeded, policy_refusal, runtime_error).
  - Centered divider pill when the model is switched mid-session.
- Amber approval banner above the composer when Auto-Approve is off and a mutating tool (`run_bash`, `write_file`, `edit_file`) runs: arguments, policy reason, and `Allow Once`, `Always Allow (Session)`, `Deny`.
- Composer: auto-growing textarea, `+ Pin Rule (!PIN ->)` insert button, active model pill, `Send` / `Stop`, `⌘+Enter` to send.
- Right inspector (320px, collapsible): pinned rules, loaded context (workspace path, `AGENTS.md` / `MAVERICK.md`, skill pills), and session usage (input, cached with progress bar, output, steps, tool call breakdown chart).

### Swarm
- Header: concurrency slider 1–8, sandbox selector, model selector, `+ Add Task`, `Run Swarm`.
- Editable task queue (id, agent, prompt, optional model).
- Live report table (Task ID, Agent, Status, Steps, Tokens in / cached / out, Duration, Output Preview opening a modal).
- Summary strip (`3/3 succeeded · total steps · total tokens · % cached`).

### Evals
- Header: suite selector (`tasks/maverick_evals.json`), model, concurrency, `Run Eval Suite`.
- KPI cards: Pass Rate, Mean Score, Total Steps, Prompt Cache Hit.
- Scorecard table with PASS / FAIL badge, score, steps, tokens, and an expandable per-check breakdown (worker_ok, must_contain, must_not_contain, regex, file_exists, verify_command).

### Traces
- Trace picker for saved `.jsonl` files plus drag-and-drop upload of a `.jsonl` trace, which is parsed and analysed in the browser.
- Summary cards: Failure Kind badge, Total Tool Calls, Compactions, Input / Cached % / Output tokens.
- Tool frequency bar chart, full event timeline with `All / Tools / Errors / Compactions` filters, and `Promote to Eval Case` opening a pre-filled, copyable EvalCase JSON modal.

## How the mock behaves
- Sending a prompt plays back a scripted, streamed turn (tool calls appear with a spinner, then finish; usage pill and inspector update live). `Stop` halts it.
- With Auto-Approve off, the stream pauses at a mutating tool and waits for the approval banner; `Always Allow (Session)` skips later prompts for that tool in that session; `Deny` ends the turn with a `policy_refusal` error card.
- `Compact` inserts the compaction pill and keeps pinned rules; `Clear` empties the timeline.
- Seed sessions cover every state: a running one, one awaiting approval, an idle one with compaction and a delegation, and one that ended in an error.
- `Run Swarm` and `Run Eval Suite` run tasks in parallel up to the chosen concurrency, with rows filling in as they finish.
- Sessions and settings live in memory only and reset on reload, since the real engine will own them.

## Look and feel
- Dark only: canvas `#0B0D12`, surfaces `#12161F`, 1px borders `#1E2433`, Inter for UI and JetBrains Mono for code, tool names and badges.
- Accent meaning stays consistent: emerald success/ready, amber approvals, cyan running/info, violet pinned, indigo delegation, magenta compaction, red errors.
- Dense, Linear/Raycast-style spacing with small monospace badges and subtle hover states.

## Build order
1. Design tokens, fonts, app shell with sidebar and the four routes.
2. API contract and mock engine.
3. Chat: timeline cards, control bar, composer, approval banner, inspector.
4. Swarm, then Evals, then Traces.
5. Tests for the rules below, then a browser walkthrough of every view.

## Technical details
- Tokens: the spec's hex values converted to `oklch` in `src/styles.css`, plus new semantic tokens (`--success`, `--warning`, `--info`, `--pinned`, `--delegate`, `--compact`) registered in `@theme inline`; no raw color classes in components. Fonts loaded with `<link>` in the root `head()` and exposed as `--font-sans` / `--font-mono`.
- Routes: `src/routes/_app.tsx` layout (sidebar + outlet) with `_app.index.tsx` (Chat), `_app.swarm.tsx`, `_app.evals.tsx`, `_app.traces.tsx`, each with its own `head()` title. Selected session and trace live in URL search params.
- `src/api/client.ts`: exports `USE_MOCK_DATA = true`, `BASE_URL = "http://localhost:8420"`, the `AgentName`, `SessionInfo` and `HarnessEvent` types exactly as specified, plus `SwarmTask`, `SwarmReport`, `EvalCase`, `EvalReport`, `TraceAnalysis`. One function per endpoint; `streamTurn` returns an async iterator of `HarnessEvent` (SSE parsing over `fetch` in real mode, scripted generator in mock mode), so the UI is identical in both modes.
- `src/api/mock/`: seed sessions, scripted turns, swarm/eval reports and sample traces.
- `src/lib/harness/`: pure functions — fold `HarnessEvent[]` into timeline items (pairing ToolCallStarted/Finished, detecting `delegate_task`), extract `!PIN ->` rules, usage totals and cached %, approval policy (which tools need approval), JSONL trace parsing and analysis, eval case generation from a trace.
- State: a small client store for sessions, per-session events and settings; TanStack Query for swarm, eval and trace calls.
- UI: shadcn components (sidebar, select, switch, slider, dialog, table, collapsible, tabs, tooltip), Recharts for the two charts, `react-markdown` + `remark-gfm` + a syntax highlighter for assistant replies.
- Tests (Vitest): approval required only for `run_bash` / `write_file` / `edit_file` when Auto-Approve is off; session-allow skips later prompts; pinned rules survive compaction; cached % calculation; trace failure-kind classification.
- No backend or sign-in: Lovable Cloud is not needed for this build.

## Optional ideas
- A settings field to change the engine address and flip mock mode from the UI instead of in code.
- Command palette (`⌘K`) for switching views, sessions and models.
- Keep sessions across reloads while in mock mode.
