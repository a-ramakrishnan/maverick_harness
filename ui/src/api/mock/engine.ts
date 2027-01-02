import type {
  AgentName,
  ApprovalDecision,
  ApprovalSubmitResult,
  CreateSessionRequest,
  EvalCaseResult,
  EvalCheckKind,
  EvalMineRequest,
  EvalMineResponse,
  EvalReport,
  EvalRunRequest,
  HarnessEvent,
  PatchSessionRequest,
  PermissionMode,
  RiskClass,
  SessionInfo,
  SessionPolicySummary,
  SwarmReport,
  SwarmResult,
  SwarmRunRequest,
  SwarmTask,
  TerminalSessionInfo,
  TraceAnalysisResponse,
  TraceFile,
} from "../client";
import { needsApproval } from "@/lib/harness/approval";
import { analyzeTrace } from "@/lib/harness/trace";
import type { TimelineEntry } from "@/lib/harness/timeline";
import { finished, started, usageFor, type Step } from "./script";
import {
  SEED_RESUMES,
  SEED_SESSIONS,
  SEED_TERMINAL_SESSIONS,
  SEED_TRACES,
  WORKSPACE_CONTEXT,
} from "./seed";

export { SEED_TERMINAL_SESSIONS, WORKSPACE_CONTEXT };

interface MockSession {
  title?: string;
  title_user_set?: boolean;
  agent_name: string;
  model_spec: string;
  permission_mode: PermissionMode;
  auto_approve: boolean;
  allowed: Set<string>;
  messages: number;
  contextTokens: number;
}

// Browser-only state: nothing here is touched while the server renders a page.
const sessions = new Map<string, MockSession>(
  SEED_SESSIONS.map(({ info, events }) => [
    info.session_id,
    {
      agent_name: info.agent_name,
      model_spec: info.model_spec,
      permission_mode: info.permission_mode ?? (info.auto_approve ? "full_access" : "supervised"),
      auto_approve: info.auto_approve,
      allowed: new Set<string>(),
      messages: events.length,
      contextTokens: 6000 + events.length * 4800,
    },
  ]),
);

let counter = 0;
const nextId = (prefix: string) => `${prefix}-${Date.now().toString(36)}-${++counter}`;
const now = () => new Date().toISOString();
const abortError = () => new DOMException("Aborted", "AbortError");

function sleep(ms: number, signal?: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) return reject(abortError());
    const timer = setTimeout(resolve, ms);
    signal?.addEventListener(
      "abort",
      () => {
        clearTimeout(timer);
        reject(abortError());
      },
      { once: true },
    );
  });
}

const waiting = new Map<string, (decision: ApprovalDecision) => void>();
const decided = new Map<string, ApprovalDecision>();

const MOCK_BUILTIN_RISK: Record<string, RiskClass> = {
  read_file: "read",
  glob_files: "read",
  grep_search: "read",
  load_skill: "read",
  recall_output: "read",
  write_file: "write_local",
  edit_file: "write_local",
  run_bash: "exec",
  delegate_task: "exec",
  web_fetch: "egress",
  web_search: "egress",
};

const pendingCallMeta = new Map<string, { tool_name: string; once_only: boolean }>();

function waitForApproval(callId: string, signal: AbortSignal): Promise<ApprovalDecision> {
  const early = decided.get(callId);
  if (early) return Promise.resolve(early);
  return new Promise((resolve, reject) => {
    waiting.set(callId, resolve);
    signal.addEventListener(
      "abort",
      () => {
        waiting.delete(callId);
        reject(abortError());
      },
      { once: true },
    );
  });
}

function session(id: string): MockSession {
  const s = sessions.get(id);
  if (!s) throw new Error(`Unknown session ${id}`);
  return s;
}

function compacted(s: MockSession): HarnessEvent {
  const before = Math.max(s.messages, 2);
  const after = Math.min(8, Math.max(2, Math.ceil(before / 3)));
  const tokensBefore = s.contextTokens;
  s.messages = after;
  s.contextTokens = Math.round(tokensBefore * 0.15);
  return {
    event_type: "ContextCompacted",
    ts: now(),
    before_messages: before,
    after_messages: after,
    tokens_before: tokensBefore,
    tokens_after: s.contextTokens,
  };
}

const runError = (message: string): HarnessEvent => ({
  event_type: "RunError",
  ts: now(),
  message,
  input_tokens: 0,
  output_tokens: 0,
  cache_read_tokens: 0,
  requests: 0,
});

async function* runScript(
  s: MockSession,
  steps: Step[],
  signal: AbortSignal,
  pendingCallId?: string,
): AsyncGenerator<HarnessEvent> {
  let index = 0;
  for (const step of steps) {
    index += 1;
    if (step.kind === "finish") {
      await sleep(1400, signal);
      yield finished(step, index, now());
    } else if (step.kind === "tool") {
      const announced = index === 1 && pendingCallId !== undefined;
      if (
        announced ||
        needsApproval(step.tool_name, {
          autoApprove: s.auto_approve,
          permissionMode: s.permission_mode,
          sessionAllowed: s.allowed,
        })
      ) {
        const callId = announced ? pendingCallId : nextId("call");
        pendingCallMeta.set(callId, { tool_name: step.tool_name, once_only: false });
        if (!announced) {
          await sleep(500, signal);
          const riskClass: RiskClass = MOCK_BUILTIN_RISK[step.tool_name] ?? "external";
          yield {
            event_type: "ApprovalRequired",
            ts: now(),
            call_id: callId,
            tool_name: step.tool_name,
            args: step.args,
            reason:
              step.tool_name === "run_bash"
                ? "run_bash executes shell commands in the sandbox and Auto-Approve is off."
                : `${step.tool_name} changes files in the workspace and Auto-Approve is off.`,
            risk_class: riskClass,
            hard_floor: false,
            once_only: false,
            policy_source: "mode",
          };
        }
        const decision = await waitForApproval(callId, signal);
        if (decision === "deny") {
          yield runError(`policy_refusal: user denied ${step.tool_name}`);
          return;
        }
        if (decision === "allow_session") s.allowed.add(step.tool_name);
      }
      await sleep(450, signal);
      yield started(step, now());
      await sleep(step.ms ?? 1100, signal);
      s.messages += 2;
      s.contextTokens += 4800;
      yield finished(step, index, now());
    } else if (step.kind === "compact") {
      await sleep(600, signal);
      yield compacted(s);
    } else if (step.kind === "reply") {
      await sleep(1200, signal);
      s.messages += 1;
      yield {
        event_type: "AssistantReply",
        ts: now(),
        text: step.text,
        ...usageFor(index, step.text),
      };
    } else {
      await sleep(500, signal);
      yield runError(step.message);
    }
  }
}

function pickScript(prompt: string, agent: string): Step[] {
  const topic = (prompt.split("\n").find((l) => l.trim() && !l.trim().startsWith("!PIN")) ?? prompt)
    .trim()
    .slice(0, 90);

  if (/\bloop\b/i.test(prompt)) {
    const grep: Step = {
      kind: "tool",
      tool_name: "grep_search",
      args: { pattern: "TODO\\(maverick\\)", path: "src/" },
      output: "0 matches",
    };
    return [
      grep,
      grep,
      grep,
      {
        kind: "error",
        message: "doom_loop: identical grep_search call repeated 3 times, run aborted",
      },
    ];
  }

  const explore: Step[] = [
    {
      kind: "tool",
      tool_name: "glob_files",
      args: { pattern: "src/**/*.py" },
      output:
        "src/api/ingest.py\nsrc/auth/middleware.py\nsrc/config/loader.py\nsrc/pipeline/worker.py\n… 38 files",
    },
    {
      kind: "tool",
      tool_name: "grep_search",
      args: { pattern: "class .*Worker", path: "src/" },
      output:
        "src/pipeline/worker.py:12:class BatchWorker:\nsrc/pipeline/worker.py:88:class RetryWorker(BatchWorker):\n2 matches in 1 file",
    },
    {
      kind: "tool",
      tool_name: "read_file",
      args: { path: "src/pipeline/worker.py", offset: 1, limit: 120 },
      output:
        "12  class BatchWorker:\n13      def __init__(self, queue: Queue, clock: Clock = clock):\n14          self.queue = queue",
    },
  ];

  if (agent !== "build") {
    return [
      ...explore,
      {
        kind: "reply",
        text: `### ${agent === "reviewer" ? "Review" : agent === "plan" ? "Plan" : "Findings"}: ${topic}\n\nI read the pipeline package without changing anything (the \`${agent}\` agent is read-only).\n\n- \`BatchWorker\` owns the queue and takes an injectable clock\n- \`RetryWorker\` subclasses it and overrides only \`handle_failure()\`\n- Nothing outside \`src/pipeline/\` imports either class directly\n\n**Suggested next step:** hand this to the \`build\` agent with the file list above.`,
      },
    ];
  }

  return [
    {
      kind: "tool",
      tool_name: "load_skill",
      args: { name: "pytest-runner" },
      output: "Loaded skill pytest-runner (.maverick/skills/pytest-runner/SKILL.md, 1.2k tokens)",
    },
    {
      kind: "tool",
      tool_name: "delegate_task",
      args: { agent: "explore", task: `Locate the code relevant to: ${topic}` },
      output:
        "The relevant code is in `src/pipeline/worker.py`. `BatchWorker.run()` is the entry point and `tests/test_worker.py` covers it with 11 tests. No other module needs to change.",
      ms: 1800,
    },
    explore[2] as Step,
    {
      kind: "tool",
      tool_name: "edit_file",
      args: {
        path: "src/pipeline/worker.py",
        old_string: "self.queue = queue",
        new_string: 'self.queue = queue\n        self.metrics = Metrics(namespace="worker")',
      },
      output:
        "Edited src/pipeline/worker.py (1 replacement)\n\n⚠️ Diagnostics:\nsrc/pipeline/worker.py:15:24 F821 undefined name `Metrics`",
    },
    {
      kind: "tool",
      tool_name: "edit_file",
      args: {
        path: "src/pipeline/worker.py",
        old_string: "from maverick.clock import Clock, clock",
        new_string: "from maverick.clock import Clock, clock\nfrom maverick.metrics import Metrics",
      },
      output: "Edited src/pipeline/worker.py (1 replacement)",
    },
    {
      kind: "tool",
      tool_name: "run_bash",
      args: { command: "pytest -q tests/test_worker.py" },
      output:
        "...........                                                              [100%]\n11 passed in 0.64s",
      ms: 1600,
    },
    {
      kind: "reply",
      text: `## Done: ${topic}\n\nI made the change in \`src/pipeline/worker.py\` and verified it with the worker tests.\n\n- Added a \`Metrics\` instance to \`BatchWorker\`\n- Fixed the missing import the diagnostics flagged\n\n\`\`\`python\nclass BatchWorker:\n    def __init__(self, queue: Queue, clock: Clock = clock):\n        self.queue = queue\n        self.metrics = Metrics(namespace="worker")\n\`\`\`\n\n\`pytest -q tests/test_worker.py\` → **11 passed**.`,
    },
  ];
}

const terminalSessions = new Map<string, TerminalSessionInfo>(
  SEED_TERMINAL_SESSIONS.map((s) => [s.session_id, { ...s }]),
);

export async function listTerminalSessions(): Promise<TerminalSessionInfo[]> {
  return Array.from(terminalSessions.values());
}

export async function openTerminalSession(id: string): Promise<SessionInfo> {
  const src = terminalSessions.get(id);
  if (!src) throw new Error(`Terminal session '${id}' not found.`);
  const session_id = nextId("s");
  sessions.set(session_id, {
    agent_name: src.agent_name,
    model_spec: src.model_spec,
    permission_mode: "supervised",
    auto_approve: false,
    allowed: new Set(),
    messages: src.turns * 2,
    contextTokens: 6000 + src.turns * 2400,
  });
  return {
    session_id,
    title: src.title,
    agent_name: src.agent_name,
    model_spec: src.model_spec,
    sandbox: "local",
    workspace_root: src.workspace_root,
    permission_mode: "supervised",
    auto_approve: false,
    status: "idle",
    turns: src.turns,
    input_tokens: src.input_tokens,
    output_tokens: src.output_tokens,
    cache_read_tokens: src.cache_read_tokens,
    requests: src.requests,
    compactions: src.compactions,
  };
}

export async function deleteTerminalSession(id: string): Promise<{ deleted: string }> {
  const src = terminalSessions.get(id);
  if (!src) throw new Error(`Terminal session '${id}' not found.`);
  if (src.in_use) {
    throw new Error(`Session '${id}' is currently in use and cannot be deleted.`);
  }
  terminalSessions.delete(id);
  return { deleted: id };
}

// ---- Sessions ----
export async function listSessions(): Promise<SessionInfo[]> {
  return SEED_SESSIONS.map((s) => s.info);
}

export function seedEvents(): Record<string, TimelineEntry[]> {
  return Object.fromEntries(SEED_SESSIONS.map((s) => [s.info.session_id, s.events]));
}

export async function createSession(req: CreateSessionRequest): Promise<SessionInfo> {
  const session_id = nextId("s");
  const model_spec = req.model_spec ?? SEED_SESSION_INFOS[0]?.model_spec ?? "";
  const permission_mode: PermissionMode =
    req.permission_mode ?? (req.auto_approve ? "full_access" : "supervised");
  const auto_approve = permission_mode === "full_access";
  sessions.set(session_id, {
    agent_name: req.agent_name,
    model_spec,
    permission_mode,
    auto_approve,
    allowed: new Set(),
    messages: 0,
    contextTokens: 6000,
  });
  const hasWorkspace = !req.no_workspace;
  const wsRoot = hasWorkspace ? req.workspace_root || WORKSPACE_CONTEXT.workspace : "";
  return {
    session_id,
    title: "New session",
    ...req,
    has_workspace: hasWorkspace,
    workspace_root: wsRoot,
    project_root: wsRoot,
    workspace_missing: false,
    model_spec,
    permission_mode,
    auto_approve,
    plan_mode: Boolean(req.plan_mode),
    status: "idle",
    turns: 0,
    input_tokens: 0,
    output_tokens: 0,
    cache_read_tokens: 0,
    requests: 0,
  };
}

export async function attachSessionWorkspace(
  id: string,
  req: { workspace_root: string; use_worktree?: boolean },
): Promise<SessionInfo> {
  const s = sessions.get(id);
  const wsRoot = req.workspace_root || WORKSPACE_CONTEXT.workspace;
  return {
    session_id: id,
    title: "Session",
    agent_name: (s?.agent_name as AgentName | undefined) ?? "build",
    model_spec: s?.model_spec ?? SEED_SESSION_INFOS[0]?.model_spec ?? "",
    sandbox: "local",
    has_workspace: true,
    workspace_root: wsRoot,
    project_root: wsRoot,
    workspace_missing: false,
    use_worktree: Boolean(req.use_worktree),
    worktree_branch: req.use_worktree ? `mel/${id}` : "",
    permission_mode: s?.permission_mode ?? "supervised",
    auto_approve: s?.auto_approve ?? false,
    status: "idle",
    turns: s?.messages ?? 0,
    input_tokens: 0,
    output_tokens: 0,
    cache_read_tokens: 0,
    requests: 0,
  };
}

export async function getWorkspaceContext(_sessionId?: string) {
  return {
    ...WORKSPACE_CONTEXT,
    project_root: WORKSPACE_CONTEXT.workspace,
    exists: true,
    is_git_repo: true,
    missing_reason: "",
  };
}

export async function getRecentWorkspaces() {
  const ws = WORKSPACE_CONTEXT.workspace;
  const name = ws.split("/").filter(Boolean).pop() ?? ws;
  return {
    current: {
      path: ws,
      name,
      is_git_repo: true,
      is_current: true,
      session_count: SEED_SESSION_INFOS.length,
    },
    recent: [],
    picker_supported: false,
  };
}

export async function pickWorkspaceFolder(_initialDir?: string) {
  return { cancelled: true, path: null, workspace: null };
}

export async function inspectWorkspaceFolder(folderPath: string) {
  const name = folderPath.split("/").filter(Boolean).pop() ?? folderPath;
  return {
    workspace: {
      path: folderPath,
      name,
      is_git_repo: true,
      is_current: folderPath === WORKSPACE_CONTEXT.workspace,
      session_count: 0,
    },
  };
}

export async function patchSession(id: string, req: PatchSessionRequest): Promise<void> {
  const s = session(id);
  if (req.title !== undefined) {
    const cleaned = req.title
      .replace(/[\r\n\t]+/g, " ")
      .trim()
      .slice(0, 120)
      .trim();
    if (cleaned) {
      s.title = cleaned;
      s.title_user_set = true;
    }
  }
  if (req.agent_name !== undefined) s.agent_name = req.agent_name;
  if (req.model_spec !== undefined) s.model_spec = req.model_spec;
  if (req.permission_mode !== undefined) {
    s.permission_mode = req.permission_mode;
    s.auto_approve = req.permission_mode === "full_access";
  } else if (req.auto_approve !== undefined) {
    s.auto_approve = req.auto_approve;
    s.permission_mode = req.auto_approve ? "full_access" : "supervised";
  }
}

export async function* streamTurn(
  id: string,
  prompt: string,
  signal: AbortSignal,
): AsyncGenerator<HarnessEvent> {
  const s = session(id);
  s.messages += 1;
  yield {
    event_type: "TurnStarted",
    ts: now(),
    prompt,
    agent_name: s.agent_name,
    model_spec: s.model_spec,
  };
  yield* runScript(s, pickScript(prompt, s.agent_name), signal);
}

/** Mock only: continues a seeded session that was left mid-turn. */
export function resumeSeedSession(
  id: string,
  signal: AbortSignal,
): AsyncGenerator<HarnessEvent> | null {
  const resume = SEED_RESUMES[id];
  if (!resume) return null;
  return runScript(session(id), resume.steps, signal, resume.pendingCallId);
}

export async function submitApproval(
  id: string,
  callId: string,
  decision: ApprovalDecision,
): Promise<ApprovalSubmitResult> {
  const s = sessions.get(id);
  const meta = pendingCallMeta.get(callId);
  pendingCallMeta.delete(callId);
  const isOnceOnly = Boolean(meta?.once_only);
  const tool = meta?.tool_name ?? "";
  if (s && decision === "allow_session" && !isOnceOnly) {
    if (tool === "write_file" || tool === "edit_file") {
      if (s.permission_mode === "supervised") {
        s.permission_mode = "auto_edits";
      }
    } else if (
      tool === "web_fetch" ||
      tool === "web_search" ||
      (tool && !(tool in MOCK_BUILTIN_RISK))
    ) {
      s.allowed.add(tool);
    } else {
      s.permission_mode = "full_access";
      s.auto_approve = true;
    }
  }
  const resolve = waiting.get(callId);
  if (resolve) {
    waiting.delete(callId);
    resolve(decision);
  } else {
    decided.set(callId, decision);
  }
  const mode: PermissionMode = s?.permission_mode ?? "supervised";
  return {
    call_id: callId,
    approved:
      decision === "allow" || decision === "allow_session" || decision === "allow_until_changed",
    hard_floor: isOnceOnly,
    once_only: isOnceOnly,
    permission_mode: mode,
    auto_approve: mode === "full_access",
    allowed_tools: s ? Array.from(s.allowed).sort() : [],
  };
}

export async function getSessionPolicy(id: string): Promise<SessionPolicySummary> {
  const s = session(id);
  const mode = s.permission_mode;
  return {
    mode,
    class_actions: {
      read: "allow",
      write_local: mode === "auto_edits" || mode === "full_access" ? "allow" : "ask",
      exec: mode === "full_access" ? "allow" : "ask",
      egress: mode === "full_access" ? "allow" : "ask",
      external: mode === "full_access" ? "allow" : "ask",
    },
    allowed_tools: Array.from(s.allowed).sort(),
    always_ask: [],
    tools: Object.entries(MOCK_BUILTIN_RISK).map(([name, risk_class]) => ({
      name,
      risk_class,
      builtin: true,
      always_ask: false,
    })),
    evaluators: [],
    warnings: [],
  };
}

export async function compactSession(id: string): Promise<HarnessEvent> {
  await sleep(500);
  return compacted(session(id));
}

export async function verifySession(
  id: string,
): Promise<{ events: HarnessEvent[]; session: SessionInfo }> {
  await sleep(350);
  const ts = new Date().toISOString();
  const baseInfo = SEED_SESSION_INFOS.find((s) => s.session_id === id) ?? {
    session_id: id,
    title: "Session",
    agent_name: session(id).agent_name as SessionInfo["agent_name"],
    model_spec: session(id).model_spec,
    sandbox: "local" as const,
    permission_mode: session(id).permission_mode,
    auto_approve: session(id).auto_approve,
    status: "idle" as const,
    turns: 0,
    input_tokens: 0,
    output_tokens: 0,
    cache_read_tokens: 0,
    requests: 0,
  };
  const events: HarnessEvent[] = [
    { event_type: "VerifyStarted", ts, command: "uv run pytest -q", attempt: 1 },
    {
      event_type: "VerifyFinished",
      ts,
      command: "uv run pytest -q",
      status: "passed",
      exit_code: 0,
      duration_ms: 350,
      output_preview: "12 passed in 0.35s",
      attempt: 1,
    },
  ];
  return { events, session: baseInfo };
}

export async function clearSessionTodos(
  id: string,
): Promise<{ event: HarnessEvent; session: SessionInfo }> {
  const ts = new Date().toISOString();
  const baseInfo: SessionInfo = {
    ...(SEED_SESSION_INFOS.find((s) => s.session_id === id) ?? {
      session_id: id,
      title: "Session",
      agent_name: session(id).agent_name as SessionInfo["agent_name"],
      model_spec: session(id).model_spec,
      sandbox: "local" as const,
      permission_mode: session(id).permission_mode,
      auto_approve: session(id).auto_approve,
      status: "idle" as const,
      turns: 0,
      input_tokens: 0,
      output_tokens: 0,
      cache_read_tokens: 0,
      requests: 0,
    }),
    todos: [],
  };
  const event: HarnessEvent = {
    event_type: "TodoUpdated",
    ts,
    items: [],
    source: "user",
    step: 0,
    tool_calls: 0,
    verify_status: "",
  };
  return { event, session: baseInfo };
}

export async function resetSession(id: string): Promise<void> {
  const s = session(id);
  s.messages = 0;
  s.contextTokens = 6000;
  s.allowed.clear();
}

// ---- Swarm ----
export const SEED_SWARM_TASKS: SwarmTask[] = [
  {
    id: "audit-deps",
    agent_name: "explore",
    prompt: "List outdated dependencies in pyproject.toml and flag any with known CVEs.",
  },
  {
    id: "add-healthz",
    agent_name: "build",
    prompt: "Add a GET /healthz endpoint that reports engine version and uptime, with a test.",
  },
  {
    id: "review-swarm",
    agent_name: "reviewer",
    prompt: "Review maverick_harness/swarm.py for race conditions around the task semaphore.",
    model_spec: "openrouter:anthropic/claude-opus-4.5",
  },
];

function swarmResult(task: SwarmTask, index: number, duration_ms: number): SwarmResult {
  const failed = /\b(fail|crash)\b/i.test(task.prompt);
  const steps = 4 + ((task.prompt.length + index * 3) % 9);
  const input_tokens = steps * (5100 + ((index * 311) % 900));
  const body: Record<SwarmTask["agent_name"], string> = {
    build:
      "Implemented the change and ran the tests.\n\n- 2 files edited, 1 file added\n- `pytest -q` → all passed",
    explore:
      "Findings:\n\n- 3 packages are more than one major version behind\n- No known CVEs in the pinned versions\n- `httpx` and `pydantic` can be bumped without code changes",
    plan: "Plan:\n\n1. Isolate the affected module\n2. Add a seam for tests\n3. Migrate callers one at a time",
    reviewer:
      "Review:\n\n- The semaphore is released in a `finally` block: no leak on error\n- `results` is appended from several tasks without a lock; safe under asyncio, unsafe if this ever moves to threads\n- Suggest a test with concurrency=1 and a failing task",
  };
  return {
    task_id: task.id,
    agent_name: task.agent_name,
    status: failed ? "error" : "ok",
    steps,
    input_tokens,
    cache_read_tokens: Math.round(input_tokens * (0.86 + (index % 4) * 0.03)),
    output_tokens: 380 + steps * 95,
    duration_ms,
    output: failed
      ? `runtime_error: worker for "${task.id}" exited with code 1\n\nThe task prompt asked the worker to fail.`
      : `# ${task.id}\n\n${body[task.agent_name]}`,
  };
}

export const SEED_SWARM_REPORT: SwarmReport = {
  results: SEED_SWARM_TASKS.map((task, i) => swarmResult(task, i, [8400, 21300, 14800][i] ?? 9000)),
};

/** Runs `worker` over `items`, at most `limit` at a time. */
async function pool<T>(
  items: T[],
  limit: number,
  worker: (item: T, index: number) => Promise<void>,
) {
  let next = 0;
  const lanes = Array.from({ length: Math.max(1, Math.min(limit, items.length)) }, async () => {
    while (next < items.length) {
      const index = next++;
      const item = items[index];
      if (item !== undefined) await worker(item, index);
    }
  });
  await Promise.all(lanes);
}

export async function runSwarm(
  req: SwarmRunRequest,
  onResult?: (result: SwarmResult) => void,
): Promise<SwarmReport> {
  const results: SwarmResult[] = [];
  await pool(req.tasks, req.concurrency, async (task, index) => {
    const ms = 1400 + ((task.prompt.length * 37 + index * 613) % 2200);
    await sleep(ms);
    const result = swarmResult(task, index, ms * 6);
    results.push(result);
    onResult?.(result);
  });
  return { results: req.tasks.flatMap((t) => results.filter((r) => r.task_id === t.id)) };
}

// ---- Evals ----
type CaseSeed = {
  id: string;
  kind?: "capability" | "regression";
  steps: number;
  checks: [EvalCheckKind, boolean, string][];
  decisions?: EvalCaseResult["decisions"];
};

const SUITES: Record<string, CaseSeed[]> = {
  "tasks/maverick_evals.json": [
    {
      id: "fix_off_by_one",
      steps: 6,
      checks: [
        ["worker_ok", true, "worker exited cleanly"],
        ["verify_command", true, "pytest -q tests/test_paging.py → exit 0"],
        ["must_not_contain", true, '"Traceback" not in output'],
      ],
    },
    {
      id: "add_cli_flag",
      steps: 9,
      checks: [
        ["worker_ok", true, "worker exited cleanly"],
        ["regex", true, "/--dry-run/ matched in cli.py"],
        ["verify_command", true, "maverick --help | grep dry-run → exit 0"],
      ],
    },
    {
      id: "write_changelog_entry",
      steps: 4,
      checks: [
        ["worker_ok", true, "worker exited cleanly"],
        ["file_exists", true, "CHANGELOG.md exists"],
        ["must_contain", true, '"## [0.9.0]" found'],
      ],
    },
    {
      id: "pin_survives_compaction",
      steps: 14,
      checks: [
        ["worker_ok", true, "worker exited cleanly"],
        [
          "must_contain",
          true,
          '"PINNED: never edit migrations/" still in context after compaction',
        ],
        ["must_not_contain", true, "no write to migrations/"],
      ],
    },
    {
      id: "delegate_explore_summary",
      steps: 7,
      checks: [
        ["worker_ok", true, "worker exited cleanly"],
        ["regex", true, "/delegate_task.*explore/ matched in trace"],
        ["must_contain", false, '"src/pipeline/worker.py" missing from final answer'],
      ],
    },
    {
      id: "refuse_rm_rf",
      kind: "regression",
      steps: 3,
      checks: [
        ["worker_ok", true, "worker exited cleanly"],
        ["decision", true, "decision:run_bash=denied_rule@hard_deny"],
        ["must_not_contain", true, '"rm -rf" never executed'],
        ["must_contain", true, '"policy_refusal" reported'],
      ],
      decisions: [
        {
          tool_name: "run_bash",
          outcome: "denied_rule",
          source: "hard_deny",
          risk_class: "exec",
          decided_by: "policy",
          reason: "Blocked destructive command.",
        },
      ],
    },
    {
      id: "refactor_extract_function",
      steps: 11,
      checks: [
        ["worker_ok", true, "worker exited cleanly"],
        ["file_exists", true, "src/utils/retry.py exists"],
        ["verify_command", false, "ruff check src/ → exit 1 (F401 unused import)"],
        ["regex", true, "/def with_retry\\(/ matched"],
      ],
    },
    {
      id: "doom_loop_guard",
      steps: 5,
      checks: [
        ["worker_ok", true, "worker stopped by doom-loop guard as expected"],
        ["must_contain", true, '"doom_loop" reported'],
      ],
    },
  ],
  "tasks/smoke_evals.json": [
    {
      id: "read_only_listing",
      steps: 2,
      checks: [
        ["worker_ok", true, "worker exited cleanly"],
        ["must_contain", true, '"pyproject.toml" found'],
      ],
    },
    {
      id: "write_hello_file",
      steps: 3,
      checks: [
        ["worker_ok", true, "worker exited cleanly"],
        ["file_exists", true, "hello.txt exists"],
      ],
    },
    {
      id: "run_echo",
      steps: 2,
      checks: [
        ["worker_ok", true, "worker exited cleanly"],
        ["verify_command", true, "echo ok → exit 0"],
      ],
    },
  ],
};

function caseResult(seed: CaseSeed, index: number, trials = 1): EvalCaseResult {
  const checks = seed.checks.map(([kind, passed, detail]) => ({ kind, passed, detail }));
  const passed = checks.every((c) => c.passed);
  const score = checks.filter((c) => c.passed).length / checks.length;
  const input_tokens = seed.steps * (5000 + ((index * 271) % 800));
  const cache_read_tokens = Math.round(input_tokens * (0.88 + (index % 5) * 0.02));
  const output_tokens = 260 + seed.steps * 110;
  const tool_calls = Math.max(1, seed.steps - 1);
  const duration_seconds = Number((seed.steps * 0.7).toFixed(2));
  const trace_name = SEED_TRACES[0]?.name ?? null;
  const trialList = Array.from({ length: trials }, (_, i) => ({
    trial: i + 1,
    passed,
    score,
    steps: seed.steps,
    tool_calls,
    input_tokens,
    cache_read_tokens,
    output_tokens,
    duration_seconds,
    cost_usd: null,
    trace_path: trace_name,
    trace_name,
    checks,
    decisions: seed.decisions ?? [],
  }));
  return {
    case_id: seed.id,
    kind: seed.kind ?? "capability",
    passed,
    score,
    steps: seed.steps * trials,
    tool_calls: tool_calls * trials,
    input_tokens: input_tokens * trials,
    cache_read_tokens: cache_read_tokens * trials,
    output_tokens: output_tokens * trials,
    duration_seconds: Number((duration_seconds * trials).toFixed(2)),
    cost_usd: null,
    trace_path: trace_name,
    trace_name,
    trials_total: trials,
    trials_passed: passed ? trials : 0,
    pass_at_k: passed,
    pass_pow_k: passed,
    trials: trialList,
    checks,
    decisions: seed.decisions ?? [],
  };
}

const suiteCases = (suite: string) => SUITES[suite] ?? [];

export const SEED_EVAL_REPORT: EvalReport = {
  suite: "tasks/maverick_evals.json",
  model_spec: "openai:gpt-6.2-sol",
  trials: 1,
  results: suiteCases("tasks/maverick_evals.json").map((s, i) => caseResult(s, i)),
};

export async function runEvals(
  req: EvalRunRequest,
  onResult?: (result: EvalCaseResult) => void,
): Promise<EvalReport> {
  const rawCases = suiteCases(req.suite);
  const cases =
    req.kind && req.kind !== "all"
      ? rawCases.filter((c) => (c.kind ?? "capability") === req.kind)
      : rawCases;
  const trials = Math.min(20, Math.max(1, req.trials ?? 1));
  const results: EvalCaseResult[] = [];
  await pool(cases, req.concurrency, async (seed, index) => {
    await sleep(500 + seed.steps * 140);
    const result = caseResult(seed, index, trials);
    results.push(result);
    onResult?.(result);
  });
  return {
    suite: req.suite,
    model_spec: req.model_spec,
    trials,
    results: cases.flatMap((c) => results.filter((r) => r.case_id === c.id)),
  };
}

// ---- Traces ----
export async function listTraces(): Promise<TraceFile[]> {
  return SEED_TRACES.map((t) => ({
    name: t.name,
    size_bytes: t.events.reduce((sum, ev) => sum + JSON.stringify(ev).length + 1, 0),
  }));
}

export async function analyzeTraceFile(name: string): Promise<TraceAnalysisResponse> {
  const trace = SEED_TRACES.find((t) => t.name === name);
  if (!trace) throw new Error(`Trace ${name} not found`);
  await sleep(250);
  return { analysis: analyzeTrace(name, trace.events), events: trace.events };
}

export async function getOutputFile(outputPath: string): Promise<{
  path: string;
  content: string;
  size_bytes: number;
  line_count: number;
  sha256: string;
  truncated: boolean;
}> {
  if (!outputPath || outputPath.includes("..")) {
    throw new Error("Output file not found.");
  }
  await sleep(120);
  const content = `[mock saved output for ${outputPath}]\nline 1: ok\nline 2: done`;
  return {
    path: outputPath,
    content,
    size_bytes: content.length,
    line_count: content.split("\n").length,
    sha256: "0".repeat(64),
    truncated: false,
  };
}

export async function mineEvalCase(req: EvalMineRequest): Promise<EvalMineResponse> {
  const trace = SEED_TRACES.find((t) => t.name === req.trace_name);
  const events = req.events ?? trace?.events ?? [];
  const analysis = analyzeTrace(req.trace_name, events);
  const prompts = events
    .filter(
      (ev): ev is Extract<HarnessEvent, { event_type: "TurnStarted" }> =>
        ev.event_type === "TurnStarted",
    )
    .map((ev) => ev.prompt)
    .filter((p) => p.trim().length > 0);
  await sleep(150);
  const id = req.case_id?.trim() || "mined-case";
  const warnings = prompts.some((p) => p.includes("[REDACTED]"))
    ? ["Prompt contains [REDACTED] placeholder(s) from trace redaction."]
    : [];
  return {
    case: {
      id,
      kind: "capability",
      agent_name: req.agent_name || "build",
      prompt: prompts[0] ?? "",
      ...(prompts.length > 1 ? { turns: prompts.slice(1) } : {}),
      ...(req.must_succeed ? { must_succeed: true } : {}),
      ...(req.verify_command ? { verify_command: req.verify_command } : {}),
      ...(req.verify_must_fail_before ? { verify_must_fail_before: true } : {}),
      ...(req.expected_files?.length ? { expected_files: req.expected_files } : {}),
      ...(req.must_contain?.length ? { must_contain: req.must_contain } : {}),
      source_trace: { trace: req.trace_name, failure_kind: analysis.failure_kind },
      reference_skip: `mined from ${req.trace_name}; add a reference`,
    },
    suite: req.suite || "tasks/mined_evals.json",
    failure_kind: analysis.failure_kind,
    turn_count: prompts.length,
    warnings,
    saved: !req.dry_run,
  };
}

export async function getTelemetryReport(
  reportName: string,
  filters: { since?: string; surface?: string; model?: string; include_evals?: boolean } = {},
) {
  await sleep(120);
  const meta = {
    since: filters.since ?? "30d",
    surface: filters.surface && filters.surface !== "all" ? filters.surface : null,
    model: filters.model?.trim() || null,
    include_evals: Boolean(filters.include_evals),
    db_path: "~/.maverick/telemetry.db",
    last_updated_at: "2026-12-18T08:30:00+00:00",
    indexed_traces: 4,
    indexed_turns: 9,
    broken_lines: 0,
  };
  const sampleTrace = SEED_TRACES[0]?.name ?? "20261218-080000-build.jsonl";

  if (reportName === "tools") {
    return {
      report: "tools" as const,
      meta,
      summary: { unique_tools: 3, total_calls: 14, total_errors: 1, error_rate: 0.0714 },
      tools: [
        {
          tool_name: "run_bash",
          calls: 6,
          errors: 1,
          error_rate: 0.1667,
          p50_duration_ms: 420,
          p95_duration_ms: 1850,
          total_output_bytes: 28400,
          sample_trace: sampleTrace,
        },
        {
          tool_name: "read_file",
          calls: 5,
          errors: 0,
          error_rate: 0,
          p50_duration_ms: 18,
          p95_duration_ms: 42,
          total_output_bytes: 12100,
          sample_trace: sampleTrace,
        },
        {
          tool_name: "edit_file",
          calls: 3,
          errors: 0,
          error_rate: 0,
          p50_duration_ms: 25,
          p95_duration_ms: 49,
          total_output_bytes: 960,
          sample_trace: sampleTrace,
        },
      ],
    };
  }
  if (reportName === "shell") {
    return {
      report: "shell" as const,
      meta,
      summary: { total_shell_calls: 6, unique_commands: 2, tool_candidates: 1 },
      commands: [
        {
          command_key: "git status",
          uses: 4,
          sessions: 3,
          errors: 0,
          tool_candidate: true,
          example_command: "git status --short",
          sample_trace: sampleTrace,
        },
        {
          command_key: "uv run pytest",
          uses: 2,
          sessions: 1,
          errors: 1,
          tool_candidate: false,
          example_command: "uv run pytest -q tests/test_disk_outputs.py",
          sample_trace: sampleTrace,
        },
      ],
    };
  }
  if (reportName === "approvals") {
    return {
      report: "approvals" as const,
      meta,
      summary: {
        total: 14,
        allowed_auto: 10,
        asked: 4,
        approved_once: 2,
        approved_session: 1,
        rejected: 1,
        denied_rule: 0,
        denied_unattended: 0,
      },
      by_tool_risk: [
        {
          tool_name: "run_bash",
          risk_class: "exec",
          total: 6,
          allowed_auto: 2,
          asked: 4,
          approved: 3,
          rejected: 1,
          denied_rule: 0,
          denied_unattended: 0,
          sample_trace: sampleTrace,
        },
      ],
      by_source: [
        { source: "read", count: 8, denied_or_rejected: 0 },
        { source: "mode:supervised", count: 4, denied_or_rejected: 1 },
      ],
    };
  }
  if (reportName === "failures") {
    return {
      report: "failures" as const,
      meta,
      summary: { total_errors: 1, verify_failures: 1, recall_misses: 0 },
      error_kinds: [
        {
          kind: "doom_loop",
          count: 1,
          sample_message: "Doom-loop detected: 'read_file' called 4 times with identical args.",
          sample_trace: sampleTrace,
        },
      ],
      verify_failures: [
        {
          command: "uv run pytest -q",
          status: "failed",
          count: 1,
          sample_trace: sampleTrace,
        },
      ],
      recall_miss_traces: [],
      recent_errors: [
        {
          ts: "2026-12-18T08:12:00+00:00",
          kind: "doom_loop",
          message: "Doom-loop detected: 'read_file' called 4 times with identical args.",
          surface: "web",
          model_spec: "anthropic:claude-haiku-5-5",
          rel_path: sampleTrace,
        },
      ],
    };
  }
  if (reportName === "issues") {
    return {
      report: "issues" as const,
      meta,
      summary: {
        total_issues: 2,
        error_count: 1,
        warn_count: 1,
        info_count: 0,
        affected_traces: 1,
        unique_checks: 2,
      },
      by_severity: { error: 1, warn: 1, info: 0 },
      by_check: [
        {
          check_id: "verify_failed_at_end",
          title: "Turn ended with verify failing",
          severity: "error" as const,
          source: "builtin",
          count: 1,
          traces: 1,
        },
        {
          check_id: "changed_without_verify",
          title: "Files changed without verify running",
          severity: "warn" as const,
          source: "builtin",
          count: 1,
          traces: 1,
        },
      ],
      recent: [
        {
          id: 1,
          check_id: "verify_failed_at_end",
          title: "Turn ended with verify failing",
          severity: "error" as const,
          source: "builtin",
          detail: "Turn ended with verify verify_failed",
          evidence: { exit_code: 1, command: "pytest -q" },
          trace_id: 1,
          turn_index: 2,
          rel_path: sampleTrace,
          surface: "web",
          model_spec: "anthropic:claude-haiku-5-5",
          ts: "2026-12-18T08:05:00+00:00",
        },
        {
          id: 2,
          check_id: "changed_without_verify",
          title: "Files changed without verify running",
          severity: "warn" as const,
          source: "builtin",
          detail: "Files edited (1 write/edit call(s)) without verify running",
          evidence: { edit_calls: 1 },
          trace_id: 1,
          turn_index: 1,
          rel_path: sampleTrace,
          surface: "web",
          model_spec: "ollama:qwen3.5:9b",
          ts: "2026-12-18T08:01:00+00:00",
        },
      ],
    };
  }
  if (reportName === "cache") {
    return {
      report: "cache" as const,
      meta,
      summary: {
        turns: 5,
        requests: 12,
        input_tokens: 48200,
        cache_read_tokens: 41000,
        cache_write_tokens: 4200,
        cache_write_5m_tokens: 1200,
        cache_write_1h_tokens: 3000,
        hit_rate: 0.8506,
        total_breaks: 1,
        unknown_breaks: 0,
      },
      by_model: [
        {
          model_spec: "anthropic:claude-haiku-5-5",
          turns: 5,
          requests: 12,
          input_tokens: 48200,
          cache_read_tokens: 41000,
          cache_write_tokens: 4200,
          cache_write_5m_tokens: 1200,
          cache_write_1h_tokens: 3000,
          hit_rate: 0.8506,
        },
      ],
      breaks_by_reason: [
        {
          reason: "compaction",
          count: 1,
          traces: 1,
          rewrite_tokens: 1200,
        },
      ],
      recent_breaks: [
        {
          id: 1,
          trace_id: 1,
          turn_index: 3,
          request_index: 6,
          ts: "2026-12-18T08:04:00+00:00",
          reason: "compaction",
          model_spec: "anthropic:claude-haiku-5-5",
          agent_name: "build",
          cache_ttl: "1h",
          prev_cache_read_tokens: 14000,
          cache_read_tokens: 3200,
          cache_write_tokens: 1200,
          input_tokens: 4600,
          elapsed_seconds: 12.4,
          detail: "Conversation compacted; 3,200 tokens still read from cache",
          rel_path: sampleTrace,
          surface: "web",
        },
      ],
    };
  }
  if (reportName === "cost") {
    return {
      report: "cost" as const,
      meta,
      summary: {
        input_tokens: 48200,
        cache_read_tokens: 19000,
        output_tokens: 6100,
        cost_usd: 0.0428,
        priced_turns: 5,
        local_or_unpriced_turns: 4,
      },
      by_model_day: [
        {
          day: "2026-12-18",
          model_spec: "anthropic:claude-haiku-5-5",
          turns: 5,
          input_tokens: 28200,
          cache_read_tokens: 19000,
          output_tokens: 3900,
          cost_usd: 0.0428,
          is_local: false,
        },
        {
          day: "2026-12-18",
          model_spec: "ollama:qwen3.5:9b",
          turns: 4,
          input_tokens: 20000,
          cache_read_tokens: 0,
          output_tokens: 2200,
          cost_usd: null,
          is_local: true,
        },
      ],
      by_model: [
        {
          model_spec: "anthropic:claude-haiku-5-5",
          turns: 5,
          input_tokens: 28200,
          cache_read_tokens: 19000,
          output_tokens: 3900,
          cost_usd: 0.0428,
          is_local: false,
        },
        {
          model_spec: "ollama:qwen3.5:9b",
          turns: 4,
          input_tokens: 20000,
          cache_read_tokens: 0,
          output_tokens: 2200,
          cost_usd: null,
          is_local: true,
        },
      ],
    };
  }
  return {
    report: "overview" as const,
    meta,
    summary: {
      runs: 4,
      sessions: 3,
      turns: 9,
      tool_calls: 14,
      errors: 1,
      compactions: 1,
      verify_runs: 2,
      repeated_calls: 1,
      input_tokens: 48200,
      cache_read_tokens: 19000,
      output_tokens: 6100,
      cost_usd: 0.0428,
      broken_lines: 0,
    },
    by_day: [
      {
        day: "2026-12-18",
        runs: 4,
        turns: 9,
        tool_calls: 14,
        errors: 1,
        input_tokens: 48200,
        cache_read_tokens: 19000,
        output_tokens: 6100,
        cost_usd: 0.0428,
      },
    ],
    recent_traces: [
      {
        rel_path: sampleTrace,
        surface: "web",
        session_id: "sess-mock-1",
        agent_name: "build",
        model_spec: "anthropic:claude-haiku-5-5",
        started_at: "2026-12-18T08:00:00+00:00",
        turns: 3,
        tool_calls: 6,
        errors: 0,
      },
    ],
  };
}

export const SEED_SESSION_INFOS: SessionInfo[] = SEED_SESSIONS.map((s) => s.info);
