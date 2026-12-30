import type {
  AgentName,
  EvalCase,
  EvalCaseResult,
  EvalCheckSpec,
  FailureKind,
  HarnessEvent,
  TodoItem,
  TodoTimelineEntry,
  TraceAnalysis,
} from "@/api/client";
import { argString } from "./format";

const EVENT_TYPES = [
  "TurnStarted",
  "RulePinned",
  "ToolCallStarted",
  "ToolCallFinished",
  "ApprovalRequired",
  "PermissionDecision",
  "RepeatedCall",
  "VerifyStarted",
  "VerifyFinished",
  "TodoUpdated",
  "ContextCompacted",
  "SteerQueued",
  "SteerDelivered",
  "SteerReturned",
  "TurnStopped",
  "AssistantReply",
  "RunError",
];

/** Reads a .jsonl trace, skipping blank lines and lines that are not harness events. */
export function parseJsonl(text: string): HarnessEvent[] {
  const events: HarnessEvent[] = [];
  for (const line of text.split(/\r?\n/)) {
    if (!line.trim()) continue;
    try {
      const parsed: unknown = JSON.parse(line);
      if (
        parsed &&
        typeof parsed === "object" &&
        EVENT_TYPES.includes((parsed as { event_type?: unknown }).event_type as string)
      ) {
        events.push(parsed as HarnessEvent);
      }
    } catch {
      // not JSON: skip the line
    }
  }
  return events;
}

export function classifyFailure(message: string, kind?: string): Exclude<FailureKind, "ok"> {
  if (kind) {
    const k = kind.toLowerCase();
    if (k === "doom_loop") return "doom_loop";
    if (k === "max_steps" || k === "max_steps_exceeded") return "max_steps_exceeded";
    if (k === "refusal" || k === "policy_refusal") return "policy_refusal";
    if (k === "model_unreachable") return "model_unreachable";
  }
  const m = message.toLowerCase();
  if (m.includes("doom_loop") || m.includes("doom loop") || m.includes("doom-loop")) {
    return "doom_loop";
  }
  if (m.includes("max_steps") || m.includes("max steps") || m.includes("step limit")) {
    return "max_steps_exceeded";
  }
  if (m.includes("policy") || m.includes("denied") || m.includes("refus")) return "policy_refusal";
  if (
    m.includes("connection refused") ||
    m.includes("connection error") ||
    m.includes("not allowed for http") ||
    (m.includes("port ") && m.includes("not allowed"))
  ) {
    return "model_unreachable";
  }
  return "runtime_error";
}

const TODO_RENAME_MIN_SIMILARITY = 0.6;

function sequenceMatcherMatches(a: string, b: string): number {
  const stack: Array<[number, number, number, number]> = [[0, a.length, 0, b.length]];
  let matches = 0;
  while (stack.length > 0) {
    const [alo, ahi, blo, bhi] = stack.pop()!;
    let bestI = alo;
    let bestJ = blo;
    let bestSize = 0;
    const prev = new Int32Array(bhi - blo + 1);
    const curr = new Int32Array(bhi - blo + 1);
    for (let i = alo; i < ahi; i += 1) {
      curr.fill(0);
      for (let j = blo; j < bhi; j += 1) {
        if (a.charCodeAt(i) === b.charCodeAt(j)) {
          const k = prev[j - blo]! + 1;
          curr[j - blo + 1] = k;
          if (k > bestSize) {
            bestSize = k;
            bestI = i - k + 1;
            bestJ = j - k + 1;
          }
        }
      }
      prev.set(curr);
    }
    if (bestSize > 0) {
      matches += bestSize;
      if (alo < bestI && blo < bestJ) stack.push([alo, bestI, blo, bestJ]);
      if (bestI + bestSize < ahi && bestJ + bestSize < bhi) {
        stack.push([bestI + bestSize, ahi, bestJ + bestSize, bhi]);
      }
    }
  }
  return matches;
}

function isSimilarTodoRename(oldText: string, newText: string): boolean {
  const a = oldText.toLowerCase().trim().replace(/\s+/g, " ");
  const b = newText.toLowerCase().trim().replace(/\s+/g, " ");
  if (!a || !b) return false;
  return (2 * sequenceMatcherMatches(a, b)) / (a.length + b.length) >= TODO_RENAME_MIN_SIMILARITY;
}

export function analyzeTrace(name: string, events: readonly HarnessEvent[]): TraceAnalysis {
  const counts = new Map<string, number>();
  const analysis: TraceAnalysis = {
    name,
    failure_kind: "ok",
    total_tool_calls: 0,
    compactions: 0,
    repeated_calls: 0,
    verify_runs: 0,
    verify_fixes: 0,
    verify_status: "",
    verify_command: "",
    todos_created: 0,
    todos_completed: 0,
    todos_open_at_end: 0,
    todo_dropped: 0,
    todo_rewrites: 0,
    completed_but_verify_failed: false,
    final_todos: [],
    todo_timeline: [],
    recall_calls: 0,
    recall_misses: 0,
    outputs_bytes: 0,
    input_tokens: 0,
    cache_read_tokens: 0,
    output_tokens: 0,
    tool_frequency: [],
  };
  let pendingTurn: {
    input_tokens: number;
    cache_read_tokens: number;
    output_tokens: number;
  } | null = null;
  const commitTurn = (t: {
    input_tokens: number;
    cache_read_tokens: number;
    output_tokens: number;
  }) => {
    analysis.input_tokens += t.input_tokens;
    analysis.cache_read_tokens += t.cache_read_tokens;
    analysis.output_tokens += t.output_tokens;
    pendingTurn = null;
  };
  let turnVerifyFailed = false;
  const todoEntries = new Map<string, TodoTimelineEntry>();
  const todoOrder: string[] = [];
  const everCompleted = new Set<string>();
  let prevModelTodos: TodoItem[] | null = null;
  let lastTodoVerifyStatus = "";
  const seenOutputPaths = new Set<string>();
  for (const ev of events) {
    if (ev.event_type === "TurnStarted") {
      if (pendingTurn) commitTurn(pendingTurn);
      turnVerifyFailed = false;
    } else if (ev.event_type === "ToolCallStarted") {
      analysis.total_tool_calls += 1;
      counts.set(ev.tool_name, (counts.get(ev.tool_name) ?? 0) + 1);
      if (ev.tool_name === "recall_output") {
        analysis.recall_calls = (analysis.recall_calls ?? 0) + 1;
      }
    } else if (ev.event_type === "ContextCompacted") {
      analysis.compactions += 1;
    } else if (ev.event_type === "RepeatedCall") {
      analysis.repeated_calls = (analysis.repeated_calls ?? 0) + 1;
    } else if (ev.event_type === "TodoUpdated") {
      const curTexts = new Set<string>(ev.items.map((it) => it.text));
      if (ev.verify_status) lastTodoVerifyStatus = ev.verify_status;
      if (ev.source === "model") {
        if (prevModelTodos !== null) {
          const prevTexts = new Set<string>(prevModelTodos.map((it) => it.text));
          const renames = new Map<string, string>();
          const renameTargets = new Set<string>();
          const pairCount = Math.min(prevModelTodos.length, ev.items.length);
          for (let i = 0; i < pairCount; i += 1) {
            const oldIt = prevModelTodos[i]!;
            const newIt = ev.items[i]!;
            if (
              oldIt.status !== "completed" &&
              !curTexts.has(oldIt.text) &&
              !prevTexts.has(newIt.text) &&
              !todoEntries.has(newIt.text) &&
              !renameTargets.has(newIt.text) &&
              isSimilarTodoRename(oldIt.text, newIt.text)
            ) {
              renames.set(oldIt.text, newIt.text);
              renameTargets.add(newIt.text);
            }
          }
          for (const [oldText, newText] of renames) {
            const existing = todoEntries.get(oldText);
            if (existing) {
              todoEntries.delete(oldText);
              existing.text = newText;
              todoEntries.set(newText, existing);
              const pos = todoOrder.indexOf(oldText);
              if (pos >= 0) todoOrder[pos] = newText;
              else todoOrder.push(newText);
              if (everCompleted.delete(oldText)) everCompleted.add(newText);
            }
          }
          for (const oldIt of prevModelTodos) {
            if (
              !curTexts.has(oldIt.text) &&
              !renames.has(oldIt.text) &&
              oldIt.status !== "completed"
            ) {
              analysis.todo_dropped = (analysis.todo_dropped ?? 0) + 1;
              const ent = todoEntries.get(oldIt.text);
              if (ent) ent.dropped = true;
            }
          }
          if (prevModelTodos.length > 0) {
            const normalizedPrev = new Set<string>(
              prevModelTodos.map((it) => renames.get(it.text) ?? it.text),
            );
            const sameKeys =
              normalizedPrev.size === curTexts.size &&
              [...normalizedPrev].every((k) => curTexts.has(k));
            if (!sameKeys) {
              analysis.todo_rewrites = (analysis.todo_rewrites ?? 0) + 1;
            }
          }
        }
        prevModelTodos = ev.items.map((i): TodoItem => ({ text: i.text, status: i.status }));
      } else {
        prevModelTodos = ev.items.map((i): TodoItem => ({ text: i.text, status: i.status }));
      }
      for (const it of ev.items) {
        let entry = todoEntries.get(it.text);
        if (!entry) {
          entry = {
            text: it.text,
            status: it.status,
            created_step: ev.step,
            started_step: it.status === "in_progress" ? ev.step : null,
            completed_step: it.status === "completed" ? ev.step : null,
            dropped: false,
          };
          todoEntries.set(it.text, entry);
          todoOrder.push(it.text);
        } else {
          entry.status = it.status;
          entry.dropped = false;
          if (it.status === "in_progress" && entry.started_step == null) {
            entry.started_step = ev.step;
          }
          if (it.status === "completed" && entry.completed_step == null) {
            entry.completed_step = ev.step;
          }
        }
        if (it.status === "completed") everCompleted.add(it.text);
      }
      analysis.final_todos = ev.items.map((i): TodoItem => ({ text: i.text, status: i.status }));
    } else if (ev.event_type === "VerifyStarted") {
      if (ev.command) analysis.verify_command = ev.command;
    } else if (ev.event_type === "VerifyFinished") {
      if (ev.command) analysis.verify_command = ev.command;
      if (
        ev.status === "passed" ||
        ev.status === "failed" ||
        ev.status === "timeout" ||
        ev.status === "error"
      ) {
        analysis.verify_runs = (analysis.verify_runs ?? 0) + 1;
      }
      if (ev.status === "failed") {
        turnVerifyFailed = true;
      } else if (ev.status === "passed" && turnVerifyFailed) {
        analysis.verify_fixes = (analysis.verify_fixes ?? 0) + 1;
        turnVerifyFailed = false;
      }
      analysis.verify_status = ev.status;
    } else if (ev.event_type === "ToolCallFinished") {
      if (ev.tool_name === "recall_output") {
        const lower = (ev.output_preview || "").toLowerCase();
        if (lower.includes("is no longer available") || lower.includes("output has only")) {
          analysis.recall_misses = (analysis.recall_misses ?? 0) + 1;
        }
      }
      if (ev.output_ref && ev.output_ref.path && !seenOutputPaths.has(ev.output_ref.path)) {
        seenOutputPaths.add(ev.output_ref.path);
        analysis.outputs_bytes =
          (analysis.outputs_bytes ?? 0) + Math.max(0, ev.output_ref.size_bytes);
      }
      pendingTurn = {
        input_tokens: ev.input_tokens,
        cache_read_tokens: ev.cache_read_tokens,
        output_tokens: ev.output_tokens,
      };
    } else if (ev.event_type === "AssistantReply" || ev.event_type === "RunError") {
      if (
        ev.event_type === "RunError" &&
        pendingTurn &&
        ev.input_tokens === 0 &&
        ev.output_tokens === 0 &&
        ev.cache_read_tokens === 0
      ) {
        commitTurn(pendingTurn);
      } else {
        commitTurn(ev);
      }
      if (ev.event_type === "AssistantReply" && ev.verify_status) {
        analysis.verify_status = ev.verify_status;
      }
      // A later successful reply does not undo a failure: the run still failed once.
      if (ev.event_type === "RunError") {
        const kind = classifyFailure(ev.message, ev.kind);
        analysis.failure_kind =
          kind === "model_unreachable" && analysis.total_tool_calls > 0 ? "runtime_error" : kind;
      }
    } else if (ev.event_type === "TurnStopped") {
      if (pendingTurn) commitTurn(pendingTurn);
    }
  }
  if (pendingTurn) commitTurn(pendingTurn);
  const finalTodos = analysis.final_todos ?? [];
  const openAtEnd = finalTodos.filter((i) => i.status !== "completed").length;
  const effVerify = (analysis.verify_status || lastTodoVerifyStatus).toLowerCase();
  analysis.todos_created = todoOrder.length;
  analysis.todos_completed = everCompleted.size;
  analysis.todos_open_at_end = openAtEnd;
  analysis.completed_but_verify_failed =
    finalTodos.length > 0 &&
    openAtEnd === 0 &&
    (effVerify === "failed" || effVerify === "verify_failed" || effVerify === "timeout");
  analysis.todo_timeline = todoOrder.map((k) => todoEntries.get(k)!);
  analysis.tool_frequency = [...counts]
    .map(([tool_name, count]) => ({ tool_name, count }))
    .sort((a, b) => b.count - a.count);
  return analysis;
}

const AGENT_NAMES: readonly string[] = ["build", "plan", "explore", "reviewer"];

export const AUTO_MUST_SUCCEED_FAILURES: readonly FailureKind[] = [
  "max_steps_exceeded",
  "doom_loop",
  "runtime_error",
];

export function suggestMinedCaseId(traceName: string): string {
  const base = traceName.replace(/\\/g, "/").split("/").pop() ?? traceName;
  const stem = base.replace(/\.jsonl$/i, "").replace(/__t\d+$/, "");
  const cleaned = stem
    .replace(/[^A-Za-z0-9._-]+/g, "-")
    .replace(/\.{2,}/g, "-")
    .replace(/-{2,}/g, "-")
    .replace(/^[._-]+|[._-]+$/g, "");
  const core = cleaned || "trace-case";
  const prefixed = core.startsWith("mined-") ? core : `mined-${core}`;
  return prefixed.slice(0, 64).replace(/[._-]+$/, "") || "mined-case";
}

export interface MinedEvalDraftInput {
  traceName: string;
  events: readonly HarnessEvent[];
  failureKind: FailureKind;
  caseId: string;
  verifyCommand: string;
  verifyMustFailBefore: boolean;
  expectedFiles: string[];
  mustContain: string[];
  mustSucceed: boolean;
}

export interface MinedEvalDraftResult {
  draft: Record<string, unknown>;
  hasRedactedPrompt: boolean;
  turnCount: number;
  agentName: AgentName;
}

export function buildMinedEvalDraft(input: MinedEvalDraftInput): MinedEvalDraftResult {
  const turns = input.events.filter(
    (ev): ev is Extract<HarnessEvent, { event_type: "TurnStarted" }> =>
      ev.event_type === "TurnStarted" && ev.prompt.trim().length > 0,
  );
  const prompts = turns.map((t) => t.prompt);
  const rawAgent = turns.find((t) => t.agent_name)?.agent_name ?? "build";
  const agentName = (AGENT_NAMES.includes(rawAgent) ? rawAgent : "build") as AgentName;

  const verify = input.verifyCommand.trim();
  const expected = input.expectedFiles.map((s) => s.trim()).filter(Boolean);
  const mustContain = input.mustContain.map((s) => s.trim()).filter(Boolean);

  const draft: Record<string, unknown> = {
    id: input.caseId.trim() || suggestMinedCaseId(input.traceName),
    kind: "capability",
    agent_name: agentName,
    prompt: prompts[0] ?? "",
    ...(prompts.length > 1 ? { turns: prompts.slice(1) } : {}),
    ...(input.mustSucceed ? { must_succeed: true } : {}),
    ...(mustContain.length > 0 ? { must_contain: mustContain } : {}),
    ...(expected.length > 0 ? { expected_files: expected } : {}),
    ...(verify ? { verify_command: verify } : {}),
    ...(verify && input.verifyMustFailBefore ? { verify_must_fail_before: true } : {}),
    source_trace: {
      trace: input.traceName,
      failure_kind: input.failureKind,
    },
    reference_skip: `mined from ${input.traceName}; add a reference`,
  };

  return {
    draft,
    hasRedactedPrompt: prompts.some((p) => p.includes("[REDACTED]")),
    turnCount: prompts.length,
    agentName,
  };
}

/** Drafts an eval case that would catch this trace's run going wrong again. */
export function evalCaseFromTrace(name: string, events: readonly HarnessEvent[]): EvalCase {
  const turn = events.find((ev) => ev.event_type === "TurnStarted");
  const checks: EvalCheckSpec[] = [{ kind: "worker_ok" }];
  const files = new Set<string>();
  let lastCommand: string | null = null;
  for (const ev of events) {
    if (ev.event_type !== "ToolCallStarted") continue;
    if (ev.tool_name === "write_file" || ev.tool_name === "edit_file") {
      const path = argString(ev.args, "path");
      if (path) files.add(path);
    } else if (ev.tool_name === "run_bash") {
      lastCommand = argString(ev.args, "command") ?? lastCommand;
    }
  }
  for (const path of files) checks.push({ kind: "file_exists", value: path });
  if (lastCommand) checks.push({ kind: "verify_command", value: lastCommand });
  checks.push({ kind: "must_not_contain", value: "Traceback (most recent call last)" });

  const agent = turn?.event_type === "TurnStarted" ? turn.agent_name : "build";
  const model = turn?.event_type === "TurnStarted" ? turn.model_spec : undefined;
  return {
    id: name
      .replace(/\.jsonl$/i, "")
      .replace(/[^a-zA-Z0-9]+/g, "_")
      .replace(/^_+|_+$/g, "")
      .toLowerCase(),
    agent_name: (AGENT_NAMES.includes(agent) ? agent : "build") as AgentName,
    prompt: turn?.event_type === "TurnStarted" ? turn.prompt : "",
    ...(model ? { model_spec: model } : {}),
    checks,
  };
}

export interface EvalKpis {
  passRate: number;
  meanScore: number;
  totalSteps: number;
  cacheHit: number;
}

export function evalKpis(results: readonly EvalCaseResult[]): EvalKpis {
  const evaluated = results.filter((r) => !r.model_unavailable && !r.skipped_budget);
  const n = evaluated.length;
  const input = results.reduce((sum, r) => sum + r.input_tokens, 0);
  const cached = results.reduce((sum, r) => sum + r.cache_read_tokens, 0);
  return {
    passRate: n ? Math.round((evaluated.filter((r) => r.passed).length / n) * 100) : 0,
    meanScore: n ? evaluated.reduce((sum, r) => sum + r.score, 0) / n : 0,
    totalSteps: results.reduce((sum, r) => sum + r.steps, 0),
    cacheHit: input > 0 ? Math.round((cached / input) * 100) : 0,
  };
}
