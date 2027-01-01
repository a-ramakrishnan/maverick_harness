import type {
  ApprovalDecision,
  FailureKind,
  HarnessEvent,
  PendingSteer,
  PermissionDecider,
  PermissionOutcome,
  SavedThinkingEntry,
  TodoItem,
} from "@/api/client";
import { argString } from "./format";
import { classifyFailure } from "./trace";

/** Events the UI records itself, next to the ones the engine streams. */
export type LocalEvent =
  | { event_type: "ModelSwitched"; ts: string; model_spec: string }
  | { event_type: "ApprovalResolved"; ts: string; call_id: string; decision: ApprovalDecision }
  | {
      event_type: "TurnStopped";
      ts: string;
      reason?: "cancelled" | "steered" | "interrupted" | "server_restarted";
      dropped_queue?: string[];
      returned_messages?: string[];
    };

export type TimelineEntry = HarnessEvent | LocalEvent;

export type ToolStatus = "running" | "ok" | "error" | "refused" | "stopped";

export interface StepPermissionInfo {
  outcome: PermissionOutcome;
  source: string;
  reason: string;
  decided_by: PermissionDecider;
  risk_class?: string;
  agent_name?: string;
}

export function isRefusedOutcome(outcome: PermissionOutcome): boolean {
  return outcome === "rejected" || outcome === "denied_rule" || outcome === "denied_unattended";
}

export function isToolRefusalOutput(output: string): boolean {
  return /^\s*(?:\[denied\]|permission denied\b)/i.test(output);
}

export function parseBashExitCode(output: string): number | null {
  const m = /^\s*exit_code:\s*(-?\d+)\b/i.exec(output);
  if (!m) return null;
  const code = Number.parseInt(m[1]!, 10);
  return Number.isFinite(code) ? code : null;
}

function isToolRuntimeError(output: string): boolean {
  return /^\s*(error|traceback)/i.test(output);
}

export type TimelineItem =
  | { kind: "user"; id: string; ts: string; prompt: string; agent_name: string }
  | {
      kind: "tool";
      id: string;
      ts: string;
      tool_name: string;
      tool_call_id?: string;
      args: string;
      status: ToolStatus;
      output: string | null;
      exitCode?: number;
      durationMs?: number;
      decision?: StepPermissionInfo;
    }
  | {
      kind: "delegation";
      id: string;
      ts: string;
      tool_call_id?: string;
      agent: string;
      task: string;
      status: ToolStatus;
      summary: string | null;
      durationMs?: number;
      decision?: StepPermissionInfo;
    }
  | {
      kind: "assistant_note";
      id: string;
      ts: string;
      text: string;
      request_index?: number;
      partial?: boolean;
    }
  | {
      kind: "thinking";
      id: string;
      ts: string;
      text: string;
      durationMs: number;
      request_index?: number;
      partial?: boolean;
    }
  | {
      kind: "helper_progress";
      id: string;
      ts: string;
      helper_name: string;
      tool_name: string;
      summary: string;
      status: "running" | "done" | "error" | "stopped";
      step: number;
    }
  | {
      kind: "compaction";
      id: string;
      ts: string;
      before_messages: number;
      after_messages: number;
      tokens_before: number;
      tokens_after: number;
      stages?: Array<{ stage: string; tokens_saved: number }>;
      decision_source?: string;
      agent_name?: string;
      note?: string;
    }
  | {
      kind: "assistant";
      id: string;
      ts: string;
      text: string;
      model_spec: string | null;
      steps: number;
      input_tokens: number;
      output_tokens: number;
      cache_read_tokens?: number;
      cache_write_tokens?: number;
      duration_ms?: number;
      verify_status?: string;
    }
  | {
      kind: "error";
      id: string;
      ts: string;
      failure: FailureKind;
      message: string;
      model_spec?: string | null;
      input_tokens?: number;
      output_tokens?: number;
      cache_read_tokens?: number;
      cache_write_tokens?: number;
      duration_ms?: number;
    }
  | {
      kind: "decision";
      id: string;
      ts: string;
      tool_name: string;
      tool_call_id?: string;
      risk_class?: string;
      outcome: PermissionOutcome;
      source: string;
      reason: string;
      decided_by: PermissionDecider;
      agent_name?: string;
    }
  | {
      kind: "repeated_call";
      id: string;
      ts: string;
      tool_name: string;
      args_preview: string;
      count: number;
      action: "noted" | "stopped";
      agent_name?: string;
    }
  | {
      kind: "verify";
      id: string;
      ts: string;
      command: string;
      attempt: number;
      status:
        | "running"
        | "passed"
        | "failed"
        | "timeout"
        | "not_approved"
        | "skipped_no_changes"
        | "error";
      exit_code?: number | null;
      duration_ms?: number;
      output_preview: string;
    }
  | {
      kind: "todo";
      id: string;
      ts: string;
      items: TodoItem[];
      source: "model" | "user";
      step: number;
    }
  | {
      kind: "checks_note";
      id: string;
      ts: string;
      note: string;
      severity: "warn" | "error";
    }
  | {
      kind: "budget_warning";
      id: string;
      ts: string;
      message: string;
      scope: string;
      dimension: string;
      percent: number;
    }
  | {
      kind: "cache_break";
      id: string;
      ts: string;
      reason: string;
      detail: string;
      model_spec?: string;
      prev_cache_read_tokens: number;
      cache_read_tokens: number;
    }
  | {
      kind: "mel_note";
      id: string;
      ts: string;
      message: string;
    }
  | {
      kind: "workspace_attached";
      id: string;
      ts: string;
      workspace_root: string;
      use_worktree?: boolean;
      worktree_branch?: string;
      note: string;
    }
  | {
      kind: "question_answered";
      id: string;
      ts: string;
      question_kind: "question" | "plan_approval";
      answer: string;
      plan_decision?: string | null;
      cancelled?: boolean;
    }
  | {
      kind: "question_expired";
      id: string;
      ts: string;
      question_kind: "question" | "plan_approval";
    }
  | {
      kind: "plan_mode_changed";
      id: string;
      ts: string;
      active: boolean;
      source?: string;
      permission_mode: string;
    }
  | { kind: "steer_queued"; id: string; ts: string; steer_id: string; text: string }
  | { kind: "steer_delivered"; id: string; ts: string; steer_id: string; text: string }
  | { kind: "model_switch"; id: string; ts: string; model_spec: string }
  | { kind: "pin"; id: string; ts: string; rules: string[]; dropped?: string[] }
  | {
      kind: "stopped";
      id: string;
      ts: string;
      reason?: "cancelled" | "steered" | "interrupted" | "server_restarted";
      dropped_queue?: string[];
    };

export function isToolError(output: string): boolean {
  const bashCode = parseBashExitCode(output);
  if (bashCode !== null && bashCode !== 0) return true;
  return /^\s*(error|\[denied\]|permission denied\b|traceback)/i.test(output);
}

function parseTsMs(ts: string): number | null {
  const parsed = Date.parse(ts);
  return Number.isFinite(parsed) ? parsed : null;
}

function resolveDurationMs(
  evDurationMs: number | undefined,
  turnStartMs: number | null,
  evTs: string,
): number | undefined {
  if (evDurationMs !== undefined && evDurationMs > 0) return evDurationMs;
  if (turnStartMs !== null) {
    const endMs = parseTsMs(evTs);
    if (endMs !== null && endMs >= turnStartMs) return endMs - turnStartMs;
  }
  if (evDurationMs !== undefined && evDurationMs >= 0) return evDurationMs;
  return undefined;
}

type ToolOrDelegationItem = Extract<TimelineItem, { kind: "tool" | "delegation" }>;

/**
 * Interleave persisted per-request thinking entries with the session's event list using
 * each entry's ``after_seq`` anchor so thinking sits in exact chronological order inside
 * its turn's folded steps (without ever counting toward ``session_events``).
 */
export function mergeEventsWithThinking(
  events: readonly TimelineEntry[],
  thinking?: readonly SavedThinkingEntry[],
): TimelineEntry[] {
  if (!thinking || thinking.length === 0) return events as TimelineEntry[];
  if (events.length === 0) return events as TimelineEntry[];
  const sorted = [...thinking].sort((a, b) => a.after_seq - b.after_seq || a.id - b.id);
  const toEvent = (t: SavedThinkingEntry): HarnessEvent => ({
    event_type: "AssistantThinking",
    ts: t.ts,
    id: t.id,
    turn_index: t.turn_index,
    after_seq: t.after_seq,
    request_index: t.request_index,
    text: t.text,
    duration_ms: t.duration_ms,
    ...(t.partial ? { partial: true } : {}),
  });

  // Drop thinking that belongs before the first kept event (e.g. when the 500-event
  // cap trims earlier turns), so old thinking never lands in the oldest visible turn.
  let firstKeptSeq: number | null = null;
  for (const ev of events) {
    const rawSeq = (ev as { seq?: unknown }).seq;
    if (typeof rawSeq === "number" && rawSeq > 0) {
      firstKeptSeq = rawSeq;
      break;
    }
  }

  const out: TimelineEntry[] = [];
  let tIdx = 0;
  if (firstKeptSeq !== null && firstKeptSeq > 1) {
    while (tIdx < sorted.length && sorted[tIdx]!.after_seq < firstKeptSeq) {
      tIdx += 1;
    }
  }
  let seenSeq = 0;
  let sawAnySeq = false;

  for (const ev of events) {
    out.push(ev);
    const rawSeq = (ev as { seq?: unknown }).seq;
    if (typeof rawSeq === "number" && rawSeq > 0) {
      seenSeq = Math.max(seenSeq, rawSeq);
      sawAnySeq = true;
    } else if (!sawAnySeq) {
      seenSeq += 1;
    }
    while (tIdx < sorted.length && sorted[tIdx]!.after_seq <= seenSeq) {
      out.push(toEvent(sorted[tIdx]!));
      tIdx += 1;
    }
  }
  while (tIdx < sorted.length) {
    out.push(toEvent(sorted[tIdx]!));
    tIdx += 1;
  }
  return out;
}

/** Folds the raw event stream into the cards the chat timeline shows. */
export function buildTimeline(events: readonly TimelineEntry[]): TimelineItem[] {
  const items: TimelineItem[] = [];
  let model: string | null = null;
  let turnStartMs: number | null = null;
  let pendingTurnUsage: {
    input_tokens: number;
    output_tokens: number;
    cache_read_tokens: number;
    cache_write_tokens: number;
  } | null = null;
  const startedAtByItemId = new Map<string, number>();
  const pendingDecisionByCallId = new Map<string, StepPermissionInfo>();
  const approvalStartByCallId = new Map<string, number>();
  const approvalWaitMsByCallId = new Map<string, number>();
  const userDecisionTsByCallId = new Map<string, number>();

  const stopRunning = () => {
    for (const item of items) {
      if ((item.kind === "tool" || item.kind === "delegation") && item.status === "running") {
        item.status = "stopped";
      } else if (item.kind === "verify" && item.status === "running") {
        item.status = "error";
      }
    }
  };

  events.forEach((ev, i) => {
    const id = String(i);
    switch (ev.event_type) {
      case "TurnStarted":
        if (ev.prompt.trimStart().startsWith("[Mel note:")) {
          items.push({ kind: "mel_note", id, ts: ev.ts, message: ev.prompt.trim() });
          break;
        }
        if (ev.model_spec) model = ev.model_spec;
        turnStartMs = parseTsMs(ev.ts);
        pendingTurnUsage = null;
        items.push({ kind: "user", id, ts: ev.ts, prompt: ev.prompt, agent_name: ev.agent_name });
        break;
      case "ToolCallStarted": {
        const callId = ev.tool_call_id?.trim() || undefined;
        const earlyDecision = callId ? pendingDecisionByCallId.get(callId) : undefined;
        if (callId && earlyDecision) pendingDecisionByCallId.delete(callId);
        const startMs = parseTsMs(ev.ts);
        if (startMs !== null) startedAtByItemId.set(id, startMs);
        if (ev.tool_name === "delegate_task") {
          items.push({
            kind: "delegation",
            id,
            ts: ev.ts,
            ...(callId ? { tool_call_id: callId } : {}),
            agent: argString(ev.args, "agent") ?? argString(ev.args, "agent_name") ?? "subagent",
            task: argString(ev.args, "task") ?? ev.args,
            status: "running",
            summary: null,
            ...(earlyDecision ? { decision: earlyDecision } : {}),
          });
        } else {
          items.push({
            kind: "tool",
            id,
            ts: ev.ts,
            tool_name: ev.tool_name,
            ...(callId ? { tool_call_id: callId } : {}),
            args: ev.args,
            status: "running",
            output: null,
            ...(earlyDecision ? { decision: earlyDecision } : {}),
          });
        }
        break;
      }
      case "ToolCallFinished": {
        pendingTurnUsage = {
          input_tokens: ev.input_tokens,
          output_tokens: ev.output_tokens,
          cache_read_tokens: ev.cache_read_tokens,
          cache_write_tokens: ev.cache_write_tokens ?? 0,
        };
        const output = ev.full_output ?? ev.output_preview;
        const callId = ev.tool_call_id?.trim() || undefined;
        // F236: match by tool_call_id first; fall back to tool_name only when an old event has no id.
        let open: ToolOrDelegationItem | undefined;
        if (callId) {
          open = items.find(
            (item): item is ToolOrDelegationItem =>
              (item.kind === "tool" || item.kind === "delegation") &&
              item.status === "running" &&
              item.tool_call_id === callId,
          );
        }
        if (!open) {
          open = items.find((item): item is ToolOrDelegationItem =>
            item.kind === "delegation"
              ? item.status === "running" && ev.tool_name === "delegate_task"
              : item.kind === "tool" &&
                item.status === "running" &&
                item.tool_name === ev.tool_name,
          );
        }
        if (!open) break;
        const bashExitCode =
          open.kind === "tool" && open.tool_name === "run_bash" ? parseBashExitCode(output) : null;
        if (open.kind === "tool" && bashExitCode !== null) {
          open.exitCode = bashExitCode;
        }
        // F235 & F242: trust the step's PermissionDecision when present (an allowed step
        // whose output happens to begin with "Permission denied" is neither refused nor
        // failed); fall back to output text only for old chats with no decision.
        let status: ToolStatus;
        if (open.decision) {
          if (isRefusedOutcome(open.decision.outcome)) {
            status = "refused";
          } else if (bashExitCode !== null && bashExitCode !== 0) {
            status = "error";
          } else if (isToolRuntimeError(output)) {
            status = "error";
          } else {
            status = "ok";
          }
        } else if (isToolRefusalOutput(output)) {
          status = "refused";
        } else if (bashExitCode !== null && bashExitCode !== 0) {
          status = "error";
        } else if (isToolRuntimeError(output)) {
          status = "error";
        } else {
          status = "ok";
        }
        open.status = status;
        const startMs = startedAtByItemId.get(open.id);
        const endMs = parseTsMs(ev.ts);
        if (startMs !== undefined && endMs !== null && endMs >= startMs) {
          // F240: exclude user approval wait time from a step's duration.
          const effectiveCallId = callId ?? open.tool_call_id;
          const waitMs = effectiveCallId ? approvalWaitMsByCallId.get(effectiveCallId) : undefined;
          const decisionTs = effectiveCallId
            ? userDecisionTsByCallId.get(effectiveCallId)
            : undefined;
          if (waitMs !== undefined) {
            open.durationMs = Math.max(0, endMs - startMs - waitMs);
          } else if (decisionTs !== undefined && decisionTs >= startMs && decisionTs <= endMs) {
            open.durationMs = Math.max(0, endMs - decisionTs);
          } else {
            open.durationMs = endMs - startMs;
          }
        }
        if (open.kind === "delegation") open.summary = output;
        else open.output = output;
        break;
      }
      case "AssistantNote":
        items.push({
          kind: "assistant_note",
          id,
          ts: ev.ts,
          text: ev.text,
          ...(ev.request_index !== undefined ? { request_index: ev.request_index } : {}),
          ...(ev.partial !== undefined ? { partial: ev.partial } : {}),
        });
        break;
      case "HelperProgress":
        items.push({
          kind: "helper_progress",
          id,
          ts: ev.ts,
          helper_name: ev.helper_name,
          tool_name: ev.tool_name ?? "",
          summary: ev.summary,
          status: ev.status,
          step: ev.step,
        });
        break;
      case "ContextCompacted":
        items.push({
          kind: "compaction",
          id,
          ts: ev.ts,
          before_messages: ev.before_messages,
          after_messages: ev.after_messages,
          tokens_before: ev.tokens_before,
          tokens_after: ev.tokens_after,
          ...(ev.stages && ev.stages.length > 0 ? { stages: ev.stages } : {}),
          ...(ev.decision_source ? { decision_source: ev.decision_source } : {}),
          ...(ev.agent_name ? { agent_name: ev.agent_name } : {}),
          ...(ev.note ? { note: ev.note } : {}),
        });
        break;
      case "AssistantReply": {
        const duration_ms = resolveDurationMs(ev.duration_ms, turnStartMs, ev.ts);
        // AssistantReply carries the turn's final cumulative totals.
        items.push({
          kind: "assistant",
          id,
          ts: ev.ts,
          text: ev.text,
          model_spec: ev.model_spec ?? model,
          steps: ev.requests,
          input_tokens: ev.input_tokens,
          output_tokens: ev.output_tokens,
          ...(ev.cache_read_tokens > 0 ? { cache_read_tokens: ev.cache_read_tokens } : {}),
          ...(ev.cache_write_tokens && ev.cache_write_tokens > 0
            ? { cache_write_tokens: ev.cache_write_tokens }
            : {}),
          ...(duration_ms !== undefined ? { duration_ms } : {}),
          ...(ev.verify_status ? { verify_status: ev.verify_status } : {}),
        });
        turnStartMs = null;
        pendingTurnUsage = null;
        break;
      }
      case "RunError": {
        stopRunning();
        const duration_ms = resolveDurationMs(ev.duration_ms, turnStartMs, ev.ts);
        const usePending =
          pendingTurnUsage !== null &&
          ev.input_tokens === 0 &&
          ev.output_tokens === 0 &&
          ev.cache_read_tokens === 0 &&
          (ev.cache_write_tokens ?? 0) === 0;
        const errIn = usePending ? pendingTurnUsage!.input_tokens : ev.input_tokens;
        const errOut = usePending ? pendingTurnUsage!.output_tokens : ev.output_tokens;
        const errCacheRead = usePending
          ? pendingTurnUsage!.cache_read_tokens
          : ev.cache_read_tokens;
        const errCacheWrite = usePending
          ? pendingTurnUsage!.cache_write_tokens
          : (ev.cache_write_tokens ?? 0);
        items.push({
          kind: "error",
          id,
          ts: ev.ts,
          failure: classifyFailure(ev.message, ev.kind),
          message: ev.message,
          model_spec: model,
          ...(errIn > 0 ? { input_tokens: errIn } : {}),
          ...(errOut > 0 ? { output_tokens: errOut } : {}),
          ...(errCacheRead > 0 ? { cache_read_tokens: errCacheRead } : {}),
          ...(errCacheWrite > 0 ? { cache_write_tokens: errCacheWrite } : {}),
          ...(duration_ms !== undefined ? { duration_ms } : {}),
          ...(ev.verify_status ? { verify_status: ev.verify_status } : {}),
        });
        turnStartMs = null;
        pendingTurnUsage = null;
        break;
      }
      case "RulePinned":
        if (ev.rules.length > 0) {
          items.push({
            kind: "pin",
            id,
            ts: ev.ts,
            rules: ev.rules,
            ...(ev.dropped && ev.dropped.length > 0 ? { dropped: ev.dropped } : {}),
          });
        }
        break;
      case "AssistantThinking":
        if (ev.text && ev.text.trim()) {
          items.push({
            kind: "thinking",
            id: ev.id !== undefined ? `think-${ev.id}` : `think-${id}`,
            ts: ev.ts,
            text: ev.text,
            durationMs: Math.max(0, ev.duration_ms ?? 0),
            ...(ev.request_index !== undefined ? { request_index: ev.request_index } : {}),
            ...(ev.partial ? { partial: true } : {}),
          });
        }
        break;
      case "PermissionDecision": {
        const decisionInfo: StepPermissionInfo = {
          outcome: ev.outcome,
          source: ev.source,
          reason: ev.reason,
          decided_by: ev.decided_by,
          ...(ev.risk_class ? { risk_class: String(ev.risk_class) } : {}),
          ...(ev.agent_name ? { agent_name: ev.agent_name } : {}),
        };
        const callId = ev.tool_call_id?.trim() || undefined;
        const decisionMs = parseTsMs(ev.ts);
        if (callId && decisionMs !== null) {
          const reqStartMs = approvalStartByCallId.get(callId);
          if (reqStartMs !== undefined) {
            approvalWaitMsByCallId.set(callId, Math.max(0, decisionMs - reqStartMs));
            approvalStartByCallId.delete(callId);
          } else if (
            ev.decided_by !== "policy" &&
            (ev.outcome === "approved_once" || ev.outcome === "approved_session")
          ) {
            userDecisionTsByCallId.set(callId, decisionMs);
          }
        }
        let matched: ToolOrDelegationItem | undefined;
        if (callId) {
          matched = [...items]
            .reverse()
            .find(
              (item): item is ToolOrDelegationItem =>
                (item.kind === "tool" || item.kind === "delegation") &&
                item.tool_call_id === callId,
            );
        }
        if (!matched && !callId) {
          matched = [...items]
            .reverse()
            .find(
              (item): item is ToolOrDelegationItem =>
                ((item.kind === "delegation" && ev.tool_name === "delegate_task") ||
                  (item.kind === "tool" && item.tool_name === ev.tool_name)) &&
                !item.decision &&
                item.status === "running",
            );
        }
        if (matched) {
          matched.decision = decisionInfo;
          if (isRefusedOutcome(ev.outcome) && matched.status !== "running") {
            matched.status = "refused";
          }
        } else if (callId) {
          pendingDecisionByCallId.set(callId, decisionInfo);
        }
        items.push({
          kind: "decision",
          id,
          ts: ev.ts,
          tool_name: ev.tool_name,
          ...(callId ? { tool_call_id: callId } : {}),
          ...(ev.risk_class ? { risk_class: String(ev.risk_class) } : {}),
          outcome: ev.outcome,
          source: ev.source,
          reason: ev.reason,
          decided_by: ev.decided_by,
          ...(ev.agent_name ? { agent_name: ev.agent_name } : {}),
        });
        break;
      }
      case "RepeatedCall":
        items.push({
          kind: "repeated_call",
          id,
          ts: ev.ts,
          tool_name: ev.tool_name,
          args_preview: ev.args_preview,
          count: ev.count,
          action: ev.action,
          ...(ev.agent_name ? { agent_name: ev.agent_name } : {}),
        });
        break;
      case "VerifyStarted":
        items.push({
          kind: "verify",
          id,
          ts: ev.ts,
          command: ev.command,
          attempt: ev.attempt,
          status: "running",
          output_preview: "",
        });
        break;
      case "VerifyFinished": {
        const openVerify = [...items]
          .reverse()
          .find(
            (item): item is Extract<TimelineItem, { kind: "verify" }> =>
              item.kind === "verify" && item.status === "running",
          );
        if (openVerify) {
          openVerify.status = ev.status;
          openVerify.exit_code = ev.exit_code ?? null;
          openVerify.duration_ms = ev.duration_ms;
          openVerify.output_preview = ev.output_preview;
          if (ev.command) openVerify.command = ev.command;
          if (ev.attempt) openVerify.attempt = ev.attempt;
        } else {
          items.push({
            kind: "verify",
            id,
            ts: ev.ts,
            command: ev.command,
            attempt: ev.attempt,
            status: ev.status,
            exit_code: ev.exit_code ?? null,
            duration_ms: ev.duration_ms,
            output_preview: ev.output_preview,
          });
        }
        break;
      }
      case "TodoUpdated":
        items.push({
          kind: "todo",
          id,
          ts: ev.ts,
          items: ev.items,
          source: ev.source,
          step: ev.step,
        });
        break;
      case "ChecksNote":
        items.push({
          kind: "checks_note",
          id,
          ts: ev.ts,
          note: ev.note,
          severity: ev.severity,
        });
        break;
      case "BudgetWarning":
        items.push({
          kind: "budget_warning",
          id,
          ts: ev.ts,
          message: ev.message,
          scope: ev.scope,
          dimension: ev.dimension,
          percent: ev.percent,
        });
        break;
      case "CacheBreak":
        items.push({
          kind: "cache_break",
          id,
          ts: ev.ts,
          reason: ev.reason,
          detail: ev.detail,
          ...(ev.model_spec ? { model_spec: ev.model_spec } : {}),
          prev_cache_read_tokens: ev.prev_cache_read_tokens,
          cache_read_tokens: ev.cache_read_tokens,
        });
        break;
      case "ModelRequestStats":
        break;
      case "MelNote":
        items.push({
          kind: "mel_note",
          id,
          ts: ev.ts,
          message: ev.message,
        });
        break;
      case "WorkspaceAttached":
        items.push({
          kind: "workspace_attached",
          id,
          ts: ev.ts,
          workspace_root: ev.workspace_root,
          ...(ev.use_worktree !== undefined ? { use_worktree: ev.use_worktree } : {}),
          ...(ev.worktree_branch ? { worktree_branch: ev.worktree_branch } : {}),
          note: ev.note,
        });
        break;
      case "ModelSwitched":
        model = ev.model_spec;
        items.push({ kind: "model_switch", id, ts: ev.ts, model_spec: ev.model_spec });
        break;
      case "ModelSwitchFailed":
        items.push({
          kind: "mel_note",
          id,
          ts: ev.ts,
          message: ev.error,
        });
        break;
      case "SteerQueued":
        items.push({
          kind: "steer_queued",
          id,
          ts: ev.ts,
          steer_id: ev.steer_id,
          text: ev.text,
        });
        break;
      case "SteerDelivered":
        items.push({
          kind: "steer_delivered",
          id,
          ts: ev.ts,
          steer_id: ev.steer_id,
          text: ev.text,
        });
        break;
      case "TurnStopped":
        stopRunning();
        pendingTurnUsage = null;
        items.push({
          kind: "stopped",
          id,
          ts: ev.ts,
          ...(ev.reason ? { reason: ev.reason } : {}),
          ...(ev.dropped_queue && ev.dropped_queue.length > 0
            ? { dropped_queue: ev.dropped_queue }
            : {}),
        });
        break;
      case "QuestionAnswered":
        items.push({
          kind: "question_answered",
          id,
          ts: ev.ts,
          question_kind: ev.kind,
          answer: ev.answer || ev.selected_option || "",
          plan_decision: ev.plan_decision ?? null,
          ...(ev.cancelled !== undefined ? { cancelled: ev.cancelled } : {}),
        });
        break;
      case "QuestionExpired":
        items.push({
          kind: "question_expired",
          id,
          ts: ev.ts,
          question_kind: ev.kind ?? "question",
        });
        break;
      case "PlanModeChanged":
        items.push({
          kind: "plan_mode_changed",
          id,
          ts: ev.ts,
          active: ev.active,
          ...(ev.source ? { source: ev.source } : {}),
          permission_mode: ev.permission_mode,
        });
        break;
      case "ApprovalRequired": {
        const reqMs = parseTsMs(ev.ts);
        if (ev.call_id && reqMs !== null) {
          approvalStartByCallId.set(ev.call_id, reqMs);
        }
        break;
      }
      case "ApprovalResolved": {
        const resMs = parseTsMs(ev.ts);
        const reqStartMs = ev.call_id ? approvalStartByCallId.get(ev.call_id) : undefined;
        if (ev.call_id && reqStartMs !== undefined && resMs !== null) {
          approvalWaitMsByCallId.set(ev.call_id, Math.max(0, resMs - reqStartMs));
          approvalStartByCallId.delete(ev.call_id);
        }
        break;
      }
      case "QuestionAsked":
      case "SleepStarted":
      case "SleepFinished":
      case "QueueUpdated":
      case "AssistantTextDelta":
      case "TurnStage":
      case "LiveTextReset":
        break;
    }
  });
  return items;
}

/** Start timestamp, intermediate usage, and active sleep (if any) for the running turn. */
export function activeTurnMetrics(events: readonly TimelineEntry[]): {
  startedAtMs: number | null;
  steps: number;
  inputTokens: number;
  outputTokens: number;
  activeSleepSeconds: number | null;
  activeSleepReason: string;
} {
  let startIdx = -1;
  for (let i = events.length - 1; i >= 0; i--) {
    const ev = events[i];
    if (!ev) continue;
    if (
      ev.event_type === "AssistantReply" ||
      ev.event_type === "RunError" ||
      ev.event_type === "TurnStopped"
    ) {
      break;
    }
    if (ev.event_type === "TurnStarted") {
      startIdx = i;
      break;
    }
  }
  if (startIdx === -1) {
    return {
      startedAtMs: null,
      steps: 0,
      inputTokens: 0,
      outputTokens: 0,
      activeSleepSeconds: null,
      activeSleepReason: "",
    };
  }
  const startEv = events[startIdx];
  const startedAtMs = startEv ? parseTsMs(startEv.ts) : null;
  let steps = 0;
  let inputTokens = 0;
  let outputTokens = 0;
  let activeSleepSeconds: number | null = null;
  let activeSleepReason = "";
  for (let i = startIdx + 1; i < events.length; i++) {
    const ev = events[i];
    if (!ev) continue;
    if (ev.event_type === "ToolCallFinished") {
      steps = ev.requests;
      inputTokens = ev.input_tokens;
      outputTokens = ev.output_tokens;
    } else if (ev.event_type === "SleepStarted") {
      activeSleepSeconds = ev.seconds;
      activeSleepReason = ev.reason ?? "";
    } else if (ev.event_type === "SleepFinished") {
      activeSleepSeconds = null;
      activeSleepReason = "";
    }
  }
  return {
    startedAtMs,
    steps,
    inputTokens,
    outputTokens,
    activeSleepSeconds,
    activeSleepReason,
  };
}

/** All unanswered approval requests for the active turn, oldest first (matched by call_id). */
export function pendingApprovals(
  events: readonly TimelineEntry[],
  status?: "idle" | "running" | "awaiting_approval" | "awaiting_input" | "error",
): Extract<HarnessEvent, { event_type: "ApprovalRequired" }>[] {
  if (status === "idle") return [];
  let turnStartIdx = 0;
  for (let i = events.length - 1; i >= 0; i--) {
    const ev = events[i];
    if (!ev) continue;
    if (
      ev.event_type === "RunError" ||
      ev.event_type === "TurnStopped" ||
      ev.event_type === "AssistantReply"
    ) {
      turnStartIdx = i + 1;
      break;
    }
  }
  const resolved = new Set<string>();
  for (let i = turnStartIdx; i < events.length; i++) {
    const ev = events[i];
    if (ev && ev.event_type === "ApprovalResolved") {
      resolved.add(ev.call_id);
    }
  }
  const pending: Extract<HarnessEvent, { event_type: "ApprovalRequired" }>[] = [];
  const seen = new Set<string>();
  for (let i = turnStartIdx; i < events.length; i++) {
    const ev = events[i];
    if (!ev || ev.event_type !== "ApprovalRequired") continue;
    if (resolved.has(ev.call_id) || seen.has(ev.call_id)) continue;
    seen.add(ev.call_id);
    pending.push(ev);
  }
  return pending;
}

/** The oldest unanswered approval request the session is waiting on, or null. */
export function pendingApproval(
  events: readonly TimelineEntry[],
  status?: "idle" | "running" | "awaiting_approval" | "awaiting_input" | "error",
): Extract<HarnessEvent, { event_type: "ApprovalRequired" }> | null {
  return pendingApprovals(events, status)[0] ?? null;
}

/** The question or plan-approval request the session is waiting on, or null. */
export function pendingQuestion(
  events: readonly TimelineEntry[],
  status?: "idle" | "running" | "awaiting_approval" | "awaiting_input" | "error",
): Extract<HarnessEvent, { event_type: "QuestionAsked" }> | null {
  if (status === "idle") return null;
  const closed = new Set<string>();
  for (let i = events.length - 1; i >= 0; i--) {
    const ev = events[i];
    if (!ev) continue;
    if (ev.event_type === "QuestionAnswered" || ev.event_type === "QuestionExpired") {
      closed.add(ev.request_id);
      continue;
    }
    if (ev.event_type === "QuestionAsked") {
      return closed.has(ev.request_id) ? null : ev;
    }
    if (
      ev.event_type === "RunError" ||
      ev.event_type === "TurnStopped" ||
      ev.event_type === "AssistantReply"
    ) {
      return null;
    }
  }
  return null;
}

/**
 * Rebuild waiting (undelivered) steers for the active turn from the event log,
 * merged with any server-reported ``sessionPendingSteers``.
 */
export function pendingSteersFromEvents(
  events: readonly TimelineEntry[],
  status?: "idle" | "running" | "awaiting_approval" | "awaiting_input" | "error",
  sessionPendingSteers?: readonly PendingSteer[],
): PendingSteer[] {
  if (status === "idle" || status === "error") return [];

  let turnStartIdx = 0;
  for (let i = events.length - 1; i >= 0; i--) {
    const ev = events[i];
    if (!ev) continue;
    if (
      ev.event_type === "AssistantReply" ||
      ev.event_type === "RunError" ||
      ev.event_type === "TurnStopped"
    ) {
      turnStartIdx = i + 1;
      break;
    }
  }

  const delivered = new Set<string>();
  const queued: PendingSteer[] = [];
  for (let i = turnStartIdx; i < events.length; i++) {
    const ev = events[i];
    if (!ev) continue;
    if (ev.event_type === "SteerDelivered") {
      delivered.add(ev.steer_id);
    } else if (ev.event_type === "SteerQueued") {
      if (!queued.some((q) => q.steer_id === ev.steer_id)) {
        queued.push({ steer_id: ev.steer_id, text: ev.text });
      }
    }
  }
  const fromEvents = queued.filter((q) => !delivered.has(q.steer_id));
  if (!sessionPendingSteers || sessionPendingSteers.length === 0) {
    return fromEvents;
  }
  const merged = [...fromEvents];
  for (const s of sessionPendingSteers) {
    if (!delivered.has(s.steer_id) && !merged.some((m) => m.steer_id === s.steer_id)) {
      merged.push(s);
    }
  }
  return merged;
}

/** Prepend returned messages in order before any existing half-typed draft text. */
export function prependReturnedMessages(returned: readonly string[], currentDraft: string): string {
  const clean = returned.map((m) => m.trim()).filter(Boolean);
  if (clean.length === 0) return currentDraft;
  const block = clean.join("\n");
  return currentDraft.trim() ? `${block}\n${currentDraft}` : block;
}
