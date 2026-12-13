import type { ApprovalDecision, FailureKind, HarnessEvent } from "@/api/client";
import { argString } from "./format";
import { classifyFailure } from "./trace";

/** Events the UI records itself, next to the ones the engine streams. */
export type LocalEvent =
  | { event_type: "ModelSwitched"; ts: string; model_spec: string }
  | { event_type: "ApprovalResolved"; ts: string; call_id: string; decision: ApprovalDecision }
  | {
      event_type: "TurnStopped";
      ts: string;
      reason?: "cancelled" | "steered" | "server_restarted";
      dropped_queue?: string[];
    };

export type TimelineEntry = HarnessEvent | LocalEvent;

export type ToolStatus = "running" | "ok" | "error" | "stopped";

export type TimelineItem =
  | { kind: "user"; id: string; ts: string; prompt: string; agent_name: string }
  | {
      kind: "tool";
      id: string;
      ts: string;
      tool_name: string;
      args: string;
      status: ToolStatus;
      output: string | null;
    }
  | {
      kind: "delegation";
      id: string;
      ts: string;
      agent: string;
      task: string;
      status: ToolStatus;
      summary: string | null;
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
    }
  | { kind: "error"; id: string; ts: string; failure: FailureKind; message: string }
  | { kind: "model_switch"; id: string; ts: string; model_spec: string }
  | { kind: "pin"; id: string; ts: string; rules: string[]; dropped?: string[] }
  | {
      kind: "stopped";
      id: string;
      ts: string;
      reason?: "cancelled" | "steered" | "server_restarted";
      dropped_queue?: string[];
    };

export function isToolError(output: string): boolean {
  return /^\s*(error|\[denied\]|traceback)/i.test(output);
}

/** Folds the raw event stream into the cards the chat timeline shows. */
export function buildTimeline(events: readonly TimelineEntry[]): TimelineItem[] {
  const items: TimelineItem[] = [];
  let model: string | null = null;
  // Usage since the turn began, shown under the assistant's reply.
  let turn = { steps: 0, input: 0, output: 0 };

  const stopRunning = () => {
    for (const item of items) {
      if ((item.kind === "tool" || item.kind === "delegation") && item.status === "running") {
        item.status = "stopped";
      }
    }
  };

  events.forEach((ev, i) => {
    const id = String(i);
    switch (ev.event_type) {
      case "TurnStarted":
        if (ev.model_spec) model = ev.model_spec;
        turn = { steps: 0, input: 0, output: 0 };
        items.push({ kind: "user", id, ts: ev.ts, prompt: ev.prompt, agent_name: ev.agent_name });
        break;
      case "ToolCallStarted":
        if (ev.tool_name === "delegate_task") {
          items.push({
            kind: "delegation",
            id,
            ts: ev.ts,
            agent: argString(ev.args, "agent") ?? argString(ev.args, "agent_name") ?? "subagent",
            task: argString(ev.args, "task") ?? ev.args,
            status: "running",
            summary: null,
          });
        } else {
          items.push({
            kind: "tool",
            id,
            ts: ev.ts,
            tool_name: ev.tool_name,
            args: ev.args,
            status: "running",
            output: null,
          });
        }
        break;
      case "ToolCallFinished": {
        const output = ev.full_output ?? ev.output_preview;
        turn.steps += ev.requests;
        turn.input += ev.input_tokens;
        turn.output += ev.output_tokens;
        const status: ToolStatus = isToolError(output) ? "error" : "ok";
        const open = items.find(
          (item): item is Extract<TimelineItem, { kind: "tool" | "delegation" }> =>
            item.kind === "delegation"
              ? item.status === "running" && ev.tool_name === "delegate_task"
              : item.kind === "tool" &&
                item.status === "running" &&
                item.tool_name === ev.tool_name,
        );
        if (!open) break;
        open.status = status;
        if (open.kind === "delegation") open.summary = output;
        else open.output = output;
        break;
      }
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
        });
        break;
      case "AssistantReply":
        items.push({
          kind: "assistant",
          id,
          ts: ev.ts,
          text: ev.text,
          model_spec: model,
          steps: turn.steps + ev.requests,
          input_tokens: turn.input + ev.input_tokens,
          output_tokens: turn.output + ev.output_tokens,
        });
        break;
      case "RunError":
        stopRunning();
        items.push({
          kind: "error",
          id,
          ts: ev.ts,
          failure: classifyFailure(ev.message),
          message: ev.message,
        });
        break;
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
      case "ModelSwitched":
        model = ev.model_spec;
        items.push({ kind: "model_switch", id, ts: ev.ts, model_spec: ev.model_spec });
        break;
      case "TurnStopped":
        stopRunning();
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
      case "QueueUpdated":
      case "ApprovalRequired":
      case "ApprovalResolved":
        break;
    }
  });
  return items;
}

/** The approval the session is waiting on, or null. */
export function pendingApproval(
  events: readonly TimelineEntry[],
  status?: "idle" | "running" | "awaiting_approval" | "error",
): Extract<HarnessEvent, { event_type: "ApprovalRequired" }> | null {
  if (status === "idle") return null;
  for (let i = events.length - 1; i >= 0; i--) {
    const ev = events[i];
    if (!ev) continue;
    if (ev.event_type === "ApprovalRequired") return ev;
    if (
      ev.event_type === "ApprovalResolved" ||
      ev.event_type === "RunError" ||
      ev.event_type === "TurnStopped" ||
      ev.event_type === "AssistantReply"
    ) {
      return null;
    }
  }
  return null;
}
