import type { SessionInfo } from "@/api/client";
import type { TimelineEntry } from "./timeline";

/** How one event changes a session's status and running totals. */
export function applyEvent(info: SessionInfo, ev: TimelineEntry): SessionInfo {
  switch (ev.event_type) {
    case "TurnStarted":
      return { ...info, status: "running", turns: info.turns + 1 };
    case "ApprovalRequired":
      return { ...info, status: "awaiting_approval" };
    case "ApprovalResolved":
      return { ...info, status: "running" };
    case "QuestionAsked":
      return { ...info, status: "awaiting_input" };
    case "QuestionAnswered":
      return { ...info, status: "running" };
    case "QuestionExpired":
      return { ...info, status: "idle" };
    case "PlanModeChanged":
      return {
        ...info,
        plan_mode: ev.active,
        permission_mode: ev.permission_mode ?? info.permission_mode,
      };
    case "TurnStopped":
      return {
        ...info,
        status: ev.reason === "steered" || ev.reason === "interrupted" ? "running" : "idle",
        pending_steers: [],
      };
    case "SteerQueued": {
      const existing = info.pending_steers ?? [];
      if (existing.some((s) => s.steer_id === ev.steer_id)) return info;
      return {
        ...info,
        pending_steers: [...existing, { steer_id: ev.steer_id, text: ev.text }],
      };
    }
    case "SteerDelivered":
      return {
        ...info,
        pending_steers: (info.pending_steers ?? []).filter((s) => s.steer_id !== ev.steer_id),
      };
    case "QueueUpdated":
      return { ...info, queued_prompts: ev.queued };
    case "ModelSwitched":
      return { ...info, model_spec: ev.model_spec };
    case "TodoUpdated":
      return { ...info, todos: ev.items };
    case "ContextCompacted":
      return {
        ...info,
        context_tokens: ev.tokens_after,
        compactions: (info.compactions ?? 0) + 1,
      };
    case "BudgetWarning":
      return ev.budget !== undefined ? { ...info, budget: ev.budget } : info;
    case "ToolCallFinished":
      // ToolCallFinished carries intermediate running totals; wait for the turn's final event.
      return info;
    case "AssistantReply":
    case "RunError":
      return {
        ...info,
        status:
          ev.event_type === "AssistantReply"
            ? (info.queued_prompts?.length ?? 0) > 0
              ? "running"
              : "idle"
            : "error",
        pending_steers: [],
        input_tokens: info.input_tokens + ev.input_tokens,
        output_tokens: info.output_tokens + ev.output_tokens,
        cache_read_tokens: info.cache_read_tokens + ev.cache_read_tokens,
        requests: info.requests + ev.requests,
        context_tokens:
          ev.context_tokens !== undefined ? ev.context_tokens : (info.context_tokens ?? 0),
        context_window:
          ev.context_window !== undefined ? ev.context_window : (info.context_window ?? 0),
        ...(ev.budget !== undefined ? { budget: ev.budget } : {}),
      };
    default:
      return info;
  }
}
