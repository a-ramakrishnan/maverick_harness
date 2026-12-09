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
    case "TurnStopped":
      return { ...info, status: "idle" };
    case "ModelSwitched":
      return { ...info, model_spec: ev.model_spec };
    case "ToolCallFinished":
    case "AssistantReply":
    case "RunError":
      return {
        ...info,
        status:
          ev.event_type === "AssistantReply"
            ? "idle"
            : ev.event_type === "RunError"
              ? "error"
              : info.status,
        input_tokens: info.input_tokens + ev.input_tokens,
        output_tokens: info.output_tokens + ev.output_tokens,
        cache_read_tokens: info.cache_read_tokens + ev.cache_read_tokens,
        requests: info.requests + ev.requests,
      };
    default:
      return info;
  }
}
