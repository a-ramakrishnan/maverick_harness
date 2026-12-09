import type { TimelineEntry } from "./timeline";

export interface Usage {
  input_tokens: number;
  output_tokens: number;
  cache_read_tokens: number;
  requests: number;
  tool_calls: { tool_name: string; count: number }[];
}

/** Share of input tokens served from the prompt cache, as a whole percent. */
export function cachedPct(inputTokens: number, cacheReadTokens: number): number {
  if (inputTokens <= 0) return 0;
  return Math.min(100, Math.round((cacheReadTokens / inputTokens) * 100));
}

export function sumUsage(events: readonly TimelineEntry[]): Usage {
  const usage: Usage = {
    input_tokens: 0,
    output_tokens: 0,
    cache_read_tokens: 0,
    requests: 0,
    tool_calls: [],
  };
  const counts = new Map<string, number>();
  for (const ev of events) {
    if (ev.event_type === "ToolCallStarted") {
      counts.set(ev.tool_name, (counts.get(ev.tool_name) ?? 0) + 1);
    } else if (
      ev.event_type === "ToolCallFinished" ||
      ev.event_type === "AssistantReply" ||
      ev.event_type === "RunError"
    ) {
      usage.input_tokens += ev.input_tokens;
      usage.output_tokens += ev.output_tokens;
      usage.cache_read_tokens += ev.cache_read_tokens;
      usage.requests += ev.requests;
    }
  }
  usage.tool_calls = [...counts]
    .map(([tool_name, count]) => ({ tool_name, count }))
    .sort((a, b) => b.count - a.count);
  return usage;
}
