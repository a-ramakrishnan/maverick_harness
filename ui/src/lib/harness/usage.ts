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
  // Each ToolCallFinished and AssistantReply/RunError carries the turn's running
  // total so far, so count only one final total per turn.
  let pendingTurn: {
    input_tokens: number;
    output_tokens: number;
    cache_read_tokens: number;
    requests: number;
  } | null = null;

  const commitTurn = (t: {
    input_tokens: number;
    output_tokens: number;
    cache_read_tokens: number;
    requests: number;
  }) => {
    usage.input_tokens += t.input_tokens;
    usage.output_tokens += t.output_tokens;
    usage.cache_read_tokens += t.cache_read_tokens;
    usage.requests += t.requests;
    pendingTurn = null;
  };

  for (const ev of events) {
    if (ev.event_type === "TurnStarted") {
      if (pendingTurn) commitTurn(pendingTurn);
    } else if (ev.event_type === "ToolCallStarted") {
      counts.set(ev.tool_name, (counts.get(ev.tool_name) ?? 0) + 1);
    } else if (ev.event_type === "ToolCallFinished") {
      pendingTurn = {
        input_tokens: ev.input_tokens,
        output_tokens: ev.output_tokens,
        cache_read_tokens: ev.cache_read_tokens,
        requests: ev.requests,
      };
    } else if (ev.event_type === "AssistantReply" || ev.event_type === "RunError") {
      commitTurn(ev);
    } else if (ev.event_type === "TurnStopped") {
      if (pendingTurn) commitTurn(pendingTurn);
    }
  }
  if (pendingTurn) commitTurn(pendingTurn);

  usage.tool_calls = [...counts]
    .map(([tool_name, count]) => ({ tool_name, count }))
    .sort((a, b) => b.count - a.count);
  return usage;
}
