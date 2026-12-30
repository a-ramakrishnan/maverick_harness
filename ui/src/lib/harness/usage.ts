import type { TimelineEntry } from "./timeline";

export interface Usage {
  input_tokens: number;
  output_tokens: number;
  cache_read_tokens: number;
  cache_write_tokens?: number;
  requests: number;
  tool_calls: { tool_name: string; count: number }[];
}

const CACHE_REPORTING_PREFIXES = ["anthropic:", "openai:", "openrouter:"];

/** Share of input tokens served from the prompt cache, as a whole percent. */
export function cachedPct(inputTokens: number, cacheReadTokens: number): number {
  if (inputTokens <= 0) return 0;
  return Math.min(100, Math.round((cacheReadTokens / inputTokens) * 100));
}

/** Format cache hit percentage, or "n/a" when the provider does not report caching. */
export function formatCacheHitPct(
  inputTokens: number,
  cacheReadTokens: number,
  opts?: { cacheWriteTokens?: number | undefined; modelSpec?: string | null | undefined },
): string {
  if (inputTokens <= 0) return "n/a";
  if (cacheReadTokens > 0) {
    return `${Math.min(100, Math.round((cacheReadTokens / inputTokens) * 100))}%`;
  }
  if ((opts?.cacheWriteTokens ?? 0) > 0) return "0%";
  const spec = (opts?.modelSpec ?? "").trim().toLowerCase();
  if (CACHE_REPORTING_PREFIXES.some((p) => spec.startsWith(p))) return "0%";
  return "n/a";
}

export function sumUsage(events: readonly TimelineEntry[]): Usage {
  const usage: Usage = {
    input_tokens: 0,
    output_tokens: 0,
    cache_read_tokens: 0,
    cache_write_tokens: 0,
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
    cache_write_tokens: number;
    requests: number;
  } | null = null;

  const commitTurn = (t: {
    input_tokens: number;
    output_tokens: number;
    cache_read_tokens: number;
    cache_write_tokens?: number | undefined;
    requests: number;
  }) => {
    usage.input_tokens += t.input_tokens;
    usage.output_tokens += t.output_tokens;
    usage.cache_read_tokens += t.cache_read_tokens;
    usage.cache_write_tokens = (usage.cache_write_tokens ?? 0) + (t.cache_write_tokens ?? 0);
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
        cache_write_tokens: ev.cache_write_tokens ?? 0,
        requests: ev.requests,
      };
    } else if (ev.event_type === "AssistantReply") {
      commitTurn(ev);
    } else if (ev.event_type === "RunError") {
      if (
        pendingTurn &&
        ev.input_tokens === 0 &&
        ev.output_tokens === 0 &&
        ev.cache_read_tokens === 0 &&
        (ev.cache_write_tokens ?? 0) === 0 &&
        ev.requests === 0
      ) {
        commitTurn(pendingTurn);
      } else {
        commitTurn(ev);
      }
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
