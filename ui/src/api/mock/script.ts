import type { HarnessEvent } from "../client";

/** One beat of a scripted mock turn. */
export type Step =
  | { kind: "tool"; tool_name: string; args: Record<string, unknown>; output: string; ms?: number }
  | { kind: "finish"; tool_name: string; output: string }
  | { kind: "compact" }
  | { kind: "reply"; text: string }
  | { kind: "error"; message: string };

type Finished = Extract<HarnessEvent, { event_type: "ToolCallFinished" }>;

export function usageFor(index: number, output: string) {
  // Emit cumulative per-turn running totals matching HarnessRunner's event semantics.
  const step = Math.max(1, index);
  const input_tokens = step * 5200 + ((step * 437) % 1900);
  return {
    input_tokens,
    cache_read_tokens: Math.round(input_tokens * (0.9 + ((step * 7) % 8) / 100)),
    output_tokens: step * 120 + Math.min(900, Math.round(output.length / 3)),
    requests: step,
  };
}

export const started = (step: Extract<Step, { kind: "tool" }>, ts: string): HarnessEvent => ({
  event_type: "ToolCallStarted",
  ts,
  tool_name: step.tool_name,
  args: JSON.stringify(step.args),
});

export const finished = (
  step: { tool_name: string; output: string },
  index: number,
  ts: string,
): Finished => ({
  event_type: "ToolCallFinished",
  ts,
  tool_name: step.tool_name,
  output_preview: step.output.slice(0, 200),
  full_output: step.output,
  ...usageFor(index, ""),
});

/** Plays a script instantly, with fixed timestamps: used for seeded history and traces. */
export function playScript(
  turn: { prompt: string; agent_name: string; model_spec: string },
  steps: Step[],
  startTs: string,
): HarnessEvent[] {
  let t = Date.parse(startTs);
  const tick = (seconds: number) => {
    t += seconds * 1000;
    return new Date(t).toISOString();
  };
  const events: HarnessEvent[] = [
    { event_type: "TurnStarted", ts: new Date(t).toISOString(), ...turn },
  ];
  let modelStep = 0;
  steps.forEach((step) => {
    if (step.kind === "tool") {
      modelStep += 1;
      events.push(started(step, tick(2)), finished(step, modelStep, tick(3)));
    } else if (step.kind === "finish") {
      modelStep += 1;
      events.push(finished(step, modelStep, tick(3)));
    } else if (step.kind === "compact") {
      events.push({
        event_type: "ContextCompacted",
        ts: tick(1),
        before_messages: 24,
        after_messages: 8,
        tokens_before: 124_000,
        tokens_after: 18_000,
      });
    } else if (step.kind === "reply") {
      modelStep += 1;
      events.push({
        event_type: "AssistantReply",
        ts: tick(4),
        text: step.text,
        ...usageFor(modelStep, step.text),
      });
    } else {
      events.push({
        event_type: "RunError",
        ts: tick(1),
        message: step.message,
        input_tokens: 0,
        output_tokens: 0,
        cache_read_tokens: 0,
        requests: 0,
      });
    }
  });
  return events;
}
