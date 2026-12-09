import type { TimelineEntry } from "./timeline";

const PIN_LINE = /^\s*!PIN\s*->\s*(.+?)\s*$/;

/** The rule on a `!PIN -> <rule>` line, or null for an ordinary line. */
export function pinRule(line: string): string | null {
  return PIN_LINE.exec(line)?.[1] ?? null;
}

export function extractPins(prompt: string): string[] {
  return prompt
    .split("\n")
    .map(pinRule)
    .filter((rule): rule is string => rule !== null);
}

/**
 * Every pinned rule in the session, oldest first, without repeats. Compaction never
 * drops a pin: only a reset, which empties the event list, clears them.
 */
export function collectPins(events: readonly TimelineEntry[]): string[] {
  const pins: string[] = [];
  for (const ev of events) {
    if (ev.event_type !== "TurnStarted") continue;
    for (const rule of extractPins(ev.prompt)) if (!pins.includes(rule)) pins.push(rule);
  }
  return pins;
}
