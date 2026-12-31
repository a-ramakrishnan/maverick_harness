/**
 * Bounded tail buffering and carriage-return progress-bar rendering for live command output
 * (M50 PR 1B Phase 3).
 */

export const MAX_UI_LIVE_OUTPUT_CHARS = 16_384;

function trimTail(text: string, maxChars: number = MAX_UI_LIVE_OUTPUT_CHARS): string {
  if (text.length <= maxChars) return text;
  let trimmed = text.slice(-maxChars);
  const nl = trimmed.indexOf("\n");
  if (nl >= 0 && nl < Math.floor(maxChars / 4)) {
    trimmed = trimmed.slice(nl + 1);
  }
  return trimmed;
}

/** Append a live command output chunk (or replace on snapshot) while keeping memory bounded. */
export function appendLiveOutputRaw(
  existing: string | undefined,
  chunk: string,
  snapshot = false,
): string {
  const combined = snapshot ? chunk : `${existing ?? ""}${chunk}`;
  return trimTail(combined);
}

/**
 * Render raw command output for the live step box so progress bars written with `\r`
 * update a single line in place instead of printing many lines.
 *
 * - Normalizes `\r\n` to `\n`.
 * - For each line containing lone `\r`, keeps the last non-empty segment so a trailing `\r`
 *   (e.g. `"10%\r"` before `"50%"` arrives) never flashes blank.
 */
export function renderLiveCommandOutput(raw: string): string {
  if (!raw) return "";
  const normalized = raw.replace(/\r\n/g, "\n");
  if (!normalized.includes("\r")) return normalized;
  const lines = normalized.split("\n");
  const rendered = lines.map((line) => {
    if (!line.includes("\r")) return line;
    const segments = line.split("\r");
    for (let i = segments.length - 1; i >= 0; i -= 1) {
      const seg = segments[i];
      if (seg && seg.length > 0) return seg;
    }
    return "";
  });
  return rendered.join("\n");
}
