import type { WindowBounds } from "./state";

export interface DisplayWorkArea {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface ResolvedWindowBounds {
  x?: number;
  y?: number;
  width: number;
  height: number;
}

export const DEFAULT_WINDOW_WIDTH = 1280;
export const DEFAULT_WINDOW_HEIGHT = 860;
export const MIN_WINDOW_WIDTH = 800;
export const MIN_WINDOW_HEIGHT = 600;

function intersectionArea(a: WindowBounds, b: DisplayWorkArea): number {
  const xOverlap = Math.max(0, Math.min(a.x + a.width, b.x + b.width) - Math.max(a.x, b.x));
  const yOverlap = Math.max(0, Math.min(a.y + a.height, b.y + b.height) - Math.max(a.y, b.y));
  return xOverlap * yOverlap;
}

function clampToWorkArea(bounds: WindowBounds, area: DisplayWorkArea): WindowBounds {
  const width = Math.max(Math.min(MIN_WINDOW_WIDTH, area.width), Math.min(bounds.width, area.width));
  const height = Math.max(
    Math.min(MIN_WINDOW_HEIGHT, area.height),
    Math.min(bounds.height, area.height),
  );
  const maxX = area.x + Math.max(0, area.width - width);
  const maxY = area.y + Math.max(0, area.height - height);
  const x = Math.min(Math.max(bounds.x, area.x), maxX);
  const y = Math.min(Math.max(bounds.y, area.y), maxY);
  return {
    x: Math.round(x),
    y: Math.round(y),
    width: Math.round(width),
    height: Math.round(height),
  };
}

/**
 * Resolve restored window bounds against the currently connected displays (M46 Phase 7).
 *
 * - If saved bounds overlap a connected display, clamp them so the window is fully visible
 *   within that display's work area.
 * - If the saved screen was disconnected (no overlap with any connected display) or saved
 *   bounds are missing, fall back cleanly to default size centered on the primary display.
 */
export function resolveRestoredWindowBounds(
  saved: WindowBounds | null | undefined,
  displays: readonly DisplayWorkArea[],
): ResolvedWindowBounds {
  const primary = displays[0] ?? null;

  if (!saved) {
    if (!primary) {
      return { width: DEFAULT_WINDOW_WIDTH, height: DEFAULT_WINDOW_HEIGHT };
    }
    const width = Math.min(DEFAULT_WINDOW_WIDTH, primary.width);
    const height = Math.min(DEFAULT_WINDOW_HEIGHT, primary.height);
    return {
      x: Math.round(primary.x + (primary.width - width) / 2),
      y: Math.round(primary.y + (primary.height - height) / 2),
      width: Math.round(width),
      height: Math.round(height),
    };
  }

  if (displays.length === 0) {
    return {
      x: saved.x,
      y: saved.y,
      width: Math.max(MIN_WINDOW_WIDTH, saved.width),
      height: Math.max(MIN_WINDOW_HEIGHT, saved.height),
    };
  }

  // Pick the display with the largest visible overlap with the saved window rect.
  let bestDisplay: DisplayWorkArea | null = null;
  let bestOverlap = 0;
  for (const area of displays) {
    const overlap = intersectionArea(saved, area);
    if (overlap > bestOverlap) {
      bestOverlap = overlap;
      bestDisplay = area;
    }
  }

  if (!bestDisplay || bestOverlap <= 0) {
    // Disconnected screen — open normally, fully visible on the primary display.
    const width = Math.min(DEFAULT_WINDOW_WIDTH, primary!.width);
    const height = Math.min(DEFAULT_WINDOW_HEIGHT, primary!.height);
    return {
      x: Math.round(primary!.x + (primary!.width - width) / 2),
      y: Math.round(primary!.y + (primary!.height - height) / 2),
      width: Math.round(width),
      height: Math.round(height),
    };
  }

  return clampToWorkArea(saved, bestDisplay);
}
