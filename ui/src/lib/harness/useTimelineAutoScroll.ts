import { useCallback, useLayoutEffect, useRef } from "react";

export const NEAR_BOTTOM_THRESHOLD_PX = 80;

export function isNearBottom(
  el: HTMLElement,
  thresholdPx: number = NEAR_BOTTOM_THRESHOLD_PX,
): boolean {
  const distance = el.scrollHeight - el.scrollTop - el.clientHeight;
  return distance <= thresholdPx;
}

export function scrollContainerToBottom(el: HTMLElement): void {
  el.scrollTop = el.scrollHeight;
}

export interface UseTimelineAutoScrollOptions {
  /** Active chat/session identifier. Changing this jumps straight to the end once drawn. */
  sessionId: string | null | undefined;
  /** True once the active chat's messages have loaded and are drawn in the DOM. */
  eventsLoaded: boolean;
  /** Changes whenever the rendered message list or streaming content updates. */
  contentKey: string | number;
  /** Optional extra state key (e.g. approval/question/busy) that can affect viewport height. */
  extraFollowKey?: string | number | boolean | null;
}

/**
 * F206: Jump straight to the latest message once a chat's messages are drawn,
 * and while Mel is answering follow new messages only when the user is already near the end.
 */
export function useTimelineAutoScroll<T extends HTMLElement = HTMLDivElement>({
  sessionId,
  eventsLoaded,
  contentKey,
  extraFollowKey,
}: UseTimelineAutoScrollOptions) {
  const containerRef = useRef<T | null>(null);
  const lastSessionIdRef = useRef<string | null | undefined>(undefined);
  const pendingInitialJumpRef = useRef<boolean>(false);
  const nearBottomRef = useRef<boolean>(true);
  const rafIdRef = useRef<number | null>(null);

  const handleScroll = useCallback(() => {
    const el = containerRef.current;
    if (!el) return;
    nearBottomRef.current = isNearBottom(el);
  }, []);

  /** F209: Jump straight to the end and resume following (e.g. when the user sends a message). */
  const jumpToBottom = useCallback(() => {
    if (rafIdRef.current !== null && typeof cancelAnimationFrame === "function") {
      cancelAnimationFrame(rafIdRef.current);
      rafIdRef.current = null;
    }
    nearBottomRef.current = true;
    const el = containerRef.current;
    if (el) {
      scrollContainerToBottom(el);
    }
  }, []);

  useLayoutEffect(() => {
    if (rafIdRef.current !== null && typeof cancelAnimationFrame === "function") {
      cancelAnimationFrame(rafIdRef.current);
      rafIdRef.current = null;
    }

    if (sessionId !== lastSessionIdRef.current) {
      lastSessionIdRef.current = sessionId;
      pendingInitialJumpRef.current = Boolean(sessionId);
      nearBottomRef.current = true;
    }

    const el = containerRef.current;
    if (!sessionId || !el) return;

    if (pendingInitialJumpRef.current) {
      if (!eventsLoaded) return;
      pendingInitialJumpRef.current = false;
      nearBottomRef.current = true;
      scrollContainerToBottom(el);
      if (typeof requestAnimationFrame === "function") {
        rafIdRef.current = requestAnimationFrame(() => {
          rafIdRef.current = null;
          const current = containerRef.current;
          if (current && nearBottomRef.current) {
            scrollContainerToBottom(current);
          }
        });
      }
      return;
    }

    if (nearBottomRef.current) {
      scrollContainerToBottom(el);
    }
  }, [sessionId, eventsLoaded, contentKey, extraFollowKey]);

  useLayoutEffect(() => {
    return () => {
      if (rafIdRef.current !== null && typeof cancelAnimationFrame === "function") {
        cancelAnimationFrame(rafIdRef.current);
        rafIdRef.current = null;
      }
    };
  }, []);

  return { containerRef, handleScroll, jumpToBottom };
}
