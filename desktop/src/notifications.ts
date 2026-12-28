import type { FetchLike } from "../../shared/mel-launcher";
import type { DesktopLogger } from "./logger";

export type NotificationReasonKind =
  | "approval"
  | "question"
  | "plan_approval"
  | "finished"
  | "error";

export interface DesktopNotificationPayload {
  sessionId: string;
  kind: NotificationReasonKind;
  /** Chat name only (sanitized & capped). */
  title: string;
  /** Short generic reason only — never a command, file contents, question text, or error details. */
  body: string;
  /** Stable deduplication key for this exact event. */
  eventKey: string;
}

export interface ServerSessionBrief {
  session_id: string;
  title?: string;
  status?: string;
  turns?: number;
  updated_at?: string;
  workspace_root?: string | null;
  locked_by_other?: boolean;
}

export interface ServerEventRecord {
  seq?: number;
  event_type?: string;
  call_id?: string;
  request_id?: string;
  kind?: string;
  awaiting_input?: boolean;
  reason?: string;
}

const MAX_TITLE_CHARS = 80;

export function formatNotificationTitle(rawTitle: string | null | undefined): string {
  const cleaned = (rawTitle ?? "").replace(/[\r\n\t]+/g, " ").trim();
  if (!cleaned) return "Mel";
  if (cleaned.length <= MAX_TITLE_CHARS) return cleaned;
  return `${cleaned.slice(0, MAX_TITLE_CHARS - 1)}…`;
}

export function formatNotificationBody(kind: NotificationReasonKind): string {
  switch (kind) {
    case "approval":
      return "Needs your approval";
    case "question":
      return "Has a question for you";
    case "plan_approval":
      return "Has a plan to approve";
    case "finished":
      return "Finished";
    case "error":
      return "Task failed";
  }
}

function eventOrderValue(ev: ServerEventRecord, index: number): number {
  return typeof ev.seq === "number" && Number.isFinite(ev.seq) && ev.seq > 0
    ? ev.seq
    : index + 1;
}

/**
 * Pure extractor: given a session's full event list and the previously seen sequence
 * watermark, return new notifications that should be shown.
 *
 * Guarantees:
 * - Never includes commands, file contents, question text, or error details.
 * - Never notifies on `TurnStopped` (user stopped/interrupted/restarted).
 * - Skips approvals already resolved or questions already answered/expired.
 * - Skips `AssistantReply` when `awaiting_input` is true (the question/plan notification covers it).
 */
export function extractNotifiableEvents(
  sessionId: string,
  sessionTitle: string | undefined,
  events: readonly ServerEventRecord[],
  afterSeq: number,
): { notifications: DesktopNotificationPayload[]; maxSeq: number } {
  let maxSeq = afterSeq;
  const resolvedApprovalIds = new Set<string>();
  const resolvedQuestionIds = new Set<string>();

  for (let i = 0; i < events.length; i += 1) {
    const ev = events[i];
    if (!ev) continue;
    const ord = eventOrderValue(ev, i);
    if (ord > maxSeq) maxSeq = ord;
    if (ev.event_type === "ApprovalResolved" && typeof ev.call_id === "string" && ev.call_id) {
      resolvedApprovalIds.add(ev.call_id);
    }
    if (
      (ev.event_type === "QuestionAnswered" || ev.event_type === "QuestionExpired") &&
      typeof ev.request_id === "string" &&
      ev.request_id
    ) {
      resolvedQuestionIds.add(ev.request_id);
    }
  }

  const title = formatNotificationTitle(sessionTitle);
  const notifications: DesktopNotificationPayload[] = [];
  // F191: Track at most one final notification per turn; RunError wins over AssistantReply.
  const finalIndexByTurn = new Map<number, { idx: number; kind: "finished" | "error" }>();
  let turnIdx = 0;

  for (let i = 0; i < events.length; i += 1) {
    const ev = events[i];
    if (!ev) continue;
    if (ev.event_type === "TurnStarted") {
      turnIdx += 1;
    }
    const ord = eventOrderValue(ev, i);
    if (ord <= afterSeq) continue;

    switch (ev.event_type) {
      case "ApprovalRequired": {
        const callId = typeof ev.call_id === "string" && ev.call_id ? ev.call_id : `seq-${ord}`;
        if (resolvedApprovalIds.has(callId)) break;
        notifications.push({
          sessionId,
          kind: "approval",
          title,
          body: formatNotificationBody("approval"),
          eventKey: `${sessionId}:approval:${callId}`,
        });
        break;
      }
      case "QuestionAsked": {
        const reqId =
          typeof ev.request_id === "string" && ev.request_id ? ev.request_id : `seq-${ord}`;
        if (resolvedQuestionIds.has(reqId)) break;
        const kind: NotificationReasonKind =
          ev.kind === "plan_approval" ? "plan_approval" : "question";
        notifications.push({
          sessionId,
          kind,
          title,
          body: formatNotificationBody(kind),
          eventKey: `${sessionId}:${kind}:${reqId}`,
        });
        break;
      }
      case "AssistantReply": {
        if (ev.awaiting_input) break;
        const existingFinal = finalIndexByTurn.get(turnIdx);
        if (existingFinal?.kind === "error") break;
        const payload: DesktopNotificationPayload = {
          sessionId,
          kind: "finished",
          title,
          body: formatNotificationBody("finished"),
          eventKey: `${sessionId}:finished:${ord}`,
        };
        if (existingFinal) {
          notifications[existingFinal.idx] = payload;
        } else {
          finalIndexByTurn.set(turnIdx, { idx: notifications.length, kind: "finished" });
          notifications.push(payload);
        }
        break;
      }
      case "RunError": {
        const payload: DesktopNotificationPayload = {
          sessionId,
          kind: "error",
          title,
          body: formatNotificationBody("error"),
          eventKey: `${sessionId}:error:${ord}`,
        };
        const existingFinal = finalIndexByTurn.get(turnIdx);
        if (existingFinal) {
          notifications[existingFinal.idx] = payload;
          finalIndexByTurn.set(turnIdx, { idx: existingFinal.idx, kind: "error" });
        } else {
          finalIndexByTurn.set(turnIdx, { idx: notifications.length, kind: "error" });
          notifications.push(payload);
        }
        break;
      }
      default:
        // Explicitly ignore TurnStopped (cancelled/interrupted/server_restarted) and progress events.
        break;
    }
  }

  return { notifications, maxSeq };
}

export interface DesktopNotificationWatcherOptions {
  fetchImpl?: FetchLike;
  logger: DesktopLogger;
  isEnabled: () => boolean;
  isWindowFocused: () => boolean;
  onNotify: (payload: DesktopNotificationPayload) => void;
  pollIntervalMs?: number;
}

interface TrackedSessionMeta {
  status: string;
  turns: number;
  updatedAt: string;
}

/**
 * Main-process server watcher that delivers macOS notifications even when
 * Mel's BrowserWindow is closed (M46 Phase 6).
 *
 * - Establishes a silent baseline on startup and after every server reconnect/restart
 *   so old events never trigger notifications.
 * - Deduplicates every event key across polls.
 * - Suppresses notifications whenever Mel's window is open and focused.
 */
export class DesktopNotificationWatcher {
  private readonly fetchImpl: FetchLike;
  private readonly logger: DesktopLogger;
  private readonly isEnabled: () => boolean;
  private readonly isWindowFocused: () => boolean;
  private readonly onNotify: (payload: DesktopNotificationPayload) => void;
  private readonly pollIntervalMs: number;

  private baseUrl: string | null = null;
  private token = "";
  private timer: ReturnType<typeof setInterval> | null = null;
  private inFlightPoll: Promise<void> | null = null;
  private generation = 0;
  private baselined = false;
  private seenSeqBySession = new Map<string, number>();
  private sessionMetaById = new Map<string, TrackedSessionMeta>();
  private pendingSilentBaseline = new Set<string>();
  private lockedByOtherSessions = new Set<string>();
  private notifiedKeys = new Set<string>();

  constructor(options: DesktopNotificationWatcherOptions) {
    this.fetchImpl = options.fetchImpl ?? globalThis.fetch.bind(globalThis);
    this.logger = options.logger;
    this.isEnabled = options.isEnabled;
    this.isWindowFocused = options.isWindowFocused;
    this.onNotify = options.onNotify;
    this.pollIntervalMs = options.pollIntervalMs ?? 2_000;
  }

  start(baseUrl: string, token: string): void {
    const normalized = baseUrl.replace(/\/+$/, "");
    const changedConnection = this.baseUrl !== normalized || this.token !== token;
    this.baseUrl = normalized;
    this.token = token;
    if (changedConnection) {
      // Fresh server or reconnect: rebuild baseline silently so old events never fire.
      this.resetBaseline();
    }
    if (this.timer === null && this.pollIntervalMs > 0) {
      this.timer = setInterval(() => {
        void this.pollOnce();
      }, this.pollIntervalMs);
    }
    void this.pollOnce();
  }

  stop(): void {
    if (this.timer !== null) {
      clearInterval(this.timer);
      this.timer = null;
    }
    this.baseUrl = null;
    this.token = "";
    this.resetBaseline();
  }

  resetBaseline(): void {
    this.generation += 1;
    this.inFlightPoll = null;
    this.baselined = false;
    this.seenSeqBySession.clear();
    this.sessionMetaById.clear();
    this.pendingSilentBaseline.clear();
    this.lockedByOtherSessions.clear();
  }

  private async fetchJson<T>(urlPath: string): Promise<T | null> {
    if (!this.baseUrl) return null;
    const headers: Record<string, string> = { Accept: "application/json" };
    if (this.token) {
      headers["Authorization"] = `Bearer ${this.token}`;
    }
    try {
      const resp = await this.fetchImpl(`${this.baseUrl}${urlPath}`, {
        method: "GET",
        headers,
      });
      if (!resp.ok) return null;
      return (await resp.json()) as T;
    } catch {
      return null;
    }
  }

  async pollOnce(): Promise<void> {
    if (!this.baseUrl) return;
    if (this.inFlightPoll) {
      await this.inFlightPoll;
      return;
    }
    const run = this.executePollOnce();
    this.inFlightPoll = run;
    try {
      await run;
    } finally {
      if (this.inFlightPoll === run) {
        this.inFlightPoll = null;
      }
    }
  }

  private async executePollOnce(): Promise<void> {
    if (!this.baseUrl) return;
    const gen = this.generation;
    const isStale = () => gen !== this.generation || !this.baseUrl;

    const sessions = await this.fetchJson<ServerSessionBrief[]>("/api/sessions");
    if (isStale() || !Array.isArray(sessions)) return;

    const currentIds = new Set<string>();
    for (const s of sessions) {
      if (s && typeof s.session_id === "string" && s.session_id) {
        currentIds.add(s.session_id);
      }
    }
    // Prune deleted sessions from tracking maps.
    for (const id of [...this.seenSeqBySession.keys()]) {
      if (!currentIds.has(id)) {
        this.seenSeqBySession.delete(id);
        this.sessionMetaById.delete(id);
        this.pendingSilentBaseline.delete(id);
        this.lockedByOtherSessions.delete(id);
      }
    }
    for (const id of [...this.pendingSilentBaseline]) {
      if (!currentIds.has(id)) {
        this.pendingSilentBaseline.delete(id);
      }
    }
    for (const id of [...this.lockedByOtherSessions]) {
      if (!currentIds.has(id)) {
        this.lockedByOtherSessions.delete(id);
      }
    }

    if (!this.baselined) {
      // Silent baseline pass: record high-water marks without notifying.
      for (const sess of sessions) {
        if (!sess?.session_id) continue;
        const sid = sess.session_id;
        const status = typeof sess.status === "string" ? sess.status : "idle";
        const turns = typeof sess.turns === "number" ? sess.turns : 0;
        const updatedAt = typeof sess.updated_at === "string" ? sess.updated_at : "";

        // F192: skip sessions held by another Mel server (e.g. VS Code); take silent baseline on release.
        if (sess.locked_by_other) {
          this.lockedByOtherSessions.add(sid);
          this.pendingSilentBaseline.add(sid);
          continue;
        }

        const events = await this.fetchJson<ServerEventRecord[]>(
          `/api/sessions/${encodeURIComponent(sid)}/events`,
        );
        if (isStale()) return;

        if (Array.isArray(events)) {
          let maxSeq = 0;
          for (let i = 0; i < events.length; i += 1) {
            const ev = events[i];
            if (!ev) continue;
            const ord = eventOrderValue(ev, i);
            if (ord > maxSeq) maxSeq = ord;
          }
          this.seenSeqBySession.set(sid, maxSeq);
          this.sessionMetaById.set(sid, { status, turns, updatedAt });
          this.pendingSilentBaseline.delete(sid);
        } else {
          // F190: leave saved state unset on failure and take a silent baseline once readable.
          this.pendingSilentBaseline.add(sid);
        }
      }
      if (!isStale()) {
        this.baselined = true;
      }
      return;
    }

    for (const sess of sessions) {
      if (!sess?.session_id) continue;
      const sid = sess.session_id;
      const status = typeof sess.status === "string" ? sess.status : "idle";
      const turns = typeof sess.turns === "number" ? sess.turns : 0;
      const updatedAt = typeof sess.updated_at === "string" ? sess.updated_at : "";

      // F192: skip chats held by another server; mark for silent re-baseline once released.
      if (sess.locked_by_other) {
        this.lockedByOtherSessions.add(sid);
        this.pendingSilentBaseline.add(sid);
        this.seenSeqBySession.delete(sid);
        this.sessionMetaById.delete(sid);
        continue;
      }

      if (this.lockedByOtherSessions.has(sid)) {
        this.lockedByOtherSessions.delete(sid);
        this.pendingSilentBaseline.add(sid);
      }

      const needsSilentBaseline = this.pendingSilentBaseline.has(sid);
      const prevMeta = this.sessionMetaById.get(sid);
      const isActive =
        status === "running" ||
        status === "awaiting_approval" ||
        status === "awaiting_input";
      const changed =
        !prevMeta ||
        prevMeta.status !== status ||
        prevMeta.turns !== turns ||
        prevMeta.updatedAt !== updatedAt;

      if (!needsSilentBaseline && !isActive && !changed) continue;

      const events = await this.fetchJson<ServerEventRecord[]>(
        `/api/sessions/${encodeURIComponent(sid)}/events`,
      );
      if (isStale()) return;
      // F190: on failed read, leave saved state unchanged so the next poll retries cleanly.
      if (!Array.isArray(events)) continue;

      if (needsSilentBaseline) {
        let maxSeq = 0;
        for (let i = 0; i < events.length; i += 1) {
          const ev = events[i];
          if (!ev) continue;
          const ord = eventOrderValue(ev, i);
          if (ord > maxSeq) maxSeq = ord;
        }
        this.seenSeqBySession.set(sid, maxSeq);
        this.sessionMetaById.set(sid, { status, turns, updatedAt });
        this.pendingSilentBaseline.delete(sid);
        continue;
      }

      const prevSeq = this.seenSeqBySession.get(sid) ?? 0;
      const { notifications, maxSeq } = extractNotifiableEvents(
        sid,
        sess.title,
        events,
        prevSeq,
      );
      this.seenSeqBySession.set(sid, maxSeq);
      this.sessionMetaById.set(sid, { status, turns, updatedAt });

      for (const payload of notifications) {
        if (this.notifiedKeys.has(payload.eventKey)) continue;
        this.notifiedKeys.add(payload.eventKey);
        if (this.notifiedKeys.size > 2_000) {
          const first = this.notifiedKeys.values().next().value;
          if (typeof first === "string") this.notifiedKeys.delete(first);
        }
        if (!this.isEnabled() || this.isWindowFocused()) {
          continue;
        }
        try {
          this.onNotify(payload);
        } catch (err) {
          this.logger.error(
            `Failed to show notification: ${err instanceof Error ? err.message : String(err)}`,
          );
        }
      }
    }
  }
}
