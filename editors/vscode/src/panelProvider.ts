import * as crypto from "node:crypto";
import * as vscode from "vscode";

import { MelApiClient, MelApiError } from "./apiClient";
import { MelChangesTreeProvider } from "./changesView";
import { ApprovalCoordinator } from "./diffApproval";
import { MelServerManager } from "./serverManager";
import {
  ApprovalDecision,
  ApprovalRequiredEvent,
  ExtensionToWebviewMessage,
  HarnessEvent,
  HumanInputSubmitRequest,
  LiveTurnState,
  LiveTurnUpdate,
  PanelSnapshot,
  PermissionMode,
  QuestionAskedEvent,
  RoleResolutionInfo,
  SavedThinkingEntry,
  ServerCapabilities,
  SessionInfo,
  TURN_STAGE_KINDS,
  TurnStageKind,
  WebviewToExtensionMessage,
  WorkerInfo,
} from "./types";
import { resolveWorkspaceRealPath } from "./workspace";

const MAX_LIVE_OUTPUT_CHARS = 16_384;

function appendLiveOutputBounded(
  existing: string | undefined,
  chunk: string,
  snapshot = false,
): string {
  const combined = snapshot ? chunk : `${existing ?? ""}${chunk}`;
  if (combined.length <= MAX_LIVE_OUTPUT_CHARS) return combined;
  let trimmed = combined.slice(-MAX_LIVE_OUTPUT_CHARS);
  const nl = trimmed.indexOf("\n");
  if (nl >= 0 && nl < Math.floor(MAX_LIVE_OUTPUT_CHARS / 4)) {
    trimmed = trimmed.slice(nl + 1);
  }
  return trimmed;
}

const TURN_STAGE_KIND_SET: ReadonlySet<string> = new Set(TURN_STAGE_KINDS);

function isTurnStageKind(val: unknown): val is TurnStageKind {
  return typeof val === "string" && TURN_STAGE_KIND_SET.has(val);
}

function isApprovalRequired(ev: HarnessEvent): ev is ApprovalRequiredEvent {
  return ev.event_type === "ApprovalRequired";
}

function isQuestionAsked(ev: HarnessEvent): ev is QuestionAskedEvent {
  return ev.event_type === "QuestionAsked";
}

function findLastPendingQuestion(events: HarnessEvent[]): QuestionAskedEvent | null {
  const closed = new Set<string>();
  for (let i = events.length - 1; i >= 0; i--) {
    const ev = events[i];
    if (!ev) continue;
    if (
      (ev.event_type === "QuestionAnswered" || ev.event_type === "QuestionExpired") &&
      typeof ev["request_id"] === "string"
    ) {
      closed.add(ev["request_id"]);
      continue;
    }
    if (isQuestionAsked(ev)) {
      return closed.has(ev.request_id) ? null : ev;
    }
    if (
      ev.event_type === "TurnStopped" ||
      ev.event_type === "RunError" ||
      ev.event_type === "AssistantReply"
    ) {
      return null;
    }
  }
  return null;
}

function findPendingApprovals(events: HarnessEvent[]): ApprovalRequiredEvent[] {
  let turnStartIdx = 0;
  for (let i = events.length - 1; i >= 0; i--) {
    const ev = events[i];
    if (!ev) continue;
    if (
      ev.event_type === "TurnStopped" ||
      ev.event_type === "RunError" ||
      ev.event_type === "AssistantReply"
    ) {
      turnStartIdx = i + 1;
      break;
    }
  }
  const resolved = new Set<string>();
  for (let i = turnStartIdx; i < events.length; i++) {
    const ev = events[i];
    if (ev && ev.event_type === "ApprovalResolved" && typeof ev["call_id"] === "string") {
      resolved.add(ev["call_id"]);
    }
  }
  const pending: ApprovalRequiredEvent[] = [];
  const seen = new Set<string>();
  for (let i = turnStartIdx; i < events.length; i++) {
    const ev = events[i];
    if (!ev || !isApprovalRequired(ev)) continue;
    if (resolved.has(ev.call_id) || seen.has(ev.call_id)) continue;
    seen.add(ev.call_id);
    pending.push(ev);
  }
  return pending;
}

/**
 * WebviewViewProvider for the `mel.chatView` side panel.
 *
 * All HTTP calls and the Bearer token stay inside the extension host.
 * The webview receives only sanitized state snapshots and streamed events.
 */
export class MelPanelProvider implements vscode.WebviewViewProvider {
  static readonly viewType = "mel.chatView";

  private readonly extensionUri: vscode.Uri;
  private readonly serverManager: MelServerManager;
  private readonly changesProvider: MelChangesTreeProvider;
  private readonly approvalCoordinator: ApprovalCoordinator;
  private readonly showLogs: () => void;

  private view: vscode.WebviewView | null = null;
  private workspaceRoot: string | null = null;
  private sessions: SessionInfo[] = [];
  private activeSessionId: string | null = null;
  private activeSession: SessionInfo | null = null;
  private readOnly = false;
  private readOnlyReason: string | null = null;
  private events: HarnessEvent[] = [];
  private thinking: SavedThinkingEntry[] = [];
  private liveTurnState: LiveTurnState | null = null;
  private pendingLiveUpdate: LiveTurnUpdate | null = null;
  private pendingLiveSessionId: string | null = null;
  private liveFlushTimer: ReturnType<typeof setTimeout> | null = null;
  private readonly liveFlushMs: number;
  private missedNonLiveWhileHidden = false;
  private streaming = false;
  private streamingSessionId: string | null = null;
  private reconnectingSessionId: string | null = null;
  private reconnectingHasActiveTask = false;
  private reconnectAbort: AbortController | null = null;
  private pendingSend: {
    sessionId: string;
    prompt: string;
    beforeSeq: number;
    beforeEventCount: number;
    beforeTurns: number;
    acknowledged: boolean;
  } | null = null;
  private readonly reconnectDelaysMs: readonly number[];
  private streamAbort: AbortController | null = null;
  private streamPromise: Promise<void> | null = null;
  private models: string[] = [];
  private unavailableProviders: Record<string, string> = {};
  private roles: RoleResolutionInfo[] = [];
  private workers: WorkerInfo[] = [];
  private allowApiAutoApprove = false;
  private serverCapabilities: ServerCapabilities = {
    interaction: false,
    plan_mode: false,
    sleep: false,
    steer: false,
    interrupt: false,
  };
  private pendingApprovals: ApprovalRequiredEvent[] = [];
  private pendingQuestion: QuestionAskedEvent | null = null;
  private notice: string | null = null;
  private unsubscribeServerState: (() => void) | null = null;
  private stopRequestedForSession = new Set<string>();
  private stopRestoredCount = new Map<string, number>();
  private restoreSeq = 0;
  private undeliveredRestores: Array<{
    sessionId: string;
    messages: string[];
    token: string;
  }> = [];
  private pendingBackgroundReleases = new Set<string>();
  private backgroundReleaseTimer: ReturnType<typeof setInterval> | null = null;
  private backgroundReleasePollMs: number;
  private pollingBackgroundReleases = false;

  constructor(options: {
    extensionUri: vscode.Uri;
    serverManager: MelServerManager;
    changesProvider: MelChangesTreeProvider;
    approvalCoordinator: ApprovalCoordinator;
    showLogs: () => void;
    reconnectDelaysMs?: readonly number[];
    backgroundReleasePollMs?: number;
    liveFlushMs?: number;
  }) {
    this.extensionUri = options.extensionUri;
    this.serverManager = options.serverManager;
    this.changesProvider = options.changesProvider;
    this.approvalCoordinator = options.approvalCoordinator;
    this.showLogs = options.showLogs;
    this.reconnectDelaysMs =
      options.reconnectDelaysMs && options.reconnectDelaysMs.length > 0
        ? options.reconnectDelaysMs
        : [500, 1000, 2000, 3000];
    this.backgroundReleasePollMs =
      typeof options.backgroundReleasePollMs === "number"
        ? options.backgroundReleasePollMs
        : 1500;
    this.liveFlushMs =
      typeof options.liveFlushMs === "number" && options.liveFlushMs >= 0
        ? options.liveFlushMs
        : 100;
    this.workspaceRoot = this.computeWorkspaceRoot();

    this.unsubscribeServerState = this.serverManager.onStateChange((snap) => {
      this.pushState();
      if (snap.state === "ready") {
        void this.refreshAll();
      }
    });
  }

  getWorkspaceRoot(): string | null {
    this.workspaceRoot = this.computeWorkspaceRoot();
    return this.workspaceRoot;
  }

  getActiveSession(): SessionInfo | null {
    return this.activeSession;
  }

  isReadOnly(): boolean {
    return this.readOnly;
  }

  isStreaming(): boolean {
    return this.streaming;
  }

  hasAnyActiveTurn(): boolean {
    if (this.streaming || this.reconnectingSessionId !== null) return true;
    return this.sessions.some(
      (s) =>
        s.status === "running" ||
        s.status === "awaiting_approval" ||
        s.status === "awaiting_input",
    );
  }

  private static isRetryableStreamError(err: unknown): boolean {
    if (err instanceof MelApiError) {
      return err.status < 400 || err.status >= 500;
    }
    return true;
  }

  private static waitAbortable(ms: number, signal: AbortSignal): Promise<boolean> {
    if (signal.aborted) return Promise.resolve(false);
    if (ms <= 0) return Promise.resolve(true);
    return new Promise((resolve) => {
      const onAbort = () => {
        clearTimeout(timer);
        resolve(false);
      };
      const timer = setTimeout(() => {
        signal.removeEventListener("abort", onAbort);
        resolve(true);
      }, ms);
      signal.addEventListener("abort", onAbort, { once: true });
    });
  }

  private cancelReconnect(): void {
    if (this.reconnectAbort) {
      this.reconnectAbort.abort();
      this.reconnectAbort = null;
    }
    this.reconnectingSessionId = null;
    this.reconnectingHasActiveTask = false;
  }

  private didServerReceivePendingSend(
    pending: {
      prompt: string;
      beforeSeq: number;
      beforeEventCount: number;
      beforeTurns: number;
      acknowledged: boolean;
    },
    loadedEvents: readonly HarnessEvent[],
    latestInfo?: SessionInfo | null,
  ): boolean {
    if (pending.acknowledged) return true;
    const newEvents = loadedEvents.filter((ev, idx) => {
      const seq = (ev as { seq?: unknown }).seq;
      if (typeof seq === "number" && seq > 0 && pending.beforeSeq > 0) {
        return seq > pending.beforeSeq;
      }
      return idx >= pending.beforeEventCount;
    });
    if (
      newEvents.some(
        (ev) => ev.event_type === "TurnStarted" && ev["prompt"] === pending.prompt,
      )
    ) {
      return true;
    }
    if (newEvents.length > 0) return true;
    if (latestInfo && latestInfo.turns > pending.beforeTurns) return true;
    if (latestInfo && MelPanelProvider.isActiveStatus(latestInfo.status)) return true;
    return false;
  }

  private static isActiveStatus(status: SessionInfo["status"] | undefined): boolean {
    return (
      status === "running" ||
      status === "awaiting_approval" ||
      status === "awaiting_input"
    );
  }

  /**
   * F155: A session is busy (and must stay locked) if it has a running task,
   * an open approval or question, or any queued prompt waiting to run.
   */
  private static isSessionBusy(
    info: SessionInfo | null | undefined,
    events?: HarnessEvent[],
  ): boolean {
    if (!info) return false;
    if (MelPanelProvider.isActiveStatus(info.status)) return true;
    if (Array.isArray(info.queued_prompts) && info.queued_prompts.length > 0) {
      return true;
    }
    if (events && events.length > 0) {
      if (findPendingApprovals(events).length > 0) return true;
      if (findLastPendingQuestion(events) !== null) return true;
    }
    return false;
  }

  private isCurrentSessionBusy(): boolean {
    if (this.streaming) return true;
    if (this.pendingApprovals.length > 0) return true;
    if (this.pendingQuestion !== null) return true;
    return MelPanelProvider.isSessionBusy(this.activeSession, this.events);
  }

  private scheduleBackgroundRelease(sessionId: string): void {
    if (!sessionId) return;
    this.pendingBackgroundReleases.add(sessionId);
    if (this.backgroundReleaseTimer === null && this.backgroundReleasePollMs > 0) {
      this.backgroundReleaseTimer = setInterval(() => {
        void this.pollPendingBackgroundReleases();
      }, this.backgroundReleasePollMs);
    }
  }

  private stopBackgroundReleaseWatcher(): void {
    if (this.backgroundReleaseTimer !== null) {
      clearInterval(this.backgroundReleaseTimer);
      this.backgroundReleaseTimer = null;
    }
  }

  /**
   * F155: Poll background sessions that stayed locked when the user switched away,
   * releasing each once it is genuinely idle (no running task, open approval/question,
   * or queued message) and still not the active open chat.
   */
  async pollPendingBackgroundReleases(): Promise<void> {
    if (this.pollingBackgroundReleases) return;
    if (this.pendingBackgroundReleases.size === 0) {
      this.stopBackgroundReleaseWatcher();
      return;
    }
    const client = this.serverManager.getClient();
    if (!client) return;

    this.pollingBackgroundReleases = true;
    try {
      for (const sid of [...this.pendingBackgroundReleases]) {
        if (sid === this.activeSessionId) {
          this.pendingBackgroundReleases.delete(sid);
          continue;
        }
        let info: SessionInfo;
        try {
          info = await client.getSession(sid);
        } catch (err) {
          if (err instanceof MelApiError && (err.status === 404 || err.status === 409)) {
            this.pendingBackgroundReleases.delete(sid);
          }
          continue;
        }
        if (sid === this.activeSessionId) {
          this.pendingBackgroundReleases.delete(sid);
          continue;
        }
        if (MelPanelProvider.isSessionBusy(info)) {
          continue;
        }
        let events: HarnessEvent[];
        try {
          events = await client.getSessionEvents(sid);
        } catch {
          continue;
        }
        if (sid === this.activeSessionId) {
          this.pendingBackgroundReleases.delete(sid);
          continue;
        }
        if (MelPanelProvider.isSessionBusy(info, events)) {
          continue;
        }
        const released = await this.releaseSessionById(sid);
        if (released) {
          this.pendingBackgroundReleases.delete(sid);
        }
      }
    } finally {
      this.pollingBackgroundReleases = false;
      if (this.pendingBackgroundReleases.size === 0) {
        this.stopBackgroundReleaseWatcher();
      }
    }
  }

  private static lastEventSeq(events: readonly HarnessEvent[]): number {
    let maxSeq = 0;
    for (const ev of events) {
      const seq = (ev as { seq?: unknown }).seq;
      if (typeof seq === "number" && seq > maxSeq) {
        maxSeq = seq;
      }
    }
    return maxSeq;
  }

  private isViewVisible(): boolean {
    return Boolean(this.view && this.view.visible !== false);
  }

  private cloneLiveTurnState(live: LiveTurnState | null): LiveTurnState | null {
    if (!live) return null;
    return {
      ...live,
      ...(live.toolOutputs ? { toolOutputs: { ...live.toolOutputs } } : {}),
    };
  }

  private discardPendingLiveFlush(): void {
    if (this.liveFlushTimer !== null) {
      clearTimeout(this.liveFlushTimer);
      this.liveFlushTimer = null;
    }
    this.pendingLiveUpdate = null;
    this.pendingLiveSessionId = null;
  }

  private clearLiveTurnState(notifyWebview = false): void {
    const hadLive = this.liveTurnState !== null || this.pendingLiveUpdate !== null;
    this.discardPendingLiveFlush();
    this.liveTurnState = null;
    if (notifyWebview && hadLive) {
      if (this.isViewVisible()) {
        this.post({
          type: "liveState",
          sessionId: this.activeSessionId,
          live: null,
        });
      }
    }
  }

  private flushPendingLiveUpdate(): void {
    if (this.liveFlushTimer !== null) {
      clearTimeout(this.liveFlushTimer);
      this.liveFlushTimer = null;
    }
    const update = this.pendingLiveUpdate;
    const sid = this.pendingLiveSessionId;
    this.pendingLiveUpdate = null;
    this.pendingLiveSessionId = null;
    if (!update || !sid || sid !== this.activeSessionId) return;
    if (!this.isViewVisible()) return;
    this.post({ type: "liveUpdate", sessionId: sid, update });
  }

  private queueLiveUpdate(sid: string, delta: LiveTurnUpdate): void {
    if (sid !== this.activeSessionId) return;
    // While the panel is hidden, keep only `this.liveTurnState` updated; when it
    // becomes visible again we send one clean `liveState` snapshot without doubles.
    if (!this.isViewVisible()) {
      this.discardPendingLiveFlush();
      return;
    }
    if (this.pendingLiveSessionId !== null && this.pendingLiveSessionId !== sid) {
      this.discardPendingLiveFlush();
    }
    this.pendingLiveSessionId = sid;
    const cur: LiveTurnUpdate = this.pendingLiveUpdate ?? {};

    if (delta.stage !== undefined) cur.stage = delta.stage;
    if (delta.stageSinceMs !== undefined) cur.stageSinceMs = delta.stageSinceMs;
    if (delta.requestIndex !== undefined) cur.requestIndex = delta.requestIndex;
    if (delta.toolName !== undefined) {
      cur.toolName = delta.toolName;
      delete cur.clearToolName;
    } else if (delta.clearToolName) {
      delete cur.toolName;
      cur.clearToolName = true;
    }

    if (delta.textReset) {
      delete cur.textDelta;
      delete cur.textSnapshot;
      cur.textReset = true;
    } else if (delta.textSnapshot !== undefined) {
      delete cur.textDelta;
      delete cur.textReset;
      cur.textSnapshot = delta.textSnapshot;
    } else if (delta.textDelta) {
      if (cur.textSnapshot !== undefined) {
        cur.textSnapshot += delta.textDelta;
      } else {
        cur.textDelta = `${cur.textDelta ?? ""}${delta.textDelta}`;
      }
    }

    if (delta.thinkingReset) {
      delete cur.thinkingDelta;
      delete cur.thinkingSnapshot;
      cur.thinkingReset = true;
    } else if (delta.thinkingSnapshot !== undefined) {
      delete cur.thinkingDelta;
      delete cur.thinkingReset;
      cur.thinkingSnapshot = delta.thinkingSnapshot;
    } else if (delta.thinkingDelta) {
      if (cur.thinkingSnapshot !== undefined) {
        cur.thinkingSnapshot += delta.thinkingDelta;
      } else {
        cur.thinkingDelta = `${cur.thinkingDelta ?? ""}${delta.thinkingDelta}`;
      }
    }

    if (delta.toolOutputs) {
      const nextOutMap = new Map<string, { text: string; snapshot?: boolean }>(
        Object.entries(cur.toolOutputs ?? {}),
      );
      for (const [callId, entry] of Object.entries(delta.toolOutputs)) {
        if (callId === "__proto__" || callId === "constructor" || callId === "prototype") {
          continue;
        }
        const prevEntry = nextOutMap.get(callId);
        if (entry.snapshot) {
          nextOutMap.set(callId, {
            text: appendLiveOutputBounded(undefined, entry.text, true),
            snapshot: true,
          });
        } else if (prevEntry) {
          nextOutMap.set(callId, {
            text: appendLiveOutputBounded(prevEntry.text, entry.text, false),
            ...(prevEntry.snapshot ? { snapshot: true } : {}),
          });
        } else {
          nextOutMap.set(callId, {
            text: appendLiveOutputBounded(undefined, entry.text, false),
          });
        }
      }
      cur.toolOutputs = Object.fromEntries(nextOutMap);
    }

    this.pendingLiveUpdate = cur;
    if (this.liveFlushMs <= 0) {
      this.flushPendingLiveUpdate();
    } else if (this.liveFlushTimer === null) {
      this.liveFlushTimer = setTimeout(() => {
        this.flushPendingLiveUpdate();
      }, this.liveFlushMs);
    }
  }

  private detachStream(): void {
    // Detach only the client-side SSE reader; the server-owned turn keeps running (F146).
    this.cancelReconnect();
    this.clearLiveTurnState(false);
    if (this.streamAbort) {
      this.streamAbort.abort();
      this.streamAbort = null;
    }
    this.streaming = false;
    this.streamingSessionId = null;
  }

  private computeWorkspaceRoot(): string | null {
    const folder = vscode.workspace.workspaceFolders?.[0];
    if (!folder) return null;
    return resolveWorkspaceRealPath(folder.uri.fsPath);
  }

  resolveWebviewView(webviewView: vscode.WebviewView): void {
    this.view = webviewView;
    webviewView.webview.options = {
      enableScripts: true,
      localResourceRoots: [vscode.Uri.joinPath(this.extensionUri, "media")],
    };
    webviewView.webview.html = this.buildWebviewHtml(webviewView.webview);

    webviewView.webview.onDidReceiveMessage((msg: WebviewToExtensionMessage) => {
      void this.handleMessage(msg);
    });

    if (typeof webviewView.onDidChangeVisibility === "function") {
      webviewView.onDidChangeVisibility(() => {
        if (this.view !== webviewView || !webviewView.visible) return;
        this.discardPendingLiveFlush();
        if (this.missedNonLiveWhileHidden) {
          this.missedNonLiveWhileHidden = false;
          this.pushState();
        } else {
          this.post({
            type: "liveState",
            sessionId: this.activeSessionId,
            live: this.cloneLiveTurnState(this.liveTurnState),
          });
        }
        this.flushUndeliveredRestores();
      });
    }

    webviewView.onDidDispose(() => {
      if (this.view === webviewView) {
        this.discardPendingLiveFlush();
        this.view = null;
      }
    });

    // Ensure the server is running as soon as the user opens the Mel sidebar.
    void this.ensureConnectedAndLoaded();
  }

  private buildWebviewHtml(webview: vscode.Webview): string {
    const nonce = crypto.randomBytes(16).toString("hex");
    const scriptUri = webview.asWebviewUri(
      vscode.Uri.joinPath(this.extensionUri, "media", "webview.js"),
    );
    const styleUri = webview.asWebviewUri(
      vscode.Uri.joinPath(this.extensionUri, "media", "webview.css"),
    );

    // Strict CSP: no connect-src at all — the webview never talks to HTTP directly.
    const csp = [
      `default-src 'none'`,
      `img-src ${webview.cspSource} data:`,
      `font-src ${webview.cspSource}`,
      `style-src ${webview.cspSource} 'unsafe-inline'`,
      `script-src 'nonce-${nonce}'`,
    ].join("; ");

    return `<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <meta http-equiv="Content-Security-Policy" content="${csp}" />
  <link rel="stylesheet" href="${styleUri.toString()}" />
  <title>Mel</title>
</head>
<body>
  <div id="root"></div>
  <script nonce="${nonce}" src="${scriptUri.toString()}"></script>
</body>
</html>`;
  }

  private post(msg: ExtensionToWebviewMessage): void {
    if (!this.view) return;
    void this.view.webview.postMessage(msg);
  }

  private getSnapshot(): PanelSnapshot {
    const srv = this.serverManager.getState();
    return {
      serverState: srv.state,
      serverError: srv.error,
      serverVersion: srv.version,
      attachMode: srv.attachMode,
      workspaceRoot: this.workspaceRoot,
      sessions: this.sessions,
      activeSessionId: this.activeSessionId,
      activeSession: this.activeSession,
      readOnly: this.readOnly,
      readOnlyReason: this.readOnlyReason,
      events: this.events,
      thinking: this.thinking,
      liveTurnState: this.cloneLiveTurnState(this.liveTurnState),
      streaming: this.streaming,
      reconnecting:
        this.reconnectingSessionId !== null &&
        this.reconnectingSessionId === this.activeSessionId,
      reconnectingHasActiveTask:
        this.reconnectingSessionId !== null &&
        this.reconnectingSessionId === this.activeSessionId &&
        this.reconnectingHasActiveTask,
      models: this.models,
      unavailableProviders: this.unavailableProviders,
      roles: this.roles,
      workers: this.workers,
      allowApiAutoApprove: this.allowApiAutoApprove,
      serverCapabilities: this.serverCapabilities,
      pendingApproval: this.pendingApprovals[0] ?? null,
      pendingApprovals: [...this.pendingApprovals],
      pendingQuestion: this.pendingQuestion,
      notice: this.notice,
    };
  }

  private pushState(): void {
    this.discardPendingLiveFlush();
    if (!this.isViewVisible()) {
      if (this.view) {
        this.missedNonLiveWhileHidden = true;
      }
      return;
    }
    this.missedNonLiveWhileHidden = false;
    this.post({ type: "state", snapshot: this.getSnapshot() });
  }

  private pushError(message: string): void {
    this.post({ type: "error", message });
  }

  private pushRestoreInput(sessionId: string, messages: readonly string[]): void {
    const clean = messages.map((m) => m.trim()).filter(Boolean);
    if (clean.length === 0) return;
    this.restoreSeq += 1;
    const token = `vsc-restore-${this.restoreSeq}`;
    if (!this.view) {
      this.undeliveredRestores.push({ sessionId, messages: clean, token });
      return;
    }
    this.post({
      type: "restoreInput",
      sessionId,
      messages: clean,
      token,
    });
  }

  private flushUndeliveredRestores(): void {
    if (!this.view || this.undeliveredRestores.length === 0) return;
    const queued = this.undeliveredRestores.splice(0, this.undeliveredRestores.length);
    for (const item of queued) {
      this.post({
        type: "restoreInput",
        sessionId: item.sessionId,
        messages: item.messages,
        token: item.token,
      });
    }
  }

  async ensureConnectedAndLoaded(): Promise<void> {
    this.pushState();
    try {
      await this.serverManager.start();
      await this.refreshAll();
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      this.pushError(msg);
      this.pushState();
    }
  }

  async refreshAll(): Promise<void> {
    const client = this.serverManager.getClient();
    if (!client) {
      this.pushState();
      return;
    }

    this.workspaceRoot = this.computeWorkspaceRoot();
    try {
      const [healthRes, modelsRes, workersRes, sessionsRes] = await Promise.allSettled([
        client.getHealth(),
        client.getModels(),
        client.getWorkers(),
        client.listSessions(this.workspaceRoot),
      ]);

      if (healthRes.status === "fulfilled") {
        this.allowApiAutoApprove = Boolean(healthRes.value.allow_api_auto_approve);
        this.serverCapabilities = healthRes.value.capabilities ?? {
          interaction: false,
          plan_mode: false,
          sleep: false,
          steer: false,
          interrupt: false,
        };
        this.models = healthRes.value.models ?? this.models;
        this.unavailableProviders = healthRes.value.unavailable_providers ?? {};
        this.roles = healthRes.value.roles ?? [];
      }
      if (modelsRes.status === "fulfilled") {
        this.models = modelsRes.value.models ?? this.models;
        this.unavailableProviders = modelsRes.value.unavailable_providers ?? {};
        this.roles = modelsRes.value.roles ?? [];
      }
      if (workersRes.status === "fulfilled") {
        this.workers = workersRes.value.workers ?? [];
      }
      if (sessionsRes.status === "fulfilled") {
        this.sessions = sessionsRes.value;
      }

      if (
        this.activeSessionId &&
        !this.sessions.some((s) => s.session_id === this.activeSessionId)
      ) {
        this.activeSessionId = null;
        this.activeSession = null;
        this.events = [];
        this.thinking = [];
        this.clearLiveTurnState(false);
        this.readOnly = false;
        this.readOnlyReason = null;
      }

      if (!this.activeSessionId && this.sessions.length > 0) {
        const preferred =
          this.sessions.find((s) => !s.locked_by_other) ?? this.sessions[0]!;
        await this.selectSession(preferred.session_id);
        return;
      }

      if (this.activeSessionId) {
        await this.refreshActiveSession(client, this.activeSessionId);
      }

      this.syncChangesView();
      this.pushState();
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      this.pushError(msg);
    }
  }

  private async refreshActiveSession(
    client: MelApiClient,
    sessionId: string,
  ): Promise<void> {
    try {
      const info = await client.getSession(sessionId);
      const [events, thinking] = await Promise.all([
        client.getSessionEvents(sessionId),
        typeof client.getSessionThinking === "function"
          ? client.getSessionThinking(sessionId).catch(() => [])
          : Promise.resolve([]),
      ]);
      this.activeSession = info;
      this.events = events;
      this.thinking = thinking;
      this.readOnly = false;
      this.readOnlyReason = null;
      this.pendingApprovals = info.status === "idle" ? [] : findPendingApprovals(events);
      this.pendingQuestion = info.status === "idle" ? null : findLastPendingQuestion(events);
      if (!MelPanelProvider.isActiveStatus(info.status) && !this.streaming) {
        this.clearLiveTurnState(false);
      }
      this.upsertSessionList(info);
      if (
        MelPanelProvider.isActiveStatus(info.status) &&
        !(this.streaming && this.streamingSessionId === sessionId)
      ) {
        void this.attachToSessionStream(client, sessionId);
      }
    } catch (err) {
      if (err instanceof MelApiError && err.status === 409) {
        // Session is locked by another VS Code window -> open read-only!
        const listEntry =
          this.sessions.find((s) => s.session_id === sessionId) ?? null;
        const [events, thinking] = await Promise.all([
          client.getSessionEvents(sessionId).catch(() => []),
          typeof client.getSessionThinking === "function"
            ? client.getSessionThinking(sessionId).catch(() => [])
            : Promise.resolve([]),
        ]);
        this.activeSession = listEntry
          ? { ...listEntry, locked_by_other: true }
          : null;
        this.events = events;
        this.thinking = thinking;
        this.clearLiveTurnState(false);
        this.readOnly = true;
        this.readOnlyReason =
          err.detail || "This session is open in another window and is read-only here.";
        this.pendingApprovals = [];
        this.pendingQuestion = null;
      } else {
        throw err;
      }
    }
  }

  private upsertSessionList(info: SessionInfo): void {
    const idx = this.sessions.findIndex((s) => s.session_id === info.session_id);
    if (idx === -1) {
      this.sessions = [info, ...this.sessions];
    } else {
      const next = [...this.sessions];
      next[idx] = info;
      this.sessions = next;
    }
  }

  private syncChangesView(): void {
    const client = this.serverManager.getClient();
    const ws = this.activeSession?.workspace_root ?? this.workspaceRoot;
    this.changesProvider.setContext(client, this.activeSessionId, ws);
  }

  async createSession(options?: {
    agent_name?: string;
    model_spec?: string;
  }): Promise<void> {
    const client = await this.requireClient();
    if (!client) return;

    // Switching away to a new chat never cancels an active turn on the old chat (F146).
    // F155: if the old chat is busy, keep it locked and watch it in the background so it
    // releases automatically once it becomes genuinely idle.
    const prevSid = this.activeSessionId;
    const prevReadOnly = this.readOnly;
    const prevBusy = this.isCurrentSessionBusy();
    this.detachStream();
    if (prevSid && !prevReadOnly) {
      if (prevBusy) {
        this.scheduleBackgroundRelease(prevSid);
      } else {
        await this.releaseSessionById(prevSid);
      }
    }
    this.workspaceRoot = this.computeWorkspaceRoot();
    try {
      const created = await client.createSession({
        workspace_root: this.workspaceRoot ?? undefined,
        agent_name: options?.agent_name,
        model_spec: options?.model_spec,
      });
      this.pendingBackgroundReleases.delete(created.session_id);
      this.activeSessionId = created.session_id;
      this.activeSession = created;
      this.events = [];
      this.thinking = [];
      this.clearLiveTurnState(false);
      this.readOnly = false;
      this.readOnlyReason = null;
      this.pendingApprovals = [];
      this.pendingQuestion = null;
      this.notice = null;
      this.upsertSessionList(created);
      this.syncChangesView();
      this.pushState();
    } catch (err) {
      this.pushError(err instanceof Error ? err.message : String(err));
    }
  }

  async selectSession(sessionId: string): Promise<void> {
    const client = this.serverManager.getClient();
    if (!client) return;
    if (this.activeSessionId && this.activeSessionId !== sessionId) {
      // Switching chats detaches our live viewer without stopping the running task (F146).
      // F155: keep busy sessions locked and release them automatically once idle.
      const prevSid = this.activeSessionId;
      const prevReadOnly = this.readOnly;
      const prevBusy = this.isCurrentSessionBusy();
      this.detachStream();
      if (!prevReadOnly) {
        if (prevBusy) {
          this.scheduleBackgroundRelease(prevSid);
        } else {
          await this.releaseSessionById(prevSid);
        }
      }
    }
    this.pendingBackgroundReleases.delete(sessionId);
    this.activeSessionId = sessionId;
    this.thinking = [];
    this.clearLiveTurnState(false);
    this.notice = null;
    try {
      await this.refreshActiveSession(client, sessionId);
    } catch (err) {
      this.pushError(err instanceof Error ? err.message : String(err));
    }
    this.syncChangesView();
    this.pushState();
  }

  private async releaseSessionById(sid: string): Promise<boolean> {
    const client = this.serverManager.getClient();
    if (!client || !sid) return false;
    // Retry briefly on HTTP 409 while the server finishes releasing active_turn.
    for (let attempt = 0; attempt < 5; attempt += 1) {
      try {
        await client.releaseSession(sid);
        return true;
      } catch (err) {
        if (err instanceof MelApiError && err.status === 409 && attempt < 4) {
          await new Promise<void>((r) => setTimeout(r, 150));
          continue;
        }
        return false;
      }
    }
    return false;
  }

  async releaseActiveSession(): Promise<void> {
    const sid = this.activeSessionId;
    if (!sid || this.readOnly) return;
    if (this.isCurrentSessionBusy()) {
      return;
    }
    await this.releaseSessionById(sid);
  }

  async revertTurn(turn: number): Promise<void> {
    const client = this.serverManager.getClient();
    const sid = this.activeSessionId;
    if (!client || !sid || this.readOnly) return;

    const confirm = await vscode.window.showWarningMessage(
      `Revert workspace and conversation to turn ${turn}?`,
      { modal: true, detail: "Files changed after this turn will be restored from the checkpoint." },
      "Revert",
    );
    if (confirm !== "Revert") return;

    try {
      const res = await client.revertTurn(sid, turn, false);
      this.applyRevertResult(res);
    } catch (err) {
      if (err instanceof MelApiError && err.status === 409) {
        const forcePick = await vscode.window.showWarningMessage(
          `Outside file changes detected before revert to turn ${turn}. Force revert?`,
          { modal: true, detail: err.detail },
          "Force Revert",
        );
        if (forcePick !== "Force Revert") return;
        try {
          const res = await client.revertTurn(sid, turn, true);
          this.applyRevertResult(res);
        } catch (forceErr) {
          this.pushError(forceErr instanceof Error ? forceErr.message : String(forceErr));
        }
      } else {
        this.pushError(err instanceof Error ? err.message : String(err));
      }
    }
  }

  private applyRevertResult(res: {
    session: SessionInfo;
    events: HarnessEvent[];
    reverted_to_turn: number;
  }): void {
    this.activeSession = res.session;
    this.events = res.events;
    this.thinking = [];
    this.clearLiveTurnState(false);
    this.pendingApprovals = [];
    this.pendingQuestion = null;
    this.upsertSessionList(res.session);
    this.syncChangesView();
    this.pushState();
    const client = this.serverManager.getClient();
    if (client && typeof client.getSessionThinking === "function") {
      const sid = res.session.session_id;
      void client
        .getSessionThinking(sid)
        .then((loaded) => {
          if (this.activeSessionId === sid) {
            this.thinking = loaded;
            this.pushState();
          }
        })
        .catch(() => {});
    }
    void vscode.window.showInformationMessage(
      `Reverted Mel session to turn ${res.reverted_to_turn}.`,
    );
  }

  async resolveApproval(callId: string, decision: ApprovalDecision): Promise<void> {
    const client = this.serverManager.getClient();
    const sid = this.activeSessionId;
    if (!client || !sid) return;
    try {
      const res = await client.resolveApproval(sid, callId, decision);
      const resolvedIds = new Set<string>([callId, ...(res.released_call_ids ?? [])]);
      for (const rid of resolvedIds) {
        this.approvalCoordinator.markResolved(rid);
      }
      this.pendingApprovals = this.pendingApprovals.filter((a) => !resolvedIds.has(a.call_id));
      for (const rid of resolvedIds) {
        const alreadyRecorded = this.events.some(
          (ev) => ev.event_type === "ApprovalResolved" && ev["call_id"] === rid,
        );
        if (!alreadyRecorded) {
          this.events = [
            ...this.events,
            {
              event_type: "ApprovalResolved",
              ts: new Date().toISOString(),
              call_id: rid,
              decision,
            },
          ];
        }
      }
      if (this.activeSession) {
        this.activeSession = {
          ...this.activeSession,
          ...(res.permission_mode
            ? {
                permission_mode: res.permission_mode,
                auto_approve: Boolean(res.auto_approve),
              }
            : {}),
          status:
            this.pendingApprovals.length > 0
              ? "awaiting_approval"
              : this.activeSession.status === "awaiting_approval"
                ? "running"
                : this.activeSession.status,
        };
      }
      this.pushState();
    } catch (err) {
      this.pushError(err instanceof Error ? err.message : String(err));
    }
  }

  async submitInput(
    requestId: string,
    payload: HumanInputSubmitRequest,
  ): Promise<void> {
    const client = this.serverManager.getClient();
    const sid = this.activeSessionId;
    if (!client || !sid || this.readOnly) return;
    try {
      await client.submitHumanInput(sid, requestId, payload);
      if (this.pendingQuestion?.request_id === requestId) {
        this.pendingQuestion = null;
      }
      if (this.activeSession && this.activeSession.status === "awaiting_input") {
        this.activeSession = { ...this.activeSession, status: "running" };
      }
      this.pushState();
    } catch (err) {
      this.pushError(err instanceof Error ? err.message : String(err));
    }
  }

  async resolveProjectLspApproval(
    decision: "approve" | "decline",
    fingerprint: string,
  ): Promise<void> {
    const client = this.serverManager.getClient();
    const sid = this.activeSessionId;
    if (!client || !sid || this.readOnly) return;
    try {
      const updated = await client.resolveProjectLspApproval(sid, decision, fingerprint);
      this.activeSession = updated;
      this.upsertSessionList(updated);
      this.pushState();
    } catch (err) {
      try {
        await this.refreshActiveSession(client, sid);
        this.pushState();
      } catch {
        // ignore secondary refresh failure
      }
      this.pushError(err instanceof Error ? err.message : String(err));
    }
  }

  async openApprovalDiff(callId: string): Promise<void> {
    const approval =
      this.approvalCoordinator.getPendingApproval(callId) ??
      this.pendingApprovals.find((a) => a.call_id === callId);
    if (!approval) {
      void vscode.window.showInformationMessage("No pending file edit preview for that approval.");
      return;
    }
    const issue = await this.approvalCoordinator.openDiffForApproval(approval);
    if (issue) {
      void vscode.window.showWarningMessage(issue);
    }
  }

  private async requireClient(): Promise<MelApiClient | null> {
    const existing = this.serverManager.getClient();
    if (existing) return existing;
    try {
      return await this.serverManager.start();
    } catch (err) {
      this.pushError(err instanceof Error ? err.message : String(err));
      return null;
    }
  }

  private async handleMessage(msg: WebviewToExtensionMessage): Promise<void> {
    switch (msg.type) {
      case "ready":
        this.pushState();
        this.flushUndeliveredRestores();
        if (this.serverManager.getState().state === "ready") {
          await this.refreshAll();
        }
        return;

      case "refresh":
        await this.refreshAll();
        return;

      case "restartServer":
        try {
          await this.serverManager.restart();
          await this.refreshAll();
        } catch (err) {
          this.pushError(err instanceof Error ? err.message : String(err));
        }
        return;

      case "showLogs":
        this.showLogs();
        return;

      case "createSession":
        await this.createSession({
          agent_name: msg.agent_name,
          model_spec: msg.model_spec,
        });
        return;

      case "selectSession":
        await this.selectSession(msg.sessionId);
        return;

      case "sendPrompt":
        await this.sendPrompt(msg.prompt);
        return;

      case "queuePrompt":
        await this.queuePrompt(msg.prompt);
        return;

      case "removeQueuedPrompt":
        await this.removeQueuedPrompt(msg.queueId);
        return;

      case "editQueuedPrompt":
        await this.editQueuedPrompt(
          msg.queueId,
          {
            ...(msg.prompt !== undefined ? { prompt: msg.prompt } : {}),
            ...(msg.held !== undefined ? { held: msg.held } : {}),
          },
          typeof msg.requestId === "number" ? msg.requestId : undefined,
        );
        return;

      case "reorderQueuedPrompts":
        await this.reorderQueuedPrompts(msg.queueIds);
        return;

      case "sendQueuedPrompt":
        await this.sendQueuedPromptNow(msg.queueId);
        return;

      case "listFiles":
        await this.handleListFiles(msg.requestId, msg.query);
        return;

      case "steerPrompt":
        await this.steerPrompt(msg.prompt);
        return;

      case "interruptPrompt":
        await this.interruptPrompt(msg.prompt);
        return;

      case "cancelTurn":
        await this.cancelTurn();
        return;

      case "setModel":
        await this.patchActiveSession({ model_spec: msg.model_spec });
        return;

      case "setAgent":
        await this.patchActiveSession({ agent_name: msg.agent_name });
        return;

      case "setPermissionMode":
        await this.patchActiveSession({ permission_mode: msg.permission_mode });
        return;

      case "setPlanMode":
        if (this.serverCapabilities.plan_mode) {
          await this.patchActiveSession({ plan_mode: msg.plan_mode });
        }
        return;

      case "resolveApproval":
        await this.resolveApproval(msg.callId, msg.decision);
        return;

      case "resolveProjectLsp":
        await this.resolveProjectLspApproval(msg.decision, msg.fingerprint);
        return;

      case "submitInput":
        await this.submitInput(msg.requestId, msg.payload);
        return;

      case "openApprovalDiff":
        await this.openApprovalDiff(msg.callId);
        return;

      case "verifyNow":
        await this.runSimpleAction((c, sid) => c.verifySession(sid));
        return;

      case "compact":
        await this.runSimpleAction((c, sid) => c.compactSession(sid));
        return;

      case "clearTodos":
        await this.runSimpleAction((c, sid) => c.clearTodos(sid));
        return;

      case "clearTimeline":
        await this.clearTimeline();
        return;

      case "revertTurn":
        await this.revertTurn(msg.turn);
        return;
    }
  }

  private handleStreamEvent(sid: string, ev: HarnessEvent): void {
    if (this.activeSessionId !== sid) {
      // Still forward returned messages for a session the user just switched away from
      // so the webview can restore them when they return (F102).
      if (ev.event_type === "TurnStopped" && ev["reason"] === "cancelled") {
        if (this.stopRequestedForSession.has(sid)) {
          const already = this.stopRestoredCount.get(sid) ?? 0;
          const incoming = Array.isArray(ev["returned_messages"])
            ? (ev["returned_messages"] as unknown[]).filter(
                (x): x is string => typeof x === "string",
              )
            : [];
          if (incoming.length > already) {
            this.stopRestoredCount.set(sid, incoming.length);
            this.pushRestoreInput(sid, incoming.slice(already));
          }
        }
      } else if (ev.event_type === "RunError") {
        const returned = Array.isArray(ev["returned_messages"])
          ? (ev["returned_messages"] as unknown[]).filter(
              (x): x is string => typeof x === "string",
            )
          : [];
        if (returned.length > 0) {
          this.pushRestoreInput(sid, returned);
        }
      }
      return;
    }

    // F237: Ephemeral live events and saved AssistantThinking never enter `this.events`
    // and never trigger a full `pushState()` snapshot.
    if (ev.event_type === "TurnStage") {
      if (isTurnStageKind(ev["stage"])) {
        const rawSince =
          typeof ev["since"] === "string"
            ? ev["since"]
            : typeof ev["since_ts"] === "string"
              ? ev["since_ts"]
              : ev.ts;
        const parsedSince = Date.parse(rawSince);
        const stageSinceMs = Number.isFinite(parsedSince) ? parsedSince : Date.now();
        const toolName =
          typeof ev["tool_name"] === "string" && ev["tool_name"]
            ? ev["tool_name"]
            : undefined;
        const requestIndex =
          typeof ev["request_index"] === "number" ? ev["request_index"] : undefined;
        const prev = this.liveTurnState;
        this.liveTurnState = {
          stage: ev["stage"],
          ...(toolName ? { toolName } : {}),
          stageSinceMs,
          ...(requestIndex !== undefined
            ? { requestIndex }
            : prev?.requestIndex !== undefined
              ? { requestIndex: prev.requestIndex }
              : {}),
          text: prev?.text ?? "",
          thinking: prev?.thinking ?? "",
          toolOutputs: prev?.toolOutputs ?? {},
        };
        this.queueLiveUpdate(sid, {
          stage: ev["stage"],
          ...(toolName ? { toolName } : { clearToolName: true }),
          stageSinceMs,
          ...(requestIndex !== undefined ? { requestIndex } : {}),
        });
      }
      return;
    }

    if (ev.event_type === "AssistantTextDelta") {
      const piece = typeof ev["text"] === "string" ? ev["text"] : "";
      const isSnap = Boolean(ev["snapshot"]);
      const requestIndex =
        typeof ev["request_index"] === "number" ? ev["request_index"] : undefined;
      const prev = this.liveTurnState;
      this.liveTurnState = {
        stage: prev?.stage ?? "writing",
        ...(prev?.toolName ? { toolName: prev.toolName } : {}),
        stageSinceMs: prev?.stageSinceMs ?? Date.now(),
        ...(requestIndex !== undefined
          ? { requestIndex }
          : prev?.requestIndex !== undefined
            ? { requestIndex: prev.requestIndex }
            : {}),
        text: isSnap ? piece : `${prev?.text ?? ""}${piece}`,
        thinking: prev?.thinking ?? "",
        toolOutputs: prev?.toolOutputs ?? {},
      };
      this.queueLiveUpdate(sid, {
        ...(isSnap ? { textSnapshot: piece } : { textDelta: piece }),
        ...(requestIndex !== undefined ? { requestIndex } : {}),
      });
      return;
    }

    if (ev.event_type === "LiveTextReset") {
      if (this.liveTurnState) {
        this.liveTurnState = { ...this.liveTurnState, text: "" };
      }
      this.queueLiveUpdate(sid, { textReset: true });
      return;
    }

    if (ev.event_type === "AssistantThinkingDelta") {
      const piece = typeof ev["text"] === "string" ? ev["text"] : "";
      const isSnap = Boolean(ev["snapshot"]);
      const requestIndex =
        typeof ev["request_index"] === "number" ? ev["request_index"] : undefined;
      const prev = this.liveTurnState;
      this.liveTurnState = {
        stage: prev?.stage ?? "thinking",
        ...(prev?.toolName ? { toolName: prev.toolName } : {}),
        stageSinceMs: prev?.stageSinceMs ?? Date.now(),
        ...(requestIndex !== undefined
          ? { requestIndex }
          : prev?.requestIndex !== undefined
            ? { requestIndex: prev.requestIndex }
            : {}),
        text: prev?.text ?? "",
        thinking: isSnap ? piece : `${prev?.thinking ?? ""}${piece}`,
        toolOutputs: prev?.toolOutputs ?? {},
      };
      this.queueLiveUpdate(sid, {
        ...(isSnap ? { thinkingSnapshot: piece } : { thinkingDelta: piece }),
        ...(requestIndex !== undefined ? { requestIndex } : {}),
      });
      return;
    }

    if (ev.event_type === "LiveThinkingReset") {
      if (this.liveTurnState) {
        this.liveTurnState = { ...this.liveTurnState, thinking: "" };
      }
      this.queueLiveUpdate(sid, { thinkingReset: true });
      return;
    }

    if (ev.event_type === "AssistantThinking") {
      if (this.liveTurnState) {
        this.liveTurnState = { ...this.liveTurnState, thinking: "" };
      }
      if (this.pendingLiveUpdate && this.pendingLiveSessionId === sid) {
        delete this.pendingLiveUpdate.thinkingDelta;
        delete this.pendingLiveUpdate.thinkingSnapshot;
        delete this.pendingLiveUpdate.thinkingReset;
      }
      const text = typeof ev["text"] === "string" ? ev["text"] : "";
      if (text.trim()) {
        const entry: SavedThinkingEntry = {
          id: typeof ev["id"] === "number" ? ev["id"] : Date.now(),
          session_id: sid,
          turn_index: typeof ev["turn_index"] === "number" ? ev["turn_index"] : 0,
          after_seq: typeof ev["after_seq"] === "number" ? ev["after_seq"] : 0,
          request_index:
            typeof ev["request_index"] === "number" ? ev["request_index"] : 0,
          text,
          duration_ms: typeof ev["duration_ms"] === "number" ? ev["duration_ms"] : 0,
          ...(ev["partial"] ? { partial: true } : {}),
          ts: ev.ts,
        };
        if (!this.thinking.some((item) => item.id === entry.id)) {
          this.thinking = [...this.thinking, entry];
        }
        if (this.isViewVisible()) {
          this.post({ type: "thinking", sessionId: sid, entry });
        } else if (this.view) {
          this.missedNonLiveWhileHidden = true;
        }
      } else {
        this.queueLiveUpdate(sid, { thinkingReset: true });
      }
      return;
    }

    if (ev.event_type === "ToolOutputDelta") {
      const callId = typeof ev["tool_call_id"] === "string" ? ev["tool_call_id"] : "";
      const piece = typeof ev["text"] === "string" ? ev["text"] : "";
      const isSnap = Boolean(ev["snapshot"]);
      if (
        callId &&
        piece &&
        callId !== "__proto__" &&
        callId !== "constructor" &&
        callId !== "prototype"
      ) {
        const prev = this.liveTurnState;
        const outputMap = new Map<string, string>(Object.entries(prev?.toolOutputs ?? {}));
        outputMap.set(
          callId,
          appendLiveOutputBounded(outputMap.get(callId), piece, isSnap),
        );
        this.liveTurnState = {
          stage: prev?.stage ?? "running_step",
          ...(prev?.toolName ? { toolName: prev.toolName } : { toolName: "run_bash" }),
          stageSinceMs: prev?.stageSinceMs ?? Date.now(),
          ...(prev?.requestIndex !== undefined
            ? { requestIndex: prev.requestIndex }
            : {}),
          text: prev?.text ?? "",
          thinking: prev?.thinking ?? "",
          toolOutputs: Object.fromEntries(outputMap),
        };
        this.queueLiveUpdate(sid, {
          toolOutputs: Object.fromEntries([
            [callId, { text: piece, ...(isSnap ? { snapshot: true } : {}) }],
          ]),
        });
      }
      return;
    }

    const evSeq = (ev as { seq?: unknown }).seq;
    if (
      typeof evSeq === "number" &&
      evSeq > 0 &&
      this.events.some((existing) => (existing as { seq?: unknown }).seq === evSeq)
    ) {
      return;
    }
    if (
      ev.event_type === "ApprovalResolved" &&
      typeof ev["call_id"] === "string" &&
      this.events.some(
        (existing) =>
          existing.event_type === "ApprovalResolved" &&
          existing["call_id"] === ev["call_id"],
      )
    ) {
      // Already optimistically recorded locally; still update pendingApprovals below.
    } else if (ev.event_type !== "QueueUpdated") {
      this.events = [...this.events, ev];
    }

    if (ev.event_type === "AssistantNote") {
      if (this.liveTurnState && this.liveTurnState.text) {
        this.liveTurnState = { ...this.liveTurnState, text: "" };
      }
      if (this.pendingLiveUpdate && this.pendingLiveSessionId === sid) {
        delete this.pendingLiveUpdate.textDelta;
        delete this.pendingLiveUpdate.textSnapshot;
        delete this.pendingLiveUpdate.textReset;
      }
    } else if (
      ev.event_type === "ToolCallFinished" &&
      typeof ev["tool_call_id"] === "string"
    ) {
      const cid = ev["tool_call_id"];
      if (this.liveTurnState?.toolOutputs) {
        const outMap = new Map<string, string>(
          Object.entries(this.liveTurnState.toolOutputs),
        );
        if (outMap.delete(cid)) {
          this.liveTurnState = {
            ...this.liveTurnState,
            toolOutputs: Object.fromEntries(outMap),
          };
        }
      }
      if (this.pendingLiveUpdate?.toolOutputs) {
        const pendingMap = new Map<string, { text: string; snapshot?: boolean }>(
          Object.entries(this.pendingLiveUpdate.toolOutputs),
        );
        if (pendingMap.delete(cid)) {
          this.pendingLiveUpdate.toolOutputs = Object.fromEntries(pendingMap);
        }
      }
    }

    if (isApprovalRequired(ev)) {
      if (!this.pendingApprovals.some((a) => a.call_id === ev.call_id)) {
        this.pendingApprovals = [...this.pendingApprovals, ev];
      }
      if (this.activeSession) {
        this.activeSession = { ...this.activeSession, status: "awaiting_approval" };
      }
      void this.approvalCoordinator.promptForApproval(ev, {
        allowApiAutoApprove: this.allowApiAutoApprove,
        onDecide: (cid, decision) => this.resolveApproval(cid, decision),
      });
    } else if (isQuestionAsked(ev)) {
      this.pendingQuestion = ev;
      if (this.activeSession) {
        this.activeSession = { ...this.activeSession, status: "awaiting_input" };
      }
      if (!this.view || !this.view.visible) {
        const promptLabel =
          ev.kind === "plan_approval"
            ? `Mel has a plan ready for approval: ${ev.question}`
            : `Mel is waiting for your answer: ${ev.question}`;
        void vscode.window
          .showInformationMessage(promptLabel, "Open Mel Panel")
          .then((picked) => {
            if (picked === "Open Mel Panel") {
              if (this.view) {
                this.view.show?.(true);
              } else {
                void vscode.commands.executeCommand("mel.chatView.focus");
              }
            }
          });
      }
    } else if (
      ev.event_type === "QuestionAnswered" ||
      ev.event_type === "QuestionExpired"
    ) {
      const rid = typeof ev["request_id"] === "string" ? ev["request_id"] : "";
      if (this.pendingQuestion?.request_id === rid) {
        this.pendingQuestion = null;
      }
      if (this.activeSession && this.activeSession.status === "awaiting_input") {
        this.activeSession = {
          ...this.activeSession,
          status: ev.event_type === "QuestionExpired" ? "idle" : "running",
        };
      }
    } else if (ev.event_type === "PlanModeChanged") {
      if (this.activeSession) {
        this.activeSession = {
          ...this.activeSession,
          plan_mode: Boolean(ev["active"]),
          ...(typeof ev["permission_mode"] === "string"
            ? { permission_mode: ev["permission_mode"] as PermissionMode }
            : {}),
        };
      }
    } else if (ev.event_type === "ApprovalResolved") {
      const cid = typeof ev["call_id"] === "string" ? ev["call_id"] : "";
      if (cid) {
        this.approvalCoordinator.markResolved(cid);
        this.pendingApprovals = this.pendingApprovals.filter((a) => a.call_id !== cid);
      }
      if (this.activeSession && this.activeSession.status === "awaiting_approval") {
        this.activeSession = {
          ...this.activeSession,
          status: this.pendingApprovals.length > 0 ? "awaiting_approval" : "running",
        };
      }
    } else if (ev.event_type === "QueueUpdated" && Array.isArray(ev["queued"])) {
      if (this.activeSession) {
        this.activeSession = {
          ...this.activeSession,
          queued_prompts: ev["queued"] as SessionInfo["queued_prompts"],
        };
      }
      this.pushState();
      return;
    } else if (ev.event_type === "PendingModelChanged") {
      if (this.activeSession) {
        const pending =
          typeof ev["pending_model_spec"] === "string" ? ev["pending_model_spec"] : null;
        this.activeSession = {
          ...this.activeSession,
          pending_model_spec: pending,
        };
      }
      this.pushState();
      return;
    } else if (ev.event_type === "ModelSwitched" && typeof ev["model_spec"] === "string") {
      if (this.activeSession) {
        this.activeSession = {
          ...this.activeSession,
          model_spec: ev["model_spec"],
          pending_model_spec: null,
        };
      }
    } else if (ev.event_type === "ModelSwitchFailed" && typeof ev["model_spec"] === "string") {
      if (this.activeSession) {
        this.activeSession = {
          ...this.activeSession,
          model_spec: ev["model_spec"],
          pending_model_spec: null,
        };
      }
    } else if (ev.event_type === "SteerQueued") {
      const steerId = typeof ev["steer_id"] === "string" ? ev["steer_id"] : "";
      const text = typeof ev["text"] === "string" ? ev["text"] : "";
      if (this.activeSession && steerId) {
        const existing = this.activeSession.pending_steers ?? [];
        if (!existing.some((s) => s.steer_id === steerId)) {
          this.activeSession = {
            ...this.activeSession,
            pending_steers: [...existing, { steer_id: steerId, text }],
          };
        }
      }
    } else if (ev.event_type === "SteerDelivered") {
      const steerId = typeof ev["steer_id"] === "string" ? ev["steer_id"] : "";
      if (this.activeSession && steerId) {
        this.activeSession = {
          ...this.activeSession,
          pending_steers: (this.activeSession.pending_steers ?? []).filter(
            (s) => s.steer_id !== steerId,
          ),
        };
      }
    } else if (ev.event_type === "TurnStopped") {
      this.clearLiveTurnState(false);
      this.pendingApprovals = [];
      const reason = typeof ev["reason"] === "string" ? ev["reason"] : "";
      if (this.activeSession) {
        this.activeSession = {
          ...this.activeSession,
          status: reason === "steered" || reason === "interrupted" ? "running" : "idle",
          pending_steers: [],
        };
      }
      if (reason === "cancelled") {
        if (this.stopRequestedForSession.has(sid)) {
          const already = this.stopRestoredCount.get(sid) ?? 0;
          const incoming = Array.isArray(ev["returned_messages"])
            ? (ev["returned_messages"] as unknown[]).filter(
                (x): x is string => typeof x === "string",
              )
            : [];
          if (incoming.length > already) {
            this.stopRestoredCount.set(sid, incoming.length);
            this.pushRestoreInput(sid, incoming.slice(already));
          }
        }
      }
    } else if (ev.event_type === "RunError") {
      this.clearLiveTurnState(false);
      this.pendingApprovals = [];
      if (this.activeSession) {
        this.activeSession = {
          ...this.activeSession,
          status: "error",
          pending_steers: [],
        };
      }
      const returned = Array.isArray(ev["returned_messages"])
        ? (ev["returned_messages"] as unknown[]).filter(
            (x): x is string => typeof x === "string",
          )
        : [];
      if (returned.length > 0) {
        this.pushRestoreInput(sid, returned);
      }
    } else if (ev.event_type === "VerifyStarted") {
      if (this.activeSession) {
        this.activeSession = {
          ...this.activeSession,
          status: "running",
        };
      }
    } else if (ev.event_type === "AssistantReply") {
      this.clearLiveTurnState(true);
      this.pendingApprovals = [];
      if (this.activeSession) {
        const hasQueued = (this.activeSession.queued_prompts?.length ?? 0) > 0;
        this.activeSession = {
          ...this.activeSession,
          status: hasQueued ? this.activeSession.status : "idle",
          pending_steers: [],
        };
      }
    }
    if (this.isViewVisible()) {
      this.post({ type: "event", sessionId: sid, event: ev });
    } else if (this.view) {
      this.missedNonLiveWhileHidden = true;
    }
  }

  private async reconnectSessionStream(
    client: MelApiClient,
    sid: string,
    hasActiveTask = false,
  ): Promise<void> {
    this.cancelReconnect();
    this.clearLiveTurnState(false);
    const abort = new AbortController();
    this.reconnectAbort = abort;
    this.reconnectingSessionId = sid;
    this.reconnectingHasActiveTask = hasActiveTask;
    this.pushState();

    const maxAttempts = 60;
    try {
      for (let attempt = 0; attempt < maxAttempts; attempt += 1) {
        const delayMs =
          this.reconnectDelaysMs[
            Math.min(attempt, this.reconnectDelaysMs.length - 1)
          ] ?? 1000;
        const ok = await MelPanelProvider.waitAbortable(delayMs, abort.signal);
        if (!ok || abort.signal.aborted || this.activeSessionId !== sid) {
          return;
        }
        try {
          const info = await client.getSession(sid);
          const [events, thinking] = await Promise.all([
            client.getSessionEvents(sid),
            typeof client.getSessionThinking === "function"
              ? client.getSessionThinking(sid).catch(() => [])
              : Promise.resolve([]),
          ]);
          if (abort.signal.aborted || this.activeSessionId !== sid) {
            return;
          }
          const pending =
            this.pendingSend && this.pendingSend.sessionId === sid
              ? this.pendingSend
              : null;
          if (pending) this.pendingSend = null;

          this.activeSession = info;
          this.events = events;
          this.thinking = thinking;
          this.clearLiveTurnState(false);
          this.readOnly = false;
          this.readOnlyReason = null;
          this.pendingApprovals =
            info.status === "idle" ? [] : findPendingApprovals(events);
          this.pendingQuestion =
            info.status === "idle" ? null : findLastPendingQuestion(events);
          this.upsertSessionList(info);
          this.reconnectingSessionId = null;
          this.reconnectingHasActiveTask = false;
          this.syncChangesView();

          if (pending && !this.didServerReceivePendingSend(pending, events, info)) {
            this.notice = "Message wasn't sent — connection was lost.";
            this.pushState();
            this.pushRestoreInput(sid, [pending.prompt]);
            return;
          }

          this.pushState();
          if (
            MelPanelProvider.isActiveStatus(info.status) &&
            !(this.streaming && this.streamingSessionId === sid)
          ) {
            void this.attachToSessionStream(client, sid);
          }
          return;
        } catch (err) {
          if (err instanceof MelApiError && err.status === 404) {
            if (this.pendingSend?.sessionId === sid) this.pendingSend = null;
            this.reconnectingSessionId = null;
            this.reconnectingHasActiveTask = false;
            this.pushState();
            return;
          }
          this.reconnectingSessionId = sid;
          this.reconnectingHasActiveTask = hasActiveTask;
        }
      }
      const unsent =
        this.pendingSend && this.pendingSend.sessionId === sid ? this.pendingSend : null;
      if (unsent && !unsent.acknowledged) {
        this.pendingSend = null;
        this.notice = "Message wasn't sent — connection was lost.";
        this.pushRestoreInput(sid, [unsent.prompt]);
      }
      if (this.reconnectingSessionId === sid) {
        this.reconnectingSessionId = null;
        this.reconnectingHasActiveTask = false;
        this.pushState();
      }
    } finally {
      if (this.reconnectAbort === abort) {
        this.reconnectAbort = null;
      }
    }
  }

  private async attachToSessionStream(
    client: MelApiClient,
    sid: string,
  ): Promise<void> {
    if (typeof client.streamSessionEvents !== "function") return;
    if (this.streaming && this.streamingSessionId === sid) return;
    this.detachStream();

    const afterSeq = MelPanelProvider.lastEventSeq(this.events);
    this.streaming = true;
    this.streamingSessionId = sid;
    const abort = new AbortController();
    this.streamAbort = abort;

    const runFollow = async (): Promise<void> => {
      let shouldReconnect = false;
      try {
        await client.streamSessionEvents(
          sid,
          afterSeq,
          (ev) => this.handleStreamEvent(sid, ev),
          abort.signal,
        );
      } catch (err) {
        if (!abort.signal.aborted) {
          if (MelPanelProvider.isRetryableStreamError(err)) {
            shouldReconnect = true;
            this.reconnectingSessionId = sid;
            this.reconnectingHasActiveTask = true;
            this.pushState();
          } else {
            const msg = err instanceof Error ? err.message : String(err);
            this.pushError(msg);
          }
        }
      } finally {
        if (this.streamAbort === abort) {
          this.streamAbort = null;
          this.streaming = false;
          this.streamingSessionId = null;
        }
        if (shouldReconnect && !abort.signal.aborted && this.activeSessionId === sid) {
          void this.reconnectSessionStream(client, sid, true);
        } else if (!abort.signal.aborted && this.activeSessionId === sid) {
          this.clearLiveTurnState(false);
          if (
            this.activeSession &&
            MelPanelProvider.isActiveStatus(this.activeSession.status)
          ) {
            const wasStopped = this.stopRequestedForSession.has(sid);
            this.activeSession = {
              ...this.activeSession,
              status: "idle",
              queued_prompts: wasStopped
                ? []
                : (this.activeSession.queued_prompts ?? []).filter(
                    (q) => q.held || q.paused,
                  ),
              pending_steers: [],
            };
          }
          await this.refreshActiveSession(client, sid).catch(() => {});
          this.syncChangesView();
          this.pushState();
        }
      }
    };

    const promise = runFollow();
    this.streamPromise = promise;
    try {
      await promise;
    } finally {
      if (this.streamPromise === promise) {
        this.streamPromise = null;
      }
    }
  }

  private async sendPrompt(prompt: string): Promise<void> {
    const client = await this.requireClient();
    if (!client || this.readOnly) return;
    if (!this.activeSessionId) {
      await this.createSession();
    }
    const sid = this.activeSessionId;
    if (!sid) return;

    this.cancelReconnect();
    this.clearLiveTurnState(false);
    this.pendingSend = {
      sessionId: sid,
      prompt,
      beforeSeq: MelPanelProvider.lastEventSeq(this.events),
      beforeEventCount: this.events.length,
      beforeTurns: this.activeSession?.turns ?? 0,
      acknowledged: false,
    };
    this.streaming = true;
    this.streamingSessionId = sid;
    this.stopRequestedForSession.delete(sid);
    this.stopRestoredCount.delete(sid);
    this.notice = null;
    if (this.activeSession) {
      this.activeSession = { ...this.activeSession, status: "running" };
    }
    this.pushState();

    const abort = new AbortController();
    this.streamAbort = abort;

    const runStream = async (): Promise<void> => {
      let shouldReconnect = false;
      let hasActiveTask = false;
      try {
        await client.streamTurn(
          sid,
          prompt,
          (ev) => {
            if (this.pendingSend && this.pendingSend.sessionId === sid) {
              this.pendingSend.acknowledged = true;
            }
            this.handleStreamEvent(sid, ev);
          },
          abort.signal,
        );
      } catch (err) {
        if (!abort.signal.aborted) {
          if (
            MelPanelProvider.isRetryableStreamError(err) &&
            typeof client.streamSessionEvents === "function"
          ) {
            shouldReconnect = true;
            hasActiveTask = !(
              this.pendingSend &&
              this.pendingSend.sessionId === sid &&
              !this.pendingSend.acknowledged
            );
            this.reconnectingSessionId = sid;
            this.reconnectingHasActiveTask = hasActiveTask;
            this.pushState();
          } else {
            if (this.pendingSend?.sessionId === sid) this.pendingSend = null;
            const msg = err instanceof Error ? err.message : String(err);
            this.pushError(msg);
          }
        }
      } finally {
        if (this.streamAbort === abort) {
          this.streamAbort = null;
          this.streaming = false;
          this.streamingSessionId = null;
        }
        if (shouldReconnect && !abort.signal.aborted && this.activeSessionId === sid) {
          void this.reconnectSessionStream(client, sid, hasActiveTask);
        } else {
          if (this.pendingSend?.sessionId === sid) this.pendingSend = null;
          if (!abort.signal.aborted && this.activeSessionId === sid) {
            this.clearLiveTurnState(false);
            if (this.activeSession && this.activeSession.status === "running") {
              this.activeSession = {
                ...this.activeSession,
                status: "idle",
                queued_prompts: [],
                pending_steers: [],
              };
            }
            await this.refreshActiveSession(client, sid).catch(() => {});
            this.syncChangesView();
            this.pushState();
          }
        }
      }
    };

    const promise = runStream();
    this.streamPromise = promise;
    try {
      await promise;
    } finally {
      if (this.streamPromise === promise) {
        this.streamPromise = null;
      }
    }
  }

  private async queuePrompt(prompt: string): Promise<void> {
    const client = this.serverManager.getClient();
    const sid = this.activeSessionId;
    if (!client || !sid || this.readOnly) return;
    try {
      const res = await client.queuePrompt(sid, prompt);
      if (res.status === "idle") {
        await this.sendPrompt(prompt);
        return;
      }
      if (this.activeSession) {
        this.activeSession = { ...this.activeSession, queued_prompts: res.queued };
      }
      this.pushState();
    } catch (err) {
      this.pushError(err instanceof Error ? err.message : String(err));
      this.pushRestoreInput(sid, [prompt]);
    }
  }

  private async removeQueuedPrompt(queueId: string): Promise<void> {
    const client = this.serverManager.getClient();
    const sid = this.activeSessionId;
    if (!client || !sid || this.readOnly) return;
    try {
      const res = await client.removeQueuedPrompt(sid, queueId);
      if (this.activeSession) {
        this.activeSession = { ...this.activeSession, queued_prompts: res.queued };
      }
      this.pushState();
    } catch (err) {
      this.pushError(err instanceof Error ? err.message : String(err));
    }
  }

  private async editQueuedPrompt(
    queueId: string,
    patch: { prompt?: string; held?: boolean },
    requestId?: number,
  ): Promise<void> {
    const postResult = (ok: boolean) => {
      if (requestId !== undefined) {
        this.view?.webview.postMessage({ type: "queueEditResult", requestId, ok });
      }
    };
    const client = this.serverManager.getClient();
    const sid = this.activeSessionId;
    if (!client || !sid || this.readOnly) {
      postResult(false);
      return;
    }
    try {
      const res = await client.updateQueuedPrompt(sid, queueId, patch);
      if (this.activeSession) {
        this.activeSession = { ...this.activeSession, queued_prompts: res.queued };
      }
      this.pushState();
      postResult(true);
    } catch (err) {
      this.pushError(err instanceof Error ? err.message : String(err));
      postResult(false);
    }
  }

  private async reorderQueuedPrompts(queueIds: string[]): Promise<void> {
    const client = this.serverManager.getClient();
    const sid = this.activeSessionId;
    if (!client || !sid || this.readOnly) return;
    try {
      const res = await client.reorderQueuedPrompts(sid, queueIds);
      if (this.activeSession) {
        this.activeSession = { ...this.activeSession, queued_prompts: res.queued };
      }
      this.pushState();
    } catch (err) {
      this.pushError(err instanceof Error ? err.message : String(err));
    }
  }

  private async sendQueuedPromptNow(queueId: string): Promise<void> {
    const client = this.serverManager.getClient();
    const sid = this.activeSessionId;
    if (!client || !sid || this.readOnly) return;
    try {
      const res = await client.sendQueuedPromptNow(sid, queueId);
      if (this.activeSession) {
        this.activeSession = {
          ...(res.session ? res.session : this.activeSession),
          queued_prompts: res.queued,
          ...(res.pending_steers !== undefined
            ? { pending_steers: res.pending_steers }
            : {}),
        };
      }
      this.pushState();
      if (res.status === "started") {
        void this.attachToSessionStream(client, sid);
      }
    } catch (err) {
      this.pushError(err instanceof Error ? err.message : String(err));
    }
  }

  private async handleListFiles(requestId: number, query: string): Promise<void> {
    const client = this.serverManager.getClient();
    const sid = this.activeSessionId;
    if (!client || !sid || typeof client.listSessionFiles !== "function") {
      this.post({ type: "fileList", requestId, files: [], truncated: false });
      return;
    }
    try {
      const res = await client.listSessionFiles(sid, query, 50);
      this.post({
        type: "fileList",
        requestId,
        files: res.files,
        truncated: res.truncated,
      });
    } catch {
      this.post({ type: "fileList", requestId, files: [], truncated: false });
    }
  }

  private async steerPrompt(prompt: string): Promise<void> {
    const client = this.serverManager.getClient();
    const sid = this.activeSessionId;
    if (!client || !sid || this.readOnly) return;
    try {
      const res = await client.steerSession(sid, prompt);
      if (res.status === "idle") {
        await this.sendPrompt(prompt);
        return;
      }
      if (this.activeSession) {
        this.activeSession = {
          ...this.activeSession,
          ...(res.queued !== undefined ? { queued_prompts: res.queued } : {}),
          ...(res.pending_steers !== undefined
            ? { pending_steers: res.pending_steers }
            : {}),
        };
      }
      this.pushState();
    } catch (err) {
      this.pushError(err instanceof Error ? err.message : String(err));
      this.pushRestoreInput(sid, [prompt]);
    }
  }

  private async interruptPrompt(prompt: string): Promise<void> {
    const client = this.serverManager.getClient();
    const sid = this.activeSessionId;
    if (!client || !sid || this.readOnly) return;
    try {
      const res = await client.interruptSession(sid, prompt);
      if (res.status === "idle") {
        await this.sendPrompt(prompt);
        return;
      }
      if (this.activeSession) {
        const curStatus = this.activeSession.status;
        this.activeSession = {
          ...this.activeSession,
          ...(!this.streaming &&
          curStatus !== "idle" &&
          curStatus !== "error" &&
          res.queued !== undefined
            ? { queued_prompts: res.queued }
            : {}),
          pending_steers: [],
        };
      }
      if (res.returned_steers && res.returned_steers.length > 0) {
        this.pushRestoreInput(sid, res.returned_steers);
      }
      this.pushState();
    } catch (err) {
      this.pushError(err instanceof Error ? err.message : String(err));
      this.pushRestoreInput(sid, [prompt]);
    }
  }

  private async cancelTurn(): Promise<void> {
    const client = this.serverManager.getClient();
    const sid = this.activeSessionId;
    if (!client || !sid) return;
    this.stopRequestedForSession.add(sid);
    this.stopRestoredCount.set(sid, 0);
    this.clearLiveTurnState(true);
    try {
      const res = await client.cancelSession(sid);
      const returned = res.returned_messages ?? [];
      const already = this.stopRestoredCount.get(sid) ?? 0;
      if (this.stopRequestedForSession.has(sid) && returned.length > already) {
        this.stopRestoredCount.set(sid, returned.length);
        this.pushRestoreInput(sid, returned.slice(already));
      }
      if (this.activeSession) {
        this.activeSession = {
          ...this.activeSession,
          queued_prompts: [],
          pending_steers: [],
        };
      }
      this.pushState();
    } catch (err) {
      this.stopRequestedForSession.delete(sid);
      this.stopRestoredCount.delete(sid);
      this.pushError(err instanceof Error ? err.message : String(err));
    }
  }

  private async patchActiveSession(patch: {
    model_spec?: string;
    agent_name?: string;
    permission_mode?: PermissionMode;
    plan_mode?: boolean;
  }): Promise<void> {
    const client = this.serverManager.getClient();
    const sid = this.activeSessionId;
    if (!client || !sid || this.readOnly) return;
    try {
      const updated = await client.patchSession(sid, patch);
      this.activeSession = updated;
      this.upsertSessionList(updated);
      this.pushState();
    } catch (err) {
      this.pushError(err instanceof Error ? err.message : String(err));
    }
  }

  private async runSimpleAction(
    fn: (client: MelApiClient, sessionId: string) => Promise<unknown>,
  ): Promise<void> {
    const client = this.serverManager.getClient();
    const sid = this.activeSessionId;
    if (!client || !sid || this.readOnly) return;
    try {
      await fn(client, sid);
      await this.refreshActiveSession(client, sid);
      this.syncChangesView();
      this.pushState();
    } catch (err) {
      this.pushError(err instanceof Error ? err.message : String(err));
    }
  }

  private async clearTimeline(): Promise<void> {
    const client = this.serverManager.getClient();
    const sid = this.activeSessionId;
    if (!client || !sid || this.readOnly) return;
    // F260: ask before clearing, with the same explanation as F219 in the Web UI.
    const confirmed = await vscode.window.showWarningMessage(
      "Clear this chat?",
      {
        modal: true,
        detail:
          "This removes all messages, steps, saved thinking, and undo checkpoints from this chat. Files already saved on disk are not changed.",
      },
      "Clear chat",
    );
    if (confirmed !== "Clear chat") return;
    try {
      const updated = await client.resetSession(sid);
      this.activeSession = updated;
      this.events = [];
      this.thinking = [];
      this.clearLiveTurnState(false);
      this.pendingApprovals = [];
      this.pendingQuestion = null;
      this.upsertSessionList(updated);
      this.syncChangesView();
      this.pushState();
    } catch (err) {
      this.pushError(err instanceof Error ? err.message : String(err));
    }
  }

  async dispose(): Promise<void> {
    this.unsubscribeServerState?.();
    this.unsubscribeServerState = null;
    this.stopBackgroundReleaseWatcher();
    this.pendingBackgroundReleases.clear();
    this.detachStream();
    await this.releaseActiveSession();
  }
}
