import { createContext, useContext, useSyncExternalStore } from "react";
import { toast } from "sonner";

import * as api from "@/api/client";
import type {
  AgentName,
  ApprovalDecision,
  HarnessEvent,
  PermissionMode,
  Sandbox,
  SavedThinkingEntry,
  SessionInfo,
  TerminalSessionInfo,
} from "@/api/client";
import * as mock from "@/api/mock/engine";
import { applyAppearance, applyTextSize, THEME_STORAGE_KEY } from "@/components/shell/ThemeToggle";
import { writeSendKeyMode } from "@/lib/harness/composerPrefs";
import { appendLiveOutputRaw } from "@/lib/harness/liveOutput";
import { applyEvent } from "@/lib/harness/session";
import { pendingApproval, pendingApprovals, type TimelineEntry } from "@/lib/harness/timeline";

export interface LiveTurnState {
  stage: api.TurnStageKind;
  toolName?: string;
  stageSinceMs: number;
  requestIndex?: number;
  text: string;
  thinking?: string;
  toolOutputs?: Record<string, string>;
}

export type FirstScreenFolderChoice =
  { kind: "none" } | { kind: "folder"; path: string; name: string; isGitRepo: boolean };

export interface FirstScreenDraft {
  draft: string;
  folderChoice: FirstScreenFolderChoice | null;
  folderTouched: boolean;
  useWorktree: boolean;
  worktreeTouched: boolean;
  agentName: AgentName;
  modelSpec: string;
  modelTouched: boolean;
  permissionMode: PermissionMode | null;
  permissionTouched: boolean;
  planMode: boolean;
}

export function emptyFirstScreenDraft(): FirstScreenDraft {
  return {
    draft: "",
    folderChoice: null,
    folderTouched: false,
    useWorktree: false,
    worktreeTouched: false,
    agentName: "build",
    modelSpec: "",
    modelTouched: false,
    permissionMode: null,
    permissionTouched: false,
    planMode: false,
  };
}

export interface HarnessState {
  loaded?: boolean;
  sessions: SessionInfo[];
  terminalSessions?: TerminalSessionInfo[];
  events: Record<string, TimelineEntry[]>;
  thinking?: Record<string, SavedThinkingEntry[]>;
  liveTurnState?: Record<string, LiveTurnState>;
  drafts?: Record<string, string>;
  firstScreenDraft?: FirstScreenDraft;
  lastChatSearch?: { session?: string; new?: boolean };
  serverVersion?: string;
  userSettings?: api.UserSettings;
  settingsSnapshot?: api.SettingsSnapshot | null;
  sandbox: Sandbox;
  useWorktree: boolean;
  permissionMode: PermissionMode;
  autoApprove: boolean;
  traceSummaries: boolean;
  defaultModel: string;
  models: string[];
  unavailableProviders?: Record<string, string>;
  roles?: api.RoleResolutionInfo[];
  fallbackModels?: string[];
  allowApiAutoApprove: boolean;
  serverCapabilities?: api.ServerCapabilities;
  currentWorkspace?: api.WorkspaceEntry | null;
  recentWorkspaces?: api.WorkspaceEntry[];
  workspacePickerSupported?: boolean;
  pendingRestore?: Record<string, { token: string; messages: string[] }>;
  reconnectingSessions?: Record<string, boolean>;
  reconnectingHasActiveTask?: Record<string, boolean>;
  connectionError: string | null;
}

interface PendingSendRecord {
  prompt: string;
  beforeSeq: number;
  beforeEventCount: number;
  beforeTurns: number;
  acknowledged: boolean;
}

const DEFAULT_RECONNECT_DELAYS_MS: readonly number[] = [500, 1000, 2000, 3000];
const MAX_RECONNECT_ATTEMPTS = 60;

function isNonRetryableStreamError(error: unknown): boolean {
  if (error instanceof api.HttpError) {
    return error.status >= 400 && error.status < 500;
  }
  return false;
}

function waitAbortable(ms: number, signal: AbortSignal): Promise<boolean> {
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

const now = () => new Date().toISOString();

function initialState(): HarnessState {
  const mockModels = api.USE_MOCK_DATA
    ? Array.from(new Set(mock.SEED_SESSION_INFOS.map((s) => s.model_spec)))
    : [];
  return {
    loaded: api.USE_MOCK_DATA,
    sessions: api.USE_MOCK_DATA ? mock.SEED_SESSION_INFOS : [],
    terminalSessions: api.USE_MOCK_DATA ? [...mock.SEED_TERMINAL_SESSIONS] : [],
    events: api.USE_MOCK_DATA ? mock.seedEvents() : {},
    thinking: {},
    liveTurnState: {},
    drafts: {},
    firstScreenDraft: emptyFirstScreenDraft(),
    userSettings: {
      appearance: "system",
      text_size: "default",
      send_key: "enter",
      default_model: "",
      default_permission_mode: "supervised",
      default_use_worktree: false,
      default_sandbox: "local",
      trace_summaries: false,
    },
    settingsSnapshot: null,
    sandbox: "local",
    useWorktree: false,
    permissionMode: "supervised",
    autoApprove: false,
    traceSummaries: false,
    defaultModel: mockModels[0] ?? "",
    models: mockModels,
    unavailableProviders: {},
    roles: [],
    fallbackModels: [],
    allowApiAutoApprove: api.USE_MOCK_DATA,
    serverCapabilities: {
      interaction: true,
      plan_mode: true,
      sleep: true,
      steer: true,
      interrupt: true,
      workspaces: true,
      workspace_picker: false,
    },
    currentWorkspace: api.USE_MOCK_DATA
      ? {
          path: mock.WORKSPACE_CONTEXT.workspace,
          name:
            mock.WORKSPACE_CONTEXT.workspace.split("/").filter(Boolean).pop() ??
            mock.WORKSPACE_CONTEXT.workspace,
          is_git_repo: true,
          is_current: true,
          session_count: mock.SEED_SESSION_INFOS.length,
        }
      : null,
    recentWorkspaces: [],
    workspacePickerSupported: false,
    pendingRestore: {},
    reconnectingSessions: {},
    reconnectingHasActiveTask: {},
    connectionError: null,
  };
}

export class HarnessStore {
  private state = initialState();
  private listeners = new Set<() => void>();
  private controllers = new Map<string, AbortController>();
  private activeStreams = new Map<string, Promise<void>>();
  private reconnectControllers = new Map<string, AbortController>();
  private pendingSends = new Map<string, PendingSendRecord>();
  private readonly reconnectDelaysMs: readonly number[];
  private readonly syncPollIntervalMs: number;
  private stopRequestedInWindow = new Set<string>();
  private stopRestoredCount = new Map<string, number>();
  private restoreSeq = 0;
  private started = false;
  private disposed = false;
  private syncingSessions = false;
  private sessionListMutationSeq = 0;
  private inFlightMutations = 0;
  private resyncNeeded = false;
  private loadingSessionEvents = new Set<string>();
  private syncTimer: ReturnType<typeof setInterval> | null = null;
  private onWindowFocus: (() => void) | null = null;
  private onVisibilityChange: (() => void) | null = null;
  private onStorageChange: ((e: StorageEvent) => void) | null = null;

  constructor(options?: { reconnectDelaysMs?: readonly number[]; syncPollIntervalMs?: number }) {
    this.reconnectDelaysMs =
      options?.reconnectDelaysMs && options.reconnectDelaysMs.length > 0
        ? options.reconnectDelaysMs
        : DEFAULT_RECONNECT_DELAYS_MS;
    this.syncPollIntervalMs =
      options?.syncPollIntervalMs !== undefined ? options.syncPollIntervalMs : 3000;
  }

  subscribe = (listener: () => void) => {
    this.listeners.add(listener);
    return () => this.listeners.delete(listener);
  };

  getState = () => this.state;

  private set(update: (state: HarnessState) => HarnessState) {
    this.state = update(this.state);
    this.listeners.forEach((l) => l());
  }

  private updateInfo(id: string, update: (info: SessionInfo) => SessionInfo) {
    this.set((s) => ({
      ...s,
      sessions: s.sessions.map((info) => (info.session_id === id ? update(info) : info)),
    }));
  }

  private setLiveTurn(
    id: string,
    updater: (prev: LiveTurnState | undefined) => LiveTurnState | undefined,
  ) {
    this.set((s) => {
      const curMap = s.liveTurnState ?? {};
      const prev = curMap[id];
      const next = updater(prev);
      if (next === prev) return s;
      const nextMap = { ...curMap };
      if (next === undefined) {
        delete nextMap[id];
      } else {
        nextMap[id] = next;
      }
      return { ...s, liveTurnState: nextMap };
    });
  }

  private clearLiveTurn(id: string) {
    this.setLiveTurn(id, () => undefined);
  }

  private append(id: string, ev: TimelineEntry) {
    this.set((s) => {
      const existing = s.events[id] ?? [];
      const evSeq = (ev as { seq?: unknown }).seq;
      if (
        typeof evSeq === "number" &&
        evSeq > 0 &&
        existing.some((item) => (item as { seq?: unknown }).seq === evSeq)
      ) {
        return s;
      }
      // Clear ephemeral live state atomically when a turn ends, or clear live text when
      // intermediate prose is promoted to a saved AssistantNote (never double-render text).
      let nextLive = s.liveTurnState;
      if (
        ev.event_type === "AssistantReply" ||
        ev.event_type === "RunError" ||
        ev.event_type === "TurnStopped"
      ) {
        if (nextLive && id in nextLive) {
          nextLive = { ...nextLive };
          delete nextLive[id];
        }
      } else if (ev.event_type === "AssistantNote") {
        const curLive = nextLive?.[id];
        if (curLive && curLive.text) {
          nextLive = { ...(nextLive ?? {}), [id]: { ...curLive, text: "" } };
        }
      } else if (ev.event_type === "ToolCallFinished" && ev.tool_call_id) {
        const curLive = nextLive?.[id];
        if (curLive?.toolOutputs && ev.tool_call_id in curLive.toolOutputs) {
          const nextOutputs = { ...curLive.toolOutputs };
          delete nextOutputs[ev.tool_call_id];
          nextLive = { ...(nextLive ?? {}), [id]: { ...curLive, toolOutputs: nextOutputs } };
        }
      }
      if (
        ev.event_type === "ApprovalResolved" &&
        existing.some(
          (item) => item.event_type === "ApprovalResolved" && item.call_id === ev.call_id,
        )
      ) {
        return {
          ...s,
          ...(nextLive !== s.liveTurnState ? { liveTurnState: nextLive } : {}),
          sessions: s.sessions.map((info) =>
            info.session_id === id ? applyEvent(info, ev) : info,
          ),
        };
      }
      return {
        ...s,
        ...(nextLive !== s.liveTurnState ? { liveTurnState: nextLive } : {}),
        sessions: s.sessions.map((info) => (info.session_id === id ? applyEvent(info, ev) : info)),
        events: { ...s.events, [id]: [...existing, ev] },
      };
    });
  }

  private lastEventSeq(events: readonly TimelineEntry[]): number {
    let maxSeq = 0;
    for (const ev of events) {
      const seq = (ev as { seq?: unknown }).seq;
      if (typeof seq === "number" && seq > maxSeq) {
        maxSeq = seq;
      }
    }
    return maxSeq;
  }

  private setReconnecting(id: string, active: boolean, hasActiveTask = false) {
    this.set((s) => {
      const cur = Boolean(s.reconnectingSessions?.[id]);
      const curTask = Boolean(s.reconnectingHasActiveTask?.[id]);
      if (cur === active && (!active || curTask === hasActiveTask)) return s;
      const next = { ...(s.reconnectingSessions ?? {}) };
      const nextTask = { ...(s.reconnectingHasActiveTask ?? {}) };
      if (active) {
        next[id] = true;
        if (hasActiveTask) {
          nextTask[id] = true;
        } else {
          delete nextTask[id];
        }
      } else {
        delete next[id];
        delete nextTask[id];
      }
      return {
        ...s,
        reconnectingSessions: next,
        reconnectingHasActiveTask: nextTask,
      };
    });
  }

  private cancelReconnect(id: string) {
    const ctrl = this.reconnectControllers.get(id);
    if (ctrl) {
      ctrl.abort();
      this.reconnectControllers.delete(id);
    }
    this.setReconnecting(id, false);
  }

  private didServerReceivePendingSend(
    pending: PendingSendRecord,
    loadedEvents: readonly TimelineEntry[],
    latestInfo?: SessionInfo,
  ): boolean {
    if (pending.acknowledged) return true;
    const newEvents = loadedEvents.filter((ev, idx) => {
      const seq = (ev as { seq?: unknown }).seq;
      if (typeof seq === "number" && seq > 0 && pending.beforeSeq > 0) {
        return seq > pending.beforeSeq;
      }
      return idx >= pending.beforeEventCount;
    });
    if (newEvents.some((ev) => ev.event_type === "TurnStarted" && ev.prompt === pending.prompt)) {
      return true;
    }
    if (newEvents.length > 0) return true;
    if (latestInfo && latestInfo.turns > pending.beforeTurns) return true;
    if (
      latestInfo &&
      (latestInfo.status === "running" ||
        latestInfo.status === "awaiting_approval" ||
        latestInfo.status === "awaiting_input")
    ) {
      return true;
    }
    return false;
  }

  private mergeLoadedEvents(
    id: string,
    loadedEvents: readonly TimelineEntry[],
    latestInfo?: SessionInfo,
  ): TimelineEntry[] {
    let mergedResult: TimelineEntry[] = [...loadedEvents];
    this.set((s) => {
      const existing = s.events[id] ?? [];
      const seenSeqs = new Set<number>();
      const seenResolved = new Set<string>();
      const merged: TimelineEntry[] = [];
      const pushUnique = (item: TimelineEntry) => {
        const seq = (item as { seq?: unknown }).seq;
        if (typeof seq === "number" && seq > 0) {
          if (seenSeqs.has(seq)) return;
          seenSeqs.add(seq);
        }
        if (item.event_type === "ApprovalResolved") {
          if (seenResolved.has(item.call_id)) return;
          seenResolved.add(item.call_id);
        }
        merged.push(item);
      };
      for (const item of loadedEvents) pushUnique(item);
      for (const item of existing) {
        const seq = (item as { seq?: unknown }).seq;
        // Preserve any local-only or newer sequenced events not yet in loadedEvents.
        if (typeof seq === "number" && seq > 0) {
          pushUnique(item);
        } else if (item.event_type === "ApprovalResolved") {
          pushUnique(item);
        }
      }
      mergedResult = merged;
      const nextReconnecting = { ...(s.reconnectingSessions ?? {}) };
      delete nextReconnecting[id];
      const nextReconnectingTask = { ...(s.reconnectingHasActiveTask ?? {}) };
      delete nextReconnectingTask[id];
      return {
        ...s,
        connectionError: null,
        reconnectingSessions: nextReconnecting,
        reconnectingHasActiveTask: nextReconnectingTask,
        events: { ...s.events, [id]: merged },
        sessions: latestInfo
          ? s.sessions.map((info) => (info.session_id === id ? latestInfo : info))
          : s.sessions,
      };
    });
    return mergedResult;
  }

  private async reconnectSession(id: string, hasActiveTask = false) {
    this.cancelReconnect(id);
    const reconnectCtrl = new AbortController();
    this.reconnectControllers.set(id, reconnectCtrl);
    this.setReconnecting(id, true, hasActiveTask);

    try {
      for (let attempt = 0; attempt < MAX_RECONNECT_ATTEMPTS; attempt += 1) {
        const delayMs =
          this.reconnectDelaysMs[Math.min(attempt, this.reconnectDelaysMs.length - 1)] ?? 1000;
        const waited = await waitAbortable(delayMs, reconnectCtrl.signal);
        if (!waited || reconnectCtrl.signal.aborted) return;
        if (this.controllers.has(id)) {
          this.setReconnecting(id, false);
          return;
        }
        try {
          const [loadedEvents, loadedThinking, sessionsList] = await Promise.all([
            api.getSessionEvents(id),
            typeof api.getSessionThinking === "function"
              ? api.getSessionThinking(id).catch(() => null)
              : Promise.resolve(null),
            typeof api.listSessions === "function"
              ? api.listSessions().catch(() => null)
              : Promise.resolve(null),
          ]);
          if (reconnectCtrl.signal.aborted) return;
          if (loadedThinking !== null) {
            this.setSessionThinking(id, loadedThinking);
          }
          const latestInfo = sessionsList?.find((s) => s.session_id === id);
          const pending = this.pendingSends.get(id);
          this.pendingSends.delete(id);
          const merged = this.mergeLoadedEvents(id, loadedEvents, latestInfo);
          if (pending && !this.didServerReceivePendingSend(pending, loadedEvents, latestInfo)) {
            this.emitRestore(id, [pending.prompt]);
            toast.error("Message wasn't sent — connection was lost.");
            return;
          }
          const status = latestInfo?.status ?? this.info(id)?.status;
          if (
            status === "running" ||
            status === "awaiting_approval" ||
            status === "awaiting_input"
          ) {
            this.attachLiveStream(id, merged);
          } else if (typeof api.listSessionCheckpoints === "function") {
            void api
              .listSessionCheckpoints(id)
              .then((cps) => {
                this.updateInfo(id, (i) => ({ ...i, checkpoints: cps.map((c) => c.turn) }));
              })
              .catch(() => undefined);
          }
          return;
        } catch (err) {
          if (err instanceof api.HttpError && err.status === 404) {
            this.pendingSends.delete(id);
            this.setReconnecting(id, false);
            return;
          }
          this.setReconnecting(id, true, hasActiveTask);
        }
      }
      const unsent = this.pendingSends.get(id);
      if (unsent && !unsent.acknowledged) {
        this.pendingSends.delete(id);
        this.emitRestore(id, [unsent.prompt]);
        toast.error("Message wasn't sent — connection was lost.");
      }
      this.setReconnecting(id, false);
    } finally {
      if (this.reconnectControllers.get(id) === reconnectCtrl) {
        this.reconnectControllers.delete(id);
      }
    }
  }

  private attachLiveStream(id: string, loadedEvents?: readonly TimelineEntry[]) {
    if (api.USE_MOCK_DATA || this.controllers.has(id)) return;
    if (typeof api.streamSessionEvents !== "function") return;
    this.cancelReconnect(id);
    const baseEvents = loadedEvents ?? this.state.events[id] ?? [];
    const afterSeq = this.lastEventSeq(baseEvents);
    const controller = new AbortController();
    void this.consume(id, api.streamSessionEvents(id, afterSeq, controller.signal), controller);
  }

  private info(id: string) {
    return this.state.sessions.find((s) => s.session_id === id);
  }

  private emitRestore(id: string, messages: readonly string[]) {
    const clean = messages.map((m) => m.trim()).filter(Boolean);
    if (clean.length === 0) return;
    this.restoreSeq += 1;
    const token = `restore-${this.restoreSeq}`;
    this.set((s) => {
      const existing = s.pendingRestore?.[id]?.messages ?? [];
      return {
        ...s,
        pendingRestore: {
          ...(s.pendingRestore ?? {}),
          [id]: { token, messages: [...existing, ...clean] },
        },
      };
    });
  }

  consumeRestore(id: string, token: string) {
    const cur = this.state.pendingRestore?.[id];
    if (!cur || cur.token !== token) return;
    this.set((s) => {
      const next = { ...(s.pendingRestore ?? {}) };
      delete next[id];
      return { ...s, pendingRestore: next };
    });
  }

  /** Runs once in the browser: picks up live sessions (mock) or loads health + sessions + history. */
  start() {
    if (this.started || this.disposed) return;
    this.started = true;
    if (api.USE_MOCK_DATA) {
      for (const info of this.state.sessions) {
        const controller = new AbortController();
        const stream = mock.resumeSeedSession(info.session_id, controller.signal);
        if (stream) void this.consume(info.session_id, stream, controller);
      }
    } else {
      void this.refresh();
      this.setupBackgroundSync();
    }
  }

  /** Clean up window/visibility listeners and polling timer (F154). */
  dispose() {
    this.disposed = true;
    if (this.syncTimer !== null) {
      clearInterval(this.syncTimer);
      this.syncTimer = null;
    }
    if (typeof window !== "undefined" && this.onWindowFocus) {
      window.removeEventListener("focus", this.onWindowFocus);
      this.onWindowFocus = null;
    }
    if (typeof document !== "undefined" && this.onVisibilityChange) {
      document.removeEventListener("visibilitychange", this.onVisibilityChange);
      this.onVisibilityChange = null;
    }
    if (typeof window !== "undefined" && this.onStorageChange) {
      window.removeEventListener("storage", this.onStorageChange);
      this.onStorageChange = null;
    }
  }

  private isTabVisible(): boolean {
    return typeof document === "undefined" || document.visibilityState !== "hidden";
  }

  private setupBackgroundSync() {
    if (typeof window === "undefined") return;
    this.onWindowFocus = () => {
      if (!this.disposed) {
        void this.syncRunningSessions();
        // F266: read only saved settings on focus without probing local Ollama/LM Studio.
        void this.refreshSettings({ probeLocal: false });
      }
    };
    window.addEventListener("focus", this.onWindowFocus);
    this.onStorageChange = (event: StorageEvent) => {
      if (!this.disposed && event.key === "mel.settingsUpdatedAt") {
        void this.refreshSettings({ probeLocal: false });
      }
    };
    window.addEventListener("storage", this.onStorageChange);
    if (typeof document !== "undefined") {
      this.onVisibilityChange = () => {
        if (!this.disposed && this.isTabVisible()) {
          void this.syncRunningSessions();
          void this.refreshSettings({ probeLocal: false });
        }
      };
      document.addEventListener("visibilitychange", this.onVisibilityChange);
    }
    if (this.syncPollIntervalMs > 0) {
      this.syncTimer = setInterval(() => {
        if (!this.disposed && this.isTabVisible()) {
          void this.syncRunningSessions();
        }
      }, this.syncPollIntervalMs);
    }
  }

  private beginSessionMutation() {
    this.sessionListMutationSeq += 1;
    this.inFlightMutations += 1;
  }

  private finishSessionMutation() {
    this.sessionListMutationSeq += 1;
    this.inFlightMutations = Math.max(0, this.inFlightMutations - 1);
    if (this.inFlightMutations === 0 && this.resyncNeeded && !this.disposed) {
      this.resyncNeeded = false;
      void this.syncRunningSessions();
    }
  }

  private markSessionMutated() {
    this.sessionListMutationSeq += 1;
  }

  private setSessionThinking(id: string, entries: SavedThinkingEntry[]) {
    this.set((s) => ({
      ...s,
      thinking: { ...(s.thinking ?? {}), [id]: entries },
    }));
  }

  private appendSavedThinking(id: string, entry: SavedThinkingEntry) {
    this.set((s) => {
      const prevMap = s.thinking ?? {};
      const existing = prevMap[id] ?? [];
      if (entry.id > 0 && existing.some((item) => item.id === entry.id)) {
        const curLive = s.liveTurnState?.[id];
        if (!curLive || !curLive.thinking) return s;
        return {
          ...s,
          liveTurnState: {
            ...(s.liveTurnState ?? {}),
            [id]: { ...curLive, thinking: "" },
          },
        };
      }
      const nextLive = s.liveTurnState?.[id]
        ? {
            ...(s.liveTurnState ?? {}),
            [id]: { ...s.liveTurnState[id]!, thinking: "" },
          }
        : s.liveTurnState;
      return {
        ...s,
        ...(nextLive !== s.liveTurnState ? { liveTurnState: nextLive } : {}),
        thinking: { ...prevMap, [id]: [...existing, entry] },
      };
    });
  }

  private async fetchThinkingSafe(id: string): Promise<SavedThinkingEntry[] | null> {
    if (api.USE_MOCK_DATA || typeof api.getSessionThinking !== "function") return null;
    try {
      return await api.getSessionThinking(id);
    } catch {
      return null;
    }
  }

  /** Ensure a chat's events are loaded (F180: e.g. when opened after being created in another tab). */
  async ensureSessionEventsLoaded(id: string): Promise<void> {
    if (api.USE_MOCK_DATA || this.disposed || !id) return;
    if (this.state.events[id] !== undefined) return;
    if (this.loadingSessionEvents.has(id)) return;
    if (typeof api.getSessionEvents !== "function") return;
    this.loadingSessionEvents.add(id);
    try {
      const [loaded, loadedThinking] = await Promise.all([
        api.getSessionEvents(id),
        this.fetchThinkingSafe(id),
      ]);
      if (this.disposed || !this.info(id)) return;
      this.mergeLoadedEvents(id, loaded);
      if (loadedThinking !== null) {
        this.setSessionThinking(id, loadedThinking);
      }
    } catch {
      // Ignore transient fetch errors; next sync or reopen will retry.
    } finally {
      this.loadingSessionEvents.delete(id);
    }
  }

  /**
   * Lightweight cross-tab sync (F154, F180, F181): checks for tasks started or updated
   * in another tab while this tab is visible, loads events for unseen or changed chats
   * (including pending approvals), attaches live SSE streams to running chats, and
   * ignores stale list responses if a local create/delete/rename/change happened while
   * the request was in flight.
   */
  async syncRunningSessions(): Promise<void> {
    if (api.USE_MOCK_DATA || this.disposed) return;
    if (typeof api.listSessions !== "function") return;
    if (this.syncingSessions) {
      this.resyncNeeded = true;
      return;
    }
    this.syncingSessions = true;
    let shouldRetry = false;
    try {
      const mutationSeqBefore = this.sessionListMutationSeq;
      const serverSessions = await api.listSessions();
      if (this.disposed) return;
      if (this.sessionListMutationSeq !== mutationSeqBefore || this.inFlightMutations > 0) {
        // F181: a chat was created, deleted, renamed, or changed since this request started.
        // Ignore this potentially out-of-date snapshot and ask again.
        shouldRetry = true;
        return;
      }

      const prevById = new Map(this.state.sessions.map((s) => [s.session_id, s]));
      const toAttach: SessionInfo[] = [];
      const toRefreshEvents: SessionInfo[] = [];

      for (const srv of serverSessions) {
        const sid = srv.session_id;
        const alreadyStreaming = this.controllers.has(sid) || this.reconnectControllers.has(sid);
        const srvActive =
          srv.status === "running" ||
          srv.status === "awaiting_approval" ||
          srv.status === "awaiting_input";
        if (srvActive && !alreadyStreaming) {
          toAttach.push(srv);
        } else if (!alreadyStreaming) {
          const prev = prevById.get(sid);
          // F180: also load events for chats whose events were never loaded in this tab.
          const neverLoaded = this.state.events[sid] === undefined;
          if (
            neverLoaded ||
            !prev ||
            prev.turns !== srv.turns ||
            prev.updated_at !== srv.updated_at ||
            prev.status !== srv.status
          ) {
            toRefreshEvents.push(srv);
          }
        }
      }

      this.set((s) => ({
        ...s,
        sessions: serverSessions.map((srv) => {
          const cur = s.sessions.find((item) => item.session_id === srv.session_id);
          if (cur && this.controllers.has(srv.session_id)) {
            const qp = cur.queued_prompts ?? srv.queued_prompts;
            const ps = cur.pending_steers ?? srv.pending_steers;
            return {
              ...srv,
              status: cur.status,
              ...(qp !== undefined ? { queued_prompts: qp } : {}),
              ...(ps !== undefined ? { pending_steers: ps } : {}),
            };
          }
          return srv;
        }),
      }));

      for (const srv of toAttach) {
        if (this.disposed || this.controllers.has(srv.session_id) || !this.info(srv.session_id)) {
          continue;
        }
        try {
          const [loaded, loadedThinking] = await Promise.all([
            api.getSessionEvents(srv.session_id),
            this.fetchThinkingSafe(srv.session_id),
          ]);
          if (this.disposed || this.controllers.has(srv.session_id) || !this.info(srv.session_id)) {
            continue;
          }
          const latestInfo = this.sessionListMutationSeq === mutationSeqBefore ? srv : undefined;
          const merged = this.mergeLoadedEvents(srv.session_id, loaded, latestInfo);
          if (loadedThinking !== null) this.setSessionThinking(srv.session_id, loadedThinking);
          this.attachLiveStream(srv.session_id, merged);
        } catch {
          // Ignore transient fetch errors; next poll/focus will retry.
        }
      }

      for (const srv of toRefreshEvents) {
        if (this.disposed || this.controllers.has(srv.session_id) || !this.info(srv.session_id)) {
          continue;
        }
        try {
          const [loaded, loadedThinking] = await Promise.all([
            api.getSessionEvents(srv.session_id),
            this.fetchThinkingSafe(srv.session_id),
          ]);
          if (this.disposed || this.controllers.has(srv.session_id) || !this.info(srv.session_id)) {
            continue;
          }
          const latestInfo = this.sessionListMutationSeq === mutationSeqBefore ? srv : undefined;
          this.mergeLoadedEvents(srv.session_id, loaded, latestInfo);
          if (loadedThinking !== null) this.setSessionThinking(srv.session_id, loadedThinking);
        } catch {
          // Ignore transient errors.
        }
      }
    } catch {
      // Ignore transient poll errors; full refresh handles connection banners.
    } finally {
      this.syncingSessions = false;
      if ((shouldRetry || this.resyncNeeded) && !this.disposed) {
        if (this.inFlightMutations === 0) {
          this.resyncNeeded = false;
          void this.syncRunningSessions();
        } else {
          this.resyncNeeded = true;
        }
      }
    }
  }

  private applySettingsSnapshot(
    snap: api.SettingsSnapshot,
    options?: { fromExplicitUpdate?: boolean },
  ) {
    // F269: when no settings.json exists yet, take over the browser's existing light/dark
    // choice once so Dark mode from v0.14.0 isn't lost on the first changed setting.
    let effectiveAppearance: api.AppearanceMode = snap.settings.appearance;
    if (!snap.existed && !options?.fromExplicitUpdate) {
      try {
        const storedTheme =
          typeof window !== "undefined" ? window.localStorage?.getItem(THEME_STORAGE_KEY) : null;
        if (storedTheme === "dark" || storedTheme === "light") {
          effectiveAppearance = storedTheme;
        }
      } catch {
        // ignore storage errors
      }
    }
    const us: api.UserSettings = {
      ...snap.settings,
      appearance: effectiveAppearance,
    };
    if (typeof document !== "undefined") {
      applyTextSize(us.text_size, true);
      if (options?.fromExplicitUpdate || snap.existed) {
        applyAppearance(us.appearance, true);
      }
    }
    writeSendKeyMode(us.send_key);
    this.set((s) => ({
      ...s,
      userSettings: us,
      settingsSnapshot: snap,
      sandbox: us.default_sandbox,
      useWorktree: us.default_sandbox === "docker" ? false : us.default_use_worktree,
      permissionMode: us.default_permission_mode,
      autoApprove: false,
      traceSummaries: us.trace_summaries,
      ...(snap.effective_default_model !== undefined
        ? { defaultModel: snap.effective_default_model }
        : us.default_model
          ? { defaultModel: us.default_model }
          : {}),
      ...(Array.isArray(snap.models) && snap.models.length > 0 ? { models: snap.models } : {}),
      unavailableProviders: snap.unavailable_providers ?? s.unavailableProviders,
      allowApiAutoApprove: snap.allow_api_auto_approve,
    }));
  }

  setLastChatSearch(search: { session?: string; new?: boolean }) {
    const prev = this.state.lastChatSearch;
    if (prev?.session === search.session && Boolean(prev?.new) === Boolean(search.new)) {
      return;
    }
    this.set((s) => ({ ...s, lastChatSearch: search }));
  }

  async refreshSettings(options?: { probeLocal?: boolean }): Promise<api.SettingsSnapshot | null> {
    if (api.USE_MOCK_DATA) return this.state.settingsSnapshot ?? null;
    try {
      const snap = await api.getUserSettings(options);
      this.applySettingsSnapshot(snap);
      return snap;
    } catch {
      return null;
    }
  }

  async updateUserSettings(patch: Partial<api.UserSettings>): Promise<api.SettingsSnapshot | null> {
    if ((patch.default_permission_mode as string | undefined) === "full_access") {
      toast.error("Full access cannot be saved as a default permission level.");
      return null;
    }
    // F269: if no settings.json exists yet and the user didn't explicitly change appearance,
    // carry over the browser's migrated light/dark choice into the first saved settings file.
    let finalPatch = patch;
    if (
      this.state.settingsSnapshot?.existed === false &&
      patch.appearance === undefined &&
      (this.state.userSettings?.appearance === "dark" ||
        this.state.userSettings?.appearance === "light")
    ) {
      finalPatch = { appearance: this.state.userSettings.appearance, ...patch };
    }
    try {
      const snap = await api.patchUserSettings(finalPatch);
      this.applySettingsSnapshot(snap, { fromExplicitUpdate: true });
      try {
        window.localStorage?.setItem("mel.settingsUpdatedAt", String(Date.now()));
      } catch {
        // ignore storage errors
      }
      return snap;
    } catch (error) {
      const msg = api.extractApiErrorMessage(error, "Could not save settings");
      toast.error(msg);
      return null;
    }
  }

  async updateRoleModels(
    roles: Record<string, string | string[] | null>,
  ): Promise<api.SettingsSnapshot | null> {
    try {
      const snap = await api.patchUserRoleModels(roles);
      this.applySettingsSnapshot(snap);
      return snap;
    } catch (error) {
      const msg = api.extractApiErrorMessage(error, "Could not update role models");
      toast.error(msg);
      return null;
    }
  }

  async saveSettingsKeys(req: api.ProviderSettingsUpdate): Promise<api.SettingsSnapshot | null> {
    try {
      const snap = await api.saveSettingsKeys(req);
      this.applySettingsSnapshot(snap);
      return snap;
    } catch (error) {
      const msg = api.extractApiErrorMessage(error, "Could not save keys");
      toast.error(msg);
      return null;
    }
  }

  async refresh() {
    if (api.USE_MOCK_DATA) return;
    try {
      const [health, sessions, terminalSessions, recentWs, settingsSnap] = await Promise.all([
        api.getHealth(),
        api.listSessions(),
        api.listTerminalSessions().catch(() => [] as TerminalSessionInfo[]),
        api.getRecentWorkspaces().catch(() => null),
        api.getUserSettings({ probeLocal: false }).catch(() => null),
      ]);
      const historyEntries = await Promise.all(
        sessions.map(
          async (s) =>
            [
              s.session_id,
              await api.getSessionEvents(s.session_id),
              await this.fetchThinkingSafe(s.session_id),
            ] as const,
        ),
      );
      const eventsMap: Record<string, TimelineEntry[]> = {};
      const thinkingMap: Record<string, SavedThinkingEntry[]> = {};
      for (const [sid, evs, thinks] of historyEntries) {
        eventsMap[sid] = evs;
        if (thinks !== null) thinkingMap[sid] = thinks;
      }
      const fallbackCurrent: api.WorkspaceEntry | null = health.workspace_root
        ? {
            path: health.workspace_root,
            name: health.workspace_root.split("/").filter(Boolean).pop() ?? health.workspace_root,
            is_git_repo: Boolean(health.workspace_is_git),
            is_current: true,
            session_count: 0,
          }
        : null;
      this.set((s) => ({
        ...s,
        loaded: true,
        ...(health.version ? { serverVersion: health.version } : {}),
        sessions,
        terminalSessions,
        events: { ...s.events, ...eventsMap },
        thinking: { ...(s.thinking ?? {}), ...thinkingMap },
        defaultModel: health.default_model || s.defaultModel,
        models: Array.isArray(health.models)
          ? health.models
          : health.default_model
            ? [health.default_model]
            : s.models,
        unavailableProviders: health.unavailable_providers ?? {},
        roles: health.roles ?? s.roles ?? [],
        fallbackModels: health.fallback ?? s.fallbackModels ?? [],
        allowApiAutoApprove: health.allow_api_auto_approve,
        serverCapabilities: health.capabilities ?? {
          interaction: false,
          plan_mode: false,
          sleep: false,
          steer: false,
          interrupt: false,
          workspaces: false,
          workspace_picker: false,
          detached_turns: false,
        },
        currentWorkspace: recentWs ? recentWs.current : fallbackCurrent,
        recentWorkspaces: recentWs ? recentWs.recent : (s.recentWorkspaces ?? []),
        workspacePickerSupported: recentWs
          ? recentWs.picker_supported
          : Boolean(health.capabilities?.workspace_picker),
        permissionMode:
          !health.allow_api_auto_approve && s.permissionMode === "full_access"
            ? "supervised"
            : s.permissionMode,
        autoApprove: health.allow_api_auto_approve ? s.autoApprove : false,
        connectionError: null,
      }));
      if (settingsSnap) {
        this.applySettingsSnapshot(settingsSnap);
      }
      // Re-attach live SSE streams for any server-owned turns still active after reload (F146).
      if (health.capabilities?.detached_turns) {
        for (const sess of sessions) {
          if (
            sess.status === "running" ||
            sess.status === "awaiting_approval" ||
            sess.status === "awaiting_input"
          ) {
            this.attachLiveStream(sess.session_id, eventsMap[sess.session_id]);
          }
        }
      }
    } catch (error) {
      const msg = error instanceof Error ? error.message : "Unable to reach engine";
      this.set((s) => ({ ...s, loaded: true, connectionError: msg }));
    }
  }

  private async consume(
    id: string,
    stream: AsyncGenerator<HarnessEvent>,
    controller: AbortController,
  ) {
    this.controllers.set(id, controller);
    let shouldReconnect = false;
    let reconnectHasActiveTask = false;
    const run = (async () => {
      try {
        for await (const ev of stream) {
          const pending = this.pendingSends.get(id);
          if (pending) {
            pending.acknowledged = true;
            this.pendingSends.delete(id);
          }
          if (this.state.reconnectingSessions?.[id]) {
            this.setReconnecting(id, false);
          }
          if (ev.event_type === "QueueUpdated") {
            this.updateInfo(id, (i) => ({ ...i, queued_prompts: ev.queued }));
            continue;
          }
          if (ev.event_type === "PendingModelChanged") {
            this.updateInfo(id, (i) => ({ ...i, pending_model_spec: ev.pending_model_spec }));
            continue;
          }
          // Ephemeral live-streaming events: never persisted into s.events[id].
          if (ev.event_type === "TurnStage") {
            const parsedSince = Date.parse(ev.since || ev.since_ts || ev.ts);
            const stageSinceMs = Number.isFinite(parsedSince) ? parsedSince : Date.now();
            this.setLiveTurn(id, (prev) => ({
              stage: ev.stage,
              ...(ev.tool_name ? { toolName: ev.tool_name } : {}),
              stageSinceMs,
              ...(ev.request_index !== undefined
                ? { requestIndex: ev.request_index }
                : prev?.requestIndex !== undefined
                  ? { requestIndex: prev.requestIndex }
                  : {}),
              text: prev?.text ?? "",
              thinking: prev?.thinking ?? "",
              toolOutputs: prev?.toolOutputs ?? {},
            }));
            continue;
          }
          if (ev.event_type === "AssistantTextDelta") {
            this.setLiveTurn(id, (prev) => ({
              stage: prev?.stage ?? "writing",
              ...(prev?.toolName ? { toolName: prev.toolName } : {}),
              stageSinceMs: prev?.stageSinceMs ?? Date.now(),
              ...(ev.request_index !== undefined
                ? { requestIndex: ev.request_index }
                : prev?.requestIndex !== undefined
                  ? { requestIndex: prev.requestIndex }
                  : {}),
              text: ev.snapshot ? ev.text : `${prev?.text ?? ""}${ev.text}`,
              thinking: prev?.thinking ?? "",
              toolOutputs: prev?.toolOutputs ?? {},
            }));
            continue;
          }
          if (ev.event_type === "LiveTextReset") {
            this.setLiveTurn(id, (prev) => (prev ? { ...prev, text: "" } : undefined));
            continue;
          }
          if (ev.event_type === "AssistantThinkingDelta") {
            this.setLiveTurn(id, (prev) => ({
              stage: prev?.stage ?? "thinking",
              ...(prev?.toolName ? { toolName: prev.toolName } : {}),
              stageSinceMs: prev?.stageSinceMs ?? Date.now(),
              ...(ev.request_index !== undefined
                ? { requestIndex: ev.request_index }
                : prev?.requestIndex !== undefined
                  ? { requestIndex: prev.requestIndex }
                  : {}),
              text: prev?.text ?? "",
              thinking: ev.snapshot ? ev.text : `${prev?.thinking ?? ""}${ev.text}`,
              toolOutputs: prev?.toolOutputs ?? {},
            }));
            continue;
          }
          if (ev.event_type === "LiveThinkingReset") {
            this.setLiveTurn(id, (prev) => (prev ? { ...prev, thinking: "" } : undefined));
            continue;
          }
          if (ev.event_type === "AssistantThinking") {
            if (ev.text && ev.text.trim()) {
              this.appendSavedThinking(id, {
                id: ev.id ?? Date.now(),
                session_id: id,
                turn_index: ev.turn_index ?? 0,
                after_seq: ev.after_seq ?? 0,
                request_index: ev.request_index ?? 0,
                text: ev.text,
                duration_ms: ev.duration_ms ?? 0,
                ...(ev.partial ? { partial: true } : {}),
                ts: ev.ts,
              });
            } else {
              this.setLiveTurn(id, (prev) => (prev ? { ...prev, thinking: "" } : undefined));
            }
            continue;
          }
          if (ev.event_type === "ToolOutputDelta") {
            const callId = ev.tool_call_id;
            if (callId && ev.text) {
              this.setLiveTurn(id, (prev) => ({
                stage: prev?.stage ?? "running_step",
                ...(prev?.toolName ? { toolName: prev.toolName } : { toolName: "run_bash" }),
                stageSinceMs: prev?.stageSinceMs ?? Date.now(),
                ...(prev?.requestIndex !== undefined ? { requestIndex: prev.requestIndex } : {}),
                text: prev?.text ?? "",
                thinking: prev?.thinking ?? "",
                toolOutputs: {
                  ...(prev?.toolOutputs ?? {}),
                  [callId]: appendLiveOutputRaw(
                    prev?.toolOutputs?.[callId],
                    ev.text,
                    Boolean(ev.snapshot),
                  ),
                },
              }));
            }
            continue;
          }
          if (ev.event_type === "TurnStopped" && ev.reason === "cancelled") {
            if (this.stopRequestedInWindow.has(id)) {
              const already = this.stopRestoredCount.get(id) ?? 0;
              const incoming = ev.returned_messages ?? [];
              if (incoming.length > already) {
                this.stopRestoredCount.set(id, incoming.length);
                this.emitRestore(id, incoming.slice(already));
              }
            }
          }
          if (
            ev.event_type === "RunError" &&
            ev.returned_messages &&
            ev.returned_messages.length > 0
          ) {
            this.emitRestore(id, ev.returned_messages);
          }
          if (ev.event_type === "ModelSwitch") {
            this.updateInfo(id, (i) => ({
              ...i,
              model_spec: ev.to_model,
              pending_model_spec: null,
            }));
          }
          if (ev.event_type === "ModelSwitched") {
            this.updateInfo(id, (i) => ({
              ...i,
              model_spec: ev.model_spec,
              pending_model_spec: null,
            }));
          }
          if (ev.event_type === "ModelSwitchFailed") {
            this.updateInfo(id, (i) => ({
              ...i,
              model_spec: ev.model_spec,
              pending_model_spec: null,
            }));
          }
          if (ev.event_type === "ProviderUnavailable") {
            this.set((s) => ({
              ...s,
              models: s.models.filter((m) => !m.startsWith(`${ev.provider}:`)),
              unavailableProviders: {
                ...(s.unavailableProviders ?? {}),
                [ev.provider]: ev.reason,
              },
            }));
            if (!api.USE_MOCK_DATA) {
              void api
                .getHealth()
                .then((h) => {
                  this.set((s) => ({
                    ...s,
                    models: h.models ?? s.models,
                    unavailableProviders: h.unavailable_providers ?? {},
                  }));
                })
                .catch(() => undefined);
            }
          }
          this.append(id, ev);
        }
      } catch (error) {
        if (controller.signal.aborted) {
          // Only mock mode uses local abort as Stop; on a real server, closing a
          // client stream never stops the server-owned turn (F146).
          if (api.USE_MOCK_DATA) {
            this.append(id, { event_type: "TurnStopped", ts: now() });
          }
        } else if (!api.USE_MOCK_DATA && !isNonRetryableStreamError(error)) {
          // Network drop (e.g. Firefox "Error in input stream"): the server-owned turn
          // and any pending approvals stay alive; show "Reconnecting…" and re-attach
          // instead of appending a fake "Run failed" error (F146).
          shouldReconnect = true;
          const pending = this.pendingSends.get(id);
          reconnectHasActiveTask = !(pending && !pending.acknowledged);
          this.setReconnecting(id, true, reconnectHasActiveTask);
        } else {
          const pending = this.pendingSends.get(id);
          this.pendingSends.delete(id);
          if (
            pending &&
            !pending.acknowledged &&
            error instanceof api.HttpError &&
            error.status === 409
          ) {
            toast.error(api.extractApiErrorMessage(error, "Please wait a moment and try again."));
            this.emitRestore(id, [pending.prompt]);
          } else {
            this.append(id, {
              event_type: "RunError",
              ts: now(),
              message: `runtime_error: ${error instanceof Error ? error.message : "stream failed"}`,
              input_tokens: 0,
              output_tokens: 0,
              cache_read_tokens: 0,
              requests: 0,
            });
          }
        }
      } finally {
        if (this.controllers.get(id) === controller) this.controllers.delete(id);
        if (shouldReconnect) {
          void this.reconnectSession(id, reconnectHasActiveTask);
        } else {
          this.pendingSends.delete(id);
          if (!controller.signal.aborted || api.USE_MOCK_DATA) {
            this.clearLiveTurn(id);
            const wasStopped = this.stopRequestedInWindow.has(id);
            this.updateInfo(id, (i) => ({
              ...i,
              status:
                i.status === "running" ||
                i.status === "awaiting_approval" ||
                i.status === "awaiting_input"
                  ? "idle"
                  : i.status,
              queued_prompts: wasStopped
                ? []
                : (i.queued_prompts ?? []).filter((q) => q.held || q.paused),
              pending_steers: [],
            }));
          }
          if (!api.USE_MOCK_DATA && !controller.signal.aborted) {
            if (typeof api.listSessionCheckpoints === "function") {
              const maybeCps = api.listSessionCheckpoints(id);
              if (maybeCps && typeof maybeCps.then === "function") {
                void maybeCps
                  .then((cps) => {
                    if (!Array.isArray(cps)) return;
                    this.updateInfo(id, (i) => ({ ...i, checkpoints: cps.map((c) => c.turn) }));
                  })
                  .catch(() => undefined);
              }
            }
            // F156: refresh authoritative session details (including turn count & usage)
            // when the stream ends so reloads during a turn always show the exact count.
            if (typeof api.listSessions === "function") {
              const maybeList = api.listSessions();
              if (maybeList && typeof maybeList.then === "function") {
                void maybeList
                  .then((list) => {
                    if (!Array.isArray(list)) return;
                    const fresh = list.find((item) => item.session_id === id);
                    if (!fresh) return;
                    this.updateInfo(id, (cur) => {
                      const cps = fresh.checkpoints ?? cur.checkpoints;
                      return {
                        ...fresh,
                        status: cur.status,
                        ...(cps !== undefined ? { checkpoints: cps } : {}),
                      };
                    });
                  })
                  .catch(() => undefined);
              }
            }
          }
        }
      }
    })();
    this.activeStreams.set(id, run);
    try {
      await run;
    } finally {
      if (this.activeStreams.get(id) === run) this.activeStreams.delete(id);
    }
  }

  isBusy(id: string) {
    return this.controllers.has(id) || Boolean(this.state.reconnectingSessions?.[id]);
  }

  async refreshWorkspaces(): Promise<void> {
    if (api.USE_MOCK_DATA) return;
    try {
      const recentWs = await api.getRecentWorkspaces();
      this.set((s) => ({
        ...s,
        currentWorkspace: recentWs.current,
        recentWorkspaces: recentWs.recent,
        workspacePickerSupported: recentWs.picker_supported,
      }));
    } catch {
      // Ignore on older servers that don't expose /api/workspaces/recent
    }
  }

  setSessionDraft(id: string, value: string): void {
    this.set((s) => ({
      ...s,
      drafts: { ...(s.drafts ?? {}), [id]: value },
    }));
  }

  updateFirstScreenDraft(patch: Partial<FirstScreenDraft>): void {
    this.set((s) => ({
      ...s,
      firstScreenDraft: { ...(s.firstScreenDraft ?? emptyFirstScreenDraft()), ...patch },
    }));
  }

  clearFirstScreenDraft(): void {
    this.set((s) => ({
      ...s,
      firstScreenDraft: emptyFirstScreenDraft(),
    }));
  }

  async createSession(opts?: {
    agent_name?: AgentName;
    model_spec?: string;
    permission_mode?: PermissionMode;
    workspace_root?: string;
    no_workspace?: boolean;
    use_worktree?: boolean;
    plan_mode?: boolean;
    throwOnError?: boolean;
  }): Promise<SessionInfo | null> {
    this.beginSessionMutation();
    try {
      const requestedMode = opts?.permission_mode ?? this.state.permissionMode;
      const effectiveMode: PermissionMode =
        requestedMode === "full_access" && !this.state.allowApiAutoApprove
          ? "supervised"
          : requestedMode;
      const isNoWorkspace = Boolean(opts?.no_workspace);
      const requestedWorktree = isNoWorkspace
        ? false
        : opts?.use_worktree !== undefined
          ? opts.use_worktree
          : this.state.useWorktree;
      // Only send model_spec when explicitly chosen by the caller (e.g. picked on the
      // FirstScreen). Otherwise let the server resolve it fresh using the precedence order:
      // project main -> Settings default -> --model -> user config main -> auto.
      const explicitModel = opts?.model_spec?.trim() || "";
      const info = await api.createSession({
        agent_name: opts?.agent_name ?? "build",
        ...(explicitModel ? { model_spec: explicitModel } : {}),
        ...(isNoWorkspace
          ? { no_workspace: true }
          : opts?.workspace_root
            ? { workspace_root: opts.workspace_root }
            : {}),
        sandbox: this.state.sandbox,
        use_worktree: this.state.sandbox === "docker" ? false : requestedWorktree,
        permission_mode: effectiveMode,
        auto_approve: effectiveMode === "full_access",
        ...(opts?.plan_mode ? { plan_mode: true } : {}),
        trace_summaries: this.state.traceSummaries,
      });
      const initialEvents: TimelineEntry[] = info.worktree_note
        ? [
            {
              event_type: "MelNote",
              ts: info.created_at ?? new Date().toISOString(),
              message: info.worktree_note,
            },
          ]
        : [];
      this.set((s) => ({
        ...s,
        connectionError: null,
        sessions: [info, ...s.sessions.filter((i) => i.session_id !== info.session_id)],
        events: { ...s.events, [info.session_id]: initialEvents },
      }));
      void this.refreshWorkspaces();
      return info;
    } catch (error) {
      const msg = api.extractApiErrorMessage(error, "Failed to create session");
      if (opts?.throwOnError) {
        throw new Error(msg);
      }
      toast.error(msg);
      return null;
    } finally {
      this.finishSessionMutation();
    }
  }

  async attachWorkspace(
    id: string,
    opts: {
      workspace_root: string;
      use_worktree?: boolean;
      throwOnError?: boolean;
    },
  ): Promise<SessionInfo | null> {
    this.beginSessionMutation();
    try {
      const updated = await api.attachSessionWorkspace(id, {
        workspace_root: opts.workspace_root,
        use_worktree: Boolean(opts.use_worktree),
      });
      const latestEvents = api.USE_MOCK_DATA
        ? (this.state.events[id] ?? [])
        : await api.getSessionEvents(id).catch(() => this.state.events[id] ?? []);
      this.set((s) => ({
        ...s,
        sessions: s.sessions.map((item) => (item.session_id === id ? updated : item)),
        events: { ...s.events, [id]: latestEvents },
      }));
      void this.refreshWorkspaces();
      return updated;
    } catch (error) {
      const msg = api.extractApiErrorMessage(error, "Could not attach folder");
      if (opts.throwOnError) {
        throw new Error(msg);
      }
      toast.error(msg);
      return null;
    } finally {
      this.finishSessionMutation();
    }
  }

  async openTerminalSession(terminalSessionId: string): Promise<SessionInfo | null> {
    this.beginSessionMutation();
    try {
      const info = await api.openTerminalSession(terminalSessionId);
      const loadedEvents = api.USE_MOCK_DATA
        ? []
        : await api.getSessionEvents(info.session_id).catch(() => [] as HarnessEvent[]);
      this.set((s) => ({
        ...s,
        connectionError: null,
        sessions: [info, ...s.sessions.filter((item) => item.session_id !== info.session_id)],
        events: { ...s.events, [info.session_id]: loadedEvents },
      }));
      return info;
    } catch (error) {
      const msg = error instanceof Error ? error.message : "Failed to open terminal session";
      toast.error(msg);
      return null;
    } finally {
      this.finishSessionMutation();
    }
  }

  async deleteTerminalSession(terminalSessionId: string): Promise<boolean> {
    try {
      await api.deleteTerminalSession(terminalSessionId);
      this.set((s) => ({
        ...s,
        terminalSessions: (s.terminalSessions ?? []).filter(
          (item) => item.session_id !== terminalSessionId,
        ),
      }));
      return true;
    } catch (error) {
      const msg = error instanceof Error ? error.message : "Failed to delete terminal session";
      toast.error(msg);
      return false;
    }
  }

  sendPrompt(id: string, prompt: string) {
    const info = this.info(id);
    const text = prompt.trim();
    if (!info || !text || this.isBusy(id)) return;
    this.markSessionMutated();
    this.stopRequestedInWindow.delete(id);
    this.stopRestoredCount.delete(id);
    const ts = now();
    const shouldAutoTitle =
      info.turns === 0 &&
      !info.title_user_set &&
      info.title === "New session" &&
      !["/verify", "/todos", "/checks", "/budget", "/plan"].some((cmd) => text.startsWith(cmd));
    const autoTitle = shouldAutoTitle
      ? api.normalizeSessionTitle(
          (text.split("\n").find((l) => l.trim() && !l.trim().startsWith("!PIN")) ?? text).slice(
            0,
            80,
          ),
        )
      : null;
    this.set((s) => {
      const target = s.sessions.find((i) => i.session_id === id);
      if (!target) return s;
      const updated: SessionInfo = {
        ...target,
        ...(autoTitle ? { title: autoTitle } : {}),
        updated_at: ts,
      };
      return {
        ...s,
        sessions: [updated, ...s.sessions.filter((i) => i.session_id !== id)],
      };
    });
    const beforeEvents = this.state.events[id] ?? [];
    this.pendingSends.set(id, {
      prompt: text,
      beforeSeq: this.lastEventSeq(beforeEvents),
      beforeEventCount: beforeEvents.length,
      beforeTurns: info.turns,
      acknowledged: false,
    });
    const controller = new AbortController();
    void this.consume(id, api.streamTurn(id, text, controller.signal), controller);
  }

  async renameSession(id: string, rawTitle: string): Promise<boolean> {
    const info = this.info(id);
    const cleaned = api.normalizeSessionTitle(rawTitle);
    if (!info || !cleaned) return false;
    if (cleaned === info.title && info.title_user_set) return true;
    this.beginSessionMutation();
    try {
      await api.patchSession(id, { title: cleaned });
      this.set((s) => {
        const target = s.sessions.find((i) => i.session_id === id);
        if (!target) return s;
        // F144: renaming keeps the chat's position and updated_at unchanged.
        const updated: SessionInfo = {
          ...target,
          title: cleaned,
          title_user_set: true,
        };
        return {
          ...s,
          sessions: s.sessions.map((i) => (i.session_id === id ? updated : i)),
        };
      });
      return true;
    } catch (error) {
      const msg = error instanceof Error ? error.message : "Cannot rename session";
      toast.error(msg);
      return false;
    } finally {
      this.finishSessionMutation();
    }
  }

  private isSessionActive(id: string): boolean {
    if (this.isBusy(id)) return true;
    const info = this.info(id);
    return (
      info?.status === "running" ||
      info?.status === "awaiting_approval" ||
      info?.status === "awaiting_input"
    );
  }

  async queuePrompt(id: string, prompt: string): Promise<boolean> {
    const info = this.info(id);
    const text = prompt.trim();
    if (!info || !text) return false;
    if (!this.isSessionActive(id)) {
      this.sendPrompt(id, text);
      return true;
    }
    try {
      const res = await api.queueSessionPrompt(id, text);
      if (res.status === "idle") {
        this.sendPrompt(id, text);
        return true;
      }
      this.updateInfo(id, (i) => ({ ...i, queued_prompts: res.queued }));
      return true;
    } catch (error) {
      const msg = error instanceof Error ? error.message : "Failed to queue message";
      toast.error(msg);
      this.emitRestore(id, [text]);
      return false;
    }
  }

  async steerPrompt(id: string, prompt: string): Promise<boolean> {
    const info = this.info(id);
    const text = prompt.trim();
    if (!info || !text) return false;
    if (!this.isSessionActive(id)) {
      this.sendPrompt(id, text);
      return true;
    }
    try {
      const res = await api.steerSession(id, text);
      if (res.status === "idle") {
        this.sendPrompt(id, text);
        return true;
      }
      this.updateInfo(id, (i) => ({
        ...i,
        queued_prompts: res.queued,
        ...(res.pending_steers !== undefined ? { pending_steers: res.pending_steers } : {}),
      }));
      return true;
    } catch (error) {
      const msg = error instanceof Error ? error.message : "Failed to steer turn";
      toast.error(msg);
      this.emitRestore(id, [text]);
      return false;
    }
  }

  async interruptPrompt(id: string, prompt: string): Promise<boolean> {
    const info = this.info(id);
    const text = prompt.trim();
    if (!info || !text) return false;
    if (!this.isSessionActive(id)) {
      this.sendPrompt(id, text);
      return true;
    }
    try {
      const res = await api.interruptSession(id, text);
      if (res.status === "idle") {
        this.sendPrompt(id, text);
        return true;
      }
      this.updateInfo(id, (i) => ({
        ...i,
        // When a live SSE stream is attached, QueueUpdated events deliver the authoritative
        // queue state in exact order — overwriting from the HTTP response can restore a stale
        // queued item after an instant reply already drained it (F101).
        ...(this.isBusy(id) || i.status === "idle" || i.status === "error"
          ? {}
          : { queued_prompts: res.queued }),
        pending_steers: [],
      }));
      if (res.returned_steers && res.returned_steers.length > 0) {
        this.emitRestore(id, res.returned_steers);
      }
      return true;
    } catch (error) {
      const msg = error instanceof Error ? error.message : "Failed to interrupt turn";
      toast.error(msg);
      this.emitRestore(id, [text]);
      return false;
    }
  }

  async removeQueued(id: string, queueId: string) {
    try {
      const res = await api.removeQueuedPrompt(id, queueId);
      this.updateInfo(id, (i) => ({ ...i, queued_prompts: res.queued }));
    } catch (error) {
      const msg = error instanceof Error ? error.message : "Failed to remove queued message";
      toast.error(msg);
    }
  }

  async editQueued(
    id: string,
    queueId: string,
    patch: { prompt?: string; held?: boolean },
  ): Promise<boolean> {
    try {
      const res = await api.updateQueuedPrompt(id, queueId, patch);
      this.updateInfo(id, (i) => ({ ...i, queued_prompts: res.queued }));
      return true;
    } catch (error) {
      const msg = error instanceof Error ? error.message : "Failed to update waiting message";
      toast.error(msg);
      return false;
    }
  }

  async reorderQueued(id: string, queueIds: string[]): Promise<boolean> {
    try {
      const res = await api.reorderQueuedPrompts(id, queueIds);
      this.updateInfo(id, (i) => ({ ...i, queued_prompts: res.queued }));
      return true;
    } catch (error) {
      const msg = error instanceof Error ? error.message : "Failed to reorder waiting messages";
      toast.error(msg);
      return false;
    }
  }

  async sendQueuedNow(id: string, queueId: string): Promise<boolean> {
    try {
      const res = await api.sendQueuedPromptNow(id, queueId);
      this.updateInfo(id, (i) => ({
        ...(res.session ? res.session : i),
        queued_prompts: res.queued,
        ...(res.pending_steers !== undefined ? { pending_steers: res.pending_steers } : {}),
      }));
      if (res.status === "started" && !api.USE_MOCK_DATA) {
        this.attachLiveStream(id);
      }
      return true;
    } catch (error) {
      const msg = error instanceof Error ? error.message : "Failed to send waiting message";
      toast.error(msg);
      return false;
    }
  }

  stop(id: string) {
    this.stopRequestedInWindow.add(id);
    this.stopRestoredCount.set(id, 0);
    if (!api.USE_MOCK_DATA) {
      // Stop always goes through the server's cancel endpoint; never rely on aborting
      // the SSE connection to cancel a server-owned task (F146).
      void api
        .cancelSessionTurn(id)
        .then((res) => {
          const returned = res.returned_messages ?? [];
          const already = this.stopRestoredCount.get(id) ?? 0;
          if (this.stopRequestedInWindow.has(id) && returned.length > already) {
            this.stopRestoredCount.set(id, returned.length);
            this.emitRestore(id, returned.slice(already));
          }
          this.updateInfo(id, (i) => ({ ...i, queued_prompts: [], pending_steers: [] }));
        })
        .catch((error) => {
          this.stopRequestedInWindow.delete(id);
          this.stopRestoredCount.delete(id);
          const msg = error instanceof Error ? error.message : "Failed to stop turn";
          toast.error(msg);
        });
      return;
    }
    this.controllers.get(id)?.abort();
  }

  async decide(id: string, decision: ApprovalDecision, callId?: string) {
    const events = this.state.events[id] ?? [];
    const targetCallId = callId ?? pendingApproval(events, this.info(id)?.status)?.call_id;
    if (!targetCallId) return;
    try {
      const res = await api.submitApproval(id, targetCallId, decision);
      if (res?.permission_mode) {
        const nextMode = res.permission_mode;
        this.updateInfo(id, (i) => ({
          ...i,
          permission_mode: nextMode,
          auto_approve: res.auto_approve ?? nextMode === "full_access",
        }));
      }
      const effectiveDecision: ApprovalDecision =
        decision === "allow_session" && (res?.once_only || res?.hard_floor) ? "allow" : decision;
      this.append(id, {
        event_type: "ApprovalResolved",
        ts: now(),
        call_id: targetCallId,
        decision: effectiveDecision,
      });
      if (Array.isArray(res?.released_call_ids)) {
        const releasedDecision: ApprovalDecision =
          effectiveDecision === "allow_git_viewing_session"
            ? "allow_git_viewing_session"
            : "allow_project";
        for (const releasedId of res.released_call_ids) {
          this.append(id, {
            event_type: "ApprovalResolved",
            ts: now(),
            call_id: releasedId,
            decision: releasedDecision,
          });
        }
      }
      // Keep status awaiting_approval while earlier/sibling approvals are still unanswered (F142).
      const remaining = pendingApprovals(this.state.events[id] ?? [], "running");
      if (remaining.length > 0) {
        this.updateInfo(id, (i) => ({ ...i, status: "awaiting_approval" }));
      }
    } catch (error) {
      const msg = error instanceof Error ? error.message : "Approval failed";
      toast.error(msg);
    }
  }

  async submitInput(id: string, requestId: string, payload: api.HumanInputSubmitRequest) {
    try {
      await api.submitHumanInput(id, requestId, payload);
    } catch (error) {
      const msg = error instanceof Error ? error.message : "Failed to submit answer";
      toast.error(msg);
    }
  }

  async setPlanMode(id: string, plan_mode: boolean) {
    if (this.isBusy(id)) {
      toast.error("Cannot toggle plan mode while a turn is running.");
      return;
    }
    this.beginSessionMutation();
    try {
      await api.patchSession(id, { plan_mode });
      this.updateInfo(id, (i) => ({ ...i, plan_mode }));
      this.append(id, {
        event_type: "PlanModeChanged",
        ts: now(),
        active: plan_mode,
        source: "user",
        permission_mode: this.info(id)?.permission_mode ?? "supervised",
      });
    } catch (error) {
      const msg = error instanceof Error ? error.message : "Cannot toggle plan mode";
      toast.error(msg);
    } finally {
      this.finishSessionMutation();
    }
  }

  async setAgent(id: string, agent_name: AgentName) {
    this.beginSessionMutation();
    try {
      await api.patchSession(id, { agent_name });
      this.updateInfo(id, (i) => ({ ...i, agent_name }));
    } catch (error) {
      const msg = error instanceof Error ? error.message : "Cannot switch agent";
      toast.error(msg);
    } finally {
      this.finishSessionMutation();
    }
  }

  async setModel(id: string, model_spec: string) {
    const info = this.info(id);
    if (!info) return;
    if (info.model_spec === model_spec && !info.pending_model_spec) return;
    this.beginSessionMutation();
    try {
      const updated = await api.patchSession(id, { model_spec });
      const nextPending = updated?.pending_model_spec ?? null;
      const nextModel = updated?.model_spec ?? model_spec;
      this.updateInfo(id, (i) => ({
        ...i,
        model_spec: nextModel,
        pending_model_spec: nextPending,
      }));
      if (!nextPending && nextModel !== info.model_spec) {
        this.append(id, { event_type: "ModelSwitched", ts: now(), model_spec: nextModel });
      }
    } catch (error) {
      const msg = error instanceof Error ? error.message : "Cannot switch model";
      toast.error(msg);
    } finally {
      this.finishSessionMutation();
    }
  }

  async setSessionPermissionMode(id: string, permission_mode: PermissionMode) {
    if (permission_mode === "full_access" && !this.state.allowApiAutoApprove) {
      toast.error("Full access is disabled by the server (start with --allow-api-auto-approve).");
      return;
    }
    this.beginSessionMutation();
    try {
      await api.patchSession(id, { permission_mode });
      this.updateInfo(id, (i) => ({
        ...i,
        permission_mode,
        auto_approve: permission_mode === "full_access",
      }));
    } catch (error) {
      const msg = error instanceof Error ? error.message : "Cannot change permission mode";
      toast.error(msg);
    } finally {
      this.finishSessionMutation();
    }
  }

  setDefaultPermissionMode(permissionMode: PermissionMode) {
    if (permissionMode === "full_access" && !this.state.allowApiAutoApprove) {
      toast.error("Full access is disabled by the server (start with --allow-api-auto-approve).");
      return;
    }
    this.set((s) => ({
      ...s,
      permissionMode,
      autoApprove: permissionMode === "full_access",
    }));
  }

  async setAutoApprove(autoApprove: boolean) {
    if (autoApprove && !this.state.allowApiAutoApprove) {
      toast.error("Auto-Approve is disabled by the server (start with --allow-api-auto-approve).");
      return;
    }
    const permission_mode: PermissionMode = autoApprove ? "full_access" : "supervised";
    this.beginSessionMutation();
    try {
      await Promise.all(
        this.state.sessions.map((i) => api.patchSession(i.session_id, { permission_mode })),
      );
      this.set((s) => ({
        ...s,
        permissionMode: permission_mode,
        autoApprove,
        sessions: s.sessions.map((i) => ({
          ...i,
          permission_mode,
          auto_approve: autoApprove,
        })),
      }));
    } catch (error) {
      const msg = error instanceof Error ? error.message : "Cannot change Auto-Approve";
      toast.error(msg);
    } finally {
      this.finishSessionMutation();
    }
  }

  setSandbox(sandbox: Sandbox) {
    this.set((s) => ({
      ...s,
      sandbox,
      ...(sandbox === "docker" ? { useWorktree: false } : {}),
    }));
  }

  setUseWorktree(useWorktree: boolean) {
    if (useWorktree && this.state.sandbox === "docker") return;
    this.set((s) => ({ ...s, useWorktree }));
  }

  setTraceSummaries(traceSummaries: boolean) {
    this.set((s) => ({ ...s, traceSummaries }));
  }

  async deleteSession(id: string): Promise<boolean> {
    if (this.isBusy(id)) {
      toast.error("Cannot delete a session while a turn is running.");
      return false;
    }
    this.beginSessionMutation();
    try {
      const res = await api.deleteSession(id);
      if (res.note) toast.info(res.note);
      this.set((s) => {
        const nextEvents = { ...s.events };
        delete nextEvents[id];
        const nextThinking = s.thinking ? { ...s.thinking } : undefined;
        if (nextThinking) delete nextThinking[id];
        const nextLive = s.liveTurnState ? { ...s.liveTurnState } : undefined;
        if (nextLive) delete nextLive[id];
        return {
          ...s,
          sessions: s.sessions.filter((i) => i.session_id !== id),
          events: nextEvents,
          ...(nextThinking ? { thinking: nextThinking } : {}),
          ...(nextLive ? { liveTurnState: nextLive } : {}),
        };
      });
      return true;
    } catch (error) {
      const msg = error instanceof Error ? error.message : "Cannot delete session";
      toast.error(msg);
      return false;
    } finally {
      this.finishSessionMutation();
    }
  }

  async compact(id: string) {
    try {
      this.append(id, await api.compactSession(id));
    } catch (error) {
      const msg = error instanceof Error ? error.message : "Compaction failed";
      toast.error(msg);
    }
  }

  async verifyNow(id: string) {
    if (this.isBusy(id)) {
      toast.error("Cannot run verify while a turn is running.");
      return;
    }
    this.updateInfo(id, (info) => ({ ...info, status: "running" }));
    try {
      const res = await api.verifySession(id);
      this.set((s) => ({
        ...s,
        sessions: s.sessions.map((i) => (i.session_id === id ? res.session : i)),
        events: { ...s.events, [id]: [...(s.events[id] ?? []), ...res.events] },
      }));
    } catch (error) {
      this.updateInfo(id, (info) => ({ ...info, status: "idle" }));
      const msg = error instanceof Error ? error.message : "Verify failed";
      toast.error(msg);
    }
  }

  async clearTodos(id: string) {
    if (this.isBusy(id)) {
      toast.error("Cannot clear todos while a turn is running.");
      return;
    }
    try {
      const res = await api.clearSessionTodos(id);
      this.set((s) => ({
        ...s,
        sessions: s.sessions.map((i) => (i.session_id === id ? res.session : i)),
        events: { ...s.events, [id]: [...(s.events[id] ?? []), res.event] },
      }));
    } catch (error) {
      const msg = error instanceof Error ? error.message : "Could not clear todo list";
      toast.error(msg);
    }
  }

  async resolveProjectMcpApproval(
    id: string,
    decision: "approve" | "decline",
    fingerprint?: string,
  ) {
    if (this.isBusy(id)) {
      toast.error("Cannot change project MCP approval while a turn is running.");
      return;
    }
    try {
      const updated = await api.resolveProjectMcpApproval(id, decision, fingerprint);
      this.set((s) => ({
        ...s,
        sessions: s.sessions.map((i) => (i.session_id === id ? updated : i)),
      }));
      toast.success(
        decision === "approve" ? "Approved project MCP config." : "Declined project MCP config.",
      );
    } catch (error) {
      if (error instanceof api.ProjectMcpConflictError && error.projectMcpApproval) {
        const fresh = error.projectMcpApproval;
        this.set((s) => ({
          ...s,
          sessions: s.sessions.map((i) =>
            i.session_id === id ? { ...i, project_mcp_approval: fresh } : i,
          ),
        }));
        toast.warning(error.message);
        return;
      }
      const msg = error instanceof Error ? error.message : "Failed to update MCP approval";
      toast.error(msg);
    }
  }

  async resolveProjectLspApproval(
    id: string,
    decision: "approve" | "decline",
    fingerprint?: string,
  ) {
    if (this.isBusy(id)) {
      toast.error("Cannot change project LSP approval while a turn is running.");
      return;
    }
    try {
      const updated = await api.resolveProjectLspApproval(id, decision, fingerprint);
      this.set((s) => ({
        ...s,
        sessions: s.sessions.map((i) => (i.session_id === id ? updated : i)),
      }));
      toast.success(
        decision === "approve"
          ? "Approved project LSP server/runtimes."
          : "Declined project LSP server/runtimes.",
      );
    } catch (error) {
      if (error instanceof api.ProjectLspConflictError && error.projectLspApproval) {
        const fresh = error.projectLspApproval;
        this.set((s) => ({
          ...s,
          sessions: s.sessions.map((i) =>
            i.session_id === id ? { ...i, project_lsp_approval: fresh } : i,
          ),
        }));
        toast.warning(error.message);
        return;
      }
      const msg = error instanceof Error ? error.message : "Failed to update LSP approval";
      toast.error(msg);
    }
  }

  async revert(id: string, turn: number, opts?: { force?: boolean }): Promise<boolean> {
    if (this.isBusy(id)) {
      toast.error("Cannot revert while a turn is running.");
      return false;
    }
    try {
      const res = await api.revertSession(id, turn, opts);
      const refreshedThinking = await this.fetchThinkingSafe(id);
      this.clearLiveTurn(id);
      this.set((s) => ({
        ...s,
        sessions: s.sessions.map((i) => (i.session_id === id ? res.session : i)),
        events: { ...s.events, [id]: res.events },
        thinking: {
          ...(s.thinking ?? {}),
          [id]:
            refreshedThinking ??
            (s.thinking?.[id] ?? []).filter((entry) => entry.turn_index <= turn),
        },
      }));
      toast.success(`Reverted workspace and conversation to turn ${turn}.`);
      return true;
    } catch (error) {
      const msg = error instanceof Error ? error.message : "Revert failed";
      toast.error(msg);
      return false;
    }
  }

  async clear(id: string) {
    this.pendingSends.delete(id);
    this.cancelReconnect(id);
    this.stop(id);
    const inflight = this.activeStreams.get(id);
    if (inflight) {
      await inflight.catch(() => undefined);
    }
    this.beginSessionMutation();
    try {
      await api.resetSession(id);
      this.clearLiveTurn(id);
      this.set((s) => ({
        ...s,
        events: { ...s.events, [id]: [] },
        thinking: { ...(s.thinking ?? {}), [id]: [] },
        sessions: s.sessions.map((i) =>
          i.session_id === id
            ? {
                ...i,
                status: "idle",
                turns: 0,
                input_tokens: 0,
                output_tokens: 0,
                cache_read_tokens: 0,
                requests: 0,
              }
            : i,
        ),
      }));
    } catch (error) {
      const msg = error instanceof Error ? error.message : "Reset failed";
      toast.error(msg);
    } finally {
      this.finishSessionMutation();
    }
  }
}

export const HarnessContext = createContext<HarnessStore | null>(null);

export function useHarnessStore(): HarnessStore {
  const store = useContext(HarnessContext);
  if (!store) throw new Error("useHarnessStore must be used inside HarnessProvider");
  return store;
}

export function useHarnessState(): HarnessState {
  const store = useHarnessStore();
  return useSyncExternalStore(store.subscribe, store.getState, store.getState);
}
