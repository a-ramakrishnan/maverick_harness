import {
  fetchActiveHealthTasksCount,
  fetchActiveSessionsSummary,
  NonRetryableServerError,
  type FetchLike,
  type MelServerLauncher,
  type ServerStateSnapshot,
  type SimpleHealthClient,
} from "../../shared/mel-launcher";
import { saveDesktopSettingsPatch } from "./config";
import {
  detectOllamaNotRunning,
  formatDesktopError,
  type DesktopErrorKind,
} from "./errors";
import type { DesktopLogger } from "./logger";
import {
  DesktopNotificationWatcher,
  type DesktopNotificationPayload,
  type ServerSessionBrief,
} from "./notifications";
import {
  buildWebUiUrl,
  classifyNavigation,
  extractSessionIdFromUrl,
  isAllowedNetworkRequest,
  isAllowedPermissionRequest,
  MEL_ACTION_PREFIX,
  STARTING_PAGE_DATA_PREFIX,
  type NavigationAction,
} from "./security";
import { buildStartingPageDataUrl } from "./startingPage";
import {
  loadDesktopState,
  sanitizePageStorage,
  sanitizeWindowBounds,
  saveDesktopState,
  type DesktopPersistedState,
  type WindowBounds,
} from "./state";
import {
  resolveRestoredWindowBounds,
  type DisplayWorkArea,
  type ResolvedWindowBounds,
} from "./windowBounds";
import { resolveInitialWorkspace, validateProjectFolder } from "./workspacePicker";

/**
 * Minimal window interface implemented by Electron's BrowserWindow in `main.ts`
 * and by lightweight fakes in unit tests.
 */
export interface ManagedWindow {
  loadURL(url: string): Promise<void> | void;
  getURL(): string;
  show(): void;
  focus(): void;
  isMinimized(): boolean;
  restore(): void;
  isDestroyed(): boolean;
  isFocused?(): boolean;
  getBounds?(): WindowBounds | null;
  onFocus?(cb: () => void): void;
  onBoundsChanged?(cb: (bounds: WindowBounds) => void): void;
  onUrlChanged?(cb: (url: string) => void): void;
  onClose(cb: () => void): void;
  onClosed(cb: () => void): void;
  onDidFinishLoad(cb: () => void): void;
  onWillNavigate(cb: (url: string, preventDefault: () => void) => void): void;
  setWindowOpenHandler(handler: (url: string) => "deny"): void;
  captureLocalStorage(): Promise<Record<string, string>>;
  restoreLocalStorage(entries: Record<string, string>): Promise<boolean>;
  /** Switch chat inside an already-loaded Web UI without reloading the page (F189). */
  switchSessionInPage?(sessionId: string): Promise<boolean>;
  reload(): void;
}

export interface DesktopAppControllerOptions {
  launcher: MelServerLauncher<SimpleHealthClient>;
  logger: DesktopLogger;
  userDataDir: string;
  homeDir?: string;
  /** Optional explicit workspace override from CLI/env/settings. */
  configuredWorkspace?: string | null;
  /** Whether macOS notifications are enabled (default true). */
  notificationsEnabled?: boolean;
  /** Poll interval in ms for the main-process notification watcher (default 2000; 0 disables timer). */
  notificationPollIntervalMs?: number;
  /** Deliver a notification; clicking it invokes `onClick`. */
  showNotification?: (payload: DesktopNotificationPayload, onClick: () => void) => void;
  /** Always set Dock badge and bounce once alongside a notification (F188). */
  signalDockAttention?: () => void;
  /** Clear the Dock badge when the window regains focus (F188). */
  clearDockBadge?: () => void;
  /** Open the app logs directory in Finder (Phase 5 / F164). */
  openLogsFolder?: (logDir: string | null, currentLogPath: string | null) => Promise<void> | void;
  /** Show a short native warning dialog (e.g. when a dropped folder/file is refused). */
  showWarningMessage?: (title: string, detail: string) => Promise<void> | void;
  /** Connected display work areas for safe window bounds restoration (Phase 7). */
  getDisplays?: () => DisplayWorkArea[];
  /** Skip interactive folder picker when running headless/unit tests with explicit workspace. */
  pickFolder?: (message: string) => Promise<string | null>;
  /** Native Cmd-Q confirmation dialog when tasks are running; returns true to quit, false to cancel. */
  confirmQuitWithActiveTasks?: (activeCount: number) => Promise<boolean>;
  /** Called whenever a validated starting workspace is selected so launcher config uses it. */
  onWorkspaceSelected?: (workspaceRoot: string) => void;
  /** Called whenever a preferred port is loaded or saved so launcher config reuses it. */
  onPreferredPortChange?: (port: number | null) => void;
  fetchImpl?: FetchLike;
  requestSingleInstanceLock: () => boolean;
  createWindow: (initialBounds?: ResolvedWindowBounds) => ManagedWindow;
  openExternal: (url: string) => Promise<void> | void;
  quitApp: () => void;
  onAllowedOriginChange?: (origin: string | null) => void;
}

/**
 * Coordinates the Mel macOS desktop app lifecycle (M46 Phases 3–8):
 * - Single-instance lock; second launch reveals/recreates the window.
 * - Remembers last project folder, last open chat, and window bounds (clamped/reset if a screen disconnects).
 * - Reuses last loopback port and snapshots/restores non-secret `localStorage` across restarts.
 * - Records startup step timings to the rotating user-only app log (F164) and supports "Show Logs".
 * - Watches the local server from the main process for notifications even when the window is closed.
 * - Accepts folders dropped onto the Dock icon whether open, starting, or closed, without stopping active tasks.
 * - Enforces strict local-origin navigation, network filtering, and clipboard-sanitized-write only.
 */
export class DesktopAppController {
  private readonly launcher: MelServerLauncher<SimpleHealthClient>;
  private readonly logger: DesktopLogger;
  private readonly userDataDir: string;
  private readonly homeDir?: string;
  private readonly configuredWorkspace: string | null;
  private readonly showNotificationImpl?: (
    payload: DesktopNotificationPayload,
    onClick: () => void,
  ) => void;
  private readonly signalDockAttention?: () => void;
  private readonly clearDockBadge?: () => void;
  private readonly openLogsFolderImpl?: (
    logDir: string | null,
    currentLogPath: string | null,
  ) => Promise<void> | void;
  private readonly showWarningMessageImpl?: (title: string, detail: string) => Promise<void> | void;
  private readonly getDisplays: () => DisplayWorkArea[];
  private readonly pickFolder: (message: string) => Promise<string | null>;
  private readonly confirmQuitWithActiveTasks: (activeCount: number) => Promise<boolean>;
  private readonly onWorkspaceSelected?: (workspaceRoot: string) => void;
  private readonly onPreferredPortChange?: (port: number | null) => void;
  private readonly fetchImpl: FetchLike;
  private readonly requestSingleInstanceLock: () => boolean;
  private readonly createWindow: (initialBounds?: ResolvedWindowBounds) => ManagedWindow;
  private readonly openExternal: (url: string) => Promise<void> | void;
  private readonly quitApp: () => void;
  private readonly onAllowedOriginChange?: (origin: string | null) => void;

  private readonly notificationWatcher: DesktopNotificationWatcher;
  private notificationsEnabled: boolean;
  private state: DesktopPersistedState;
  private window: ManagedWindow | null = null;
  private allowedOrigin: string | null = null;
  private activeWorkspace: string | null = null;
  private lastKnownHealthActiveTasks = 0;
  private lastKnownSessionActiveTasks = 0;
  private quitting = false;
  private unsubscribeLauncher: (() => void) | null = null;
  private loadedUiOrigin: string | null = null;
  private restoredOrigins = new Set<string>();
  private currentScreenError: { kind: DesktopErrorKind | null; message: string } | null = null;
  private ollamaWarningDismissed = false;
  private pendingDroppedFolders: string[] = [];
  private processingDropQueue = false;
  private initialUiResolved = false;

  constructor(options: DesktopAppControllerOptions) {
    this.launcher = options.launcher;
    this.logger = options.logger;
    this.userDataDir = options.userDataDir;
    this.homeDir = options.homeDir;
    this.configuredWorkspace = options.configuredWorkspace ?? null;
    this.notificationsEnabled = options.notificationsEnabled ?? true;
    this.showNotificationImpl = options.showNotification;
    this.signalDockAttention = options.signalDockAttention;
    this.clearDockBadge = options.clearDockBadge;
    this.openLogsFolderImpl = options.openLogsFolder;
    this.showWarningMessageImpl = options.showWarningMessage;
    this.getDisplays = options.getDisplays ?? (() => []);
    this.pickFolder = options.pickFolder ?? (async () => null);
    this.confirmQuitWithActiveTasks = options.confirmQuitWithActiveTasks ?? (async () => true);
    this.onWorkspaceSelected = options.onWorkspaceSelected;
    this.onPreferredPortChange = options.onPreferredPortChange;
    this.fetchImpl = options.fetchImpl ?? globalThis.fetch.bind(globalThis);
    this.requestSingleInstanceLock = options.requestSingleInstanceLock;
    this.createWindow = options.createWindow;
    this.openExternal = options.openExternal;
    this.quitApp = options.quitApp;
    this.onAllowedOriginChange = options.onAllowedOriginChange;

    this.state = loadDesktopState(this.userDataDir);
    if (this.state.lastPort !== null) {
      this.onPreferredPortChange?.(this.state.lastPort);
    }

    this.notificationWatcher = new DesktopNotificationWatcher({
      fetchImpl: this.fetchImpl,
      logger: this.logger,
      isEnabled: () => this.notificationsEnabled,
      isWindowFocused: () => {
        const win = this.getWindow();
        if (!win) return false;
        return Boolean(win.isFocused?.());
      },
      onNotify: (payload) => {
        // F188: Always set the Dock badge & bounce once alongside sending the OS notification,
        // because macOS can silently hide notifications (authorizationStatus: Denied) while
        // Electron still emits "show".
        this.signalDockAttention?.();
        this.showNotificationImpl?.(payload, () => {
          void this.openSessionInWindow(payload.sessionId);
        });
      },
      pollIntervalMs: options.notificationPollIntervalMs ?? 2_000,
    });

    this.launcher.setTurnActiveChecker(async () => (await this.getActiveTaskCount()) > 0);
  }

  acquireSingleInstance(): boolean {
    const gotLock = this.requestSingleInstanceLock();
    if (!gotLock) {
      this.logger.info("Another Mel desktop instance is already running; focusing existing window.");
      this.quitApp();
      return false;
    }
    return true;
  }

  getAllowedOrigin(): string | null {
    return this.allowedOrigin;
  }

  getActiveWorkspace(): string | null {
    return this.activeWorkspace;
  }

  getPersistedState(): DesktopPersistedState {
    return {
      lastPort: this.state.lastPort,
      lastWorkspace: this.state.lastWorkspace,
      lastSessionId: this.state.lastSessionId,
      windowBounds: this.state.windowBounds ? { ...this.state.windowBounds } : null,
      pageStorage: { ...this.state.pageStorage },
    };
  }

  getNotificationWatcher(): DesktopNotificationWatcher {
    return this.notificationWatcher;
  }

  isNotificationsEnabled(): boolean {
    return this.notificationsEnabled;
  }

  setNotificationsEnabled(enabled: boolean): void {
    this.notificationsEnabled = enabled;
    try {
      saveDesktopSettingsPatch(this.userDataDir, { notifications: enabled });
    } catch (err) {
      this.logger.error(
        `Failed to save notification setting: ${err instanceof Error ? err.message : String(err)}`,
      );
    }
    this.logger.info(`Desktop notifications ${enabled ? "enabled" : "disabled"}.`);
  }

  async showLogs(): Promise<void> {
    await this.openLogsFolderImpl?.(this.logger.getLogDir(), this.logger.getCurrentLogPath());
  }

  async pollNotificationsOnce(): Promise<void> {
    await this.notificationWatcher.pollOnce();
  }

  getWindow(): ManagedWindow | null {
    return this.window && !this.window.isDestroyed() ? this.window : null;
  }

  isNetworkRequestAllowed(requestUrl: string): boolean {
    return isAllowedNetworkRequest(requestUrl, this.allowedOrigin);
  }

  isPermissionAllowed(permission: string, requestingUrl: string): boolean {
    return isAllowedPermissionRequest(permission, requestingUrl, this.allowedOrigin);
  }

  /**
   * Query the managed server for currently active tasks: running/waiting chats,
   * swarm runs, and eval runs (F159). Works even when the Electron window is closed.
   */
  async getActiveTaskCount(): Promise<number> {
    const snap = this.launcher.getState();
    if (snap.state !== "ready" || !snap.baseUrl) {
      this.lastKnownHealthActiveTasks = 0;
      this.lastKnownSessionActiveTasks = 0;
      return 0;
    }
    const token = this.launcher.getToken() ?? "";
    const [healthActive, summary] = await Promise.all([
      fetchActiveHealthTasksCount(snap.baseUrl, token, this.fetchImpl),
      fetchActiveSessionsSummary(snap.baseUrl, token, this.fetchImpl),
    ]);
    if (healthActive !== null) {
      this.lastKnownHealthActiveTasks = healthActive;
    } else {
      const lastHealthTurns = this.launcher.getLastHealth()?.active_turns;
      if (typeof lastHealthTurns === "number" && lastHealthTurns > 0) {
        this.lastKnownHealthActiveTasks = lastHealthTurns;
      }
    }
    if (summary !== null) {
      this.lastKnownSessionActiveTasks = summary.activeCount;
      if (summary.latestWorkspaceRoot) {
        const checked = validateProjectFolder(summary.latestWorkspaceRoot, this.homeDir);
        if (checked.ok && this.state.lastWorkspace !== checked.path) {
          this.state = { ...this.state, lastWorkspace: checked.path };
          this.persistStateSafe();
        }
      }
    }
    return Math.max(this.lastKnownHealthActiveTasks, this.lastKnownSessionActiveTasks);
  }

  async onAppReady(): Promise<void> {
    this.logger.recordStartupStep("app_ready");
    this.unsubscribeLauncher = this.launcher.onStateChange((snap) => {
      this.handleServerStateChange(snap);
    });

    this.showOrCreateWindow();
    await this.ensureWorkspaceAndStart();
  }

  /**
   * Resolve a valid project folder (pending Dock drop, saved last project, or first-time picker;
   * never `/` or home) and start the managed `mel --serve` process.
   */
  async ensureWorkspaceAndStart(options?: { forcePickFolder?: boolean }): Promise<void> {
    this.currentScreenError = null;
    const droppedStartingFolder =
      !options?.forcePickFolder && this.pendingDroppedFolders.length > 0
        ? (this.pendingDroppedFolders[this.pendingDroppedFolders.length - 1] ?? null)
        : null;

    const outcome = await resolveInitialWorkspace({
      configuredWorkspace: options?.forcePickFolder
        ? null
        : (droppedStartingFolder ?? this.configuredWorkspace),
      savedLastWorkspace: options?.forcePickFolder ? null : this.state.lastWorkspace,
      homeDir: this.homeDir,
      pickFolder: this.pickFolder,
    });

    if (outcome.status === "needs_folder") {
      this.showErrorInWindow("no_folder", outcome.reason);
      return;
    }

    this.logger.recordStartupStep("folder_chosen");
    this.activeWorkspace = outcome.workspaceRoot;
    this.onWorkspaceSelected?.(outcome.workspaceRoot);
    if (this.state.lastWorkspace !== outcome.workspaceRoot) {
      this.state = { ...this.state, lastWorkspace: outcome.workspaceRoot };
      this.persistStateSafe();
    }

    const win = this.getWindow();
    if (
      win &&
      this.launcher.getState().state !== "ready" &&
      (!win.getURL().startsWith(STARTING_PAGE_DATA_PREFIX) || this.currentScreenError !== null)
    ) {
      this.loadedUiOrigin = null;
      void win.loadURL(buildStartingPageDataUrl());
    }

    try {
      await this.launcher.start();
      const health = this.launcher.getLastHealth();
      const ollamaErr = this.ollamaWarningDismissed ? null : detectOllamaNotRunning(health);
      if (ollamaErr) {
        this.logger.error(ollamaErr);
        this.showErrorInWindow("ollama_not_running", ollamaErr);
      }
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      const kind: DesktopErrorKind | null =
        err instanceof NonRetryableServerError
          ? (err.kind ?? null)
          : (this.launcher.getState().errorKind ?? null);
      this.logger.error(`Failed to start Mel: ${msg}`);
      this.showErrorInWindow(kind, msg);
    }
  }

  async retryStart(): Promise<void> {
    this.logger.info("Retrying Mel startup.");
    this.currentScreenError = null;
    this.loadedUiOrigin = null;
    this.initialUiResolved = false;
    const win = this.getWindow();
    if (win) {
      void win.loadURL(buildStartingPageDataUrl());
    }
    if (!this.activeWorkspace) {
      await this.ensureWorkspaceAndStart();
      return;
    }
    try {
      await this.launcher.restart();
      const health = this.launcher.getLastHealth();
      const ollamaErr = this.ollamaWarningDismissed ? null : detectOllamaNotRunning(health);
      if (ollamaErr) {
        this.logger.error(ollamaErr);
        this.showErrorInWindow("ollama_not_running", ollamaErr);
      }
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      const kind: DesktopErrorKind | null =
        err instanceof NonRetryableServerError
          ? (err.kind ?? null)
          : (this.launcher.getState().errorKind ?? null);
      this.logger.error(`Retry failed: ${msg}`);
      this.showErrorInWindow(kind, msg);
    }
  }

  /**
   * Handle a folder or file dropped onto the Dock icon (M46 Phase 8).
   * - Validates via `validateProjectFolder` (refuses `/`, home folder, files, and symlinks to them).
   * - Queues valid folders if Mel is still starting or closed before ready.
   * - Creates a new idle chat in that folder when the server is ready, without stopping any running task.
   */
  async handleDroppedPath(rawPath: string): Promise<boolean> {
    const check = validateProjectFolder(rawPath, this.homeDir);
    if (!check.ok) {
      this.logger.info(`Refused dropped path: ${check.reason}`);
      await this.showWarningMessageImpl?.("Cannot open folder in Mel", check.reason);
      return false;
    }

    const snap = this.launcher.getState();
    if (snap.state === "ready" && snap.baseUrl) {
      return this.openNewChatInFolder(check.path);
    }

    // Queue until server finishes starting (may arrive before `app.whenReady()`).
    if (!this.pendingDroppedFolders.includes(check.path)) {
      this.pendingDroppedFolders.push(check.path);
    }
    this.logger.info(`Queued dropped folder until Mel server is ready: ${check.path}`);

    // If startup previously stalled on `no_folder`, immediately resume with this folder!
    if (this.currentScreenError?.kind === "no_folder") {
      void this.ensureWorkspaceAndStart();
    }
    return true;
  }

  /**
   * Create a new idle chat in `folderPath` via `POST /api/sessions` and open it in Mel's window.
   * Nothing runs until the user sends a message, and any running tasks in other chats continue.
   */
  async openNewChatInFolder(folderPath: string): Promise<boolean> {
    const snap = this.launcher.getState();
    if (snap.state !== "ready" || !snap.baseUrl) {
      if (!this.pendingDroppedFolders.includes(folderPath)) {
        this.pendingDroppedFolders.push(folderPath);
      }
      return false;
    }
    const token = this.launcher.getToken() ?? "";
    const headers: Record<string, string> = {
      "Content-Type": "application/json",
      Accept: "application/json",
    };
    if (token) {
      headers["Authorization"] = `Bearer ${token}`;
    }
    try {
      const resp = await this.fetchImpl(`${snap.baseUrl.replace(/\/+$/, "")}/api/sessions`, {
        method: "POST",
        headers,
        body: JSON.stringify({
          workspace_root: folderPath,
          agent_name: "build",
          sandbox: "local",
          permission_mode: "supervised",
          auto_approve: false,
        }),
      });
      if (!resp.ok) {
        let detail = `Server returned HTTP ${resp.status}`;
        try {
          const errBody = (await resp.json()) as { detail?: unknown };
          if (typeof errBody?.detail === "string" && errBody.detail.trim()) {
            detail = errBody.detail.trim();
          }
        } catch {
          // ignore
        }
        await this.showWarningMessageImpl?.("Cannot open folder in Mel", detail);
        return false;
      }
      const created = (await resp.json()) as { session_id?: unknown };
      const sessionId =
        typeof created?.session_id === "string" && created.session_id.trim()
          ? created.session_id.trim()
          : null;
      if (!sessionId) return false;

      this.state = {
        ...this.state,
        lastWorkspace: folderPath,
        lastSessionId: sessionId,
      };
      this.persistStateSafe();

      await this.openSessionInWindow(sessionId);
      return true;
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      this.logger.error(`Failed to open dropped folder chat: ${msg}`);
      await this.showWarningMessageImpl?.("Cannot open folder in Mel", msg);
      return false;
    }
  }

  /**
   * Open a specific chat session in the Mel window, reopening and focusing the window if closed.
   * F189: If the Web UI is already loaded (not closed, not showing an error/starting screen),
   * switch chats inside the page without reloading so unsent draft text in other chats is kept.
   */
  async openSessionInWindow(sessionId: string): Promise<void> {
    const cleanId = sessionId.trim();
    if (!cleanId) return;
    if (this.state.lastSessionId !== cleanId) {
      this.state = { ...this.state, lastSessionId: cleanId };
      this.persistStateSafe();
    }

    const existingWin = this.getWindow();
    const snap = this.launcher.getState();
    const token = this.launcher.getToken() ?? "";
    const readyOrigin =
      snap.state === "ready" && snap.baseUrl ? new URL(snap.baseUrl).origin : null;
    const canTryInPageSwitch =
      existingWin !== null &&
      this.currentScreenError === null &&
      readyOrigin !== null &&
      existingWin.getURL().startsWith(readyOrigin);

    const win = this.showOrCreateWindow({ skipInitialLoad: true });

    if (canTryInPageSwitch && win === existingWin && typeof win.switchSessionInPage === "function") {
      try {
        const switched = await win.switchSessionInPage(cleanId);
        if (switched) {
          this.setAllowedOrigin(readyOrigin);
          this.loadedUiOrigin = readyOrigin;
          return;
        }
      } catch {
        // Fall through to full load if in-page switch failed.
      }
    }

    if (snap.state === "ready" && snap.baseUrl && readyOrigin) {
      this.currentScreenError = null;
      this.setAllowedOrigin(readyOrigin);
      this.loadedUiOrigin = readyOrigin;
      await win.loadURL(buildWebUiUrl(snap.baseUrl, token, cleanId));
    }
  }

  /**
   * Snapshot non-secret `localStorage` entries, active session URL, and window bounds
   * into `state.json` so settings, chat, and window layout persist across restarts.
   */
  async snapshotWindowStorage(): Promise<void> {
    const win = this.getWindow();
    if (!win) return;

    let stateChanged = false;
    const bounds = sanitizeWindowBounds(win.getBounds?.());
    if (
      bounds &&
      (!this.state.windowBounds ||
        this.state.windowBounds.x !== bounds.x ||
        this.state.windowBounds.y !== bounds.y ||
        this.state.windowBounds.width !== bounds.width ||
        this.state.windowBounds.height !== bounds.height)
    ) {
      this.state = { ...this.state, windowBounds: bounds };
      stateChanged = true;
    }

    const currentUrl = win.getURL();
    const urlSessionId = extractSessionIdFromUrl(currentUrl, this.allowedOrigin);
    if (urlSessionId && this.state.lastSessionId !== urlSessionId) {
      this.state = { ...this.state, lastSessionId: urlSessionId };
      stateChanged = true;
    }

    if (this.allowedOrigin && currentUrl && currentUrl.startsWith(this.allowedOrigin)) {
      try {
        const captured = await win.captureLocalStorage();
        const clean = sanitizePageStorage(captured);
        if (Object.keys(clean).length > 0) {
          this.state = {
            ...this.state,
            pageStorage: { ...this.state.pageStorage, ...clean },
          };
          stateChanged = true;
        }
      } catch {
        // Ignore if renderer is already unloading.
      }
    }

    if (stateChanged) {
      this.persistStateSafe();
    }
  }

  private recordUrlIfSession(url: string): void {
    const sid = extractSessionIdFromUrl(url, this.allowedOrigin);
    if (sid && this.state.lastSessionId !== sid) {
      this.state = { ...this.state, lastSessionId: sid };
      this.persistStateSafe();
    }
  }

  private recordBounds(bounds: WindowBounds): void {
    const clean = sanitizeWindowBounds(bounds);
    if (!clean) return;
    if (
      this.state.windowBounds &&
      this.state.windowBounds.x === clean.x &&
      this.state.windowBounds.y === clean.y &&
      this.state.windowBounds.width === clean.width &&
      this.state.windowBounds.height === clean.height
    ) {
      return;
    }
    this.state = { ...this.state, windowBounds: clean };
    this.persistStateSafe();
  }

  showOrCreateWindow(options?: { skipInitialLoad?: boolean }): ManagedWindow {
    if (this.window && !this.window.isDestroyed()) {
      if (this.window.isMinimized()) {
        this.window.restore();
      }
      this.window.show();
      this.window.focus();
      this.clearDockBadge?.();
      return this.window;
    }

    const initialBounds = resolveRestoredWindowBounds(
      this.state.windowBounds,
      this.getDisplays(),
    );
    const win = this.createWindow(initialBounds);
    this.window = win;
    this.loadedUiOrigin = null;

    win.onFocus?.(() => {
      this.clearDockBadge?.();
    });

    win.onBoundsChanged?.((bounds) => {
      this.recordBounds(bounds);
    });

    win.onUrlChanged?.((url) => {
      this.recordUrlIfSession(url);
    });

    win.onClose(() => {
      void this.snapshotWindowStorage();
    });

    win.onClosed(() => {
      if (this.window === win) {
        this.window = null;
        this.loadedUiOrigin = null;
      }
      // Deliberately keep `this.launcher` and notification watcher running so Mel stays
      // in the Dock and running tasks continue uninterrupted (M46 Phases 3 & 6).
      this.logger.info("Window closed; Mel remains active in the Dock.");
    });

    win.onDidFinishLoad(() => {
      void this.handleWindowDidFinishLoad(win);
    });

    win.onWillNavigate((url, preventDefault) => {
      if (this.handleInternalActionUrl(win, url)) {
        preventDefault();
        return;
      }
      const action = this.routeUrl(url);
      if (action !== "allow") {
        preventDefault();
      }
    });

    win.setWindowOpenHandler((url) => {
      if (this.handleInternalActionUrl(win, url)) {
        return "deny";
      }
      const action = this.routeUrl(url);
      if (action === "allow") {
        void win.loadURL(url);
      }
      return "deny";
    });

    const snap = this.launcher.getState();
    const token = this.launcher.getToken();
    if (!options?.skipInitialLoad) {
      if (this.currentScreenError) {
        this.renderErrorPage(win, this.currentScreenError.kind, this.currentScreenError.message);
      } else if (snap.state === "ready" && snap.baseUrl) {
        this.logger.registerSecret(token);
        const origin = new URL(snap.baseUrl).origin;
        this.setAllowedOrigin(origin);
        this.loadedUiOrigin = origin;
        void win.loadURL(buildWebUiUrl(snap.baseUrl, token ?? "", this.state.lastSessionId));
      } else if (snap.state === "error" && snap.error) {
        this.renderErrorPage(win, snap.errorKind ?? null, snap.error);
      } else {
        void win.loadURL(buildStartingPageDataUrl());
      }
    }

    win.show();
    win.focus();
    this.clearDockBadge?.();
    return win;
  }

  handleSecondInstance(droppedPath?: string | null): void {
    this.logger.info("Second launch detected; showing existing Mel window.");
    if (droppedPath) {
      void this.handleDroppedPath(droppedPath);
      return;
    }
    this.showOrCreateWindow();
  }

  handleActivate(): void {
    this.showOrCreateWindow();
  }

  handleWindowAllClosed(): void {
    // Keep app and managed server alive on macOS.
  }

  /**
   * Called on `before-quit` (e.g. Cmd-Q).
   * - Captures page `localStorage` settings, last chat, and window bounds before quitting.
   * - Warns via native dialog if a task is running; returns `false` if the user cancels.
   * - Stops notification watcher and `mel --serve` cleanly and returns `true` when quitting proceeds.
   */
  async handleBeforeQuit(): Promise<boolean> {
    if (this.quitting) return true;
    await this.snapshotWindowStorage();

    const activeCount = await this.getActiveTaskCount();
    if (activeCount > 0) {
      const proceed = await this.confirmQuitWithActiveTasks(activeCount);
      if (!proceed) {
        this.logger.info("Quit cancelled by user while task is running.");
        return false;
      }
    }

    this.quitting = true;
    this.notificationWatcher.stop();
    this.unsubscribeLauncher?.();
    this.unsubscribeLauncher = null;
    this.logger.info("Quitting Mel desktop app; stopping managed server.");
    await this.launcher.stop();
    return true;
  }

  private async handleWindowDidFinishLoad(win: ManagedWindow): Promise<void> {
    if (win.isDestroyed() || !this.allowedOrigin) return;
    const currentUrl = win.getURL();
    if (!currentUrl || !currentUrl.startsWith(this.allowedOrigin)) return;

    this.recordUrlIfSession(currentUrl);
    this.logger.recordStartupStep("page_loaded");

    // On first load of each start, overwrite page localStorage with saved settings
    // so an older choice on a reused port never wins (F158).
    if (
      !this.restoredOrigins.has(this.allowedOrigin) &&
      Object.keys(this.state.pageStorage).length > 0
    ) {
      this.restoredOrigins.add(this.allowedOrigin);
      try {
        const didRestore = await win.restoreLocalStorage(this.state.pageStorage);
        if (didRestore && !win.isDestroyed()) {
          win.reload();
          return;
        }
      } catch {
        // ignore
      }
    }
  }

  private handleInternalActionUrl(win: ManagedWindow, url: string): boolean {
    if (!url.startsWith(MEL_ACTION_PREFIX)) return false;
    // Only honor internal action links from our own starting/error screen, never from Web UI.
    if (!win.getURL().startsWith(STARTING_PAGE_DATA_PREFIX)) {
      this.logger.error(`Blocked internal action link from untrusted page: ${url}`);
      return true;
    }
    if (url === "mel-action://retry") {
      void this.retryStart();
      return true;
    }
    if (url === "mel-action://choose-folder") {
      void this.ensureWorkspaceAndStart({ forcePickFolder: true });
      return true;
    }
    if (url === "mel-action://open-anyway") {
      this.openMelAnyway();
      return true;
    }
    return true;
  }

  /**
   * Dismiss the Ollama-not-running screen for the remainder of this app session
   * and open the Web UI so the user can configure Provider Keys or view saved chats.
   */
  openMelAnyway(): void {
    this.ollamaWarningDismissed = true;
    this.currentScreenError = null;
    const snap = this.launcher.getState();
    const token = this.launcher.getToken() ?? "";
    if (snap.state === "ready" && snap.baseUrl) {
      void this.loadInitialWebUiForReadyServer(snap.baseUrl, token);
    }
  }

  private async resolveRestorableSessionId(
    baseUrl: string,
    token: string,
    candidateSessionId: string | null,
  ): Promise<string | null> {
    if (!candidateSessionId) return null;
    const headers: Record<string, string> = { Accept: "application/json" };
    if (token) {
      headers["Authorization"] = `Bearer ${token}`;
    }
    try {
      const resp = await this.fetchImpl(`${baseUrl.replace(/\/+$/, "")}/api/sessions`, {
        method: "GET",
        headers,
      });
      if (!resp.ok) return null;
      const list = (await resp.json()) as ServerSessionBrief[];
      if (!Array.isArray(list)) return null;
      const found = list.find((item) => item?.session_id === candidateSessionId);
      if (!found) {
        this.state = { ...this.state, lastSessionId: null };
        this.persistStateSafe();
        return null;
      }
      if (typeof found.workspace_root === "string" && found.workspace_root.trim()) {
        const wsCheck = validateProjectFolder(found.workspace_root, this.homeDir);
        if (!wsCheck.ok) {
          this.state = { ...this.state, lastSessionId: null };
          this.persistStateSafe();
          return null;
        }
      }
      return candidateSessionId;
    } catch {
      return null;
    }
  }

  private async loadInitialWebUiForReadyServer(baseUrl: string, token: string): Promise<void> {
    const origin = new URL(baseUrl).origin;
    this.setAllowedOrigin(origin);

    // Phase 8: if folders were dropped onto the Dock icon while starting, open them now.
    if (this.pendingDroppedFolders.length > 0 && !this.processingDropQueue) {
      this.processingDropQueue = true;
      let openedAny = false;
      try {
        const queued = this.pendingDroppedFolders.splice(0);
        for (const folder of queued) {
          if (await this.openNewChatInFolder(folder)) {
            openedAny = true;
          }
        }
        if (openedAny) {
          this.initialUiResolved = true;
          return;
        }
      } finally {
        this.processingDropQueue = false;
      }
    }

    // Fast path: no saved lastSessionId, load synchronously without extra round-trip.
    if (!this.state.lastSessionId) {
      this.initialUiResolved = true;
      const win = this.getWindow();
      if (win && this.loadedUiOrigin !== origin) {
        this.loadedUiOrigin = origin;
        this.logger.info(`Loading Mel Web UI at ${origin}`);
        void win.loadURL(buildWebUiUrl(baseUrl, token));
      }
      return;
    }

    // Phase 7: restore the last chat if it and its folder still exist; otherwise open normally.
    const restorableSessionId = await this.resolveRestorableSessionId(
      baseUrl,
      token,
      this.state.lastSessionId,
    );
    this.initialUiResolved = true;
    const win = this.getWindow();
    if (win && this.loadedUiOrigin !== origin) {
      this.loadedUiOrigin = origin;
      this.logger.info(`Loading Mel Web UI at ${origin}`);
      void win.loadURL(buildWebUiUrl(baseUrl, token, restorableSessionId));
    }
  }

  private setAllowedOrigin(origin: string | null): void {
    this.allowedOrigin = origin;
    this.onAllowedOriginChange?.(origin);
  }

  private persistStateSafe(): void {
    try {
      saveDesktopState(this.userDataDir, this.state);
    } catch (err) {
      this.logger.error(
        `Failed to save desktop state: ${err instanceof Error ? err.message : String(err)}`,
      );
    }
  }

  private routeUrl(url: string): NavigationAction {
    const action = classifyNavigation(url, this.allowedOrigin);
    if (action === "external") {
      this.logger.info(`Opening external link in default browser: ${url}`);
      void this.openExternal(url);
    } else if (action === "block") {
      this.logger.error(`Blocked navigation to disallowed URL: ${url}`);
    }
    return action;
  }

  private handleServerStateChange(snap: ServerStateSnapshot): void {
    const token = this.launcher.getToken();
    if (token) {
      this.logger.registerSecret(token);
    }

    if (snap.state === "starting") {
      this.logger.recordStartupStep("mel_found");
      return;
    }

    if (snap.state === "ready" && snap.baseUrl) {
      this.logger.recordStartupStep("server_healthy");
      const parsed = new URL(snap.baseUrl);
      const origin = parsed.origin;
      const port = Number(parsed.port);
      if (Number.isInteger(port) && port >= 1024 && port <= 65535) {
        if (this.state.lastPort !== port) {
          this.state = { ...this.state, lastPort: port };
          this.persistStateSafe();
        }
        this.onPreferredPortChange?.(port);
      }

      this.setAllowedOrigin(origin);
      this.notificationWatcher.start(snap.baseUrl, token ?? "");

      const health = this.launcher.getLastHealth();
      if (typeof health?.active_turns === "number") {
        this.lastKnownHealthActiveTasks = health.active_turns;
      }
      const ollamaErr = this.ollamaWarningDismissed ? null : detectOllamaNotRunning(health);
      if (ollamaErr) {
        this.showErrorInWindow("ollama_not_running", ollamaErr);
        return;
      }

      this.currentScreenError = null;
      if (!this.initialUiResolved || this.loadedUiOrigin !== origin || this.pendingDroppedFolders.length > 0) {
        void this.loadInitialWebUiForReadyServer(snap.baseUrl, token ?? "");
      }
      return;
    }

    if (snap.state === "restarting") {
      this.loadedUiOrigin = null;
      this.initialUiResolved = false;
      this.notificationWatcher.resetBaseline();
      const win = this.getWindow();
      if (win) {
        void win.loadURL(
          buildStartingPageDataUrl({
            heading: "Restarting Mel…",
            subtitle: snap.error ?? "Reconnecting to the local Mel engine",
          }),
        );
      }
      return;
    }

    if (snap.state === "error" && snap.error) {
      this.loadedUiOrigin = null;
      this.initialUiResolved = false;
      this.notificationWatcher.resetBaseline();
      this.showErrorInWindow(snap.errorKind ?? null, snap.error);
    }
  }

  private showErrorInWindow(kind: DesktopErrorKind | null, message: string): void {
    this.currentScreenError = { kind, message };
    const win = this.getWindow();
    if (!win) return;
    this.renderErrorPage(win, kind, message);
  }

  private renderErrorPage(
    win: ManagedWindow,
    kind: DesktopErrorKind | null,
    message: string,
  ): void {
    this.loadedUiOrigin = null;
    const formatted = formatDesktopError({ kind, rawMessage: message });
    void win.loadURL(
      buildStartingPageDataUrl({
        heading: formatted.heading,
        subtitle: formatted.subtitle,
        error: formatted.detail,
        actionLabel: formatted.actionLabel,
        actionHref: formatted.actionHref,
        secondaryActionLabel: formatted.secondaryActionLabel,
        secondaryActionHref: formatted.secondaryActionHref,
      }),
    );
  }
}
