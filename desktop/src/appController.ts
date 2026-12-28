import {
  fetchActiveHealthTasksCount,
  fetchActiveSessionsSummary,
  NonRetryableServerError,
  type FetchLike,
  type MelServerLauncher,
  type ServerStateSnapshot,
  type SimpleHealthClient,
} from "../../shared/mel-launcher";
import {
  detectOllamaNotRunning,
  formatDesktopError,
  type DesktopErrorKind,
} from "./errors";
import type { DesktopLogger } from "./logger";
import {
  buildWebUiUrl,
  classifyNavigation,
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
  saveDesktopState,
  type DesktopPersistedState,
} from "./state";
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
  onClose(cb: () => void): void;
  onClosed(cb: () => void): void;
  onDidFinishLoad(cb: () => void): void;
  onWillNavigate(cb: (url: string, preventDefault: () => void) => void): void;
  setWindowOpenHandler(handler: (url: string) => "deny"): void;
  captureLocalStorage(): Promise<Record<string, string>>;
  restoreLocalStorage(entries: Record<string, string>): Promise<boolean>;
  reload(): void;
}

export interface DesktopAppControllerOptions {
  launcher: MelServerLauncher<SimpleHealthClient>;
  logger: DesktopLogger;
  userDataDir: string;
  homeDir?: string;
  /** Optional explicit workspace override from CLI/env/settings. */
  configuredWorkspace?: string | null;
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
  createWindow: () => ManagedWindow;
  openExternal: (url: string) => Promise<void> | void;
  quitApp: () => void;
  onAllowedOriginChange?: (origin: string | null) => void;
}

/**
 * Coordinates the Mel macOS desktop app lifecycle (M46 Phases 3–5):
 * - Single-instance lock; second launch reveals/recreates the window.
 * - Remembers last project folder; prompts with native folder picker on first run; never `/` or home.
 * - Reuses last loopback port and snapshots/restores non-secret `localStorage` so settings (e.g. Dark mode)
 *   persist across restarts even if the old port is taken.
 * - Shows "Starting Mel…", then the Web UI, or clear actionable error screens with Retry / Choose folder.
 * - Restricts navigation, network requests, and permissions (`clipboard-sanitized-write` only) to Mel's own origin.
 * - Connects `isTurnActive` and Cmd-Q quit warning to the server's real running state (even with window closed).
 * - Closing the window keeps Mel in the Dock and running tasks alive; quitting stops `mel` cleanly.
 */
export class DesktopAppController {
  private readonly launcher: MelServerLauncher<SimpleHealthClient>;
  private readonly logger: DesktopLogger;
  private readonly userDataDir: string;
  private readonly homeDir?: string;
  private readonly configuredWorkspace: string | null;
  private readonly pickFolder: (message: string) => Promise<string | null>;
  private readonly confirmQuitWithActiveTasks: (activeCount: number) => Promise<boolean>;
  private readonly onWorkspaceSelected?: (workspaceRoot: string) => void;
  private readonly onPreferredPortChange?: (port: number | null) => void;
  private readonly fetchImpl: FetchLike;
  private readonly requestSingleInstanceLock: () => boolean;
  private readonly createWindow: () => ManagedWindow;
  private readonly openExternal: (url: string) => Promise<void> | void;
  private readonly quitApp: () => void;
  private readonly onAllowedOriginChange?: (origin: string | null) => void;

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

  constructor(options: DesktopAppControllerOptions) {
    this.launcher = options.launcher;
    this.logger = options.logger;
    this.userDataDir = options.userDataDir;
    this.homeDir = options.homeDir;
    this.configuredWorkspace = options.configuredWorkspace ?? null;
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
      pageStorage: { ...this.state.pageStorage },
    };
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
    this.unsubscribeLauncher = this.launcher.onStateChange((snap) => {
      this.handleServerStateChange(snap);
    });

    this.showOrCreateWindow();
    await this.ensureWorkspaceAndStart();
  }

  /**
   * Resolve a valid project folder (saved last project or first-time picker; never `/` or home)
   * and start the managed `mel --serve` process.
   */
  async ensureWorkspaceAndStart(options?: { forcePickFolder?: boolean }): Promise<void> {
    this.currentScreenError = null;
    const outcome = await resolveInitialWorkspace({
      configuredWorkspace: options?.forcePickFolder ? null : this.configuredWorkspace,
      savedLastWorkspace: options?.forcePickFolder ? null : this.state.lastWorkspace,
      homeDir: this.homeDir,
      pickFolder: this.pickFolder,
    });

    if (outcome.status === "needs_folder") {
      this.showErrorInWindow("no_folder", outcome.reason);
      return;
    }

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
   * Snapshot non-secret `localStorage` entries from the open window into `state.json`
   * so settings (like Dark mode) persist even if the next launch binds a different port.
   */
  async snapshotWindowStorage(): Promise<void> {
    const win = this.getWindow();
    if (!win || !this.allowedOrigin) return;
    const currentUrl = win.getURL();
    if (!currentUrl || !currentUrl.startsWith(this.allowedOrigin)) return;
    try {
      const captured = await win.captureLocalStorage();
      const clean = sanitizePageStorage(captured);
      if (Object.keys(clean).length > 0) {
        this.state = {
          ...this.state,
          pageStorage: { ...this.state.pageStorage, ...clean },
        };
        this.persistStateSafe();
      }
    } catch {
      // Ignore if renderer is already unloading.
    }
  }

  showOrCreateWindow(): ManagedWindow {
    if (this.window && !this.window.isDestroyed()) {
      if (this.window.isMinimized()) {
        this.window.restore();
      }
      this.window.show();
      this.window.focus();
      return this.window;
    }

    const win = this.createWindow();
    this.window = win;
    this.loadedUiOrigin = null;

    win.onClose(() => {
      void this.snapshotWindowStorage();
    });

    win.onClosed(() => {
      if (this.window === win) {
        this.window = null;
        this.loadedUiOrigin = null;
      }
      // Deliberately keep `this.launcher` running so Mel stays in the Dock and
      // running tasks continue uninterrupted (M46 Phase 3).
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
    if (this.currentScreenError) {
      this.renderErrorPage(win, this.currentScreenError.kind, this.currentScreenError.message);
    } else if (snap.state === "ready" && snap.baseUrl) {
      this.logger.registerSecret(token);
      const origin = new URL(snap.baseUrl).origin;
      this.setAllowedOrigin(origin);
      this.loadedUiOrigin = origin;
      void win.loadURL(buildWebUiUrl(snap.baseUrl, token ?? ""));
    } else if (snap.state === "error" && snap.error) {
      this.renderErrorPage(win, snap.errorKind ?? null, snap.error);
    } else {
      void win.loadURL(buildStartingPageDataUrl());
    }

    win.show();
    win.focus();
    return win;
  }

  handleSecondInstance(): void {
    this.logger.info("Second launch detected; showing existing Mel window.");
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
   * - Captures page `localStorage` settings before quitting.
   * - Warns via native dialog if a task is running; returns `false` if the user cancels.
   * - Stops `mel --serve` cleanly and returns `true` when quitting proceeds.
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

    // Restore saved localStorage entries if this origin is missing them (e.g. port fallback).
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
    const win = this.getWindow();
    if (snap.state === "ready" && snap.baseUrl) {
      const origin = new URL(snap.baseUrl).origin;
      this.setAllowedOrigin(origin);
      if (win) {
        this.loadedUiOrigin = origin;
        this.logger.info(`Opening Mel Web UI anyway at ${origin}`);
        void win.loadURL(buildWebUiUrl(snap.baseUrl, token));
      }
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

    if (snap.state === "ready" && snap.baseUrl) {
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
      const win = this.getWindow();
      if (win && this.loadedUiOrigin !== origin) {
        this.loadedUiOrigin = origin;
        this.logger.info(`Loading Mel Web UI at ${origin}`);
        void win.loadURL(buildWebUiUrl(snap.baseUrl, token ?? ""));
      }
      return;
    }

    if (snap.state === "restarting") {
      this.loadedUiOrigin = null;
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
      this.showErrorInWindow(snap.errorKind ?? null, snap.error);
    }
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

  private showErrorInWindow(kind: DesktopErrorKind | null, message: string): void {
    this.currentScreenError = { kind, message };
    const win = this.getWindow();
    if (!win) return;
    this.renderErrorPage(win, kind, message);
  }
}
