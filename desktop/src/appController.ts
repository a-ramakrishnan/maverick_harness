import * as fs from "node:fs";
import * as path from "node:path";

import {
  fetchActiveHealthTasksCount,
  fetchActiveSessionsSummary,
  isAllowedLocalOrigin,
  NonRetryableServerError,
  type FetchLike,
  type MelServerLauncher,
  type ServerStateSnapshot,
  type SimpleHealthClient,
} from "../../shared/mel-launcher";
import { MEL_APP_VERSION, MEL_RELEASES_URL } from "./appVersion";
import { saveDesktopSettingsPatch } from "./config";
import {
  detectOllamaNotRunning,
  formatDesktopError,
  type DesktopErrorKind,
} from "./errors";
import {
  buildInstallDisclosure,
  findRunningMelProcessesSafe,
  recoverOrCleanupLeftoverInstallArtifactsAsync,
  resolveUvDirs,
  startMelInstall,
  type InstallHandle,
  type InstallProgressEvent,
  type MelInspectionResult,
  type RunningMelProcess,
  type RunningMelProcessCheckResult,
} from "./installer";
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
  checkForMelUpdate,
  MEL_IS_REHEARSAL_BUILD,
  type UpdateCheckResult,
} from "./updateChecker";
import {
  buildRehearsalPassthroughEnv,
  clearPendingUpdate,
  incomingAppPathForPending,
  inspectAppInstallLocation,
  pendingUpdateFilePath,
  reconcilePendingUpdateOnStartup,
  removeDirectorySafe,
  savePendingUpdate,
  spawnRollbackHelper,
  spawnSwapHelper,
  startDownloadAndVerifyUpdate,
  updatesRootDir,
  type DownloadAndVerifyHandle,
  type PendingUpdateState,
  type UpdateDownloadProgress,
} from "./updateInstaller";
import { buildUpdateWindowDataUrl } from "./updateWindowPage";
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
  /** Push the desktop notifications toggle state into Mel's own loaded page (M50 PR 2B). */
  syncNotificationsState?(enabled: boolean): Promise<void> | void;
  /** Navigate to /settings inside an already-loaded Web UI without reloading (M50 PR 2B). */
  openSettingsInPage?(): Promise<boolean>;
  reload(): void;
}

/**
 * Minimal window interface for the standalone "Mel Updates" dialog window (M51 PR 1).
 */
export interface ManagedUpdateWindow {
  loadURL(url: string): Promise<void> | void;
  getURL(): string;
  show(): void;
  focus(): void;
  close(): void;
  isDestroyed(): boolean;
  onClosed(cb: () => void): void;
  onWillNavigate(cb: (url: string, preventDefault: () => void) => void): void;
  setWindowOpenHandler(handler: (url: string) => "deny"): void;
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
  /** Optional callback invoked whenever notificationsEnabled changes (e.g., to refresh Mac menu). */
  onNotificationsChanged?: (enabled: boolean) => void;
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
  /** Optional pre-start inspection of the installed `mel` binary (M46 PR 4B, async/non-blocking per F200). */
  inspectMel?: () => MelInspectionResult | Promise<MelInspectionResult>;
  /** Optional installer runner override (defaults to `startMelInstall`). */
  startMelInstallFn?: typeof startMelInstall;
  /** Optional running-process checker override for tests. */
  checkRunningMelProcessesFn?: () => RunningMelProcess[] | RunningMelProcessCheckResult;
  /** Optional GitHub Releases URL opened by "Check for Updates…" when no update window is configured. */
  releasesUrl?: string;
  /** Whether the app is running as a packaged/released Mel.app bundle. */
  isPackaged?: boolean;
  /** Current Mel.app version (defaults to MEL_APP_VERSION). */
  appVersion?: string;
  /** Optional update-check runner override (defaults to `checkForMelUpdate`). */
  checkForUpdateFn?: () => Promise<UpdateCheckResult>;
  /** Optional factory for the standalone "Mel Updates" dialog window (M51 PR 1). */
  createUpdateWindow?: () => ManagedUpdateWindow;
  /** Running executable path for app-location checks (defaults to `process.execPath`). */
  appExecPath?: string;
  /** Optional extra Applications dir allowed only in rehearsal builds/tests. */
  allowedTestApplicationsDir?: string | null;
  /** Whether this build is a local rehearsal build (propagates isolated test env to helper). */
  isRehearsalBuild?: boolean;
  /** Optional overrides for M51 PR 2 download, location check, swap/rollback helpers, and update exit. */
  checkAppLocationFn?: typeof inspectAppInstallLocation;
  downloadAndVerifyUpdateFn?: typeof startDownloadAndVerifyUpdate;
  savePendingUpdateFn?: typeof savePendingUpdate;
  spawnSwapHelperFn?: typeof spawnSwapHelper;
  spawnRollbackHelperFn?: typeof spawnRollbackHelper;
  exitForUpdateFn?: () => void;
  /** Optional environment passed to the bundled installer. */
  installerEnv?: NodeJS.ProcessEnv;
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
  private readonly inspectMelFn?: () => MelInspectionResult | Promise<MelInspectionResult>;
  private readonly startMelInstallFn: typeof startMelInstall;
  private readonly checkRunningMelProcessesFn?: () =>
    | RunningMelProcess[]
    | RunningMelProcessCheckResult;
  private readonly releasesUrl: string;
  private readonly isPackaged: boolean;
  private readonly appVersion: string;
  private readonly checkForUpdateFn?: () => Promise<UpdateCheckResult>;
  private readonly createUpdateWindow?: () => ManagedUpdateWindow;
  private readonly appExecPath: string;
  private readonly allowedTestApplicationsDir?: string | null;
  private readonly isRehearsalBuild: boolean;
  private readonly checkAppLocationFn: typeof inspectAppInstallLocation;
  private readonly downloadAndVerifyUpdateFn: typeof startDownloadAndVerifyUpdate;
  private readonly savePendingUpdateFn: typeof savePendingUpdate;
  private readonly spawnSwapHelperFn: typeof spawnSwapHelper;
  private readonly spawnRollbackHelperFn: typeof spawnRollbackHelper;
  private readonly exitForUpdateFn: () => void;
  private readonly installerEnv?: NodeJS.ProcessEnv;
  private readonly fetchImpl: FetchLike;
  private readonly requestSingleInstanceLock: () => boolean;
  private readonly createWindow: (initialBounds?: ResolvedWindowBounds) => ManagedWindow;
  private readonly openExternal: (url: string) => Promise<void> | void;
  private readonly quitApp: () => void;
  private readonly onAllowedOriginChange?: (origin: string | null) => void;

  private readonly notificationWatcher: DesktopNotificationWatcher;
  private notificationsEnabled: boolean;
  private readonly onNotificationsChanged?: (enabled: boolean) => void;
  private state: DesktopPersistedState;
  private window: ManagedWindow | null = null;
  private updateWindow: ManagedUpdateWindow | null = null;
  private updateCheckInFlight: Promise<UpdateCheckResult> | null = null;
  private lastUpdateCheckResult: UpdateCheckResult | null = null;
  private activeUpdateDownloadHandle: DownloadAndVerifyHandle | null = null;
  private updateDownloadInFlight = false;
  private updateCancelRequested = false;
  private updateEngineStopping = false;
  private lastUpdateProgressRenderMs = 0;
  private activePendingUpdate: PendingUpdateState | null = null;
  private engineOrChatsTouchedByNewVersion = false;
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
  private pendingInstallInspection: MelInspectionResult | null = null;
  private activeInstallHandle: InstallHandle | null = null;
  private lastInstallProgress: InstallProgressEvent | null = null;
  private lastProgressRenderMs = 0;
  private terminationPromise: Promise<void> | null = null;

  constructor(options: DesktopAppControllerOptions) {
    this.launcher = options.launcher;
    this.logger = options.logger;
    this.userDataDir = options.userDataDir;
    this.homeDir = options.homeDir;
    this.configuredWorkspace = options.configuredWorkspace ?? null;
    this.notificationsEnabled = options.notificationsEnabled ?? true;
    this.onNotificationsChanged = options.onNotificationsChanged;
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
    this.inspectMelFn = options.inspectMel;
    this.startMelInstallFn = options.startMelInstallFn ?? startMelInstall;
    this.checkRunningMelProcessesFn = options.checkRunningMelProcessesFn;
    this.releasesUrl = options.releasesUrl ?? MEL_RELEASES_URL;
    this.isPackaged = Boolean(options.isPackaged);
    this.appVersion = options.appVersion ?? MEL_APP_VERSION;
    this.checkForUpdateFn = options.checkForUpdateFn;
    this.createUpdateWindow = options.createUpdateWindow;
    this.appExecPath = options.appExecPath ?? process.execPath;
    this.allowedTestApplicationsDir = options.allowedTestApplicationsDir;
    this.isRehearsalBuild = options.isRehearsalBuild ?? MEL_IS_REHEARSAL_BUILD;
    this.checkAppLocationFn = options.checkAppLocationFn ?? inspectAppInstallLocation;
    this.downloadAndVerifyUpdateFn =
      options.downloadAndVerifyUpdateFn ?? startDownloadAndVerifyUpdate;
    this.savePendingUpdateFn = options.savePendingUpdateFn ?? savePendingUpdate;
    this.spawnSwapHelperFn = options.spawnSwapHelperFn ?? spawnSwapHelper;
    this.spawnRollbackHelperFn = options.spawnRollbackHelperFn ?? spawnRollbackHelper;
    this.exitForUpdateFn = options.exitForUpdateFn ?? options.quitApp;
    this.installerEnv = options.installerEnv;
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
    this.onNotificationsChanged?.(enabled);
    const win = this.getWindow();
    if (
      win &&
      !win.isDestroyed() &&
      this.allowedOrigin &&
      win.getURL().startsWith(this.allowedOrigin)
    ) {
      void Promise.resolve(win.syncNotificationsState?.(enabled)).catch(() => {});
    }
  }

  /** Open the Settings page inside the already-loaded Web UI window (Cmd+, menu shortcut). */
  async openSettingsInWindow(): Promise<void> {
    const snap = this.launcher.getState();
    const readyOrigin =
      snap.state === "ready" && snap.baseUrl ? new URL(snap.baseUrl).origin : null;
    const win = this.showOrCreateWindow({ skipInitialLoad: true });
    if (
      readyOrigin &&
      this.currentScreenError === null &&
      win.getURL().startsWith(readyOrigin) &&
      typeof win.openSettingsInPage === "function"
    ) {
      try {
        const handled = await win.openSettingsInPage();
        if (handled) {
          win.show();
          win.focus();
          return;
        }
      } catch {
        // Fall through to full load if in-page navigation failed.
      }
    }
    if (snap.state === "ready" && snap.baseUrl && readyOrigin) {
      const token = this.launcher.getToken() ?? "";
      this.currentScreenError = null;
      this.setAllowedOrigin(readyOrigin);
      this.loadedUiOrigin = readyOrigin;
      const base = new URL(snap.baseUrl);
      base.pathname = "/settings";
      if (token) base.hash = `token=${encodeURIComponent(token)}`;
      await win.loadURL(base.toString());
    }
  }

  async showLogs(): Promise<void> {
    await this.openLogsFolderImpl?.(this.logger.getLogDir(), this.logger.getCurrentLogPath());
  }

  /**
   * Check GitHub Releases ONLY on explicit user click (menu item or sidebar button),
   * verify the Ed25519 signature in the main process, and display the result in
   * the dedicated "Mel Updates" window (M51 PR 1).
   * Mel.app never contacts GitHub in the background.
   */
  async checkForUpdates(): Promise<UpdateCheckResult | null> {
    if (!this.createUpdateWindow && !this.checkForUpdateFn) {
      this.logger.info(`Opening Mel releases page: ${this.releasesUrl}`);
      await this.openExternal(this.releasesUrl);
      return null;
    }

    const updateWin = this.ensureUpdateWindow();
    if (updateWin) {
      updateWin.show();
      updateWin.focus();
    }

    if (this.updateCheckInFlight) {
      return this.updateCheckInFlight;
    }

    this.logger.info("User initiated update check.");
    if (updateWin && !updateWin.isDestroyed()) {
      void updateWin.loadURL(
        buildUpdateWindowDataUrl({
          status: "checking",
          currentVersion: this.appVersion,
        }),
      );
    }

    const runCheck = async (): Promise<UpdateCheckResult> => {
      try {
        const result = this.checkForUpdateFn
          ? await this.checkForUpdateFn()
          : await checkForMelUpdate({
              currentVersion: this.appVersion,
              isPackaged: this.isPackaged,
              env: this.installerEnv ?? process.env,
              fetchImpl: this.fetchImpl,
            });
        this.lastUpdateCheckResult = result;
        this.logger.info(`Update check result: ${result.status}`);
        const currentWin = this.getUpdateWindow();
        if (currentWin && !currentWin.isDestroyed()) {
          void currentWin.loadURL(buildUpdateWindowDataUrl(result));
        }
        return result;
      } catch (err) {
        const fallback: UpdateCheckResult = {
          status: "no_internet",
          currentVersion: this.appVersion,
          message:
            err instanceof Error && err.message
              ? err.message
              : "Could not reach GitHub. Check your internet connection and try again.",
        };
        this.lastUpdateCheckResult = fallback;
        const currentWin = this.getUpdateWindow();
        if (currentWin && !currentWin.isDestroyed()) {
          void currentWin.loadURL(buildUpdateWindowDataUrl(fallback));
        }
        return fallback;
      } finally {
        this.updateCheckInFlight = null;
      }
    };

    this.updateCheckInFlight = runCheck();
    return this.updateCheckInFlight;
  }

  getUpdateWindow(): ManagedUpdateWindow | null {
    return this.updateWindow && !this.updateWindow.isDestroyed() ? this.updateWindow : null;
  }

  getLastUpdateCheckResult(): UpdateCheckResult | null {
    return this.lastUpdateCheckResult;
  }

  private ensureUpdateWindow(): ManagedUpdateWindow | null {
    if (!this.createUpdateWindow) return null;
    const existing = this.getUpdateWindow();
    if (existing) return existing;

    const uwin = this.createUpdateWindow();
    this.updateWindow = uwin;

    uwin.onClosed(() => {
      if (this.updateWindow === uwin) {
        this.updateWindow = null;
      }
      if (this.updateDownloadInFlight && !this.updateEngineStopping) {
        this.updateCancelRequested = true;
        this.logger.info("Update window closed before install; cancelling and removing partial files.");
        if (this.activeUpdateDownloadHandle) {
          this.activeUpdateDownloadHandle.cancel();
        }
      }
    });

    uwin.onWillNavigate((url, preventDefault) => {
      if (url.startsWith(STARTING_PAGE_DATA_PREFIX)) {
        return;
      }
      preventDefault();
      if (url.startsWith(MEL_ACTION_PREFIX)) {
        this.handleUpdateWindowActionUrl(uwin, url);
        return;
      }
      this.logger.error(`Blocked disallowed navigation in update window: ${url}`);
    });

    uwin.setWindowOpenHandler((url) => {
      this.logger.error(`Blocked popup in update window: ${url}`);
      return "deny";
    });

    return uwin;
  }

  private handleUpdateWindowActionUrl(uwin: ManagedUpdateWindow, url: string): void {
    if (!uwin.getURL().startsWith(STARTING_PAGE_DATA_PREFIX)) {
      this.logger.error(`Blocked update window action from untrusted page: ${url}`);
      return;
    }
    if (url === "mel-action://close-update-window") {
      if (this.updateDownloadInFlight && !this.updateEngineStopping) {
        this.updateCancelRequested = true;
        if (this.activeUpdateDownloadHandle) {
          this.activeUpdateDownloadHandle.cancel();
        }
      }
      if (!uwin.isDestroyed()) uwin.close();
      return;
    }
    if (url === "mel-action://check-updates-again") {
      void this.checkForUpdates();
      return;
    }
    if (url === "mel-action://start-update") {
      void this.startAppUpdate();
      return;
    }
    if (url === "mel-action://cancel-update") {
      this.cancelAppUpdateDownload();
      return;
    }
    if (url === "mel-action://open-release-page") {
      const res = this.lastUpdateCheckResult;
      const targetUrl =
        res && res.status === "update_available" ? res.releaseUrl : this.releasesUrl;
      this.logger.info(`Opening Mel release page: ${targetUrl}`);
      void this.openExternal(targetUrl);
      return;
    }
    this.logger.error(`Blocked unknown update window action: ${url}`);
  }

  getActivePendingUpdate(): PendingUpdateState | null {
    return this.activePendingUpdate ? { ...this.activePendingUpdate } : null;
  }

  cancelAppUpdateDownload(): void {
    if (!this.updateDownloadInFlight || this.updateEngineStopping) return;
    this.updateCancelRequested = true;
    this.logger.info("User cancelled app update.");
    if (this.activeUpdateDownloadHandle) {
      this.activeUpdateDownloadHandle.cancel();
    }
  }

  /**
   * Restart the managed Mel engine after an aborted update stop and force-reload
   * the chat page so it picks up the restarted server's fresh token and URL.
   */
  private async restartEngineAndReloadChatPage(): Promise<void> {
    this.loadedUiOrigin = null;
    this.initialUiResolved = false;
    this.notificationWatcher.resetBaseline();
    try {
      await this.launcher.start();
      const snap = this.launcher.getState();
      if (snap.state === "ready" && snap.baseUrl) {
        const token = this.launcher.getToken() ?? "";
        const origin = new URL(snap.baseUrl).origin;
        this.notificationWatcher.start(snap.baseUrl, token);
        if (!this.initialUiResolved || this.loadedUiOrigin !== origin) {
          await this.loadInitialWebUiForReadyServer(snap.baseUrl, token);
        }
      }
    } catch (restartErr) {
      const msg = restartErr instanceof Error ? restartErr.message : String(restartErr);
      const kind: DesktopErrorKind | null =
        restartErr instanceof NonRetryableServerError
          ? (restartErr.kind ?? null)
          : (this.launcher.getState().errorKind ?? null);
      this.logger.error(`Failed to restart Mel engine after aborted update: ${msg}`);
      this.showErrorInWindow(kind, msg);
    }
  }

  private renderUpdateDownloadProgress(
    targetVersion: string,
    progress: UpdateDownloadProgress,
    force = false,
  ): void {
    const uwin = this.getUpdateWindow();
    if (!uwin || uwin.isDestroyed()) return;
    const now = Date.now();
    if (!force && now - this.lastUpdateProgressRenderMs < 250) return;
    this.lastUpdateProgressRenderMs = now;
    void uwin.loadURL(
      buildUpdateWindowDataUrl({
        status: "downloading",
        currentVersion: this.appVersion,
        targetVersion,
        progress,
      }),
    );
  }

  private checkOtherRunningMelProcesses(ignorePids: number[] = []): RunningMelProcessCheckResult {
    if (this.checkRunningMelProcessesFn) {
      const raw = this.checkRunningMelProcessesFn();
      if (Array.isArray(raw)) {
        const ignoreSet = new Set(ignorePids.filter((p) => Number.isInteger(p) && p > 0));
        return {
          ok: true,
          processes: raw.filter((proc) => !ignoreSet.has(proc.pid)),
        };
      }
      if (!raw.ok) return raw;
      const ignoreSet = new Set(ignorePids.filter((p) => Number.isInteger(p) && p > 0));
      return {
        ok: true,
        processes: raw.processes.filter((proc) => !ignoreSet.has(proc.pid)),
      };
    }
    const uvDirs = resolveUvDirs(this.installerEnv ?? process.env, this.homeDir);
    return findRunningMelProcessesSafe({
      uvDirs,
      ignorePids: new Set(ignorePids.filter((p) => Number.isInteger(p) && p > 0)),
    });
  }

  private renderUpdateBlocked(options: {
    targetVersion: string;
    heading: string;
    message: string;
    steps: string[];
    releaseUrl: string;
  }): void {
    this.logger.info(`App update blocked: ${options.heading} — ${options.message}`);
    const uwin = this.getUpdateWindow();
    if (uwin && !uwin.isDestroyed()) {
      void uwin.loadURL(
        buildUpdateWindowDataUrl({
          status: "blocked",
          currentVersion: this.appVersion,
          targetVersion: options.targetVersion,
          heading: options.heading,
          message: options.message,
          steps: options.steps,
          releaseUrl: options.releaseUrl,
        }),
      );
    }
  }

  /**
   * Run pre-replace safety checks:
   * - App location & permissions (Applications, not AppTranslocation, not disk image, writable)
   * - Zero active tasks (never cancel a task!)
   * - No other Mel processes (VS Code, Terminal, Zed, another mel --serve)
   */
  private async runPreReplaceChecks(options: {
    targetVersion: string;
    releaseUrl: string;
    ignoreOwnServerPid: boolean;
  }): Promise<{ ok: true; appPath: string; parentDir: string } | { ok: false }> {
    const loc = this.checkAppLocationFn({
      execPath: this.appExecPath,
      homeDir: this.homeDir,
      allowedTestApplicationsDir: this.allowedTestApplicationsDir,
    });
    if (!loc.ok) {
      this.renderUpdateBlocked({
        targetVersion: options.targetVersion,
        heading: loc.heading,
        message: loc.message,
        steps: loc.steps,
        releaseUrl: options.releaseUrl,
      });
      return { ok: false };
    }

    const activeTasks = await this.getActiveTaskCount();
    if (activeTasks > 0) {
      const plural = activeTasks === 1 ? "1 task is" : `${activeTasks} tasks are`;
      this.renderUpdateBlocked({
        targetVersion: options.targetVersion,
        heading: "Wait for the running task to finish",
        message: `${plural} currently running in Mel. Mel will never cancel a running task to update.`,
        steps: [
          "Wait for your running task, swarm, or eval to finish (or stop it yourself in Mel).",
          "Click Try Again once Mel is idle, or download the update manually from GitHub Releases.",
        ],
        releaseUrl: options.releaseUrl,
      });
      return { ok: false };
    }

    const ownPid = options.ignoreOwnServerPid ? this.launcher.getState().pid : null;
    const ignorePids = ownPid ? [ownPid] : [];
    const procCheck = this.checkOtherRunningMelProcesses(ignorePids);
    if (!procCheck.ok) {
      this.renderUpdateBlocked({
        targetVersion: options.targetVersion,
        heading: "Could not check for other running Mel windows",
        message: procCheck.error,
        steps: [
          "Make sure no other Mel windows, VS Code Mel panels, Zed Mel sessions, or terminal `mel` processes are running.",
          "Click Try Again, or download and replace Mel.app manually from GitHub Releases.",
        ],
        releaseUrl: options.releaseUrl,
      });
      return { ok: false };
    }
    if (procCheck.processes.length > 0) {
      this.renderUpdateBlocked({
        targetVersion: options.targetVersion,
        heading: "Close other Mel sessions first",
        message:
          "Another Mel process is currently running (for example in VS Code, Terminal, or Zed). Updating while another Mel is open could interrupt its work or corrupt its files.",
        steps: [
          "Close Mel in VS Code, Terminal, Zed, and any other Mel window.",
          "Click Try Again here, or download the update manually from GitHub Releases.",
        ],
        releaseUrl: options.releaseUrl,
      });
      return { ok: false };
    }

    return { ok: true, appPath: loc.appPath, parentDir: loc.parentDir };
  }

  /**
   * M51 PR 2: Download, verify, pre-check, replace Mel.app via detached helper, and quit.
   * ONLY callable from the standalone Update window (`mel-action://start-update`).
   */
  async startAppUpdate(): Promise<void> {
    if (this.updateDownloadInFlight || this.activeUpdateDownloadHandle) return;
    const res = this.lastUpdateCheckResult;
    if (!res || res.status !== "update_available") {
      this.logger.error("Ignored start-update request without a verified available update.");
      return;
    }

    const uwin = this.ensureUpdateWindow();
    if (uwin) {
      uwin.show();
      uwin.focus();
    }

    this.updateDownloadInFlight = true;
    this.updateCancelRequested = false;
    this.updateEngineStopping = false;
    let engineStopped = false;
    const targetVersion = res.latestVersion;
    const releaseUrl = res.releaseUrl;
    const updateId = `${targetVersion}-${Date.now()}`;
    const stagingDir = path.join(updatesRootDir(this.userDataDir), `stage-${updateId}`);
    const bootAckPath = path.join(updatesRootDir(this.userDataDir), `boot-ack-${updateId}.json`);
    const helperLogDir = this.logger.getLogDir() ?? updatesRootDir(this.userDataDir);
    const helperLogPath = path.join(helperLogDir, `update-helper-${updateId}.log`);

    const isUpdateCancelled = () =>
      this.quitting || this.updateCancelRequested || (uwin !== null && uwin.isDestroyed());

    const abortCancelledUpdate = () => {
      removeDirectorySafe(stagingDir);
      clearPendingUpdate(this.userDataDir);
      const curWin = this.getUpdateWindow();
      if (curWin && !curWin.isDestroyed() && !this.quitting) {
        void curWin.loadURL(buildUpdateWindowDataUrl(res));
      }
    };

    this.logger.info(
      `User started in-app update from v${this.appVersion} to v${targetVersion}.`,
    );

    try {
      // 1. Pre-flight safety checks BEFORE downloading.
      const preCheck = await this.runPreReplaceChecks({
        targetVersion,
        releaseUrl,
        ignoreOwnServerPid: true,
      });
      if (isUpdateCancelled()) {
        abortCancelledUpdate();
        return;
      }
      if (!preCheck.ok) return;

      const backupAppPath = path.join(preCheck.parentDir, `.Mel.app.old-${updateId}`);
      const pendingDownloading: PendingUpdateState = {
        schemaVersion: 1,
        id: updateId,
        phase: "downloading",
        fromVersion: this.appVersion,
        toVersion: targetVersion,
        appPath: preCheck.appPath,
        backupAppPath,
        stagingDir,
        stagedAppPath: path.join(stagingDir, "extracted", "Mel.app"),
        bootAckPath,
        helperLogPath,
        startedAt: new Date().toISOString(),
        canGoBack: true,
      };
      this.savePendingUpdateFn(this.userDataDir, pendingDownloading);

      // 2. Download & verify zip size, SHA-256, codesign, bundle ID, executable, and version (async per F221).
      let lastStage: string | null = null;
      const handle = this.downloadAndVerifyUpdateFn({
        manifest: res.manifest,
        downloadUrl: res.downloadUrl,
        allowCustomHost: res.allowCustomHost,
        currentVersion: this.appVersion,
        stagingDir,
        targetParentDir: preCheck.parentDir,
        fetchImpl: this.fetchImpl,
        logger: this.logger,
        onProgress: (ev) => {
          const stageChanged = ev.stage !== lastStage;
          lastStage = ev.stage;
          this.renderUpdateDownloadProgress(targetVersion, ev, stageChanged);
        },
      });
      this.activeUpdateDownloadHandle = handle;
      if (isUpdateCancelled()) {
        handle.cancel();
      }
      const dlOutcome = await handle.promise;
      if (this.activeUpdateDownloadHandle === handle) {
        this.activeUpdateDownloadHandle = null;
      }

      if (isUpdateCancelled()) {
        abortCancelledUpdate();
        return;
      }

      if (!dlOutcome.ok) {
        removeDirectorySafe(stagingDir);
        clearPendingUpdate(this.userDataDir);
        this.logger.error(
          `App update download/verify failed (${dlOutcome.code}): ${dlOutcome.message}`,
        );
        const curWin = this.getUpdateWindow();
        if (curWin && !curWin.isDestroyed()) {
          if (dlOutcome.code === "cancelled") {
            void curWin.loadURL(buildUpdateWindowDataUrl(res));
          } else {
            const headingByCode: Record<string, string> = {
              disk_full: "Not enough free disk space",
              no_internet: "Could not reach GitHub",
              stalled: "Download stalled",
              disallowed_redirect: "Update refused — untrusted redirect",
              size_exceeded: "Update refused — file size exceeded",
              checksum_mismatch: "Update refused — checksum mismatch",
              bad_signature: "Update refused — invalid app signature",
              bad_identity: "Update refused — app identity mismatch",
              bad_version: "Update refused — version mismatch",
              extract_failed: "Could not unpack update",
            };
            void curWin.loadURL(
              buildUpdateWindowDataUrl({
                status: "download_error",
                currentVersion: this.appVersion,
                targetVersion,
                heading: headingByCode[dlOutcome.code] ?? "Could not download update",
                message: dlOutcome.message,
                detail: dlOutcome.detail ?? null,
                releaseUrl,
              }),
            );
          }
        }
        return;
      }

      // 3. Re-check EVERYTHING right before replacing (a task or another Mel may have started during download!).
      const postDlCheck = await this.runPreReplaceChecks({
        targetVersion,
        releaseUrl,
        ignoreOwnServerPid: true,
      });
      if (isUpdateCancelled()) {
        abortCancelledUpdate();
        return;
      }
      if (!postDlCheck.ok) {
        removeDirectorySafe(stagingDir);
        clearPendingUpdate(this.userDataDir);
        return;
      }

      const curWin = this.getUpdateWindow();
      if (curWin && !curWin.isDestroyed()) {
        void curWin.loadURL(
          buildUpdateWindowDataUrl({
            status: "preparing_replace",
            currentVersion: this.appVersion,
            targetVersion,
            detail: "Saving your session and preparing to replace Mel.app…",
            cancellable: true,
          }),
        );
      }

      // 4. Snapshot last chat, window bounds, and settings before stopping our server.
      await this.snapshotWindowStorage();
      if (isUpdateCancelled()) {
        abortCancelledUpdate();
        return;
      }

      // 5. Final active-task check JUST BEFORE stopping Mel's engine & quitting — NEVER cancel a task!
      const finalActiveTasks = await this.getActiveTaskCount();
      if (isUpdateCancelled()) {
        abortCancelledUpdate();
        return;
      }
      if (finalActiveTasks > 0) {
        removeDirectorySafe(stagingDir);
        clearPendingUpdate(this.userDataDir);
        this.renderUpdateBlocked({
          targetVersion,
          heading: "Wait for the running task to finish",
          message:
            "A task started in Mel before the update could finish. Mel did not stop your task.",
          steps: [
            "Wait for the task to finish (or stop it yourself).",
            "Click Try Again once Mel is idle, or download the update manually from GitHub Releases.",
          ],
          releaseUrl,
        });
        return;
      }

      // 6. Past the point of no cancel (F221): stop our own managed Mel server cleanly and confirm zero other Mel processes exist.
      this.updateEngineStopping = true;
      const stoppingWin = this.getUpdateWindow();
      if (stoppingWin && !stoppingWin.isDestroyed()) {
        void stoppingWin.loadURL(
          buildUpdateWindowDataUrl({
            status: "preparing_replace",
            currentVersion: this.appVersion,
            targetVersion,
            detail: "Stopping Mel engine and installing the update…",
            cancellable: false,
          }),
        );
      }
      engineStopped = true;
      this.notificationWatcher.stop();
      await this.launcher.stop();

      const afterStopCheck = this.checkOtherRunningMelProcesses([]);
      if (!afterStopCheck.ok || afterStopCheck.processes.length > 0) {
        removeDirectorySafe(stagingDir);
        clearPendingUpdate(this.userDataDir);
        // Restart our own managed server and reload the chat page so Mel keeps working normally.
        await this.restartEngineAndReloadChatPage();
        this.renderUpdateBlocked({
          targetVersion,
          heading: "Close other Mel sessions first",
          message: afterStopCheck.ok
            ? "Another Mel process is still running (VS Code, Terminal, or Zed)."
            : afterStopCheck.error,
          steps: [
            "Close any other running Mel windows or editor panels.",
            "Click Try Again, or download the update manually from GitHub Releases.",
          ],
          releaseUrl,
        });
        return;
      }

      // 7. Persist "replacing" state and spawn detached swap helper, then quit immediately.
      const pendingReplacing: PendingUpdateState = {
        ...pendingDownloading,
        phase: "replacing",
        appPath: postDlCheck.appPath,
        backupAppPath: path.join(postDlCheck.parentDir, `.Mel.app.old-${updateId}`),
        stagedAppPath: dlOutcome.stagedAppPath,
        canGoBack: true,
      };
      this.savePendingUpdateFn(this.userDataDir, pendingReplacing);

      this.logger.info(
        `Spawning detached update helper to replace ${pendingReplacing.appPath} (v${this.appVersion} -> v${targetVersion}).`,
      );
      this.spawnSwapHelperFn({
        oldPid: process.pid,
        pending: pendingReplacing,
        pendingJsonPath: pendingUpdateFilePath(this.userDataDir),
        rehearsalEnv: buildRehearsalPassthroughEnv(
          this.installerEnv ?? process.env,
          this.isRehearsalBuild,
        ),
      });

      this.quitting = true;
      this.closeUpdateWindowIfOpen();
      this.exitForUpdateFn();
    } catch (err) {
      const errMsg = err instanceof Error ? err.message : String(err);
      this.logger.error(`App update failed unexpectedly: ${errMsg}`);
      if (this.activeUpdateDownloadHandle) {
        try {
          this.activeUpdateDownloadHandle.cancel();
        } catch {
          // ignore
        }
        this.activeUpdateDownloadHandle = null;
      }
      removeDirectorySafe(stagingDir);
      clearPendingUpdate(this.userDataDir);
      this.quitting = false;
      if (engineStopped) {
        await this.restartEngineAndReloadChatPage();
      }
      const errWin = this.getUpdateWindow();
      if (errWin && !errWin.isDestroyed()) {
        void errWin.loadURL(
          buildUpdateWindowDataUrl({
            status: "download_error",
            currentVersion: this.appVersion,
            targetVersion,
            heading: "Could not install update",
            message:
              "Mel could not start the update installer. Your current version of Mel was not changed.",
            detail: errMsg,
            releaseUrl,
          }),
        );
      }
    } finally {
      this.updateDownloadInFlight = false;
      this.updateCancelRequested = false;
      this.updateEngineStopping = false;
    }
  }

  /**
   * Finalize an app update ONLY AFTER the Mel engine update has succeeded:
   * mark Go Back disabled, remove the backup of the old Mel.app, and clear pending state.
   */
  private finalizeCompletedAppUpdate(): void {
    const pending = this.activePendingUpdate;
    if (!pending) return;
    this.engineOrChatsTouchedByNewVersion = true;
    this.activePendingUpdate = null;
    this.logger.info(
      `Mel v${this.appVersion} engine update verified; removing previous app backup at ${pending.backupAppPath}.`,
    );
    removeDirectorySafe(pending.backupAppPath);
    removeDirectorySafe(pending.stagingDir);
    removeDirectorySafe(incomingAppPathForPending(pending));
    try {
      fs.rmSync(pending.bootAckPath, { force: true });
    } catch {
      // ignore
    }
    clearPendingUpdate(this.userDataDir);
  }

  /**
   * Return true ONLY when it is safe to offer "Go Back" to the previous Mel.app:
   * the backup exists, `canGoBack` is still true, and neither the new Mel engine
   * nor `~/.maverick` chats have been touched by the new version.
   */
  canOfferGoBack(inspection?: MelInspectionResult | null): boolean {
    const pending = this.activePendingUpdate;
    if (!pending || !pending.canGoBack || this.engineOrChatsTouchedByNewVersion) {
      return false;
    }
    if (!fs.existsSync(pending.backupAppPath)) {
      return false;
    }
    if (this.launcher.getState().state === "ready") {
      return false;
    }
    if (inspection && inspection.installedVersion === pending.toVersion) {
      return false;
    }
    return true;
  }

  /**
   * User clicked "Go Back to Mel vX" after an engine update failed while old engine
   * and chats are still unchanged. Spawns the detached rollback helper and exits.
   */
  async rollbackPendingAppUpdate(): Promise<void> {
    const pending = this.activePendingUpdate;
    if (!pending || !this.canOfferGoBack()) {
      this.logger.error(
        "Refused Go Back request because the previous app backup is unavailable or the new engine/chats were already modified.",
      );
      return;
    }

    this.logger.info(
      `User chose Go Back to Mel v${pending.fromVersion}; restoring ${pending.backupAppPath}.`,
    );
    this.notificationWatcher.stop();
    await this.launcher.stop();

    try {
      this.spawnRollbackHelperFn({
        currentPid: process.pid,
        pending,
        pendingJsonPath: pendingUpdateFilePath(this.userDataDir),
        rehearsalEnv: buildRehearsalPassthroughEnv(
          this.installerEnv ?? process.env,
          this.isRehearsalBuild,
        ),
      });
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      this.logger.error(`Failed to start rollback helper: ${msg}`);
      this.quitting = false;
      void this.showWarningMessageImpl?.(
        "Could not restore previous version of Mel",
        `Mel could not start the rollback helper (${msg}).`,
      );
      return;
    }

    this.quitting = true;
    this.closeUpdateWindowIfOpen();
    this.exitForUpdateFn();
  }

  private closeUpdateWindowIfOpen(): void {
    const uwin = this.getUpdateWindow();
    if (uwin) {
      this.updateWindow = null;
      try {
        uwin.close();
      } catch {
        // ignore
      }
    }
  }

  isInstallInProgress(): boolean {
    return this.activeInstallHandle !== null;
  }

  getPendingInstallInspection(): MelInspectionResult | null {
    return this.pendingInstallInspection;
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

    // M51 PR 2: Reconcile any pending/interrupted app update before touching the engine or chats.
    const recovery = reconcilePendingUpdateOnStartup({
      userDataDir: this.userDataDir,
      currentVersion: this.appVersion,
      logger: this.logger,
    });
    if (recovery.action === "abort_late_new_version") {
      // F220: Rollback already restored the previous version; exit cleanly without touching engine or chats.
      this.quitting = true;
      this.quitApp();
      return;
    }
    let startupWarning: { title: string; detail: string } | null = null;
    if (recovery.action === "continue_engine_update" && recovery.pending) {
      this.activePendingUpdate = recovery.pending;
      if (recovery.notice) {
        startupWarning = {
          title: "Could not restore previous version of Mel",
          detail: recovery.notice,
        };
      }
    } else if (recovery.action === "rollback_completed" && recovery.notice) {
      startupWarning = {
        title: "Previous version of Mel restored",
        detail: recovery.notice,
      };
    } else if (recovery.action === "update_failed" && recovery.notice) {
      startupWarning = {
        title: "Mel could not be updated",
        detail: recovery.notice,
      };
    }

    this.unsubscribeLauncher = this.launcher.onStateChange((snap) => {
      this.handleServerStateChange(snap);
    });

    this.showOrCreateWindow();
    if (startupWarning) {
      // F227: Invoke after creating the main window so the dialog attaches to it once loaded.
      void this.showWarningMessageImpl?.(startupWarning.title, startupWarning.detail);
    }
    await this.ensureWorkspaceAndStart();
  }

  /**
   * Resolve a valid project folder (pending Dock drop, saved last project, or first-time picker;
   * never `/` or home) and start the managed `mel --serve` process.
   */
  async ensureWorkspaceAndStart(options?: { forcePickFolder?: boolean }): Promise<void> {
    this.currentScreenError = null;
    this.pendingInstallInspection = null;

    if (!(await this.checkMelInstallReadyBeforeStart())) {
      return;
    }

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
    this.pendingInstallInspection = null;
    this.loadedUiOrigin = null;
    this.initialUiResolved = false;

    const win = this.getWindow();
    if (win) {
      void win.loadURL(buildStartingPageDataUrl());
    }

    if (!(await this.checkMelInstallReadyBeforeStart())) {
      return;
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
      if (this.activeInstallHandle) {
        // F197: Reopening the window during an install shows live progress and Cancel.
        const progress: InstallProgressEvent = this.lastInstallProgress ?? {
          stage: "downloading",
          headline: "Installing Mel…",
          detail: "Installation is in progress.",
          recentLines: [],
        };
        this.renderInstallProgressPage(progress, true, win);
      } else if (this.pendingInstallInspection) {
        this.renderInstallPromptPage(win, this.pendingInstallInspection);
      } else if (this.currentScreenError) {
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
    if (this.activeUpdateDownloadHandle) {
      this.activeUpdateDownloadHandle.cancel();
      this.activeUpdateDownloadHandle = null;
    }
    this.closeUpdateWindowIfOpen();
    const activeInstall = this.activeInstallHandle;
    if (activeInstall) {
      activeInstall.cancel();
      this.activeInstallHandle = null;
      this.lastInstallProgress = null;
      await Promise.race([
        activeInstall.promise.catch(() => {}),
        new Promise<void>((resolve) => setTimeout(resolve, 4_000)),
      ]);
    }
    this.notificationWatcher.stop();
    this.unsubscribeLauncher?.();
    this.unsubscribeLauncher = null;
    this.logger.info("Quitting Mel desktop app; stopping managed server.");
    await this.launcher.stop();
    return true;
  }

  /**
   * F199: Handle SIGTERM / SIGINT cleanly without blocking on confirmation dialogs,
   * both when idle and while an installation or server is running.
   */
  handleTerminationSignal(signal: string): Promise<void> {
    if (this.terminationPromise) {
      return this.terminationPromise;
    }
    this.quitting = true;
    if (this.activeUpdateDownloadHandle) {
      this.activeUpdateDownloadHandle.cancel();
      this.activeUpdateDownloadHandle = null;
    }
    this.closeUpdateWindowIfOpen();
    this.logger.info(`Received ${signal}; shutting down Mel desktop app cleanly.`);
    this.terminationPromise = (async () => {
      const activeInstall = this.activeInstallHandle;
      if (activeInstall) {
        activeInstall.cancel();
        this.activeInstallHandle = null;
        this.lastInstallProgress = null;
        await Promise.race([
          activeInstall.promise.catch(() => {}),
          new Promise<void>((resolve) => setTimeout(resolve, 4_000)),
        ]);
      }
      this.notificationWatcher.stop();
      this.unsubscribeLauncher?.();
      this.unsubscribeLauncher = null;
      await this.launcher.stop().catch(() => {});
    })();
    return this.terminationPromise;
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
    if (!win.isDestroyed()) {
      void Promise.resolve(win.syncNotificationsState?.(this.notificationsEnabled)).catch(
        () => {},
      );
    }
  }

  private handleInternalActionUrl(win: ManagedWindow, url: string): boolean {
    if (!url.startsWith(MEL_ACTION_PREFIX)) return false;
    const currentUrl = win.getURL();
    const isStartingScreen = currentUrl.startsWith(STARTING_PAGE_DATA_PREFIX);
    const isTrustedChatPage =
      this.allowedOrigin !== null && isAllowedLocalOrigin(currentUrl, this.allowedOrigin);

    // M51 PR 1 + M50 PR 2B: The chat page may ONLY ask the app for two fixed actions:
    // 1) open its update window, 2) toggle desktop notifications.
    // Every other mel-action:// link from it stays strictly blocked.
    if (url === "mel-action://check-for-updates") {
      if (isTrustedChatPage || isStartingScreen) {
        void this.checkForUpdates();
        return true;
      }
      this.logger.error(`Blocked internal action link from untrusted page: ${url}`);
      return true;
    }

    if (
      url === "mel-action://set-notifications?enabled=1" ||
      url === "mel-action://set-notifications?enabled=0"
    ) {
      if (isTrustedChatPage) {
        this.setNotificationsEnabled(url.endsWith("=1"));
        return true;
      }
      this.logger.error(`Blocked internal action link from untrusted page: ${url}`);
      return true;
    }

    // Security rule (M46 PR 4B): every other internal action link is ONLY honored
    // from our own inline starting/install/error screen — NEVER from the Web UI chat page.
    if (!isStartingScreen) {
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
    if (url === "mel-action://install-mel") {
      void this.runPendingMelInstall();
      return true;
    }
    if (url === "mel-action://cancel-install") {
      this.cancelActiveInstall();
      return true;
    }
    if (url === "mel-action://rollback-update") {
      void this.rollbackPendingAppUpdate();
      return true;
    }
    if (url === "mel-action://show-logs") {
      void this.showLogs();
      return true;
    }
    return true;
  }

  /**
   * Check installed `mel` version and provenance asynchronously before starting the server.
   * Returns `true` if startup should proceed, or `false` if an install/update or
   * manual-instructions/error screen was rendered instead.
   */
  private async checkMelInstallReadyBeforeStart(): Promise<boolean> {
    if (!this.inspectMelFn) return true;

    // F198 & F202: Stop any leftover bundled uv from a force-killed swap, restore a
    // leftover backup if mel is missing, or clean up leftover backups/staging dirs.
    // Runs on startup AND on Retry so a transient restore error can recover on Retry.
    const uvDirs = resolveUvDirs(this.installerEnv ?? process.env, this.homeDir);
    await recoverOrCleanupLeftoverInstallArtifactsAsync(uvDirs, this.logger);

    const inspection = await this.inspectMelFn();
    if (this.quitting) return false;

    // `ok` and `newer` (never downgrade!) proceed to normal startup.
    if (inspection.status === "ok" || inspection.status === "newer") {
      if (inspection.status === "newer") {
        this.logger.info(
          `Found newer Mel ${inspection.installedVersion} (>= ${inspection.requiredVersion}); keeping existing installation.`,
        );
      }
      if (this.activePendingUpdate) {
        this.finalizeCompletedAppUpdate();
      }
      return true;
    }

    // Fix 2: If `mel --version` could not be read (e.g. timed out or broken binary),
    // NEVER blindly start the old Mel — show a clear screen with Retry and Show Logs
    // (plus Go Back when recovering from an app update with untouched old engine/chats).
    if (inspection.status === "unknown_version") {
      const detail =
        inspection.manualReason ??
        `Could not determine the version of Mel at ${inspection.melPath ?? "mel"}.`;
      this.currentScreenError = { kind: "outdated_mel", message: detail };
      const win = this.getWindow();
      const offerGoBack = this.canOfferGoBack(inspection);
      const pending = this.activePendingUpdate;
      if (win) {
        this.loadedUiOrigin = null;
        void win.loadURL(
          buildStartingPageDataUrl({
            heading: "Could not check Mel version",
            subtitle:
              "Mel did not report its version in time, so Mel.app did not start it automatically.",
            error: detail,
            showSpinner: false,
            actionLabel: "Try Again",
            actionHref: "mel-action://retry",
            secondaryActionLabel:
              offerGoBack && pending ? `Go Back to Mel v${pending.fromVersion}` : "Show Logs",
            secondaryActionHref:
              offerGoBack && pending ? "mel-action://rollback-update" : "mel-action://show-logs",
            tertiaryActionLabel: offerGoBack && pending ? "Show Logs" : null,
            tertiaryActionHref: offerGoBack && pending ? "mel-action://show-logs" : null,
          }),
        );
      }
      return false;
    }

    if (inspection.canAutoInstall && inspection.bundledPayload && inspection.mode) {
      this.pendingInstallInspection = inspection;
      this.currentScreenError = {
        kind: inspection.mode === "update" ? "outdated_mel" : "missing_mel",
        message:
          inspection.mode === "update"
            ? `Installed Mel ${inspection.installedVersion ?? "older"} is older than ${inspection.requiredVersion}.`
            : "Mel is not installed yet.",
      };
      // M51 PR 2: After an in-app update, update Mel's engine automatically without asking again!
      if (this.activePendingUpdate) {
        this.logger.info(
          `Post-update launch detected; updating Mel engine to v${inspection.bundledPayload.manifest.version} automatically.`,
        );
        void this.runPendingMelInstall({ automaticPostUpdate: true });
        return false;
      }
      const win = this.getWindow();
      if (win) {
        this.renderInstallPromptPage(win, inspection);
      }
      return false;
    }

    // Never replace custom, developer/editable, or non-uv installations — show manual steps
    // (plus Go Back if an in-app update is pending and old engine & chats are untouched).
    const errKind: DesktopErrorKind =
      inspection.status === "outdated" ? "outdated_mel" : "missing_mel";
    const reason =
      inspection.manualReason ??
      (inspection.status === "outdated"
        ? `Installed Mel ${inspection.installedVersion ?? ""} is older than ${inspection.requiredVersion}.`
        : "Mel is not installed.");
    if (this.activePendingUpdate && this.canOfferGoBack(inspection)) {
      const pending = this.activePendingUpdate;
      this.currentScreenError = { kind: errKind, message: reason };
      const win = this.getWindow();
      if (win) {
        this.loadedUiOrigin = null;
        void win.loadURL(
          buildStartingPageDataUrl({
            heading: "Manual engine update required",
            subtitle:
              "Mel.app updated, but your Mel CLI installation cannot be updated automatically.",
            error: reason,
            showSpinner: false,
            actionLabel: "Try Again",
            actionHref: "mel-action://retry",
            secondaryActionLabel: `Go Back to Mel v${pending.fromVersion}`,
            secondaryActionHref: "mel-action://rollback-update",
            tertiaryActionLabel: "Show Logs",
            tertiaryActionHref: "mel-action://show-logs",
          }),
        );
      }
      return false;
    }
    this.showErrorInWindow(errKind, reason);
    return false;
  }

  private renderInstallPromptPage(win: ManagedWindow, inspection: MelInspectionResult): void {
    if (!inspection.bundledPayload || !inspection.mode) return;
    this.loadedUiOrigin = null;
    const disclosure = buildInstallDisclosure({
      mode: inspection.mode,
      installedVersion: inspection.installedVersion,
      payload: inspection.bundledPayload,
      uvDirs: inspection.uvDirs,
    });
    void win.loadURL(
      buildStartingPageDataUrl({
        heading: disclosure.heading,
        subtitle: disclosure.subtitle,
        infoLines: disclosure.lines,
        showSpinner: false,
        actionLabel: disclosure.actionLabel,
        actionHref: "mel-action://install-mel",
        secondaryActionLabel: "Retry",
        secondaryActionHref: "mel-action://retry",
        tertiaryActionLabel: "Show Logs",
        tertiaryActionHref: "mel-action://show-logs",
      }),
    );
  }

  private renderInstallProgressPage(
    ev: InstallProgressEvent,
    force = false,
    targetWin?: ManagedWindow,
  ): void {
    this.lastInstallProgress = ev;
    const win = targetWin ?? this.getWindow();
    if (!win) return;
    const now = Date.now();
    if (!force && now - this.lastProgressRenderMs < 350) {
      return;
    }
    this.lastProgressRenderMs = now;
    const lines = [ev.detail, ...ev.recentLines.slice(-4)].filter(
      (line, idx, arr) => line.trim().length > 0 && arr.indexOf(line) === idx,
    );
    void win.loadURL(
      buildStartingPageDataUrl({
        heading: ev.headline,
        subtitle: "You can cancel at any time without breaking your previous Mel install.",
        infoLines: lines,
        showSpinner: true,
        actionLabel: "Cancel",
        actionHref: "mel-action://cancel-install",
        secondaryActionLabel: "Show Logs",
        secondaryActionHref: "mel-action://show-logs",
      }),
    );
  }

  async runPendingMelInstall(options?: { automaticPostUpdate?: boolean }): Promise<void> {
    if (this.activeInstallHandle) return;
    const inspection = this.pendingInstallInspection;
    if (!inspection || !inspection.canAutoInstall || !inspection.bundledPayload) {
      this.logger.error("Blocked install request: no eligible install/update is pending.");
      return;
    }

    const mode = inspection.mode ?? "install";
    const targetVersion = inspection.bundledPayload.manifest.version;
    if (options?.automaticPostUpdate) {
      this.logger.info(
        `Automatically updating Mel engine to ${targetVersion} after app update (installed=${inspection.installedVersion ?? "none"}).`,
      );
    } else {
      // F201: Log each Install/Update button press that starts an install.
      const buttonLabel = mode === "update" ? "Update" : "Install";
      this.logger.info(
        `User pressed ${buttonLabel} button to ${mode} Mel ${targetVersion} (installed=${inspection.installedVersion ?? "none"}).`,
      );
    }

    // Make sure our own managed server is stopped before touching the mel installation.
    await this.launcher.stop();

    let lastStage: string | null = null;
    const initialProgress: InstallProgressEvent = {
      stage: "verifying",
      headline:
        mode === "update"
          ? `Updating Mel engine to ${targetVersion}…`
          : `Installing Mel ${targetVersion}…`,
      detail: "Preparing installer…",
      recentLines: [],
    };
    this.lastInstallProgress = initialProgress;
    if (options?.automaticPostUpdate) {
      this.renderInstallProgressPage(initialProgress, true);
    }

    const handle = this.startMelInstallFn({
      payload: inspection.bundledPayload,
      uvDirs: inspection.uvDirs,
      env: this.installerEnv,
      logger: this.logger,
      checkRunningProcessesFn: this.checkRunningMelProcessesFn,
      onProgress: (ev) => {
        const stageChanged = ev.stage !== lastStage;
        lastStage = ev.stage;
        this.renderInstallProgressPage(ev, stageChanged);
      },
    });
    this.activeInstallHandle = handle;

    const outcome = await handle.promise;
    if (this.activeInstallHandle === handle) {
      this.activeInstallHandle = null;
      this.lastInstallProgress = null;
    }

    if (this.quitting) return;

    if (outcome.ok) {
      this.pendingInstallInspection = null;
      this.currentScreenError = null;
      // Engine update succeeded -> delete old Mel.app backup & finalize update!
      if (this.activePendingUpdate) {
        this.finalizeCompletedAppUpdate();
      }
      const win = this.getWindow();
      if (win) {
        void win.loadURL(
          buildStartingPageDataUrl({
            heading: `Mel ${targetVersion} installed`,
            subtitle: "Starting Mel…",
            showSpinner: true,
          }),
        );
      }
      await this.ensureWorkspaceAndStart();
      return;
    }

    // Install failed, was cancelled, or refused because another Mel is running.
    this.pendingInstallInspection = null;
    const win = this.getWindow();
    if (!win) return;
    const heading =
      outcome.failureCode === "cancelled"
        ? "Installation cancelled"
        : outcome.failureCode === "mel_running"
          ? "Close other Mel windows first"
          : mode === "update"
            ? "Could not update Mel engine"
            : "Could not install Mel";
    this.currentScreenError = {
      kind: outcome.failureCode === "mel_running" ? "db_locked" : "missing_mel",
      message: outcome.message ?? "Mel installation failed.",
    };
    const pending = this.activePendingUpdate;
    const offerGoBack = Boolean(pending && this.canOfferGoBack());
    void win.loadURL(
      buildStartingPageDataUrl({
        heading,
        subtitle: outcome.message ?? "Mel installation did not complete.",
        error: outcome.detail ?? null,
        showSpinner: false,
        actionLabel: pending ? "Try Again" : "Retry",
        actionHref: "mel-action://retry",
        secondaryActionLabel:
          offerGoBack && pending ? `Go Back to Mel v${pending.fromVersion}` : "Show Logs",
        secondaryActionHref:
          offerGoBack && pending ? "mel-action://rollback-update" : "mel-action://show-logs",
        tertiaryActionLabel: offerGoBack && pending ? "Show Logs" : null,
        tertiaryActionHref: offerGoBack && pending ? "mel-action://show-logs" : null,
      }),
    );
  }

  cancelActiveInstall(): void {
    if (!this.activeInstallHandle) return;
    this.activeInstallHandle.cancel();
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
    const showLogsSecondary = !formatted.secondaryActionLabel;
    void win.loadURL(
      buildStartingPageDataUrl({
        heading: formatted.heading,
        subtitle: formatted.subtitle,
        error: formatted.detail,
        showSpinner: false,
        actionLabel: formatted.actionLabel,
        actionHref: formatted.actionHref,
        secondaryActionLabel: showLogsSecondary
          ? "Show Logs"
          : formatted.secondaryActionLabel,
        secondaryActionHref: showLogsSecondary
          ? "mel-action://show-logs"
          : formatted.secondaryActionHref,
        tertiaryActionLabel: showLogsSecondary ? null : "Show Logs",
        tertiaryActionHref: showLogsSecondary ? null : "mel-action://show-logs",
      }),
    );
  }
}
