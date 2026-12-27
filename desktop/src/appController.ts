import type {
  MelServerLauncher,
  ServerStateSnapshot,
  SimpleHealthClient,
} from "../../shared/mel-launcher";
import type { DesktopLogger } from "./logger";
import {
  buildWebUiUrl,
  classifyNavigation,
  isAllowedNetworkRequest,
  type NavigationAction,
} from "./security";
import { buildStartingPageDataUrl } from "./startingPage";

/**
 * Minimal window interface implemented by Electron's BrowserWindow in `main.ts`
 * and by lightweight fakes in unit tests.
 */
export interface ManagedWindow {
  loadURL(url: string): Promise<void> | void;
  show(): void;
  focus(): void;
  isMinimized(): boolean;
  restore(): void;
  isDestroyed(): boolean;
  onClosed(cb: () => void): void;
  onWillNavigate(cb: (url: string, preventDefault: () => void) => void): void;
  setWindowOpenHandler(handler: (url: string) => "deny"): void;
}

export interface DesktopAppControllerOptions {
  launcher: MelServerLauncher<SimpleHealthClient>;
  logger: DesktopLogger;
  requestSingleInstanceLock: () => boolean;
  createWindow: () => ManagedWindow;
  openExternal: (url: string) => Promise<void> | void;
  quitApp: () => void;
  /** Optional hook to install session-level request filtering (`onBeforeRequest`). */
  onAllowedOriginChange?: (origin: string | null) => void;
}

/**
 * Coordinates the Mel macOS desktop app lifecycle (M46 Phase 3):
 * - Enforces single-instance lock; second launch reveals/recreates the window.
 * - Shows "Starting Mel…" first, then navigates to the local Web UI once ready.
 * - Restricts navigation & network requests strictly to Mel's own loopback origin;
 *   opens external http(s) links in the user's normal browser.
 * - Closing the window keeps Mel in the Dock and leaves the managed server + active
 *   tasks running; activating from the Dock reopens the window against the running server.
 * - Quitting stops the managed `mel --serve` cleanly.
 */
export class DesktopAppController {
  private readonly launcher: MelServerLauncher<SimpleHealthClient>;
  private readonly logger: DesktopLogger;
  private readonly requestSingleInstanceLock: () => boolean;
  private readonly createWindow: () => ManagedWindow;
  private readonly openExternal: (url: string) => Promise<void> | void;
  private readonly quitApp: () => void;
  private readonly onAllowedOriginChange?: (origin: string | null) => void;

  private window: ManagedWindow | null = null;
  private allowedOrigin: string | null = null;
  private quitting = false;
  private unsubscribeLauncher: (() => void) | null = null;
  private loadedUiOrigin: string | null = null;

  constructor(options: DesktopAppControllerOptions) {
    this.launcher = options.launcher;
    this.logger = options.logger;
    this.requestSingleInstanceLock = options.requestSingleInstanceLock;
    this.createWindow = options.createWindow;
    this.openExternal = options.openExternal;
    this.quitApp = options.quitApp;
    this.onAllowedOriginChange = options.onAllowedOriginChange;
  }

  /**
   * Acquire the single-instance lock. Returns `false` if another copy is already
   * running (after requesting quit so this second process exits immediately).
   */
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

  getWindow(): ManagedWindow | null {
    return this.window && !this.window.isDestroyed() ? this.window : null;
  }

  isNetworkRequestAllowed(requestUrl: string): boolean {
    return isAllowedNetworkRequest(requestUrl, this.allowedOrigin);
  }

  /**
   * Called once Electron `app.whenReady()` resolves.
   * Opens the window immediately with "Starting Mel…" and starts the managed server.
   */
  async onAppReady(): Promise<void> {
    this.unsubscribeLauncher = this.launcher.onStateChange((snap) => {
      this.handleServerStateChange(snap);
    });

    this.showOrCreateWindow();

    try {
      await this.launcher.start();
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      this.logger.error(`Failed to start Mel: ${msg}`);
      this.showErrorInWindow(msg);
    }
  }

  /**
   * Focus the existing window, or create a new window attached to the current server state.
   */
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

    win.onClosed(() => {
      if (this.window === win) {
        this.window = null;
        this.loadedUiOrigin = null;
      }
      // Deliberately keep `this.launcher` running so Mel stays in the Dock and
      // running tasks continue uninterrupted (M46 Phase 3).
      this.logger.info("Window closed; Mel remains active in the Dock.");
    });

    win.onWillNavigate((url, preventDefault) => {
      const action = this.routeUrl(url);
      if (action !== "allow") {
        preventDefault();
      }
    });

    win.setWindowOpenHandler((url) => {
      const action = this.routeUrl(url);
      if (action === "allow") {
        // Keep in-app local links inside the single window rather than spawning popups.
        void win.loadURL(url);
      }
      return "deny";
    });

    const snap = this.launcher.getState();
    const token = this.launcher.getToken();
    if (snap.state === "ready" && snap.baseUrl) {
      this.logger.registerSecret(token);
      this.setAllowedOrigin(new URL(snap.baseUrl).origin);
      this.loadedUiOrigin = this.allowedOrigin;
      void win.loadURL(buildWebUiUrl(snap.baseUrl, token ?? ""));
    } else if (snap.state === "error" && snap.error) {
      void win.loadURL(buildStartingPageDataUrl({ error: snap.error }));
    } else {
      void win.loadURL(buildStartingPageDataUrl());
    }

    win.show();
    win.focus();
    return win;
  }

  /** Called when a second copy of Mel is launched. */
  handleSecondInstance(): void {
    this.logger.info("Second launch detected; showing existing Mel window.");
    this.showOrCreateWindow();
  }

  /** Called on macOS `activate` (e.g. clicking the Dock icon after closing the window). */
  handleActivate(): void {
    this.showOrCreateWindow();
  }

  /**
   * Called when all windows are closed. On macOS, Mel stays alive in the Dock
   * with the server and running tasks intact.
   */
  handleWindowAllClosed(): void {
    // Keep app and managed server alive on macOS.
  }

  /**
   * Called on `before-quit` (e.g. Cmd-Q). Stops the managed `mel --serve` cleanly
   * before allowing Electron to exit.
   */
  async handleBeforeQuit(): Promise<void> {
    if (this.quitting) return;
    this.quitting = true;
    this.unsubscribeLauncher?.();
    this.unsubscribeLauncher = null;
    this.logger.info("Quitting Mel desktop app; stopping managed server.");
    await this.launcher.stop();
  }

  private setAllowedOrigin(origin: string | null): void {
    this.allowedOrigin = origin;
    this.onAllowedOriginChange?.(origin);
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
      const origin = new URL(snap.baseUrl).origin;
      this.setAllowedOrigin(origin);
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
      this.showErrorInWindow(snap.error);
    }
  }

  private showErrorInWindow(message: string): void {
    const win = this.getWindow();
    if (!win) return;
    void win.loadURL(buildStartingPageDataUrl({ error: message }));
  }
}
