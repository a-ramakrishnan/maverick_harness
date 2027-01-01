import * as fs from "node:fs";
import { createRequire } from "node:module";
import * as path from "node:path";
import {
  app,
  BrowserWindow,
  dialog,
  Menu,
  Notification,
  screen,
  session,
  shell,
} from "electron";

import {
  createSimpleHealthClient,
  MelServerLauncher,
  type SimpleHealthClient,
} from "../../shared/mel-launcher";
import {
  DesktopAppController,
  type ManagedUpdateWindow,
  type ManagedWindow,
} from "./appController";
import { MEL_APP_VERSION } from "./appVersion";
import { buildServerManagerConfig, loadDesktopSettings } from "./config";
import { buildDockAugmentedPath } from "./envPath";
import { findBundledInstallerPayload, inspectInstalledMelAsync } from "./installer";
import { defaultMacLogDir, DesktopLogger } from "./logger";
import type { DesktopNotificationPayload } from "./notifications";
import { DESKTOP_WEB_PREFERENCES } from "./security";
import type { WindowBounds } from "./state";
import { checkForMelUpdate } from "./updateChecker";
import {
  presentWarningDialogAttachedToMainWindow,
  type WarningParentWindowLike,
} from "./warningDialog";
import {
  DEFAULT_WINDOW_HEIGHT,
  DEFAULT_WINDOW_WIDTH,
  MIN_WINDOW_HEIGHT,
  MIN_WINDOW_WIDTH,
  type ResolvedWindowBounds,
} from "./windowBounds";

const APP_START_TIME_MS = Date.now();

function resolveCustomUserDataDir(argv: readonly string[], env: NodeJS.ProcessEnv): string | null {
  const fromEnv = env["MEL_DESKTOP_USER_DATA"]?.trim();
  if (fromEnv) return path.resolve(fromEnv);
  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i] ?? "";
    if (arg.startsWith("--user-data-dir=")) {
      const val = arg.slice("--user-data-dir=".length).trim();
      if (val) return path.resolve(val);
    } else if (arg === "--user-data-dir" && i + 1 < argv.length) {
      const val = (argv[i + 1] ?? "").trim();
      if (val) return path.resolve(val);
    }
  }
  return null;
}

/**
 * Extract an optional dropped folder path from second-instance argv (skipping flags & executable).
 */
function extractDroppedPathFromArgv(argv: readonly string[]): string | null {
  for (let i = 1; i < argv.length; i += 1) {
    const arg = (argv[i] ?? "").trim();
    if (!arg) continue;
    if (arg.startsWith("-")) {
      if (
        arg === "--user-data-dir" ||
        arg === "--mel-executable" ||
        arg === "--workspace"
      ) {
        i += 1;
      }
      continue;
    }
    // Skip the unpackaged desktop directory argument when running via `electron .`
    if (arg === "." || arg.endsWith("/desktop") || arg.endsWith("/main.js")) {
      continue;
    }
    return arg;
  }
  return null;
}

const customUserData = resolveCustomUserDataDir(process.argv, process.env);
if (customUserData) {
  app.setPath("userData", customUserData);
}

const logDir =
  process.env["MEL_DESKTOP_LOG_DIR"]?.trim() ||
  defaultMacLogDir(process.env["HOME"], process.platform, app.getPath("userData"));
const logger = new DesktopLogger({
  logDir,
  startTimeMs: APP_START_TIME_MS,
});
let selectedWorkspaceRoot: string | null = null;
let preferredPort: number | null = null;
let cleanExitComplete = false;
let mainBrowserWindow: BrowserWindow | null = null;
const activeNotifications = new Set<Notification>();

const initialSettings = loadDesktopSettings({
  userDataDir: app.getPath("userData"),
  env: process.env,
  argv: process.argv,
});

const launcher = new MelServerLauncher<SimpleHealthClient>({
  getConfig: async () => {
    const settings = loadDesktopSettings({
      userDataDir: app.getPath("userData"),
      env: process.env,
      argv: process.argv,
    });
    const augmentedPath = buildDockAugmentedPath({
      basePath: process.env["PATH"],
      homeDir: process.env["HOME"],
    });
    const cfg = buildServerManagerConfig(
      {
        ...settings,
        workspaceRoot: selectedWorkspaceRoot ?? settings.workspaceRoot,
      },
      { PATH: augmentedPath },
    );
    return {
      ...cfg,
      preferredPort,
    };
  },
  logger,
  createClient: (baseUrl, token, fetchImpl) => createSimpleHealthClient(baseUrl, token, fetchImpl),
  checkHealth: (client) => client.getHealth(),
  clientLabel: "Mel desktop app",
  executableSettingHint: "MEL_EXECUTABLE or desktop settings.json executablePath",
  restartHint: "Click Retry or reopen Mel to try again.",
});

function signalDockAttention(): void {
  if (process.platform === "darwin" && app.dock) {
    app.dock.setBadge("•");
    app.dock.bounce("informational");
  }
}

function clearDockBadge(): void {
  if (process.platform === "darwin" && app.dock) {
    app.dock.setBadge("");
  }
}

function showNativeNotification(
  payload: DesktopNotificationPayload,
  onClick: () => void,
): void {
  if (!Notification.isSupported()) {
    return;
  }

  try {
    const n = new Notification({
      title: payload.title,
      body: payload.body,
    });
    activeNotifications.add(n);
    n.on("click", () => {
      activeNotifications.delete(n);
      onClick();
    });
    n.on("close", () => {
      activeNotifications.delete(n);
    });
    n.on("failed", () => {
      activeNotifications.delete(n);
    });
    n.show();
  } catch {
    // Dock badge & bounce were already signalled via `signalDockAttention`.
  }
}

function createElectronWindow(initialBounds?: ResolvedWindowBounds): ManagedWindow {
  const bw = new BrowserWindow({
    width: initialBounds?.width ?? DEFAULT_WINDOW_WIDTH,
    height: initialBounds?.height ?? DEFAULT_WINDOW_HEIGHT,
    ...(initialBounds?.x !== undefined ? { x: initialBounds.x } : {}),
    ...(initialBounds?.y !== undefined ? { y: initialBounds.y } : {}),
    minWidth: MIN_WINDOW_WIDTH,
    minHeight: MIN_WINDOW_HEIGHT,
    title: "Mel",
    backgroundColor: "#fafafa",
    webPreferences: {
      ...DESKTOP_WEB_PREFERENCES,
    },
  });
  mainBrowserWindow = bw;
  bw.on("closed", () => {
    if (mainBrowserWindow === bw) {
      mainBrowserWindow = null;
    }
  });

  const readSafeBounds = (): WindowBounds | null => {
    if (bw.isDestroyed() || bw.isMinimized()) return null;
    const b = bw.getBounds();
    return { x: b.x, y: b.y, width: b.width, height: b.height };
  };

  return {
    loadURL: (url: string) => bw.loadURL(url),
    getURL: () => (bw.isDestroyed() ? "" : bw.webContents.getURL()),
    show: () => bw.show(),
    focus: () => bw.focus(),
    isMinimized: () => bw.isMinimized(),
    restore: () => bw.restore(),
    isDestroyed: () => bw.isDestroyed(),
    isFocused: () => !bw.isDestroyed() && bw.isVisible() && bw.isFocused(),
    getBounds: readSafeBounds,
    onFocus: (cb: () => void) => {
      bw.on("focus", cb);
    },
    onBoundsChanged: (cb: (bounds: WindowBounds) => void) => {
      let debounceTimer: ReturnType<typeof setTimeout> | null = null;
      const schedule = () => {
        if (debounceTimer !== null) clearTimeout(debounceTimer);
        debounceTimer = setTimeout(() => {
          debounceTimer = null;
          const b = readSafeBounds();
          if (b) cb(b);
        }, 250);
      };
      bw.on("move", schedule);
      bw.on("resize", schedule);
      bw.on("closed", () => {
        if (debounceTimer !== null) {
          clearTimeout(debounceTimer);
          debounceTimer = null;
        }
      });
    },
    onUrlChanged: (cb: (url: string) => void) => {
      bw.webContents.on("did-navigate", (_event, url) => cb(url));
      bw.webContents.on("did-navigate-in-page", (_event, url) => cb(url));
    },
    onClose: (cb: () => void) => {
      let allowClose = false;
      bw.on("blur", () => {
        if (!cleanExitComplete && !bw.isDestroyed()) {
          void controller.snapshotWindowStorage();
        }
      });
      bw.on("close", (event) => {
        if (allowClose || cleanExitComplete || bw.isDestroyed()) {
          cb();
          return;
        }
        event.preventDefault();
        allowClose = true;
        cb();
        void Promise.race([
          controller.snapshotWindowStorage(),
          new Promise<void>((resolve) => setTimeout(resolve, 350)),
        ]).finally(() => {
          if (!bw.isDestroyed()) {
            bw.close();
          }
        });
      });
    },
    onClosed: (cb: () => void) => {
      bw.on("closed", cb);
    },
    onDidFinishLoad: (cb: () => void) => {
      bw.webContents.on("did-finish-load", cb);
    },
    onWillNavigate: (cb: (url: string, preventDefault: () => void) => void) => {
      bw.webContents.on("will-navigate", (event, url) => {
        cb(url, () => event.preventDefault());
      });
    },
    setWindowOpenHandler: (handler: (url: string) => "deny") => {
      bw.webContents.setWindowOpenHandler(({ url }) => ({
        action: handler(url),
      }));
    },
    captureLocalStorage: async (): Promise<Record<string, string>> => {
      if (bw.isDestroyed()) return {};
      const result = await bw.webContents.executeJavaScript(
        `(() => {
          const out = {};
          try {
            for (let i = 0; i < window.localStorage.length; i++) {
              const k = window.localStorage.key(i);
              if (k) {
                const v = window.localStorage.getItem(k);
                if (typeof v === "string") out[k] = v;
              }
            }
          } catch {}
          return out;
        })()`,
      );
      return result && typeof result === "object" ? (result as Record<string, string>) : {};
    },
    restoreLocalStorage: async (entries: Record<string, string>): Promise<boolean> => {
      if (bw.isDestroyed()) return false;
      const serialized = JSON.stringify(entries);
      const restored = await bw.webContents.executeJavaScript(
        `(() => {
          const saved = ${serialized};
          let changed = false;
          try {
            for (const [k, v] of Object.entries(saved)) {
              if (window.localStorage.getItem(k) !== v) {
                window.localStorage.setItem(k, v);
                changed = true;
              }
            }
            if (changed) {
              const isDark = window.localStorage.getItem("maverick-theme") === "dark";
              document.documentElement.classList.toggle("dark", isDark);
              document.documentElement.style.colorScheme = isDark ? "dark" : "light";
            }
          } catch {}
          return changed;
        })()`,
      );
      return Boolean(restored);
    },
    switchSessionInPage: async (sessionId: string): Promise<boolean> => {
      if (bw.isDestroyed()) return false;
      const serialized = JSON.stringify(sessionId);
      const handled = await bw.webContents.executeJavaScript(
        `(async () => {
          try {
            const detail = { sessionId: ${serialized}, promise: null };
            const ev = new CustomEvent("mel:open-session", {
              detail,
              cancelable: true,
            });
            const ok = !window.dispatchEvent(ev);
            if (ok && detail.promise && typeof detail.promise.then === "function") {
              await detail.promise;
            }
            return ok;
          } catch {
            return false;
          }
        })()`,
      );
      return Boolean(handled);
    },
    syncNotificationsState: async (enabled: boolean): Promise<void> => {
      if (bw.isDestroyed()) return;
      const val = enabled ? "true" : "false";
      await bw.webContents
        .executeJavaScript(
          `(() => {
            try {
              window.__melDesktopNotificationsEnabled = ${val};
              window.dispatchEvent(new CustomEvent("mel:desktop-notifications", {
                detail: { enabled: ${val} },
              }));
            } catch {}
          })()`,
        )
        .catch(() => {});
    },
    openSettingsInPage: async (): Promise<boolean> => {
      if (bw.isDestroyed()) return false;
      const handled = await bw.webContents.executeJavaScript(
        `(() => {
          try {
            const ev = new CustomEvent("mel:open-settings", {
              cancelable: true,
            });
            return !window.dispatchEvent(ev);
          } catch {
            return false;
          }
        })()`,
      );
      return Boolean(handled);
    },
    reload: () => {
      if (!bw.isDestroyed()) {
        bw.webContents.reload();
      }
    },
  };
}

function createElectronUpdateWindow(): ManagedUpdateWindow {
  const bw = new BrowserWindow({
    width: 480,
    height: 400,
    resizable: false,
    minimizable: false,
    maximizable: false,
    title: "Mel Updates",
    backgroundColor: "#fafafa",
    webPreferences: {
      ...DESKTOP_WEB_PREFERENCES,
    },
  });

  return {
    loadURL: (url: string) => bw.loadURL(url),
    getURL: () => (bw.isDestroyed() ? "" : bw.webContents.getURL()),
    show: () => bw.show(),
    focus: () => bw.focus(),
    close: () => {
      if (!bw.isDestroyed()) bw.close();
    },
    isDestroyed: () => bw.isDestroyed(),
    onClosed: (cb: () => void) => {
      bw.on("closed", cb);
    },
    onWillNavigate: (cb: (url: string, preventDefault: () => void) => void) => {
      bw.webContents.on("will-navigate", (event, url) => {
        cb(url, () => event.preventDefault());
      });
    },
    setWindowOpenHandler: (handler: (url: string) => "deny") => {
      bw.webContents.setWindowOpenHandler(({ url }) => ({
        action: handler(url),
      }));
    },
  };
}

function installMacMenu(): void {
  if (process.platform !== "darwin") return;
  const template: Electron.MenuItemConstructorOptions[] = [
    {
      label: app.name || "Mel",
      submenu: [
        { role: "about" },
        { type: "separator" },
        {
          label: "Settings…",
          accelerator: "CommandOrControl+,",
          click: () => {
            void controller.openSettingsInWindow();
          },
        },
        {
          label: "Check for Updates…",
          click: () => {
            void controller.checkForUpdates();
          },
        },
        { type: "separator" },
        {
          label: "Enable Notifications",
          type: "checkbox",
          checked: controller.isNotificationsEnabled(),
          click: (menuItem) => {
            controller.setNotificationsEnabled(Boolean(menuItem.checked));
          },
        },
        {
          label: "Show Logs",
          click: () => {
            void controller.showLogs();
          },
        },
        { type: "separator" },
        { role: "hide" },
        { role: "hideOthers" },
        { role: "unhide" },
        { type: "separator" },
        { role: "quit" },
      ],
    },
    {
      label: "Edit",
      submenu: [
        { role: "undo" },
        { role: "redo" },
        { type: "separator" },
        { role: "cut" },
        { role: "copy" },
        { role: "paste" },
        { role: "selectAll" },
      ],
    },
    {
      label: "View",
      submenu: [
        { role: "reload" },
        { role: "forceReload" },
        { type: "separator" },
        { role: "resetZoom" },
        { role: "zoomIn" },
        { role: "zoomOut" },
        { type: "separator" },
        { role: "togglefullscreen" },
      ],
    },
    {
      label: "Window",
      submenu: [{ role: "minimize" }, { role: "zoom" }, { role: "close" }],
    },
  ];
  Menu.setApplicationMenu(Menu.buildFromTemplate(template));
}

const bundledInstallerOverride = !app.isPackaged
  ? process.env["MEL_BUNDLED_INSTALLER_DIR"]?.trim() || null
  : null;

const controller = new DesktopAppController({
  launcher,
  logger,
  userDataDir: app.getPath("userData"),
  homeDir: process.env["HOME"],
  configuredWorkspace: initialSettings.workspaceRoot,
  notificationsEnabled: initialSettings.notifications,
  onNotificationsChanged: () => {
    installMacMenu();
  },
  inspectMel: async () => {
    const settings = loadDesktopSettings({
      userDataDir: app.getPath("userData"),
      env: process.env,
      argv: process.argv,
    });
    const augmentedPath = buildDockAugmentedPath({
      basePath: process.env["PATH"],
      homeDir: process.env["HOME"],
    });
    const bundledPayload = findBundledInstallerPayload({
      resourcesPath: process.resourcesPath,
      overrideDir: bundledInstallerOverride,
    });
    return inspectInstalledMelAsync({
      configuredExecutablePath: settings.executablePath,
      env: { ...process.env, PATH: augmentedPath },
      homeDir: process.env["HOME"],
      requiredVersion: MEL_APP_VERSION,
      bundledPayload,
      cacheDir: app.getPath("userData"),
    });
  },
  installerEnv: {
    ...process.env,
    PATH: buildDockAugmentedPath({
      basePath: process.env["PATH"],
      homeDir: process.env["HOME"],
    }),
  },
  showNotification: showNativeNotification,
  signalDockAttention,
  clearDockBadge,
  openLogsFolder: async (dir, currentPath) => {
    if (currentPath && fs.existsSync(currentPath)) {
      shell.showItemInFolder(currentPath);
      return;
    }
    if (dir) {
      try {
        fs.mkdirSync(dir, { recursive: true, mode: 0o700 });
      } catch {
        // ignore
      }
      await shell.openPath(dir);
    }
  },
  showWarningMessage: async (title, detail) => {
    // F227: Attach warning dialogs to the main window after the page has loaded so
    // they present as a window sheet instead of blocking app startup until OK is pressed.
    await presentWarningDialogAttachedToMainWindow({
      title,
      detail,
      ensureAppReady: async () => {
        if (!app.isReady()) {
          await app.whenReady();
        }
      },
      getMainWindow: (): (WarningParentWindowLike & { bw: BrowserWindow }) | null => {
        const bw = mainBrowserWindow;
        if (!bw || bw.isDestroyed()) return null;
        return {
          bw,
          isDestroyed: () => bw.isDestroyed(),
          isLoading: () => bw.isDestroyed() || bw.webContents.isLoading(),
          getURL: () => (bw.isDestroyed() ? "" : bw.webContents.getURL()),
          onDidFinishLoad: (cb) => {
            if (bw.isDestroyed()) return () => {};
            bw.webContents.on("did-finish-load", cb);
            return () => {
              if (!bw.isDestroyed()) {
                bw.webContents.removeListener("did-finish-load", cb);
              }
            };
          },
          onClosed: (cb) => {
            if (bw.isDestroyed()) return () => {};
            bw.on("closed", cb);
            return () => {
              if (!bw.isDestroyed()) {
                bw.removeListener("closed", cb);
              }
            };
          },
        };
      },
      showAttached: async (parent, opts) => {
        await dialog.showMessageBox(parent.bw, opts);
      },
      showUnattached: async (opts) => {
        await dialog.showMessageBox(opts);
      },
    });
  },
  getDisplays: () => {
    try {
      const primary = screen.getPrimaryDisplay();
      const all = screen.getAllDisplays();
      const ordered = [primary, ...all.filter((d) => d.id !== primary.id)];
      return ordered.map((d) => d.workArea);
    } catch {
      return [];
    }
  },
  onWorkspaceSelected: (ws) => {
    selectedWorkspaceRoot = ws;
  },
  onPreferredPortChange: (port) => {
    preferredPort = port;
  },
  pickFolder: async (message: string) => {
    const res = await dialog.showOpenDialog({
      title: "Choose Project Folder",
      message,
      properties: ["openDirectory", "createDirectory"],
    });
    if (res.canceled || res.filePaths.length === 0) {
      return null;
    }
    return res.filePaths[0] ?? null;
  },
  confirmQuitWithActiveTasks: async (activeCount: number) => {
    const plural = activeCount === 1 ? "a task is" : `${activeCount} tasks are`;
    const res = await dialog.showMessageBox({
      type: "warning",
      title: "Quit Mel?",
      message: `Mel is still running (${plural} active).`,
      detail: "Quitting now will stop the running task and save your chat history.",
      buttons: ["Cancel", "Quit & Stop Task"],
      defaultId: 0,
      cancelId: 0,
    });
    return res.response === 1;
  },
  requestSingleInstanceLock: () => app.requestSingleInstanceLock(),
  createWindow: createElectronWindow,
  createUpdateWindow: createElectronUpdateWindow,
  isPackaged: app.isPackaged,
  appVersion: MEL_APP_VERSION,
  appExecPath: process.execPath,
  checkForUpdateFn: () =>
    checkForMelUpdate({
      currentVersion: MEL_APP_VERSION,
      isPackaged: app.isPackaged,
      env: process.env,
    }),
  openExternal: (url: string) => shell.openExternal(url),
  quitApp: () => app.quit(),
  exitForUpdateFn: () => {
    cleanExitComplete = true;
    app.exit(0);
  },
});

// Phase 8: macOS can emit `open-file` BEFORE `app.whenReady()` when a folder is
// dropped onto the closed Dock icon. Register this listener immediately!
app.on("open-file", (event, filePath) => {
  event.preventDefault();
  void controller.handleDroppedPath(filePath);
});

if (controller.acquireSingleInstance()) {
  app.on("second-instance", (_event, argv) => {
    controller.handleSecondInstance(extractDroppedPathFromArgv(argv));
  });

  app.on("activate", () => {
    controller.handleActivate();
  });

  app.on("browser-window-focus", () => {
    clearDockBadge();
  });

  app.on("window-all-closed", () => {
    controller.handleWindowAllClosed();
    if (process.platform !== "darwin") {
      app.quit();
    }
  });

  // F199: Ensure SIGTERM / SIGINT cleanly stops any active install or server and exits.
  let signalShutdownStarted = false;
  const onTerminationSignal = (signal: NodeJS.Signals) => {
    if (signalShutdownStarted) return;
    signalShutdownStarted = true;
    void controller
      .handleTerminationSignal(signal)
      .catch((err) => {
        logger.error(
          `Error stopping Mel on ${signal}: ${err instanceof Error ? err.message : String(err)}`,
        );
      })
      .finally(() => {
        cleanExitComplete = true;
        app.exit(0);
      });
  };
  process.on("SIGTERM", () => onTerminationSignal("SIGTERM"));
  process.on("SIGINT", () => onTerminationSignal("SIGINT"));

  let quitCheckInFlight = false;
  app.on("before-quit", (event) => {
    if (cleanExitComplete) return;
    event.preventDefault();
    if (quitCheckInFlight) return;
    quitCheckInFlight = true;
    void controller
      .handleBeforeQuit()
      .then((shouldQuit) => {
        if (shouldQuit) {
          cleanExitComplete = true;
          // F199: Always end the process cleanly once cleanup finishes (including when
          // macOS Electron's own SIGTERM/SIGINT handler triggers before-quit while idle
          // on the Install/Update screen).
          app.exit(0);
        }
      })
      .catch((err) => {
        logger.error(
          `Error stopping Mel on quit: ${err instanceof Error ? err.message : String(err)}`,
        );
        cleanExitComplete = true;
        app.exit(0);
      })
      .finally(() => {
        quitCheckInFlight = false;
      });
  });

  void app.whenReady().then(async () => {
    installMacMenu();

    // Enforce strict local-origin-only network access and allow only clipboard-sanitized-write from Mel's origin.
    const defaultSession = session.defaultSession;
    defaultSession.setPermissionRequestHandler((wc, permission, callback) => {
      const origin = wc.getURL();
      callback(controller.isPermissionAllowed(permission, origin));
    });
    defaultSession.setPermissionCheckHandler((_wc, permission, requestingOrigin) => {
      return controller.isPermissionAllowed(permission, requestingOrigin);
    });
    defaultSession.webRequest.onBeforeRequest((details, callback) => {
      const allowed = controller.isNetworkRequestAllowed(details.url);
      if (!allowed) {
        logger.error(`Blocked disallowed network request: ${details.url}`);
      }
      callback({ cancel: !allowed });
    });

    await controller.onAppReady();

    // Optional automated test hook — strictly disabled in packaged Mel.app builds (F160).
    const smokeScript = !app.isPackaged
      ? process.env["MEL_DESKTOP_SMOKE_TEST_SCRIPT"]?.trim()
      : undefined;
    if (smokeScript) {
      try {
        const dynamicRequire = createRequire(__filename);
        const runner = dynamicRequire(smokeScript) as {
          run: (ctx: {
            app: typeof app;
            BrowserWindow: typeof BrowserWindow;
            controller: DesktopAppController;
            launcher: MelServerLauncher<SimpleHealthClient>;
            logger: DesktopLogger;
          }) => Promise<void>;
        };
        await runner.run({ app, BrowserWindow, controller, launcher, logger });
      } catch (err) {
        logger.error(
          `Smoke test failed: ${err instanceof Error ? err.stack ?? err.message : String(err)}`,
        );
        process.exitCode = 1;
        cleanExitComplete = true;
        await launcher.stop().catch(() => {});
        app.quit();
      }
    }
  });
}
