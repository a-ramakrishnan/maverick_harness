import { createRequire } from "node:module";
import * as path from "node:path";
import { app, BrowserWindow, dialog, Menu, session, shell } from "electron";

import {
  createSimpleHealthClient,
  MelServerLauncher,
  type SimpleHealthClient,
} from "../../shared/mel-launcher";
import { DesktopAppController, type ManagedWindow } from "./appController";
import { buildServerManagerConfig, loadDesktopSettings } from "./config";
import { buildDockAugmentedPath } from "./envPath";
import { DesktopLogger } from "./logger";
import { DESKTOP_WEB_PREFERENCES } from "./security";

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

const customUserData = resolveCustomUserDataDir(process.argv, process.env);
if (customUserData) {
  app.setPath("userData", customUserData);
}

const logger = new DesktopLogger();
let selectedWorkspaceRoot: string | null = null;
let preferredPort: number | null = null;
let cleanExitComplete = false;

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

function createElectronWindow(): ManagedWindow {
  const bw = new BrowserWindow({
    width: 1280,
    height: 860,
    minWidth: 800,
    minHeight: 600,
    title: "Mel",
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
    isMinimized: () => bw.isMinimized(),
    restore: () => bw.restore(),
    isDestroyed: () => bw.isDestroyed(),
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
    reload: () => {
      if (!bw.isDestroyed()) {
        bw.webContents.reload();
      }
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

const controller = new DesktopAppController({
  launcher,
  logger,
  userDataDir: app.getPath("userData"),
  homeDir: process.env["HOME"],
  configuredWorkspace: initialSettings.workspaceRoot,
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
  openExternal: (url: string) => shell.openExternal(url),
  quitApp: () => app.quit(),
});

if (controller.acquireSingleInstance()) {
  app.on("second-instance", () => {
    controller.handleSecondInstance();
  });

  app.on("activate", () => {
    controller.handleActivate();
  });

  app.on("window-all-closed", () => {
    controller.handleWindowAllClosed();
    if (process.platform !== "darwin") {
      app.quit();
    }
  });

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
          app.quit();
        }
      })
      .catch((err) => {
        logger.error(
          `Error stopping Mel on quit: ${err instanceof Error ? err.message : String(err)}`,
        );
        cleanExitComplete = true;
        app.quit();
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

    // Optional automated test hook — strictly disabled in packaged Mel.app builds (F160).
    await controller.onAppReady();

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
