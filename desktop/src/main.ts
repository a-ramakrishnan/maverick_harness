import * as path from "node:path";
import { app, BrowserWindow, Menu, session, shell } from "electron";

import {
  createSimpleHealthClient,
  MelServerLauncher,
  type SimpleHealthClient,
} from "../../shared/mel-launcher";
import { DesktopAppController, type ManagedWindow } from "./appController";
import { buildServerManagerConfig, loadDesktopSettings } from "./config";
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

const launcher = new MelServerLauncher<SimpleHealthClient>({
  getConfig: async () => {
    const settings = loadDesktopSettings({
      userDataDir: app.getPath("userData"),
      env: process.env,
      argv: process.argv,
    });
    return buildServerManagerConfig(settings);
  },
  logger,
  createClient: (baseUrl, token, fetchImpl) => createSimpleHealthClient(baseUrl, token, fetchImpl),
  checkHealth: (client) => client.getHealth(),
  clientLabel: "Mel desktop app",
  executableSettingHint: "MEL_EXECUTABLE or desktop settings.json executablePath",
  restartHint: "Quit and reopen Mel to try again.",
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
    show: () => bw.show(),
    focus: () => bw.focus(),
    isMinimized: () => bw.isMinimized(),
    restore: () => bw.restore(),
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

  let cleanExitComplete = false;
  app.on("before-quit", (event) => {
    if (cleanExitComplete) return;
    event.preventDefault();
    void controller
      .handleBeforeQuit()
      .catch((err) => {
        logger.error(`Error stopping Mel on quit: ${err instanceof Error ? err.message : String(err)}`);
      })
      .finally(() => {
        cleanExitComplete = true;
        app.quit();
      });
  });

  void app.whenReady().then(async () => {
    installMacMenu();

    // Enforce strict local-origin-only network access and deny browser device permissions.
    const defaultSession = session.defaultSession;
    defaultSession.setPermissionRequestHandler((_wc, _permission, callback) => {
      callback(false);
    });
    defaultSession.webRequest.onBeforeRequest((details, callback) => {
      const allowed = controller.isNetworkRequestAllowed(details.url);
      if (!allowed) {
        logger.error(`Blocked disallowed network request: ${details.url}`);
      }
      callback({ cancel: !allowed });
    });

    await controller.onAppReady();
  });
}
