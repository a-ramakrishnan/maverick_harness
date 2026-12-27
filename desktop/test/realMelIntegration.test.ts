import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import { describe, expect, it, vi } from "vitest";

import {
  createSimpleHealthClient,
  MelServerLauncher,
  resolveWorkspaceRealPath,
  type SimpleHealthClient,
} from "../../shared/mel-launcher";
import { DesktopAppController, type ManagedWindow } from "../src/appController";
import { DesktopLogger } from "../src/logger";
import { STARTING_PAGE_DATA_PREFIX } from "../src/security";

function findRepoMelBinary(): string | null {
  const fromEnv = process.env["MEL_TEST_BIN"]?.trim();
  if (fromEnv && fs.existsSync(fromEnv)) return fromEnv;
  const localVenv = path.resolve(__dirname, "../../.venv/bin/mel");
  if (fs.existsSync(localVenv)) return localVenv;
  return null;
}

function isPidAlive(pid: number): boolean {
  try {
    process.kill(pid, 0);
    return true;
  } catch {
    return false;
  }
}

class RecordingWindow implements ManagedWindow {
  loadedUrls: string[] = [];
  destroyed = false;
  private closedCbs: Array<() => void> = [];

  loadURL(url: string): void {
    this.loadedUrls.push(url);
  }
  show(): void {}
  focus(): void {}
  isMinimized(): boolean {
    return false;
  }
  restore(): void {}
  isDestroyed(): boolean {
    return this.destroyed;
  }
  onClosed(cb: () => void): void {
    this.closedCbs.push(cb);
  }
  onWillNavigate(): void {}
  setWindowOpenHandler(): void {}
  close(): void {
    this.destroyed = true;
    for (const cb of this.closedCbs) cb();
  }
}

describe("desktop real mel --serve integration (isolated HOME)", () => {
  const melBin = findRepoMelBinary();

  it.skipIf(!melBin)(
    "boots real mel in isolated HOME, serves the Web UI, stays alive across window close/reopen, coexists with a second Mel server, and leaves nothing running on quit",
    async () => {
      const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), "mel-desktop-real-"));
      const fakeHome = path.join(tmpRoot, "home");
      const workspace = path.join(tmpRoot, "repo");
      fs.mkdirSync(fakeHome);
      fs.mkdirSync(workspace);
      const realWorkspace = resolveWorkspaceRealPath(workspace);

      const isolatedEnv: NodeJS.ProcessEnv = {
        HOME: fakeHome,
        OPENAI_API_KEY: "sk-desktop-real-test",
      };

      const sinkLines: string[] = [];
      const logger = new DesktopLogger({ sink: (line) => sinkLines.push(line) });

      const launcher = new MelServerLauncher<SimpleHealthClient>({
        getConfig: async () => ({
          executablePath: melBin!,
          attachUrl: "",
          attachToken: "",
          extraArgs: ["--no-mcp", "--no-trace"],
          allowApiAutoApprove: false,
          workspaceRoot: realWorkspace,
          extraEnv: isolatedEnv,
        }),
        logger,
        createClient: createSimpleHealthClient,
        checkHealth: (c) => c.getHealth(),
        readyTimeoutMs: 30_000,
        healthPollMs: 0,
      });

      const windows: RecordingWindow[] = [];
      const controller = new DesktopAppController({
        launcher,
        logger,
        requestSingleInstanceLock: () => true,
        createWindow: () => {
          const w = new RecordingWindow();
          windows.push(w);
          return w;
        },
        openExternal: vi.fn(),
        quitApp: vi.fn(),
      });

      // Second server (simulating VS Code open at the same time) sharing the same isolated HOME.
      const secondLauncher = new MelServerLauncher<SimpleHealthClient>({
        getConfig: async () => ({
          executablePath: melBin!,
          attachUrl: "",
          attachToken: "",
          extraArgs: ["--no-mcp", "--no-trace"],
          allowApiAutoApprove: false,
          workspaceRoot: realWorkspace,
          extraEnv: isolatedEnv,
        }),
        logger: new DesktopLogger({ sink: () => {} }),
        createClient: createSimpleHealthClient,
        checkHealth: (c) => c.getHealth(),
        readyTimeoutMs: 30_000,
        healthPollMs: 0,
      });

      let desktopPid: number | null = null;
      let secondPid: number | null = null;

      try {
        await controller.onAppReady();

        const snap = launcher.getState();
        const token = launcher.getToken() ?? "";
        desktopPid = snap.pid;

        expect(snap.state).toBe("ready");
        expect(snap.baseUrl).toMatch(/^http:\/\/127\.0\.0\.1:\d+$/);
        expect(desktopPid).toBeGreaterThan(0);
        expect(token.length).toBeGreaterThanOrEqual(32);

        // Window showed Starting Mel… first, then loaded the live Web UI.
        expect(windows).toHaveLength(1);
        expect(windows[0]!.loadedUrls[0]).toMatch(new RegExp(`^${STARTING_PAGE_DATA_PREFIX}`));
        expect(windows[0]!.loadedUrls[1]).toBe(`${snap.baseUrl}/#token=${token}`);

        // Web UI HTML is served from mel --serve and health confirms allow_api_auto_approve is OFF.
        const htmlResp = await fetch(`${snap.baseUrl}/`);
        expect(htmlResp.status).toBe(200);
        const htmlText = await htmlResp.text();
        expect(htmlText.toLowerCase()).toContain("<!doctype html>");

        const health = await launcher.getClient()!.getHealth();
        expect(health.status).toBe("ok");
        expect(health.allow_api_auto_approve).toBe(false);

        // Close window -> server stays alive; reopen from Dock -> attaches straight to live server.
        windows[0]!.close();
        controller.handleWindowAllClosed();
        expect(isPidAlive(desktopPid!)).toBe(true);

        controller.handleActivate();
        expect(windows).toHaveLength(2);
        expect(windows[1]!.loadedUrls).toEqual([`${snap.baseUrl}/#token=${token}`]);

        // Coexistence: a second Mel server (like VS Code) starts cleanly alongside the desktop app.
        await secondLauncher.start();
        const secondSnap = secondLauncher.getState();
        secondPid = secondSnap.pid;
        expect(secondSnap.state).toBe("ready");
        expect(secondSnap.baseUrl).not.toBe(snap.baseUrl);
        expect(secondPid).toBeGreaterThan(0);

        // Token never appears in logs.
        const combinedLogs = [...sinkLines, ...logger.getEntries().map((e) => e.message)].join(
          "\n",
        );
        expect(combinedLogs).not.toContain(token);

        // Quit desktop app -> its mel server exits cleanly while nothing is left running.
        await controller.handleBeforeQuit();
        expect(launcher.getState().state).toBe("stopped");
        expect(isPidAlive(desktopPid!)).toBe(false);
      } finally {
        await controller.handleBeforeQuit().catch(() => {});
        await secondLauncher.stop().catch(() => {});
        if (secondPid) {
          expect(isPidAlive(secondPid)).toBe(false);
        }
        fs.rmSync(tmpRoot, { recursive: true, force: true });
      }
    },
    45_000,
  );
});
