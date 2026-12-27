import * as childProcess from "node:child_process";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import { describe, expect, it, vi } from "vitest";

import {
  createSimpleHealthClient,
  MelServerLauncher,
  NonRetryableServerError,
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

async function waitForPidExit(pid: number, timeoutMs = 10_000): Promise<boolean> {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    if (!isPidAlive(pid)) return true;
    await new Promise((r) => setTimeout(r, 100));
  }
  return !isPidAlive(pid);
}

class RecordingWindow implements ManagedWindow {
  loadedUrls: string[] = [];
  destroyed = false;
  private closeCbs: Array<() => void> = [];
  private closedCbs: Array<() => void> = [];

  loadURL(url: string): void {
    this.loadedUrls.push(url);
  }
  getURL(): string {
    return this.loadedUrls[this.loadedUrls.length - 1] ?? "";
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
  onClose(cb: () => void): void {
    this.closeCbs.push(cb);
  }
  onClosed(cb: () => void): void {
    this.closedCbs.push(cb);
  }
  onDidFinishLoad(): void {}
  onWillNavigate(): void {}
  setWindowOpenHandler(): void {}
  async captureLocalStorage(): Promise<Record<string, string>> {
    return {};
  }
  async restoreLocalStorage(): Promise<boolean> {
    return false;
  }
  reload(): void {}
  close(): void {
    for (const cb of this.closeCbs) cb();
    this.destroyed = true;
    for (const cb of this.closedCbs) cb();
  }
}

describe("desktop real mel --serve integration (isolated HOME)", () => {
  const melBin = findRepoMelBinary();

  it.skipIf(!melBin)(
    "boots real mel in isolated HOME, serves the Web UI with local fonts, stays alive across window close/reopen, coexists with a second Mel server, and leaves nothing running on quit",
    async () => {
      const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), "mel-desktop-real-"));
      const fakeHome = path.join(tmpRoot, "home");
      const userDataDir = path.join(tmpRoot, "userdata");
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
        userDataDir,
        homeDir: fakeHome,
        configuredWorkspace: realWorkspace,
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

        // Web UI HTML is served locally with zero external Google Fonts links.
        const htmlResp = await fetch(`${snap.baseUrl}/`);
        expect(htmlResp.status).toBe(200);
        const htmlText = await htmlResp.text();
        expect(htmlText.toLowerCase()).toContain("<!doctype html>");
        expect(htmlText).not.toContain("fonts.googleapis.com");
        expect(htmlText).not.toContain("fonts.gstatic.com");

        const health = await launcher.getClient()!.getHealth();
        expect(health.status).toBe("ok");
        expect(health.allow_api_auto_approve).toBe(false);
        expect(health.active_turns).toBe(0);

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

  it.skipIf(!melBin)(
    "Phase 5 (F145 + force-quit): reports newer DB schema cleanly and stops mel if parent is force-killed (SIGKILL)",
    async () => {
      const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), "mel-desktop-f145-"));
      const fakeHome = path.join(tmpRoot, "home");
      const maverickDir = path.join(fakeHome, ".maverick");
      const workspace = path.join(tmpRoot, "repo");
      fs.mkdirSync(maverickDir, { recursive: true });
      fs.mkdirSync(workspace);
      const realWorkspace = resolveWorkspaceRealPath(workspace);

      // 1. F145: Create a sessions.db with a future schema_version (999).
      const dbPath = path.join(maverickDir, "sessions.db");
      const pyBin = path.resolve(path.dirname(melBin!), "python");
      const pythonExe = fs.existsSync(pyBin) ? pyBin : "python3";
      childProcess.execFileSync(pythonExe, [
        "-c",
        `import sqlite3; c=sqlite3.connect(${JSON.stringify(dbPath)}); c.execute("CREATE TABLE schema_version (version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL)"); c.execute("INSERT INTO schema_version VALUES (999, '2026-12-27T00:00:00Z')"); c.commit(); c.close()`,
      ]);

      const launcher = new MelServerLauncher<SimpleHealthClient>({
        getConfig: async () => ({
          executablePath: melBin!,
          attachUrl: "",
          attachToken: "",
          extraArgs: ["--no-mcp", "--no-trace"],
          allowApiAutoApprove: false,
          workspaceRoot: realWorkspace,
          extraEnv: { HOME: fakeHome, OPENAI_API_KEY: "sk-desktop-real-test" },
        }),
        logger: new DesktopLogger({ sink: () => {} }),
        createClient: createSimpleHealthClient,
        checkHealth: (c) => c.getHealth(),
        readyTimeoutMs: 20_000,
        healthPollMs: 0,
      });

      try {
        let caught: unknown = null;
        try {
          await launcher.start();
        } catch (err) {
          caught = err;
        }
        expect(caught).toBeInstanceOf(NonRetryableServerError);
        const nonRetry = caught as NonRetryableServerError;
        expect(nonRetry.kind).toBe("newer_db_schema");
        expect(nonRetry.message).toMatch(/Update Mel/i);
        expect(nonRetry.message).not.toContain("Traceback");

        // 2. Force-quit (SIGKILL parent): spawn a dummy parent process, start mel with --parent-pid,
        //    SIGKILL the dummy parent, and confirm mel exits automatically with nothing left running.
        fs.rmSync(dbPath, { force: true });
        const dummyParent = childProcess.spawn(process.execPath, ["-e", "setInterval(() => {}, 1000)"], {
          stdio: "ignore",
        });
        expect(dummyParent.pid).toBeGreaterThan(0);

        const melChild = childProcess.spawn(
          melBin!,
          [
            "--serve",
            "--port",
            "0",
            "--ready-json",
            "--session-locks",
            "--parent-pid",
            String(dummyParent.pid),
            "--no-mcp",
            "--no-trace",
          ],
          {
            cwd: realWorkspace,
            env: {
              ...process.env,
              HOME: fakeHome,
              OPENAI_API_KEY: "sk-desktop-real-test",
              MAVERICK_API_TOKEN: "a".repeat(64),
            },
            stdio: ["ignore", "pipe", "pipe"],
          },
        );

        try {
          // Wait for ready line.
          await new Promise<void>((resolve, reject) => {
            const timer = setTimeout(() => reject(new Error("mel ready timeout")), 20_000);
            let buf = "";
            melChild.stdout!.on("data", (chunk: Buffer) => {
              buf += chunk.toString("utf-8");
              if (buf.includes('"event":"ready"') || buf.includes('"event": "ready"')) {
                clearTimeout(timer);
                resolve();
              }
            });
            melChild.once("exit", (c) => {
              clearTimeout(timer);
              reject(new Error(`mel exited early with ${c}`));
            });
          });

          expect(isPidAlive(melChild.pid!)).toBe(true);
          // Force-kill the parent process (simulates Cmd-Opt-Esc / kill -9 on Electron).
          process.kill(dummyParent.pid!, "SIGKILL");
          const exited = await waitForPidExit(melChild.pid!, 10_000);
          expect(exited).toBe(true);
        } finally {
          try {
            process.kill(dummyParent.pid!, "SIGKILL");
          } catch {}
          try {
            process.kill(melChild.pid!, "SIGKILL");
          } catch {}
        }
      } finally {
        await launcher.stop().catch(() => {});
        fs.rmSync(tmpRoot, { recursive: true, force: true });
      }
    },
    45_000,
  );
});
