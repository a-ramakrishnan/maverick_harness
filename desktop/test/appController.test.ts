import { EventEmitter } from "node:events";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import { PassThrough } from "node:stream";
import type * as childProcess from "node:child_process";
import { describe, expect, it, vi } from "vitest";

import {
  createSimpleHealthClient,
  MelServerLauncher,
  type SimpleHealthClient,
  type SpawnFn,
} from "../../shared/mel-launcher";
import { DesktopAppController, type ManagedWindow } from "../src/appController";
import { DesktopLogger } from "../src/logger";
import { STARTING_PAGE_DATA_PREFIX } from "../src/security";

class FakeChildProcess extends EventEmitter {
  stdout = new PassThrough();
  stderr = new PassThrough();
  exitCode: number | null = null;
  killed = false;
  pid = 55100;

  kill(signal?: NodeJS.Signals): boolean {
    this.killed = true;
    this.exitCode = 0;
    queueMicrotask(() => this.emit("exit", 0, signal ?? "SIGTERM"));
    return true;
  }
}

class FakeManagedWindow implements ManagedWindow {
  loadedUrls: string[] = [];
  shown = 0;
  focused = 0;
  restored = 0;
  minimized = false;
  destroyed = false;

  private closedCbs: Array<() => void> = [];
  private willNavigateCbs: Array<(url: string, preventDefault: () => void) => void> = [];
  private windowOpenHandler: ((url: string) => "deny") | null = null;

  loadURL(url: string): void {
    this.loadedUrls.push(url);
  }
  show(): void {
    this.shown += 1;
  }
  focus(): void {
    this.focused += 1;
  }
  isMinimized(): boolean {
    return this.minimized;
  }
  restore(): void {
    this.minimized = false;
    this.restored += 1;
  }
  isDestroyed(): boolean {
    return this.destroyed;
  }
  onClosed(cb: () => void): void {
    this.closedCbs.push(cb);
  }
  onWillNavigate(cb: (url: string, preventDefault: () => void) => void): void {
    this.willNavigateCbs.push(cb);
  }
  setWindowOpenHandler(handler: (url: string) => "deny"): void {
    this.windowOpenHandler = handler;
  }

  simulateClose(): void {
    this.destroyed = true;
    for (const cb of this.closedCbs) cb();
  }

  simulateNavigate(url: string): { prevented: boolean } {
    let prevented = false;
    for (const cb of this.willNavigateCbs) {
      cb(url, () => {
        prevented = true;
      });
    }
    return { prevented };
  }

  simulateWindowOpen(url: string): "deny" | null {
    return this.windowOpenHandler ? this.windowOpenHandler(url) : null;
  }
}

function makeFakeMelBinary(dir: string): string {
  const bin = path.join(dir, "mel");
  fs.writeFileSync(bin, "#!/bin/sh\n", { mode: 0o755 });
  return bin;
}

describe("DesktopAppController (M46 Phase 3)", () => {
  it("enforces single-instance lock and quits second launch without spawning mel", () => {
    const quitApp = vi.fn();
    const spawnFn = vi.fn() as unknown as SpawnFn;
    const logger = new DesktopLogger({ sink: () => {} });
    const launcher = new MelServerLauncher<SimpleHealthClient>({
      getConfig: async () => ({
        executablePath: "",
        attachUrl: "",
        attachToken: "",
        extraArgs: [],
        allowApiAutoApprove: false,
        workspaceRoot: null,
      }),
      logger,
      createClient: createSimpleHealthClient,
      checkHealth: (c) => c.getHealth(),
      spawnFn,
      healthPollMs: 0,
    });

    const controller = new DesktopAppController({
      launcher,
      logger,
      requestSingleInstanceLock: () => false,
      createWindow: () => new FakeManagedWindow(),
      openExternal: vi.fn(),
      quitApp,
    });

    expect(controller.acquireSingleInstance()).toBe(false);
    expect(quitApp).toHaveBeenCalledTimes(1);
    expect(spawnFn).not.toHaveBeenCalled();
  });

  it("shows Starting Mel…, loads Web UI with token redacted from logs, handles links, keeps running on window close, and stops on quit", async () => {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "mel-desktop-ctrl-"));
    const fakeBin = makeFakeMelBinary(tmpDir);
    const fakeProc = new FakeChildProcess();
    const spawnedArgs: string[][] = [];
    const sinkLines: string[] = [];
    const logger = new DesktopLogger({ sink: (line) => sinkLines.push(line) });

    let capturedToken = "";
    const spawnFn = ((_cmd: string, args: readonly string[], opts?: childProcess.SpawnOptions) => {
      spawnedArgs.push([...args]);
      capturedToken = opts?.env?.["MAVERICK_API_TOKEN"] ?? "";
      queueMicrotask(() => {
        // Even if stderr accidentally mentions the token, the logger must redact it.
        fakeProc.stderr.write(`debug info ${capturedToken}\n`);
        fakeProc.stdout.write(
          JSON.stringify({
            event: "ready",
            host: "127.0.0.1",
            port: 55123,
            pid: fakeProc.pid,
            version: "0.12.0",
            api_version: 1,
          }) + "\n",
        );
      });
      return fakeProc as unknown as childProcess.ChildProcess;
    }) as unknown as SpawnFn;

    const fetchImpl = async (): Promise<Response> =>
      new Response(
        JSON.stringify({
          status: "ok",
          version: "0.12.0",
          api_version: 1,
          allow_api_auto_approve: false,
        }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      );

    const launcher = new MelServerLauncher<SimpleHealthClient>({
      getConfig: async () => ({
        executablePath: fakeBin,
        attachUrl: "",
        attachToken: "",
        extraArgs: [],
        allowApiAutoApprove: false,
        workspaceRoot: tmpDir,
      }),
      logger,
      createClient: createSimpleHealthClient,
      checkHealth: (c) => c.getHealth(),
      spawnFn,
      fetchImpl,
      healthPollMs: 0,
    });

    const createdWindows: FakeManagedWindow[] = [];
    const openExternal = vi.fn();
    const controller = new DesktopAppController({
      launcher,
      logger,
      requestSingleInstanceLock: () => true,
      createWindow: () => {
        const w = new FakeManagedWindow();
        createdWindows.push(w);
        return w;
      },
      openExternal,
      quitApp: vi.fn(),
    });

    try {
      expect(controller.acquireSingleInstance()).toBe(true);
      await controller.onAppReady();

      // 1. Window opened with "Starting Mel…", then loaded the local Web UI.
      expect(createdWindows).toHaveLength(1);
      const win1 = createdWindows[0]!;
      expect(win1.loadedUrls[0]).toMatch(new RegExp(`^${STARTING_PAGE_DATA_PREFIX}`));
      expect(decodeURIComponent(win1.loadedUrls[0]!)).toContain("Starting Mel…");
      expect(win1.loadedUrls[1]).toBe(`http://127.0.0.1:55123/#token=${capturedToken}`);

      // "Allow everything" stays off by default.
      expect(spawnedArgs[0]).not.toContain("--allow-api-auto-approve");

      // Token never appears in any log entry or stdout/stderr sink.
      const allLogs = [...sinkLines, ...logger.getEntries().map((e) => e.message)].join("\n");
      expect(capturedToken.length).toBeGreaterThanOrEqual(32);
      expect(allLogs).not.toContain(capturedToken);

      // 2. Second launch focuses and restores the existing window instead of creating another.
      win1.minimized = true;
      controller.handleSecondInstance();
      expect(createdWindows).toHaveLength(1);
      expect(win1.restored).toBe(1);
      expect(win1.focused).toBeGreaterThanOrEqual(2);

      // 3. Navigation policy: local origin allowed, web links opened externally, unsafe blocked.
      expect(win1.simulateNavigate("http://127.0.0.1:55123/traces").prevented).toBe(false);
      expect(win1.simulateNavigate("https://example.com/docs").prevented).toBe(true);
      expect(openExternal).toHaveBeenCalledWith("https://example.com/docs");

      openExternal.mockClear();
      expect(win1.simulateWindowOpen("https://github.com/a-ramakrishnan/maverick_harness")).toBe(
        "deny",
      );
      expect(openExternal).toHaveBeenCalledWith(
        "https://github.com/a-ramakrishnan/maverick_harness",
      );

      openExternal.mockClear();
      expect(win1.simulateNavigate("file:///etc/passwd").prevented).toBe(true);
      expect(openExternal).not.toHaveBeenCalled();

      // Network request guard allows only Mel's local origin.
      expect(controller.isNetworkRequestAllowed("http://127.0.0.1:55123/api/sessions")).toBe(true);
      expect(controller.isNetworkRequestAllowed("https://evil.example/script.js")).toBe(false);

      // 4. Closing the window keeps Mel in the Dock and leaves mel --serve running!
      win1.simulateClose();
      controller.handleWindowAllClosed();
      expect(controller.getWindow()).toBeNull();
      expect(fakeProc.killed).toBe(false);
      expect(launcher.getState().state).toBe("ready");

      // 5. Reopening from Dock creates a new window directly on the running Web UI!
      controller.handleActivate();
      expect(createdWindows).toHaveLength(2);
      const win2 = createdWindows[1]!;
      expect(win2.loadedUrls).toEqual([`http://127.0.0.1:55123/#token=${capturedToken}`]);
      expect(spawnedArgs).toHaveLength(1);

      // 6. Quitting cleanly stops the managed mel server.
      await controller.handleBeforeQuit();
      expect(fakeProc.killed).toBe(true);
      expect(launcher.getState().state).toBe("stopped");
    } finally {
      await launcher.stop();
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });
});
