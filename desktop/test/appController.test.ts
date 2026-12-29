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

  simulateCrash(code = 137): void {
    this.exitCode = code;
    this.emit("exit", code, null);
  }
}

class FakeManagedWindow implements ManagedWindow {
  loadedUrls: string[] = [];
  shown = 0;
  focused = 0;
  restored = 0;
  reloaded = 0;
  minimized = false;
  destroyed = false;
  storageByOrigin = new Map<string, Record<string, string>>();

  private closeCbs: Array<() => void> = [];
  private closedCbs: Array<() => void> = [];
  private didFinishLoadCbs: Array<() => void> = [];
  private willNavigateCbs: Array<(url: string, preventDefault: () => void) => void> = [];
  private windowOpenHandler: ((url: string) => "deny") | null = null;

  loadURL(url: string): void {
    this.loadedUrls.push(url);
  }
  getURL(): string {
    return this.loadedUrls[this.loadedUrls.length - 1] ?? "";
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
  onClose(cb: () => void): void {
    this.closeCbs.push(cb);
  }
  onClosed(cb: () => void): void {
    this.closedCbs.push(cb);
  }
  onDidFinishLoad(cb: () => void): void {
    this.didFinishLoadCbs.push(cb);
  }
  onWillNavigate(cb: (url: string, preventDefault: () => void) => void): void {
    this.willNavigateCbs.push(cb);
  }
  setWindowOpenHandler(handler: (url: string) => "deny"): void {
    this.windowOpenHandler = handler;
  }
  async captureLocalStorage(): Promise<Record<string, string>> {
    const origin = this.currentOrigin();
    return origin ? { ...(this.storageByOrigin.get(origin) ?? {}) } : {};
  }
  async restoreLocalStorage(entries: Record<string, string>): Promise<boolean> {
    const origin = this.currentOrigin();
    if (!origin) return false;
    const bag = { ...(this.storageByOrigin.get(origin) ?? {}) };
    let changed = false;
    for (const [k, v] of Object.entries(entries)) {
      if (bag[k] !== v) {
        bag[k] = v;
        changed = true;
      }
    }
    this.storageByOrigin.set(origin, bag);
    return changed;
  }
  reload(): void {
    this.reloaded += 1;
  }

  private currentOrigin(): string | null {
    const u = this.getURL();
    try {
      const parsed = new URL(u);
      return parsed.protocol === "http:" || parsed.protocol === "https:" ? parsed.origin : null;
    } catch {
      return null;
    }
  }

  setStorageItem(key: string, value: string): void {
    const origin = this.currentOrigin();
    if (!origin) return;
    const bag = { ...(this.storageByOrigin.get(origin) ?? {}) };
    bag[key] = value;
    this.storageByOrigin.set(origin, bag);
  }

  triggerDidFinishLoad(): void {
    for (const cb of this.didFinishLoadCbs) cb();
  }

  simulateClose(): void {
    for (const cb of this.closeCbs) cb();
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

describe("DesktopAppController (M46 Phases 3–5)", () => {
  it("enforces single-instance lock and quits second launch without spawning mel", () => {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "mel-desktop-lock-"));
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
      userDataDir: tmpDir,
      requestSingleInstanceLock: () => false,
      createWindow: () => new FakeManagedWindow(),
      openExternal: vi.fn(),
      quitApp,
    });

    try {
      expect(controller.acquireSingleInstance()).toBe(false);
      expect(quitApp).toHaveBeenCalledTimes(1);
      expect(spawnFn).not.toHaveBeenCalled();
    } finally {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  it("shows Starting Mel…, loads Web UI with redacted token, enforces permissions & navigation, keeps running on window close, and stops on quit", async () => {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "mel-desktop-ctrl-"));
    const userDataDir = path.join(tmpDir, "userdata");
    const projectDir = path.join(tmpDir, "project");
    fs.mkdirSync(projectDir);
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

    const fetchImpl = async (input: string | URL): Promise<Response> => {
      const u = String(input);
      if (u.endsWith("/api/sessions")) {
        return new Response(JSON.stringify([]), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      return new Response(
        JSON.stringify({
          status: "ok",
          version: "0.12.0",
          api_version: 1,
          allow_api_auto_approve: false,
          active_turns: 0,
        }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      );
    };

    const launcher = new MelServerLauncher<SimpleHealthClient>({
      getConfig: async () => ({
        executablePath: fakeBin,
        attachUrl: "",
        attachToken: "",
        extraArgs: [],
        allowApiAutoApprove: false,
        workspaceRoot: projectDir,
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
      userDataDir,
      configuredWorkspace: projectDir,
      fetchImpl,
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

      expect(createdWindows).toHaveLength(1);
      const win1 = createdWindows[0]!;
      expect(win1.loadedUrls[0]).toMatch(new RegExp(`^${STARTING_PAGE_DATA_PREFIX}`));
      expect(decodeURIComponent(win1.loadedUrls[0]!)).toContain("Starting Mel…");
      expect(win1.loadedUrls[1]).toBe(`http://127.0.0.1:55123/#token=${capturedToken}`);
      expect(spawnedArgs[0]).not.toContain("--allow-api-auto-approve");

      // Token never appears in logs.
      const allLogs = [...sinkLines, ...logger.getEntries().map((e) => e.message)].join("\n");
      expect(capturedToken.length).toBeGreaterThanOrEqual(32);
      expect(allLogs).not.toContain(capturedToken);

      // Fix 2: permission guard allows ONLY clipboard-sanitized-write from Mel's own origin.
      expect(
        controller.isPermissionAllowed("clipboard-sanitized-write", "http://127.0.0.1:55123/traces"),
      ).toBe(true);
      expect(
        controller.isPermissionAllowed("clipboard-sanitized-write", "https://evil.example/"),
      ).toBe(false);
      expect(controller.isPermissionAllowed("clipboard-read", "http://127.0.0.1:55123/")).toBe(
        false,
      );
      expect(controller.isPermissionAllowed("notifications", "http://127.0.0.1:55123/")).toBe(
        false,
      );
      expect(controller.isPermissionAllowed("media", "http://127.0.0.1:55123/")).toBe(false);

      // Second launch reveals existing window.
      win1.minimized = true;
      controller.handleSecondInstance();
      expect(createdWindows).toHaveLength(1);
      expect(win1.restored).toBe(1);

      // Navigation & network guards.
      expect(win1.simulateNavigate("http://127.0.0.1:55123/traces").prevented).toBe(false);
      expect(win1.simulateNavigate("https://example.com/docs").prevented).toBe(true);
      expect(openExternal).toHaveBeenCalledWith("https://example.com/docs");
      expect(win1.simulateNavigate("file:///etc/passwd").prevented).toBe(true);
      expect(controller.isNetworkRequestAllowed("http://127.0.0.1:55123/api/sessions")).toBe(true);
      expect(controller.isNetworkRequestAllowed("https://fonts.googleapis.com/css2")).toBe(false);

      // Internal mel-action:// links are blocked from Web UI pages.
      expect(win1.simulateNavigate("mel-action://retry").prevented).toBe(true);

      // Closing window keeps Mel running in Dock.
      win1.simulateClose();
      controller.handleWindowAllClosed();
      expect(controller.getWindow()).toBeNull();
      expect(fakeProc.killed).toBe(false);
      expect(launcher.getState().state).toBe("ready");

      // Reopening attaches to live server.
      controller.handleActivate();
      expect(createdWindows).toHaveLength(2);
      expect(createdWindows[1]!.loadedUrls).toEqual([
        `http://127.0.0.1:55123/#token=${capturedToken}`,
      ]);

      // Quitting stops managed server cleanly.
      const shouldQuit = await controller.handleBeforeQuit();
      expect(shouldQuit).toBe(true);
      expect(fakeProc.killed).toBe(true);
      expect(launcher.getState().state).toBe("stopped");
    } finally {
      await launcher.stop();
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  it("Fix 1: reuses last port and preserves Dark mode across restarts even when the old port is busy", async () => {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "mel-desktop-fix1-"));
    const userDataDir = path.join(tmpDir, "userdata");
    const projectDir = path.join(tmpDir, "project");
    fs.mkdirSync(projectDir);
    const fakeBin = makeFakeMelBinary(tmpDir);

    const okFetch = async (input: string | URL): Promise<Response> => {
      if (String(input).endsWith("/api/sessions")) {
        return new Response("[]", { status: 200, headers: { "Content-Type": "application/json" } });
      }
      return new Response(
        JSON.stringify({ status: "ok", version: "0.12.0", api_version: 1, active_turns: 0 }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      );
    };

    // Launch 1: starts on port 56100, user sets Dark mode, quits.
    let port1Pref: number | null = null;
    const proc1 = new FakeChildProcess();
    const launcher1 = new MelServerLauncher<SimpleHealthClient>({
      getConfig: async () => ({
        executablePath: fakeBin,
        attachUrl: "",
        attachToken: "",
        extraArgs: [],
        allowApiAutoApprove: false,
        workspaceRoot: projectDir,
        preferredPort: port1Pref,
      }),
      logger: new DesktopLogger({ sink: () => {} }),
      createClient: createSimpleHealthClient,
      checkHealth: (c) => c.getHealth(),
      spawnFn: (() => {
        queueMicrotask(() => {
          proc1.stdout.write(
            JSON.stringify({
              event: "ready",
              host: "127.0.0.1",
              port: 56100,
              pid: 56100,
              version: "0.12.0",
              api_version: 1,
            }) + "\n",
          );
        });
        return proc1 as unknown as childProcess.ChildProcess;
      }) as unknown as SpawnFn,
      fetchImpl: okFetch,
      healthPollMs: 0,
    });
    const win1 = new FakeManagedWindow();
    const ctrl1 = new DesktopAppController({
      launcher: launcher1,
      logger: new DesktopLogger({ sink: () => {} }),
      userDataDir,
      configuredWorkspace: projectDir,
      onPreferredPortChange: (p) => {
        port1Pref = p;
      },
      fetchImpl: okFetch,
      requestSingleInstanceLock: () => true,
      createWindow: () => win1,
      openExternal: vi.fn(),
      quitApp: vi.fn(),
    });

    await ctrl1.onAppReady();
    win1.setStorageItem("maverick-theme", "dark");
    win1.setStorageItem("maverick-api-token", "should-never-be-saved");
    await ctrl1.handleBeforeQuit();

    expect(ctrl1.getPersistedState().lastPort).toBe(56100);
    expect(ctrl1.getPersistedState().pageStorage).toEqual({ "maverick-theme": "dark" });

    // Launch 2: tries saved port 56100 first, gets "already in use", falls back to --port 0 -> 56200,
    // restores `maverick-theme=dark` into the new origin, and reloads!
    let port2Pref: number | null = null;
    const requestedPorts: string[] = [];
    const proc2Busy = new FakeChildProcess();
    const proc2Ok = new FakeChildProcess();
    let spawnAttempt = 0;

    const launcher2 = new MelServerLauncher<SimpleHealthClient>({
      getConfig: async () => ({
        executablePath: fakeBin,
        attachUrl: "",
        attachToken: "",
        extraArgs: [],
        allowApiAutoApprove: false,
        workspaceRoot: projectDir,
        preferredPort: port2Pref,
      }),
      logger: new DesktopLogger({ sink: () => {} }),
      createClient: createSimpleHealthClient,
      checkHealth: (c) => c.getHealth(),
      spawnFn: ((_cmd: string, args: readonly string[]) => {
        const portIdx = args.indexOf("--port");
        requestedPorts.push(args[portIdx + 1] ?? "");
        spawnAttempt += 1;
        if (spawnAttempt === 1) {
          queueMicrotask(() => {
            proc2Busy.stderr.write("Error: port 56100 is already in use.\n");
            proc2Busy.emit("exit", 1, null);
          });
          return proc2Busy as unknown as childProcess.ChildProcess;
        }
        queueMicrotask(() => {
          proc2Ok.stdout.write(
            JSON.stringify({
              event: "ready",
              host: "127.0.0.1",
              port: 56200,
              pid: 56200,
              version: "0.12.0",
              api_version: 1,
            }) + "\n",
          );
        });
        return proc2Ok as unknown as childProcess.ChildProcess;
      }) as unknown as SpawnFn,
      fetchImpl: okFetch,
      healthPollMs: 0,
    });

    const win2 = new FakeManagedWindow();
    const ctrl2 = new DesktopAppController({
      launcher: launcher2,
      logger: new DesktopLogger({ sink: () => {} }),
      userDataDir,
      onPreferredPortChange: (p) => {
        port2Pref = p;
      },
      fetchImpl: okFetch,
      requestSingleInstanceLock: () => true,
      createWindow: () => win2,
      openExternal: vi.fn(),
      quitApp: vi.fn(),
    });

    try {
      await ctrl2.onAppReady();
      expect(requestedPorts).toEqual(["56100", "0"]);
      expect(ctrl2.getPersistedState().lastPort).toBe(56200);

      // Simulate page load finishing on the new port origin.
      win2.triggerDidFinishLoad();
      await new Promise((r) => setTimeout(r, 10));

      expect(win2.storageByOrigin.get("http://127.0.0.1:56200")).toEqual({
        "maverick-theme": "dark",
      });
      expect(win2.reloaded).toBe(1);
    } finally {
      await ctrl2.handleBeforeQuit();
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  it("Fix 4 & Phase 5: does not restart on health failures while a task is active (even with window closed), restarts on real crash, and warns on Cmd-Q", async () => {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "mel-desktop-fix4-"));
    const userDataDir = path.join(tmpDir, "userdata");
    const projectDir = path.join(tmpDir, "project");
    fs.mkdirSync(projectDir);
    const fakeBin = makeFakeMelBinary(tmpDir);

    let activeTasks = 1;
    let healthShouldFail = false;
    let spawnCount = 0;
    const procs: FakeChildProcess[] = [];

    const spawnFn = (() => {
      spawnCount += 1;
      const p = new FakeChildProcess();
      p.pid = 57000 + spawnCount;
      procs.push(p);
      queueMicrotask(() => {
        p.stdout.write(
          JSON.stringify({
            event: "ready",
            host: "127.0.0.1",
            port: 57000 + spawnCount,
            pid: p.pid,
            version: "0.12.0",
            api_version: 1,
          }) + "\n",
        );
      });
      return p as unknown as childProcess.ChildProcess;
    }) as unknown as SpawnFn;

    const fetchImpl = async (input: string | URL): Promise<Response> => {
      const u = String(input);
      if (u.endsWith("/api/sessions")) {
        const list =
          activeTasks > 0 ? [{ id: "s1", status: "running", workspace_root: projectDir }] : [];
        return new Response(JSON.stringify(list), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      if (healthShouldFail) {
        return new Response("busy", { status: 503 });
      }
      return new Response(
        JSON.stringify({
          status: "ok",
          version: "0.12.0",
          api_version: 1,
          active_turns: activeTasks,
        }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      );
    };

    const launcher = new MelServerLauncher<SimpleHealthClient>({
      getConfig: async () => ({
        executablePath: fakeBin,
        attachUrl: "",
        attachToken: "",
        extraArgs: [],
        allowApiAutoApprove: false,
        workspaceRoot: projectDir,
      }),
      logger: new DesktopLogger({ sink: () => {} }),
      createClient: createSimpleHealthClient,
      checkHealth: (c) => c.getHealth(),
      spawnFn,
      fetchImpl,
      healthPollMs: 0,
      healthFailureThreshold: 3,
    });

    const confirmQuit = vi.fn(async () => false);
    const win = new FakeManagedWindow();
    const controller = new DesktopAppController({
      launcher,
      logger: new DesktopLogger({ sink: () => {} }),
      userDataDir,
      configuredWorkspace: projectDir,
      confirmQuitWithActiveTasks: confirmQuit,
      fetchImpl,
      requestSingleInstanceLock: () => true,
      createWindow: () => win,
      openExternal: vi.fn(),
      quitApp: vi.fn(),
    });

    try {
      await controller.onAppReady();
      expect(spawnCount).toBe(1);

      // Close the window (Mel stays in Dock) while task is active.
      win.simulateClose();
      controller.handleWindowAllClosed();
      expect(controller.getWindow()).toBeNull();

      // 3 failed health probes must NOT kill or restart Mel while task is active!
      healthShouldFail = true;
      await launcher.checkHealthOnce();
      await launcher.checkHealthOnce();
      await launcher.checkHealthOnce();
      expect(procs[0]!.killed).toBe(false);
      expect(launcher.getState().state).toBe("ready");

      // Cmd-Q while task is active shows warning; Cancel keeps Mel & task alive.
      const firstQuit = await controller.handleBeforeQuit();
      expect(confirmQuit).toHaveBeenCalledWith(1);
      expect(firstQuit).toBe(false);
      expect(procs[0]!.killed).toBe(false);
      expect(launcher.getState().state).toBe("ready");

      // A real crash (process exit) STILL transitions to restarting even while task was active!
      healthShouldFail = false;
      procs[0]!.simulateCrash(137);
      expect(launcher.getState().state).toBe("restarting");

      // Clean up after verifying crash restart state.
      activeTasks = 0;
      confirmQuit.mockResolvedValueOnce(true);
      await launcher.stop();
    } finally {
      await launcher.stop();
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  it("Phase 4: prompts for a project folder on first run, rejects / and home, and remembers last project", async () => {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "mel-desktop-phase4-"));
    const userDataDir = path.join(tmpDir, "userdata");
    const fakeHome = path.join(tmpDir, "fakehome");
    const projectDir = path.join(fakeHome, "my-repo");
    fs.mkdirSync(projectDir, { recursive: true });
    const fakeBin = makeFakeMelBinary(tmpDir);

    const pickedResponses: Array<string | null> = ["/", fakeHome, null, projectDir];
    const pickFolder = vi.fn(async () => pickedResponses.shift() ?? null);

    let chosenWorkspace: string | null = null;
    const proc = new FakeChildProcess();
    const okFetch = async () =>
      new Response(JSON.stringify({ status: "ok", version: "0.12.0", api_version: 1 }), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });

    const launcher = new MelServerLauncher<SimpleHealthClient>({
      getConfig: async () => ({
        executablePath: fakeBin,
        attachUrl: "",
        attachToken: "",
        extraArgs: [],
        allowApiAutoApprove: false,
        workspaceRoot: chosenWorkspace,
      }),
      logger: new DesktopLogger({ sink: () => {} }),
      createClient: createSimpleHealthClient,
      checkHealth: (c) => c.getHealth(),
      spawnFn: (() => {
        queueMicrotask(() => {
          proc.stdout.write(
            JSON.stringify({
              event: "ready",
              host: "127.0.0.1",
              port: 58100,
              pid: 58100,
              version: "0.12.0",
              api_version: 1,
            }) + "\n",
          );
        });
        return proc as unknown as childProcess.ChildProcess;
      }) as unknown as SpawnFn,
      fetchImpl: okFetch,
      healthPollMs: 0,
    });

    const win = new FakeManagedWindow();
    const controller = new DesktopAppController({
      launcher,
      logger: new DesktopLogger({ sink: () => {} }),
      userDataDir,
      homeDir: fakeHome,
      pickFolder,
      onWorkspaceSelected: (ws) => {
        chosenWorkspace = ws;
      },
      fetchImpl: okFetch,
      requestSingleInstanceLock: () => true,
      createWindow: () => win,
      openExternal: vi.fn(),
      quitApp: vi.fn(),
    });

    try {
      await controller.onAppReady();
      // First two attempts (/ and fakeHome) were rejected; third (null/Cancel) shows Choose folder screen.
      expect(pickFolder).toHaveBeenCalledTimes(3);
      expect(decodeURIComponent(win.getURL())).toContain("Choose a project folder");
      expect(decodeURIComponent(win.getURL())).toContain("mel-action://choose-folder");
      expect(launcher.getState().state).toBe("stopped");

      // Clicking Choose folder… reprompts and starts Mel in `projectDir`.
      expect(win.simulateNavigate("mel-action://choose-folder").prevented).toBe(true);
      await new Promise((r) => setTimeout(r, 30));

      expect(controller.getActiveWorkspace()).toBe(fs.realpathSync(projectDir));
      expect(controller.getPersistedState().lastWorkspace).toBe(fs.realpathSync(projectDir));
      expect(launcher.getState().state).toBe("ready");
    } finally {
      await launcher.stop();
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  it("Phase 5: renders clear error screens with Retry for missing mel, outdated mel, F145 newer DB, db_locked, and Ollama not running", async () => {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "mel-desktop-phase5-err-"));
    const projectDir = path.join(tmpDir, "project");
    fs.mkdirSync(projectDir);
    const fakeBin = makeFakeMelBinary(tmpDir);

    type Case = {
      name: string;
      mode: "missing" | "outdated" | "newer_db" | "db_locked" | "ollama";
      expectedHeading: string;
    };
    const cases: Case[] = [
      { name: "missing mel", mode: "missing", expectedHeading: "Mel isn't installed" },
      { name: "outdated mel", mode: "outdated", expectedHeading: "Update Mel" },
      { name: "F145 newer DB", mode: "newer_db", expectedHeading: "Update Mel" },
      { name: "db locked", mode: "db_locked", expectedHeading: "Another Mel server is already open" },
      { name: "ollama not running", mode: "ollama", expectedHeading: "Ollama isn't running" },
    ];

    try {
      for (const tc of cases) {
        const userDataDir = path.join(tmpDir, `ud-${tc.mode}`);
        let recovered = false;

        const spawnFn = (() => {
          const p = new FakeChildProcess();
          queueMicrotask(() => {
            if (recovered) {
              p.stdout.write(
                JSON.stringify({
                  event: "ready",
                  host: "127.0.0.1",
                  port: 58900,
                  pid: 58900,
                  version: "0.12.0",
                  api_version: 1,
                }) + "\n",
              );
              return;
            }
            if (tc.mode === "outdated") {
              p.stderr.write("Error: No such option '--ready-json'\n");
              p.emit("exit", 2, null);
            } else if (tc.mode === "newer_db") {
              p.stderr.write(
                "Update Mel: /tmp/sessions.db was created by a newer version of Mel (schema 99, this Mel supports up to 7).\n",
              );
              p.emit("exit", 1, null);
            } else if (tc.mode === "db_locked") {
              p.stderr.write("Another Mel server is already using /tmp/sessions.db.\n");
              p.emit("exit", 1, null);
            } else {
              p.stdout.write(
                JSON.stringify({
                  event: "ready",
                  host: "127.0.0.1",
                  port: 58901,
                  pid: 58901,
                  version: "0.12.0",
                  api_version: 1,
                }) + "\n",
              );
            }
          });
          return p as unknown as childProcess.ChildProcess;
        }) as unknown as SpawnFn;

        const fetchImpl = async () => {
          if (tc.mode === "ollama" && !recovered) {
            return new Response(
              JSON.stringify({
                status: "ok",
                version: "0.12.0",
                api_version: 1,
                models: [],
                default_model: "ollama:qwen3.5:4b",
                unavailable_providers: { ollama: "Connection refused at http://127.0.0.1:11434" },
              }),
              { status: 200, headers: { "Content-Type": "application/json" } },
            );
          }
          return new Response(
            JSON.stringify({
              status: "ok",
              version: "0.12.0",
              api_version: 1,
              models: ["ollama:qwen3.5:4b"],
            }),
            { status: 200, headers: { "Content-Type": "application/json" } },
          );
        };

        const launcher = new MelServerLauncher<SimpleHealthClient>({
          getConfig: async () => ({
            executablePath: tc.mode === "missing" && !recovered ? "/nonexistent/mel" : fakeBin,
            attachUrl: "",
            attachToken: "",
            extraArgs: [],
            allowApiAutoApprove: false,
            workspaceRoot: projectDir,
          }),
          logger: new DesktopLogger({ sink: () => {} }),
          createClient: createSimpleHealthClient,
          checkHealth: (c) => c.getHealth(),
          spawnFn,
          fetchImpl,
          healthPollMs: 0,
        });

        const win = new FakeManagedWindow();
        const controller = new DesktopAppController({
          launcher,
          logger: new DesktopLogger({ sink: () => {} }),
          userDataDir,
          configuredWorkspace: projectDir,
          fetchImpl,
          requestSingleInstanceLock: () => true,
          createWindow: () => win,
          openExternal: vi.fn(),
          quitApp: vi.fn(),
        });

        await controller.onAppReady();
        const rendered = decodeURIComponent(win.getURL()).replace(/&#39;/g, "'");
        expect(rendered, tc.name).toContain(tc.expectedHeading);
        expect(rendered, tc.name).toContain("mel-action://retry");
        if (tc.mode === "missing") {
          expect(rendered).toContain(
            "uv tool install --compile-bytecode git+https://github.com/a-ramakrishnan/maverick_harness",
          );
          expect(rendered).not.toContain("uv tool install maverick-harness");
        }
        if (tc.mode === "ollama") {
          expect(rendered).toContain("Open Mel anyway");
          expect(rendered).toContain("mel-action://open-anyway");
        }

        // Clicking Retry after fixing the cause recovers and loads the live Web UI.
        recovered = true;
        expect(win.simulateNavigate("mel-action://retry").prevented).toBe(true);
        await new Promise((r) => setTimeout(r, 40));
        expect(win.getURL(), `${tc.name} retry`).toMatch(/^http:\/\/127\.0\.0\.1:58900\/#token=/);

        await launcher.stop();
      }
    } finally {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  it("Phase 5: 'Open Mel anyway' dismisses the Ollama screen until app restart, even after close/reopen or retry", async () => {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "mel-desktop-ollama-bypass-"));
    const userDataDir = path.join(tmpDir, "userdata");
    const projectDir = path.join(tmpDir, "project");
    fs.mkdirSync(projectDir);
    const fakeBin = makeFakeMelBinary(tmpDir);

    const spawnFn = (() => {
      const p = new FakeChildProcess();
      queueMicrotask(() => {
        p.stdout.write(
          JSON.stringify({
            event: "ready",
            host: "127.0.0.1",
            port: 58950,
            pid: 58950,
            version: "0.12.0",
            api_version: 1,
          }) + "\n",
        );
      });
      return p as unknown as childProcess.ChildProcess;
    }) as unknown as SpawnFn;

    const ollamaDownFetch = async () =>
      new Response(
        JSON.stringify({
          status: "ok",
          version: "0.12.0",
          api_version: 1,
          models: [],
          default_model: "ollama:qwen3.5:4b",
          unavailable_providers: { ollama: "Connection refused at http://127.0.0.1:11434" },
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
        workspaceRoot: projectDir,
      }),
      logger: new DesktopLogger({ sink: () => {} }),
      createClient: createSimpleHealthClient,
      checkHealth: (c) => c.getHealth(),
      spawnFn,
      fetchImpl: ollamaDownFetch,
      healthPollMs: 0,
    });

    const windows: FakeManagedWindow[] = [];
    const controller = new DesktopAppController({
      launcher,
      logger: new DesktopLogger({ sink: () => {} }),
      userDataDir,
      configuredWorkspace: projectDir,
      fetchImpl: ollamaDownFetch,
      requestSingleInstanceLock: () => true,
      createWindow: () => {
        const w = new FakeManagedWindow();
        windows.push(w);
        return w;
      },
      openExternal: vi.fn(),
      quitApp: vi.fn(),
    });

    try {
      await controller.onAppReady();
      const win1 = windows[0]!;
      const rendered = decodeURIComponent(win1.getURL()).replace(/&#39;/g, "'");
      expect(rendered).toContain("Ollama isn't running");
      expect(rendered).toContain("mel-action://open-anyway");

      // Click "Open Mel anyway" -> loads live Web UI.
      expect(win1.simulateNavigate("mel-action://open-anyway").prevented).toBe(true);
      expect(win1.getURL()).toMatch(/^http:\/\/127\.0\.0\.1:58950\/#token=/);

      // Closing and reopening window must NOT bring the Ollama screen back.
      win1.simulateClose();
      controller.handleWindowAllClosed();
      controller.handleActivate();
      const win2 = windows[1]!;
      expect(win2.getURL()).toMatch(/^http:\/\/127\.0\.0\.1:58950\/#token=/);

      // Even a server restart within the same app session must NOT show the Ollama screen again.
      await controller.retryStart();
      expect(win2.getURL()).toMatch(/^http:\/\/127\.0\.0\.1:58950\/#token=/);
    } finally {
      await launcher.stop();
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  it("F158: saved theme replaces stale page localStorage when returning to an older port (dark on A -> light on B -> back on A shows light)", async () => {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "mel-desktop-f158-"));
    const userDataDir = path.join(tmpDir, "userdata");
    const projectDir = path.join(tmpDir, "project");
    fs.mkdirSync(projectDir);
    const fakeBin = makeFakeMelBinary(tmpDir);

    // Shared simulated Chromium per-origin localStorage across launches.
    const sharedBrowserStorage = new Map<string, Record<string, string>>();
    const makeWindow = () => {
      const w = new FakeManagedWindow();
      w.storageByOrigin = sharedBrowserStorage;
      return w;
    };

    const okFetch = async (input: string | URL): Promise<Response> => {
      if (String(input).endsWith("/api/sessions")) {
        return new Response("[]", { status: 200, headers: { "Content-Type": "application/json" } });
      }
      return new Response(
        JSON.stringify({ status: "ok", version: "0.12.0", api_version: 1, active_turns: 0 }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      );
    };

    const bootOnPort = async (port: number) => {
      const proc = new FakeChildProcess();
      const launcher = new MelServerLauncher<SimpleHealthClient>({
        getConfig: async () => ({
          executablePath: fakeBin,
          attachUrl: "",
          attachToken: "",
          extraArgs: [],
          allowApiAutoApprove: false,
          workspaceRoot: projectDir,
        }),
        logger: new DesktopLogger({ sink: () => {} }),
        createClient: createSimpleHealthClient,
        checkHealth: (c) => c.getHealth(),
        spawnFn: (() => {
          queueMicrotask(() => {
            proc.stdout.write(
              JSON.stringify({
                event: "ready",
                host: "127.0.0.1",
                port,
                pid: port,
                version: "0.12.0",
                api_version: 1,
              }) + "\n",
            );
          });
          return proc as unknown as childProcess.ChildProcess;
        }) as unknown as SpawnFn,
        fetchImpl: okFetch,
        healthPollMs: 0,
      });
      const win = makeWindow();
      const ctrl = new DesktopAppController({
        launcher,
        logger: new DesktopLogger({ sink: () => {} }),
        userDataDir,
        configuredWorkspace: projectDir,
        fetchImpl: okFetch,
        requestSingleInstanceLock: () => true,
        createWindow: () => win,
        openExternal: vi.fn(),
        quitApp: vi.fn(),
      });
      await ctrl.onAppReady();
      win.triggerDidFinishLoad();
      await new Promise((r) => setTimeout(r, 15));
      return { ctrl, win };
    };

    try {
      // 1. Dark on port A (56301).
      const runA1 = await bootOnPort(56301);
      runA1.win.setStorageItem("maverick-theme", "dark");
      await runA1.ctrl.handleBeforeQuit();
      expect(sharedBrowserStorage.get("http://127.0.0.1:56301")?.["maverick-theme"]).toBe("dark");

      // 2. Switch to Light on port B (56302).
      const runB = await bootOnPort(56302);
      expect(sharedBrowserStorage.get("http://127.0.0.1:56302")?.["maverick-theme"]).toBe("dark");
      runB.win.setStorageItem("maverick-theme", "light");
      await runB.ctrl.handleBeforeQuit();
      expect(runB.ctrl.getPersistedState().pageStorage["maverick-theme"]).toBe("light");

      // 3. Back on port A (56301, whose Chromium storage still has stale "dark"):
      //    saved "light" must overwrite stale "dark" and reload!
      const runA2 = await bootOnPort(56301);
      expect(sharedBrowserStorage.get("http://127.0.0.1:56301")?.["maverick-theme"]).toBe("light");
      expect(runA2.win.reloaded).toBe(1);
      await runA2.ctrl.handleBeforeQuit();
    } finally {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  it("F159: quit warning and health-check guard count running swarm and eval runs (Cancel keeps running)", async () => {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "mel-desktop-f159-"));
    const projectDir = path.join(tmpDir, "project");
    fs.mkdirSync(projectDir);
    const fakeBin = makeFakeMelBinary(tmpDir);

    try {
      for (const kind of ["swarm", "eval"] as const) {
        const userDataDir = path.join(tmpDir, `ud-${kind}`);
        let healthShouldFail = false;
        const proc = new FakeChildProcess();

        const fetchImpl = async (input: string | URL): Promise<Response> => {
          const u = String(input);
          if (u.endsWith("/api/sessions")) {
            // No active chats — only swarm or eval is running!
            return new Response("[]", {
              status: 200,
              headers: { "Content-Type": "application/json" },
            });
          }
          if (healthShouldFail) {
            return new Response("busy", { status: 503 });
          }
          return new Response(
            JSON.stringify({
              status: "ok",
              version: "0.12.0",
              api_version: 1,
              active_turns: 1,
              active_swarm_runs: kind === "swarm" ? 1 : 0,
              active_eval_runs: kind === "eval" ? 1 : 0,
            }),
            { status: 200, headers: { "Content-Type": "application/json" } },
          );
        };

        const launcher = new MelServerLauncher<SimpleHealthClient>({
          getConfig: async () => ({
            executablePath: fakeBin,
            attachUrl: "",
            attachToken: "",
            extraArgs: [],
            allowApiAutoApprove: false,
            workspaceRoot: projectDir,
          }),
          logger: new DesktopLogger({ sink: () => {} }),
          createClient: createSimpleHealthClient,
          checkHealth: (c) => c.getHealth(),
          spawnFn: (() => {
            queueMicrotask(() => {
              proc.stdout.write(
                JSON.stringify({
                  event: "ready",
                  host: "127.0.0.1",
                  port: 56400,
                  pid: 56400,
                  version: "0.12.0",
                  api_version: 1,
                }) + "\n",
              );
            });
            return proc as unknown as childProcess.ChildProcess;
          }) as unknown as SpawnFn,
          fetchImpl,
          healthPollMs: 0,
          healthFailureThreshold: 3,
        });

        const confirmQuit = vi.fn(async () => false);
        const controller = new DesktopAppController({
          launcher,
          logger: new DesktopLogger({ sink: () => {} }),
          userDataDir,
          configuredWorkspace: projectDir,
          confirmQuitWithActiveTasks: confirmQuit,
          fetchImpl,
          requestSingleInstanceLock: () => true,
          createWindow: () => new FakeManagedWindow(),
          openExternal: vi.fn(),
          quitApp: vi.fn(),
        });

        await controller.onAppReady();

        // Active task count includes running swarm/eval even with 0 chats.
        expect(await controller.getActiveTaskCount(), kind).toBe(1);

        // Cmd-Q warns; Cancel keeps Mel & the swarm/eval run alive.
        const shouldQuit = await controller.handleBeforeQuit();
        expect(confirmQuit, kind).toHaveBeenCalledWith(1);
        expect(shouldQuit, kind).toBe(false);
        expect(proc.killed, kind).toBe(false);

        // 3 consecutive health failures must NOT restart Mel while swarm/eval is active.
        healthShouldFail = true;
        await launcher.checkHealthOnce();
        await launcher.checkHealthOnce();
        await launcher.checkHealthOnce();
        expect(proc.killed, kind).toBe(false);
        expect(launcher.getState().state, kind).toBe("ready");

        await launcher.stop();
      }
    } finally {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });
});
