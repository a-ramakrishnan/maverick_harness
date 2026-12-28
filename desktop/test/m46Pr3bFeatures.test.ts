import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";

import type {
  FetchLike,
  HealthCheckResponse,
  MelServerLauncher,
  ServerStateSnapshot,
  SimpleHealthClient,
} from "../../shared/mel-launcher";
import { DesktopAppController, type ManagedWindow } from "../src/appController";
import { loadDesktopSettings, saveDesktopSettingsPatch } from "../src/config";
import { defaultMacLogDir, DesktopLogger, isRoutineSuccessfulGetLog } from "../src/logger";
import {
  DesktopNotificationWatcher,
  extractNotifiableEvents,
  type DesktopNotificationPayload,
  type ServerEventRecord,
  type ServerSessionBrief,
} from "../src/notifications";
import { buildWebUiUrl, extractSessionIdFromUrl } from "../src/security";
import { loadDesktopState, saveDesktopState, type WindowBounds } from "../src/state";
import {
  DEFAULT_WINDOW_HEIGHT,
  DEFAULT_WINDOW_WIDTH,
  resolveRestoredWindowBounds,
  type DisplayWorkArea,
} from "../src/windowBounds";

const tempDirs: string[] = [];

function makeTempDir(prefix: string): string {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), prefix));
  tempDirs.push(dir);
  return dir;
}

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

afterEach(() => {
  while (tempDirs.length > 0) {
    const dir = tempDirs.pop();
    if (dir) fs.rmSync(dir, { recursive: true, force: true });
  }
});

class FakeWindow implements ManagedWindow {
  loadedUrls: string[] = [];
  destroyed = false;
  focused = false;
  minimized = false;
  bounds: WindowBounds = { x: 100, y: 120, width: 1280, height: 860 };
  private focusCbs: Array<() => void> = [];
  private boundsCbs: Array<(b: WindowBounds) => void> = [];
  private urlCbs: Array<(u: string) => void> = [];
  private closeCbs: Array<() => void> = [];
  private closedCbs: Array<() => void> = [];
  private didFinishLoadCbs: Array<() => void> = [];

  loadURL(url: string): void {
    this.loadedUrls.push(url);
    for (const cb of this.urlCbs) cb(url);
  }
  getURL(): string {
    return this.loadedUrls[this.loadedUrls.length - 1] ?? "";
  }
  show(): void {}
  focus(): void {
    this.focused = true;
    for (const cb of this.focusCbs) cb();
  }
  blur(): void {
    this.focused = false;
  }
  isFocused(): boolean {
    return !this.destroyed && this.focused;
  }
  isMinimized(): boolean {
    return this.minimized;
  }
  restore(): void {
    this.minimized = false;
  }
  isDestroyed(): boolean {
    return this.destroyed;
  }
  getBounds(): WindowBounds {
    return { ...this.bounds };
  }
  simulateMoveResize(next: WindowBounds): void {
    this.bounds = { ...next };
    for (const cb of this.boundsCbs) cb(this.bounds);
  }
  simulateNavigateInPage(url: string): void {
    this.loadedUrls.push(url);
    for (const cb of this.urlCbs) cb(url);
  }
  simulateDidFinishLoad(): void {
    for (const cb of this.didFinishLoadCbs) cb();
  }
  onFocus(cb: () => void): void {
    this.focusCbs.push(cb);
  }
  onBoundsChanged(cb: (bounds: WindowBounds) => void): void {
    this.boundsCbs.push(cb);
  }
  onUrlChanged(cb: (url: string) => void): void {
    this.urlCbs.push(cb);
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
  onWillNavigate(): void {}
  setWindowOpenHandler(): void {}
  async captureLocalStorage(): Promise<Record<string, string>> {
    return {};
  }
  async restoreLocalStorage(): Promise<boolean> {
    return false;
  }
  switchedSessionsInPage: string[] = [];
  allowInPageSwitch = false;
  async switchSessionInPage(sessionId: string): Promise<boolean> {
    if (!this.allowInPageSwitch) return false;
    this.switchedSessionsInPage.push(sessionId);
    const cur = this.getURL();
    if (cur.startsWith("http://")) {
      const u = new URL(cur);
      u.searchParams.set("session", sessionId);
      u.hash = "";
      this.simulateNavigateInPage(u.toString());
    }
    return true;
  }
  reload(): void {}
  close(): void {
    for (const cb of this.closeCbs) cb();
    this.destroyed = true;
    this.focused = false;
    for (const cb of this.closedCbs) cb();
  }
}

class FakeLauncher {
  private snap: ServerStateSnapshot = {
    state: "stopped",
    baseUrl: null,
    pid: null,
    error: null,
    errorKind: null,
    version: null,
    apiVersion: null,
    attachMode: false,
  };
  private token: string | null = "secret-bearer-token-0123456789abcdef";
  private lastHealth: HealthCheckResponse | null = null;
  private listeners = new Set<(snap: ServerStateSnapshot) => void>();
  public autoReady = true;

  asLauncher(): MelServerLauncher<SimpleHealthClient> {
    return this as unknown as MelServerLauncher<SimpleHealthClient>;
  }

  getState(): ServerStateSnapshot {
    return { ...this.snap };
  }
  getToken(): string | null {
    return this.token;
  }
  getClient(): SimpleHealthClient | null {
    return null;
  }
  getLastHealth(): HealthCheckResponse | null {
    return this.lastHealth;
  }
  setTurnActiveChecker(): void {}
  onStateChange(listener: (snap: ServerStateSnapshot) => void): () => void {
    this.listeners.add(listener);
    return () => this.listeners.delete(listener);
  }
  emit(next: Partial<ServerStateSnapshot>, health?: HealthCheckResponse | null): void {
    this.snap = { ...this.snap, ...next };
    if (health !== undefined) this.lastHealth = health;
    for (const l of this.listeners) l(this.getState());
  }
  async start(): Promise<void> {
    this.emit({ state: "starting", baseUrl: null, error: null });
    if (this.autoReady) {
      this.emit(
        { state: "ready", baseUrl: "http://127.0.0.1:43210", pid: 9999, error: null },
        { status: "ok", active_turns: 0, models: ["qwen2.5-coder"] },
      );
    }
  }
  async restart(): Promise<void> {
    await this.start();
  }
  async stop(): Promise<void> {
    this.emit({ state: "stopped", baseUrl: null, pid: null });
  }
}

// ---------------------------------------------------------------------------
// Phase 5: App log (F164)
// ---------------------------------------------------------------------------

describe("M46 Phase 5 (F164): DesktopLogger file logging, permissions, rotation, redaction, and start timings", () => {
  it("computes ~/Library/Logs/Mel on macOS and fallback dir on other platforms", () => {
    expect(defaultMacLogDir("/Users/alice", "darwin")).toBe("/Users/alice/Library/Logs/Mel");
    expect(defaultMacLogDir("/home/alice", "linux", "/tmp/userdata")).toBe("/tmp/userdata/logs");
  });

  it("writes user-only (0700/0600) logs, redacts tokens, and rotates + prunes oldest files under size limit", () => {
    const tmp = makeTempDir("mel-log-");
    const logDir = path.join(tmp, "Logs", "Mel");
    const sinkLines: string[] = [];
    const secret = "tok_super_secret_9876543210";

    const logger = new DesktopLogger({
      logDir,
      maxFileBytes: 400,
      maxTotalBytes: 1100,
      sink: (line) => sinkLines.push(line),
      startTimeMs: 1_000,
    });
    logger.registerSecret(secret);

    logger.info(`Bearer token ${secret} and #token=inline_secret_xyz Authorization: Bearer inline_hdr`);
    for (let i = 0; i < 40; i += 1) {
      logger.info(`Startup line ${i} padding=${"x".repeat(40)}`);
    }

    const dirMode = fs.statSync(logDir).mode & 0o777;
    if (process.platform !== "win32") {
      expect(dirMode).toBe(0o700);
    }

    const files = fs.readdirSync(logDir).filter((f) => f.startsWith("mel"));
    expect(files.length).toBeGreaterThanOrEqual(1);
    let totalBytes = 0;
    let combined = "";
    for (const name of files) {
      const full = path.join(logDir, name);
      const fd = fs.openSync(full, "r");
      try {
        const st = fs.fstatSync(fd);
        if (process.platform !== "win32") {
          expect(st.mode & 0o777).toBe(0o600);
        }
        totalBytes += st.size;
        combined += fs.readFileSync(fd, "utf-8");
      } finally {
        fs.closeSync(fd);
      }
    }

    // Total log size stays bounded (oldest archives deleted).
    expect(totalBytes).toBeLessThanOrEqual(1100 + 400);
    // Secret tokens never appear on disk or in sink output.
    const allText = `${combined}\n${sinkLines.join("\n")}`;
    expect(allText).not.toContain(secret);
    expect(allText).not.toContain("inline_secret_xyz");
    expect(allText).not.toContain("inline_hdr");
    expect(allText).toContain("[REDACTED]");
  });

  it("records all five startup step timings once each without throwing when log path is unwritable", () => {
    const tmp = makeTempDir("mel-unwritable-");
    // Create a regular file where logDir expects a directory -> mkdirSync/openSync fails!
    const blockingFile = path.join(tmp, "not-a-directory");
    fs.writeFileSync(blockingFile, "block", "utf-8");

    const lines: string[] = [];
    const logger = new DesktopLogger({
      logDir: blockingFile,
      sink: (line) => lines.push(line),
      startTimeMs: Date.now() - 25,
    });

    // Must never throw and must keep logging to sink / ring buffer.
    expect(() => logger.recordStartupStep("app_ready")).not.toThrow();
    expect(() => logger.recordStartupStep("folder_chosen")).not.toThrow();
    expect(() => logger.recordStartupStep("mel_found")).not.toThrow();
    expect(() => logger.recordStartupStep("server_healthy")).not.toThrow();
    expect(() => logger.recordStartupStep("page_loaded")).not.toThrow();
    // Duplicate step calls are ignored.
    logger.recordStartupStep("app_ready");

    expect(logger.isFileLoggingEnabled()).toBe(false);
    const startupLines = lines.filter((l) => l.includes("Startup step ["));
    expect(startupLines).toHaveLength(5);
    expect(startupLines[0]).toMatch(/Startup step \[app_ready\]: \+\d+ms \(total \d+ms\)/);
    expect(startupLines[4]).toMatch(/Startup step \[page_loaded\]: \+\d+ms \(total \d+ms\)/);
  });

  it("logs all five startup steps during controller startup and wires Show Logs", async () => {
    const tmp = makeTempDir("mel-ctrl-logs-");
    const fakeHome = path.join(tmp, "home");
    const project = path.join(tmp, "project");
    const logDir = path.join(tmp, "Logs", "Mel");
    const userDataDir = path.join(tmp, "userdata");
    fs.mkdirSync(fakeHome);
    fs.mkdirSync(project);

    const logger = new DesktopLogger({ logDir, sink: () => {} });
    const launcher = new FakeLauncher();
    const openLogsFolder = vi.fn();
    let createdWin: FakeWindow | null = null;

    const controller = new DesktopAppController({
      launcher: launcher.asLauncher(),
      logger,
      userDataDir,
      homeDir: fakeHome,
      configuredWorkspace: project,
      openLogsFolder,
      requestSingleInstanceLock: () => true,
      createWindow: () => {
        createdWin = new FakeWindow();
        return createdWin;
      },
      openExternal: vi.fn(),
      quitApp: vi.fn(),
    });

    await controller.onAppReady();
    createdWin!.simulateDidFinishLoad();
    await controller.showLogs();

    expect(openLogsFolder).toHaveBeenCalledWith(logDir, path.join(logDir, "mel.log"));
    const diskLog = fs.readFileSync(path.join(logDir, "mel.log"), "utf-8");
    expect(diskLog).toContain("Startup step [app_ready]:");
    expect(diskLog).toContain("Startup step [folder_chosen]:");
    expect(diskLog).toContain("Startup step [mel_found]:");
    expect(diskLog).toContain("Startup step [server_healthy]:");
    expect(diskLog).toContain("Startup step [page_loaded]:");
    expect(diskLog).not.toContain(launcher.getToken()!);
  });
});

// ---------------------------------------------------------------------------
// Phase 6: Notifications
// ---------------------------------------------------------------------------

describe("M46 Phase 6: main-process notifications, privacy, deduplication, and settings", () => {
  it("extracts only chat name + generic reason for all 5 notifiable events and skips TurnStopped & resolved items", () => {
    const events: ServerEventRecord[] = [
      { seq: 1, event_type: "TurnStarted" },
      { seq: 2, event_type: "ApprovalRequired", call_id: "c-resolved" },
      { seq: 3, event_type: "ApprovalResolved", call_id: "c-resolved" },
      { seq: 4, event_type: "ApprovalRequired", call_id: "c-open" },
      { seq: 5, event_type: "QuestionAsked", request_id: "q-open", kind: "question" },
      { seq: 6, event_type: "QuestionAsked", request_id: "p-open", kind: "plan_approval" },
      { seq: 7, event_type: "AssistantReply", awaiting_input: true },
      { seq: 8, event_type: "AssistantReply", awaiting_input: false },
      { seq: 9, event_type: "TurnStarted" },
      { seq: 10, event_type: "RunError" },
      { seq: 11, event_type: "TurnStopped", reason: "cancelled" },
      { seq: 12, event_type: "TurnStopped", reason: "interrupted" },
    ];

    const { notifications, maxSeq } = extractNotifiableEvents(
      "sess-1",
      "Fix login bug",
      events,
      0,
    );

    expect(maxSeq).toBe(12);
    expect(notifications.map((n) => [n.kind, n.title, n.body])).toEqual([
      ["approval", "Fix login bug", "Needs your approval"],
      ["question", "Fix login bug", "Has a question for you"],
      ["plan_approval", "Fix login bug", "Has a plan to approve"],
      ["finished", "Fix login bug", "Finished"],
      ["error", "Fix login bug", "Task failed"],
    ]);
  });

  it("never leaks commands, file contents, question text, or error details into notifications", async () => {
    const notified: DesktopNotificationPayload[] = [];
    const sessions: ServerSessionBrief[] = [
      { session_id: "s1", title: "Deploy check", status: "idle", turns: 0, updated_at: "t0" },
    ];
    let eventsBySession: Record<string, Array<Record<string, unknown>>> = { s1: [] };

    const fetchImpl: FetchLike = async (url) => {
      const body = url.endsWith("/api/sessions")
        ? sessions
        : (eventsBySession["s1"] ?? []);
      return jsonResponse(body);
    };

    const watcher = new DesktopNotificationWatcher({
      fetchImpl,
      logger: new DesktopLogger({ sink: () => {} }),
      isEnabled: () => true,
      isWindowFocused: () => false,
      onNotify: (p) => notified.push(p),
      pollIntervalMs: 0,
    });

    watcher.start("http://127.0.0.1:41234", "tok-secret-123");
    await watcher.pollOnce(); // baseline (silent)
    expect(notified).toHaveLength(0);

    // Emit sensitive payloads in server events.
    sessions[0] = {
      session_id: "s1",
      title: "Deploy check",
      status: "awaiting_approval",
      turns: 1,
      updated_at: "t1",
    };
    eventsBySession["s1"] = [
      {
        seq: 1,
        event_type: "ApprovalRequired",
        call_id: "c1",
        tool_name: "bash",
        args: { command: "rm -rf /secret/db && cat ~/.ssh/id_rsa" },
      },
      {
        seq: 2,
        event_type: "QuestionAsked",
        request_id: "q1",
        kind: "question",
        question: "What is your production API key?",
      },
      {
        seq: 3,
        event_type: "RunError",
        error: "Traceback: secret_file_contents_999 failed",
      },
    ];

    await watcher.pollOnce();
    // Repeated poll must NOT duplicate notifications.
    await watcher.pollOnce();

    expect(notified).toHaveLength(3);
    const serialized = JSON.stringify(notified);
    expect(serialized).not.toContain("rm -rf");
    expect(serialized).not.toContain("id_rsa");
    expect(serialized).not.toContain("production API key");
    expect(serialized).not.toContain("secret_file_contents_999");
    expect(serialized).not.toContain("tok-secret-123");
  });

  it("suppresses notifications when focused, skips old events on startup/reconnect, skips TurnStopped, and respects settings", async () => {
    const notified: DesktopNotificationPayload[] = [];
    let focused = false;
    let enabled = true;

    const sessions: ServerSessionBrief[] = [
      { session_id: "s-old", title: "Old chat", status: "idle", turns: 1, updated_at: "t0" },
    ];
    const eventsBySession: Record<string, ServerEventRecord[]> = {
      "s-old": [
        { seq: 1, event_type: "ApprovalRequired", call_id: "old-c1" },
        { seq: 2, event_type: "AssistantReply", awaiting_input: false },
      ],
    };

    const fetchImpl: FetchLike = async (url) => {
      if (url.endsWith("/api/sessions")) {
        return jsonResponse(sessions);
      }
      const match = url.match(/\/api\/sessions\/([^/]+)\/events$/);
      const sid = match ? decodeURIComponent(match[1] ?? "") : "";
      return jsonResponse(eventsBySession[sid] ?? []);
    };

    const watcher = new DesktopNotificationWatcher({
      fetchImpl,
      logger: new DesktopLogger({ sink: () => {} }),
      isEnabled: () => enabled,
      isWindowFocused: () => focused,
      onNotify: (p) => notified.push(p),
      pollIntervalMs: 0,
    });

    // Startup baseline must stay completely silent for old events.
    watcher.start("http://127.0.0.1:41234", "tok1");
    await watcher.pollOnce();
    expect(notified).toHaveLength(0);

    // While window IS focused, new finished event does NOT notify.
    focused = true;
    sessions[0] = { ...sessions[0]!, turns: 2, updated_at: "t1" };
    eventsBySession["s-old"]!.push({ seq: 3, event_type: "AssistantReply", awaiting_input: false });
    await watcher.pollOnce();
    expect(notified).toHaveLength(0);

    // User-stopped turn while unfocused does NOT notify.
    focused = false;
    sessions[0] = { ...sessions[0]!, updated_at: "t2" };
    eventsBySession["s-old"]!.push({ seq: 4, event_type: "TurnStopped", reason: "cancelled" });
    await watcher.pollOnce();
    expect(notified).toHaveLength(0);

    // Disabled setting does NOT notify.
    enabled = false;
    sessions[0] = { ...sessions[0]!, turns: 3, updated_at: "t3" };
    eventsBySession["s-old"]!.push({ seq: 5, event_type: "AssistantReply", awaiting_input: false });
    await watcher.pollOnce();
    expect(notified).toHaveLength(0);

    // Re-enabled & unfocused -> notifies once.
    enabled = true;
    sessions[0] = { ...sessions[0]!, turns: 4, updated_at: "t4" };
    eventsBySession["s-old"]!.push({ seq: 6, event_type: "AssistantReply", awaiting_input: false });
    await watcher.pollOnce();
    expect(notified).toHaveLength(1);
    expect(notified[0]?.kind).toBe("finished");

    // Reconnect (new server token/port) rebuilds baseline silently: no old events re-notified.
    watcher.start("http://127.0.0.1:49999", "tok2");
    await watcher.pollOnce();
    expect(notified).toHaveLength(1);
  });

  it("persists notifications setting in settings.json and honors MEL_NOTIFICATIONS=0", () => {
    const userDataDir = makeTempDir("mel-notif-cfg-");
    expect(loadDesktopSettings({ userDataDir, env: {}, argv: [] }).notifications).toBe(true);

    saveDesktopSettingsPatch(userDataDir, { notifications: false });
    expect(loadDesktopSettings({ userDataDir, env: {}, argv: [] }).notifications).toBe(false);

    expect(
      loadDesktopSettings({ userDataDir, env: { MEL_NOTIFICATIONS: "1" }, argv: [] }).notifications,
    ).toBe(true);
    expect(
      loadDesktopSettings({ userDataDir, env: { MEL_NOTIFICATIONS: "0" }, argv: [] }).notifications,
    ).toBe(false);
  });

  it("clicking a notification reopens a closed window and navigates straight to that chat", async () => {
    const tmp = makeTempDir("mel-notif-click-");
    const fakeHome = path.join(tmp, "home");
    const project = path.join(tmp, "project");
    const userDataDir = path.join(tmp, "userdata");
    fs.mkdirSync(fakeHome);
    fs.mkdirSync(project);

    const launcher = new FakeLauncher();
    const windows: FakeWindow[] = [];
    const shownNotifications: Array<{ payload: DesktopNotificationPayload; click: () => void }> = [];

    let sessionStatus = "idle";
    let sessionEvents: ServerEventRecord[] = [];
    const fetchImpl: FetchLike = async (url) => {
      if (url.endsWith("/api/sessions")) {
        return jsonResponse([
          {
            session_id: "sess-target",
            title: "Refactor parser",
            status: sessionStatus,
            turns: sessionEvents.length,
            updated_at: `t-${sessionEvents.length}`,
            workspace_root: project,
          },
        ]);
      }
      return jsonResponse(sessionEvents);
    };

    const controller = new DesktopAppController({
      launcher: launcher.asLauncher(),
      logger: new DesktopLogger({ sink: () => {} }),
      userDataDir,
      homeDir: fakeHome,
      configuredWorkspace: project,
      fetchImpl,
      notificationPollIntervalMs: 0,
      showNotification: (payload, onClick) => {
        shownNotifications.push({ payload, click: onClick });
      },
      requestSingleInstanceLock: () => true,
      createWindow: () => {
        const w = new FakeWindow();
        windows.push(w);
        return w;
      },
      openExternal: vi.fn(),
      quitApp: vi.fn(),
    });

    await controller.onAppReady();
    // Baseline watcher (already started on ready), then close the window!
    await controller.pollNotificationsOnce();
    windows[0]!.close();
    expect(controller.getWindow()).toBeNull();

    // New approval arrives while window is closed -> notification delivered.
    sessionStatus = "awaiting_approval";
    sessionEvents = [{ seq: 1, event_type: "ApprovalRequired", call_id: "call-7" }];
    await controller.pollNotificationsOnce();

    expect(shownNotifications).toHaveLength(1);
    expect(shownNotifications[0]?.payload).toMatchObject({
      sessionId: "sess-target",
      title: "Refactor parser",
      body: "Needs your approval",
    });

    // Click notification -> reopens window directly at ?session=sess-target!
    shownNotifications[0]!.click();
    await new Promise((r) => setTimeout(r, 10));

    expect(windows).toHaveLength(2);
    expect(windows[1]!.loadedUrls).toEqual([
      buildWebUiUrl("http://127.0.0.1:43210", launcher.getToken()!, "sess-target"),
    ]);
  });
});

// ---------------------------------------------------------------------------
// Phase 7: Reopen where you left off
// ---------------------------------------------------------------------------

describe("M46 Phase 7: restoring last chat, window bounds, older state.json, and missing chat/folder/screen fallbacks", () => {
  it("loads older state.json files (without lastSessionId or windowBounds) cleanly", () => {
    const userDataDir = makeTempDir("mel-old-state-");
    fs.writeFileSync(
      path.join(userDataDir, "state.json"),
      JSON.stringify({
        lastPort: 45123,
        lastWorkspace: "/tmp/old-project",
        pageStorage: { "maverick-theme": "dark" },
      }),
      "utf-8",
    );

    const state = loadDesktopState(userDataDir);
    expect(state.lastPort).toBe(45123);
    expect(state.lastWorkspace).toBe("/tmp/old-project");
    expect(state.pageStorage).toEqual({ "maverick-theme": "dark" });
    expect(state.lastSessionId).toBeNull();
    expect(state.windowBounds).toBeNull();
  });

  it("restores visible window bounds, clamps partially off-screen bounds, and falls back when a screen is disconnected", () => {
    const primary: DisplayWorkArea = { x: 0, y: 25, width: 1440, height: 875 };

    // Normal visible bounds stay intact.
    expect(
      resolveRestoredWindowBounds({ x: 80, y: 60, width: 1100, height: 750 }, [primary]),
    ).toEqual({ x: 80, y: 60, width: 1100, height: 750 });

    // Partially off-screen bounds are clamped fully inside the display.
    expect(
      resolveRestoredWindowBounds({ x: 1200, y: 700, width: 1000, height: 700 }, [primary]),
    ).toEqual({ x: 440, y: 200, width: 1000, height: 700 });

    // Disconnected external monitor (bounds completely outside connected displays) falls back centered on primary.
    expect(
      resolveRestoredWindowBounds({ x: 2560, y: 100, width: 1200, height: 800 }, [primary]),
    ).toEqual({
      x: Math.round((1440 - DEFAULT_WINDOW_WIDTH) / 2),
      y: Math.round(25 + (875 - DEFAULT_WINDOW_HEIGHT) / 2),
      width: DEFAULT_WINDOW_WIDTH,
      height: DEFAULT_WINDOW_HEIGHT,
    });
  });

  it("restores saved lastSessionId and windowBounds on startup, and clears lastSessionId if chat or its folder is gone", async () => {
    const tmp = makeTempDir("mel-restore-");
    const fakeHome = path.join(tmp, "home");
    const projectA = path.join(tmp, "project-a");
    const deletedFolder = path.join(tmp, "deleted-folder");
    const userDataDir = path.join(tmp, "userdata");
    fs.mkdirSync(fakeHome);
    fs.mkdirSync(projectA);

    const savedBounds: WindowBounds = { x: 140, y: 90, width: 1080, height: 740 };
    saveDesktopState(userDataDir, {
      lastPort: null,
      lastWorkspace: projectA,
      pageStorage: {},
      lastSessionId: "sess-alive",
      windowBounds: savedBounds,
    });

    // 1. Existing chat + existing folder -> restored!
    const createdBounds1: Array<unknown> = [];
    let win1: FakeWindow | null = null;
    const launcher1 = new FakeLauncher();
    const ctrl1 = new DesktopAppController({
      launcher: launcher1.asLauncher(),
      logger: new DesktopLogger({ sink: () => {} }),
      userDataDir,
      homeDir: fakeHome,
      configuredWorkspace: projectA,
      notificationPollIntervalMs: 0,
      getDisplays: () => [{ x: 0, y: 25, width: 1920, height: 1055 }],
      fetchImpl: async () =>
        jsonResponse([{ session_id: "sess-alive", workspace_root: projectA }]),
      requestSingleInstanceLock: () => true,
      createWindow: (b) => {
        createdBounds1.push(b);
        win1 = new FakeWindow();
        return win1;
      },
      openExternal: vi.fn(),
      quitApp: vi.fn(),
    });

    await ctrl1.onAppReady();
    await new Promise((r) => setTimeout(r, 10));

    expect(createdBounds1[0]).toEqual(savedBounds);
    expect(win1!.loadedUrls.at(-1)).toBe(
      buildWebUiUrl("http://127.0.0.1:43210", launcher1.getToken()!, "sess-alive"),
    );

    // Navigating to another chat updates state.json immediately.
    win1!.simulateNavigateInPage("http://127.0.0.1:43210/?session=sess-next");
    expect(loadDesktopState(userDataDir).lastSessionId).toBe("sess-next");

    // Moving/resizing window updates state.json.
    win1!.simulateMoveResize({ x: 200, y: 150, width: 1120, height: 780 });
    expect(loadDesktopState(userDataDir).windowBounds).toEqual({
      x: 200,
      y: 150,
      width: 1120,
      height: 780,
    });

    // 2. Chat exists in server DB, but its folder was deleted -> opens normally & clears lastSessionId!
    let win2: FakeWindow | null = null;
    const launcher2 = new FakeLauncher();
    const ctrl2 = new DesktopAppController({
      launcher: launcher2.asLauncher(),
      logger: new DesktopLogger({ sink: () => {} }),
      userDataDir,
      homeDir: fakeHome,
      configuredWorkspace: projectA,
      notificationPollIntervalMs: 0,
      fetchImpl: async () =>
        jsonResponse([{ session_id: "sess-next", workspace_root: deletedFolder }]),
      requestSingleInstanceLock: () => true,
      createWindow: () => {
        win2 = new FakeWindow();
        return win2;
      },
      openExternal: vi.fn(),
      quitApp: vi.fn(),
    });

    await ctrl2.onAppReady();
    await new Promise((r) => setTimeout(r, 10));

    expect(win2!.loadedUrls.at(-1)).toBe(
      buildWebUiUrl("http://127.0.0.1:43210", launcher2.getToken()!, null),
    );
    expect(loadDesktopState(userDataDir).lastSessionId).toBeNull();

    // 3. Saved chat was deleted from server -> opens normally & clears lastSessionId!
    saveDesktopState(userDataDir, {
      ...loadDesktopState(userDataDir),
      lastSessionId: "sess-gone",
    });
    let win3: FakeWindow | null = null;
    const launcher3 = new FakeLauncher();
    const ctrl3 = new DesktopAppController({
      launcher: launcher3.asLauncher(),
      logger: new DesktopLogger({ sink: () => {} }),
      userDataDir,
      homeDir: fakeHome,
      configuredWorkspace: projectA,
      notificationPollIntervalMs: 0,
      fetchImpl: async () =>
        jsonResponse([{ session_id: "sess-other", workspace_root: projectA }]),
      requestSingleInstanceLock: () => true,
      createWindow: () => {
        win3 = new FakeWindow();
        return win3;
      },
      openExternal: vi.fn(),
      quitApp: vi.fn(),
    });

    await ctrl3.onAppReady();
    await new Promise((r) => setTimeout(r, 10));

    expect(win3!.loadedUrls.at(-1)).toBe(
      buildWebUiUrl("http://127.0.0.1:43210", launcher3.getToken()!, null),
    );
    expect(loadDesktopState(userDataDir).lastSessionId).toBeNull();
  });

  it("extracts session query param only from Mel's allowed origin", () => {
    expect(
      extractSessionIdFromUrl("http://127.0.0.1:43210/?session=abc-123#token=secret", "http://127.0.0.1:43210"),
    ).toBe("abc-123");
    expect(
      extractSessionIdFromUrl("https://evil.example/?session=abc-123", "http://127.0.0.1:43210"),
    ).toBeNull();
  });
});

// ---------------------------------------------------------------------------
// Phase 8: Folder on the Dock icon
// ---------------------------------------------------------------------------

describe("M46 Phase 8: dropping a folder on the Dock icon (open, starting, closed, and refusals)", () => {
  it("opens a new idle chat in the dropped folder when Mel is already running without cancelling active tasks", async () => {
    const tmp = makeTempDir("mel-drop-open-");
    const fakeHome = path.join(tmp, "home");
    const projectA = path.join(tmp, "project-a");
    const projectB = path.join(tmp, "project-b");
    const userDataDir = path.join(tmp, "userdata");
    fs.mkdirSync(fakeHome);
    fs.mkdirSync(projectA);
    fs.mkdirSync(projectB);

    const createdRequests: Array<{ url: string; method?: string; body?: string }> = [];
    const fetchImpl: FetchLike = async (url, init) => {
      const bodyStr = typeof init?.body === "string" ? init.body : undefined;
      createdRequests.push({ url, method: init?.method, body: bodyStr });
      if (init?.method === "POST" && url.endsWith("/api/sessions")) {
        return jsonResponse({ session_id: "sess-from-drop-b" });
      }
      return jsonResponse([]);
    };

    const launcher = new FakeLauncher();
    let win: FakeWindow | null = null;
    const stopSpy = vi.spyOn(launcher, "stop");

    const controller = new DesktopAppController({
      launcher: launcher.asLauncher(),
      logger: new DesktopLogger({ sink: () => {} }),
      userDataDir,
      homeDir: fakeHome,
      configuredWorkspace: projectA,
      fetchImpl,
      notificationPollIntervalMs: 0,
      requestSingleInstanceLock: () => true,
      createWindow: () => {
        win = new FakeWindow();
        return win;
      },
      openExternal: vi.fn(),
      quitApp: vi.fn(),
    });

    await controller.onAppReady();

    // Drop projectB onto the open app.
    const ok = await controller.handleDroppedPath(projectB);
    expect(ok).toBe(true);
    expect(stopSpy).not.toHaveBeenCalled();

    const postCall = createdRequests.find((r) => r.method === "POST");
    expect(postCall).toBeDefined();
    expect(JSON.parse(postCall!.body!)).toMatchObject({
      workspace_root: fs.realpathSync(projectB),
      auto_approve: false,
    });
    expect(win!.loadedUrls.at(-1)).toBe(
      buildWebUiUrl("http://127.0.0.1:43210", launcher.getToken()!, "sess-from-drop-b"),
    );
    expect(loadDesktopState(userDataDir).lastWorkspace).toBe(fs.realpathSync(projectB));
    expect(loadDesktopState(userDataDir).lastSessionId).toBe("sess-from-drop-b");
  });

  it("queues a folder dropped before app ready (closed Mel) and opens an idle chat there once server is ready", async () => {
    const tmp = makeTempDir("mel-drop-closed-");
    const fakeHome = path.join(tmp, "home");
    const projectDropped = path.join(tmp, "dropped-project");
    const userDataDir = path.join(tmp, "userdata");
    fs.mkdirSync(fakeHome);
    fs.mkdirSync(projectDropped);

    const postBodies: Array<Record<string, unknown>> = [];
    const fetchImpl: FetchLike = async (url, init) => {
      if (init?.method === "POST" && url.endsWith("/api/sessions")) {
        const bodyStr = typeof init.body === "string" ? init.body : "{}";
        postBodies.push(JSON.parse(bodyStr) as Record<string, unknown>);
        return jsonResponse({ session_id: "sess-cold-drop" });
      }
      return jsonResponse([]);
    };

    const launcher = new FakeLauncher();
    launcher.autoReady = false;
    let selectedWs: string | null = null;
    let win: FakeWindow | null = null;

    const controller = new DesktopAppController({
      launcher: launcher.asLauncher(),
      logger: new DesktopLogger({ sink: () => {} }),
      userDataDir,
      homeDir: fakeHome,
      fetchImpl,
      notificationPollIntervalMs: 0,
      onWorkspaceSelected: (ws) => {
        selectedWs = ws;
      },
      // Folder picker must NOT even be called because a dropped folder was queued before ready!
      pickFolder: async () => {
        throw new Error("Should not prompt folder picker when folder was dropped on Dock");
      },
      requestSingleInstanceLock: () => true,
      createWindow: () => {
        win = new FakeWindow();
        return win;
      },
      openExternal: vi.fn(),
      quitApp: vi.fn(),
    });

    // Drop arrives BEFORE onAppReady() (like macOS open-file on cold launch).
    const accepted = await controller.handleDroppedPath(projectDropped);
    expect(accepted).toBe(true);

    await controller.onAppReady();
    expect(selectedWs).toBe(fs.realpathSync(projectDropped));
    expect(postBodies).toHaveLength(0);

    // Server becomes ready -> queued dropped folder opens automatically.
    launcher.emit(
      { state: "ready", baseUrl: "http://127.0.0.1:43210", pid: 8888, error: null },
      { status: "ok", active_turns: 0, models: ["qwen2.5-coder"] },
    );
    await new Promise((r) => setTimeout(r, 15));

    expect(postBodies).toHaveLength(1);
    expect(postBodies[0]?.["workspace_root"]).toBe(fs.realpathSync(projectDropped));
    expect(win!.loadedUrls.at(-1)).toBe(
      buildWebUiUrl("http://127.0.0.1:43210", launcher.getToken()!, "sess-cold-drop"),
    );
  });

  it("refuses /, home folder, regular files, and symlinks to them with a short warning message", async () => {
    const tmp = makeTempDir("mel-drop-refuse-");
    const fakeHome = path.join(tmp, "home");
    const project = path.join(tmp, "project");
    const regularFile = path.join(project, "notes.txt");
    const linkToRoot = path.join(tmp, "link-root");
    const linkToHome = path.join(tmp, "link-home");
    const linkToFile = path.join(tmp, "link-file");
    const userDataDir = path.join(tmp, "userdata");

    fs.mkdirSync(fakeHome);
    fs.mkdirSync(project);
    fs.writeFileSync(regularFile, "hello", "utf-8");
    fs.symlinkSync("/", linkToRoot);
    fs.symlinkSync(fakeHome, linkToHome);
    fs.symlinkSync(regularFile, linkToFile);

    const warnings: Array<{ title: string; detail: string }> = [];
    const fetchImpl = vi.fn<FetchLike>();
    const launcher = new FakeLauncher();

    const controller = new DesktopAppController({
      launcher: launcher.asLauncher(),
      logger: new DesktopLogger({ sink: () => {} }),
      userDataDir,
      homeDir: fakeHome,
      configuredWorkspace: project,
      fetchImpl,
      notificationPollIntervalMs: 0,
      showWarningMessage: async (title, detail) => {
        warnings.push({ title, detail });
      },
      requestSingleInstanceLock: () => true,
      createWindow: () => new FakeWindow(),
      openExternal: vi.fn(),
      quitApp: vi.fn(),
    });

    await controller.onAppReady();

    for (const badPath of ["/", fakeHome, regularFile, linkToRoot, linkToHome, linkToFile]) {
      const ok = await controller.handleDroppedPath(badPath);
      expect(ok).toBe(false);
    }

    expect(warnings).toHaveLength(6);
    for (const w of warnings) {
      expect(w.title).toBe("Cannot open folder in Mel");
      expect(w.detail.length).toBeGreaterThan(5);
    }
    // Never posted /api/sessions for any refused path.
    const postCalls = fetchImpl.mock.calls.filter(([, init]) => init?.method === "POST");
    expect(postCalls).toHaveLength(0);
  });
});

// ---------------------------------------------------------------------------
// F188–F193: PR #136 follow-up fixes
// ---------------------------------------------------------------------------

describe("F188–F193: Dock badge, in-page session switch, failed/stale polls, single final notice, locked chats, and log filtering", () => {
  it("F188: always signals Dock badge + bounce alongside OS notification and clears badge when window focuses", async () => {
    const tmp = makeTempDir("mel-f188-");
    const fakeHome = path.join(tmp, "home");
    const project = path.join(tmp, "project");
    const userDataDir = path.join(tmp, "userdata");
    fs.mkdirSync(fakeHome);
    fs.mkdirSync(project);

    const launcher = new FakeLauncher();
    const windows: FakeWindow[] = [];
    const notifications: DesktopNotificationPayload[] = [];
    let dockSignals = 0;
    let dockClears = 0;

    let sessionEvents: ServerEventRecord[] = [];
    const fetchImpl: FetchLike = async (url) => {
      if (url.endsWith("/api/sessions")) {
        return jsonResponse([
          {
            session_id: "s1",
            title: "Build task",
            status: "idle",
            turns: sessionEvents.length,
            updated_at: `t-${sessionEvents.length}`,
            workspace_root: project,
          },
        ]);
      }
      return jsonResponse(sessionEvents);
    };

    const controller = new DesktopAppController({
      launcher: launcher.asLauncher(),
      logger: new DesktopLogger({ sink: () => {} }),
      userDataDir,
      homeDir: fakeHome,
      configuredWorkspace: project,
      fetchImpl,
      notificationPollIntervalMs: 0,
      showNotification: (payload) => {
        // Simulates macOS accepting notification (Electron emits "show") while silently hiding it.
        notifications.push(payload);
      },
      signalDockAttention: () => {
        dockSignals += 1;
      },
      clearDockBadge: () => {
        dockClears += 1;
      },
      requestSingleInstanceLock: () => true,
      createWindow: () => {
        const w = new FakeWindow();
        windows.push(w);
        return w;
      },
      openExternal: vi.fn(),
      quitApp: vi.fn(),
    });

    await controller.onAppReady();
    await controller.pollNotificationsOnce();
    windows[0]!.blur();
    const clearsBefore = dockClears;

    sessionEvents = [
      { seq: 1, event_type: "TurnStarted" },
      { seq: 2, event_type: "AssistantReply", awaiting_input: false },
    ];
    await controller.pollNotificationsOnce();

    expect(notifications).toHaveLength(1);
    expect(dockSignals).toBe(1);

    // Bringing the window to front clears the Dock badge.
    windows[0]!.focus();
    expect(dockClears).toBeGreaterThan(clearsBefore);
  });

  it("F189: switches chat in-page without reloading when Web UI is loaded, and reloads only if closed or showing an error", async () => {
    const tmp = makeTempDir("mel-f189-");
    const fakeHome = path.join(tmp, "home");
    const projectA = path.join(tmp, "proj-a");
    const projectB = path.join(tmp, "proj-b");
    const userDataDir = path.join(tmp, "userdata");
    fs.mkdirSync(fakeHome);
    fs.mkdirSync(projectA);
    fs.mkdirSync(projectB);

    const launcher = new FakeLauncher();
    const windows: FakeWindow[] = [];
    const fetchImpl: FetchLike = async (url, init) => {
      if (init?.method === "POST" && url.endsWith("/api/sessions")) {
        return jsonResponse({ session_id: "sess-drop-b" });
      }
      return jsonResponse([]);
    };

    const controller = new DesktopAppController({
      launcher: launcher.asLauncher(),
      logger: new DesktopLogger({ sink: () => {} }),
      userDataDir,
      homeDir: fakeHome,
      configuredWorkspace: projectA,
      fetchImpl,
      notificationPollIntervalMs: 0,
      requestSingleInstanceLock: () => true,
      createWindow: () => {
        const w = new FakeWindow();
        w.allowInPageSwitch = true;
        windows.push(w);
        return w;
      },
      openExternal: vi.fn(),
      quitApp: vi.fn(),
    });

    await controller.onAppReady();
    const win = windows[0]!;
    const loadSpy = vi.spyOn(win, "loadURL");

    // 1. Folder drop while Web UI is already loaded -> switches in-page, NO full reload!
    await controller.handleDroppedPath(projectB);
    expect(win.switchedSessionsInPage).toEqual(["sess-drop-b"]);
    expect(loadSpy).not.toHaveBeenCalled();

    // 2. Notification click for another chat while Web UI is loaded -> switches in-page, NO full reload!
    await controller.openSessionInWindow("sess-other");
    expect(win.switchedSessionsInPage).toEqual(["sess-drop-b", "sess-other"]);
    expect(loadSpy).not.toHaveBeenCalled();

    // 3. Window showing an error screen -> reloads to Web UI!
    launcher.emit({ state: "error", error: "Temporary failure" });
    launcher.emit({ state: "ready", baseUrl: "http://127.0.0.1:43210", pid: 9999, error: null });
    // Put window onto a starting/error data URL explicitly to test the error-screen reload fallback.
    win.loadedUrls.push("data:text/html;charset=utf-8,error");
    loadSpy.mockClear();
    await controller.openSessionInWindow("sess-after-err");
    expect(loadSpy).toHaveBeenCalledTimes(1);
    expect(loadSpy.mock.calls[0]?.[0]).toContain("?session=sess-after-err");

    // 4. Window closed -> reopens and loads URL directly!
    win.close();
    await controller.openSessionInWindow("sess-reopen");
    expect(windows).toHaveLength(2);
    expect(windows[1]!.loadedUrls).toEqual([
      buildWebUiUrl("http://127.0.0.1:43210", launcher.getToken()!, "sess-reopen"),
    ]);
  });

  it("F190: retries failed baseline & turn-end reads cleanly without announcing old replies or losing Finished, and ignores reads across resetBaseline", async () => {
    const notified: DesktopNotificationPayload[] = [];

    // --- Part A: failed baseline read does not save seq=0; next read baselines silently, then new reply notifies once ---
    let failEvents = true;
    const oldEvents: ServerEventRecord[] = [
      { seq: 1, event_type: "TurnStarted" },
      { seq: 2, event_type: "AssistantReply", awaiting_input: false },
      { seq: 3, event_type: "TurnStarted" },
      { seq: 4, event_type: "AssistantReply", awaiting_input: false },
      { seq: 5, event_type: "TurnStarted" },
      { seq: 6, event_type: "AssistantReply", awaiting_input: false },
    ];
    let turns = 3;
    let status = "idle";
    let updatedAt = "t0";

    const fetchImpl: FetchLike = async (url) => {
      if (url.endsWith("/api/sessions")) {
        return jsonResponse([
          { session_id: "s1", title: "History chat", status, turns, updated_at: updatedAt },
        ]);
      }
      if (failEvents) {
        return new Response("server busy", { status: 503 });
      }
      return jsonResponse([...oldEvents]);
    };

    const watcher = new DesktopNotificationWatcher({
      fetchImpl,
      logger: new DesktopLogger({ sink: () => {} }),
      isEnabled: () => true,
      isWindowFocused: () => false,
      onNotify: (p) => notified.push(p),
      pollIntervalMs: 0,
    });

    watcher.start("http://127.0.0.1:41234", "tok");
    await watcher.pollOnce(); // baseline fails for s1 -> pending silent baseline (NOT 0!)
    expect(notified).toHaveLength(0);

    // Next poll succeeds -> takes silent baseline at seq 6, emits 0 notifications (NOT 3 old ones!)
    failEvents = false;
    await watcher.pollOnce();
    expect(notified).toHaveLength(0);

    // --- Part B: task finishes, events read fails once -> state unchanged, retries next poll and sends Finished ---
    turns = 4;
    status = "idle";
    updatedAt = "t1";
    oldEvents.push(
      { seq: 7, event_type: "TurnStarted" },
      { seq: 8, event_type: "AssistantReply", awaiting_input: false },
    );
    failEvents = true;
    await watcher.pollOnce(); // fails -> must NOT mark updatedAt=t1 as seen!
    expect(notified).toHaveLength(0);

    failEvents = false;
    await watcher.pollOnce(); // retries -> sees seq 8 and emits exactly 1 Finished!
    expect(notified).toHaveLength(1);
    expect(notified[0]?.kind).toBe("finished");

    // --- Part C: a read that began before resetBaseline is ignored and sends nothing old ---
    let releaseDeferred!: () => void;
    const deferred = new Promise<void>((resolve) => {
      releaseDeferred = resolve;
    });
    const resetNotified: DesktopNotificationPayload[] = [];
    let delayEvents = true;
    const resetFetch: FetchLike = async (url) => {
      if (url.endsWith("/api/sessions")) {
        return jsonResponse([
          { session_id: "s2", title: "Reset chat", status: "running", turns: 1, updated_at: "t1" },
        ]);
      }
      if (delayEvents) {
        await deferred;
      }
      return jsonResponse([
        { seq: 1, event_type: "TurnStarted" },
        { seq: 2, event_type: "AssistantReply", awaiting_input: false },
      ]);
    };

    const resetWatcher = new DesktopNotificationWatcher({
      fetchImpl: resetFetch,
      logger: new DesktopLogger({ sink: () => {} }),
      isEnabled: () => true,
      isWindowFocused: () => false,
      onNotify: (p) => resetNotified.push(p),
      pollIntervalMs: 0,
    });
    resetWatcher.start("http://127.0.0.1:41234", "tok1");
    // Baseline first (quick)
    delayEvents = false;
    await resetWatcher.pollOnce();
    expect(resetNotified).toHaveLength(0);

    // Start a delayed poll, then call resetBaseline() while it is mid-flight!
    delayEvents = true;
    const inFlight = resetWatcher.pollOnce();
    await new Promise((r) => setTimeout(r, 10));
    resetWatcher.resetBaseline();
    releaseDeferred();
    await inFlight;

    // Fresh poll after reset takes a silent baseline -> nothing old announced!
    delayEvents = false;
    await resetWatcher.pollOnce();
    expect(resetNotified).toHaveLength(0);
  });

  it("F191: emits at most one final notification per turn, with RunError winning over AssistantReply", () => {
    const events: ServerEventRecord[] = [
      { seq: 1, event_type: "TurnStarted" },
      { seq: 2, event_type: "AssistantReply", awaiting_input: false },
      { seq: 3, event_type: "RunError" },
    ];
    const { notifications } = extractNotifiableEvents("s1", "Repeat stop chat", events, 0);
    expect(notifications).toHaveLength(1);
    expect(notifications[0]?.kind).toBe("error");
    expect(notifications[0]?.body).toBe("Task failed");

    // Two replies in the same turn also collapse to a single Finished notification.
    const twoReplies: ServerEventRecord[] = [
      { seq: 1, event_type: "TurnStarted" },
      { seq: 2, event_type: "AssistantReply", awaiting_input: false },
      { seq: 3, event_type: "AssistantReply", awaiting_input: false },
    ];
    const res2 = extractNotifiableEvents("s1", "Multi reply", twoReplies, 0);
    expect(res2.notifications).toHaveLength(1);
    expect(res2.notifications[0]?.kind).toBe("finished");
  });

  it("F192: skips chats held by another server (locked_by_other) and takes a silent baseline when released", async () => {
    const notified: DesktopNotificationPayload[] = [];
    let lockedByOther = false;
    let status = "idle";
    let turns = 0;
    let updatedAt = "t0";
    let events: ServerEventRecord[] = [];

    const fetchImpl: FetchLike = async (url) => {
      if (url.endsWith("/api/sessions")) {
        return jsonResponse([
          {
            session_id: "shared-chat",
            title: "Shared chat",
            status,
            turns,
            updated_at: updatedAt,
            locked_by_other: lockedByOther,
          },
        ]);
      }
      return jsonResponse([...events]);
    };

    const watcher = new DesktopNotificationWatcher({
      fetchImpl,
      logger: new DesktopLogger({ sink: () => {} }),
      isEnabled: () => true,
      isWindowFocused: () => false,
      onNotify: (p) => notified.push(p),
      pollIntervalMs: 0,
    });

    watcher.start("http://127.0.0.1:41234", "tok");
    await watcher.pollOnce(); // baseline
    expect(notified).toHaveLength(0);

    // VS Code acquires lock, asks for approval, and finishes a turn -> Mel.app must announce NOTHING.
    lockedByOther = true;
    status = "awaiting_approval";
    turns = 1;
    updatedAt = "t1";
    events = [
      { seq: 1, event_type: "TurnStarted" },
      { seq: 2, event_type: "ApprovalRequired", call_id: "vscode-c1" },
    ];
    await watcher.pollOnce();
    expect(notified).toHaveLength(0);

    status = "idle";
    updatedAt = "t2";
    events.push(
      { seq: 3, event_type: "ApprovalResolved", call_id: "vscode-c1" },
      { seq: 4, event_type: "AssistantReply", awaiting_input: false },
    );
    await watcher.pollOnce();
    expect(notified).toHaveLength(0);

    // VS Code releases lock -> Mel.app takes a silent new position (seq=4), still 0 notifications.
    lockedByOther = false;
    await watcher.pollOnce();
    expect(notified).toHaveLength(0);

    // Now Mel.app runs a turn in the same chat -> notifies normally!
    turns = 2;
    updatedAt = "t3";
    events.push(
      { seq: 5, event_type: "TurnStarted" },
      { seq: 6, event_type: "AssistantReply", awaiting_input: false },
    );
    await watcher.pollOnce();
    expect(notified).toHaveLength(1);
    expect(notified[0]?.kind).toBe("finished");
  });

  it("F193: skips routine successful GET request lines in DesktopLogger while keeping errors, warnings, and Mel messages", () => {
    const tmp = makeTempDir("mel-f193-");
    const logDir = path.join(tmp, "Logs", "Mel");
    const sinkLines: string[] = [];
    const logger = new DesktopLogger({ logDir, sink: (l) => sinkLines.push(l) });

    expect(
      isRoutineSuccessfulGetLog('[mel] INFO:     127.0.0.1:64745 - "GET /api/health HTTP/1.1" 200 OK'),
    ).toBe(true);
    expect(
      isRoutineSuccessfulGetLog('[mel] INFO:     127.0.0.1:64749 - "GET /api/sessions HTTP/1.1" 304 Not Modified'),
    ).toBe(true);
    expect(
      isRoutineSuccessfulGetLog('[mel] INFO:     127.0.0.1:64745 - "GET /api/sessions/x/events HTTP/1.1" 500 Internal Server Error'),
    ).toBe(false);
    expect(
      isRoutineSuccessfulGetLog('[mel] INFO:     127.0.0.1:64745 - "POST /api/sessions HTTP/1.1" 200 OK'),
    ).toBe(false);

    // Simulate idle app polling -> adds zero lines to mel.log!
    logger.info('[mel] INFO:     127.0.0.1:64745 - "GET /api/health HTTP/1.1" 200 OK');
    logger.info('[mel] INFO:     127.0.0.1:64749 - "GET /api/sessions HTTP/1.1" 200 OK');
    expect(sinkLines).toHaveLength(0);
    expect(fs.existsSync(logDir)).toBe(false);

    // Failed GET, POST, warnings, errors, and Mel startup messages ARE logged!
    logger.info('[mel] INFO:     Started server process [12345]');
    logger.info('[mel] WARNING:  Slow tool response');
    logger.info('[mel] INFO:     127.0.0.1:64745 - "GET /api/sessions/missing/events HTTP/1.1" 404 Not Found');
    logger.info('[mel] INFO:     127.0.0.1:64745 - "POST /api/sessions HTTP/1.1" 200 OK');
    logger.error('[mel] ERROR:    Unexpected failure');

    expect(sinkLines).toHaveLength(5);
    const disk = fs.readFileSync(path.join(logDir, "mel.log"), "utf-8");
    expect(disk).toContain("Started server process [12345]");
    expect(disk).toContain("WARNING:  Slow tool response");
    expect(disk).toContain("404 Not Found");
    expect(disk).toContain("POST /api/sessions");
    expect(disk).toContain("Unexpected failure");
    expect(disk).not.toContain('GET /api/health');
  });
});
