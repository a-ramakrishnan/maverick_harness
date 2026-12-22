import { EventEmitter } from "node:events";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import { PassThrough } from "node:stream";
import type * as childProcess from "node:child_process";
import { describe, expect, it } from "vitest";

import {
  computeBackoffMs,
  MelServerManager,
  NonRetryableServerError,
  parseReadyLine,
  SpawnFn,
} from "../src/serverManager";

class FakeChildProcess extends EventEmitter {
  stdout = new PassThrough();
  stderr = new PassThrough();
  exitCode: number | null = null;
  killed = false;
  pid = 42424;

  kill(signal?: NodeJS.Signals): boolean {
    this.killed = true;
    this.exitCode = 0;
    queueMicrotask(() => this.emit("exit", 0, signal ?? "SIGTERM"));
    return true;
  }
}

function makeHealthyFetch(apiVersion = 1) {
  const seenTokens: string[] = [];
  const fetchImpl = async (_url: string, init?: RequestInit): Promise<Response> => {
    const auth = (init?.headers as Record<string, string> | undefined)?.["Authorization"] ?? "";
    seenTokens.push(auth);
    return new Response(
      JSON.stringify({
        status: "ok",
        version: "0.10.1",
        api_version: apiVersion,
        session_locks: true,
        agents: ["build", "plan"],
        providers: ["anthropic"],
        default_model: "anthropic:claude-haiku-5-5",
        models: ["anthropic:claude-haiku-5-5"],
        allow_api_auto_approve: false,
      }),
      { status: 200, headers: { "Content-Type": "application/json" } },
    );
  };
  return { fetchImpl, seenTokens };
}

describe("MelServerManager", () => {
  it("parses valid ready JSON and ignores non-ready stdout lines", () => {
    expect(parseReadyLine("some log text")).toBeNull();
    expect(parseReadyLine('{"event":"other"}')).toBeNull();
    expect(parseReadyLine('{"event":"ready","host":"127.0.0.1","port":0}')).toBeNull();
    expect(
      parseReadyLine(
        '{"event":"ready","host":"127.0.0.1","port":51234,"pid":99,"version":"0.10.1","api_version":1}',
      ),
    ).toEqual({
      event: "ready",
      host: "127.0.0.1",
      port: 51234,
      pid: 99,
      version: "0.10.1",
      api_version: 1,
    });
  });

  it("computes exponential backoff capped at 30s", () => {
    expect(computeBackoffMs(0)).toBe(1_000);
    expect(computeBackoffMs(1)).toBe(2_000);
    expect(computeBackoffMs(2)).toBe(4_000);
    expect(computeBackoffMs(3)).toBe(8_000);
    expect(computeBackoffMs(4)).toBe(16_000);
    expect(computeBackoffMs(5)).toBe(30_000);
    expect(computeBackoffMs(10)).toBe(30_000);
  });

  it("starts managed server with token in env only, verifies health, and never logs the token", async () => {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "mel-bin-test-"));
    const fakeBin = path.join(tmpDir, "mel");
    fs.writeFileSync(fakeBin, "#!/bin/sh\n", { mode: 0o755 });

    const logs: string[] = [];
    const spawnCalls: Array<{ cmd: string; args: string[]; env: NodeJS.ProcessEnv | undefined }> = [];
    const fakeProc = new FakeChildProcess();
    const { fetchImpl, seenTokens } = makeHealthyFetch(1);

    const spawnFn = ((cmd: string, args: readonly string[], opts?: childProcess.SpawnOptions) => {
      spawnCalls.push({ cmd, args: [...args], env: opts?.env });
      queueMicrotask(() => {
        fakeProc.stdout.write(
          JSON.stringify({
            event: "ready",
            host: "127.0.0.1",
            port: 54321,
            pid: 42424,
            version: "0.10.1",
            api_version: 1,
          }) + "\n",
        );
      });
      return fakeProc as unknown as childProcess.ChildProcess;
    }) as unknown as SpawnFn;

    const mgr = new MelServerManager({
      getConfig: async () => ({
        executablePath: fakeBin,
        attachUrl: "",
        attachToken: "",
        extraArgs: [],
        allowApiAutoApprove: false,
        workspaceRoot: tmpDir,
      }),
      logger: {
        info: (m) => logs.push(m),
        error: (m) => logs.push(`ERR:${m}`),
      },
      spawnFn,
      fetchImpl,
      healthPollMs: 0,
    });

    try {
      await mgr.start();
      const state = mgr.getState();
      expect(state.state).toBe("ready");
      expect(state.baseUrl).toBe("http://127.0.0.1:54321");
      expect(state.version).toBe("0.10.1");
      expect(state.apiVersion).toBe(1);

      expect(spawnCalls).toHaveLength(1);
      const call = spawnCalls[0]!;
      expect(call.args).toContain("--serve");
      expect(call.args).toContain("--port");
      expect(call.args).toContain("0");
      expect(call.args).toContain("--ready-json");
      expect(call.args).toContain("--session-locks");
      expect(call.args).toContain("--parent-pid");
      // Regression check: mel has no --workspace flag; cwd sets the workspace folder.
      expect(call.args).not.toContain("--workspace");

      const envToken = call.env?.["MAVERICK_API_TOKEN"] ?? "";
      expect(envToken.length).toBeGreaterThanOrEqual(32);
      // Token must NEVER appear in argv or output logs
      expect(call.args.join(" ")).not.toContain(envToken);
      expect(logs.join("\n")).not.toContain(envToken);
      expect(seenTokens[0]).toBe(`Bearer ${envToken}`);
    } finally {
      await mgr.stop();
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  it("rejects incompatible api_version on ready line", async () => {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "mel-bin-ver-"));
    const fakeBin = path.join(tmpDir, "mel");
    fs.writeFileSync(fakeBin, "#!/bin/sh\n", { mode: 0o755 });

    const fakeProc = new FakeChildProcess();
    const { fetchImpl } = makeHealthyFetch(99);
    const spawnFn = (() => {
      queueMicrotask(() => {
        fakeProc.stdout.write(
          JSON.stringify({
            event: "ready",
            host: "127.0.0.1",
            port: 54322,
            pid: 42425,
            version: "9.0.0",
            api_version: 99,
          }) + "\n",
        );
      });
      return fakeProc as unknown as childProcess.ChildProcess;
    }) as unknown as SpawnFn;

    const mgr = new MelServerManager({
      getConfig: async () => ({
        executablePath: fakeBin,
        attachUrl: "",
        attachToken: "",
        extraArgs: [],
        allowApiAutoApprove: false,
        workspaceRoot: tmpDir,
      }),
      logger: { info: () => {}, error: () => {} },
      spawnFn,
      fetchImpl,
      healthPollMs: 0,
    });

    try {
      await expect(mgr.start()).rejects.toThrow(/Incompatible Mel server api_version 99/i);
      expect(mgr.getState().state).toBe("error");
      expect(fakeProc.killed).toBe(true);
    } finally {
      await mgr.stop();
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  it("supports attach mode on localhost and blocks remote URLs", async () => {
    const { fetchImpl, seenTokens } = makeHealthyFetch(1);
    const mgr = new MelServerManager({
      getConfig: async () => ({
        executablePath: "",
        attachUrl: "http://127.0.0.1:8420",
        attachToken: "attached-token-xyz",
        extraArgs: [],
        allowApiAutoApprove: false,
        workspaceRoot: null,
      }),
      logger: { info: () => {}, error: () => {} },
      fetchImpl,
      healthPollMs: 0,
    });

    await mgr.start();
    expect(mgr.getState().state).toBe("ready");
    expect(mgr.getState().attachMode).toBe(true);
    expect(seenTokens[0]).toBe("Bearer attached-token-xyz");
    await mgr.stop();

    const badMgr = new MelServerManager({
      getConfig: async () => ({
        executablePath: "",
        attachUrl: "http://remote.example.com:8420",
        attachToken: "tok",
        extraArgs: [],
        allowApiAutoApprove: false,
        workspaceRoot: null,
      }),
      logger: { info: () => {}, error: () => {} },
      fetchImpl,
      healthPollMs: 0,
    });
    await expect(badMgr.start()).rejects.toThrow(/non-localhost/i);
    expect(badMgr.getState().state).toBe("error");
  });

  it("kills the server and transitions to error if the initial health check fails", async () => {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "mel-init-fail-"));
    const fakeBin = path.join(tmpDir, "mel");
    fs.writeFileSync(fakeBin, "#!/bin/sh\n", { mode: 0o755 });

    const fakeProc = new FakeChildProcess();
    const spawnFn = (() => {
      queueMicrotask(() => {
        fakeProc.stdout.write(
          JSON.stringify({
            event: "ready",
            host: "127.0.0.1",
            port: 54323,
            pid: 42426,
            version: "0.10.1",
            api_version: 1,
          }) + "\n",
        );
      });
      return fakeProc as unknown as childProcess.ChildProcess;
    }) as unknown as SpawnFn;

    const mgr = new MelServerManager({
      getConfig: async () => ({
        executablePath: fakeBin,
        attachUrl: "",
        attachToken: "",
        extraArgs: [],
        allowApiAutoApprove: false,
        workspaceRoot: tmpDir,
      }),
      logger: { info: () => {}, error: () => {} },
      spawnFn,
      fetchImpl: async () => {
        throw new Error("connection reset");
      },
      healthPollMs: 0,
    });

    try {
      await expect(mgr.start()).rejects.toThrow(/connection reset/i);
      expect(fakeProc.killed).toBe(true);
      expect(mgr.getState().state).toBe("error");
      expect(mgr.getState().pid).toBeNull();
    } finally {
      await mgr.stop();
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  it("requires 3 consecutive health failures before restarting and never restarts during an active turn", async () => {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "mel-health-3x-"));
    const fakeBin = path.join(tmpDir, "mel");
    fs.writeFileSync(fakeBin, "#!/bin/sh\n", { mode: 0o755 });

    const fakeProc = new FakeChildProcess();
    const spawnFn = (() => {
      queueMicrotask(() => {
        fakeProc.stdout.write(
          JSON.stringify({
            event: "ready",
            host: "127.0.0.1",
            port: 54324,
            pid: 42427,
            version: "0.10.1",
            api_version: 1,
          }) + "\n",
        );
      });
      return fakeProc as unknown as childProcess.ChildProcess;
    }) as unknown as SpawnFn;

    let failHealth = false;
    let turnActive = false;
    const { fetchImpl: okFetch } = makeHealthyFetch(1);
    const fetchImpl = async (url: string, init?: RequestInit) => {
      if (failHealth) throw new Error("slow health timeout");
      return okFetch(url, init);
    };

    const mgr = new MelServerManager({
      getConfig: async () => ({
        executablePath: fakeBin,
        attachUrl: "",
        attachToken: "",
        extraArgs: [],
        allowApiAutoApprove: false,
        workspaceRoot: tmpDir,
      }),
      logger: { info: () => {}, error: () => {} },
      spawnFn,
      fetchImpl,
      healthPollMs: 0,
      healthFailureThreshold: 3,
      isTurnActive: () => turnActive,
    });

    try {
      await mgr.start();
      expect(mgr.getState().state).toBe("ready");

      // While a turn is running, failed checks never kill or restart the server.
      failHealth = true;
      turnActive = true;
      await mgr.checkHealthOnce();
      await mgr.checkHealthOnce();
      await mgr.checkHealthOnce();
      await mgr.checkHealthOnce();
      expect(mgr.getState().state).toBe("ready");
      expect(fakeProc.killed).toBe(false);

      // Once idle, 1 or 2 failures do NOT kill the server; a success resets the count.
      turnActive = false;
      await mgr.checkHealthOnce();
      await mgr.checkHealthOnce();
      expect(mgr.getState().state).toBe("ready");
      expect(fakeProc.killed).toBe(false);

      failHealth = false;
      await mgr.checkHealthOnce();
      expect(mgr.getState().state).toBe("ready");

      // 3 consecutive failures while idle trigger a restart.
      failHealth = true;
      await mgr.checkHealthOnce();
      await mgr.checkHealthOnce();
      expect(mgr.getState().state).toBe("ready");
      await mgr.checkHealthOnce();
      expect(mgr.getState().state).toBe("restarting");
      expect(fakeProc.killed).toBe(true);
    } finally {
      await mgr.stop();
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  it("reports a clear non-retryable Update Mel error when installed mel lacks --ready-json (F81) and supports restart while starting (F82)", async () => {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "mel-old-f81-"));
    const fakeBin = path.join(tmpDir, "mel");
    fs.writeFileSync(fakeBin, "#!/bin/sh\n", { mode: 0o755 });

    const oldProc = new FakeChildProcess();
    const spawnOld = (() => {
      queueMicrotask(() => {
        // Exact wording emitted by Click in v0.10.1 (no colon, single-quoted option)
        oldProc.stderr.write("Error: No such option '--ready-json'\n");
        oldProc.exitCode = 2;
        oldProc.emit("exit", 2, null);
      });
      return oldProc as unknown as childProcess.ChildProcess;
    }) as unknown as SpawnFn;

    const oldMgr = new MelServerManager({
      getConfig: async () => ({
        executablePath: fakeBin,
        attachUrl: "",
        attachToken: "",
        extraArgs: [],
        allowApiAutoApprove: false,
        workspaceRoot: tmpDir,
      }),
      logger: { info: () => {}, error: () => {} },
      spawnFn: spawnOld,
      healthPollMs: 0,
    });
    await expect(oldMgr.start()).rejects.toSatisfy(
      (err: unknown) => err instanceof NonRetryableServerError && /Update Mel/i.test(err.message),
    );

    // F81: "Another Mel server is already using ..." is also non-retryable.
    const lockedProc = new FakeChildProcess();
    const spawnLocked = (() => {
      queueMicrotask(() => {
        lockedProc.stderr.write(
          "Error: Another Mel server is already using /tmp/sessions.db. Stop it, or start this one with a different HOME.\n",
        );
        lockedProc.exitCode = 1;
        lockedProc.emit("exit", 1, null);
      });
      return lockedProc as unknown as childProcess.ChildProcess;
    }) as unknown as SpawnFn;

    const lockedMgr = new MelServerManager({
      getConfig: async () => ({
        executablePath: fakeBin,
        attachUrl: "",
        attachToken: "",
        extraArgs: [],
        allowApiAutoApprove: false,
        workspaceRoot: tmpDir,
      }),
      logger: { info: () => {}, error: () => {} },
      spawnFn: spawnLocked,
      healthPollMs: 0,
    });
    await expect(lockedMgr.start()).rejects.toSatisfy(
      (err: unknown) =>
        err instanceof NonRetryableServerError && /Another Mel server is already using/i.test(err.message),
    );

    // F82: restart() while first start() is still waiting cancels cleanly and succeeds on second spawn.
    let spawnCount = 0;
    const hungProc = new FakeChildProcess();
    const goodProc = new FakeChildProcess();
    const { fetchImpl } = makeHealthyFetch(1);
    const spawnF82 = (() => {
      spawnCount += 1;
      if (spawnCount === 1) {
        return hungProc as unknown as childProcess.ChildProcess;
      }
      queueMicrotask(() => {
        goodProc.stdout.write(
          JSON.stringify({
            event: "ready",
            host: "127.0.0.1",
            port: 54325,
            pid: 42428,
            version: "0.10.1",
            api_version: 1,
          }) + "\n",
        );
      });
      return goodProc as unknown as childProcess.ChildProcess;
    }) as unknown as SpawnFn;

    const restartMgr = new MelServerManager({
      getConfig: async () => ({
        executablePath: fakeBin,
        attachUrl: "",
        attachToken: "",
        extraArgs: [],
        allowApiAutoApprove: false,
        workspaceRoot: tmpDir,
      }),
      logger: { info: () => {}, error: () => {} },
      spawnFn: spawnF82,
      fetchImpl,
      healthPollMs: 0,
    });

    try {
      const firstStart = restartMgr.start();
      await new Promise((r) => setTimeout(r, 10));
      await restartMgr.restart();
      await firstStart.catch(() => {});
      expect(hungProc.killed).toBe(true);
      expect(restartMgr.getState().state).toBe("ready");
      expect(spawnCount).toBe(2);
    } finally {
      await restartMgr.stop();
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  it("marks all mel.* configuration settings as machine-scoped so repos cannot override them", () => {
    const pkgPath = path.resolve(__dirname, "../package.json");
    const pkg = JSON.parse(fs.readFileSync(pkgPath, "utf-8")) as {
      contributes: { configuration: { properties: Record<string, { scope?: string }> } };
    };
    const props = pkg.contributes.configuration.properties;
    const keys = Object.keys(props);
    expect(keys.length).toBeGreaterThanOrEqual(5);
    for (const key of keys) {
      expect(props[key]!.scope, `${key} must have scope: "machine"`).toBe("machine");
    }
  });
});
