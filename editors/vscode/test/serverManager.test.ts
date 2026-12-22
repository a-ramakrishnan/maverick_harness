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
});
