import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import { describe, expect, it } from "vitest";

import { MelServerManager } from "../src/serverManager";
import { resolveWorkspaceRealPath } from "../src/workspace";

function findRepoMelBinary(): string | null {
  const fromEnv = process.env["MEL_TEST_BIN"]?.trim();
  if (fromEnv && fs.existsSync(fromEnv)) return fromEnv;
  const localVenv = path.resolve(__dirname, "../../../.venv/bin/mel");
  if (fs.existsSync(localVenv)) return localVenv;
  return null;
}

describe("real mel --serve startup integration", () => {
  const melBin = findRepoMelBinary();

  it.skipIf(!melBin)(
    "starts the real mel server with MelServerManager, verifies health, creates/lists a session, and stops cleanly",
    async () => {
      const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), "mel-vscode-real-"));
      const workspace = path.join(tmpRoot, "repo");
      const fakeHome = path.join(tmpRoot, "home");
      fs.mkdirSync(workspace);
      fs.mkdirSync(fakeHome);
      const realWorkspace = resolveWorkspaceRealPath(workspace);

      const prevHome = process.env["HOME"];
      const prevOpenAI = process.env["OPENAI_API_KEY"];
      const prevAnthropic = process.env["ANTHROPIC_API_KEY"];
      process.env["HOME"] = fakeHome;
      process.env["OPENAI_API_KEY"] = "sk-vscode-real-test";
      delete process.env["ANTHROPIC_API_KEY"];

      const logs: string[] = [];
      const mgr = new MelServerManager({
        getConfig: async () => ({
          executablePath: melBin!,
          attachUrl: "",
          attachToken: "",
          extraArgs: ["--no-mcp", "--no-trace"],
          allowApiAutoApprove: false,
          workspaceRoot: realWorkspace,
        }),
        logger: {
          info: (m) => logs.push(m),
          error: (m) => logs.push(`ERR:${m}`),
        },
        readyTimeoutMs: 30_000,
        healthPollMs: 0,
      });

      try {
        const client = await mgr.start();
        const state = mgr.getState();
        expect(state.state).toBe("ready");
        expect(state.apiVersion).toBe(1);
        expect(state.baseUrl).toMatch(/^http:\/\/127\.0\.0\.1:\d+$/);

        const health = await client.getHealth();
        expect(health.status).toBe("ok");
        expect(health.session_locks).toBe(true);

        const created = await client.createSession({ workspace_root: realWorkspace });
        expect(created.session_id).toBeTruthy();

        const listed = await client.listSessions(realWorkspace);
        expect(listed.map((s) => s.session_id)).toContain(created.session_id);

        const released = await client.releaseSession(created.session_id);
        expect(released.released).toBe(created.session_id);
      } finally {
        await mgr.stop();
        if (prevHome === undefined) delete process.env["HOME"];
        else process.env["HOME"] = prevHome;
        if (prevOpenAI === undefined) delete process.env["OPENAI_API_KEY"];
        else process.env["OPENAI_API_KEY"] = prevOpenAI;
        if (prevAnthropic !== undefined) process.env["ANTHROPIC_API_KEY"] = prevAnthropic;
        fs.rmSync(tmpRoot, { recursive: true, force: true });
      }
    },
    45_000,
  );
});
