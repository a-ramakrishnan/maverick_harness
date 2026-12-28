import * as childProcess from "node:child_process";
import * as fs from "node:fs";
import * as net from "node:net";
import * as os from "node:os";
import * as path from "node:path";
import { describe, expect, it } from "vitest";

function findRepoMelBinary(): string | null {
  const fromEnv = process.env["MEL_TEST_BIN"]?.trim();
  if (fromEnv && fs.existsSync(fromEnv)) return fromEnv;
  const localVenv = path.resolve(__dirname, "../../.venv/bin/mel");
  if (fs.existsSync(localVenv)) return localVenv;
  return null;
}

/**
 * Return ONLY the unpackaged Electron binary (never `out/Mel.app`), because
 * packaged builds ignore `MEL_DESKTOP_SMOKE_TEST_SCRIPT` (F160).
 */
function findUnpackagedElectronBinary(): string | null {
  if (process.platform !== "darwin") return null;
  const candidate = path.resolve(
    __dirname,
    "../node_modules/electron/dist/Electron.app/Contents/MacOS/Electron",
  );
  return fs.existsSync(candidate) ? candidate : null;
}

function findPackagedMelAppBinary(): string | null {
  if (process.platform !== "darwin") return null;
  const candidate = path.resolve(__dirname, "../out/Mel.app/Contents/MacOS/Mel");
  return fs.existsSync(candidate) ? candidate : null;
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

interface ElectronRunResult {
  port: number;
  melPid: number;
  nodeIntegrationOff: boolean;
  blockedRequests: string[];
  clipboardWriteOk?: boolean;
  clipboardReadDenied?: boolean;
  themeBeforeQuit?: string | null;
  darkClassOnLoad?: boolean;
  themeOnLoad?: string | null;
  reopenKeptSamePid?: boolean;
  sawOllamaScreen?: boolean;
  sawOpenAnywayButton?: boolean;
  providerKeysOpened?: boolean;
  stayedOnWebUiAfterReopen?: boolean;
}

function runElectronPhase(options: {
  electronBin: string;
  desktopDir: string;
  melBin: string;
  fakeHome: string;
  userDataDir: string;
  workspace: string;
  smokeScriptPath: string;
  resultPath: string;
  phase:
    | "first"
    | "second_same_port"
    | "third_busy_port"
    | "fourth_back_on_port_a_light"
    | "ollama_open_anyway";
  noKeysAndOllamaOff?: boolean;
}): Promise<{ code: number | null; stdout: string; stderr: string; result: ElectronRunResult }> {
  return new Promise((resolve, reject) => {
    const isPackagedMel = options.electronBin.endsWith("/Mel");
    const args = isPackagedMel ? [] : [options.desktopDir];
    const childEnv: NodeJS.ProcessEnv = {
      ...process.env,
      HOME: options.fakeHome,
      MEL_EXECUTABLE: options.melBin,
      MEL_WORKSPACE: options.workspace,
      MEL_DESKTOP_USER_DATA: options.userDataDir,
      MEL_DESKTOP_SMOKE_TEST_SCRIPT: options.smokeScriptPath,
      MEL_E2E_PHASE: options.phase,
      MEL_E2E_RESULT_PATH: options.resultPath,
    };
    if (options.noKeysAndOllamaOff) {
      delete childEnv["OPENAI_API_KEY"];
      delete childEnv["ANTHROPIC_API_KEY"];
      delete childEnv["OPENROUTER_API_KEY"];
      childEnv["OLLAMA_BASE_URL"] = "http://127.0.0.1:1/v1";
      childEnv["LMSTUDIO_BASE_URL"] = "http://127.0.0.1:1/v1";
    } else {
      childEnv["OPENAI_API_KEY"] = "sk-electron-e2e-test";
    }
    const proc = childProcess.spawn(options.electronBin, args, {
      cwd: options.desktopDir,
      env: childEnv,
      stdio: ["ignore", "pipe", "pipe"],
    });

    let stdout = "";
    let stderr = "";
    proc.stdout.on("data", (d: Buffer) => {
      stdout += d.toString("utf-8");
    });
    proc.stderr.on("data", (d: Buffer) => {
      stderr += d.toString("utf-8");
    });

    const timer = setTimeout(() => {
      try {
        proc.kill("SIGKILL");
      } catch {}
      reject(new Error(`Electron E2E phase "${options.phase}" timed out.\nSTDOUT:\n${stdout}\nSTDERR:\n${stderr}`));
    }, 45_000);

    proc.once("exit", (code) => {
      clearTimeout(timer);
      if (code !== 0 || !fs.existsSync(options.resultPath)) {
        reject(
          new Error(
            `Electron E2E phase "${options.phase}" failed (code=${code}).\nSTDOUT:\n${stdout}\nSTDERR:\n${stderr}`,
          ),
        );
        return;
      }
      const result = JSON.parse(fs.readFileSync(options.resultPath, "utf-8")) as ElectronRunResult;
      resolve({ code, stdout, stderr, result });
    });
  });
}

describe("real Electron window E2E (Fixes 1, 2, 3, F158, F160 & lifecycle)", () => {
  const melBin = findRepoMelBinary();
  const electronBin = findUnpackagedElectronBinary();
  const packagedMelBin = findPackagedMelAppBinary();
  const desktopDir = path.resolve(__dirname, "..");
  const distMain = path.join(desktopDir, "dist", "main.js");

  it.skipIf(!melBin || !electronBin || !fs.existsSync(distMain))(
    "opens the real Electron window, verifies local fonts + clipboard write/read policy + Dark mode persistence across restart and busy port + close/reopen + clean quit",
    async () => {
      const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), "mel-electron-e2e-"));
      const fakeHome = path.join(tmpRoot, "home");
      const userDataDir = path.join(tmpRoot, "userdata");
      const workspace = path.join(tmpRoot, "project");
      fs.mkdirSync(fakeHome);
      fs.mkdirSync(userDataDir);
      fs.mkdirSync(workspace);

      const smokeScriptPath = path.join(tmpRoot, "smoke.cjs");
      fs.writeFileSync(
        smokeScriptPath,
        `
const fs = require("node:fs");

async function waitFor(predicate, timeoutMs, label) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    const val = await predicate();
    if (val) return val;
    await new Promise((r) => setTimeout(r, 100));
  }
  throw new Error("Timed out waiting for: " + label);
}

exports.run = async ({ app, BrowserWindow, controller, launcher, logger }) => {
  const phase = process.env.MEL_E2E_PHASE;
  const resultPath = process.env.MEL_E2E_RESULT_PATH;

  const snap = await waitFor(() => {
    const s = launcher.getState();
    return s.state === "ready" && s.baseUrl ? s : null;
  }, 25000, "launcher ready");

  const port = Number(new URL(snap.baseUrl).port);
  const melPid = snap.pid;

  const getBw = () => BrowserWindow.getAllWindows().find((w) => !w.isDestroyed()) || null;

  await waitFor(async () => {
    const bw = getBw();
    if (!bw) return false;
    const url = bw.webContents.getURL();
    if (!url.startsWith(snap.baseUrl)) return false;
    if (bw.webContents.isLoading()) return false;
    const ready = await bw.webContents.executeJavaScript("document.readyState === 'complete'");
    return ready;
  }, 20000, "Web UI loaded");

  const bw = getBw();
  const nodeIntegrationOff = await bw.webContents.executeJavaScript(
    "typeof window.require === 'undefined' && typeof window.process === 'undefined'"
  );

  const out = {
    port,
    melPid,
    nodeIntegrationOff,
    blockedRequests: [],
  };

  if (phase === "first") {
    // Fix 2: clipboard-sanitized-write allowed from Mel origin; clipboard-read denied.
    bw.focus();
    const clipRes = await bw.webContents.executeJavaScript(\`
      (async () => {
        let writeOk = false;
        let writeErr = null;
        try {
          await navigator.clipboard.writeText("mel-e2e-copy-ok");
          writeOk = true;
        } catch (e) {
          writeErr = String(e);
        }
        let readDenied = false;
        try {
          await navigator.clipboard.readText();
        } catch (e) {
          readDenied = true;
        }
        return { writeOk, writeErr, readDenied };
      })()
    \`, true);
    if (!clipRes.writeOk) {
      throw new Error("clipboard.writeText failed: " + clipRes.writeErr);
    }
    out.clipboardWriteOk = clipRes.writeOk;
    out.clipboardReadDenied = clipRes.readDenied;

    // Fix 1: choose Dark mode in the real page.
    await bw.webContents.executeJavaScript(\`
      window.localStorage.setItem("maverick-theme", "dark");
      document.documentElement.classList.add("dark");
      document.documentElement.style.colorScheme = "dark";
    \`);
    out.themeBeforeQuit = await bw.webContents.executeJavaScript(
      "window.localStorage.getItem('maverick-theme')"
    );

    // Close window -> server stays alive; reopen -> attaches to same mel PID.
    bw.close();
    await waitFor(() => BrowserWindow.getAllWindows().length === 0, 5000, "window closed");
    controller.handleActivate();
    await waitFor(async () => {
      const w2 = getBw();
      if (!w2) return false;
      return w2.webContents.getURL().startsWith(snap.baseUrl) && !w2.webContents.isLoading();
    }, 10000, "window reopened");
    out.reopenKeptSamePid = launcher.getState().pid === melPid;
  } else if (phase === "fourth_back_on_port_a_light") {
    // F158: returning to Port A (which still had stale "dark" in Chromium storage) must show "light"!
    await waitFor(async () => {
      const w = getBw();
      if (!w || w.webContents.isLoading()) return false;
      return await w.webContents.executeJavaScript(
        "!document.documentElement.classList.contains('dark') && window.localStorage.getItem('maverick-theme') === 'light'"
      );
    }, 10000, "light theme restored over stale dark on port A");

    const w = getBw();
    out.themeOnLoad = await w.webContents.executeJavaScript(
      "window.localStorage.getItem('maverick-theme')"
    );
    out.darkClassOnLoad = await w.webContents.executeJavaScript(
      "document.documentElement.classList.contains('dark')"
    );
  } else {
    // Wait for localStorage restore + reload to settle on busy-port fallback.
    await waitFor(async () => {
      const w = getBw();
      if (!w || w.webContents.isLoading()) return false;
      const isDark = await w.webContents.executeJavaScript(
        "document.documentElement.classList.contains('dark') && window.localStorage.getItem('maverick-theme') === 'dark'"
      );
      return isDark;
    }, 10000, "dark mode restored on " + phase);

    const w = getBw();
    out.themeOnLoad = await w.webContents.executeJavaScript(
      "window.localStorage.getItem('maverick-theme')"
    );
    out.darkClassOnLoad = await w.webContents.executeJavaScript(
      "document.documentElement.classList.contains('dark')"
    );

    if (phase === "third_busy_port") {
      // Switch to light mode on Port B before quitting (for F158 verification in phase 4).
      await w.webContents.executeJavaScript(\`
        window.localStorage.setItem("maverick-theme", "light");
        document.documentElement.classList.remove("dark");
        document.documentElement.style.colorScheme = "light";
      \`);
    }
  }

  out.blockedRequests = logger
    .getEntries()
    .map((e) => e.message)
    .filter((m) => m.includes("Blocked disallowed network request"));

  fs.writeFileSync(resultPath, JSON.stringify(out, null, 2));
  app.quit();
};
`,
      );

      let blockerServer: net.Server | null = null;
      try {
        // Phase 1: open real Electron window, test local fonts + clipboard + Dark mode + close/reopen + quit.
        const r1 = await runElectronPhase({
          electronBin: electronBin!,
          desktopDir,
          melBin: melBin!,
          fakeHome,
          userDataDir,
          workspace,
          smokeScriptPath,
          resultPath: path.join(tmpRoot, "res1.json"),
          phase: "first",
        });

        expect(r1.result.nodeIntegrationOff).toBe(true);
        expect(r1.result.blockedRequests).toEqual([]);
        expect(r1.result.clipboardWriteOk).toBe(true);
        expect(r1.result.clipboardReadDenied).toBe(true);
        expect(r1.result.themeBeforeQuit).toBe("dark");
        expect(r1.result.reopenKeptSamePid).toBe(true);
        expect(await waitForPidExit(r1.result.melPid, 10_000)).toBe(true);

        // Phase 2: reopen -> reuses saved port AND stays Dark!
        const r2 = await runElectronPhase({
          electronBin: electronBin!,
          desktopDir,
          melBin: melBin!,
          fakeHome,
          userDataDir,
          workspace,
          smokeScriptPath,
          resultPath: path.join(tmpRoot, "res2.json"),
          phase: "second_same_port",
        });

        expect(r2.result.port).toBe(r1.result.port);
        expect(r2.result.themeOnLoad).toBe("dark");
        expect(r2.result.darkClassOnLoad).toBe(true);
        expect(r2.result.blockedRequests).toEqual([]);
        expect(await waitForPidExit(r2.result.melPid, 10_000)).toBe(true);

        // Phase 3: occupy the saved port with a dummy TCP listener -> falls back to a NEW port AND STILL Dark!
        blockerServer = net.createServer();
        await new Promise<void>((resolve, reject) => {
          blockerServer!.once("error", reject);
          blockerServer!.listen(r1.result.port, "127.0.0.1", () => resolve());
        });

        const r3 = await runElectronPhase({
          electronBin: electronBin!,
          desktopDir,
          melBin: melBin!,
          fakeHome,
          userDataDir,
          workspace,
          smokeScriptPath,
          resultPath: path.join(tmpRoot, "res3.json"),
          phase: "third_busy_port",
        });

        expect(r3.result.port).not.toBe(r1.result.port);
        expect(r3.result.themeOnLoad).toBe("dark");
        expect(r3.result.darkClassOnLoad).toBe(true);
        expect(r3.result.blockedRequests).toEqual([]);
        expect(await waitForPidExit(r3.result.melPid, 10_000)).toBe(true);

        // Phase 4 (F158): release Port A, point state.json.lastPort back to Port A (which still
        // holds stale "dark" in Chromium's origin storage), reopen -> saved "light" from Port B wins!
        await new Promise<void>((resolve) => blockerServer!.close(() => resolve()));
        blockerServer = null;
        const statePath = path.join(userDataDir, "state.json");
        const savedState = JSON.parse(fs.readFileSync(statePath, "utf-8")) as Record<
          string,
          unknown
        >;
        savedState["lastPort"] = r1.result.port;
        fs.writeFileSync(statePath, JSON.stringify(savedState, null, 2));

        const r4 = await runElectronPhase({
          electronBin: electronBin!,
          desktopDir,
          melBin: melBin!,
          fakeHome,
          userDataDir,
          workspace,
          smokeScriptPath,
          resultPath: path.join(tmpRoot, "res4.json"),
          phase: "fourth_back_on_port_a_light",
        });

        expect(r4.result.port).toBe(r1.result.port);
        expect(r4.result.themeOnLoad).toBe("light");
        expect(r4.result.darkClassOnLoad).toBe(false);
        expect(r4.result.blockedRequests).toEqual([]);
        expect(await waitForPidExit(r4.result.melPid, 10_000)).toBe(true);
      } finally {
        if (blockerServer) {
          await new Promise<void>((resolve) => blockerServer!.close(() => resolve()));
        }
        fs.rmSync(tmpRoot, { recursive: true, force: true });
      }
    },
    120_000,
  );

  it.skipIf(!melBin || !electronBin || !fs.existsSync(distMain))(
    "shows Ollama screen with 'Open Mel anyway' when no keys and Ollama is off; clicking it opens Web UI and Provider Keys, and stays dismissed on reopen",
    async () => {
      const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), "mel-electron-ollama-"));
      const fakeHome = path.join(tmpRoot, "home");
      const userDataDir = path.join(tmpRoot, "userdata");
      const workspace = path.join(tmpRoot, "project");
      fs.mkdirSync(fakeHome);
      fs.mkdirSync(userDataDir);
      fs.mkdirSync(workspace);

      const smokeScriptPath = path.join(tmpRoot, "smoke-ollama.cjs");
      fs.writeFileSync(
        smokeScriptPath,
        `
const fs = require("node:fs");

async function waitFor(predicate, timeoutMs, label) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    const val = await predicate();
    if (val) return val;
    await new Promise((r) => setTimeout(r, 100));
  }
  throw new Error("Timed out waiting for: " + label);
}

exports.run = async ({ app, BrowserWindow, controller, launcher, logger }) => {
  const resultPath = process.env.MEL_E2E_RESULT_PATH;
  const getBw = () => BrowserWindow.getAllWindows().find((w) => !w.isDestroyed()) || null;

  const snap = await waitFor(() => {
    const s = launcher.getState();
    return s.state === "ready" && s.baseUrl ? s : null;
  }, 25000, "launcher ready");

  // 1. Wait for Ollama-not-running screen with Retry and Open Mel anyway.
  await waitFor(async () => {
    const bw = getBw();
    if (!bw || bw.webContents.isLoading()) return false;
    const text = await bw.webContents.executeJavaScript("document.body ? document.body.innerText : ''");
    return text.includes("Ollama isn't running") && text.includes("Open Mel anyway");
  }, 15000, "Ollama screen rendered");

  const bw = getBw();
  const hasButtons = await bw.webContents.executeJavaScript(\`
    Boolean(document.querySelector('a[href="mel-action://retry"]')) &&
    Boolean(document.querySelector('a[href="mel-action://open-anyway"]'))
  \`);

  // 2. Click "Open Mel anyway" in the real window.
  await bw.webContents.executeJavaScript(\`
    document.querySelector('a[href="mel-action://open-anyway"]').click();
  \`, true);

  // 3. Wait for the real Web UI to load and show the Provider Keys button.
  await waitFor(async () => {
    const w = getBw();
    if (!w || w.webContents.isLoading()) return false;
    if (!w.webContents.getURL().startsWith(snap.baseUrl)) return false;
    return await w.webContents.executeJavaScript(\`
      Array.from(document.querySelectorAll("button")).some((b) =>
        (b.textContent || "").includes("Provider Keys")
      )
    \`);
  }, 20000, "Provider Keys button visible in Web UI");

  // 4. Click "Provider Keys" and confirm the Provider Keys modal opens.
  await bw.webContents.executeJavaScript(\`
    const btn = Array.from(document.querySelectorAll("button")).find((b) =>
      (b.textContent || "").includes("Provider Keys")
    );
    if (!btn) throw new Error("Provider Keys button not found");
    btn.click();
  \`, true);

  const providerKeysOpened = await waitFor(async () => {
    const w = getBw();
    if (!w) return false;
    return await w.webContents.executeJavaScript(\`
      (document.body.innerText || "").includes("Provider Keys & Local Servers")
    \`);
  }, 10000, "Provider Keys modal opened");

  // 5. Close and reopen window: Ollama screen must NOT appear again in this app run.
  bw.close();
  await waitFor(() => BrowserWindow.getAllWindows().length === 0, 5000, "window closed");
  controller.handleActivate();
  const stayedOnWebUiAfterReopen = await waitFor(async () => {
    const w2 = getBw();
    if (!w2 || w2.webContents.isLoading()) return false;
    return w2.webContents.getURL().startsWith(snap.baseUrl);
  }, 10000, "reopened directly to Web UI");

  const out = {
    port: Number(new URL(snap.baseUrl).port),
    melPid: snap.pid,
    nodeIntegrationOff: true,
    blockedRequests: logger
      .getEntries()
      .map((e) => e.message)
      .filter((m) => m.includes("Blocked disallowed network request")),
    sawOllamaScreen: true,
    sawOpenAnywayButton: Boolean(hasButtons),
    providerKeysOpened: Boolean(providerKeysOpened),
    stayedOnWebUiAfterReopen: Boolean(stayedOnWebUiAfterReopen),
  };

  fs.writeFileSync(resultPath, JSON.stringify(out, null, 2));
  app.quit();
};
`,
      );

      try {
        const r = await runElectronPhase({
          electronBin: electronBin!,
          desktopDir,
          melBin: melBin!,
          fakeHome,
          userDataDir,
          workspace,
          smokeScriptPath,
          resultPath: path.join(tmpRoot, "res-ollama.json"),
          phase: "ollama_open_anyway",
          noKeysAndOllamaOff: true,
        });

        expect(r.result.sawOllamaScreen).toBe(true);
        expect(r.result.sawOpenAnywayButton).toBe(true);
        expect(r.result.providerKeysOpened).toBe(true);
        expect(r.result.stayedOnWebUiAfterReopen).toBe(true);
        expect(r.result.blockedRequests).toEqual([]);
        expect(await waitForPidExit(r.result.melPid, 10_000)).toBe(true);
      } finally {
        fs.rmSync(tmpRoot, { recursive: true, force: true });
      }
    },
    60_000,
  );

  it.skipIf(!melBin || !packagedMelBin)(
    "F160: packaged Mel.app ignores MEL_DESKTOP_SMOKE_TEST_SCRIPT",
    async () => {
      const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), "mel-packaged-f160-"));
      const fakeHome = path.join(tmpRoot, "home");
      const userDataDir = path.join(tmpRoot, "userdata");
      const workspace = path.join(tmpRoot, "project");
      fs.mkdirSync(fakeHome);
      fs.mkdirSync(userDataDir);
      fs.mkdirSync(workspace);

      const sentinelPath = path.join(tmpRoot, "should-not-exist.txt");
      const smokeScriptPath = path.join(tmpRoot, "evil-smoke.cjs");
      fs.writeFileSync(
        smokeScriptPath,
        `const fs = require("node:fs");
exports.run = async () => {
  fs.writeFileSync(${JSON.stringify(sentinelPath)}, "EXECUTED");
};
`,
      );

      const proc = childProcess.spawn(packagedMelBin!, [], {
        env: {
          ...process.env,
          HOME: fakeHome,
          OPENAI_API_KEY: "sk-f160-test",
          MEL_EXECUTABLE: melBin!,
          MEL_WORKSPACE: workspace,
          MEL_DESKTOP_USER_DATA: userDataDir,
          MEL_DESKTOP_SMOKE_TEST_SCRIPT: smokeScriptPath,
        },
        stdio: ["ignore", "pipe", "pipe"],
      });

      try {
        // Wait until Mel.app has started mel (state.json written with lastPort) or 5s.
        const stateFile = path.join(userDataDir, "state.json");
        const deadline = Date.now() + 15_000;
        let sawReadyState = false;
        while (Date.now() < deadline) {
          if (fs.existsSync(stateFile)) {
            const parsed = JSON.parse(fs.readFileSync(stateFile, "utf-8")) as {
              lastPort?: number | null;
            };
            if (typeof parsed.lastPort === "number") {
              sawReadyState = true;
              break;
            }
          }
          await new Promise((r) => setTimeout(r, 150));
        }
        // Give a moment after ready so any smoke hook would definitely have fired if enabled.
        await new Promise((r) => setTimeout(r, 1_000));

        expect(sawReadyState).toBe(true);
        expect(fs.existsSync(sentinelPath)).toBe(false);
      } finally {
        try {
          proc.kill("SIGTERM");
        } catch {}
        await new Promise<void>((resolve) => {
          const t = setTimeout(() => {
            try {
              proc.kill("SIGKILL");
            } catch {}
            resolve();
          }, 5_000);
          proc.once("exit", () => {
            clearTimeout(t);
            resolve();
          });
        });
        fs.rmSync(tmpRoot, { recursive: true, force: true });
      }
    },
    30_000,
  );
});
