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
  updatesButtonVisibleWithoutScroll?: boolean;
  updatesButtonRect?: { top: number; bottom: number; height: number; viewportHeight: number };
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

    // F215 + M50 PR 2B: "Settings" at the bottom of the sidebar AND "Check for updates"
    // inside Settings -> General must both be fully visible at the default window size without scrolling.
    await waitFor(async () => {
      return await bw.webContents.executeJavaScript(\`
        Boolean(document.querySelector('[data-testid="sidebar-settings-link"]'))
      \`);
    }, 15000, "Settings button visible in sidebar");

    const settingsBtnVis = await bw.webContents.executeJavaScript(\`
      (() => {
        const link = document.querySelector('[data-testid="sidebar-settings-link"]');
        if (!link) return { found: false };
        const rect = link.getBoundingClientRect();
        return {
          found: true,
          visibleWithoutScroll: rect.height > 0 && rect.top >= 0 && rect.bottom <= window.innerHeight,
        };
      })()
    \`);

    await bw.webContents.executeJavaScript(\`
      (() => {
        const el = document.querySelector('[data-testid="sidebar-settings-link"]');
        if (el) el.click();
      })()
    \`, true);

    await waitFor(async () => {
      return await bw.webContents.executeJavaScript(\`
        Boolean(document.querySelector('a[href="mel-action://check-for-updates"]'))
      \`);
    }, 10000, "Check for updates link rendered in Settings -> General");

    const updatesVis = await bw.webContents.executeJavaScript(\`
      (() => {
        const link = document.querySelector('a[href="mel-action://check-for-updates"]');
        if (!link) return { found: false };
        const rect = link.getBoundingClientRect();
        return {
          found: true,
          top: rect.top,
          bottom: rect.bottom,
          height: rect.height,
          viewportHeight: window.innerHeight,
          visibleWithoutScroll: rect.height > 0 && rect.top >= 0 && rect.bottom <= window.innerHeight,
        };
      })()
    \`);
    out.updatesButtonVisibleWithoutScroll = Boolean(
      settingsBtnVis && settingsBtnVis.visibleWithoutScroll &&
      updatesVis && updatesVis.visibleWithoutScroll
    );
    out.updatesButtonRect = updatesVis && updatesVis.found ? updatesVis : undefined;

    await bw.webContents.executeJavaScript(\`
      (() => {
        const back = document.querySelector('[data-testid="settings-back-button"]');
        if (back) back.click();
      })()
    \`, true);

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
        expect(r1.result.updatesButtonVisibleWithoutScroll).toBe(true);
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

  // 3. Wait for the real Web UI to load and show the sidebar Settings link (M50 PR 2B).
  await waitFor(async () => {
    const w = getBw();
    if (!w || w.webContents.isLoading()) return false;
    if (!w.webContents.getURL().startsWith(snap.baseUrl)) return false;
    return await w.webContents.executeJavaScript(\`
      Boolean(document.querySelector('[data-testid="sidebar-settings-link"]'))
    \`);
  }, 20000, "Sidebar Settings link visible in Web UI");

  // 4. Open Settings -> Models and confirm API keys & local servers opens cleanly.
  await bw.webContents.executeJavaScript(\`
    (() => {
      const link = document.querySelector('[data-testid="sidebar-settings-link"]');
      if (!link) throw new Error("Settings link not found");
      link.click();
    })()
  \`, true);

  await waitFor(async () => {
    const w = getBw();
    if (!w) return false;
    return await w.webContents.executeJavaScript(\`
      Array.from(document.querySelectorAll("a")).some((a) =>
        (a.textContent || "").trim() === "Models"
      )
    \`);
  }, 10000, "Models section link visible in Settings navigation");

  await bw.webContents.executeJavaScript(\`
    (() => {
      const link = Array.from(document.querySelectorAll("a")).find((a) =>
        (a.textContent || "").trim() === "Models"
      );
      if (!link) throw new Error("Models section link not found");
      link.click();
    })()
  \`, true);

  const providerKeysOpened = await waitFor(async () => {
    const w = getBw();
    if (!w) return false;
    return await w.webContents.executeJavaScript(\`
      (document.body.innerText || "").includes("API keys & local servers")
    \`);
  }, 10000, "Models API keys & local servers section opened");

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
        // Wait until Mel.app has started mel (state.json written with lastPort) or 25s.
        const stateFile = path.join(userDataDir, "state.json");
        const deadline = Date.now() + 25_000;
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
    45_000,
  );

  it.skipIf(!melBin || !electronBin || !fs.existsSync(distMain))(
    "M46 PR 3B E2E: writes user-only startup log without token or routine GETs (F193), preserves unsent draft across folder drop & notification click (F189), and restores last chat + window bounds",
    async () => {
      const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), "mel-electron-pr3b-"));
      const fakeHome = path.join(tmpRoot, "home");
      const userDataDir = path.join(tmpRoot, "userdata");
      const workspaceA = path.join(tmpRoot, "project-a");
      const workspaceB = path.join(tmpRoot, "project-b");
      fs.mkdirSync(fakeHome);
      fs.mkdirSync(userDataDir);
      fs.mkdirSync(workspaceA);
      fs.mkdirSync(workspaceB);

      const smokeScriptPath = path.join(tmpRoot, "smoke-pr3b.cjs");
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
  const workspaceB = process.env.MEL_E2E_WORKSPACE_B;
  const getBw = () => BrowserWindow.getAllWindows().find((w) => !w.isDestroyed()) || null;

  const snap = await waitFor(() => {
    const s = launcher.getState();
    return s.state === "ready" && s.baseUrl ? s : null;
  }, 25000, "launcher ready");

  await waitFor(async () => {
    const bw = getBw();
    if (!bw || bw.webContents.isLoading()) return false;
    return bw.webContents.getURL().startsWith(snap.baseUrl);
  }, 20000, "Web UI loaded");

  const bw = getBw();
  const token = launcher.getToken() || "";

  if (phase === "first") {
    // Resize window to a custom size so we can verify Phase 7 bounds persistence.
    bw.setBounds({ x: 140, y: 110, width: 1020, height: 720 });
    await new Promise((r) => setTimeout(r, 300));
    const boundsBeforeQuit = bw.getBounds();

    // F189: create Chat A, navigate to it, and type unsent draft text into its composer.
    const respA = await fetch(snap.baseUrl + "/api/sessions", {
      method: "POST",
      headers: { "Content-Type": "application/json", Authorization: "Bearer " + token },
      body: JSON.stringify({
        workspace_root: process.env.MEL_WORKSPACE,
        agent_name: "build",
        sandbox: "local",
        permission_mode: "supervised",
        auto_approve: false,
      }),
    });
    const chatA = await respA.json();
    await controller.openSessionInWindow(chatA.session_id);
    await waitFor(async () => {
      const w = getBw();
      if (!w || w.webContents.isLoading()) return false;
      return await w.webContents.executeJavaScript(
        "Boolean(document.querySelector('textarea'))"
      );
    }, 15000, "Chat A composer rendered");

    // Set unsent draft text in Chat A via React's controlled textarea value setter.
    await getBw().webContents.executeJavaScript(\`
      (() => {
        const ta = document.querySelector("textarea");
        const setter = Object.getOwnPropertyDescriptor(window.HTMLTextAreaElement.prototype, "value").set;
        setter.call(ta, "unsent draft before drop");
        ta.dispatchEvent(new Event("input", { bubbles: true }));
      })()
    \`);
    await waitFor(async () => {
      return (await getBw().webContents.executeJavaScript("document.querySelector('textarea').value")) === "unsent draft before drop";
    }, 5000, "draft typed in Chat A");

    // Drop project-b onto Mel while open -> switches in-page without reload or restarting mel!
    const dropOk = await controller.handleDroppedPath(workspaceB);
    await waitFor(async () => {
      const w = getBw();
      if (!w) return false;
      const cur = new URL(w.webContents.getURL()).searchParams.get("session");
      return Boolean(cur && cur !== chatA.session_id);
    }, 15000, "dropped folder session opened");

    const droppedUrl = getBw().webContents.getURL();
    const droppedSessionId = new URL(droppedUrl).searchParams.get("session");
    const samePidAfterDrop = launcher.getState().pid === snap.pid;

    // Switch back to Chat A via notification click path (openSessionInWindow) -> unsent draft MUST still be there!
    await controller.openSessionInWindow(chatA.session_id);
    const draftAfterDrop = await waitFor(async () => {
      const val = await getBw().webContents.executeJavaScript("document.querySelector('textarea') ? document.querySelector('textarea').value : ''");
      return val === "unsent draft before drop" ? val : null;
    }, 10000, "unsent draft preserved in Chat A after folder drop");

    // Now simulate clicking a notification for droppedSessionId, then returning to Chat A -> draft STILL preserved!
    await controller.openSessionInWindow(droppedSessionId);
    await waitFor(async () => {
      return new URL(getBw().webContents.getURL()).searchParams.get("session") === droppedSessionId;
    }, 10000, "switched to droppedSessionId via notification click");
    await controller.openSessionInWindow(chatA.session_id);
    const draftAfterNotifClick = await waitFor(async () => {
      const val = await getBw().webContents.executeJavaScript("document.querySelector('textarea') ? document.querySelector('textarea').value : ''");
      return val === "unsent draft before drop" ? val : null;
    }, 10000, "unsent draft preserved after notification click");

    // End on droppedSessionId so phase 2 verifies Phase 7 restore of droppedSessionId.
    await controller.openSessionInWindow(droppedSessionId);
    await waitFor(async () => {
      return new URL(getBw().webContents.getURL()).searchParams.get("session") === droppedSessionId;
    }, 10000, "final switch to droppedSessionId");

    // Wait briefly for did-finish-load so startup.page_loaded is written.
    await new Promise((r) => setTimeout(r, 300));
    const logPath = logger.getCurrentLogPath();

    fs.writeFileSync(
      resultPath,
      JSON.stringify({
        port: Number(new URL(snap.baseUrl).port),
        melPid: snap.pid,
        token,
        logPath,
        dropOk,
        samePidAfterDrop,
        droppedSessionId,
        draftAfterDrop,
        draftAfterNotifClick,
        boundsBeforeQuit,
      }),
    );
    app.quit();
    return;
  }

  // Second launch: verify restored session URL and restored window size!
  const restoredUrl = bw.webContents.getURL();
  const restoredSessionId = new URL(restoredUrl).searchParams.get("session");
  const restoredBounds = bw.getBounds();
  fs.writeFileSync(
    resultPath,
    JSON.stringify({
      port: Number(new URL(snap.baseUrl).port),
      melPid: snap.pid,
      restoredSessionId,
      restoredBounds,
    }),
  );
  app.quit();
};
`,
      );

      interface Pr3bResult {
        port: number;
        melPid: number;
        token?: string;
        logPath?: string | null;
        dropOk?: boolean;
        samePidAfterDrop?: boolean;
        droppedSessionId?: string | null;
        draftAfterDrop?: string | null;
        draftAfterNotifClick?: string | null;
        boundsBeforeQuit?: { x: number; y: number; width: number; height: number };
        restoredSessionId?: string | null;
        restoredBounds?: { x: number; y: number; width: number; height: number };
      }

      const runPr3b = (phase: "first" | "second_same_port", resName: string) =>
        new Promise<Pr3bResult>((resolve, reject) => {
          const resultPath = path.join(tmpRoot, resName);
          const proc = childProcess.spawn(electronBin!, [desktopDir], {
            cwd: desktopDir,
            env: {
              ...process.env,
              HOME: fakeHome,
              OPENAI_API_KEY: "sk-pr3b-e2e-test",
              MEL_EXECUTABLE: melBin!,
              MEL_WORKSPACE: workspaceA,
              MEL_DESKTOP_USER_DATA: userDataDir,
              MEL_DESKTOP_SMOKE_TEST_SCRIPT: smokeScriptPath,
              MEL_E2E_PHASE: phase,
              MEL_E2E_RESULT_PATH: resultPath,
              MEL_E2E_WORKSPACE_B: workspaceB,
            },
            stdio: ["ignore", "pipe", "pipe"],
          });
          let stderr = "";
          proc.stderr.on("data", (d: Buffer) => {
            stderr += d.toString("utf-8");
          });
          const timer = setTimeout(() => {
            try {
              proc.kill("SIGKILL");
            } catch {}
            reject(new Error(`PR3B E2E ${phase} timed out.\nSTDERR:\n${stderr}`));
          }, 45_000);
          proc.once("exit", (code) => {
            clearTimeout(timer);
            if (code !== 0 || !fs.existsSync(resultPath)) {
              reject(new Error(`PR3B E2E ${phase} failed (code=${code}).\nSTDERR:\n${stderr}`));
              return;
            }
            resolve(JSON.parse(fs.readFileSync(resultPath, "utf-8")) as Pr3bResult);
          });
        });

      try {
        const r1 = await runPr3b("first", "pr3b-1.json");
        expect(r1.dropOk).toBe(true);
        expect(r1.samePidAfterDrop).toBe(true);
        expect(r1.droppedSessionId).toBeTruthy();
        expect(r1.draftAfterDrop).toBe("unsent draft before drop");
        expect(r1.draftAfterNotifClick).toBe("unsent draft before drop");
        expect(await waitForPidExit(r1.melPid, 10_000)).toBe(true);

        // Phase 5 & F193 log check: ~/Library/Logs/Mel/mel.log under fakeHome, 0600 mode, start timings, no token, no routine 200 GETs.
        expect(r1.logPath).toBe(path.join(fakeHome, "Library", "Logs", "Mel", "mel.log"));
        const logFd = fs.openSync(r1.logPath!, "r");
        let logMode = 0;
        let logContent = "";
        try {
          logMode = fs.fstatSync(logFd).mode & 0o777;
          logContent = fs.readFileSync(logFd, "utf-8");
        } finally {
          fs.closeSync(logFd);
        }
        expect(logMode).toBe(0o600);
        expect(logContent).toContain("Startup step [app_ready]:");
        expect(logContent).toContain("Startup step [folder_chosen]:");
        expect(logContent).toContain("Startup step [mel_found]:");
        expect(logContent).toContain("Startup step [server_healthy]:");
        expect(logContent).toContain("Startup step [page_loaded]:");
        expect(logContent).not.toContain(r1.token!);
        expect(logContent).not.toMatch(/"GET \/api\/(?:health|sessions) HTTP\/1\.1" 200/);

        // Phase 7 reopen check: restores the exact dropped chat AND custom window size!
        const r2 = await runPr3b("second_same_port", "pr3b-2.json");
        expect(r2.restoredSessionId).toBe(r1.droppedSessionId);
        expect(r2.restoredBounds?.width).toBe(r1.boundsBeforeQuit?.width);
        expect(r2.restoredBounds?.height).toBe(r1.boundsBeforeQuit?.height);
        expect(await waitForPidExit(r2.melPid, 10_000)).toBe(true);
      } finally {
        fs.rmSync(tmpRoot, { recursive: true, force: true });
      }
    },
    120_000,
  );

  it.skipIf(!melBin || !electronBin || !fs.existsSync(distMain))(
    "F199: SIGTERM cleanly exits the real Electron app both while idle and during an in-progress install",
    async () => {
      const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), "mel-f199-sigterm-"));
      try {
        // Case 1: SIGTERM while idle with running mel server -> Electron + mel both exit cleanly.
        const idleHome = path.join(tmpRoot, "idle-home");
        const idleUd = path.join(tmpRoot, "idle-ud");
        const idleWs = path.join(tmpRoot, "idle-ws");
        fs.mkdirSync(idleHome);
        fs.mkdirSync(idleUd);
        fs.mkdirSync(idleWs);
        const readyFile = path.join(tmpRoot, "idle-ready.json");
        const idleSmoke = path.join(tmpRoot, "idle-smoke.cjs");
        fs.writeFileSync(
          idleSmoke,
          `
const fs = require("node:fs");
exports.run = async ({ launcher }) => {
  const deadline = Date.now() + 25000;
  while (Date.now() < deadline) {
    const s = launcher.getState();
    if (s.state === "ready" && s.pid) {
      fs.writeFileSync(${JSON.stringify(readyFile)}, JSON.stringify({ melPid: s.pid }));
      return;
    }
    await new Promise((r) => setTimeout(r, 100));
  }
  throw new Error("Timed out waiting for mel ready");
};
`,
        );

        const idleProc = childProcess.spawn(electronBin!, [desktopDir], {
          cwd: desktopDir,
          env: {
            ...process.env,
            HOME: idleHome,
            MEL_EXECUTABLE: melBin!,
            MEL_WORKSPACE: idleWs,
            MEL_DESKTOP_USER_DATA: idleUd,
            MEL_DESKTOP_SMOKE_TEST_SCRIPT: idleSmoke,
            OPENAI_API_KEY: "sk-f199-test",
          },
          stdio: ["ignore", "pipe", "pipe"],
        });

        try {
          const deadline = Date.now() + 25_000;
          while (!fs.existsSync(readyFile) && Date.now() < deadline) {
            await new Promise((r) => setTimeout(r, 100));
          }
          expect(fs.existsSync(readyFile)).toBe(true);
          const { melPid } = JSON.parse(fs.readFileSync(readyFile, "utf-8")) as { melPid: number };

          const exitCode = await new Promise<number | null>((resolve, reject) => {
            const t = setTimeout(() => {
              try {
                idleProc.kill("SIGKILL");
              } catch {}
              reject(new Error("Electron app did not exit on SIGTERM while idle"));
            }, 10_000);
            idleProc.once("exit", (code) => {
              clearTimeout(t);
              resolve(code);
            });
            idleProc.kill("SIGTERM");
          });

          expect(exitCode).toBe(0);
          expect(await waitForPidExit(melPid, 10_000)).toBe(true);
        } finally {
          if (idleProc.exitCode === null) {
            try {
              idleProc.kill("SIGKILL");
            } catch {}
          }
        }

        // Case 2: SIGTERM during an active install -> cancels uv child and exits cleanly.
        const instHome = path.join(tmpRoot, "inst-home");
        const instUd = path.join(tmpRoot, "inst-ud");
        const instWs = path.join(tmpRoot, "inst-ws");
        const payloadDir = path.join(tmpRoot, "inst-payload");
        fs.mkdirSync(instHome);
        fs.mkdirSync(instUd);
        fs.mkdirSync(instWs);
        fs.mkdirSync(payloadDir);

        const uvPidFile = path.join(tmpRoot, "uv-pid.txt");
        const fakeUv = path.join(payloadDir, "uv");
        fs.writeFileSync(
          fakeUv,
          `#!/bin/sh\necho $$ > ${JSON.stringify(uvPidFile)}\necho "Downloading python..."\nsleep 60\n`,
          { mode: 0o755 },
        );
        const fakeWheel = path.join(payloadDir, "maverick_harness-0.13.0-py3-none-any.whl");
        const fakeConstraints = path.join(payloadDir, "constraints.txt");
        fs.writeFileSync(fakeWheel, "wheel");
        fs.writeFileSync(fakeConstraints, "click==8.5.1\n");

        const cryptoMod = await import("node:crypto");
        const sha = (p: string) =>
          cryptoMod.createHash("sha256").update(fs.readFileSync(p)).digest("hex");
        fs.writeFileSync(
          path.join(payloadDir, "manifest.json"),
          JSON.stringify({
            version: "0.13.0",
            wheelFilename: "maverick_harness-0.13.0-py3-none-any.whl",
            wheelSha256: sha(fakeWheel),
            constraintsFilename: "constraints.txt",
            constraintsSha256: sha(fakeConstraints),
            uvVersion: "0.13.4",
            uvFilename: "uv",
            uvSha256: sha(fakeUv),
          }),
        );

        const instSmoke = path.join(tmpRoot, "inst-smoke.cjs");
        fs.writeFileSync(
          instSmoke,
          `
exports.run = async ({ controller }) => {
  const deadline = Date.now() + 15000;
  while (Date.now() < deadline) {
    if (controller.getPendingInstallInspection()?.canAutoInstall) {
      void controller.runPendingMelInstall();
      return;
    }
    await new Promise((r) => setTimeout(r, 100));
  }
  throw new Error("Timed out waiting for pending install prompt");
};
`,
        );

        const instProc = childProcess.spawn(electronBin!, [desktopDir], {
          cwd: desktopDir,
          env: {
            ...process.env,
            HOME: instHome,
            PATH: "/usr/bin:/bin",
            MEL_WORKSPACE: instWs,
            MEL_DESKTOP_USER_DATA: instUd,
            MEL_BUNDLED_INSTALLER_DIR: payloadDir,
            MEL_DESKTOP_SMOKE_TEST_SCRIPT: instSmoke,
          },
          stdio: ["ignore", "pipe", "pipe"],
        });

        try {
          const deadline = Date.now() + 20_000;
          while (!fs.existsSync(uvPidFile) && Date.now() < deadline) {
            await new Promise((r) => setTimeout(r, 100));
          }
          expect(fs.existsSync(uvPidFile)).toBe(true);
          const uvPid = Number(fs.readFileSync(uvPidFile, "utf-8").trim());

          const exitCode = await new Promise<number | null>((resolve, reject) => {
            const t = setTimeout(() => {
              try {
                instProc.kill("SIGKILL");
              } catch {}
              reject(new Error("Electron app did not exit on SIGTERM during install"));
            }, 10_000);
            instProc.once("exit", (code) => {
              clearTimeout(t);
              resolve(code);
            });
            instProc.kill("SIGTERM");
          });

          expect(exitCode).toBe(0);
          expect(await waitForPidExit(uvPid, 10_000)).toBe(true);
        } finally {
          if (instProc.exitCode === null) {
            try {
              instProc.kill("SIGKILL");
            } catch {}
          }
        }

        // Case 3 (PR #138 F199): SIGTERM and SIGINT while sitting idle on the Update screen
        // must fully exit the real Electron app cleanly!
        for (const sig of ["SIGTERM", "SIGINT"] as const) {
          const updHome = path.join(tmpRoot, `upd-home-${sig}`);
          const updUd = path.join(tmpRoot, `upd-ud-${sig}`);
          const updWs = path.join(tmpRoot, `upd-ws-${sig}`);
          const toolDir = path.join(updHome, ".local", "share", "uv", "tools", "maverick-harness");
          const binDir = path.join(updHome, ".local", "bin");
          fs.mkdirSync(path.join(toolDir, "bin"), { recursive: true });
          fs.mkdirSync(binDir, { recursive: true });
          fs.mkdirSync(updUd, { recursive: true });
          fs.mkdirSync(updWs, { recursive: true });

          const oldMel = path.join(toolDir, "bin", "mel");
          fs.writeFileSync(
            oldMel,
            '#!/bin/sh\nif [ "$1" = "--version" ]; then echo "mel, version 0.12.0"; exit 0; fi\nexit 0\n',
            { mode: 0o755 },
          );
          fs.writeFileSync(
            path.join(toolDir, "uv-receipt.toml"),
            `[tool]\nrequirements = [{ name = "maverick-harness", git = "https://github.com/a-ramakrishnan/maverick_harness?rev=v0.12.0" }]\nentrypoints = [{ name = "mel", install-path = "${path.join(binDir, "mel")}", from = "maverick-harness" }]\n`,
          );
          fs.symlinkSync(oldMel, path.join(binDir, "mel"));

          const shownMarker = path.join(tmpRoot, `upd-shown-${sig}.txt`);
          const updSmoke = path.join(tmpRoot, `upd-smoke-${sig}.cjs`);
          fs.writeFileSync(
            updSmoke,
            `
const fs = require("node:fs");
exports.run = async ({ BrowserWindow }) => {
  const deadline = Date.now() + 20000;
  while (Date.now() < deadline) {
    const bw = BrowserWindow.getAllWindows().find((w) => !w.isDestroyed());
    if (bw) {
      const url = bw.webContents.getURL();
      if (url.startsWith("data:text/html;charset=utf-8,")) {
        const html = decodeURIComponent(url.slice("data:text/html;charset=utf-8,".length));
        if (html.includes("Update Mel to 0.13.0") && html.includes("mel-action://install-mel")) {
          fs.writeFileSync(${JSON.stringify(shownMarker)}, "shown");
          return;
        }
      }
    }
    await new Promise((r) => setTimeout(r, 100));
  }
  throw new Error("Timed out waiting for Update screen");
};
`,
          );

          const updProc = childProcess.spawn(electronBin!, [desktopDir], {
            cwd: desktopDir,
            env: {
              ...process.env,
              HOME: updHome,
              PATH: "/usr/bin:/bin",
              MEL_WORKSPACE: updWs,
              MEL_DESKTOP_USER_DATA: updUd,
              MEL_BUNDLED_INSTALLER_DIR: payloadDir,
              MEL_DESKTOP_SMOKE_TEST_SCRIPT: updSmoke,
            },
            stdio: ["ignore", "pipe", "pipe"],
          });

          try {
            const deadline = Date.now() + 25_000;
            while (!fs.existsSync(shownMarker) && Date.now() < deadline) {
              await new Promise((r) => setTimeout(r, 100));
            }
            expect(fs.existsSync(shownMarker), sig).toBe(true);

            const exitCode = await new Promise<number | null>((resolve, reject) => {
              const t = setTimeout(() => {
                try {
                  updProc.kill("SIGKILL");
                } catch {}
                reject(new Error(`Electron app did not exit on ${sig} while idle on Update screen`));
              }, 10_000);
              updProc.once("exit", (code) => {
                clearTimeout(t);
                resolve(code);
              });
              updProc.kill(sig);
            });

            expect(exitCode, sig).toBe(0);
          } finally {
            if (updProc.exitCode === null) {
              try {
                updProc.kill("SIGKILL");
              } catch {}
            }
          }
        }
      } finally {
        fs.rmSync(tmpRoot, { recursive: true, force: true });
      }
    },
    120_000,
  );
});
