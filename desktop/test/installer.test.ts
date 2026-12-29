import * as childProcess from "node:child_process";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";

import type {
  MelServerLauncher,
  ServerStateSnapshot,
  SimpleHealthClient,
} from "../../shared/mel-launcher";
import { DesktopAppController, type ManagedWindow } from "../src/appController";
import { compareSemver, MEL_APP_VERSION, MEL_RELEASES_URL, parseSemver } from "../src/appVersion";
import {
  buildInstallDisclosure,
  computeFileSha256,
  findBundledInstallerPayload,
  inspectInstalledMel,
  parseRunningMelProcesses,
  resolveUvDirs,
  startMelInstall,
  verifyBundledInstallerPayload,
  type BundledInstallerPayload,
} from "../src/installer";
import { DesktopLogger } from "../src/logger";
import { STARTING_PAGE_DATA_PREFIX } from "../src/security";

const tempDirs: string[] = [];

function makeTempDir(prefix: string): string {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), prefix));
  tempDirs.push(dir);
  return dir;
}

afterEach(() => {
  while (tempDirs.length > 0) {
    const dir = tempDirs.pop();
    if (dir) fs.rmSync(dir, { recursive: true, force: true });
  }
});

function writeExecutableScript(filePath: string, body: string): void {
  fs.mkdirSync(path.dirname(filePath), { recursive: true });
  fs.writeFileSync(filePath, body, { mode: 0o755 });
}

function makeFakeUvToolInstall(options: {
  homeDir: string;
  version: string;
  receiptBody?: string;
  omitReceipt?: boolean;
}): { melBin: string; toolDir: string; uvDirs: ReturnType<typeof resolveUvDirs> } {
  const uvDirs = resolveUvDirs({}, options.homeDir);
  const toolRoot = path.join(uvDirs.toolDir, "maverick-harness");
  const realMel = path.join(toolRoot, "bin", "mel");
  writeExecutableScript(
    realMel,
    `#!/bin/sh\nif [ "$1" = "--version" ]; then\n  echo "mel, version ${options.version}"\n  exit 0\nfi\nexit 0\n`,
  );
  if (!options.omitReceipt) {
    const receipt =
      options.receiptBody ??
      `[tool]\nrequirements = [{ name = "maverick-harness", git = "https://github.com/a-ramakrishnan/maverick_harness?rev=v${options.version}" }]\n`;
    fs.writeFileSync(path.join(toolRoot, "uv-receipt.toml"), receipt, "utf-8");
  }
  fs.mkdirSync(uvDirs.toolBinDir, { recursive: true });
  const symlinkPath = path.join(uvDirs.toolBinDir, "mel");
  fs.symlinkSync(realMel, symlinkPath);
  return { melBin: symlinkPath, toolDir: toolRoot, uvDirs };
}

function makeBundledPayload(options: {
  dir: string;
  version: string;
  uvScriptBody: string;
  tamperWheel?: boolean;
}): BundledInstallerPayload {
  fs.mkdirSync(options.dir, { recursive: true });
  const uvPath = path.join(options.dir, "uv");
  const wheelFilename = `maverick_harness-${options.version}-py3-none-any.whl`;
  const wheelPath = path.join(options.dir, wheelFilename);
  const constraintsPath = path.join(options.dir, "constraints.txt");

  writeExecutableScript(uvPath, options.uvScriptBody);
  fs.writeFileSync(wheelPath, "fake-wheel-bytes", "utf-8");
  fs.writeFileSync(constraintsPath, "click==8.5.1\n", "utf-8");

  const manifest = {
    version: options.version,
    wheelFilename,
    wheelSha256: options.tamperWheel
      ? "0".repeat(64)
      : computeFileSha256(wheelPath),
    constraintsFilename: "constraints.txt",
    constraintsSha256: computeFileSha256(constraintsPath),
    uvVersion: "0.13.4",
    uvFilename: "uv",
    uvSha256: computeFileSha256(uvPath),
  };
  fs.writeFileSync(path.join(options.dir, "manifest.json"), JSON.stringify(manifest, null, 2));
  const found = findBundledInstallerPayload({ overrideDir: options.dir });
  if (!found) throw new Error("Expected bundled payload to load");
  return found;
}

/**
 * Fake `uv` script that handles Phase 1 (staging) and Phase 2 (--offline swap)
 * using isolated UV_TOOL_DIR / UV_TOOL_BIN_DIR without ever touching real ~/.local.
 */
function makeFakeUvScript(options: {
  installVersion: string;
  phase1Behavior?: "succeed" | "no_internet" | "disk_full" | "sleep_for_cancel" | "constraint_error";
  phase2Behavior?: "succeed" | "fail";
}): string {
  const p1 = options.phase1Behavior ?? "succeed";
  const p2 = options.phase2Behavior ?? "succeed";
  return `#!/bin/sh
set -e
IS_OFFLINE=0
for arg in "$@"; do
  if [ "$arg" = "--offline" ]; then
    IS_OFFLINE=1
  fi
done

if [ "$IS_OFFLINE" = "0" ]; then
  echo "Resolved 85 packages in 10ms"
  case "${p1}" in
    no_internet)
      echo "error: Failed to fetch: https://pypi.org/simple/click/ (dns error: nodename nor servname provided)" >&2
      exit 2
      ;;
    disk_full)
      echo "error: No space left on device (os error 28)" >&2
      exit 2
      ;;
    constraint_error)
      echo "error: No solution found when resolving dependencies (package yanked)" >&2
      exit 2
      ;;
    sleep_for_cancel)
      echo "Downloading python 3.12..."
      sleep 30
      exit 0
      ;;
  esac
else
  case "${p2}" in
    fail)
      echo "error: simulated phase 2 install error" >&2
      exit 2
      ;;
  esac
fi

TOOL_ROOT="$UV_TOOL_DIR/maverick-harness"
mkdir -p "$TOOL_ROOT/bin" "$UV_TOOL_BIN_DIR"
cat > "$TOOL_ROOT/bin/mel" <<'MEL'
#!/bin/sh
if [ "$1" = "--version" ]; then
  echo "mel, version ${options.installVersion}"
  exit 0
fi
exit 0
MEL
chmod +x "$TOOL_ROOT/bin/mel"
cat > "$TOOL_ROOT/uv-receipt.toml" <<'RECEIPT'
[tool]
requirements = [{ name = "maverick-harness", path = "/Applications/Mel.app/Contents/Resources/installer/maverick_harness-${options.installVersion}-py3-none-any.whl" }]
RECEIPT
ln -sf "$TOOL_ROOT/bin/mel" "$UV_TOOL_BIN_DIR/mel"
echo "Installed 2 executables: maverick-harness, mel"
`;
}

class FakeWindow implements ManagedWindow {
  loadedUrls: string[] = [];
  destroyed = false;
  private willNavigateCbs: Array<(url: string, preventDefault: () => void) => void> = [];
  private windowOpenHandler: ((url: string) => "deny") | null = null;

  loadURL(url: string): void {
    this.loadedUrls.push(url);
  }
  getURL(): string {
    return this.loadedUrls[this.loadedUrls.length - 1] ?? "";
  }
  getDecodedHtml(): string {
    const u = this.getURL();
    if (!u.startsWith(STARTING_PAGE_DATA_PREFIX)) return "";
    return decodeURIComponent(u.slice(STARTING_PAGE_DATA_PREFIX.length));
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
  onClose(): void {}
  onClosed(): void {}
  onDidFinishLoad(): void {}
  onWillNavigate(cb: (url: string, preventDefault: () => void) => void): void {
    this.willNavigateCbs.push(cb);
  }
  setWindowOpenHandler(handler: (url: string) => "deny"): void {
    this.windowOpenHandler = handler;
  }
  async captureLocalStorage(): Promise<Record<string, string>> {
    return {};
  }
  async restoreLocalStorage(): Promise<boolean> {
    return false;
  }
  reload(): void {}

  simulateNavigate(url: string): boolean {
    let prevented = false;
    for (const cb of this.willNavigateCbs) {
      cb(url, () => {
        prevented = true;
      });
    }
    return prevented;
  }

  simulateWindowOpen(url: string): "deny" | null {
    return this.windowOpenHandler ? this.windowOpenHandler(url) : null;
  }
}

function makeFakeLauncher(initialSnap?: Partial<ServerStateSnapshot>): {
  launcher: MelServerLauncher<SimpleHealthClient>;
  startCalls: number;
  stopCalls: number;
} {
  let state: ServerStateSnapshot = {
    state: "stopped",
    error: null,
    errorKind: null,
    version: null,
    apiVersion: null,
    attachMode: false,
    baseUrl: null,
    pid: null,
    ...initialSnap,
  };
  const listeners = new Set<(snap: ServerStateSnapshot) => void>();
  const box = { startCalls: 0, stopCalls: 0 };

  const launcher = {
    onStateChange: (cb: (snap: ServerStateSnapshot) => void) => {
      listeners.add(cb);
      return () => listeners.delete(cb);
    },
    getState: () => ({ ...state }),
    getToken: () => "test-secret-token",
    getLastHealth: () => null,
    setTurnActiveChecker: () => {},
    start: async () => {
      box.startCalls += 1;
      state = {
        ...state,
        state: "ready",
        baseUrl: "http://127.0.0.1:41234",
        version: MEL_APP_VERSION,
        apiVersion: 1,
        pid: 4242,
      };
      for (const cb of listeners) cb({ ...state });
      return { baseUrl: "http://127.0.0.1:41234", getHealth: async () => ({ status: "ok" }) };
    },
    restart: async () => launcher.start(),
    stop: async () => {
      box.stopCalls += 1;
      state = { ...state, state: "stopped", baseUrl: null, pid: null };
    },
  } as unknown as MelServerLauncher<SimpleHealthClient>;

  return {
    launcher,
    get startCalls() {
      return box.startCalls;
    },
    get stopCalls() {
      return box.stopCalls;
    },
  };
}

describe("M46 PR 4B: semver & Mel installation inspection rules", () => {
  it("parses and compares semantic versions cleanly", () => {
    expect(parseSemver("mel, version 0.12.0")).toEqual({
      major: 0,
      minor: 12,
      patch: 0,
      prerelease: null,
    });
    expect(compareSemver("0.12.0", "0.13.0")).toBe(-1);
    expect(compareSemver("0.13.0", "0.13.0")).toBe(0);
    expect(compareSemver("0.14.0", "0.13.0")).toBe(1);
    expect(compareSemver("0.13.0-rc1", "0.13.0")).toBe(-1);
  });

  it("treats v0.12.0 installed via uv tool as outdated and eligible for Update", () => {
    const tmpHome = makeTempDir("mel-pr4b-v12-");
    const payloadDir = makeTempDir("mel-pr4b-payload-");
    const payload = makeBundledPayload({
      dir: payloadDir,
      version: "0.13.0",
      uvScriptBody: makeFakeUvScript({ installVersion: "0.13.0" }),
    });
    makeFakeUvToolInstall({ homeDir: tmpHome, version: "0.12.0" });

    const res = inspectInstalledMel({
      configuredExecutablePath: "",
      env: { HOME: tmpHome, PATH: "/usr/bin:/bin" },
      homeDir: tmpHome,
      requiredVersion: "0.13.0",
      bundledPayload: payload,
    });

    expect(res.status).toBe("outdated");
    expect(res.installedVersion).toBe("0.12.0");
    expect(res.installSource).toBe("uv_tool");
    expect(res.canAutoInstall).toBe(true);
    expect(res.mode).toBe("update");
  });

  it("NEVER replaces a newer mel (e.g. 0.14.0 > 0.13.0)", () => {
    const tmpHome = makeTempDir("mel-pr4b-newer-");
    const payloadDir = makeTempDir("mel-pr4b-payload-");
    const payload = makeBundledPayload({
      dir: payloadDir,
      version: "0.13.0",
      uvScriptBody: makeFakeUvScript({ installVersion: "0.13.0" }),
    });
    makeFakeUvToolInstall({ homeDir: tmpHome, version: "0.14.0" });

    const res = inspectInstalledMel({
      configuredExecutablePath: "",
      env: { HOME: tmpHome, PATH: "/usr/bin:/bin" },
      homeDir: tmpHome,
      requiredVersion: "0.13.0",
      bundledPayload: payload,
    });

    expect(res.status).toBe("newer");
    expect(res.installedVersion).toBe("0.14.0");
    expect(res.canAutoInstall).toBe(false);
  });

  it("NEVER replaces a custom executablePath, editable/developer install, or non-uv install", () => {
    const payloadDir = makeTempDir("mel-pr4b-payload-");
    const payload = makeBundledPayload({
      dir: payloadDir,
      version: "0.13.0",
      uvScriptBody: makeFakeUvScript({ installVersion: "0.13.0" }),
    });

    // 1. Custom path
    const customHome = makeTempDir("mel-pr4b-custom-");
    const { melBin: customBin } = makeFakeUvToolInstall({ homeDir: customHome, version: "0.12.0" });
    const customRes = inspectInstalledMel({
      configuredExecutablePath: customBin,
      env: { HOME: customHome, PATH: "/usr/bin:/bin" },
      homeDir: customHome,
      requiredVersion: "0.13.0",
      bundledPayload: payload,
    });
    expect(customRes.status).toBe("outdated");
    expect(customRes.installSource).toBe("custom");
    expect(customRes.canAutoInstall).toBe(false);
    expect(customRes.manualReason).toContain("custom path");

    // 2. Editable developer uv install
    const editableHome = makeTempDir("mel-pr4b-editable-");
    makeFakeUvToolInstall({
      homeDir: editableHome,
      version: "0.12.0",
      receiptBody: '[tool]\nrequirements = [{ name = "maverick-harness", editable = "/Users/dev/repo" }]\n',
    });
    const editableRes = inspectInstalledMel({
      configuredExecutablePath: "",
      env: { HOME: editableHome, PATH: "/usr/bin:/bin" },
      homeDir: editableHome,
      requiredVersion: "0.13.0",
      bundledPayload: payload,
    });
    expect(editableRes.status).toBe("outdated");
    expect(editableRes.installSource).toBe("developer");
    expect(editableRes.canAutoInstall).toBe(false);
    expect(editableRes.manualReason).toContain("editable developer install");

    // 3. Local source directory uv install (non-.whl path)
    const localSrcHome = makeTempDir("mel-pr4b-localsrc-");
    makeFakeUvToolInstall({
      homeDir: localSrcHome,
      version: "0.12.0",
      receiptBody: '[tool]\nrequirements = [{ name = "maverick-harness", path = "/Users/dev/coding-harness" }]\n',
    });
    const localSrcRes = inspectInstalledMel({
      configuredExecutablePath: "",
      env: { HOME: localSrcHome, PATH: "/usr/bin:/bin" },
      homeDir: localSrcHome,
      requiredVersion: "0.13.0",
      bundledPayload: payload,
    });
    expect(localSrcRes.installSource).toBe("developer");
    expect(localSrcRes.canAutoInstall).toBe(false);

    // 4. Non-uv external install on PATH (e.g. Homebrew / pipx / custom bin)
    const extHome = makeTempDir("mel-pr4b-ext-");
    const extBinDir = path.join(extHome, "custom-bin");
    writeExecutableScript(
      path.join(extBinDir, "mel"),
      '#!/bin/sh\nif [ "$1" = "--version" ]; then echo "mel, version 0.12.0"; fi\n',
    );
    const extRes = inspectInstalledMel({
      configuredExecutablePath: "",
      env: { HOME: extHome, PATH: `${extBinDir}:/usr/bin:/bin` },
      homeDir: extHome,
      requiredVersion: "0.13.0",
      bundledPayload: payload,
    });
    expect(extRes.status).toBe("outdated");
    expect(extRes.installSource).toBe("external");
    expect(extRes.canAutoInstall).toBe(false);
    expect(extRes.manualReason).toContain("wasn't installed the normal way with uv");
  });

  it("allows updating a previous Mel.app wheel install (.whl path in uv-receipt.toml)", () => {
    const tmpHome = makeTempDir("mel-pr4b-whl-");
    const payloadDir = makeTempDir("mel-pr4b-payload-");
    const payload = makeBundledPayload({
      dir: payloadDir,
      version: "0.13.0",
      uvScriptBody: makeFakeUvScript({ installVersion: "0.13.0" }),
    });
    makeFakeUvToolInstall({
      homeDir: tmpHome,
      version: "0.12.5",
      receiptBody:
        '[tool]\nrequirements = [{ name = "maverick-harness", path = "/Applications/Mel.app/Contents/Resources/installer/maverick_harness-0.12.5-py3-none-any.whl" }]\n',
    });

    const res = inspectInstalledMel({
      configuredExecutablePath: "",
      env: { HOME: tmpHome, PATH: "/usr/bin:/bin" },
      homeDir: tmpHome,
      requiredVersion: "0.13.0",
      bundledPayload: payload,
    });
    expect(res.status).toBe("outdated");
    expect(res.installSource).toBe("uv_tool");
    expect(res.canAutoInstall).toBe(true);
  });

  it("detects running Mel processes so updates never overwrite an in-use mel", () => {
    const tmpHome = makeTempDir("mel-pr4b-ps-");
    const uvDirs = resolveUvDirs({}, tmpHome);
    const fakePs = [
      `1001 /usr/bin/login`,
      `2002 ${uvDirs.toolDir}/maverick-harness/bin/python3 ${uvDirs.toolBinDir}/mel --serve --port 8420`,
      `3003 /opt/homebrew/bin/python3 -m pytest`,
      `4004 /usr/local/bin/mel acp`,
    ].join("\n");

    const scoped = parseRunningMelProcesses(fakePs, {
      uvDirs,
      scopeToTargetPaths: true,
    });
    expect(scoped.map((p) => p.pid)).toEqual([2002]);

    const unscoped = parseRunningMelProcesses(fakePs, {
      uvDirs,
      scopeToTargetPaths: false,
    });
    expect(unscoped.map((p) => p.pid)).toEqual([2002, 4004]);
  });
});

describe("M46 PR 4B: safe two-phase install, rollback, cancel, errors & busy check", () => {
  it("installs into isolated HOME/uv dirs, preserves existing ~/.maverick chats, and updates v0.12.0 -> v0.13.0", async () => {
    const tmpHome = makeTempDir("mel-pr4b-upgrade-");
    const payloadDir = makeTempDir("mel-pr4b-payload-");
    const { melBin, uvDirs } = makeFakeUvToolInstall({ homeDir: tmpHome, version: "0.12.0" });

    // Pre-existing user chats and settings under fake ~/.maverick must survive untouched.
    const maverickDir = path.join(tmpHome, ".maverick");
    fs.mkdirSync(maverickDir, { recursive: true });
    fs.writeFileSync(path.join(maverickDir, "sessions.db"), "existing-chats-db");
    fs.writeFileSync(path.join(maverickDir, "config.toml"), "keep_awake = true\n");

    const payload = makeBundledPayload({
      dir: payloadDir,
      version: "0.13.0",
      uvScriptBody: makeFakeUvScript({ installVersion: "0.13.0" }),
    });
    const logger = new DesktopLogger({ sink: () => {} });
    const stages: string[] = [];

    const handle = startMelInstall({
      payload,
      uvDirs,
      env: { HOME: tmpHome, PATH: "/usr/bin:/bin" },
      logger,
      checkRunningProcessesFn: () => [],
      onProgress: (ev) => stages.push(ev.stage),
    });
    const outcome = await handle.promise;

    expect(outcome.ok).toBe(true);
    expect(outcome.installedVersion).toBe("0.13.0");
    expect(stages).toContain("downloading");
    expect(stages).toContain("installing");
    expect(stages).toContain("verifying_install");

    const verRes = childProcess.spawnSync(melBin, ["--version"], { encoding: "utf-8" });
    expect(verRes.stdout).toContain("0.13.0");
    expect(fs.readFileSync(path.join(maverickDir, "sessions.db"), "utf-8")).toBe(
      "existing-chats-db",
    );
    expect(fs.readFileSync(path.join(maverickDir, "config.toml"), "utf-8")).toBe(
      "keep_awake = true\n",
    );
  });

  it("refuses to update while another Mel server is running and leaves old mel intact", async () => {
    const tmpHome = makeTempDir("mel-pr4b-busy-");
    const payloadDir = makeTempDir("mel-pr4b-payload-");
    const { melBin, uvDirs } = makeFakeUvToolInstall({ homeDir: tmpHome, version: "0.12.0" });
    const payload = makeBundledPayload({
      dir: payloadDir,
      version: "0.13.0",
      uvScriptBody: makeFakeUvScript({ installVersion: "0.13.0" }),
    });
    const logger = new DesktopLogger({ sink: () => {} });

    const outcome = await startMelInstall({
      payload,
      uvDirs,
      env: { HOME: tmpHome, PATH: "/usr/bin:/bin" },
      logger,
      checkRunningProcessesFn: () => [{ pid: 9999, command: "mel --serve --port 8420" }],
    }).promise;

    expect(outcome.ok).toBe(false);
    expect(outcome.failureCode).toBe("mel_running");
    expect(outcome.message).toContain("currently running");
    const verRes = childProcess.spawnSync(melBin, ["--version"], { encoding: "utf-8" });
    expect(verRes.stdout).toContain("0.12.0");
  });

  it("keeps old mel working on no-internet, disk-full, cancel halfway, Phase 2 rollback, and checksum mismatch", async () => {
    const cases: Array<{
      name: string;
      phase1?: "succeed" | "no_internet" | "disk_full" | "sleep_for_cancel" | "constraint_error";
      simulatePhase2Failure?: boolean;
      tamperWheel?: boolean;
      cancelAfterMs?: number;
      expectedCode: string;
    }> = [
      { name: "no internet", phase1: "no_internet", expectedCode: "no_internet" },
      { name: "disk full", phase1: "disk_full", expectedCode: "disk_full" },
      { name: "constraint error", phase1: "constraint_error", expectedCode: "constraint_error" },
      { name: "cancel halfway", phase1: "sleep_for_cancel", cancelAfterMs: 120, expectedCode: "cancelled" },
      { name: "phase 2 rollback", phase1: "succeed", simulatePhase2Failure: true, expectedCode: "disk_full" },
      { name: "checksum mismatch", tamperWheel: true, expectedCode: "checksum_mismatch" },
    ];

    for (const c of cases) {
      const tmpHome = makeTempDir(`mel-pr4b-fail-${c.expectedCode}-`);
      const payloadDir = makeTempDir("mel-pr4b-payload-");
      const { melBin, uvDirs } = makeFakeUvToolInstall({ homeDir: tmpHome, version: "0.12.0" });
      const payload = makeBundledPayload({
        dir: payloadDir,
        version: "0.13.0",
        uvScriptBody: makeFakeUvScript({
          installVersion: "0.13.0",
          phase1Behavior: c.phase1 ?? "succeed",
        }),
        tamperWheel: c.tamperWheel,
      });

      if (c.tamperWheel) {
        expect(verifyBundledInstallerPayload(payload).ok).toBe(false);
      }

      const logger = new DesktopLogger({ sink: () => {} });
      const handle = startMelInstall({
        payload,
        uvDirs,
        env: { HOME: tmpHome, PATH: "/usr/bin:/bin" },
        logger,
        checkRunningProcessesFn: () => [],
        simulatePhase2Failure: c.simulatePhase2Failure,
      });
      if (c.cancelAfterMs) {
        setTimeout(() => handle.cancel(), c.cancelAfterMs);
      }

      const outcome = await handle.promise;
      expect(outcome.ok, c.name).toBe(false);
      expect(outcome.failureCode, c.name).toBe(c.expectedCode);

      // Old v0.12.0 mel MUST still exist and run cleanly!
      const verRes = childProcess.spawnSync(melBin, ["--version"], { encoding: "utf-8" });
      expect(verRes.status, c.name).toBe(0);
      expect(verRes.stdout, c.name).toContain("0.12.0");
    }
  });
});

describe("M46 PR 4B: DesktopAppController install UX, security & Check for Updates", () => {
  it("shows pre-install disclosure, installs on click, and never lets the chat page trigger an install", async () => {
    const tmpHome = makeTempDir("mel-pr4b-ctrl-home-");
    const userDataDir = makeTempDir("mel-pr4b-ctrl-ud-");
    const workspace = makeTempDir("mel-pr4b-ctrl-ws-");
    const payloadDir = makeTempDir("mel-pr4b-ctrl-payload-");
    const payload = makeBundledPayload({
      dir: payloadDir,
      version: "0.13.0",
      uvScriptBody: makeFakeUvScript({ installVersion: "0.13.0" }),
    });
    const uvDirs = resolveUvDirs({}, tmpHome);
    const disclosure = buildInstallDisclosure({ mode: "install", payload, uvDirs });
    expect(disclosure.lines.join("\n")).toContain("What will be installed:");
    expect(disclosure.lines.join("\n")).toContain("Where it goes:");
    expect(disclosure.lines.join("\n")).toContain("What will be downloaded:");

    const win = new FakeWindow();
    const fakeLauncher = makeFakeLauncher();
    const openExternal = vi.fn();
    const logger = new DesktopLogger({ sink: () => {} });

    let installInvocations = 0;
    const controller = new DesktopAppController({
      launcher: fakeLauncher.launcher,
      logger,
      userDataDir,
      homeDir: tmpHome,
      configuredWorkspace: workspace,
      notificationPollIntervalMs: 0,
      inspectMel: () =>
        inspectInstalledMel({
          configuredExecutablePath: "",
          env: { HOME: tmpHome, PATH: "/usr/bin:/bin" },
          homeDir: tmpHome,
          requiredVersion: "0.13.0",
          bundledPayload: payload,
        }),
      startMelInstallFn: (opts) => {
        installInvocations += 1;
        return startMelInstall({ ...opts, checkRunningProcessesFn: () => [] });
      },
      requestSingleInstanceLock: () => true,
      createWindow: () => win,
      openExternal,
      quitApp: () => {},
    });

    await controller.onAppReady();

    // 1. Pre-install screen is shown (server NOT started yet, GitHub NOT contacted).
    expect(fakeLauncher.startCalls).toBe(0);
    expect(openExternal).not.toHaveBeenCalled();
    const preHtml = win.getDecodedHtml();
    expect(preHtml).toContain("Install Mel 0.13.0");
    expect(preHtml).toContain("What will be installed:");
    expect(preHtml).toContain("Where it goes:");
    expect(preHtml).toContain("What will be downloaded:");
    expect(preHtml).toContain("mel-action://install-mel");
    expect(preHtml).toContain("mel-action://show-logs");

    // 2. Clicking "Install Mel 0.13.0" from the inline app screen installs mel and starts the server.
    const prevented = win.simulateNavigate("mel-action://install-mel");
    expect(prevented).toBe(true);
    await vi.waitFor(() => {
      expect(fakeLauncher.startCalls).toBe(1);
    }, { timeout: 5_000 });
    expect(installInvocations).toBe(1);
    expect(win.getURL()).toMatch(/^http:\/\/127\.0\.0\.1:41234\//);

    // 3. SECURITY: Chat page (http://127.0.0.1:...) MUST NEVER be able to start an install!
    const navBlocked = win.simulateNavigate("mel-action://install-mel");
    expect(navBlocked).toBe(true);
    const popupBlocked = win.simulateWindowOpen("mel-action://install-mel");
    expect(popupBlocked).toBe("deny");
    expect(installInvocations).toBe(1);
    expect(
      logger.getEntries().some((e) => e.message.includes("Blocked internal action link from untrusted page")),
    ).toBe(true);

    // 4. Check for Updates opens the GitHub Releases page in the normal browser.
    await controller.checkForUpdates();
    expect(openExternal).toHaveBeenCalledTimes(1);
    expect(openExternal).toHaveBeenCalledWith(MEL_RELEASES_URL);
  });

  it("retries cleanly after another Mel server blocks an update and is closed", async () => {
    const tmpHome = makeTempDir("mel-pr4b-retry-home-");
    const userDataDir = makeTempDir("mel-pr4b-retry-ud-");
    const workspace = makeTempDir("mel-pr4b-retry-ws-");
    const payloadDir = makeTempDir("mel-pr4b-retry-payload-");
    makeFakeUvToolInstall({ homeDir: tmpHome, version: "0.12.0" });
    const payload = makeBundledPayload({
      dir: payloadDir,
      version: "0.13.0",
      uvScriptBody: makeFakeUvScript({ installVersion: "0.13.0" }),
    });

    const win = new FakeWindow();
    const fakeLauncher = makeFakeLauncher();
    const logger = new DesktopLogger({ sink: () => {} });
    let otherServerRunning = true;

    const controller = new DesktopAppController({
      launcher: fakeLauncher.launcher,
      logger,
      userDataDir,
      homeDir: tmpHome,
      configuredWorkspace: workspace,
      notificationPollIntervalMs: 0,
      inspectMel: () =>
        inspectInstalledMel({
          configuredExecutablePath: "",
          env: { HOME: tmpHome, PATH: "/usr/bin:/bin" },
          homeDir: tmpHome,
          requiredVersion: "0.13.0",
          bundledPayload: payload,
        }),
      checkRunningMelProcessesFn: () =>
        otherServerRunning ? [{ pid: 7777, command: "mel --serve" }] : [],
      requestSingleInstanceLock: () => true,
      createWindow: () => win,
      openExternal: () => {},
      quitApp: () => {},
    });

    await controller.onAppReady();
    expect(win.getDecodedHtml()).toContain("Update to Mel 0.13.0");

    // Attempt 1: another Mel server is open -> refused with clear message.
    win.simulateNavigate("mel-action://install-mel");
    await vi.waitFor(() => {
      expect(win.getDecodedHtml()).toContain("Close other Mel windows first");
    });
    expect(fakeLauncher.startCalls).toBe(0);

    // Close the other server, click Retry -> returns to Update prompt -> click Update -> succeeds!
    otherServerRunning = false;
    win.simulateNavigate("mel-action://retry");
    await vi.waitFor(() => {
      expect(win.getDecodedHtml()).toContain("mel-action://install-mel");
    });
    win.simulateNavigate("mel-action://install-mel");
    await vi.waitFor(() => {
      expect(fakeLauncher.startCalls).toBe(1);
    }, { timeout: 5_000 });
  });
});
