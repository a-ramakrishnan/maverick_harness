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
  clearMelVersionCache,
  computeFileSha256,
  extractUvReceiptRequirementsBlock,
  findBundledInstallerPayload,
  findRunningMelProcessesSafe,
  inspectInstalledMel,
  inspectInstalledMelAsync,
  parseRunningMelProcesses,
  probeMelVersionAsync,
  recoverOrCleanupLeftoverInstallArtifacts,
  recoverOrCleanupLeftoverInstallArtifactsAsync,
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
  clearMelVersionCache();
  while (tempDirs.length > 0) {
    const dir = tempDirs.pop();
    if (dir) fs.rmSync(dir, { recursive: true, force: true });
  }
});

function writeExecutableScript(filePath: string, body: string): void {
  fs.mkdirSync(path.dirname(filePath), { recursive: true });
  fs.writeFileSync(filePath, body, { mode: 0o755 });
}

/**
 * Build a full realistic `uv-receipt.toml` including `entrypoints` with `install-path = "..."`
 * (just like real `uv tool install` writes).
 */
function buildFullUvReceipt(
  requirementEntry: string,
  uvDirs: ReturnType<typeof resolveUvDirs>,
): string {
  return `[tool]
requirements = [${requirementEntry}]
entrypoints = [
    { name = "maverick-harness", install-path = "${path.join(uvDirs.toolBinDir, "maverick-harness")}", from = "maverick-harness" },
    { name = "mel", install-path = "${path.join(uvDirs.toolBinDir, "mel")}", from = "maverick-harness" },
]
`;
}

function makeFakeUvToolInstall(options: {
  homeDir: string;
  version: string;
  receiptBody?: string;
  omitReceipt?: boolean;
  versionDelaySec?: number;
  versionOutputOverride?: string;
}): { melBin: string; toolDir: string; uvDirs: ReturnType<typeof resolveUvDirs> } {
  const uvDirs = resolveUvDirs({}, options.homeDir);
  const toolRoot = path.join(uvDirs.toolDir, "maverick-harness");
  const realMel = path.join(toolRoot, "bin", "mel");
  const sleepLine = options.versionDelaySec ? `sleep ${options.versionDelaySec}\n` : "";
  const outLine =
    options.versionOutputOverride !== undefined
      ? `echo ${JSON.stringify(options.versionOutputOverride)}`
      : `echo "mel, version ${options.version}"`;
  writeExecutableScript(
    realMel,
    `#!/bin/sh\nif [ "$1" = "--version" ]; then\n${sleepLine}  ${outLine}\n  exit 0\nfi\nexit 0\n`,
  );
  if (!options.omitReceipt) {
    const receipt =
      options.receiptBody ??
      buildFullUvReceipt(
        `{ name = "maverick-harness", git = "https://github.com/a-ramakrishnan/maverick_harness?rev=v${options.version}" }`,
        uvDirs,
      );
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
    wheelSha256: options.tamperWheel ? "0".repeat(64) : computeFileSha256(wheelPath),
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
  phase2Behavior?: "succeed" | "fail" | "partial_then_fail" | "partial_then_sleep";
  recordEnvPath?: string;
  phase1MarkerPath?: string;
}): string {
  const p1 = options.phase1Behavior ?? "succeed";
  const p2 = options.phase2Behavior ?? "succeed";
  const recordEnvBlock = options.recordEnvPath
    ? `printf "UV_CACHE_DIR=%s\\n" "\${UV_CACHE_DIR-<UNSET>}" > ${JSON.stringify(options.recordEnvPath)}\n`
    : "";
  const phase1MarkerBlock = options.phase1MarkerPath
    ? `echo "phase1" > ${JSON.stringify(options.phase1MarkerPath)}\n`
    : "";
  return `#!/bin/sh
set -e
${recordEnvBlock}IS_OFFLINE=0
for arg in "$@"; do
  if [ "$arg" = "--offline" ]; then
    IS_OFFLINE=1
  fi
done

if [ "$IS_OFFLINE" = "0" ]; then
  ${phase1MarkerBlock}echo "Resolved 85 packages in 10ms"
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
    partial_then_fail)
      TOOL_ROOT="$UV_TOOL_DIR/maverick-harness"
      mkdir -p "$TOOL_ROOT/bin" "$UV_TOOL_BIN_DIR"
      echo "#!/bin/sh" > "$TOOL_ROOT/bin/mel"
      chmod +x "$TOOL_ROOT/bin/mel"
      ln -sf "$TOOL_ROOT/bin/mel" "$UV_TOOL_BIN_DIR/mel"
      echo "error: No space left on device during phase 2" >&2
      exit 2
      ;;
    partial_then_sleep)
      TOOL_ROOT="$UV_TOOL_DIR/maverick-harness"
      mkdir -p "$TOOL_ROOT/bin" "$UV_TOOL_BIN_DIR"
      echo "#!/bin/sh" > "$TOOL_ROOT/bin/mel"
      chmod +x "$TOOL_ROOT/bin/mel"
      ln -sf "$TOOL_ROOT/bin/mel" "$UV_TOOL_BIN_DIR/mel"
      echo "Installing partial files..."
      sleep 30
      exit 0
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
cat > "$TOOL_ROOT/uv-receipt.toml" <<RECEIPT
[tool]
requirements = [{ name = "maverick-harness", path = "/Applications/Mel.app/Contents/Resources/installer/maverick_harness-${options.installVersion}-py3-none-any.whl" }]
entrypoints = [
    { name = "maverick-harness", install-path = "$UV_TOOL_BIN_DIR/maverick-harness", from = "maverick-harness" },
    { name = "mel", install-path = "$UV_TOOL_BIN_DIR/mel", from = "maverick-harness" },
]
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
  private closeCbs: Array<() => void> = [];
  private closedCbs: Array<() => void> = [];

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
  onClose(cb: () => void): void {
    this.closeCbs.push(cb);
  }
  onClosed(cb: () => void): void {
    this.closedCbs.push(cb);
  }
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

  simulateClose(): void {
    for (const cb of this.closeCbs) cb();
    this.destroyed = true;
    for (const cb of this.closedCbs) cb();
  }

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

describe("M46 PR 4B: semver & Mel installation inspection rules (Fix 1, Fix 2, F200)", () => {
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

  it("Fix 1: classifies full real uv-receipt.toml files with entrypoints/install-path accurately (git, wheel, local folder, editable)", () => {
    const payloadDir = makeTempDir("mel-pr4b-payload-");
    const payload = makeBundledPayload({
      dir: payloadDir,
      version: "0.13.0",
      uvScriptBody: makeFakeUvScript({ installVersion: "0.13.0" }),
    });

    // 1. Real git install WITH entrypoints + install-path -> MUST offer Update!
    const gitHome = makeTempDir("mel-pr4b-git-");
    const gitUvDirs = resolveUvDirs({}, gitHome);
    const gitReceipt = buildFullUvReceipt(
      '{ name = "maverick-harness", git = "https://github.com/a-ramakrishnan/maverick_harness?rev=v0.12.0" }',
      gitUvDirs,
    );
    expect(extractUvReceiptRequirementsBlock(gitReceipt)).not.toContain("install-path");
    makeFakeUvToolInstall({ homeDir: gitHome, version: "0.12.0", receiptBody: gitReceipt });
    const gitRes = inspectInstalledMel({
      configuredExecutablePath: "",
      env: { HOME: gitHome, PATH: "/usr/bin:/bin" },
      homeDir: gitHome,
      requiredVersion: "0.13.0",
      bundledPayload: payload,
    });
    expect(gitRes.status).toBe("outdated");
    expect(gitRes.installSource).toBe("uv_tool");
    expect(gitRes.canAutoInstall).toBe(true);
    expect(gitRes.mode).toBe("update");

    // 2. Real Mel.app wheel install WITH entrypoints + install-path -> MUST offer Update!
    const whlHome = makeTempDir("mel-pr4b-whl-");
    const whlUvDirs = resolveUvDirs({}, whlHome);
    const whlReceipt = buildFullUvReceipt(
      '{ name = "maverick-harness", path = "/Applications/Mel.app/Contents/Resources/installer/maverick_harness-0.12.5-py3-none-any.whl" }',
      whlUvDirs,
    );
    makeFakeUvToolInstall({ homeDir: whlHome, version: "0.12.5", receiptBody: whlReceipt });
    const whlRes = inspectInstalledMel({
      configuredExecutablePath: "",
      env: { HOME: whlHome, PATH: "/usr/bin:/bin" },
      homeDir: whlHome,
      requiredVersion: "0.13.0",
      bundledPayload: payload,
    });
    expect(whlRes.status).toBe("outdated");
    expect(whlRes.installSource).toBe("uv_tool");
    expect(whlRes.canAutoInstall).toBe(true);

    // 3. Local folder install (`directory = "..."` as real uv writes, plus `path = "..."`) -> developer
    const dirHome = makeTempDir("mel-pr4b-directory-");
    const dirUvDirs = resolveUvDirs({}, dirHome);
    const dirReceipt = buildFullUvReceipt(
      '{ name = "maverick-harness", directory = "/Users/dev/coding-harness" }',
      dirUvDirs,
    );
    makeFakeUvToolInstall({ homeDir: dirHome, version: "0.12.0", receiptBody: dirReceipt });
    const dirRes = inspectInstalledMel({
      configuredExecutablePath: "",
      env: { HOME: dirHome, PATH: "/usr/bin:/bin" },
      homeDir: dirHome,
      requiredVersion: "0.13.0",
      bundledPayload: payload,
    });
    expect(dirRes.status).toBe("outdated");
    expect(dirRes.installSource).toBe("developer");
    expect(dirRes.canAutoInstall).toBe(false);

    const folderHome = makeTempDir("mel-pr4b-folder-");
    const folderUvDirs = resolveUvDirs({}, folderHome);
    const folderReceipt = buildFullUvReceipt(
      '{ name = "maverick-harness", path = "/Users/dev/coding-harness" }',
      folderUvDirs,
    );
    makeFakeUvToolInstall({ homeDir: folderHome, version: "0.12.0", receiptBody: folderReceipt });
    const folderRes = inspectInstalledMel({
      configuredExecutablePath: "",
      env: { HOME: folderHome, PATH: "/usr/bin:/bin" },
      homeDir: folderHome,
      requiredVersion: "0.13.0",
      bundledPayload: payload,
    });
    expect(folderRes.status).toBe("outdated");
    expect(folderRes.installSource).toBe("developer");
    expect(folderRes.canAutoInstall).toBe(false);

    // 4. Editable install WITH entrypoints + install-path -> developer (NEVER replace!)
    const editHome = makeTempDir("mel-pr4b-editable-");
    const editUvDirs = resolveUvDirs({}, editHome);
    const editReceipt = buildFullUvReceipt(
      '{ name = "maverick-harness", editable = "/Users/dev/coding-harness" }',
      editUvDirs,
    );
    makeFakeUvToolInstall({ homeDir: editHome, version: "0.12.0", receiptBody: editReceipt });
    const editRes = inspectInstalledMel({
      configuredExecutablePath: "",
      env: { HOME: editHome, PATH: "/usr/bin:/bin" },
      homeDir: editHome,
      requiredVersion: "0.13.0",
      bundledPayload: payload,
    });
    expect(editRes.status).toBe("outdated");
    expect(editRes.installSource).toBe("developer");
    expect(editRes.canAutoInstall).toBe(false);
    expect(editRes.manualReason).toContain("editable developer install");
  });

  it("Fix 2: classifies real receipts generated by real `uv tool install` (folder, --editable, wheel, git)", () => {
    const uvCheck = childProcess.spawnSync("uv", ["--version"], { encoding: "utf-8" });
    if (uvCheck.status !== 0) return;

    const root = makeTempDir("mel-pr4b-real-uv-receipts-");
    const pkgDir = path.join(root, "pkg");
    const srcDir = path.join(pkgDir, "src", "maverick_harness");
    const wheelsDir = path.join(root, "wheels");
    const payloadDir = makeTempDir("mel-pr4b-payload-");
    const payload = makeBundledPayload({
      dir: payloadDir,
      version: "0.13.0",
      uvScriptBody: makeFakeUvScript({ installVersion: "0.13.0" }),
    });

    fs.mkdirSync(srcDir, { recursive: true });
    fs.writeFileSync(
      path.join(pkgDir, "pyproject.toml"),
      `[project]
name = "maverick-harness"
version = "0.12.0"
requires-python = ">=3.12"
[project.scripts]
mel = "maverick_harness:main"
[build-system]
requires = ["uv_build>=0.13.14,<0.14.0"]
build-backend = "uv_build"
`,
    );
    fs.writeFileSync(
      path.join(srcDir, "__init__.py"),
      'def main():\n    print("mel, version 0.12.0")\n',
    );
    childProcess.execFileSync("git", ["init", "-q"], { cwd: pkgDir });
    childProcess.execFileSync("git", ["config", "user.email", "test@example.com"], { cwd: pkgDir });
    childProcess.execFileSync("git", ["config", "user.name", "Test"], { cwd: pkgDir });
    childProcess.execFileSync("git", ["add", "."], { cwd: pkgDir });
    childProcess.execFileSync("git", ["commit", "-qm", "init"], { cwd: pkgDir });

    // Build wheel (try offline first, fall back to online in CI).
    const buildOffline = childProcess.spawnSync(
      "uv",
      ["build", "--wheel", "--offline", "--out-dir", wheelsDir, pkgDir],
      { encoding: "utf-8" },
    );
    if (buildOffline.status !== 0) {
      childProcess.execFileSync("uv", ["build", "--wheel", "--out-dir", wheelsDir, pkgDir], {
        stdio: "pipe",
      });
    }
    const wheelFile = fs.readdirSync(wheelsDir).find((f) => f.endsWith(".whl"));
    expect(wheelFile).toBeTruthy();

    const cases: Array<{
      name: string;
      args: string[];
      expectedSource: "developer" | "uv_tool";
      expectedCanAutoInstall: boolean;
      expectedReceiptFragment: string;
    }> = [
      {
        name: "folder",
        args: [pkgDir],
        expectedSource: "developer",
        expectedCanAutoInstall: false,
        expectedReceiptFragment: "directory =",
      },
      {
        name: "editable",
        args: ["--editable", pkgDir],
        expectedSource: "developer",
        expectedCanAutoInstall: false,
        expectedReceiptFragment: "editable =",
      },
      {
        name: "wheel",
        args: [path.join(wheelsDir, wheelFile!)],
        expectedSource: "uv_tool",
        expectedCanAutoInstall: true,
        expectedReceiptFragment: ".whl",
      },
      {
        name: "git",
        args: [`git+file://${pkgDir}`],
        expectedSource: "uv_tool",
        expectedCanAutoInstall: true,
        expectedReceiptFragment: "git =",
      },
    ];

    for (const c of cases) {
      const modeHome = path.join(root, `home-${c.name}`);
      const toolDir = path.join(modeHome, ".local", "share", "uv", "tools");
      const binDir = path.join(modeHome, ".local", "bin");
      fs.mkdirSync(modeHome, { recursive: true });

      const uvEnv: NodeJS.ProcessEnv = {
        ...process.env,
        UV_TOOL_DIR: toolDir,
        UV_TOOL_BIN_DIR: binDir,
      };
      const offlineInstall = childProcess.spawnSync(
        "uv",
        ["tool", "install", "--offline", "--no-python-downloads", ...c.args],
        { env: uvEnv, encoding: "utf-8" },
      );
      if (offlineInstall.status !== 0) {
        childProcess.execFileSync("uv", ["tool", "install", "--no-python-downloads", ...c.args], {
          env: uvEnv,
          stdio: "pipe",
        });
      }

      const receiptPath = path.join(toolDir, "maverick-harness", "uv-receipt.toml");
      const receiptText = fs.readFileSync(receiptPath, "utf-8");
      expect(receiptText, c.name).toContain("install-path");
      expect(receiptText, c.name).toContain(c.expectedReceiptFragment);

      const inspected = inspectInstalledMel({
        configuredExecutablePath: "",
        env: { HOME: modeHome, PATH: "/usr/bin:/bin", UV_TOOL_DIR: toolDir, UV_TOOL_BIN_DIR: binDir },
        homeDir: modeHome,
        requiredVersion: "0.13.0",
        bundledPayload: payload,
      });
      expect(inspected.status, c.name).toBe("outdated");
      expect(inspected.installSource, c.name).toBe(c.expectedSource);
      expect(inspected.canAutoInstall, c.name).toBe(c.expectedCanAutoInstall);
    }
  }, 30_000);

  it("NEVER replaces a newer mel, custom executablePath, or non-uv install", () => {
    const payloadDir = makeTempDir("mel-pr4b-payload-");
    const payload = makeBundledPayload({
      dir: payloadDir,
      version: "0.13.0",
      uvScriptBody: makeFakeUvScript({ installVersion: "0.13.0" }),
    });

    // Newer mel
    const newerHome = makeTempDir("mel-pr4b-newer-");
    makeFakeUvToolInstall({ homeDir: newerHome, version: "0.14.0" });
    const newerRes = inspectInstalledMel({
      configuredExecutablePath: "",
      env: { HOME: newerHome, PATH: "/usr/bin:/bin" },
      homeDir: newerHome,
      requiredVersion: "0.13.0",
      bundledPayload: payload,
    });
    expect(newerRes.status).toBe("newer");
    expect(newerRes.canAutoInstall).toBe(false);

    // Custom path
    const customHome = makeTempDir("mel-pr4b-custom-");
    const { melBin: customBin } = makeFakeUvToolInstall({ homeDir: customHome, version: "0.12.0" });
    const customRes = inspectInstalledMel({
      configuredExecutablePath: customBin,
      env: { HOME: customHome, PATH: "/usr/bin:/bin" },
      homeDir: customHome,
      requiredVersion: "0.13.0",
      bundledPayload: payload,
    });
    expect(customRes.installSource).toBe("custom");
    expect(customRes.canAutoInstall).toBe(false);

    // External non-uv binary on PATH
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
    expect(extRes.installSource).toBe("external");
    expect(extRes.canAutoInstall).toBe(false);
  });

  it("Fix 2 & F200: handles a slow 6s mel --version non-blockingly, caches unchanged binaries, and invalidates on change", async () => {
    const tmpHome = makeTempDir("mel-pr4b-slow-");
    const cacheDir = makeTempDir("mel-pr4b-cache-");
    const payloadDir = makeTempDir("mel-pr4b-payload-");
    const payload = makeBundledPayload({
      dir: payloadDir,
      version: "0.13.0",
      uvScriptBody: makeFakeUvScript({ installVersion: "0.13.0" }),
    });
    const { melBin, toolDir } = makeFakeUvToolInstall({
      homeDir: tmpHome,
      version: "0.12.0",
      versionDelaySec: 6,
    });

    // Verify event loop stays responsive (timers tick) while probing a 6s mel!
    let ticks = 0;
    const ticker = setInterval(() => {
      ticks += 1;
    }, 100);
    let res;
    try {
      res = await inspectInstalledMelAsync({
        configuredExecutablePath: "",
        env: { HOME: tmpHome, PATH: "/usr/bin:/bin" },
        homeDir: tmpHome,
        requiredVersion: "0.13.0",
        bundledPayload: payload,
        cacheDir,
      });
    } finally {
      clearInterval(ticker);
    }

    expect(ticks).toBeGreaterThan(5);
    expect(res.status).toBe("outdated");
    expect(res.installedVersion).toBe("0.12.0");
    expect(res.canAutoInstall).toBe(true);

    // Second probe on unchanged file MUST return instantly from cache (< 250ms, not 6s!).
    const t0 = Date.now();
    const cachedProbe = await probeMelVersionAsync(
      melBin,
      { HOME: tmpHome, PATH: "/usr/bin:/bin" },
      { cacheDir },
    );
    expect(Date.now() - t0).toBeLessThan(1_000);
    expect(cachedProbe.version).toBe("0.12.0");
    expect(cachedProbe.fromCache).toBe(true);

    // Updating the binary changes mtime/size -> cache invalidates and re-probes cleanly!
    const realMel = path.join(toolDir, "bin", "mel");
    writeExecutableScript(
      realMel,
      '#!/bin/sh\nif [ "$1" = "--version" ]; then echo "mel, version 0.13.0"; exit 0; fi\n# updated\n',
    );
    const updatedProbe = await probeMelVersionAsync(
      melBin,
      { HOME: tmpHome, PATH: "/usr/bin:/bin" },
      { cacheDir },
    );
    expect(updatedProbe.version).toBe("0.13.0");
    expect(updatedProbe.fromCache).toBe(false);
  }, 15_000);

  it("Fix 2: never starts old Mel when version cannot be read; shows clear screen with Retry and Show Logs", async () => {
    const tmpHome = makeTempDir("mel-pr4b-unknown-");
    const userDataDir = makeTempDir("mel-pr4b-ud-");
    const workspace = makeTempDir("mel-pr4b-ws-");
    makeFakeUvToolInstall({
      homeDir: tmpHome,
      version: "0.12.0",
      versionOutputOverride: "garbled output without semver",
    });

    const win = new FakeWindow();
    const fakeLauncher = makeFakeLauncher();
    const logger = new DesktopLogger({ sink: () => {} });

    const controller = new DesktopAppController({
      launcher: fakeLauncher.launcher,
      logger,
      userDataDir,
      homeDir: tmpHome,
      configuredWorkspace: workspace,
      notificationPollIntervalMs: 0,
      inspectMel: () =>
        inspectInstalledMelAsync({
          configuredExecutablePath: "",
          env: { HOME: tmpHome, PATH: "/usr/bin:/bin" },
          homeDir: tmpHome,
          requiredVersion: "0.13.0",
        }),
      requestSingleInstanceLock: () => true,
      createWindow: () => win,
      openExternal: () => {},
      quitApp: () => {},
    });

    await controller.onAppReady();
    expect(fakeLauncher.startCalls).toBe(0);
    const html = win.getDecodedHtml();
    expect(html).toContain("Could not check Mel version");
    expect(html).toContain("mel-action://retry");
    expect(html).toContain("mel-action://show-logs");
  });

  it("Fix 3: detects running Mel processes and fails closed when ps fails", () => {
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

    // Fail-closed when ps fails!
    const failedPs = findRunningMelProcessesSafe({
      uvDirs,
      listProcessesFn: () => ({ ok: false, error: "ps exited with code 1" }),
    });
    expect(failedPs.ok).toBe(false);
  });
});

describe("M46 PR 4B: safe two-phase install, Fix 3, F195, F196, F198", () => {
  it("F196: does not set UV_CACHE_DIR to ~/Library/Caches/uv when unset, and preserves ~/.maverick chats on upgrade", async () => {
    const tmpHome = makeTempDir("mel-pr4b-upgrade-");
    const payloadDir = makeTempDir("mel-pr4b-payload-");
    const envRecordPath = path.join(tmpHome, "uv-env.txt");
    const { melBin, uvDirs } = makeFakeUvToolInstall({ homeDir: tmpHome, version: "0.12.0" });
    expect(uvDirs.cacheDir).toBeNull();

    const maverickDir = path.join(tmpHome, ".maverick");
    fs.mkdirSync(maverickDir, { recursive: true });
    fs.writeFileSync(path.join(maverickDir, "sessions.db"), "existing-chats-db");

    const payload = makeBundledPayload({
      dir: payloadDir,
      version: "0.13.0",
      uvScriptBody: makeFakeUvScript({
        installVersion: "0.13.0",
        recordEnvPath: envRecordPath,
      }),
    });
    const logger = new DesktopLogger({ sink: () => {} });

    const outcome = await startMelInstall({
      payload,
      uvDirs,
      env: { HOME: tmpHome, PATH: "/usr/bin:/bin" },
      logger,
      checkRunningProcessesFn: () => [],
    }).promise;

    expect(outcome.ok).toBe(true);
    expect(outcome.installedVersion).toBe("0.13.0");
    // UV_CACHE_DIR must NOT have been set (bundled uv uses its own default ~/.cache/uv).
    expect(fs.readFileSync(envRecordPath, "utf-8").trim()).toBe("UV_CACHE_DIR=<UNSET>");
    expect(fs.existsSync(path.join(tmpHome, "Library", "Caches", "uv"))).toBe(false);

    const verRes = childProcess.spawnSync(melBin, ["--version"], { encoding: "utf-8" });
    expect(verRes.stdout).toContain("0.13.0");
    expect(fs.readFileSync(path.join(maverickDir, "sessions.db"), "utf-8")).toBe(
      "existing-chats-db",
    );
  });

  it("Fix 3: re-checks running Mel right before Phase 2 swap (catches Mel started during Phase 1) and refuses when ps fails", async () => {
    const tmpHome = makeTempDir("mel-pr4b-race-");
    const payloadDir = makeTempDir("mel-pr4b-payload-");
    const phase1Marker = path.join(tmpHome, "phase1-ran.txt");
    const { melBin, uvDirs } = makeFakeUvToolInstall({ homeDir: tmpHome, version: "0.12.0" });
    const payload = makeBundledPayload({
      dir: payloadDir,
      version: "0.13.0",
      uvScriptBody: makeFakeUvScript({
        installVersion: "0.13.0",
        phase1MarkerPath: phase1Marker,
      }),
    });
    const logger = new DesktopLogger({ sink: () => {} });

    // 1. Nothing running before Phase 1, then another Mel starts during Phase 1!
    let checks = 0;
    const raceOutcome = await startMelInstall({
      payload,
      uvDirs,
      env: { HOME: tmpHome, PATH: "/usr/bin:/bin" },
      logger,
      checkRunningProcessesFn: () => {
        checks += 1;
        if (checks === 1) return [];
        // Phase 1 already ran; now a Mel process is active before swap!
        expect(fs.existsSync(phase1Marker)).toBe(true);
        return [{ pid: 8888, command: "mel --serve" }];
      },
    }).promise;

    expect(checks).toBe(2);
    expect(raceOutcome.ok).toBe(false);
    expect(raceOutcome.failureCode).toBe("mel_running");
    const verAfterRace = childProcess.spawnSync(melBin, ["--version"], { encoding: "utf-8" });
    expect(verAfterRace.stdout).toContain("0.12.0");

    // 2. When ps check itself fails, refuse to update!
    const psFailOutcome = await startMelInstall({
      payload,
      uvDirs,
      env: { HOME: tmpHome, PATH: "/usr/bin:/bin" },
      logger,
      checkRunningProcessesFn: () => ({ ok: false, error: "ps failed: EPERM" }),
    }).promise;
    expect(psFailOutcome.ok).toBe(false);
    expect(psFailOutcome.failureCode).toBe("mel_running");
    expect(psFailOutcome.detail).toContain("ps failed");
  });

  it("F195: when there was NO earlier Mel, a failed or cancelled Phase 2 removes everything it created so Retry offers Install again", async () => {
    for (const mode of ["partial_then_fail", "partial_then_sleep"] as const) {
      const tmpHome = makeTempDir(`mel-pr4b-f195-${mode}-`);
      const payloadDir = makeTempDir("mel-pr4b-payload-");
      const uvDirs = resolveUvDirs({}, tmpHome);
      const payload = makeBundledPayload({
        dir: payloadDir,
        version: "0.13.0",
        uvScriptBody: makeFakeUvScript({
          installVersion: "0.13.0",
          phase1Behavior: "succeed",
          phase2Behavior: mode,
        }),
      });
      const logger = new DesktopLogger({ sink: () => {} });

      const handle = startMelInstall({
        payload,
        uvDirs,
        env: { HOME: tmpHome, PATH: "/usr/bin:/bin" },
        logger,
        checkRunningProcessesFn: () => [],
        onProgress: (ev) => {
          if (mode === "partial_then_sleep" && ev.stage === "installing" && ev.detail.includes("partial")) {
            handle.cancel();
          }
        },
      });

      const outcome = await handle.promise;
      expect(outcome.ok, mode).toBe(false);

      // Nothing partial may remain in UV_TOOL_DIR or UV_TOOL_BIN_DIR!
      expect(fs.existsSync(path.join(uvDirs.toolDir, "maverick-harness")), mode).toBe(false);
      expect(fs.existsSync(path.join(uvDirs.toolBinDir, "mel")), mode).toBe(false);

      // Re-inspecting sees "missing" and offers Install again!
      const reinspect = await inspectInstalledMelAsync({
        configuredExecutablePath: "",
        env: { HOME: tmpHome, PATH: "/usr/bin:/bin" },
        homeDir: tmpHome,
        requiredVersion: "0.13.0",
        bundledPayload: payload,
      });
      expect(reinspect.status, mode).toBe("missing");
      expect(reinspect.canAutoInstall, mode).toBe(true);
      expect(reinspect.mode, mode).toBe("install");
    }
  });

  it("F198: restores leftover backup when mel is missing, and deletes leftover backups/staging dirs when mel exists", () => {
    // Case 1: mel is missing, leftover backup + staging exist -> restores backup and cleans staging!
    const home1 = makeTempDir("mel-pr4b-f198-restore-");
    const uv1 = resolveUvDirs({}, home1);
    const bakTool = path.join(uv1.toolDir, ".maverick-harness.bak-1234");
    const bakMel = path.join(uv1.toolBinDir, ".mel.bak-1234");
    const stageDir = path.join(uv1.toolDir, ".mel-install-stage-1234");
    writeExecutableScript(
      path.join(bakTool, "bin", "mel"),
      '#!/bin/sh\necho "mel, version 0.12.0"\n',
    );
    fs.mkdirSync(uv1.toolBinDir, { recursive: true });
    fs.symlinkSync(path.join(uv1.toolDir, "maverick-harness", "bin", "mel"), bakMel);
    fs.mkdirSync(stageDir, { recursive: true });

    const r1 = recoverOrCleanupLeftoverInstallArtifacts(uv1);
    expect(r1.restored).toBe(true);
    expect(fs.existsSync(stageDir)).toBe(false);
    expect(fs.existsSync(bakTool)).toBe(false);
    expect(fs.existsSync(path.join(uv1.toolBinDir, "mel"))).toBe(true);
    const ver1 = childProcess.spawnSync(path.join(uv1.toolBinDir, "mel"), ["--version"], {
      encoding: "utf-8",
    });
    expect(ver1.stdout).toContain("0.12.0");

    // Case 2: mel ALREADY exists, leftover backups & staging exist -> deletes leftovers, keeps mel!
    const home2 = makeTempDir("mel-pr4b-f198-clean-");
    const { melBin, uvDirs: uv2 } = makeFakeUvToolInstall({ homeDir: home2, version: "0.13.0" });
    const oldBakTool = path.join(uv2.toolDir, ".maverick-harness.bak-9999");
    const oldBakMel = path.join(uv2.toolBinDir, ".mel.bak-9999");
    const oldStage = path.join(uv2.toolDir, ".mel-install-stage-9999");
    fs.mkdirSync(oldBakTool, { recursive: true });
    fs.writeFileSync(oldBakMel, "old");
    fs.mkdirSync(oldStage, { recursive: true });

    const r2 = recoverOrCleanupLeftoverInstallArtifacts(uv2);
    expect(r2.restored).toBe(false);
    expect(fs.existsSync(oldBakTool)).toBe(false);
    expect(fs.existsSync(oldBakMel)).toBe(false);
    expect(fs.existsSync(oldStage)).toBe(false);
    const ver2 = childProcess.spawnSync(melBin, ["--version"], { encoding: "utf-8" });
    expect(ver2.stdout).toContain("0.13.0");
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

      const verRes = childProcess.spawnSync(melBin, ["--version"], { encoding: "utf-8" });
      expect(verRes.status, c.name).toBe(0);
      expect(verRes.stdout, c.name).toContain("0.12.0");
    }
  });

  it("Fix 1 (PR #138 check 2): rollback NEVER deletes an existing Mel when moving the tool folder or mel command fails", async () => {
    const payloadDir = makeTempDir("mel-pr4b-payload-");
    const payload = makeBundledPayload({
      dir: payloadDir,
      version: "0.13.0",
      uvScriptBody: makeFakeUvScript({ installVersion: "0.13.0" }),
    });
    const logger = new DesktopLogger({ sink: () => {} });

    // Case A: macOS real `chflags uchg` makes renaming the tool folder fail (EPERM).
    if (process.platform === "darwin") {
      const uchgHome = makeTempDir("mel-pr4b-uchg-");
      const { melBin, toolDir, uvDirs } = makeFakeUvToolInstall({
        homeDir: uchgHome,
        version: "0.12.0",
      });
      childProcess.execFileSync("chflags", ["uchg", toolDir]);
      try {
        const outcome = await startMelInstall({
          payload,
          uvDirs,
          env: { HOME: uchgHome, PATH: "/usr/bin:/bin" },
          logger,
          checkRunningProcessesFn: () => [],
        }).promise;
        expect(outcome.ok).toBe(false);
        // Neither the tool folder nor the mel command may have been deleted!
        expect(fs.existsSync(melBin)).toBe(true);
        const verRes = childProcess.spawnSync(melBin, ["--version"], { encoding: "utf-8" });
        expect(verRes.status).toBe(0);
        expect(verRes.stdout).toContain("0.12.0");
      } finally {
        childProcess.execFileSync("chflags", ["nouchg", toolDir]);
      }
    }

    // Case B: moving the `mel` command fails AFTER the tool folder was already moved to backup.
    const binFailHome = makeTempDir("mel-pr4b-binfail-");
    const { melBin, uvDirs } = makeFakeUvToolInstall({
      homeDir: binFailHome,
      version: "0.12.0",
    });
    const outcome = await startMelInstall({
      payload,
      uvDirs,
      env: { HOME: binFailHome, PATH: "/usr/bin:/bin" },
      logger,
      checkRunningProcessesFn: () => [],
      renameSyncFn: (src, dst) => {
        if (String(src) === melBin) {
          const err = new Error("EPERM: operation not permitted") as NodeJS.ErrnoException;
          err.code = "EPERM";
          throw err;
        }
        fs.renameSync(src, dst);
      },
    }).promise;

    expect(outcome.ok).toBe(false);
    expect(fs.existsSync(melBin)).toBe(true);
    const verRes = childProcess.spawnSync(melBin, ["--version"], { encoding: "utf-8" });
    expect(verRes.status).toBe(0);
    expect(verRes.stdout).toContain("0.12.0");
  });

  it("F202: after SIGKILL during swap with bundled uv still writing, immediate reopen stops leftover uv and restores old mel cleanly", async () => {
    const tmpHome = makeTempDir("mel-pr4b-f202-");
    const { melBin, toolDir, uvDirs } = makeFakeUvToolInstall({
      homeDir: tmpHome,
      version: "0.12.0",
    });
    const logger = new DesktopLogger({ sink: () => {} });

    // Simulate Phase 2 swap mid-flight: old mel moved to .bak, and a lingering bundled `uv`
    // keeps writing files into `maverick-harness` even after the app is SIGKILL'd!
    const nonce = "f202-test";
    const bakTool = path.join(uvDirs.toolDir, `.maverick-harness.bak-${nonce}`);
    const bakMel = path.join(uvDirs.toolBinDir, `.mel.bak-${nonce}`);
    fs.renameSync(toolDir, bakTool);
    fs.renameSync(melBin, bakMel);

    const fakeUvBin = path.join(tmpHome, "installer", "uv");
    writeExecutableScript(
      fakeUvBin,
      `#!/bin/sh
# Keep writing into the live tool folder to simulate a lingering uv after SIGKILL!
i=0
while [ "$i" -lt 200 ]; do
  mkdir -p ${JSON.stringify(path.join(toolDir, "partial"))}
  echo "writing-$i" > ${JSON.stringify(path.join(toolDir, "partial", "chunk.txt"))}
  i=$((i + 1))
  sleep 0.02
done
`,
    );

    const lingeringUv = childProcess.spawn(
      fakeUvBin,
      ["tool", "install", "--offline", "maverick_harness-0.13.0-py3-none-any.whl"],
      { stdio: "ignore" },
    );
    try {
      expect(lingeringUv.pid).toBeGreaterThan(0);
      fs.writeFileSync(
        path.join(uvDirs.toolDir, ".mel-install-uv.pid"),
        JSON.stringify({ pid: lingeringUv.pid, startedAt: Date.now() }),
      );
      // Let the lingering uv write at least one file into `maverick-harness` so a naive
      // rename without stopping uv would hit ENOTEMPTY.
      const deadline = Date.now() + 2_000;
      while (
        !fs.existsSync(path.join(toolDir, "partial", "chunk.txt")) &&
        Date.now() < deadline
      ) {
        await new Promise((r) => setTimeout(r, 20));
      }
      expect(fs.existsSync(path.join(toolDir, "partial", "chunk.txt"))).toBe(true);

      // Immediate reopen runs async recovery -> stops lingering uv, restores backup cleanly!
      const recovery = await recoverOrCleanupLeftoverInstallArtifactsAsync(uvDirs, logger);
      expect(recovery.stoppedPids).toContain(lingeringUv.pid);
      expect(recovery.restored).toBe(true);
      expect(fs.existsSync(bakTool)).toBe(false);
      expect(fs.existsSync(bakMel)).toBe(false);

      const verRes = childProcess.spawnSync(melBin, ["--version"], { encoding: "utf-8" });
      expect(verRes.status).toBe(0);
      expect(verRes.stdout).toContain("0.12.0");

      // Also verify DesktopAppController retries restore on Retry (not only on first start)!
      const userDataDir = makeTempDir("mel-pr4b-f202-ud-");
      const workspace = makeTempDir("mel-pr4b-f202-ws-");
      const payloadDir = makeTempDir("mel-pr4b-f202-payload-");
      const payload = makeBundledPayload({
        dir: payloadDir,
        version: "0.13.0",
        uvScriptBody: makeFakeUvScript({ installVersion: "0.13.0" }),
      });
      const win = new FakeWindow();
      const fakeLauncher = makeFakeLauncher();
      const controller = new DesktopAppController({
        launcher: fakeLauncher.launcher,
        logger,
        userDataDir,
        homeDir: tmpHome,
        configuredWorkspace: workspace,
        installerEnv: { HOME: tmpHome, PATH: "/usr/bin:/bin" },
        notificationPollIntervalMs: 0,
        inspectMel: () =>
          inspectInstalledMelAsync({
            configuredExecutablePath: "",
            env: { HOME: tmpHome, PATH: "/usr/bin:/bin" },
            homeDir: tmpHome,
            requiredVersion: "0.13.0",
            bundledPayload: payload,
          }),
        requestSingleInstanceLock: () => true,
        createWindow: () => win,
        openExternal: () => {},
        quitApp: () => {},
      });
      await controller.onAppReady();
      // Now simulate another interrupted swap leaving backups behind while mel is missing:
      fs.renameSync(toolDir, bakTool);
      fs.renameSync(melBin, bakMel);
      expect(fs.existsSync(melBin)).toBe(false);
      await controller.retryStart();
      expect(fs.existsSync(melBin)).toBe(true);
      expect(win.getDecodedHtml()).toContain("Update Mel to 0.13.0");
    } finally {
      if (lingeringUv.exitCode === null) {
        try {
          lingeringUv.kill("SIGKILL");
        } catch {
          // ignore
        }
      }
    }
  });

  it("F203: opening the app in another HOME never stops an in-progress bundled uv install in the first HOME", async () => {
    const homeA = makeTempDir("mel-f203-homeA-");
    const homeB = makeTempDir("mel-f203-homeB-");
    const userDataB = makeTempDir("mel-f203-udB-");
    const workspaceB = makeTempDir("mel-f203-wsB-");
    const payloadParent = makeTempDir("mel-f203-bundle-");
    // Place fake uv at `.../installer/uv` to mirror Mel.app/Contents/Resources/installer/uv.
    const payloadDir = path.join(payloadParent, "installer");
    const phase2StartedMarker = path.join(homeA, "phase2-started.txt");

    const uvScript = `#!/bin/sh
set -e
IS_OFFLINE=0
for arg in "$@"; do
  if [ "$arg" = "--offline" ]; then
    IS_OFFLINE=1
  fi
done
if [ "$IS_OFFLINE" = "1" ]; then
  echo "started" > ${JSON.stringify(phase2StartedMarker)}
  sleep 0.6
fi
TOOL_ROOT="$UV_TOOL_DIR/maverick-harness"
mkdir -p "$TOOL_ROOT/bin" "$UV_TOOL_BIN_DIR"
cat > "$TOOL_ROOT/bin/mel" <<'MEL'
#!/bin/sh
if [ "$1" = "--version" ]; then
  echo "mel, version 0.13.0"
  exit 0
fi
exit 0
MEL
chmod +x "$TOOL_ROOT/bin/mel"
cat > "$TOOL_ROOT/uv-receipt.toml" <<RECEIPT
[tool]
requirements = [{ name = "maverick-harness", path = "/Applications/Mel.app/Contents/Resources/installer/maverick_harness-0.13.0-py3-none-any.whl" }]
entrypoints = [
    { name = "mel", install-path = "$UV_TOOL_BIN_DIR/mel", from = "maverick-harness" },
]
RECEIPT
ln -sf "$TOOL_ROOT/bin/mel" "$UV_TOOL_BIN_DIR/mel"
`;

    const payload = makeBundledPayload({
      dir: payloadDir,
      version: "0.13.0",
      uvScriptBody: uvScript,
    });
    const uvDirsA = resolveUvDirs({}, homeA);
    const loggerA = new DesktopLogger({ sink: () => {} });

    // 1. Start an install in homeA.
    const installA = startMelInstall({
      payload,
      uvDirs: uvDirsA,
      env: { HOME: homeA, PATH: "/usr/bin:/bin" },
      logger: loggerA,
      checkRunningProcessesFn: () => [],
    });

    // 2. Wait until homeA's bundled `installer/uv` is mid-Phase-2 swap.
    const deadline = Date.now() + 5_000;
    while (!fs.existsSync(phase2StartedMarker) && Date.now() < deadline) {
      await new Promise((r) => setTimeout(r, 20));
    }
    expect(fs.existsSync(phase2StartedMarker)).toBe(true);

    // 3. Open the app in homeB while homeA's bundled `installer/uv` is still running.
    const winB = new FakeWindow();
    const fakeLauncherB = makeFakeLauncher();
    const loggerB = new DesktopLogger({ sink: () => {} });
    const controllerB = new DesktopAppController({
      launcher: fakeLauncherB.launcher,
      logger: loggerB,
      userDataDir: userDataB,
      homeDir: homeB,
      configuredWorkspace: workspaceB,
      installerEnv: { HOME: homeB, PATH: "/usr/bin:/bin" },
      notificationPollIntervalMs: 0,
      inspectMel: () =>
        inspectInstalledMelAsync({
          configuredExecutablePath: "",
          env: { HOME: homeB, PATH: "/usr/bin:/bin" },
          homeDir: homeB,
          requiredVersion: "0.13.0",
          bundledPayload: payload,
        }),
      requestSingleInstanceLock: () => true,
      createWindow: () => winB,
      openExternal: () => {},
      quitApp: () => {},
    });

    await controllerB.onAppReady();

    // 4. homeA's install MUST NOT have been stopped by homeB and must finish cleanly!
    const outcomeA = await installA.promise;
    expect(outcomeA.ok).toBe(true);
    expect(outcomeA.installedVersion).toBe("0.13.0");
    const verA = childProcess.spawnSync(path.join(uvDirsA.toolBinDir, "mel"), ["--version"], {
      encoding: "utf-8",
    });
    expect(verA.status).toBe(0);
    expect(verA.stdout).toContain("0.13.0");
  });
});

describe("M46 PR 4B: DesktopAppController install UX, security, F197, F199, F201 & Check for Updates", () => {
  it("shows pre-install disclosure, logs button press (F201), installs on click, blocks chat page, and opens Releases", async () => {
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
        inspectInstalledMelAsync({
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

    expect(fakeLauncher.startCalls).toBe(0);
    expect(openExternal).not.toHaveBeenCalled();
    const preHtml = win.getDecodedHtml();
    expect(preHtml).toContain("Install Mel 0.13.0");
    expect(preHtml).toContain("mel-action://install-mel");
    expect(preHtml).toContain("mel-action://show-logs");

    const prevented = win.simulateNavigate("mel-action://install-mel");
    expect(prevented).toBe(true);
    await vi.waitFor(() => {
      expect(fakeLauncher.startCalls).toBe(1);
    }, { timeout: 5_000 });
    expect(installInvocations).toBe(1);
    expect(win.getURL()).toMatch(/^http:\/\/127\.0\.0\.1:41234\//);

    // F201: Button press starting the install was logged!
    expect(
      logger.getEntries().some((e) => e.message.includes("User pressed Install button")),
    ).toBe(true);

    // SECURITY: Chat page MUST NEVER start an install!
    expect(win.simulateNavigate("mel-action://install-mel")).toBe(true);
    expect(win.simulateWindowOpen("mel-action://install-mel")).toBe("deny");
    expect(installInvocations).toBe(1);
    expect(
      logger.getEntries().some((e) => e.message.includes("Blocked internal action link from untrusted page")),
    ).toBe(true);

    await controller.checkForUpdates();
    expect(openExternal).toHaveBeenCalledTimes(1);
    expect(openExternal).toHaveBeenCalledWith(MEL_RELEASES_URL);
  });

  it("F197 & F199: reopening window during install shows progress + Cancel, and SIGTERM cancels install & exits cleanly", async () => {
    const tmpHome = makeTempDir("mel-pr4b-f197-home-");
    const userDataDir = makeTempDir("mel-pr4b-f197-ud-");
    const workspace = makeTempDir("mel-pr4b-f197-ws-");
    const payloadDir = makeTempDir("mel-pr4b-f197-payload-");
    const payload = makeBundledPayload({
      dir: payloadDir,
      version: "0.13.0",
      uvScriptBody: makeFakeUvScript({
        installVersion: "0.13.0",
        phase1Behavior: "sleep_for_cancel",
      }),
    });

    const windows: FakeWindow[] = [];
    const fakeLauncher = makeFakeLauncher();
    const logger = new DesktopLogger({ sink: () => {} });
    const confirmQuit = vi.fn(async () => false);

    const controller = new DesktopAppController({
      launcher: fakeLauncher.launcher,
      logger,
      userDataDir,
      homeDir: tmpHome,
      configuredWorkspace: workspace,
      notificationPollIntervalMs: 0,
      confirmQuitWithActiveTasks: confirmQuit,
      inspectMel: () =>
        inspectInstalledMelAsync({
          configuredExecutablePath: "",
          env: { HOME: tmpHome, PATH: "/usr/bin:/bin" },
          homeDir: tmpHome,
          requiredVersion: "0.13.0",
          bundledPayload: payload,
        }),
      checkRunningMelProcessesFn: () => [],
      requestSingleInstanceLock: () => true,
      createWindow: () => {
        const w = new FakeWindow();
        windows.push(w);
        return w;
      },
      openExternal: () => {},
      quitApp: () => {},
    });

    await controller.onAppReady();
    const win1 = windows[0]!;
    win1.simulateNavigate("mel-action://install-mel");

    await vi.waitFor(() => {
      expect(controller.isInstallInProgress()).toBe(true);
      expect(win1.getDecodedHtml()).toContain("mel-action://cancel-install");
    });

    // F197: Close window mid-install and reopen via Dock activate -> MUST show progress & Cancel!
    win1.simulateClose();
    controller.handleActivate();
    const win2 = windows[1]!;
    expect(win2).toBeDefined();
    const reopenedHtml = win2.getDecodedHtml();
    expect(reopenedHtml).toContain("mel-action://cancel-install");
    expect(reopenedHtml).toContain("Cancel");
    expect(reopenedHtml).not.toContain("mel-action://install-mel");

    // F199: SIGTERM cancels the active install cleanly without showing any dialog!
    await controller.handleTerminationSignal("SIGTERM");
    expect(controller.isInstallInProgress()).toBe(false);
    expect(confirmQuit).not.toHaveBeenCalled();
    expect(fakeLauncher.stopCalls).toBeGreaterThanOrEqual(1);
  });

  it("retries cleanly after another Mel server blocks an update and logs each Update press (F201)", async () => {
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
        inspectInstalledMelAsync({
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

    win.simulateNavigate("mel-action://install-mel");
    await vi.waitFor(() => {
      expect(win.getDecodedHtml()).toContain("Close other Mel windows first");
    });
    expect(fakeLauncher.startCalls).toBe(0);

    otherServerRunning = false;
    win.simulateNavigate("mel-action://retry");
    await vi.waitFor(() => {
      expect(win.getDecodedHtml()).toContain("mel-action://install-mel");
    });
    win.simulateNavigate("mel-action://install-mel");
    await vi.waitFor(() => {
      expect(fakeLauncher.startCalls).toBe(1);
    }, { timeout: 5_000 });

    // F201: Both Update button presses were logged!
    const updatePressLogs = logger
      .getEntries()
      .filter((e) => e.message.includes("User pressed Update button"));
    expect(updatePressLogs.length).toBe(2);
  });
});
