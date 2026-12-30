import * as childProcess from "node:child_process";
import * as crypto from "node:crypto";
import * as fs from "node:fs";
import * as http from "node:http";
import * as os from "node:os";
import * as path from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";

import { MelServerLauncher, type SimpleHealthClient } from "../../shared/mel-launcher";
import {
  DesktopAppController,
  type ManagedUpdateWindow,
  type ManagedWindow,
} from "../src/appController";
import { DesktopLogger } from "../src/logger";
import { STARTING_PAGE_DATA_PREFIX } from "../src/security";
import {
  checkForMelUpdate,
  compareMacOSVersion,
  resolveUpdateFeedConfig,
} from "../src/updateChecker";
import {
  buildRollbackHelperScript,
  buildSwapHelperScript,
  checkFreeSpaceForUpdate,
  EXPECTED_APP_BUNDLE_ID,
  extractZipWithDittoAsync,
  incomingAppPathForPending,
  inspectAppInstallLocation,
  loadPendingUpdate,
  pendingUpdateFilePath,
  reconcilePendingUpdateOnStartup,
  requiredFreeBytesForUpdate,
  savePendingUpdate,
  spawnRollbackHelper,
  spawnSwapHelper,
  startDownloadAndVerifyUpdate,
  updatesRootDir,
  verifyExtractedAppBundle,
  verifyExtractedAppBundleAsync,
  writeBootAck,
  type PendingUpdateState,
} from "../src/updateInstaller";
import { signUpdateManifest, UPDATE_MANIFEST_FILENAME } from "../src/updateSigning";
import { buildUpdateWindowDataUrl } from "../src/updateWindowPage";
import { buildStartingPageDataUrl } from "../src/startingPage";
import {
  isTransientStartingSpinnerUrl,
  presentWarningDialogAttachedToMainWindow,
  type WarningDialogOptions,
  type WarningParentWindowLike,
} from "../src/warningDialog";

const desktopDir = path.resolve(__dirname, "..");
const tempDirs: string[] = [];

function makeTempDir(prefix: string): string {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), prefix));
  tempDirs.push(dir);
  return dir;
}

function generateKeypair() {
  const { publicKey, privateKey } = crypto.generateKeyPairSync("ed25519");
  return {
    publicKeyPem: publicKey.export({ type: "spki", format: "pem" }).toString(),
    privateKeyPem: privateKey.export({ type: "pkcs8", format: "pem" }).toString(),
  };
}

function decodeDataUrl(url: string): string {
  if (!url.startsWith(STARTING_PAGE_DATA_PREFIX)) return url;
  return decodeURIComponent(url.slice(STARTING_PAGE_DATA_PREFIX.length));
}

function readLinesIfPresent(filePath: string): string[] {
  try {
    return fs.readFileSync(filePath, "utf-8").trim().split("\n").filter(Boolean);
  } catch {
    return [];
  }
}

function sha256Buffer(buf: Buffer): string {
  return crypto.createHash("sha256").update(buf).digest("hex");
}

async function startHttpServer(
  handler: (req: http.IncomingMessage, res: http.ServerResponse) => void,
): Promise<{ baseUrl: string; close: () => Promise<void> }> {
  const sockets = new Set<import("node:net").Socket>();
  const server = http.createServer(handler);
  server.on("connection", (sock) => {
    sockets.add(sock);
    sock.on("close", () => sockets.delete(sock));
  });
  await new Promise<void>((resolve, reject) => {
    server.once("error", reject);
    server.listen(0, "127.0.0.1", () => resolve());
  });
  const addr = server.address();
  if (!addr || typeof addr === "string") throw new Error("Expected TCP address");
  return {
    baseUrl: `http://127.0.0.1:${addr.port}`,
    close: async () => {
      for (const s of sockets) s.destroy();
      await new Promise<void>((resolve) => server.close(() => resolve()));
    },
  };
}

class FakeMainWindow implements ManagedWindow {
  urls: string[] = [];
  destroyed = false;
  willNavigateCb: ((url: string, preventDefault: () => void) => void) | null = null;
  windowOpenCb: ((url: string) => "deny") | null = null;

  loadURL(url: string): void {
    this.urls.push(url);
  }
  getURL(): string {
    return this.urls[this.urls.length - 1] ?? "";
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
    this.willNavigateCb = cb;
  }
  setWindowOpenHandler(handler: (url: string) => "deny"): void {
    this.windowOpenCb = handler;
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
    this.willNavigateCb?.(url, () => {
      prevented = true;
    });
    return prevented;
  }
  lastDecodedHtml(): string {
    return decodeDataUrl(this.getURL());
  }
}

class FakeUpdateWindow implements ManagedUpdateWindow {
  urls: string[] = [];
  destroyed = false;
  willNavigateCb: ((url: string, preventDefault: () => void) => void) | null = null;
  windowOpenCb: ((url: string) => "deny") | null = null;
  closedCb: (() => void) | null = null;

  loadURL(url: string): void {
    this.urls.push(url);
  }
  getURL(): string {
    return this.urls[this.urls.length - 1] ?? "";
  }
  show(): void {}
  focus(): void {}
  close(): void {
    this.destroyed = true;
    this.closedCb?.();
  }
  isDestroyed(): boolean {
    return this.destroyed;
  }
  onClosed(cb: () => void): void {
    this.closedCb = cb;
  }
  onWillNavigate(cb: (url: string, preventDefault: () => void) => void): void {
    this.willNavigateCb = cb;
  }
  setWindowOpenHandler(handler: (url: string) => "deny"): void {
    this.windowOpenCb = handler;
  }
  simulateNavigate(url: string): boolean {
    let prevented = false;
    this.willNavigateCb?.(url, () => {
      prevented = true;
    });
    return prevented;
  }
  lastDecodedHtml(): string {
    return decodeDataUrl(this.getURL());
  }
}

function makeFakeLauncher(opts?: {
  state?: "idle" | "ready";
  pid?: number | null;
  activeTurns?: number;
  stopSpy?: () => void;
}) {
  let state = opts?.state ?? "ready";
  return {
    onStateChange: () => () => {},
    setTurnActiveChecker: () => {},
    getState: () => ({
      state,
      baseUrl: state === "ready" ? "http://127.0.0.1:45678" : null,
      error: null,
      errorKind: null,
      pid: opts?.pid === undefined ? 9999 : opts.pid,
    }),
    getToken: () => "tok-secret",
    getLastHealth: () => ({ ok: true, active_turns: opts?.activeTurns ?? 0 }),
    start: async () => {
      state = "ready";
      return "http://127.0.0.1:45678";
    },
    stop: async () => {
      opts?.stopSpy?.();
      state = "idle";
    },
    restart: async () => "http://127.0.0.1:45678",
  } as unknown as MelServerLauncher<SimpleHealthClient>;
}

/**
 * Create a tiny real macOS `.app` bundle (with real Info.plist, real executable, and
 * optional ad-hoc `codesign`) for verification tests on macOS.
 */
function makeMinimalMacAppBundle(options: {
  parentDir: string;
  bundleId?: string;
  executable?: string;
  version: string;
  sign?: boolean;
  tamperAfterSign?: boolean;
}): string {
  const appPath = path.join(options.parentDir, "Mel.app");
  const macosDir = path.join(appPath, "Contents", "MacOS");
  fs.mkdirSync(macosDir, { recursive: true });
  const execName = options.executable ?? "Mel";
  const execPath = path.join(macosDir, execName);
  fs.writeFileSync(execPath, "#!/bin/sh\nexit 0\n", { mode: 0o755 });
  const plistPath = path.join(appPath, "Contents", "Info.plist");
  fs.writeFileSync(
    plistPath,
    `<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleName</key><string>Mel</string>
  <key>CFBundleIdentifier</key><string>${options.bundleId ?? EXPECTED_APP_BUNDLE_ID}</string>
  <key>CFBundleExecutable</key><string>${execName}</string>
  <key>CFBundleShortVersionString</key><string>${options.version}</string>
  <key>CFBundleVersion</key><string>${options.version}</string>
  <key>CFBundlePackageType</key><string>APPL</string>
</dict>
</plist>
`,
    "utf-8",
  );
  if (options.sign !== false && process.platform === "darwin") {
    childProcess.execFileSync("codesign", ["--force", "--deep", "--sign", "-", appPath], {
      stdio: "pipe",
    });
    if (options.tamperAfterSign) {
      fs.appendFileSync(execPath, "\n# tampered\n");
    }
  }
  return appPath;
}

afterEach(() => {
  while (tempDirs.length > 0) {
    const dir = tempDirs.pop()!;
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

describe("M51 PR 2: F214 minimum macOS check & release rehearsal guards", () => {
  it("F214: reports required macOS version and shows NO Update button when the Mac is older than minMacOS", async () => {
    expect(compareMacOSVersion("13.6", "14.0")).toBe(-1);
    expect(compareMacOSVersion("14.0", "14.0")).toBe(0);
    expect(compareMacOSVersion("15.1.2", "14.0")).toBe(1);

    const tmp = makeTempDir("mel-f214-");
    const key = generateKeypair();
    const pubPath = path.join(tmp, "pub.pem");
    fs.writeFileSync(pubPath, key.publicKeyPem, "utf-8");

    const signed = signUpdateManifest(
      {
        schemaVersion: 1,
        version: "0.14.0",
        filename: "Mel-0.14.0-macos-arm64.zip",
        size: 135_000_000,
        sha256: "a".repeat(64),
        minMacOS: "15.0",
      },
      key.privateKeyPem,
    );

    const fakeFetch = vi.fn(async (input: string | URL | Request) => {
      const url =
        typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
      if (url.endsWith("/latest")) {
        return new Response(
          JSON.stringify({
            tag_name: "v0.14.0",
            html_url: "https://github.com/a-ramakrishnan/maverick_harness/releases/tag/v0.14.0",
            body: "- Requires macOS 15",
            assets: [
              {
                name: "Mel-0.14.0-macos-arm64.zip",
                size: 135_000_000,
                browser_download_url: "https://updates.example.test/Mel-0.14.0-macos-arm64.zip",
              },
              {
                name: UPDATE_MANIFEST_FILENAME,
                size: 400,
                browser_download_url: `https://updates.example.test/${UPDATE_MANIFEST_FILENAME}`,
              },
            ],
          }),
          { status: 200 },
        );
      }
      return new Response(JSON.stringify(signed), { status: 200 });
    });

    const res = await checkForMelUpdate({
      currentVersion: "0.13.0",
      currentMacOSVersion: "14.6.1",
      isPackaged: false,
      env: {
        MEL_UPDATE_API_URL: "https://updates.example.test/releases/latest",
        MEL_UPDATE_PUBLIC_KEY_FILE: pubPath,
      },
      fetchImpl: fakeFetch as unknown as typeof fetch,
    });
    expect(res.status).toBe("macos_too_old");
    if (res.status === "macos_too_old") {
      expect(res.requiredMacOS).toBe("15.0");
      expect(res.currentMacOS).toBe("14.6.1");
      const html = decodeDataUrl(buildUpdateWindowDataUrl(res));
      expect(html).toContain("requires macOS 15.0 or newer");
      expect(html).toContain("macOS 14.6.1");
      // Must NOT offer any Update button!
      expect(html).not.toContain("mel-action://start-update");
      expect(html).not.toContain("Update Mel to");
    }
  });

  it("refuses rehearsal overrides in esbuild.mjs --strict-release and ignores env overrides in packaged builds", () => {
    // 1. Packaged app still ignores env vars.
    const cfg = resolveUpdateFeedConfig({
      isPackaged: true,
      env: {
        MEL_UPDATE_API_URL: "http://127.0.0.1:9999/releases/latest",
        MEL_UPDATE_PUBLIC_KEY_FILE: "/tmp/evil.pem",
      },
      buildApiUrlOverride: "",
    });
    expect(cfg.apiUrl).toBe(
      "https://api.github.com/repos/a-ramakrishnan/maverick_harness/releases/latest",
    );
    expect(cfg.allowCustomAssetHost).toBe(false);

    // 2. esbuild.mjs --strict-release fails loudly if ANY rehearsal override is set.
    const res = childProcess.spawnSync(
      process.execPath,
      [path.join(desktopDir, "esbuild.mjs"), "--strict-release"],
      {
        cwd: desktopDir,
        env: {
          ...process.env,
          MEL_BUILD_UPDATE_API_URL: "http://127.0.0.1:19999/releases/latest",
        },
        encoding: "utf-8",
      },
    );
    expect(res.status).not.toBe(0);
    expect(res.stderr).toContain("Refusing to build a release bundle with rehearsal overrides");
  });
});

describe("M51 PR 2: download, verification, redirects, Cancel, stall, disk full", () => {
  it("refuses disallowed redirect away from GitHub, oversized body, wrong checksum, older version, no internet, stalled stream, Cancel, and full disk — deleting partial files every time", async () => {
    const tmp = makeTempDir("mel-pr2-dl-");
    const key = generateKeypair();
    const validZipBytes = Buffer.from("PK\x03\x04valid-zip-payload-v0.14.0-content");
    const validManifest = signUpdateManifest(
      {
        schemaVersion: 1,
        version: "0.14.0",
        filename: "Mel-0.14.0-macos-arm64.zip",
        size: validZipBytes.byteLength,
        sha256: sha256Buffer(validZipBytes),
        minMacOS: "13.0",
      },
      key.privateKeyPem,
    );

    // 1. Full disk check stops BEFORE any network request and leaves no staging dir.
    const spaceFail = checkFreeSpaceForUpdate({
      dirs: [tmp],
      zipSize: validManifest.size,
      requiredBytesOverride: 500 * 1024 * 1024,
      getFreeBytesFn: () => 50 * 1024 * 1024,
    });
    expect(spaceFail.ok).toBe(false);

    const diskStage = path.join(tmp, "stage-disk-full");
    const fetchNeverCalled = vi.fn();
    const diskOut = await startDownloadAndVerifyUpdate({
      manifest: validManifest,
      downloadUrl: "https://github.com/a-ramakrishnan/maverick_harness/releases/download/v0.14.0/Mel-0.14.0-macos-arm64.zip",
      allowCustomHost: false,
      currentVersion: "0.13.0",
      stagingDir: diskStage,
      requiredFreeBytesOverride: 500 * 1024 * 1024,
      getFreeBytesFn: () => 10 * 1024 * 1024,
      fetchImpl: fetchNeverCalled as unknown as typeof fetch,
    }).promise;
    expect(diskOut.ok).toBe(false);
    if (!diskOut.ok) expect(diskOut.code).toBe("disk_full");
    expect(fetchNeverCalled).not.toHaveBeenCalled();
    expect(fs.existsSync(diskStage)).toBe(false);

    // 2. Disallowed redirect away from GitHub is refused (with allowCustomHost: false).
    const redirectFetch = vi.fn(async () => {
      return new Response(null, {
        status: 302,
        headers: { location: "https://evil.example/Mel-0.14.0-macos-arm64.zip" },
      });
    });
    const redirStage = path.join(tmp, "stage-redir");
    const redirOut = await startDownloadAndVerifyUpdate({
      manifest: validManifest,
      downloadUrl:
        "https://github.com/a-ramakrishnan/maverick_harness/releases/download/v0.14.0/Mel-0.14.0-macos-arm64.zip",
      allowCustomHost: false,
      currentVersion: "0.13.0",
      stagingDir: redirStage,
      requiredFreeBytesOverride: 1024,
      getFreeBytesFn: () => 10 * 1024 * 1024,
      fetchImpl: redirectFetch as unknown as typeof fetch,
    }).promise;
    expect(redirOut.ok).toBe(false);
    if (!redirOut.ok) expect(redirOut.code).toBe("disallowed_redirect");
    expect(fs.existsSync(redirStage)).toBe(false);

    // 3. Older version is refused before downloading.
    const olderManifest = signUpdateManifest(
      {
        schemaVersion: 1,
        version: "0.12.0",
        filename: "Mel-0.12.0-macos-arm64.zip",
        size: validZipBytes.byteLength,
        sha256: sha256Buffer(validZipBytes),
        minMacOS: "13.0",
      },
      key.privateKeyPem,
    );
    const olderOut = await startDownloadAndVerifyUpdate({
      manifest: olderManifest,
      downloadUrl:
        "https://github.com/a-ramakrishnan/maverick_harness/releases/download/v0.12.0/Mel-0.12.0-macos-arm64.zip",
      allowCustomHost: false,
      currentVersion: "0.13.0",
      stagingDir: path.join(tmp, "stage-older"),
      requiredFreeBytesOverride: 1024,
      getFreeBytesFn: () => 10 * 1024 * 1024,
      fetchImpl: fetchNeverCalled as unknown as typeof fetch,
    }).promise;
    expect(olderOut.ok).toBe(false);
    if (!olderOut.ok) expect(olderOut.code).toBe("bad_version");

    // 4. Real local HTTP server tests: oversized body, wrong checksum, stalled download, Cancel, no internet.
    let mode: "oversized" | "bad_sha" | "stall" | "slow_cancel" | "ok" = "oversized";
    const srv = await startHttpServer((req, res) => {
      if (req.url === "/zip") {
        if (mode === "oversized") {
          res.writeHead(200, { "content-type": "application/octet-stream" });
          res.write(Buffer.alloc(validZipBytes.byteLength + 1024, 0x41));
          // Keep open without closing — downloader must abort immediately on size exceeded!
          return;
        }
        if (mode === "bad_sha") {
          const tampered = Buffer.from(validZipBytes);
          tampered[tampered.length - 1] = tampered[tampered.length - 1]! ^ 0xff;
          res.writeHead(200, { "content-type": "application/octet-stream" });
          res.end(tampered);
          return;
        }
        if (mode === "stall") {
          res.writeHead(200, { "content-type": "application/octet-stream" });
          res.write(validZipBytes.subarray(0, 10));
          // Stall mid-body!
          return;
        }
        if (mode === "slow_cancel") {
          res.writeHead(200, { "content-type": "application/octet-stream" });
          res.write(validZipBytes.subarray(0, 10));
          return;
        }
        res.writeHead(200, { "content-type": "application/octet-stream" });
        res.end(validZipBytes);
        return;
      }
      res.writeHead(404);
      res.end();
    });

    try {
      // 4a. Oversized stream -> stopped immediately & partial files deleted.
      mode = "oversized";
      const overStage = path.join(tmp, "stage-over");
      const overOut = await startDownloadAndVerifyUpdate({
        manifest: validManifest,
        downloadUrl: `${srv.baseUrl}/zip`,
        allowCustomHost: true,
        currentVersion: "0.13.0",
        stagingDir: overStage,
        requiredFreeBytesOverride: 1024,
        getFreeBytesFn: () => 10 * 1024 * 1024,
        stallTimeoutMs: 5_000,
      }).promise;
      expect(overOut.ok).toBe(false);
      if (!overOut.ok) expect(overOut.code).toBe("size_exceeded");
      expect(fs.existsSync(overStage)).toBe(false);

      // 4b. Wrong SHA-256 checksum (same size, changed byte) -> refused & partial files deleted.
      mode = "bad_sha";
      const shaStage = path.join(tmp, "stage-sha");
      const shaOut = await startDownloadAndVerifyUpdate({
        manifest: validManifest,
        downloadUrl: `${srv.baseUrl}/zip`,
        allowCustomHost: true,
        currentVersion: "0.13.0",
        stagingDir: shaStage,
        requiredFreeBytesOverride: 1024,
        getFreeBytesFn: () => 10 * 1024 * 1024,
      }).promise;
      expect(shaOut.ok).toBe(false);
      if (!shaOut.ok) expect(shaOut.code).toBe("checksum_mismatch");
      expect(fs.existsSync(shaStage)).toBe(false);

      // 4c. Stalled download mid-body -> aborts after stallTimeoutMs & deletes partial files.
      mode = "stall";
      const stallStage = path.join(tmp, "stage-stall");
      const t0 = Date.now();
      const stallOut = await startDownloadAndVerifyUpdate({
        manifest: validManifest,
        downloadUrl: `${srv.baseUrl}/zip`,
        allowCustomHost: true,
        currentVersion: "0.13.0",
        stagingDir: stallStage,
        requiredFreeBytesOverride: 1024,
        getFreeBytesFn: () => 10 * 1024 * 1024,
        stallTimeoutMs: 250,
      }).promise;
      expect(Date.now() - t0).toBeLessThan(3_000);
      expect(stallOut.ok).toBe(false);
      if (!stallOut.ok) expect(stallOut.code).toBe("stalled");
      expect(fs.existsSync(stallStage)).toBe(false);

      // 4d. Cancel mid-download -> aborts immediately & deletes partial files.
      mode = "slow_cancel";
      const cancelStage = path.join(tmp, "stage-cancel");
      const handle = startDownloadAndVerifyUpdate({
        manifest: validManifest,
        downloadUrl: `${srv.baseUrl}/zip`,
        allowCustomHost: true,
        currentVersion: "0.13.0",
        stagingDir: cancelStage,
        requiredFreeBytesOverride: 1024,
        getFreeBytesFn: () => 10 * 1024 * 1024,
        stallTimeoutMs: 10_000,
      });
      setTimeout(() => handle.cancel(), 80);
      const cancelOut = await handle.promise;
      expect(cancelOut.ok).toBe(false);
      if (!cancelOut.ok) expect(cancelOut.code).toBe("cancelled");
      expect(fs.existsSync(cancelStage)).toBe(false);

      // 4e. No internet -> fails cleanly & deletes staging dir.
      const offlineStage = path.join(tmp, "stage-offline");
      const offlineOut = await startDownloadAndVerifyUpdate({
        manifest: validManifest,
        downloadUrl: `${srv.baseUrl}/zip`,
        allowCustomHost: true,
        currentVersion: "0.13.0",
        stagingDir: offlineStage,
        requiredFreeBytesOverride: 1024,
        getFreeBytesFn: () => 10 * 1024 * 1024,
        fetchImpl: vi.fn(async () => {
          throw new TypeError("fetch failed");
        }) as unknown as typeof fetch,
      }).promise;
      expect(offlineOut.ok).toBe(false);
      if (!offlineOut.ok) expect(offlineOut.code).toBe("no_internet");
      expect(fs.existsSync(offlineStage)).toBe(false);
    } finally {
      await srv.close();
    }
  });

  it.skipIf(process.platform !== "darwin")(
    "verifies extracted macOS Mel.app signature, bundle identity, executable, and version (refuses tampered signature, wrong bundle ID, and older version)",
    () => {
      const tmp = makeTempDir("mel-pr2-verify-app-");

      // Valid signed 0.14.0 bundle -> passes
      const okDir = path.join(tmp, "ok");
      const okApp = makeMinimalMacAppBundle({ parentDir: okDir, version: "0.14.0", sign: true });
      const okRes = verifyExtractedAppBundle({
        stagedAppPath: okApp,
        expectedVersion: "0.14.0",
        currentVersion: "0.13.0",
      });
      expect(okRes.ok).toBe(true);

      // Tampered after codesign -> bad_signature
      const badSigDir = path.join(tmp, "badsig");
      const badSigApp = makeMinimalMacAppBundle({
        parentDir: badSigDir,
        version: "0.14.0",
        sign: true,
        tamperAfterSign: true,
      });
      const badSigRes = verifyExtractedAppBundle({
        stagedAppPath: badSigApp,
        expectedVersion: "0.14.0",
        currentVersion: "0.13.0",
      });
      expect(badSigRes.ok).toBe(false);
      if (!badSigRes.ok) expect(badSigRes.code).toBe("bad_signature");

      // Wrong bundle identifier -> bad_identity
      const badIdDir = path.join(tmp, "badid");
      const badIdApp = makeMinimalMacAppBundle({
        parentDir: badIdDir,
        bundleId: "com.evil.impostor",
        version: "0.14.0",
        sign: true,
      });
      const badIdRes = verifyExtractedAppBundle({
        stagedAppPath: badIdApp,
        expectedVersion: "0.14.0",
        currentVersion: "0.13.0",
      });
      expect(badIdRes.ok).toBe(false);
      if (!badIdRes.ok) expect(badIdRes.code).toBe("bad_identity");

      // Older version inside Info.plist -> bad_version
      const oldDir = path.join(tmp, "older");
      const oldApp = makeMinimalMacAppBundle({
        parentDir: oldDir,
        version: "0.12.0",
        sign: true,
      });
      const oldRes = verifyExtractedAppBundle({
        stagedAppPath: oldApp,
        expectedVersion: "0.12.0",
        currentVersion: "0.13.0",
      });
      expect(oldRes.ok).toBe(false);
      if (!oldRes.ok) expect(oldRes.code).toBe("bad_version");
    },
  );
});

describe("M51 PR 2: pre-replace guards (location, running task, another Mel, chat-page security)", () => {
  it("blocks AppTranslocation, disk image (/Volumes), Downloads, and non-writable Applications with clear steps", () => {
    const tmpHome = makeTempDir("mel-pr2-loc-home-");
    const scratchApps = path.join(tmpHome, "Applications");
    fs.mkdirSync(scratchApps, { recursive: true });
    const installedApp = path.join(scratchApps, "Mel.app");
    fs.mkdirSync(path.join(installedApp, "Contents", "MacOS"), { recursive: true });

    // 1. AppTranslocation
    const trans = inspectAppInstallLocation({
      execPath:
        "/private/var/folders/xx/yy/T/AppTranslocation/1234-ABCD/d/Mel.app/Contents/MacOS/Mel",
      homeDir: tmpHome,
    });
    expect(trans.ok).toBe(false);
    if (!trans.ok) {
      expect(trans.reason).toBe("app_translocation");
      expect(trans.message).toContain("/AppTranslocation/");
    }

    // 2. Disk image (/Volumes/Mel/Mel.app)
    const dmg = inspectAppInstallLocation({
      execPath: "/Volumes/Mel/Mel.app/Contents/MacOS/Mel",
      homeDir: tmpHome,
    });
    expect(dmg.ok).toBe(false);
    if (!dmg.ok) expect(dmg.reason).toBe("disk_image");

    // 3. Running from Downloads -> outside_applications
    const downloads = inspectAppInstallLocation({
      execPath: path.join(tmpHome, "Downloads", "Mel.app", "Contents", "MacOS", "Mel"),
      homeDir: tmpHome,
    });
    expect(downloads.ok).toBe(false);
    if (!downloads.ok) {
      expect(downloads.reason).toBe("outside_applications");
      expect(downloads.steps.join(" ")).toContain("Applications");
    }

    // 4. Inside ~/Applications but not writable -> not_writable
    const ro = inspectAppInstallLocation({
      execPath: path.join(installedApp, "Contents", "MacOS", "Mel"),
      homeDir: tmpHome,
      checkWritableFn: () => false,
    });
    expect(ro.ok).toBe(false);
    if (!ro.ok) expect(ro.reason).toBe("not_writable");

    // 5. Inside ~/Applications and writable -> ok!
    const ok = inspectAppInstallLocation({
      execPath: path.join(installedApp, "Contents", "MacOS", "Mel"),
      homeDir: tmpHome,
      checkWritableFn: () => true,
    });
    expect(ok.ok).toBe(true);
  });

  it("blocks update when a task is running (never cancelling it), when a task starts mid-download, or when another Mel is open, and blocks chat-page start-update/rollback links", async () => {
    const tmp = makeTempDir("mel-pr2-guards-");
    const homeDir = path.join(tmp, "home");
    const userDataDir = path.join(tmp, "ud");
    const workspace = path.join(tmp, "ws");
    const appsDir = path.join(homeDir, "Applications");
    const appBundle = path.join(appsDir, "Mel.app");
    fs.mkdirSync(path.join(appBundle, "Contents", "MacOS"), { recursive: true });
    fs.mkdirSync(userDataDir, { recursive: true });
    fs.mkdirSync(workspace, { recursive: true });

    const key = generateKeypair();
    const manifest014 = signUpdateManifest(
      {
        schemaVersion: 1,
        version: "0.14.0",
        filename: "Mel-0.14.0-macos-arm64.zip",
        size: 128,
        sha256: "e".repeat(64),
        minMacOS: "13.0",
      },
      key.privateKeyPem,
    );

    let activeTurns = 1;
    let otherMelRunning = false;
    let stopCalls = 0;
    let swapSpawned = false;
    const mainWin = new FakeMainWindow();
    const updateWins: FakeUpdateWindow[] = [];

    const controller = new DesktopAppController({
      launcher: makeFakeLauncher({
        pid: 5555,
        activeTurns: 0,
        stopSpy: () => {
          stopCalls += 1;
        },
      }),
      logger: new DesktopLogger({ logDir: path.join(userDataDir, "logs") }),
      userDataDir,
      homeDir,
      configuredWorkspace: workspace,
      appVersion: "0.13.0",
      appExecPath: path.join(appBundle, "Contents", "MacOS", "Mel"),
      notificationPollIntervalMs: 0,
      fetchImpl: (async (url: string) => {
        if (String(url).includes("/api/health")) {
          return new Response(JSON.stringify({ ok: true, active_turns: activeTurns }), {
            status: 200,
          });
        }
        return new Response(
          JSON.stringify(
            activeTurns > 0 ? [{ session_id: "s1", status: "running" }] : [],
          ),
          { status: 200 },
        );
      }) as unknown as typeof fetch,
      checkRunningMelProcessesFn: () =>
        otherMelRunning
          ? [
              { pid: 5555, command: "mel --serve" },
              { pid: 7777, command: "mel --serve --session-locks" },
            ]
          : [{ pid: 5555, command: "mel --serve" }],
      requestSingleInstanceLock: () => true,
      createWindow: () => mainWin,
      createUpdateWindow: () => {
        const uw = new FakeUpdateWindow();
        updateWins.push(uw);
        return uw;
      },
      checkForUpdateFn: async () => ({
        status: "update_available",
        currentVersion: "0.13.0",
        latestVersion: "0.14.0",
        manifest: manifest014,
        downloadUrl: "https://github.com/a-ramakrishnan/maverick_harness/releases/download/v0.14.0/Mel-0.14.0-macos-arm64.zip",
        allowCustomHost: false,
        releaseUrl: "https://github.com/a-ramakrishnan/maverick_harness/releases/tag/v0.14.0",
        whatsNew: "- Auto update",
      }),
      downloadAndVerifyUpdateFn: (opts) => ({
        cancel: () => {},
        promise: (async () => {
          // Simulate a task starting DURING the download!
          activeTurns = 1;
          fs.mkdirSync(path.join(opts.stagingDir, "extracted", "Mel.app"), { recursive: true });
          return {
            ok: true,
            stagingDir: opts.stagingDir,
            zipPath: path.join(opts.stagingDir, "Mel.zip"),
            stagedAppPath: path.join(opts.stagingDir, "extracted", "Mel.app"),
            version: "0.14.0",
          };
        })(),
      }),
      spawnSwapHelperFn: () => {
        swapSpawned = true;
        return "/tmp/swap.sh";
      },
      openExternal: vi.fn(),
      quitApp: () => {},
    });

    await controller.onAppReady();
    (controller as unknown as { setAllowedOrigin(o: string): void }).setAllowedOrigin(
      "http://127.0.0.1:45678",
    );
    mainWin.loadURL("http://127.0.0.1:45678/?session=s1");

    // Chat page CANNOT trigger start-update, cancel-update, or rollback-update!
    for (const url of [
      "mel-action://start-update",
      "mel-action://cancel-update",
      "mel-action://rollback-update",
    ]) {
      expect(mainWin.simulateNavigate(url)).toBe(true);
    }

    // Open update window via user click.
    await controller.checkForUpdates();
    expect(updateWins).toHaveLength(1);
    expect(updateWins[0]!.lastDecodedHtml()).toContain("mel-action://start-update");

    // 1. Blocked by running task BEFORE download — never stops launcher or spawns swap.
    await controller.startAppUpdate();
    expect(updateWins[0]!.lastDecodedHtml()).toContain("Wait for the running task to finish");
    expect(updateWins[0]!.lastDecodedHtml()).toContain("Download manually");
    expect(stopCalls).toBe(0);
    expect(swapSpawned).toBe(false);

    // 2. Idle task, but another Mel (VS Code/Terminal) is open -> blocked!
    activeTurns = 0;
    otherMelRunning = true;
    await controller.startAppUpdate();
    expect(updateWins[0]!.lastDecodedHtml()).toContain("Close other Mel sessions first");
    expect(stopCalls).toBe(0);
    expect(swapSpawned).toBe(false);

    // 3. Idle before download, but a task starts DURING download -> re-check stops before quitting & cleans up!
    otherMelRunning = false;
    await controller.startAppUpdate();
    expect(updateWins[0]!.lastDecodedHtml()).toContain("Wait for the running task to finish");
    expect(stopCalls).toBe(0);
    expect(swapSpawned).toBe(false);
    expect(loadPendingUpdate(userDataDir)).toBeNull();
  });
});

describe("M51 PR 2: swap helper rollback on startup crash, auto engine update, Go Back, and crash recovery", () => {
  it.skipIf(process.platform !== "darwin")(
    "swap-helper restores the previous app ONCE (no loop) when the new app crashes at start without confirming boot",
    async () => {
    const tmp = makeTempDir("mel-pr2-helper-crash-");
    const appsDir = path.join(tmp, "Applications");
    const userDataDir = path.join(tmp, "ud");
    const stagingDir = path.join(updatesRootDir(userDataDir), "stage-crash");
    fs.mkdirSync(appsDir, { recursive: true });
    fs.mkdirSync(stagingDir, { recursive: true });

    const appPath = path.join(appsDir, "Mel.app");
    const backupAppPath = path.join(appsDir, ".Mel.app.old-crash");
    const stagedAppPath = path.join(stagingDir, "extracted", "Mel.app");
    fs.mkdirSync(appPath, { recursive: true });
    fs.writeFileSync(path.join(appPath, "version.txt"), "0.13.0", "utf-8");
    fs.mkdirSync(stagedAppPath, { recursive: true });
    fs.writeFileSync(path.join(stagedAppPath, "version.txt"), "0.14.0-crasher", "utf-8");

    const launchLog = path.join(tmp, "launches.log");
    const bootAckPath = path.join(updatesRootDir(userDataDir), "boot-ack-crash.json");
    const helperLogPath = path.join(userDataDir, "helper.log");
    const pending: PendingUpdateState = {
      schemaVersion: 1,
      id: "crash",
      phase: "replacing",
      fromVersion: "0.13.0",
      toVersion: "0.14.0",
      appPath,
      backupAppPath,
      stagingDir,
      stagedAppPath,
      bootAckPath,
      helperLogPath,
      startedAt: new Date().toISOString(),
      canGoBack: true,
    };
    savePendingUpdate(userDataDir, pending);

    // Spawn a short-lived dummy "old app" process that exits quickly.
    const oldProc = childProcess.spawn(process.execPath, ["-e", "setTimeout(() => {}, 100)"], {
      stdio: "ignore",
    });

    // Launch command records every launch (reads version.txt inside APP_PATH) and does NOT write bootAck (simulating crash at start!).
    const launchCmd = `printf '%s\\n' "$(cat "$APP_PATH/version.txt")" >> '${launchLog}'`;
    const scriptPath = spawnSwapHelper({
      oldPid: oldProc.pid!,
      pending,
      pendingJsonPath: pendingUpdateFilePath(userDataDir),
      bootTimeoutSec: 1,
      exitTimeoutSec: 5,
      launchCmdOverride: launchCmd,
    });
    expect(fs.existsSync(scriptPath)).toBe(true);

    // Wait for helper to finish swap -> wait 1s for bootAck -> rollback -> reopen 0.13.0 ONCE.
    await vi.waitFor(
      () => {
        const state = loadPendingUpdate(userDataDir);
        expect(state?.rolledBack).toBe(true);
        expect(readLinesIfPresent(launchLog).length).toBeGreaterThanOrEqual(2);
      },
      { timeout: 8_000, interval: 100 },
    );

    // Old 0.13.0 app is back in place; backup is gone; launches were [0.14.0-crasher, 0.13.0] — strictly ONCE, no loop!
    expect(fs.readFileSync(path.join(appPath, "version.txt"), "utf-8")).toBe("0.13.0");
    expect(fs.existsSync(backupAppPath)).toBe(false);
    expect(readLinesIfPresent(launchLog)).toEqual(["0.14.0-crasher", "0.13.0"]);

    // When restored 0.13.0 starts, reconcilePendingUpdateOnStartup clears pending state cleanly (no retry loop).
    const rec = reconcilePendingUpdateOnStartup({ userDataDir, currentVersion: "0.13.0" });
    expect(rec.action).toBe("rollback_completed");
    expect(loadPendingUpdate(userDataDir)).toBeNull();
  });

  it("handles force-kill recovery during download, replacing, and engine update, auto-updates engine without asking, deletes old app ONLY after success, and offers Go Back ONLY while old engine/chats are unchanged", async () => {
    const tmp = makeTempDir("mel-pr2-recovery-");
    const userDataDir = path.join(tmp, "ud");
    const homeDir = path.join(tmp, "home");
    const workspace = path.join(tmp, "ws");
    const appsDir = path.join(homeDir, "Applications");
    fs.mkdirSync(appsDir, { recursive: true });
    fs.mkdirSync(userDataDir, { recursive: true });
    fs.mkdirSync(workspace, { recursive: true });

    const appPath = path.join(appsDir, "Mel.app");
    const backupAppPath = path.join(appsDir, ".Mel.app.old-u1");
    fs.mkdirSync(appPath, { recursive: true });
    fs.writeFileSync(path.join(appPath, "version.txt"), "0.14.0", "utf-8");

    // 1. Force-kill during download -> next start cleans partial staging files & clears state.
    const dlStage = path.join(updatesRootDir(userDataDir), "stage-dl-kill");
    fs.mkdirSync(dlStage, { recursive: true });
    fs.writeFileSync(path.join(dlStage, "Mel-0.14.0.zip.part"), "partial");
    savePendingUpdate(userDataDir, {
      schemaVersion: 1,
      id: "dl-kill",
      phase: "downloading",
      fromVersion: "0.13.0",
      toVersion: "0.14.0",
      appPath,
      backupAppPath,
      stagingDir: dlStage,
      stagedAppPath: path.join(dlStage, "extracted", "Mel.app"),
      bootAckPath: path.join(updatesRootDir(userDataDir), "ack-dl.json"),
      helperLogPath: path.join(userDataDir, "h.log"),
      startedAt: new Date().toISOString(),
      canGoBack: true,
    });
    const rDl = reconcilePendingUpdateOnStartup({ userDataDir, currentVersion: "0.13.0" });
    expect(rDl.action).toBe("cleaned_interrupted_download");
    expect(fs.existsSync(dlStage)).toBe(false);
    expect(loadPendingUpdate(userDataDir)).toBeNull();

    // 2. New 0.14.0 opens after replace (or after force-kill during replacing/engine update):
    //    - Automatically runs engine update WITHOUT asking again.
    //    - On engine update failure, keeps backupAppPath and shows Try Again + Go Back.
    //    - On retry success, deletes backupAppPath and clears pending state (Go Back no longer offered).
    fs.mkdirSync(backupAppPath, { recursive: true });
    fs.writeFileSync(path.join(backupAppPath, "version.txt"), "0.13.0", "utf-8");
    const bootAck = path.join(updatesRootDir(userDataDir), "boot-ack-u1.json");
    savePendingUpdate(userDataDir, {
      schemaVersion: 1,
      id: "u1",
      phase: "replacing",
      fromVersion: "0.13.0",
      toVersion: "0.14.0",
      appPath,
      backupAppPath,
      stagingDir: path.join(updatesRootDir(userDataDir), "stage-u1"),
      stagedAppPath: path.join(updatesRootDir(userDataDir), "stage-u1", "extracted", "Mel.app"),
      bootAckPath: bootAck,
      helperLogPath: path.join(userDataDir, "h-u1.log"),
      startedAt: new Date().toISOString(),
      canGoBack: true,
    });

    let engineAttempt = 0;
    let engineUpdated = false;
    let rollbackSpawned = false;
    const mainWin = new FakeMainWindow();

    const controller = new DesktopAppController({
      launcher: makeFakeLauncher({ state: "idle" }),
      logger: new DesktopLogger({ logDir: path.join(userDataDir, "logs") }),
      userDataDir,
      homeDir,
      configuredWorkspace: workspace,
      appVersion: "0.14.0",
      notificationPollIntervalMs: 0,
      inspectMel: async () =>
        engineUpdated
          ? {
              status: "ok",
              melPath: "/fake/bin/mel",
              installedVersion: "0.14.0",
              requiredVersion: "0.14.0",
              installSource: "uv_tool",
              canAutoInstall: false,
              mode: null,
              manualReason: null,
              bundledPayload: null,
              uvDirs: {
                homeDir,
                toolBinDir: path.join(homeDir, ".local", "bin"),
                toolDir: path.join(homeDir, ".local", "share", "uv", "tools"),
                cacheDir: null,
                pythonInstallDir: path.join(homeDir, ".local", "share", "uv", "python"),
              },
            }
          : {
              status: "outdated",
              melPath: "/fake/bin/mel",
              installedVersion: "0.13.0",
              requiredVersion: "0.14.0",
              installSource: "uv_tool",
              canAutoInstall: true,
              mode: "update",
              manualReason: null,
              bundledPayload: {
                dir: tmp,
                manifest: {
                  version: "0.14.0",
                  wheelFilename: "maverick_harness-0.14.0-py3-none-any.whl",
                  wheelSha256: "a".repeat(64),
                  constraintsFilename: "constraints.txt",
                  constraintsSha256: "b".repeat(64),
                  uvVersion: "0.13.4",
                  uvFilename: "uv",
                  uvSha256: "c".repeat(64),
                },
                uvPath: path.join(tmp, "uv"),
                wheelPath: path.join(tmp, "w.whl"),
                constraintsPath: path.join(tmp, "c.txt"),
              },
              uvDirs: {
                homeDir,
                toolBinDir: path.join(homeDir, ".local", "bin"),
                toolDir: path.join(homeDir, ".local", "share", "uv", "tools"),
                cacheDir: null,
                pythonInstallDir: path.join(homeDir, ".local", "share", "uv", "python"),
              },
            },
      startMelInstallFn: () => {
        engineAttempt += 1;
        if (engineAttempt === 1) {
          return {
            cancel: () => {},
            promise: Promise.resolve({
              ok: false,
              failureCode: "no_internet",
              message: "Could not download Python dependencies.",
            }),
          };
        }
        engineUpdated = true;
        return {
          cancel: () => {},
          promise: Promise.resolve({
            ok: true,
            installedPath: "/fake/bin/mel",
            installedVersion: "0.14.0",
          }),
        };
      },
      spawnRollbackHelperFn: () => {
        rollbackSpawned = true;
        return "/tmp/rollback.sh";
      },
      requestSingleInstanceLock: () => true,
      createWindow: () => mainWin,
      openExternal: vi.fn(),
      quitApp: () => {},
    });

    await controller.onAppReady();

    // Boot confirmation was written for the swap helper!
    expect(fs.readFileSync(bootAck, "utf-8")).toContain("0.14.0");
    // Engine update started automatically (no click needed!) and failed on attempt 1.
    await vi.waitFor(() => {
      expect(engineAttempt).toBe(1);
      expect(mainWin.lastDecodedHtml()).toContain("Could not update Mel engine");
    });
    // Both Try Again and Go Back are offered, and old Mel.app backup is STILL preserved!
    expect(mainWin.lastDecodedHtml()).toContain("Try Again");
    expect(mainWin.lastDecodedHtml()).toContain("Go Back to Mel v0.13.0");
    expect(mainWin.lastDecodedHtml()).toContain("mel-action://rollback-update");
    expect(fs.existsSync(backupAppPath)).toBe(true);
    expect(controller.canOfferGoBack()).toBe(true);

    // Simulate clicking Try Again -> attempt 2 succeeds -> old Mel.app backup is DELETED and Go Back is disabled!
    expect(mainWin.simulateNavigate("mel-action://retry")).toBe(true);
    await vi.waitFor(() => {
      expect(engineAttempt).toBe(2);
      expect(fs.existsSync(backupAppPath)).toBe(false);
    });
    expect(loadPendingUpdate(userDataDir)).toBeNull();
    expect(controller.canOfferGoBack()).toBe(false);
    // Attempting Go Back after engine update must be refused!
    await controller.rollbackPendingAppUpdate();
    expect(rollbackSpawned).toBe(false);

    // 3. Also test real Go Back helper restores old Mel.app when user clicks Go Back before engine changes.
    const gbApps = path.join(tmp, "GoBackApps");
    const gbApp = path.join(gbApps, "Mel.app");
    const gbBackup = path.join(gbApps, ".Mel.app.old-gb");
    fs.mkdirSync(gbApp, { recursive: true });
    fs.writeFileSync(path.join(gbApp, "version.txt"), "0.14.0", "utf-8");
    fs.mkdirSync(gbBackup, { recursive: true });
    fs.writeFileSync(path.join(gbBackup, "version.txt"), "0.13.0", "utf-8");
    const gbLaunchLog = path.join(tmp, "gb-launch.log");
    const gbUserData = path.join(tmp, "gb-ud");
    const gbPending: PendingUpdateState = {
      schemaVersion: 1,
      id: "gb",
      phase: "awaiting_engine",
      fromVersion: "0.13.0",
      toVersion: "0.14.0",
      appPath: gbApp,
      backupAppPath: gbBackup,
      stagingDir: path.join(updatesRootDir(gbUserData), "stage-gb"),
      stagedAppPath: path.join(updatesRootDir(gbUserData), "stage-gb", "extracted", "Mel.app"),
      bootAckPath: path.join(updatesRootDir(gbUserData), "ack-gb.json"),
      helperLogPath: path.join(gbUserData, "gb.log"),
      startedAt: new Date().toISOString(),
      canGoBack: true,
    };
    savePendingUpdate(gbUserData, gbPending);
    const dummyCur = childProcess.spawn(process.execPath, ["-e", "setTimeout(() => {}, 80)"], {
      stdio: "ignore",
    });
    spawnRollbackHelper({
      currentPid: dummyCur.pid!,
      pending: gbPending,
      pendingJsonPath: pendingUpdateFilePath(gbUserData),
      exitTimeoutSec: 5,
      launchCmdOverride: `printf '%s\\n' "$(cat "$APP_PATH/version.txt")" >> '${gbLaunchLog}'`,
    });
    await vi.waitFor(
      () => {
        expect(loadPendingUpdate(gbUserData)?.rolledBack).toBe(true);
        expect(readLinesIfPresent(gbLaunchLog)).toEqual(["0.13.0"]);
      },
      { timeout: 6_000, interval: 100 },
    );
    expect(fs.readFileSync(path.join(gbApp, "version.txt"), "utf-8")).toBe("0.13.0");
    expect(fs.existsSync(gbBackup)).toBe(false);
    expect(readLinesIfPresent(gbLaunchLog)).toEqual(["0.13.0"]);

    // Verify swap helper script quotes paths safely even with spaces/quotes.
    const scriptText = buildSwapHelperScript({
      oldPid: 123,
      pending: gbPending,
      pendingJsonPath: pendingUpdateFilePath(gbUserData),
    });
    expect(scriptText).toContain("rollback_once");
    expect(scriptText).toContain("/usr/bin/open -n");
    void writeBootAck;
  });
});

describe("M51 PR 2 review fixes: startAppUpdate catch, helper exits, F220, F221, F222, F224", () => {
  function setupControllerForUpdateTests(overrides?: {
    savePendingUpdateFn?: typeof savePendingUpdate;
    spawnSwapHelperFn?: typeof spawnSwapHelper;
    downloadAndVerifyUpdateFn?: typeof startDownloadAndVerifyUpdate;
    captureLocalStorageFn?: () => Promise<Record<string, string>>;
    onActiveTasksCheck?: () => void;
  }) {
    const tmp = makeTempDir("mel-pr2-fixes-");
    const homeDir = path.join(tmp, "home");
    const userDataDir = path.join(tmp, "ud");
    const workspace = path.join(tmp, "ws");
    const appsDir = path.join(homeDir, "Applications");
    const appBundle = path.join(appsDir, "Mel.app");
    fs.mkdirSync(path.join(appBundle, "Contents", "MacOS"), { recursive: true });
    fs.mkdirSync(userDataDir, { recursive: true });
    fs.mkdirSync(workspace, { recursive: true });

    const key = generateKeypair();
    const manifest014 = signUpdateManifest(
      {
        schemaVersion: 1,
        version: "0.14.0",
        filename: "Mel-0.14.0-macos-arm64.zip",
        size: 128,
        sha256: "f".repeat(64),
        minMacOS: "13.0",
      },
      key.privateKeyPem,
    );

    let startCalls = 0;
    let stopCalls = 0;
    let state: "idle" | "ready" = "ready";
    let tokenSeq = 1;
    const launcher = {
      onStateChange: () => () => {},
      setTurnActiveChecker: () => {},
      getState: () => ({
        state,
        baseUrl: state === "ready" ? "http://127.0.0.1:45678" : null,
        error: null,
        errorKind: null,
        pid: 5555,
      }),
      getToken: () => `tok-${tokenSeq}`,
      getLastHealth: () => ({ ok: true, active_turns: 0 }),
      start: async () => {
        startCalls += 1;
        tokenSeq += 1;
        state = "ready";
        return "http://127.0.0.1:45678";
      },
      stop: async () => {
        stopCalls += 1;
        state = "idle";
      },
      restart: async () => "http://127.0.0.1:45678",
    } as unknown as MelServerLauncher<SimpleHealthClient>;

    const mainWin = new FakeMainWindow();
    if (overrides?.captureLocalStorageFn) {
      mainWin.captureLocalStorage = overrides.captureLocalStorageFn;
    }
    const updateWins: FakeUpdateWindow[] = [];
    let exitCalls = 0;

    const controller = new DesktopAppController({
      launcher,
      logger: new DesktopLogger({ logDir: path.join(userDataDir, "logs") }),
      userDataDir,
      homeDir,
      configuredWorkspace: workspace,
      appVersion: "0.13.0",
      appExecPath: path.join(appBundle, "Contents", "MacOS", "Mel"),
      notificationPollIntervalMs: 0,
      fetchImpl: (async (url: string) => {
        if (String(url).includes("/api/health")) {
          overrides?.onActiveTasksCheck?.();
          return new Response(JSON.stringify({ ok: true, active_turns: 0 }), { status: 200 });
        }
        return new Response(JSON.stringify([]), { status: 200 });
      }) as unknown as typeof fetch,
      checkRunningMelProcessesFn: () =>
        state === "ready" ? [{ pid: 5555, command: "mel --serve" }] : [],
      requestSingleInstanceLock: () => true,
      createWindow: () => mainWin,
      createUpdateWindow: () => {
        const uw = new FakeUpdateWindow();
        updateWins.push(uw);
        return uw;
      },
      checkForUpdateFn: async () => ({
        status: "update_available",
        currentVersion: "0.13.0",
        latestVersion: "0.14.0",
        manifest: manifest014,
        downloadUrl:
          "https://github.com/a-ramakrishnan/maverick_harness/releases/download/v0.14.0/Mel-0.14.0-macos-arm64.zip",
        allowCustomHost: false,
        releaseUrl: "https://github.com/a-ramakrishnan/maverick_harness/releases/tag/v0.14.0",
        whatsNew: "- Fixes",
      }),
      downloadAndVerifyUpdateFn:
        overrides?.downloadAndVerifyUpdateFn ??
        ((opts) => ({
          cancel: () => {},
          promise: (async () => {
            fs.mkdirSync(path.join(opts.stagingDir, "extracted", "Mel.app"), { recursive: true });
            return {
              ok: true,
              stagingDir: opts.stagingDir,
              zipPath: path.join(opts.stagingDir, "Mel.zip"),
              stagedAppPath: path.join(opts.stagingDir, "extracted", "Mel.app"),
              version: "0.14.0",
            };
          })(),
        })),
      savePendingUpdateFn: overrides?.savePendingUpdateFn,
      spawnSwapHelperFn:
        overrides?.spawnSwapHelperFn ??
        (() => {
          return "/tmp/swap.sh";
        }),
      exitForUpdateFn: () => {
        exitCalls += 1;
      },
      openExternal: vi.fn(),
      quitApp: () => {},
    });

    return {
      tmp,
      userDataDir,
      controller,
      mainWin,
      updateWins,
      getStartCalls: () => startCalls,
      getStopCalls: () => stopCalls,
      getExitCalls: () => exitCalls,
      getLauncherState: () => state,
    };
  }

  it("startAppUpdate catches errors BEFORE the engine stops, cleans staging/pending state, and shows Try Again / Download manually / Close", async () => {
    const enospc = Object.assign(new Error("ENOSPC: no space left on device, write"), {
      code: "ENOSPC",
    });
    const ctx = setupControllerForUpdateTests({
      savePendingUpdateFn: () => {
        throw enospc;
      },
    });
    await ctx.controller.onAppReady();
    await ctx.controller.checkForUpdates();
    const initialStartCalls = ctx.getStartCalls();

    await ctx.controller.startAppUpdate();

    expect(ctx.getStopCalls()).toBe(0);
    expect(ctx.getStartCalls()).toBe(initialStartCalls);
    expect(ctx.getExitCalls()).toBe(0);
    expect(loadPendingUpdate(ctx.userDataDir)).toBeNull();
    expect(fs.existsSync(updatesRootDir(ctx.userDataDir))).toBe(false);

    const html = ctx.updateWins[0]!.lastDecodedHtml();
    expect(html).toContain("Could not install update");
    expect(html).toContain("ENOSPC");
    expect(html).toContain("Try Again");
    expect(html).toContain("Download manually");
    expect(html).toContain("Close");
  });

  it("startAppUpdate catches errors AFTER the engine stops (savePendingUpdate ENOSPC and spawnSwapHelper throw), cleans up, restarts engine, reloads chat page, and shows error buttons", async () => {
    // Case A: ENOSPC on the 2nd savePendingUpdate (phase: "replacing", AFTER launcher.stop())
    let saveCount = 0;
    const ctxA = setupControllerForUpdateTests({
      savePendingUpdateFn: (dir, st) => {
        saveCount += 1;
        if (saveCount === 2) {
          throw Object.assign(new Error("ENOSPC: no space left on device"), { code: "ENOSPC" });
        }
        savePendingUpdate(dir, st);
      },
    });
    await ctxA.controller.onAppReady();
    (ctxA.controller as unknown as { setAllowedOrigin(o: string): void }).setAllowedOrigin(
      "http://127.0.0.1:45678",
    );
    ctxA.mainWin.loadURL("http://127.0.0.1:45678/#token=tok-1");
    await ctxA.controller.checkForUpdates();
    const startsBeforeA = ctxA.getStartCalls();
    const mainUrlsBeforeA = ctxA.mainWin.urls.length;

    await ctxA.controller.startAppUpdate();

    expect(ctxA.getStopCalls()).toBe(1);
    expect(ctxA.getStartCalls()).toBe(startsBeforeA + 1);
    expect(ctxA.getLauncherState()).toBe("ready");
    expect(ctxA.getExitCalls()).toBe(0);
    expect(loadPendingUpdate(ctxA.userDataDir)).toBeNull();
    // Staging directory cleaned up
    let remainingStagesA: string[] = [];
    try {
      remainingStagesA = fs
        .readdirSync(updatesRootDir(ctxA.userDataDir))
        .filter((e) => e.startsWith("stage-"));
    } catch {
      remainingStagesA = [];
    }
    expect(remainingStagesA).toEqual([]);
    // Chat page reloaded with fresh server token!
    expect(ctxA.mainWin.urls.length).toBeGreaterThan(mainUrlsBeforeA);
    expect(ctxA.mainWin.getURL()).toContain("http://127.0.0.1:45678/");
    expect(ctxA.mainWin.getURL()).not.toContain("tok-1");
    // Error screen has Try Again, Download manually, Close (NOT stuck on "Installing…")
    const htmlA = ctxA.updateWins[0]!.lastDecodedHtml();
    expect(htmlA).not.toContain("Installing Mel");
    expect(htmlA).toContain("Could not install update");
    expect(htmlA).toContain("ENOSPC");
    expect(htmlA).toContain("Try Again");
    expect(htmlA).toContain("Download manually");
    expect(htmlA).toContain("Close");

    // Case B: spawnSwapHelper throws AFTER launcher.stop()
    const ctxB = setupControllerForUpdateTests({
      spawnSwapHelperFn: () => {
        throw new Error("EACCES: cannot spawn swap helper");
      },
    });
    await ctxB.controller.onAppReady();
    ctxB.mainWin.loadURL("http://127.0.0.1:45678/#token=tok-1");
    await ctxB.controller.checkForUpdates();
    const startsBeforeB = ctxB.getStartCalls();
    const mainUrlsBeforeB = ctxB.mainWin.urls.length;

    await ctxB.controller.startAppUpdate();

    expect(ctxB.getStopCalls()).toBe(1);
    expect(ctxB.getStartCalls()).toBe(startsBeforeB + 1);
    expect(ctxB.getLauncherState()).toBe("ready");
    expect(ctxB.getExitCalls()).toBe(0);
    expect(loadPendingUpdate(ctxB.userDataDir)).toBeNull();
    expect(ctxB.mainWin.urls.length).toBeGreaterThan(mainUrlsBeforeB);
    const htmlB = ctxB.updateWins[0]!.lastDecodedHtml();
    expect(htmlB).toContain("EACCES: cannot spawn swap helper");
    expect(htmlB).toContain("Try Again");
    expect(htmlB).toContain("Download manually");
    expect(htmlB).toContain("Close");
  });

  it("buildSwapHelperScript reopens installed old app once and records reason on all three failure exits (timeout after old process exits, staged app missing, old app unmovable) and uses F222 copy-then-two-renames", async () => {
    const tmp = makeTempDir("mel-pr2-swap-exits-");

    const makeCase = (name: string) => {
      const root = path.join(tmp, name);
      const appsDir = path.join(root, "Applications");
      const userDataDir = path.join(root, "ud");
      const stagingDir = path.join(updatesRootDir(userDataDir), `stage-${name}`);
      fs.mkdirSync(appsDir, { recursive: true });
      fs.mkdirSync(stagingDir, { recursive: true });
      const appPath = path.join(appsDir, "Mel.app");
      const backupAppPath = path.join(appsDir, `.Mel.app.old-${name}`);
      const stagedAppPath = path.join(stagingDir, "extracted", "Mel.app");
      fs.mkdirSync(appPath, { recursive: true });
      fs.writeFileSync(path.join(appPath, "version.txt"), "0.13.0", "utf-8");
      const launchLog = path.join(root, "launches.log");
      const pending: PendingUpdateState = {
        schemaVersion: 1,
        id: name,
        phase: "replacing",
        fromVersion: "0.13.0",
        toVersion: "0.14.0",
        appPath,
        backupAppPath,
        stagingDir,
        stagedAppPath,
        bootAckPath: path.join(updatesRootDir(userDataDir), `ack-${name}.json`),
        helperLogPath: path.join(userDataDir, `${name}.log`),
        startedAt: new Date().toISOString(),
        canGoBack: true,
      };
      savePendingUpdate(userDataDir, pending);
      return { root, appsDir, userDataDir, appPath, backupAppPath, stagedAppPath, launchLog, pending };
    };

    // F222 static check: copy to sibling incoming path happens BEFORE moving old app aside, then two renames.
    const cCheck = makeCase("f222-order");
    const swapScript = buildSwapHelperScript({
      oldPid: 99999,
      pending: cCheck.pending,
      pendingJsonPath: pendingUpdateFilePath(cCheck.userDataDir),
    });
    const copyIdx = swapScript.indexOf('/usr/bin/ditto "$STAGED_APP" "$INCOMING_PATH"');
    const mvOldIdx = swapScript.indexOf('mv "$APP_PATH" "$BACKUP_PATH"');
    const mvNewIdx = swapScript.indexOf('mv "$INCOMING_PATH" "$APP_PATH"');
    expect(copyIdx).toBeGreaterThan(-1);
    expect(mvOldIdx).toBeGreaterThan(copyIdx);
    expect(mvNewIdx).toBeGreaterThan(mvOldIdx);

    // Exit 1: Old process didn't quit in time -> must NOT reopen while alive, then reopens ONCE after old process exits!
    const c1 = makeCase("timeout");
    fs.mkdirSync(c1.stagedAppPath, { recursive: true });
    fs.writeFileSync(path.join(c1.stagedAppPath, "version.txt"), "0.14.0", "utf-8");
    const slowOldProc = childProcess.spawn(process.execPath, ["-e", "setTimeout(() => {}, 30000)"], {
      stdio: "ignore",
    });
    try {
      spawnSwapHelper({
        oldPid: slowOldProc.pid!,
        pending: c1.pending,
        pendingJsonPath: pendingUpdateFilePath(c1.userDataDir),
        exitTimeoutSec: 1,
        postTimeoutWaitSec: 5,
        launchCmdOverride: `printf '%s\\n' "$(cat "$APP_PATH/version.txt")" >> '${c1.launchLog}'`,
      });
      // Wait until timeout fires while slowOldProc (30s) is STILL alive (F229):
      await vi.waitFor(
        () => {
          expect(loadPendingUpdate(c1.userDataDir)?.phase).toBe("failed");
        },
        { timeout: 8_000, interval: 50 },
      );
      // Old process is still alive -> MUST NOT have reopened yet!
      expect(readLinesIfPresent(c1.launchLog)).toEqual([]);
      slowOldProc.kill("SIGKILL");
      // Once slowOldProc finishes exiting, helper reopens installed 0.13.0 ONCE!
      await vi.waitFor(
        () => {
          expect(readLinesIfPresent(c1.launchLog)).toEqual(["0.13.0"]);
        },
        { timeout: 4_000, interval: 50 },
      );
      expect(fs.readFileSync(path.join(c1.appPath, "version.txt"), "utf-8")).toBe("0.13.0");
      const rec1 = reconcilePendingUpdateOnStartup({
        userDataDir: c1.userDataDir,
        currentVersion: "0.13.0",
      });
      expect(rec1.action).toBe("update_failed");
      expect(rec1.notice).toMatch(/did not finish quitting in time/i);
    } finally {
      try {
        slowOldProc.kill("SIGKILL");
      } catch {
        // ignore if already exited
      }
    }

    // Exit 2: Staged app missing -> records reason and reopens old app ONCE.
    const c2 = makeCase("missing-staged");
    // (intentionally do NOT create c2.stagedAppPath)
    const fastProc2 = childProcess.spawn(process.execPath, ["-e", "process.exit(0)"], {
      stdio: "ignore",
    });
    spawnSwapHelper({
      oldPid: fastProc2.pid!,
      pending: c2.pending,
      pendingJsonPath: pendingUpdateFilePath(c2.userDataDir),
      exitTimeoutSec: 5,
      launchCmdOverride: `printf '%s\\n' "$(cat "$APP_PATH/version.txt")" >> '${c2.launchLog}'`,
    });
    await vi.waitFor(
      () => {
        expect(readLinesIfPresent(c2.launchLog)).toEqual(["0.13.0"]);
      },
      { timeout: 4_000, interval: 50 },
    );
    const rec2 = reconcilePendingUpdateOnStartup({
      userDataDir: c2.userDataDir,
      currentVersion: "0.13.0",
    });
    expect(rec2.action).toBe("update_failed");
    expect(rec2.notice).toMatch(/missing before installation/i);

    // Exit 3: Old app couldn't be moved (macOS uchg immutable flag on Mel.app) -> incoming copy cleaned, old app untouched, reopened ONCE!
    if (process.platform === "darwin") {
      const c3 = makeCase("unmovable-old");
      fs.mkdirSync(c3.stagedAppPath, { recursive: true });
      fs.writeFileSync(path.join(c3.stagedAppPath, "version.txt"), "0.14.0", "utf-8");
      childProcess.execFileSync("chflags", ["uchg", c3.appPath]);
      try {
        const fastProc3 = childProcess.spawn(process.execPath, ["-e", "process.exit(0)"], {
          stdio: "ignore",
        });
        spawnSwapHelper({
          oldPid: fastProc3.pid!,
          pending: c3.pending,
          pendingJsonPath: pendingUpdateFilePath(c3.userDataDir),
          exitTimeoutSec: 5,
          launchCmdOverride: `printf '%s\\n' "$(cat "$APP_PATH/version.txt")" >> '${c3.launchLog}'`,
        });
        await vi.waitFor(
          () => {
            expect(readLinesIfPresent(c3.launchLog)).toEqual(["0.13.0"]);
          },
          { timeout: 5_000, interval: 50 },
        );
        expect(fs.existsSync(incomingAppPathForPending(c3.pending))).toBe(false);
        expect(fs.existsSync(c3.backupAppPath)).toBe(false);
        const rec3 = reconcilePendingUpdateOnStartup({
          userDataDir: c3.userDataDir,
          currentVersion: "0.13.0",
        });
        expect(rec3.action).toBe("update_failed");
        expect(rec3.notice).toMatch(/Could not move the existing Mel\.app/i);
      } finally {
        childProcess.execFileSync("chflags", ["nouchg", c3.appPath]);
      }
    }
  }, 20_000);

  it("buildRollbackHelperScript reopens installed app once with failure reason on timeout, missing backup, and unmovable app", async () => {
    const tmp = makeTempDir("mel-pr2-rb-exits-");

    const makeRbCase = (name: string) => {
      const root = path.join(tmp, name);
      const appsDir = path.join(root, "Applications");
      const userDataDir = path.join(root, "ud");
      fs.mkdirSync(appsDir, { recursive: true });
      fs.mkdirSync(userDataDir, { recursive: true });
      const appPath = path.join(appsDir, "Mel.app");
      const backupAppPath = path.join(appsDir, `.Mel.app.old-${name}`);
      fs.mkdirSync(appPath, { recursive: true });
      fs.writeFileSync(path.join(appPath, "version.txt"), "0.14.0", "utf-8");
      const launchLog = path.join(root, "launches.log");
      const pending: PendingUpdateState = {
        schemaVersion: 1,
        id: name,
        phase: "awaiting_engine",
        fromVersion: "0.13.0",
        toVersion: "0.14.0",
        appPath,
        backupAppPath,
        stagingDir: path.join(updatesRootDir(userDataDir), `stage-${name}`),
        stagedAppPath: path.join(updatesRootDir(userDataDir), `stage-${name}`, "extracted", "Mel.app"),
        bootAckPath: path.join(updatesRootDir(userDataDir), `ack-${name}.json`),
        helperLogPath: path.join(userDataDir, `${name}.log`),
        startedAt: new Date().toISOString(),
        canGoBack: true,
      };
      savePendingUpdate(userDataDir, pending);
      return { root, appsDir, userDataDir, appPath, backupAppPath, launchLog, pending };
    };

    // Static check: rollback helper stops processes from new app path (F220) and reopens on error.
    const rbScript = buildRollbackHelperScript({
      currentPid: 123,
      pending: makeRbCase("static").pending,
      pendingJsonPath: "/tmp/pending.json",
    });
    expect(rbScript).toContain("stop_processes_from_path");
    expect(rbScript).toContain("reopen_installed_once");

    // 1. Rollback timeout: waits until curProc exits, then reopens 0.14.0 once with failureReason
    const r1 = makeRbCase("rb-timeout");
    fs.mkdirSync(r1.backupAppPath, { recursive: true });
    const slowCur = childProcess.spawn(process.execPath, ["-e", "setTimeout(() => {}, 30000)"], {
      stdio: "ignore",
    });
    try {
      spawnRollbackHelper({
        currentPid: slowCur.pid!,
        pending: r1.pending,
        pendingJsonPath: pendingUpdateFilePath(r1.userDataDir),
        exitTimeoutSec: 1,
        postTimeoutWaitSec: 5,
        launchCmdOverride: `printf '%s\\n' "$(cat "$APP_PATH/version.txt")" >> '${r1.launchLog}'`,
      });
      await vi.waitFor(
        () => {
          expect(loadPendingUpdate(r1.userDataDir)?.failureReason).toMatch(
            /did not finish quitting/i,
          );
        },
        { timeout: 8_000, interval: 50 },
      );
      expect(readLinesIfPresent(r1.launchLog)).toEqual([]);
      slowCur.kill("SIGKILL");
      await vi.waitFor(
        () => {
          expect(readLinesIfPresent(r1.launchLog)).toEqual(["0.14.0"]);
        },
        { timeout: 4_000, interval: 50 },
      );
      const recR1 = reconcilePendingUpdateOnStartup({
        userDataDir: r1.userDataDir,
        currentVersion: "0.14.0",
      });
      expect(recR1.action).toBe("continue_engine_update");
      expect(recR1.notice).toMatch(/did not finish quitting/i);
    } finally {
      try {
        slowCur.kill("SIGKILL");
      } catch {
        // ignore if already exited
      }
    }

    // 2. Rollback missing backup: reopens 0.14.0 once and sets canGoBack: false + failureReason
    const r2 = makeRbCase("rb-missing-backup");
    const fast2 = childProcess.spawn(process.execPath, ["-e", "process.exit(0)"], {
      stdio: "ignore",
    });
    spawnRollbackHelper({
      currentPid: fast2.pid!,
      pending: r2.pending,
      pendingJsonPath: pendingUpdateFilePath(r2.userDataDir),
      exitTimeoutSec: 5,
      launchCmdOverride: `printf '%s\\n' "$(cat "$APP_PATH/version.txt")" >> '${r2.launchLog}'`,
    });
    await vi.waitFor(
      () => {
        expect(readLinesIfPresent(r2.launchLog)).toEqual(["0.14.0"]);
      },
      { timeout: 4_000, interval: 50 },
    );
    expect(loadPendingUpdate(r2.userDataDir)?.canGoBack).toBe(false);
    const recR2 = reconcilePendingUpdateOnStartup({
      userDataDir: r2.userDataDir,
      currentVersion: "0.14.0",
    });
    expect(recR2.action).toBe("continue_engine_update");
    expect(recR2.notice).toMatch(/backup.*missing/i);

    // 3. Rollback move failed (uchg on appPath): reopens 0.14.0 once with failureReason
    if (process.platform === "darwin") {
      const r3 = makeRbCase("rb-move-failed");
      fs.mkdirSync(r3.backupAppPath, { recursive: true });
      childProcess.execFileSync("chflags", ["uchg", r3.appPath]);
      try {
        const fast3 = childProcess.spawn(process.execPath, ["-e", "process.exit(0)"], {
          stdio: "ignore",
        });
        spawnRollbackHelper({
          currentPid: fast3.pid!,
          pending: r3.pending,
          pendingJsonPath: pendingUpdateFilePath(r3.userDataDir),
          exitTimeoutSec: 5,
          launchCmdOverride: `printf '%s\\n' "$(cat "$APP_PATH/version.txt")" >> '${r3.launchLog}'`,
        });
        await vi.waitFor(
          () => {
            expect(readLinesIfPresent(r3.launchLog)).toEqual(["0.14.0"]);
          },
          { timeout: 4_000, interval: 50 },
        );
        const recR3 = reconcilePendingUpdateOnStartup({
          userDataDir: r3.userDataDir,
          currentVersion: "0.14.0",
        });
        expect(recR3.action).toBe("continue_engine_update");
        expect(recR3.notice).toMatch(/Could not restore Mel/i);
      } finally {
        childProcess.execFileSync("chflags", ["nouchg", r3.appPath]);
      }
    }
  }, 20_000);

  it.skipIf(process.platform !== "darwin")(
    "F220: stops a slow process running from the new app's path before restoring old app, and prevents a late-starting new version from overwriting pending-update.json",
    async () => {
    const tmp = makeTempDir("mel-f220-");
    const appsDir = path.join(tmp, "Applications");
    const userDataDir = path.join(tmp, "ud");
    const stagingDir = path.join(updatesRootDir(userDataDir), "stage-f220");
    fs.mkdirSync(appsDir, { recursive: true });
    fs.mkdirSync(stagingDir, { recursive: true });

    const appPath = path.join(appsDir, "Mel.app");
    const backupAppPath = path.join(appsDir, ".Mel.app.old-f220");
    const stagedAppPath = path.join(stagingDir, "extracted", "Mel.app");
    const latePidFile = path.join(tmp, "late-new.pid");
    const lateClobberFile = path.join(tmp, "late-clobbered.txt");
    const launchLog = path.join(tmp, "launches.log");

    // Old 0.13.0 app
    fs.mkdirSync(path.join(appPath, "Contents", "MacOS"), { recursive: true });
    fs.writeFileSync(path.join(appPath, "version.txt"), "0.13.0", "utf-8");

    // Staged 0.14.0 app with an executable that hangs (never writes bootAck) and would clobber after 2.5s if not killed!
    fs.mkdirSync(path.join(stagedAppPath, "Contents", "MacOS"), { recursive: true });
    fs.writeFileSync(path.join(stagedAppPath, "version.txt"), "0.14.0", "utf-8");
    const lateExec = path.join(stagedAppPath, "Contents", "MacOS", "Mel");
    fs.writeFileSync(
      lateExec,
      `#!/bin/sh
echo $$ > '${latePidFile}'
sleep 2.5
echo clobbered > '${lateClobberFile}'
`,
      { mode: 0o755 },
    );

    const pending: PendingUpdateState = {
      schemaVersion: 1,
      id: "f220",
      phase: "replacing",
      fromVersion: "0.13.0",
      toVersion: "0.14.0",
      appPath,
      backupAppPath,
      stagingDir,
      stagedAppPath,
      bootAckPath: path.join(updatesRootDir(userDataDir), "ack-f220.json"),
      helperLogPath: path.join(userDataDir, "f220.log"),
      startedAt: new Date().toISOString(),
      canGoBack: true,
    };
    savePendingUpdate(userDataDir, pending);

    const oldProc = childProcess.spawn(process.execPath, ["-e", "process.exit(0)"], {
      stdio: "ignore",
    });

    // When launching 0.14.0, spawn its executable in background; when launching restored 0.13.0, just log it.
    const launchCmd = `VER="$(cat "$APP_PATH/version.txt")"; printf '%s\\n' "$VER" >> '${launchLog}'; if [ "$VER" = "0.14.0" ]; then "$APP_PATH/Contents/MacOS/Mel" </dev/null >/dev/null 2>&1 & fi`;
    spawnSwapHelper({
      oldPid: oldProc.pid!,
      pending,
      pendingJsonPath: pendingUpdateFilePath(userDataDir),
      bootTimeoutSec: 1,
      exitTimeoutSec: 5,
      launchCmdOverride: launchCmd,
    });

    await vi.waitFor(
      () => {
        expect(loadPendingUpdate(userDataDir)?.rolledBack).toBe(true);
        expect(readLinesIfPresent(launchLog)).toEqual(["0.14.0", "0.13.0"]);
      },
      { timeout: 8_000, interval: 100 },
    );

    // Late-starting 0.14.0 process was started and then KILLED by the helper before restoring 0.13.0!
    const latePid = Number(fs.readFileSync(latePidFile, "utf-8").trim());
    expect(Number.isInteger(latePid) && latePid > 0).toBe(true);
    let stillAlive = false;
    try {
      process.kill(latePid, 0);
      stillAlive = true;
    } catch {
      stillAlive = false;
    }
    expect(stillAlive).toBe(false);
    expect(fs.existsSync(lateClobberFile)).toBe(false);
    expect(fs.readFileSync(path.join(appPath, "version.txt"), "utf-8")).toBe("0.13.0");

    // Layer B: Even if a late-starting 0.14.0 calls reconcilePendingUpdateOnStartup after rollback,
    // it MUST NOT overwrite or clear pending-update.json!
    const beforeRaw = fs.readFileSync(pendingUpdateFilePath(userDataDir), "utf-8");
    const lateRec = reconcilePendingUpdateOnStartup({
      userDataDir,
      currentVersion: "0.14.0",
    });
    expect(lateRec.action).toBe("abort_late_new_version");
    expect(fs.readFileSync(pendingUpdateFilePath(userDataDir), "utf-8")).toBe(beforeRaw);

    // And when the restored 0.13.0 starts next, it still gets the rollback notice!
    const oldRec = reconcilePendingUpdateOnStartup({
      userDataDir,
      currentVersion: "0.13.0",
    });
    expect(oldRec.action).toBe("rollback_completed");
    expect(oldRec.notice).toMatch(/restored v0\.13\.0/i);

    // Layer B2: If Mel.app/Contents/Info.plist on disk was already restored to 0.13.0 while pending is still "replacing",
    // late-starting 0.14.0 also refuses to overwrite pending-update.json.
    if (process.platform === "darwin") {
      const bundleDir = path.join(tmp, "disk-check");
      const diskApp = makeMinimalMacAppBundle({
        parentDir: bundleDir,
        version: "0.13.0",
        sign: false,
      });
      const ud2 = path.join(tmp, "ud2");
      const pending2: PendingUpdateState = {
        ...pending,
        id: "f220-disk",
        appPath: diskApp,
        phase: "replacing",
        rolledBack: false,
      };
      savePendingUpdate(ud2, pending2);
      const before2 = fs.readFileSync(pendingUpdateFilePath(ud2), "utf-8");
      const rec2 = reconcilePendingUpdateOnStartup({
        userDataDir: ud2,
        currentVersion: "0.14.0",
      });
      expect(rec2.action).toBe("abort_late_new_version");
      expect(fs.readFileSync(pendingUpdateFilePath(ud2), "utf-8")).toBe(before2);
    }
  });

  it("F221: runs ditto and codesign asynchronously and honours Cancel and closing the update window until the engine stops", async () => {
    const tmp = makeTempDir("mel-f221-");
    const key = generateKeypair();
    const validZipBytes = Buffer.from("PK\x03\x04async-cancel-test");
    const manifest = signUpdateManifest(
      {
        schemaVersion: 1,
        version: "0.14.0",
        filename: "Mel-0.14.0-macos-arm64.zip",
        size: validZipBytes.byteLength,
        sha256: sha256Buffer(validZipBytes),
        minMacOS: "13.0",
      },
      key.privateKeyPem,
    );

    // 1. Pre-aborted AbortSignal cancels extractZipWithDittoAsync and verifyExtractedAppBundleAsync immediately.
    const preAborted = new AbortController();
    preAborted.abort();
    await expect(
      extractZipWithDittoAsync(path.join(tmp, "a.zip"), path.join(tmp, "out"), preAborted.signal),
    ).rejects.toMatchObject({ name: "AbortError" });
    await expect(
      verifyExtractedAppBundleAsync({
        stagedAppPath: path.join(tmp, "Mel.app"),
        expectedVersion: "0.14.0",
        currentVersion: "0.13.0",
        signal: preAborted.signal,
      }),
    ).rejects.toMatchObject({ name: "AbortError" });

    // 2. Cancelling mid-extract (async) inside startDownloadAndVerifyUpdate aborts and cleans up staging.
    const stageExtract = path.join(tmp, "stage-cancel-extract");
    let extractSignalAborted = false;
    const handleExtract = startDownloadAndVerifyUpdate({
      manifest,
      downloadUrl: "https://github.com/a-ramakrishnan/maverick_harness/releases/download/v0.14.0/Mel-0.14.0-macos-arm64.zip",
      allowCustomHost: false,
      currentVersion: "0.13.0",
      stagingDir: stageExtract,
      requiredFreeBytesOverride: 1024,
      getFreeBytesFn: () => 10 * 1024 * 1024,
      fetchImpl: (async () => new Response(validZipBytes, { status: 200 })) as unknown as typeof fetch,
      extractZipFn: async (_zip, _dir, signal) => {
        await new Promise<void>((_resolve, reject) => {
          signal?.addEventListener(
            "abort",
            () => {
              extractSignalAborted = true;
              const err = new Error("aborted");
              err.name = "AbortError";
              reject(err);
            },
            { once: true },
          );
          setTimeout(() => handleExtract.cancel(), 30);
        });
      },
    });
    const outExtract = await handleExtract.promise;
    expect(extractSignalAborted).toBe(true);
    expect(outExtract.ok).toBe(false);
    if (!outExtract.ok) expect(outExtract.code).toBe("cancelled");
    expect(fs.existsSync(stageExtract)).toBe(false);

    // 3. Cancelling mid-verify (async codesign step) aborts and cleans up staging.
    const stageVerify = path.join(tmp, "stage-cancel-verify");
    let verifySignalAborted = false;
    const handleVerify = startDownloadAndVerifyUpdate({
      manifest,
      downloadUrl: "https://github.com/a-ramakrishnan/maverick_harness/releases/download/v0.14.0/Mel-0.14.0-macos-arm64.zip",
      allowCustomHost: false,
      currentVersion: "0.13.0",
      stagingDir: stageVerify,
      requiredFreeBytesOverride: 1024,
      getFreeBytesFn: () => 10 * 1024 * 1024,
      fetchImpl: (async () => new Response(validZipBytes, { status: 200 })) as unknown as typeof fetch,
      extractZipFn: async (_zip, dir) => {
        fs.mkdirSync(path.join(dir, "Mel.app"), { recursive: true });
      },
      verifyAppBundleFn: async ({ signal }) => {
        return await new Promise((_resolve, reject) => {
          signal?.addEventListener(
            "abort",
            () => {
              verifySignalAborted = true;
              const err = new Error("aborted");
              err.name = "AbortError";
              reject(err);
            },
            { once: true },
          );
          setTimeout(() => handleVerify.cancel(), 30);
        });
      },
    });
    const outVerify = await handleVerify.promise;
    expect(verifySignalAborted).toBe(true);
    expect(outVerify.ok).toBe(false);
    if (!outVerify.ok) expect(outVerify.code).toBe("cancelled");
    expect(fs.existsSync(stageVerify)).toBe(false);

    // 4. In DesktopAppController.startAppUpdate: clicking Cancel during snapshotWindowStorage (AFTER download, BEFORE engine stops)
    //    aborts without stopping engine, cleans staging & pending state, and restores the available-update screen!
    let resolveSnap!: () => void;
    const snapStarted = new Promise<void>((r) => {
      resolveSnap = r;
    });
    let releaseSnap!: () => void;
    const ctxCancel = setupControllerForUpdateTests({
      captureLocalStorageFn: async () => {
        resolveSnap();
        await new Promise<void>((r) => {
          releaseSnap = r;
        });
        return {};
      },
    });
    await ctxCancel.controller.onAppReady();
    (ctxCancel.controller as unknown as { setAllowedOrigin(o: string): void }).setAllowedOrigin(
      "http://127.0.0.1:45678",
    );
    ctxCancel.mainWin.loadURL("http://127.0.0.1:45678/");
    await ctxCancel.controller.checkForUpdates();

    const updatePromise = ctxCancel.controller.startAppUpdate();
    await snapStarted;
    // Preparing screen STILL offers Cancel before engine stops!
    expect(ctxCancel.updateWins[0]!.lastDecodedHtml()).toContain("mel-action://cancel-update");
    ctxCancel.updateWins[0]!.simulateNavigate("mel-action://cancel-update");
    releaseSnap();
    await updatePromise;

    expect(ctxCancel.getStopCalls()).toBe(0);
    expect(ctxCancel.getExitCalls()).toBe(0);
    expect(loadPendingUpdate(ctxCancel.userDataDir)).toBeNull();
    expect(ctxCancel.updateWins[0]!.lastDecodedHtml()).toContain("mel-action://start-update");

    // 5. Closing the update window during snapshotWindowStorage (BEFORE engine stops) also cancels without stopping engine!
    let resolveSnap2!: () => void;
    const snapStarted2 = new Promise<void>((r) => {
      resolveSnap2 = r;
    });
    let releaseSnap2!: () => void;
    const ctxClose = setupControllerForUpdateTests({
      captureLocalStorageFn: async () => {
        resolveSnap2();
        await new Promise<void>((r) => {
          releaseSnap2 = r;
        });
        return {};
      },
    });
    await ctxClose.controller.onAppReady();
    (ctxClose.controller as unknown as { setAllowedOrigin(o: string): void }).setAllowedOrigin(
      "http://127.0.0.1:45678",
    );
    ctxClose.mainWin.loadURL("http://127.0.0.1:45678/");
    await ctxClose.controller.checkForUpdates();

    const updatePromise2 = ctxClose.controller.startAppUpdate();
    await snapStarted2;
    ctxClose.updateWins[0]!.close();
    releaseSnap2();
    await updatePromise2;

    expect(ctxClose.getStopCalls()).toBe(0);
    expect(ctxClose.getExitCalls()).toBe(0);
    expect(loadPendingUpdate(ctxClose.userDataDir)).toBeNull();
  });

  it("F224: reconcilePendingUpdateOnStartup case 4 deletes backup when running version is neither old nor new and Mel.app exists (and keeps backup if Mel.app is missing)", () => {
    const tmp = makeTempDir("mel-f224-");
    const appsDir = path.join(tmp, "Applications");
    const userDataDir = path.join(tmp, "ud");
    fs.mkdirSync(appsDir, { recursive: true });
    fs.mkdirSync(userDataDir, { recursive: true });

    const appPath = path.join(appsDir, "Mel.app");
    const backupAppPath = path.join(appsDir, ".Mel.app.old-f224");
    fs.mkdirSync(appPath, { recursive: true });
    fs.mkdirSync(backupAppPath, { recursive: true });

    const basePending: PendingUpdateState = {
      schemaVersion: 1,
      id: "f224",
      phase: "awaiting_engine",
      fromVersion: "0.13.0",
      toVersion: "0.14.0",
      appPath,
      backupAppPath,
      stagingDir: path.join(updatesRootDir(userDataDir), "stage-f224"),
      stagedAppPath: path.join(updatesRootDir(userDataDir), "stage-f224", "extracted", "Mel.app"),
      bootAckPath: path.join(updatesRootDir(userDataDir), "ack-f224.json"),
      helperLogPath: path.join(userDataDir, "f224.log"),
      startedAt: new Date().toISOString(),
      canGoBack: true,
    };
    savePendingUpdate(userDataDir, basePending);

    // Running version 0.15.0 (neither 0.13.0 nor 0.14.0) with Mel.app present -> deletes backup!
    const rec = reconcilePendingUpdateOnStartup({
      userDataDir,
      currentVersion: "0.15.0",
    });
    expect(rec.action).toBe("cleaned_stale_replace");
    expect(fs.existsSync(backupAppPath)).toBe(false);
    expect(loadPendingUpdate(userDataDir)).toBeNull();

    // If Mel.app is missing, backup is NOT deleted!
    fs.rmSync(appPath, { recursive: true, force: true });
    fs.mkdirSync(backupAppPath, { recursive: true });
    savePendingUpdate(userDataDir, basePending);
    const recMissing = reconcilePendingUpdateOnStartup({
      userDataDir,
      currentVersion: "0.15.0",
    });
    expect(recMissing.action).toBe("cleaned_stale_replace");
    expect(fs.existsSync(backupAppPath)).toBe(true);
  });

  it("F226: requiredFreeBytesForUpdate reserves ~6x the zip size to cover zip, extracted app, and sibling copy", () => {
    const zipSize = 150 * 1024 * 1024; // 150 MB
    const required = requiredFreeBytesForUpdate(zipSize);
    expect(required).toBeGreaterThanOrEqual(zipSize * 6);
    expect(required).toBe(zipSize * 6 + 64 * 1024 * 1024);

    // 5x zip size is not enough; 7x passes.
    const tooSmall = checkFreeSpaceForUpdate({
      dirs: ["/tmp"],
      zipSize,
      getFreeBytesFn: () => zipSize * 5,
    });
    expect(tooSmall.ok).toBe(false);

    const enough = checkFreeSpaceForUpdate({
      dirs: ["/tmp"],
      zipSize,
      getFreeBytesFn: () => zipSize * 7,
    });
    expect(enough.ok).toBe(true);
  });

  it("F227: presentWarningDialogAttachedToMainWindow waits for the main window page to load past the starting spinner, then attaches to it", async () => {
    const spinnerUrl = buildStartingPageDataUrl();
    const errorPageUrl = buildStartingPageDataUrl({
      heading: "Install Mel",
      subtitle: "Ready",
      showSpinner: false,
    });
    expect(isTransientStartingSpinnerUrl(spinnerUrl)).toBe(true);
    expect(isTransientStartingSpinnerUrl(errorPageUrl)).toBe(false);
    expect(isTransientStartingSpinnerUrl("http://127.0.0.1:45678/")).toBe(false);

    // 1. Main window is initially showing the transient "Starting Mel…" spinner -> warning waits until Web UI loads, then attaches!
    let curUrl = spinnerUrl;
    let loading = true;
    const loadListeners = new Set<() => void>();
    const closeListeners = new Set<() => void>();
    const fakeWin: WarningParentWindowLike = {
      isDestroyed: () => false,
      isLoading: () => loading,
      getURL: () => curUrl,
      onDidFinishLoad: (cb) => {
        loadListeners.add(cb);
        return () => loadListeners.delete(cb);
      },
      onClosed: (cb) => {
        closeListeners.add(cb);
        return () => closeListeners.delete(cb);
      },
    };

    const attachedCalls: Array<{ win: WarningParentWindowLike; opts: WarningDialogOptions }> = [];
    const unattachedCalls: WarningDialogOptions[] = [];

    const dlgPromise = presentWarningDialogAttachedToMainWindow({
      title: "Previous version of Mel restored",
      detail: "Mel v0.14.0 did not open cleanly.",
      ensureAppReady: async () => {},
      getMainWindow: () => fakeWin,
      showAttached: async (w, opts) => {
        attachedCalls.push({ win: w, opts });
      },
      showUnattached: async (opts) => {
        unattachedCalls.push(opts);
      },
      waitForLoadMs: 2_000,
    });

    // Spinner finishes loading -> must STILL wait for the actual page!
    await new Promise((r) => setTimeout(r, 20));
    loading = false;
    for (const cb of [...loadListeners]) cb();
    await new Promise((r) => setTimeout(r, 20));
    expect(attachedCalls).toHaveLength(0);
    expect(unattachedCalls).toHaveLength(0);

    // Now the actual Web UI loads -> dialog immediately attaches to fakeWin!
    curUrl = "http://127.0.0.1:45678/";
    for (const cb of [...loadListeners]) cb();
    await dlgPromise;

    expect(attachedCalls).toHaveLength(1);
    expect(attachedCalls[0]!.win).toBe(fakeWin);
    expect(attachedCalls[0]!.opts.title).toBe("Previous version of Mel restored");
    expect(unattachedCalls).toHaveLength(0);

    // 2. When the main window is already loaded, attaches immediately without waiting.
    const immediateAttached: WarningDialogOptions[] = [];
    await presentWarningDialogAttachedToMainWindow({
      title: "Cannot open folder in Mel",
      detail: "Home folder is not allowed.",
      ensureAppReady: async () => {},
      getMainWindow: () => fakeWin,
      showAttached: async (_w, opts) => {
        immediateAttached.push(opts);
      },
      showUnattached: async () => {},
    });
    expect(immediateAttached).toHaveLength(1);
  });
});
