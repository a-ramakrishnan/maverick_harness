import { spawnSync } from "node:child_process";
import * as crypto from "node:crypto";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";

import { MelServerLauncher, type SimpleHealthClient } from "../../shared/mel-launcher";
import {
  DesktopAppController,
  type ManagedUpdateWindow,
  type ManagedWindow,
} from "../src/appController";
import { MEL_RELEASES_URL } from "../src/appVersion";
import { DesktopLogger } from "../src/logger";
import { STARTING_PAGE_DATA_PREFIX } from "../src/security";
import {
  checkForMelUpdate,
  DEFAULT_UPDATE_API_URL,
  resolveUpdateFeedConfig,
  UPDATE_CHECK_USER_AGENT,
} from "../src/updateChecker";
import {
  signUpdateManifest,
  UPDATE_MANIFEST_FILENAME,
  verifySignedUpdateManifest,
  type UpdateManifestPayload,
} from "../src/updateSigning";
import { buildUpdateWindowDataUrl } from "../src/updateWindowPage";

const repoRoot = path.resolve(__dirname, "..", "..");
const signScriptPath = path.join(repoRoot, "scripts", "sign-release-manifest.mjs");
const setupScriptPath = path.join(repoRoot, "scripts", "setup-release-signing.mjs");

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

class FakeMainWindow implements ManagedWindow {
  currentUrl = "";
  destroyed = false;
  willNavigateCb: ((url: string, preventDefault: () => void) => void) | null = null;
  windowOpenCb: ((url: string) => "deny") | null = null;

  loadURL(url: string): void {
    this.currentUrl = url;
  }
  getURL(): string {
    return this.currentUrl;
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
  simulateWindowOpen(url: string): "deny" | undefined {
    return this.windowOpenCb?.(url);
  }
}

class FakeUpdateWindow implements ManagedUpdateWindow {
  urls: string[] = [];
  destroyed = false;
  shown = false;
  focused = false;
  willNavigateCb: ((url: string, preventDefault: () => void) => void) | null = null;
  windowOpenCb: ((url: string) => "deny") | null = null;
  closedCb: (() => void) | null = null;

  loadURL(url: string): void {
    this.urls.push(url);
  }
  getURL(): string {
    return this.urls[this.urls.length - 1] ?? "";
  }
  show(): void {
    this.shown = true;
  }
  focus(): void {
    this.focused = true;
  }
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

afterEach(() => {
  while (tempDirs.length > 0) {
    const dir = tempDirs.pop()!;
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

describe("M51 PR 1: Ed25519 manifest signing and setup scripts", () => {
  it("verifies valid signed manifests and refuses tampered fields, wrong key, missing signature, and unconfigured key", () => {
    const keyA = generateKeypair();
    const keyB = generateKeypair();
    const payload: UpdateManifestPayload = {
      schemaVersion: 1,
      version: "0.14.0",
      filename: "Mel-0.14.0-macos-arm64.zip",
      size: 135_000_000,
      sha256: "a".repeat(64),
      minMacOS: "13.0",
    };

    const signed = signUpdateManifest(payload, keyA.privateKeyPem);
    const ok = verifySignedUpdateManifest(signed, keyA.publicKeyPem);
    expect(ok.ok).toBe(true);
    if (ok.ok) {
      expect(ok.manifest.version).toBe("0.14.0");
      expect(ok.manifest.minMacOS).toBe("13.0");
    }

    // Tampered file / size / sha256 / version / minMacOS -> refused
    expect(
      verifySignedUpdateManifest({ ...signed, size: signed.size + 1 }, keyA.publicKeyPem).ok,
    ).toBe(false);
    expect(
      verifySignedUpdateManifest({ ...signed, sha256: "b".repeat(64) }, keyA.publicKeyPem).ok,
    ).toBe(false);
    expect(
      verifySignedUpdateManifest({ ...signed, version: "0.15.0" }, keyA.publicKeyPem).ok,
    ).toBe(false);
    expect(
      verifySignedUpdateManifest({ ...signed, minMacOS: "14.0" }, keyA.publicKeyPem).ok,
    ).toBe(false);

    // Wrong public key -> refused
    expect(verifySignedUpdateManifest(signed, keyB.publicKeyPem).ok).toBe(false);

    // Missing / empty signature -> refused
    expect(verifySignedUpdateManifest({ ...signed, signature: "" }, keyA.publicKeyPem).ok).toBe(
      false,
    );
    const { signature: _dropped, ...withoutSig } = signed;
    expect(verifySignedUpdateManifest(withoutSig, keyA.publicKeyPem).ok).toBe(false);

    // Placeholder/unconfigured key -> refused
    expect(
      verifySignedUpdateManifest(signed, "UNCONFIGURED_MEL_UPDATE_PUBLIC_KEY").ok,
    ).toBe(false);
  });

  it("sign-release-manifest.mjs enforces missing/wrong key on --sign, detects changed zip on --verify, and succeeds on --practice", () => {
    const tmp = makeTempDir("mel-m51-sign-");
    const zipPath = path.join(tmp, "Mel-0.14.0-macos-arm64.zip");
    fs.writeFileSync(zipPath, Buffer.from("fake-zip-contents-v0.14.0"));
    const keyA = generateKeypair();
    const keyB = generateKeypair();
    const pubPath = path.join(tmp, "pub.pem");
    const manifestPath = path.join(tmp, UPDATE_MANIFEST_FILENAME);
    fs.writeFileSync(pubPath, keyA.publicKeyPem, "utf-8");

    // 1. Missing MEL_RELEASE_SIGNING_KEY fails loudly
    const missingEnv = { ...process.env };
    delete missingEnv["MEL_RELEASE_SIGNING_KEY"];
    const resMissing = spawnSync(
      process.execPath,
      [
        signScriptPath,
        "--sign",
        "--zip",
        zipPath,
        "--version",
        "0.14.0",
        "--public-key",
        pubPath,
        "--out",
        manifestPath,
      ],
      { env: missingEnv, encoding: "utf-8" },
    );
    expect(resMissing.status).toBe(1);
    expect(resMissing.stderr).toContain("MEL_RELEASE_SIGNING_KEY");

    // 2. Wrong private key (does not match public key) fails loudly and never prints private key
    const resWrongKey = spawnSync(
      process.execPath,
      [
        signScriptPath,
        "--sign",
        "--zip",
        zipPath,
        "--version",
        "0.14.0",
        "--public-key",
        pubPath,
        "--out",
        manifestPath,
      ],
      {
        env: { ...missingEnv, MEL_RELEASE_SIGNING_KEY: keyB.privateKeyPem },
        encoding: "utf-8",
      },
    );
    expect(resWrongKey.status).toBe(1);
    expect(resWrongKey.stderr).toContain("does not match");
    expect(resWrongKey.stdout + resWrongKey.stderr).not.toContain("PRIVATE KEY");

    // 3. Matching key signs and verifies cleanly (and never logs private key)
    const resOk = spawnSync(
      process.execPath,
      [
        signScriptPath,
        "--sign",
        "--zip",
        zipPath,
        "--version",
        "0.14.0",
        "--min-macos",
        "13.0",
        "--public-key",
        pubPath,
        "--out",
        manifestPath,
      ],
      {
        env: { ...missingEnv, MEL_RELEASE_SIGNING_KEY: keyA.privateKeyPem },
        encoding: "utf-8",
      },
    );
    expect(resOk.status).toBe(0);
    expect(resOk.stdout + resOk.stderr).not.toContain("PRIVATE KEY");
    const written = JSON.parse(fs.readFileSync(manifestPath, "utf-8"));
    expect(verifySignedUpdateManifest(written, keyA.publicKeyPem).ok).toBe(true);

    // 4. --verify passes on intact zip and FAILS if zip file is changed
    const resVerifyOk = spawnSync(
      process.execPath,
      [
        signScriptPath,
        "--verify",
        "--manifest",
        manifestPath,
        "--zip",
        zipPath,
        "--version",
        "0.14.0",
        "--public-key",
        pubPath,
      ],
      { encoding: "utf-8" },
    );
    expect(resVerifyOk.status).toBe(0);

    fs.writeFileSync(zipPath, Buffer.from("tampered-zip-contents-v0.14.0"));
    const resVerifyTampered = spawnSync(
      process.execPath,
      [
        signScriptPath,
        "--verify",
        "--manifest",
        manifestPath,
        "--zip",
        zipPath,
        "--version",
        "0.14.0",
        "--public-key",
        pubPath,
      ],
      { encoding: "utf-8" },
    );
    expect(resVerifyTampered.status).toBe(1);

    // 5. --practice runs full sign + verify + negative checks using a throwaway key
    const practiceOut = path.join(tmp, "practice-manifest.json");
    const resPractice = spawnSync(
      process.execPath,
      [
        signScriptPath,
        "--practice",
        "--zip",
        zipPath,
        "--version",
        "0.14.0",
        "--min-macos",
        "13.0",
        "--out",
        practiceOut,
      ],
      { env: missingEnv, encoding: "utf-8" },
    );
    expect(resPractice.status).toBe(0);
    expect(fs.existsSync(practiceOut)).toBe(true);
    expect(resPractice.stdout + resPractice.stderr).not.toContain("PRIVATE KEY");
  });

  it("setup-release-signing.mjs never prints private key and refuses backup paths inside the repo", () => {
    const tmp = makeTempDir("mel-m51-setup-");
    const safeBackup = path.join(tmp, "mel-backup.pem");

    // Dry-run with safe external backup succeeds and never prints any private key
    const resDry = spawnSync(
      process.execPath,
      [setupScriptPath, "--dry-run", "--backup", safeBackup],
      { encoding: "utf-8" },
    );
    expect(resDry.status).toBe(0);
    expect(resDry.stdout + resDry.stderr).not.toContain("BEGIN PRIVATE KEY");
    expect(resDry.stdout).toContain("MEL_RELEASE_SIGNING_KEY");

    // Backup path inside the repo is strictly refused
    const unsafeBackup = path.join(repoRoot, "desktop", "secret.pem");
    const resUnsafe = spawnSync(
      process.execPath,
      [setupScriptPath, "--dry-run", "--backup", unsafeBackup],
      { encoding: "utf-8" },
    );
    expect(resUnsafe.status).toBe(1);
    expect(resUnsafe.stderr).toContain("Refusing to save the private key inside the git repository");
  });
});

describe("M51 PR 1: main-process update checker", () => {
  it("refuses custom test server URL and custom public key in the packaged/released app", async () => {
    const tmp = makeTempDir("mel-m51-packaged-");
    const customKey = generateKeypair();
    const customKeyPath = path.join(tmp, "evil-pub.pem");
    fs.writeFileSync(customKeyPath, customKey.publicKeyPem, "utf-8");

    const env = {
      MEL_UPDATE_API_URL: "http://127.0.0.1:19999/releases/latest",
      MEL_UPDATE_PUBLIC_KEY_FILE: customKeyPath,
    };

    // Unpackaged dev/test mode accepts overrides
    const devCfg = resolveUpdateFeedConfig({ isPackaged: false, env });
    expect(devCfg.apiUrl).toBe("http://127.0.0.1:19999/releases/latest");
    expect(devCfg.publicKeyPem).toBe(customKey.publicKeyPem.trim());

    // Packaged/released app STRICTLY ignores both overrides
    const prodCfg = resolveUpdateFeedConfig({ isPackaged: true, env });
    expect(prodCfg.apiUrl).toBe(DEFAULT_UPDATE_API_URL);
    expect(prodCfg.publicKeyPem).not.toBe(customKey.publicKeyPem.trim());
    expect(prodCfg.allowCustomAssetHost).toBe(false);

    // End-to-end checkForMelUpdate in packaged mode NEVER contacts the test server address
    const requestedUrls: string[] = [];
    const fakeFetch = vi.fn(async (input: string | URL | Request) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
      requestedUrls.push(url);
      throw new Error("offline");
    });

    const res = await checkForMelUpdate({
      currentVersion: "0.13.0",
      isPackaged: true,
      env,
      fetchImpl: fakeFetch as unknown as typeof fetch,
    });
    expect(res.status).toBe("no_internet");
    expect(requestedUrls).toEqual([DEFAULT_UPDATE_API_URL]);
  });

  it("handles latest version, newer version with What's new, older version refusal, no internet, GitHub busy, and bad/missing signatures while sending zero user info", async () => {
    const tmp = makeTempDir("mel-m51-checker-");
    const key = generateKeypair();
    const wrongKey = generateKeypair();
    const pubPath = path.join(tmp, "pub.pem");
    fs.writeFileSync(pubPath, key.publicKeyPem, "utf-8");

    const env = {
      MEL_UPDATE_API_URL: "https://updates.example.test/releases/latest",
      MEL_UPDATE_PUBLIC_KEY_FILE: pubPath,
    };

    const makeMockFetch = (opts: {
      tag: string;
      body?: string;
      htmlUrl?: string;
      manifestObj?: Record<string, unknown> | null;
      zipSize?: number;
      releaseStatus?: number;
      throwNetwork?: boolean;
      captureInit?: (url: string, init?: RequestInit) => void;
    }) => {
      return vi.fn(async (input: string | URL | Request, init?: RequestInit) => {
        const url =
          typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
        opts.captureInit?.(url, init);
        if (opts.throwNetwork) {
          throw new TypeError("fetch failed");
        }
        if (url === env.MEL_UPDATE_API_URL) {
          if (opts.releaseStatus && opts.releaseStatus !== 200) {
            return new Response(JSON.stringify({ message: "rate limit" }), {
              status: opts.releaseStatus,
              headers: { "x-ratelimit-remaining": "0" },
            });
          }
          const assets: Array<Record<string, unknown>> = [
            {
              name: `Mel-${opts.tag.replace(/^v/, "")}-macos-arm64.zip`,
              size: opts.zipSize ?? 135_000_000,
              browser_download_url: `https://updates.example.test/download/Mel-${opts.tag.replace(/^v/, "")}-macos-arm64.zip`,
            },
          ];
          if (opts.manifestObj !== null) {
            assets.push({
              name: UPDATE_MANIFEST_FILENAME,
              size: 400,
              browser_download_url: `https://updates.example.test/download/${UPDATE_MANIFEST_FILENAME}`,
            });
          }
          return new Response(
            JSON.stringify({
              tag_name: opts.tag,
              html_url:
                opts.htmlUrl ??
                `https://github.com/a-ramakrishnan/maverick_harness/releases/tag/${opts.tag}`,
              body: opts.body ?? "### Added\n- Faster updates <script>alert(1)</script>",
              assets,
            }),
            { status: 200, headers: { "content-type": "application/json" } },
          );
        }
        return new Response(JSON.stringify(opts.manifestObj ?? {}), {
          status: 200,
          headers: { "content-type": "application/json" },
        });
      });
    };

    const makeSigned = (version: string, privPem = key.privateKeyPem, size = 135_000_000) =>
      signUpdateManifest(
        {
          schemaVersion: 1,
          version,
          filename: `Mel-${version}-macos-arm64.zip`,
          size,
          sha256: "f".repeat(64),
          minMacOS: "13.0",
        },
        privPem,
      );

    // 1. Newer signed version -> update_available, sends NO user/version/cookie info
    const seenHeaders: Array<Record<string, string>> = [];
    const seenCredentials: Array<RequestCredentials | undefined> = [];
    const newRes = await checkForMelUpdate({
      currentVersion: "0.13.0",
      isPackaged: false,
      env,
      fetchImpl: makeMockFetch({
        tag: "v0.14.0",
        manifestObj: makeSigned("0.14.0") as unknown as Record<string, unknown>,
        captureInit: (_u, init) => {
          seenCredentials.push(init?.credentials);
          seenHeaders.push((init?.headers as Record<string, string>) ?? {});
        },
      }) as unknown as typeof fetch,
    });
    expect(newRes.status).toBe("update_available");
    if (newRes.status === "update_available") {
      expect(newRes.latestVersion).toBe("0.14.0");
      expect(newRes.releaseUrl).toBe(
        "https://github.com/a-ramakrishnan/maverick_harness/releases/tag/v0.14.0",
      );
      expect(newRes.whatsNew).toContain("Faster updates");
      // Escaped HTML in update window page (no raw <script> tag!)
      const html = decodeDataUrl(buildUpdateWindowDataUrl(newRes));
      expect(html).toContain("Update Mel to v0.14.0");
      expect(html).not.toContain("<script>");
      expect(html).toContain("&lt;script&gt;");
    }
    expect(seenCredentials).toEqual(["omit", "omit"]);
    for (const h of seenHeaders) {
      expect(h["User-Agent"]).toBe(UPDATE_CHECK_USER_AGENT);
      expect(JSON.stringify(h)).not.toContain("0.13.0");
      expect(h["Authorization"]).toBeUndefined();
      expect(h["Cookie"]).toBeUndefined();
    }

    // 2. Same version -> up_to_date (not olderRefused)
    const sameRes = await checkForMelUpdate({
      currentVersion: "0.13.0",
      isPackaged: false,
      env,
      fetchImpl: makeMockFetch({
        tag: "v0.13.0",
        manifestObj: makeSigned("0.13.0") as unknown as Record<string, unknown>,
      }) as unknown as typeof fetch,
    });
    expect(sameRes.status).toBe("up_to_date");
    if (sameRes.status === "up_to_date") {
      expect(sameRes.olderRefused).toBe(false);
    }

    // 3. Older version -> NEVER offered (up_to_date with olderRefused: true, no Update button)
    const olderRes = await checkForMelUpdate({
      currentVersion: "0.13.0",
      isPackaged: false,
      env,
      fetchImpl: makeMockFetch({
        tag: "v0.12.0",
        manifestObj: makeSigned("0.12.0") as unknown as Record<string, unknown>,
      }) as unknown as typeof fetch,
    });
    expect(olderRes.status).toBe("up_to_date");
    if (olderRes.status === "up_to_date") {
      expect(olderRes.olderRefused).toBe(true);
      const html = decodeDataUrl(buildUpdateWindowDataUrl(olderRes));
      expect(html).not.toContain("open-release-page");
      expect(html).toContain("never offers older versions");
    }

    // 4. Changed manifest field -> bad_signature
    const tampered = { ...makeSigned("0.14.0"), sha256: "0".repeat(64) };
    const tamperedRes = await checkForMelUpdate({
      currentVersion: "0.13.0",
      isPackaged: false,
      env,
      fetchImpl: makeMockFetch({
        tag: "v0.14.0",
        manifestObj: tampered as unknown as Record<string, unknown>,
      }) as unknown as typeof fetch,
    });
    expect(tamperedRes.status).toBe("bad_signature");

    // 5. Wrong signing key -> bad_signature
    const wrongKeyRes = await checkForMelUpdate({
      currentVersion: "0.13.0",
      isPackaged: false,
      env,
      fetchImpl: makeMockFetch({
        tag: "v0.14.0",
        manifestObj: makeSigned("0.14.0", wrongKey.privateKeyPem) as unknown as Record<
          string,
          unknown
        >,
      }) as unknown as typeof fetch,
    });
    expect(wrongKeyRes.status).toBe("bad_signature");

    // 6. Missing signed manifest file -> bad_signature
    const missingAssetRes = await checkForMelUpdate({
      currentVersion: "0.13.0",
      isPackaged: false,
      env,
      fetchImpl: makeMockFetch({
        tag: "v0.14.0",
        manifestObj: null,
      }) as unknown as typeof fetch,
    });
    expect(missingAssetRes.status).toBe("bad_signature");

    // 7. Missing signature field -> bad_signature
    const missingSigRes = await checkForMelUpdate({
      currentVersion: "0.13.0",
      isPackaged: false,
      env,
      fetchImpl: makeMockFetch({
        tag: "v0.14.0",
        manifestObj: { ...makeSigned("0.14.0"), signature: "" },
      }) as unknown as typeof fetch,
    });
    expect(missingSigRes.status).toBe("bad_signature");

    // 8. No internet -> no_internet
    const offlineRes = await checkForMelUpdate({
      currentVersion: "0.13.0",
      isPackaged: false,
      env,
      fetchImpl: makeMockFetch({
        tag: "v0.14.0",
        throwNetwork: true,
      }) as unknown as typeof fetch,
    });
    expect(offlineRes.status).toBe("no_internet");

    // 9. GitHub rate limit / 503 -> github_busy
    const busyRes = await checkForMelUpdate({
      currentVersion: "0.13.0",
      isPackaged: false,
      env,
      fetchImpl: makeMockFetch({
        tag: "v0.14.0",
        releaseStatus: 429,
      }) as unknown as typeof fetch,
    });
    expect(busyRes.status).toBe("github_busy");

    // 10. Tampered non-GitHub html_url falls back to canonical MEL_RELEASES_URL
    const badUrlRes = await checkForMelUpdate({
      currentVersion: "0.13.0",
      isPackaged: false,
      env,
      fetchImpl: makeMockFetch({
        tag: "v0.14.0",
        htmlUrl: "https://evil.example/phish",
        manifestObj: makeSigned("0.14.0") as unknown as Record<string, unknown>,
      }) as unknown as typeof fetch,
    });
    expect(badUrlRes.status).toBe("update_available");
    if (badUrlRes.status === "update_available") {
      expect(badUrlRes.releaseUrl).toBe(MEL_RELEASES_URL);
    }
  });
});

describe("M51 PR 1: DesktopAppController update window & chat-link security", () => {
  it("never contacts GitHub without a click, allows only check-for-updates from the chat page, blocks every other mel-action:// link, and opens the release page on Update click", async () => {
    const tmpHome = makeTempDir("mel-m51-ctrl-home-");
    const userDataDir = makeTempDir("mel-m51-ctrl-ud-");
    const workspace = makeTempDir("mel-m51-ctrl-ws-");
    const logger = new DesktopLogger({ logDir: path.join(userDataDir, "logs") });

    const launcher = {
      onStateChange: () => () => {},
      setTurnActiveChecker: () => {},
      getState: () => ({
        state: "ready",
        baseUrl: "http://127.0.0.1:45678",
        error: null,
        errorKind: null,
        pid: 1234,
      }),
      getToken: () => "tok-secret",
      getLastHealth: () => ({ ok: true, active_turns: 0 }),
      start: async () => "http://127.0.0.1:45678",
      stop: async () => {},
      restart: async () => "http://127.0.0.1:45678",
    } as unknown as MelServerLauncher<SimpleHealthClient>;

    const mainWin = new FakeMainWindow();
    const updateWins: FakeUpdateWindow[] = [];
    const openExternal = vi.fn();
    let updateCheckCalls = 0;

    const key = generateKeypair();
    const signed014 = signUpdateManifest(
      {
        schemaVersion: 1,
        version: "0.14.0",
        filename: "Mel-0.14.0-macos-arm64.zip",
        size: 135_000_000,
        sha256: "c".repeat(64),
        minMacOS: "13.0",
      },
      key.privateKeyPem,
    );

    const controller = new DesktopAppController({
      launcher,
      logger,
      userDataDir,
      homeDir: tmpHome,
      configuredWorkspace: workspace,
      notificationPollIntervalMs: 0,
      requestSingleInstanceLock: () => true,
      createWindow: () => mainWin,
      createUpdateWindow: () => {
        const uw = new FakeUpdateWindow();
        updateWins.push(uw);
        return uw;
      },
      checkForUpdateFn: async () => {
        updateCheckCalls += 1;
        return {
          status: "update_available",
          currentVersion: "0.13.0",
          latestVersion: "0.14.0",
          manifest: signed014,
          releaseUrl: "https://github.com/a-ramakrishnan/maverick_harness/releases/tag/v0.14.0",
          whatsNew: "- Signed updates",
        };
      },
      openExternal,
      quitApp: () => {},
    });

    await controller.onAppReady();
    // Simulate the chat Web UI loaded at Mel's local origin.
    (controller as unknown as { setAllowedOrigin(o: string): void }).setAllowedOrigin(
      "http://127.0.0.1:45678",
    );
    mainWin.loadURL("http://127.0.0.1:45678/?session=s1");

    // 1. ZERO GitHub update checks happened on startup without a click!
    expect(updateCheckCalls).toBe(0);
    expect(updateWins).toHaveLength(0);

    // 2. Chat page CANNOT trigger install, download, open-release-page, retry, or logs!
    for (const blockedUrl of [
      "mel-action://install-mel",
      "mel-action://download-update",
      "mel-action://open-release-page",
      "mel-action://retry",
      "mel-action://choose-folder",
      "mel-action://show-logs",
      "mel-action://open-anyway",
    ]) {
      expect(mainWin.simulateNavigate(blockedUrl)).toBe(true);
      expect(mainWin.simulateWindowOpen(blockedUrl)).toBe("deny");
    }
    expect(updateCheckCalls).toBe(0);
    expect(openExternal).not.toHaveBeenCalled();

    // 3. Clicking the sidebar "Check for updates" link (`mel-action://check-for-updates`)
    //    prevents chat navigation, opens the dedicated Update window, and runs the check!
    expect(mainWin.simulateNavigate("mel-action://check-for-updates")).toBe(true);
    await vi.waitFor(() => {
      expect(updateCheckCalls).toBe(1);
      expect(updateWins).toHaveLength(1);
      expect(updateWins[0]!.lastDecodedHtml()).toContain("Mel v0.14.0 is available");
    });
    expect(updateWins[0]!.lastDecodedHtml()).toContain("What's new");
    expect(updateWins[0]!.lastDecodedHtml()).toContain("Update Mel to v0.14.0");
    // Chat page stayed on its own URL
    expect(mainWin.getURL()).toBe("http://127.0.0.1:45678/?session=s1");

    // 4. Clicking "Update Mel to v0.14.0" inside the Update window opens the release page (until PR 2)
    expect(updateWins[0]!.simulateNavigate("mel-action://open-release-page")).toBe(true);
    expect(openExternal).toHaveBeenCalledTimes(1);
    expect(openExternal).toHaveBeenCalledWith(
      "https://github.com/a-ramakrishnan/maverick_harness/releases/tag/v0.14.0",
    );

    // 5. Clicking Close closes the Update window
    expect(updateWins[0]!.simulateNavigate("mel-action://close-update-window")).toBe(true);
    expect(updateWins[0]!.isDestroyed()).toBe(true);
    expect(controller.getUpdateWindow()).toBeNull();
  });
});
