import { spawnSync } from "node:child_process";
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
    const tempPub = path.join(tmp, "pub.pem");

    // Dry-run with safe external backup succeeds and never prints any private key
    const resDry = spawnSync(
      process.execPath,
      [setupScriptPath, "--dry-run", "--backup", safeBackup, "--public-key-out", tempPub],
      { encoding: "utf-8" },
    );
    expect(resDry.status).toBe(0);
    expect(resDry.stdout + resDry.stderr).not.toContain("BEGIN PRIVATE KEY");
    expect(resDry.stdout).toContain("MEL_RELEASE_SIGNING_KEY");

    // Backup path inside the repo is strictly refused
    const unsafeBackup = path.join(repoRoot, "desktop", "secret.pem");
    const resUnsafe = spawnSync(
      process.execPath,
      [setupScriptPath, "--dry-run", "--backup", unsafeBackup, "--public-key-out", tempPub],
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
          downloadUrl:
            "https://github.com/a-ramakrishnan/maverick_harness/releases/download/v0.14.0/Mel-0.14.0-macos-arm64.zip",
          allowCustomHost: false,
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
      "mel-action://start-update",
      "mel-action://cancel-update",
      "mel-action://rollback-update",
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

  it("M50 PR 2B: allows set-notifications ONLY from Mel's own page, syncs state, and blocks invalid/untrusted requests", async () => {
    const tmpDir = makeTempDir("mel-notif-bridge-");
    const userDataDir = path.join(tmpDir, "userData");
    const homeDir = path.join(tmpDir, "home");
    const ws = path.join(tmpDir, "project");
    fs.mkdirSync(userDataDir, { recursive: true });
    fs.mkdirSync(homeDir, { recursive: true });
    fs.mkdirSync(ws, { recursive: true });

    const syncedStates: boolean[] = [];
    const mainWin = new FakeMainWindow();
    (mainWin as unknown as { syncNotificationsState?: (v: boolean) => void }).syncNotificationsState =
      (v: boolean) => {
        syncedStates.push(v);
      };

    const launcher = {
      onStateChange: () => () => {},
      setTurnActiveChecker: () => {},
      getState: () => ({
        state: "ready",
        baseUrl: "http://127.0.0.1:45679",
        error: null,
        errorKind: null,
        pid: 99999,
      }),
      getToken: () => "tok-notif",
      getLastHealth: () => ({ ok: true, active_turns: 0 }),
      start: async () => "http://127.0.0.1:45679",
      stop: async () => {},
      restart: async () => "http://127.0.0.1:45679",
    } as unknown as MelServerLauncher<SimpleHealthClient>;

    const menuSyncCalls: boolean[] = [];
    const controller = new DesktopAppController({
      launcher,
      logger: new DesktopLogger({ logDir: path.join(tmpDir, "logs") }),
      userDataDir,
      homeDir,
      configuredWorkspace: ws,
      notificationPollIntervalMs: 0,
      notificationsEnabled: true,
      onNotificationsChanged: (v) => menuSyncCalls.push(v),
      requestSingleInstanceLock: () => true,
      createWindow: () => mainWin,
      openExternal: () => {},
      quitApp: () => {},
    });

    await controller.onAppReady();
    (controller as unknown as { setAllowedOrigin(o: string): void }).setAllowedOrigin(
      "http://127.0.0.1:45679",
    );
    mainWin.loadURL("http://127.0.0.1:45679/settings");

    // 1. Trusted Mel page toggles notifications off and back on.
    expect(mainWin.simulateNavigate("mel-action://set-notifications?enabled=0")).toBe(true);
    expect(controller.isNotificationsEnabled()).toBe(false);
    expect(menuSyncCalls).toEqual([false]);
    expect(syncedStates).toEqual([false]);

    expect(mainWin.simulateNavigate("mel-action://set-notifications?enabled=1")).toBe(true);
    expect(controller.isNotificationsEnabled()).toBe(true);
    expect(menuSyncCalls).toEqual([false, true]);
    expect(syncedStates).toEqual([false, true]);

    // 2. Arbitrary query values are refused.
    expect(mainWin.simulateNavigate("mel-action://set-notifications?enabled=yes")).toBe(true);
    expect(controller.isNotificationsEnabled()).toBe(true);
    expect(menuSyncCalls).toEqual([false, true]);

    // 3. Untrusted origin CANNOT toggle notifications.
    mainWin.loadURL("https://evil.example/phish");
    expect(mainWin.simulateNavigate("mel-action://set-notifications?enabled=0")).toBe(true);
    expect(controller.isNotificationsEnabled()).toBe(true);
    expect(menuSyncCalls).toEqual([false, true]);
  });
});

describe("M51 PR 1 fixes: stalled replies, 64 KB stream cap, hardened key setup, F212 & F213", () => {
  async function startLocalHttpServer(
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
    if (!addr || typeof addr === "string") {
      throw new Error("Expected TCP server address");
    }
    return {
      baseUrl: `http://127.0.0.1:${addr.port}`,
      close: async () => {
        for (const s of sockets) {
          s.destroy();
        }
        await new Promise<void>((resolve) => server.close(() => resolve()));
      },
    };
  }

  it("times out a stalled mid-body reply for BOTH requests, shows 'Could not reach GitHub', and Try Again starts a new check", async () => {
    const tmp = makeTempDir("mel-m51-stall-");
    const key = generateKeypair();
    const pubPath = path.join(tmp, "pub.pem");
    fs.writeFileSync(pubPath, key.publicKeyPem, "utf-8");

    const signed = signUpdateManifest(
      {
        schemaVersion: 1,
        version: "0.14.0",
        filename: "Mel-0.14.0-macos-arm64.zip",
        size: 135_000_000,
        sha256: "d".repeat(64),
        minMacOS: "13.0",
      },
      key.privateKeyPem,
    );

    let mode: "stall_release" | "stall_manifest" | "ok" = "stall_release";
    let releaseHits = 0;
    let manifestHits = 0;

    const srv = await startLocalHttpServer((req, res) => {
      if (req.url === "/releases/latest") {
        releaseHits += 1;
        res.writeHead(200, { "content-type": "application/json" });
        if (mode === "stall_release") {
          // Send headers and partial body, then stall forever!
          res.write('{"tag_name":"v0.14.0","assets":[');
          return;
        }
        res.end(
          JSON.stringify({
            tag_name: "v0.14.0",
            html_url: "https://github.com/a-ramakrishnan/maverick_harness/releases/tag/v0.14.0",
            body: "- Recovered after Try Again",
            assets: [
              {
                name: "Mel-0.14.0-macos-arm64.zip",
                size: 135_000_000,
                browser_download_url: `${srv.baseUrl}/download/Mel-0.14.0-macos-arm64.zip`,
              },
              {
                name: UPDATE_MANIFEST_FILENAME,
                size: 400,
                browser_download_url: `${srv.baseUrl}/download/${UPDATE_MANIFEST_FILENAME}`,
              },
            ],
          }),
        );
        return;
      }
      if (req.url === `/download/${UPDATE_MANIFEST_FILENAME}`) {
        manifestHits += 1;
        res.writeHead(200, { "content-type": "application/json" });
        if (mode === "stall_manifest") {
          // Send headers and partial signed manifest body, then stall forever!
          res.write('{"schemaVersion":1,"version":"0.14.0",');
          return;
        }
        res.end(JSON.stringify(signed));
        return;
      }
      res.writeHead(404);
      res.end();
    });

    try {
      const env = {
        MEL_UPDATE_API_URL: `${srv.baseUrl}/releases/latest`,
        MEL_UPDATE_PUBLIC_KEY_FILE: pubPath,
      };

      // 1. Request 1 (release JSON) sends headers + partial body then stalls -> times out cleanly.
      const t0 = Date.now();
      const res1 = await checkForMelUpdate({
        currentVersion: "0.13.0",
        isPackaged: false,
        env,
        timeoutMs: 200,
      });
      expect(Date.now() - t0).toBeLessThan(3_000);
      expect(res1.status).toBe("no_internet");
      expect(releaseHits).toBe(1);
      const html1 = decodeDataUrl(buildUpdateWindowDataUrl(res1));
      expect(html1).toContain("Could not reach GitHub");
      expect(html1).toContain("Try Again");

      // 2. Request 2 (signed manifest) sends headers + partial body then stalls -> times out cleanly.
      mode = "stall_manifest";
      const t1 = Date.now();
      const res2 = await checkForMelUpdate({
        currentVersion: "0.13.0",
        isPackaged: false,
        env,
        timeoutMs: 200,
      });
      expect(Date.now() - t1).toBeLessThan(3_000);
      expect(res2.status).toBe("no_internet");
      expect(manifestHits).toBe(1);
      const html2 = decodeDataUrl(buildUpdateWindowDataUrl(res2));
      expect(html2).toContain("Could not reach GitHub");
      expect(html2).toContain("Try Again");

      // 3. Inside DesktopAppController: timeout shows "Could not reach GitHub", and clicking
      //    Try Again (`mel-action://check-updates-again`) starts a brand-new check that succeeds.
      const tmpHome = makeTempDir("mel-m51-retry-home-");
      const userDataDir = makeTempDir("mel-m51-retry-ud-");
      const workspace = makeTempDir("mel-m51-retry-ws-");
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
        checkForUpdateFn: () =>
          checkForMelUpdate({
            currentVersion: "0.13.0",
            isPackaged: false,
            env,
            timeoutMs: 200,
          }),
        openExternal: vi.fn(),
        quitApp: () => {},
      });

      mode = "stall_manifest";
      const firstResult = await controller.checkForUpdates();
      expect(firstResult?.status).toBe("no_internet");
      expect(updateWins).toHaveLength(1);
      expect(updateWins[0]!.lastDecodedHtml()).toContain("Could not reach GitHub");
      expect(updateWins[0]!.lastDecodedHtml()).toContain("Try Again");

      // Now server recovers; clicking Try Again starts a new check and shows the update.
      mode = "ok";
      expect(updateWins[0]!.simulateNavigate("mel-action://check-updates-again")).toBe(true);
      await vi.waitFor(() => {
        expect(updateWins[0]!.lastDecodedHtml()).toContain("Mel v0.14.0 is available");
      });
      expect(releaseHits).toBe(4);
      expect(manifestHits).toBe(3);
    } finally {
      await srv.close();
    }
  });

  it("stops reading the signed manifest immediately once it exceeds 64 KB without waiting for EOF", async () => {
    const tmp = makeTempDir("mel-m51-cap-");
    const key = generateKeypair();
    const pubPath = path.join(tmp, "pub.pem");
    fs.writeFileSync(pubPath, key.publicKeyPem, "utf-8");

    const srv = await startLocalHttpServer((req, res) => {
      if (req.url === "/releases/latest") {
        res.writeHead(200, { "content-type": "application/json" });
        res.end(
          JSON.stringify({
            tag_name: "v0.14.0",
            html_url: "https://github.com/a-ramakrishnan/maverick_harness/releases/tag/v0.14.0",
            assets: [
              {
                name: "Mel-0.14.0-macos-arm64.zip",
                size: 135_000_000,
                browser_download_url: `${srv.baseUrl}/download/Mel-0.14.0-macos-arm64.zip`,
              },
              {
                name: UPDATE_MANIFEST_FILENAME,
                size: 100_000,
                browser_download_url: `${srv.baseUrl}/download/${UPDATE_MANIFEST_FILENAME}`,
              },
            ],
          }),
        );
        return;
      }
      if (req.url === `/download/${UPDATE_MANIFEST_FILENAME}`) {
        res.writeHead(200, { "content-type": "application/json" });
        // Stream 70 KB then NEVER close the socket — client must abort as soon as >64 KB arrives!
        res.write("x".repeat(70 * 1024));
        return;
      }
      res.writeHead(404);
      res.end();
    });

    try {
      const t0 = Date.now();
      const res = await checkForMelUpdate({
        currentVersion: "0.13.0",
        isPackaged: false,
        env: {
          MEL_UPDATE_API_URL: `${srv.baseUrl}/releases/latest`,
          MEL_UPDATE_PUBLIC_KEY_FILE: pubPath,
        },
        timeoutMs: 10_000,
      });
      // Must return well before the 10 s timeout!
      expect(Date.now() - t0).toBeLessThan(3_000);
      expect(res.status).toBe("bad_signature");
      if (res.status === "bad_signature") {
        expect(res.detail).toContain("maximum allowed size");
      }
    } finally {
      await srv.close();
    }
  });

  it("setup-release-signing.mjs refuses second run, existing secret, existing backup, symlinked repo backup (F213), unwritable backup dir, and reports partial state on gh failure", () => {
    const tmp = makeTempDir("mel-m51-setup-hardened-");
    const fakeBin = path.join(tmp, "bin");
    fs.mkdirSync(fakeBin, { recursive: true });
    const ghLogPath = path.join(tmp, "gh.log");
    const ghSecretFile = path.join(tmp, "gh-secret.txt");
    const fakeGhPath = path.join(fakeBin, "gh");

    // Fake `gh` script controlled by env vars (no secrets logged).
    fs.writeFileSync(
      fakeGhPath,
      `#!/bin/sh
echo "GH_CMD:$*" >> "${ghLogPath}"
if [ "$1" = "secret" ] && [ "$2" = "list" ]; then
  if [ "$FAKE_GH_LIST_FAIL" = "1" ]; then
    echo "not authenticated" >&2
    exit 1
  fi
  if [ "$FAKE_GH_HAS_SECRET" = "1" ]; then
    printf "MEL_RELEASE_SIGNING_KEY\\t2026-12-29\\n"
  fi
  exit 0
fi
if [ "$1" = "secret" ] && [ "$2" = "set" ]; then
  if [ "$FAKE_GH_SET_FAIL" = "1" ]; then
    echo "simulated gh secret set outage" >&2
    exit 1
  fi
  cat > "${ghSecretFile}"
  exit 0
fi
exit 1
`,
      { mode: 0o755 },
    );

    const baseEnv = {
      ...process.env,
      PATH: `${fakeBin}:${process.env["PATH"] ?? ""}`,
    };

    const readBackupFileAndMode = (filePath: string): { mode: number; content: string } => {
      const fd = fs.openSync(filePath, "r");
      try {
        const mode = fs.fstatSync(fd).mode & 0o777;
        const content = fs.readFileSync(fd, "utf-8");
        return { mode, content };
      } finally {
        fs.closeSync(fd);
      }
    };

    const pubOut = path.join(tmp, "update-public-key.pem");
    const backup1 = path.join(tmp, "backup-1.pem");

    // 1. First run succeeds: writes backup (0600), stores GH secret, writes public key; never prints private key.
    const r1 = spawnSync(
      process.execPath,
      [setupScriptPath, "--backup", backup1, "--public-key-out", pubOut],
      { env: baseEnv, encoding: "utf-8" },
    );
    expect(r1.status).toBe(0);
    expect(r1.stdout + r1.stderr).not.toContain("BEGIN PRIVATE KEY");
    const { mode: firstBackupMode, content: firstBackup } = readBackupFileAndMode(backup1);
    expect(firstBackupMode).toBe(0o600);
    const firstPub = fs.readFileSync(pubOut, "utf-8");
    expect(firstPub).toContain("BEGIN PUBLIC KEY");
    expect(fs.readFileSync(ghSecretFile, "utf-8")).toBe(firstBackup);

    // 2. Second run without --replace-key stops because update-public-key.pem already has a real key.
    const backup2 = path.join(tmp, "backup-2.pem");
    const r2 = spawnSync(
      process.execPath,
      [setupScriptPath, "--backup", backup2, "--public-key-out", pubOut],
      { env: baseEnv, encoding: "utf-8" },
    );
    expect(r2.status).toBe(1);
    expect(r2.stderr).toContain("installed copies of Mel.app");
    expect(r2.stderr).toContain("--replace-key");
    expect(fs.existsSync(backup2)).toBe(false);
    expect(fs.readFileSync(pubOut, "utf-8")).toBe(firstPub);

    // 3. Even with a fresh placeholder pubkey, if GitHub secret already exists, stop unless --replace-key.
    const placeholderPub = path.join(tmp, "placeholder-pub.pem");
    fs.writeFileSync(placeholderPub, "UNCONFIGURED_MEL_UPDATE_PUBLIC_KEY\n", "utf-8");
    const r3 = spawnSync(
      process.execPath,
      [setupScriptPath, "--backup", backup2, "--public-key-out", placeholderPub],
      { env: { ...baseEnv, FAKE_GH_HAS_SECRET: "1" }, encoding: "utf-8" },
    );
    expect(r3.status).toBe(1);
    expect(r3.stderr).toContain("MEL_RELEASE_SIGNING_KEY");
    expect(r3.stderr).toContain("--replace-key");
    expect(fs.existsSync(backup2)).toBe(false);

    // 4. Existing backup file is NEVER overwritten, even with --replace-key!
    const r4 = spawnSync(
      process.execPath,
      [setupScriptPath, "--replace-key", "--backup", backup1, "--public-key-out", pubOut],
      { env: { ...baseEnv, FAKE_GH_HAS_SECRET: "1" }, encoding: "utf-8" },
    );
    expect(r4.status).toBe(1);
    expect(r4.stderr).toContain("Refusing to overwrite existing backup file");
    expect(readBackupFileAndMode(backup1).content).toBe(firstBackup);
    expect(fs.readFileSync(pubOut, "utf-8")).toBe(firstPub);

    // 5. F213: Symlinked folder outside the repo pointing inside the repo is refused via realpath!
    const symlinkDir = path.join(tmp, "outside-link-to-repo");
    fs.symlinkSync(path.join(repoRoot, "desktop"), symlinkDir);
    const symlinkedBackup = path.join(symlinkDir, "escaped-key.pem");
    const rLink = spawnSync(
      process.execPath,
      [setupScriptPath, "--dry-run", "--backup", symlinkedBackup, "--public-key-out", placeholderPub],
      { env: baseEnv, encoding: "utf-8" },
    );
    expect(rLink.status).toBe(1);
    expect(rLink.stderr).toContain("Refusing to save the private key inside the git repository");

    // 6. Backup folder that cannot be written fails BEFORE calling `gh secret set` or updating pubkey.
    const blockerFile = path.join(tmp, "not-a-dir");
    fs.writeFileSync(blockerFile, "file", "utf-8");
    const unwritableBackup = path.join(blockerFile, "sub", "key.pem");
    fs.writeFileSync(ghLogPath, "", "utf-8");
    const rUnwritable = spawnSync(
      process.execPath,
      [
        setupScriptPath,
        "--replace-key",
        "--backup",
        unwritableBackup,
        "--public-key-out",
        placeholderPub,
      ],
      { env: baseEnv, encoding: "utf-8" },
    );
    expect(rUnwritable.status).toBe(1);
    expect(rUnwritable.stderr).toContain("Local backup: NOT saved");
    expect(rUnwritable.stderr).toContain("GitHub secret MEL_RELEASE_SIGNING_KEY: NOT saved");
    expect(rUnwritable.stderr).toContain("NOT saved");
    expect(fs.readFileSync(ghLogPath, "utf-8")).not.toContain("secret set");
    expect(fs.readFileSync(placeholderPub, "utf-8")).toBe("UNCONFIGURED_MEL_UPDATE_PUBLIC_KEY\n");

    // 7. `gh secret set` failure: backup WAS saved first, secret NOT saved, public key NOT updated,
    //    and error message explicitly reports what was and wasn't saved.
    const backupGhFail = path.join(tmp, "backup-gh-fail.pem");
    const rGhFail = spawnSync(
      process.execPath,
      [
        setupScriptPath,
        "--replace-key",
        "--backup",
        backupGhFail,
        "--public-key-out",
        placeholderPub,
      ],
      { env: { ...baseEnv, FAKE_GH_SET_FAIL: "1" }, encoding: "utf-8" },
    );
    expect(rGhFail.status).toBe(1);
    expect(rGhFail.stderr).toContain(`Local backup: SAVED at`);
    expect(rGhFail.stderr).toContain("GitHub secret MEL_RELEASE_SIGNING_KEY: NOT saved");
    expect(rGhFail.stderr).toContain(`Public key ${placeholderPub}: NOT saved`);
    expect(rGhFail.stdout + rGhFail.stderr).not.toContain("BEGIN PRIVATE KEY");
    const ghFailBackup = readBackupFileAndMode(backupGhFail);
    expect(ghFailBackup.mode).toBe(0o600);
    expect(ghFailBackup.content).toContain("BEGIN PRIVATE KEY");
    expect(fs.readFileSync(placeholderPub, "utf-8")).toBe("UNCONFIGURED_MEL_UPDATE_PUBLIC_KEY\n");

    // 8. Explicit --replace-key with a brand-new backup path succeeds and rotates the key.
    const backupRotated = path.join(tmp, "backup-rotated.pem");
    const rReplace = spawnSync(
      process.execPath,
      [setupScriptPath, "--replace-key", "--backup", backupRotated, "--public-key-out", pubOut],
      { env: { ...baseEnv, FAKE_GH_HAS_SECRET: "1" }, encoding: "utf-8" },
    );
    expect(rReplace.status).toBe(0);
    expect(readBackupFileAndMode(backupRotated).mode).toBe(0o600);
    expect(fs.readFileSync(pubOut, "utf-8")).not.toBe(firstPub);
  });

  it("F212: sign-release-manifest.mjs --check-public-key fails on placeholder, warns on --warn-only, and passes on a real Ed25519 key", () => {
    const tmp = makeTempDir("mel-m51-f212-");
    const badKeyPath = path.join(tmp, "placeholder.pem");
    fs.writeFileSync(badKeyPath, "UNCONFIGURED_MEL_UPDATE_PUBLIC_KEY\n", "utf-8");
    const goodKeyPath = path.join(tmp, "real.pem");
    fs.writeFileSync(goodKeyPath, generateKeypair().publicKeyPem, "utf-8");

    // Tag release (strict): fails on placeholder
    const resTagBad = spawnSync(
      process.execPath,
      [signScriptPath, "--check-public-key", "--public-key", badKeyPath],
      { encoding: "utf-8" },
    );
    expect(resTagBad.status).toBe(1);
    expect(resTagBad.stderr).toContain("ERROR:");

    // Practice run (--warn-only): warns and exits 0
    const resPracticeBad = spawnSync(
      process.execPath,
      [signScriptPath, "--check-public-key", "--public-key", badKeyPath, "--warn-only"],
      { encoding: "utf-8" },
    );
    expect(resPracticeBad.status).toBe(0);
    expect(resPracticeBad.stderr).toContain("::warning::");

    // Real Ed25519 public key: exits 0 cleanly
    const resGood = spawnSync(
      process.execPath,
      [signScriptPath, "--check-public-key", "--public-key", goodKeyPath],
      { encoding: "utf-8" },
    );
    expect(resGood.status).toBe(0);
    expect(resGood.stdout).toContain("Verified Ed25519");
  });
});
