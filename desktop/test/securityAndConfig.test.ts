import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import { describe, expect, it } from "vitest";

import { buildServerManagerConfig, loadDesktopSettings, settingsFilePath } from "../src/config";
import { DesktopLogger } from "../src/logger";
import {
  buildWebUiUrl,
  classifyNavigation,
  DESKTOP_WEB_PREFERENCES,
  isAllowedNetworkRequest,
  STARTING_PAGE_DATA_PREFIX,
} from "../src/security";
import { buildStartingPageDataUrl, buildStartingPageHtml } from "../src/startingPage";

describe("desktop security policy", () => {
  it("keeps sandbox ON and disables Node access in webPreferences", () => {
    expect(DESKTOP_WEB_PREFERENCES.sandbox).toBe(true);
    expect(DESKTOP_WEB_PREFERENCES.contextIsolation).toBe(true);
    expect(DESKTOP_WEB_PREFERENCES.nodeIntegration).toBe(false);
    expect(DESKTOP_WEB_PREFERENCES.nodeIntegrationInWorker).toBe(false);
    expect(DESKTOP_WEB_PREFERENCES.nodeIntegrationInSubFrames).toBe(false);
    expect(DESKTOP_WEB_PREFERENCES.webSecurity).toBe(true);
    expect(DESKTOP_WEB_PREFERENCES.allowRunningInsecureContent).toBe(false);
    expect(DESKTOP_WEB_PREFERENCES.webviewTag).toBe(false);
  });

  it("allows only Mel's own local origin and starting page, opens external web links, and blocks unsafe schemes", () => {
    const origin = "http://127.0.0.1:54321";

    expect(classifyNavigation(`${origin}/`, origin)).toBe("allow");
    expect(classifyNavigation(`${origin}/traces?id=1`, origin)).toBe("allow");
    expect(classifyNavigation(buildStartingPageDataUrl(), origin)).toBe("allow");

    // External http(s) links (including other local ports) open in the normal browser.
    expect(classifyNavigation("https://github.com/a-ramakrishnan/maverick_harness", origin)).toBe(
      "external",
    );
    expect(classifyNavigation("http://example.com/docs", origin)).toBe("external");
    expect(classifyNavigation("http://127.0.0.1:9999/", origin)).toBe("external");

    // Unsafe or non-web schemes are blocked outright.
    expect(classifyNavigation("file:///etc/passwd", origin)).toBe("block");
    expect(classifyNavigation("javascript:alert(1)", origin)).toBe("block");
    expect(classifyNavigation("ftp://example.com/file", origin)).toBe("block");
    expect(classifyNavigation("data:text/javascript,alert(1)", origin)).toBe("block");
  });

  it("blocks all network requests outside Mel's own loopback origin", () => {
    const origin = "http://127.0.0.1:54321";

    expect(isAllowedNetworkRequest(`${origin}/api/sessions`, origin)).toBe(true);
    expect(isAllowedNetworkRequest(`${origin}/assets/index.js`, origin)).toBe(true);
    expect(isAllowedNetworkRequest(`${STARTING_PAGE_DATA_PREFIX}hello`, origin)).toBe(true);
    expect(isAllowedNetworkRequest(`blob:${origin}/abc-123`, origin)).toBe(true);

    expect(isAllowedNetworkRequest("https://example.com/tracker.js", origin)).toBe(false);
    expect(isAllowedNetworkRequest("http://127.0.0.1:9999/api", origin)).toBe(false);
    expect(isAllowedNetworkRequest("file:///Users/test/secret.txt", origin)).toBe(false);
    expect(isAllowedNetworkRequest(`${origin}/api/sessions`, null)).toBe(false);
  });

  it("builds Web UI URL with hash token and never logs registered secrets", () => {
    const token = "super-secret-bearer-token-9876543210";
    const url = buildWebUiUrl("http://127.0.0.1:54321", token);
    expect(url).toBe(`http://127.0.0.1:54321/#token=${token}`);

    const sinkLines: string[] = [];
    const logger = new DesktopLogger({ sink: (line) => sinkLines.push(line) });
    logger.registerSecret(token);
    logger.info(`Loaded ${url}`);
    logger.error(`Header Authorization: Bearer ${token}`);

    const combined = [...sinkLines, ...logger.getEntries().map((e) => e.message)].join("\n");
    expect(combined).not.toContain(token);
    expect(combined).toContain("[REDACTED]");
  });

  it("renders Starting Mel… and HTML-escaped errors in the starting page", () => {
    const startingHtml = buildStartingPageHtml();
    expect(startingHtml).toContain("Starting Mel…");
    expect(startingHtml).toContain("default-src 'none'");

    const errorHtml = buildStartingPageHtml({ error: "<script>alert(1)</script> failed" });
    expect(errorHtml).toContain("Could not start Mel");
    expect(errorHtml).toContain("&lt;script&gt;alert(1)&lt;/script&gt; failed");
    expect(errorHtml).not.toContain("<script>");
  });
});

describe("desktop settings", () => {
  it("defaults to installed mel with allowApiAutoApprove OFF, and respects settings file and env/CLI overrides", () => {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "mel-desktop-cfg-"));
    try {
      const defaults = loadDesktopSettings({ userDataDir: tmpDir, env: {}, argv: [] });
      expect(defaults.executablePath).toBe("");
      expect(defaults.allowApiAutoApprove).toBe(false);
      expect(defaults.extraArgs).toEqual([]);
      expect(defaults.workspaceRoot).toBeNull();

      // Settings file can select a different mel binary
      fs.writeFileSync(
        settingsFilePath(tmpDir),
        JSON.stringify({ executablePath: "/custom/bin/mel", extraArgs: ["--no-mcp"] }),
      );
      const fromFile = loadDesktopSettings({ userDataDir: tmpDir, env: {}, argv: [] });
      expect(fromFile.executablePath).toBe("/custom/bin/mel");
      expect(fromFile.extraArgs).toEqual(["--no-mcp"]);
      expect(fromFile.allowApiAutoApprove).toBe(false);

      // Env and CLI overrides take precedence (e.g. repo .venv/bin/mel for testing)
      const fromEnv = loadDesktopSettings({
        userDataDir: tmpDir,
        env: { MEL_EXECUTABLE: "/repo/.venv/bin/mel" },
        argv: [],
      });
      expect(fromEnv.executablePath).toBe("/repo/.venv/bin/mel");
      expect(fromEnv.allowApiAutoApprove).toBe(false);

      const serverCfg = buildServerManagerConfig(fromEnv);
      expect(serverCfg.executablePath).toBe("/repo/.venv/bin/mel");
      expect(serverCfg.allowApiAutoApprove).toBe(false);
      expect(serverCfg.attachUrl).toBe("");
    } finally {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });
});
