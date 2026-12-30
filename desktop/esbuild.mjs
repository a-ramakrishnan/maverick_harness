import * as fs from "node:fs";
import * as path from "node:path";
import * as esbuild from "esbuild";

const pkg = JSON.parse(fs.readFileSync(path.resolve("package.json"), "utf-8"));
const strictRelease =
  process.argv.includes("--strict-release") ||
  process.env["GITHUB_ACTIONS"] === "true" ||
  process.env["MEL_RELEASE_BUILD"] === "1";

const buildVersionOverride = (process.env["MEL_BUILD_VERSION_OVERRIDE"] ?? "").trim();
const buildUpdateApiUrl = (process.env["MEL_BUILD_UPDATE_API_URL"] ?? "").trim();
const buildUpdatePublicKeyFile = (process.env["MEL_BUILD_UPDATE_PUBLIC_KEY_FILE"] ?? "").trim();
const buildAllowTestAppsDir = (process.env["MEL_BUILD_ALLOW_TEST_APPLICATIONS_DIR"] ?? "").trim();

const isRehearsalBuild = Boolean(
  buildVersionOverride || buildUpdateApiUrl || buildUpdatePublicKeyFile || buildAllowTestAppsDir,
);

if (strictRelease && isRehearsalBuild) {
  throw new Error(
    "Refusing to build a release bundle with rehearsal overrides " +
      "(MEL_BUILD_UPDATE_API_URL, MEL_BUILD_UPDATE_PUBLIC_KEY_FILE, " +
      "MEL_BUILD_ALLOW_TEST_APPLICATIONS_DIR, or MEL_BUILD_VERSION_OVERRIDE).",
  );
}

const appVersion = buildVersionOverride || String(pkg.version || "").trim();
if (!appVersion) {
  throw new Error("desktop/package.json is missing a valid version.");
}

const updatePublicKeyPath = buildUpdatePublicKeyFile
  ? path.resolve(buildUpdatePublicKeyFile)
  : path.resolve("update-public-key.pem");
const updatePublicKeyPem = fs.existsSync(updatePublicKeyPath)
  ? fs.readFileSync(updatePublicKeyPath, "utf-8").trim()
  : "";

const watch = process.argv.includes("--watch");

const ctx = await esbuild.context({
  entryPoints: ["src/main.ts"],
  bundle: true,
  outfile: "dist/main.js",
  external: ["electron"],
  format: "cjs",
  platform: "node",
  target: "node20",
  sourcemap: true,
  logLevel: "info",
  define: {
    __MEL_APP_VERSION__: JSON.stringify(appVersion),
    __MEL_UPDATE_PUBLIC_KEY__: JSON.stringify(updatePublicKeyPem),
    __MEL_BUILD_UPDATE_API_URL__: JSON.stringify(buildUpdateApiUrl),
    __MEL_BUILD_ALLOW_TEST_APPLICATIONS_DIR__: JSON.stringify(buildAllowTestAppsDir),
    __MEL_IS_REHEARSAL_BUILD__: JSON.stringify(isRehearsalBuild),
  },
  banner: {
    js: isRehearsalBuild
      ? "/* MEL_REHEARSAL_BUILD_MARKER: DO NOT PUBLISH */"
      : "/* MEL_RELEASE_BUILD_MARKER */",
  },
});

if (watch) {
  await ctx.watch();
} else {
  await ctx.rebuild();
  await ctx.dispose();
}
