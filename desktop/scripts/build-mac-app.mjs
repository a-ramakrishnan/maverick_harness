import { execFileSync } from "node:child_process";
import * as crypto from "node:crypto";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const desktopDir = path.resolve(__dirname, "..");
const repoRoot = path.resolve(desktopDir, "..");

function parseArgs(argv) {
  const out = {
    uvArchive: null,
    wheel: null,
    constraints: null,
    zipOut: null,
    outDir: null,
    versionOverride: null,
    publicKeyFile: null,
    skipInstaller: false,
    strictRelease: false,
  };
  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i];
    if (arg === "--uv-archive" && argv[i + 1]) {
      out.uvArchive = path.resolve(argv[++i]);
    } else if (arg === "--wheel" && argv[i + 1]) {
      out.wheel = path.resolve(argv[++i]);
    } else if (arg === "--constraints" && argv[i + 1]) {
      out.constraints = path.resolve(argv[++i]);
    } else if (arg === "--zip" && argv[i + 1]) {
      out.zipOut = path.resolve(argv[++i]);
    } else if (arg === "--out-dir" && argv[i + 1]) {
      out.outDir = path.resolve(argv[++i]);
    } else if (arg === "--version" && argv[i + 1]) {
      out.versionOverride = String(argv[++i]).trim();
    } else if (arg === "--public-key" && argv[i + 1]) {
      out.publicKeyFile = path.resolve(argv[++i]);
    } else if (arg === "--skip-installer") {
      out.skipInstaller = true;
    } else if (arg === "--strict-release") {
      out.strictRelease = true;
    }
  }
  return out;
}

function sha256File(filePath) {
  const hash = crypto.createHash("sha256");
  hash.update(fs.readFileSync(filePath));
  return hash.digest("hex");
}

const args = parseArgs(process.argv.slice(2));
const strictRelease =
  args.strictRelease ||
  process.env["GITHUB_ACTIONS"] === "true" ||
  process.env["MEL_RELEASE_BUILD"] === "1";

const hasRehearsalEnv = Boolean(
  (process.env["MEL_BUILD_UPDATE_API_URL"] ?? "").trim() ||
    (process.env["MEL_BUILD_UPDATE_PUBLIC_KEY_FILE"] ?? "").trim() ||
    (process.env["MEL_BUILD_ALLOW_TEST_APPLICATIONS_DIR"] ?? "").trim() ||
    (process.env["MEL_BUILD_VERSION_OVERRIDE"] ?? "").trim(),
);
const isRehearsalBuild = Boolean(
  hasRehearsalEnv || args.versionOverride || args.publicKeyFile,
);

if (strictRelease && isRehearsalBuild) {
  console.error(
    "ERROR: Refusing to package a release Mel.app with rehearsal overrides " +
      "(MEL_BUILD_* env vars, --version, or --public-key).",
  );
  process.exit(1);
}

const pkg = JSON.parse(fs.readFileSync(path.join(desktopDir, "package.json"), "utf-8"));
const version =
  args.versionOverride ||
  (process.env["MEL_BUILD_VERSION_OVERRIDE"] ?? "").trim() ||
  String(pkg.version || "").trim();
if (!version) {
  console.error("desktop/package.json is missing a valid version.");
  process.exit(1);
}

if (process.platform !== "darwin") {
  console.error("Mel.app packaging is only supported on macOS.");
  process.exit(1);
}

const electronPkgDir = path.join(desktopDir, "node_modules", "electron");
const electronInstallScript = path.join(electronPkgDir, "install.js");
const electronDistDir = path.join(electronPkgDir, "dist");
const electronApp = path.join(electronDistDir, "Electron.app");
const distMain = path.join(desktopDir, "dist", "main.js");
const iconIcns = path.join(desktopDir, "assets", "icon.icns");

if (!fs.existsSync(electronApp)) {
  if (!fs.existsSync(electronInstallScript)) {
    console.error(
      `Electron package not found at ${electronPkgDir}. Run \`npm ci\` (or \`npm install\`) and \`npx install-electron\` inside desktop/ first.`,
    );
    process.exit(1);
  }
  console.log("Electron.app not found; downloading Electron via install-electron...");
  try {
    execFileSync(process.execPath, [electronInstallScript], {
      cwd: desktopDir,
      stdio: "inherit",
    });
  } catch (err) {
    const detail = err instanceof Error ? err.message : String(err);
    console.error(
      `Failed to download Electron.app (${detail}). Connect to the internet and run \`npx install-electron\` inside desktop/, then re-run \`npm run build:app\`.`,
    );
    process.exit(1);
  }
}
if (!fs.existsSync(electronApp)) {
  console.error(
    `Electron.app is still missing at ${electronApp}. Run \`npx install-electron\` inside desktop/, then re-run \`npm run build:app\`.`,
  );
  process.exit(1);
}
if (!fs.existsSync(distMain)) {
  console.error(`Compiled bundle not found at ${distMain}. Run \`npm run build\` first.`);
  process.exit(1);
}
const distMainSource = fs.readFileSync(distMain, "utf-8");
const distHasRehearsalMarker = distMainSource.includes("MEL_REHEARSAL_BUILD_MARKER");
if (strictRelease && distHasRehearsalMarker) {
  console.error(
    "ERROR: dist/main.js was built with rehearsal overrides (MEL_REHEARSAL_BUILD_MARKER). " +
      "Refusing to package a release Mel.app.",
  );
  process.exit(1);
}
if (!fs.existsSync(iconIcns)) {
  console.error(`App icon not found at ${iconIcns}.`);
  process.exit(1);
}

// Required licence files bundled inside Mel.app/Contents/Resources/licenses/ (M46 PR 4B Phase 4).
const requiredLicenses = [
  { name: "MEL-LICENSE", src: path.join(repoRoot, "LICENSE") },
  { name: "ELECTRON-LICENSE", src: path.join(electronDistDir, "LICENSE") },
  { name: "LICENSES.chromium.html", src: path.join(electronDistDir, "LICENSES.chromium.html") },
  { name: "UV-LICENSE-MIT", src: path.join(desktopDir, "assets", "licenses", "UV-LICENSE-MIT") },
  {
    name: "UV-LICENSE-APACHE",
    src: path.join(desktopDir, "assets", "licenses", "UV-LICENSE-APACHE"),
  },
];
for (const lic of requiredLicenses) {
  if (!fs.existsSync(lic.src)) {
    console.error(`Required licence file missing: ${lic.src}`);
    process.exit(1);
  }
}

function ensurePinnedUvBinary(destUvPath, pin) {
  const cacheDir = path.join(desktopDir, ".uv-cache");
  fs.mkdirSync(cacheDir, { recursive: true });
  const archivePath = args.uvArchive ?? path.join(cacheDir, pin.archive);

  if (!fs.existsSync(archivePath)) {
    console.log(`Downloading pinned uv ${pin.version} (${pin.archive})...`);
    const tmpDownload = `${archivePath}.tmp-${process.pid}`;
    try {
      execFileSync("curl", ["-fsSL", pin.url, "-o", tmpDownload], { stdio: "inherit" });
      fs.renameSync(tmpDownload, archivePath);
    } catch (err) {
      fs.rmSync(tmpDownload, { force: true });
      throw err;
    }
  }

  const actualSha = sha256File(archivePath).toLowerCase();
  const expectedSha = String(pin.sha256).toLowerCase();
  if (actualSha !== expectedSha) {
    throw new Error(
      `SHA-256 mismatch for ${archivePath}: expected ${expectedSha}, got ${actualSha}`,
    );
  }
  console.log(`Verified uv ${pin.version} archive SHA-256 (${actualSha})`);

  const extractDir = fs.mkdtempSync(path.join(os.tmpdir(), "mel-uv-extract-"));
  try {
    execFileSync("tar", ["-xzf", archivePath, "-C", extractDir], { stdio: "inherit" });
    const candidates = [
      path.join(extractDir, `uv-${pin.target}`, "uv"),
      path.join(extractDir, "uv"),
    ];
    const found = candidates.find((p) => fs.existsSync(p));
    if (!found) {
      throw new Error(`Could not find extracted uv binary inside ${archivePath}`);
    }
    fs.copyFileSync(found, destUvPath);
    fs.chmodSync(destUvPath, 0o755);
  } finally {
    fs.rmSync(extractDir, { recursive: true, force: true });
  }
}

function buildOrCopyWheel(destInstallerDir) {
  const expectedWheelName = `maverick_harness-${version}-py3-none-any.whl`;
  let srcWheel = args.wheel;
  let tempWheelDir = null;

  if (!srcWheel) {
    tempWheelDir = fs.mkdtempSync(path.join(os.tmpdir(), "mel-wheel-build-"));
    console.log(`Building Mel ${version} wheel for bundled installer...`);
    try {
      execFileSync("uv", ["build", "--wheel", "--offline", "--out-dir", tempWheelDir], {
        cwd: repoRoot,
        stdio: "inherit",
      });
    } catch {
      execFileSync("uv", ["build", "--wheel", "--out-dir", tempWheelDir], {
        cwd: repoRoot,
        stdio: "inherit",
      });
    }
    const wheels = fs.readdirSync(tempWheelDir).filter((f) => f.endsWith(".whl"));
    if (wheels.length !== 1) {
      throw new Error(`Expected 1 wheel from uv build, found: ${wheels.join(", ")}`);
    }
    srcWheel = path.join(tempWheelDir, wheels[0]);
  }

  try {
    const wheelName = path.basename(srcWheel);
    if (wheelName !== expectedWheelName) {
      throw new Error(
        `Wheel filename mismatch: expected ${expectedWheelName}, got ${wheelName}`,
      );
    }
    // Verify embedded Web UI static index.html is inside the wheel.
    const listing = execFileSync("unzip", ["-l", srcWheel], { encoding: "utf-8" });
    if (!listing.includes("maverick_harness/server/static/index.html")) {
      throw new Error(`Built wheel ${wheelName} is missing embedded static Web UI index.html`);
    }
    const destWheel = path.join(destInstallerDir, wheelName);
    fs.copyFileSync(srcWheel, destWheel);
    return { wheelName, destWheel };
  } finally {
    if (tempWheelDir) {
      fs.rmSync(tempWheelDir, { recursive: true, force: true });
    }
  }
}

function buildOrCopyConstraints(destInstallerDir) {
  const constraintsFilename = "constraints.txt";
  const destConstraints = path.join(destInstallerDir, constraintsFilename);
  if (args.constraints) {
    fs.copyFileSync(args.constraints, destConstraints);
    return { constraintsFilename, destConstraints };
  }
  console.log("Exporting tested library versions (constraints.txt) from uv.lock...");
  execFileSync(
    "uv",
    [
      "export",
      "--frozen",
      "--no-dev",
      "--no-emit-project",
      "--no-hashes",
      "--no-annotate",
      "--no-header",
      "--output-file",
      destConstraints,
    ],
    {
      cwd: repoRoot,
      stdio: "inherit",
    },
  );
  return { constraintsFilename, destConstraints };
}

const outDir = args.outDir ?? path.join(desktopDir, "out");
const appBundle = path.join(outDir, "Mel.app");
const contentsDir = path.join(appBundle, "Contents");
const macOsDir = path.join(contentsDir, "MacOS");
const resourcesDir = path.join(contentsDir, "Resources");
const appDir = path.join(resourcesDir, "app");
const licensesDir = path.join(resourcesDir, "licenses");
const installerDir = path.join(resourcesDir, "installer");
const infoPlist = path.join(contentsDir, "Info.plist");

fs.mkdirSync(outDir, { recursive: true });
fs.rmSync(appBundle, { recursive: true, force: true });

// Use `ditto` so macOS symlinks and embedded Electron frameworks stay intact.
execFileSync("ditto", [electronApp, appBundle], { stdio: "inherit" });

// Rename main executable from Electron -> Mel.
const oldExec = path.join(macOsDir, "Electron");
const newExec = path.join(macOsDir, "Mel");
if (fs.existsSync(oldExec)) {
  fs.renameSync(oldExec, newExec);
}

// Replace default Electron app with Mel's bundled main.js + minimal package.json.
fs.rmSync(path.join(resourcesDir, "default_app.asar"), { force: true });
fs.rmSync(path.join(resourcesDir, "electron.icns"), { force: true });
fs.mkdirSync(path.join(appDir, "dist"), { recursive: true });
fs.copyFileSync(distMain, path.join(appDir, "dist", "main.js"));
fs.writeFileSync(
  path.join(appDir, "package.json"),
  JSON.stringify(
    {
      name: "mel-desktop",
      productName: "Mel",
      version,
      main: "dist/main.js",
    },
    null,
    2,
  ) + "\n",
);

// Install Mel icon and update-verification public key.
fs.copyFileSync(iconIcns, path.join(resourcesDir, "icon.icns"));
const updatePubKeySrc =
  args.publicKeyFile ??
  ((process.env["MEL_BUILD_UPDATE_PUBLIC_KEY_FILE"] ?? "").trim()
    ? path.resolve(process.env["MEL_BUILD_UPDATE_PUBLIC_KEY_FILE"].trim())
    : path.join(desktopDir, "update-public-key.pem"));
if (fs.existsSync(updatePubKeySrc)) {
  fs.copyFileSync(updatePubKeySrc, path.join(resourcesDir, "update-public-key.pem"));
}
if (isRehearsalBuild || distHasRehearsalMarker) {
  fs.writeFileSync(
    path.join(resourcesDir, "rehearsal-build.json"),
    JSON.stringify({ isRehearsalBuild: true, version }, null, 2) + "\n",
  );
}

// Copy Mel, Electron, Chromium, and uv licences into Contents/Resources/licenses/.
fs.mkdirSync(licensesDir, { recursive: true });
for (const lic of requiredLicenses) {
  fs.copyFileSync(lic.src, path.join(licensesDir, lic.name));
}

// Bundle checksum-verified uv + matching Mel wheel + tested constraints (M46 PR 4B Phase 2).
let bundledUvPath = null;
if (!args.skipInstaller) {
  const pin = JSON.parse(fs.readFileSync(path.join(desktopDir, "uv-pin.json"), "utf-8"));
  fs.mkdirSync(installerDir, { recursive: true });
  bundledUvPath = path.join(installerDir, "uv");
  ensurePinnedUvBinary(bundledUvPath, pin);
  const { wheelName, destWheel } = buildOrCopyWheel(installerDir);
  const { constraintsFilename, destConstraints } = buildOrCopyConstraints(installerDir);

  const manifest = {
    version,
    wheelFilename: wheelName,
    wheelSha256: sha256File(destWheel),
    constraintsFilename,
    constraintsSha256: sha256File(destConstraints),
    uvVersion: String(pin.version),
    uvFilename: "uv",
    uvSha256: sha256File(bundledUvPath),
  };
  fs.writeFileSync(
    path.join(installerDir, "manifest.json"),
    JSON.stringify(manifest, null, 2) + "\n",
  );
  console.log(`Bundled installer payload: Mel ${version} + uv ${pin.version}`);
}

// Update Info.plist metadata.
function setPlistKey(key, value) {
  try {
    execFileSync("/usr/libexec/PlistBuddy", ["-c", `Set :${key} ${value}`, infoPlist], {
      stdio: "pipe",
    });
  } catch {
    execFileSync("/usr/libexec/PlistBuddy", ["-c", `Add :${key} string ${value}`, infoPlist], {
      stdio: "pipe",
    });
  }
}

setPlistKey("CFBundleName", "Mel");
setPlistKey("CFBundleDisplayName", "Mel");
setPlistKey("CFBundleExecutable", "Mel");
setPlistKey("CFBundleIdentifier", "com.maverickharness.mel");
setPlistKey("CFBundleShortVersionString", version);
setPlistKey("CFBundleVersion", version);
setPlistKey("CFBundleIconFile", "icon.icns");
setPlistKey("LSMinimumSystemVersion", "13.0");

// M46 Phase 8: declare folder support in Info.plist before signing so macOS
// Finder and the Dock allow dropping folders onto Mel.app.
function runPlistBuddy(cmd) {
  execFileSync("/usr/libexec/PlistBuddy", ["-c", cmd, infoPlist], {
    stdio: "pipe",
  });
}

try {
  runPlistBuddy("Delete :CFBundleDocumentTypes");
} catch {
  // Key didn't exist yet.
}
runPlistBuddy("Add :CFBundleDocumentTypes array");
runPlistBuddy("Add :CFBundleDocumentTypes:0 dict");
runPlistBuddy("Add :CFBundleDocumentTypes:0:CFBundleTypeName string Folder");
runPlistBuddy("Add :CFBundleDocumentTypes:0:CFBundleTypeRole string Viewer");
runPlistBuddy("Add :CFBundleDocumentTypes:0:LSHandlerRank string Alternate");
runPlistBuddy("Add :CFBundleDocumentTypes:0:LSItemContentTypes array");
runPlistBuddy("Add :CFBundleDocumentTypes:0:LSItemContentTypes:0 string public.folder");

// Ad-hoc sign bundled uv first (if present) and then the full app bundle,
// then verify signature strictly so macOS launches cleanly after Open Anyway.
if (bundledUvPath && fs.existsSync(bundledUvPath)) {
  execFileSync("codesign", ["--force", "--sign", "-", bundledUvPath], {
    stdio: "inherit",
  });
  // Update manifest uvSha256 after ad-hoc signing uv so runtime verification matches!
  const manifestPath = path.join(installerDir, "manifest.json");
  const manifest = JSON.parse(fs.readFileSync(manifestPath, "utf-8"));
  manifest.uvSha256 = sha256File(bundledUvPath);
  fs.writeFileSync(manifestPath, JSON.stringify(manifest, null, 2) + "\n");
}

execFileSync("codesign", ["--force", "--deep", "--sign", "-", appBundle], {
  stdio: "inherit",
});
execFileSync("codesign", ["--verify", "--deep", "--strict", appBundle], {
  stdio: "inherit",
});

console.log(`Built and verified ${appBundle} (version ${version})`);

if (args.zipOut) {
  fs.mkdirSync(path.dirname(args.zipOut), { recursive: true });
  fs.rmSync(args.zipOut, { force: true });
  execFileSync("ditto", ["-c", "-k", "--sequesterRsrc", "--keepParent", appBundle, args.zipOut], {
    stdio: "inherit",
  });
  const zipSha = sha256File(args.zipOut);
  console.log(`Zipped ${args.zipOut} (sha256: ${zipSha})`);
}
