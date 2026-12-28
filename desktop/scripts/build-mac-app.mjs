import { execFileSync } from "node:child_process";
import * as fs from "node:fs";
import * as path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const desktopDir = path.resolve(__dirname, "..");
const pkg = JSON.parse(fs.readFileSync(path.join(desktopDir, "package.json"), "utf-8"));
const version = String(pkg.version || "0.12.0");

if (process.platform !== "darwin") {
  console.error("Mel.app packaging is only supported on macOS.");
  process.exit(1);
}

const electronPkgDir = path.join(desktopDir, "node_modules", "electron");
const electronInstallScript = path.join(electronPkgDir, "install.js");
const electronApp = path.join(electronPkgDir, "dist", "Electron.app");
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
if (!fs.existsSync(iconIcns)) {
  console.error(`App icon not found at ${iconIcns}.`);
  process.exit(1);
}

const outDir = path.join(desktopDir, "out");
const appBundle = path.join(outDir, "Mel.app");
const contentsDir = path.join(appBundle, "Contents");
const macOsDir = path.join(contentsDir, "MacOS");
const resourcesDir = path.join(contentsDir, "Resources");
const appDir = path.join(resourcesDir, "app");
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

// Install Mel icon.
fs.copyFileSync(iconIcns, path.join(resourcesDir, "icon.icns"));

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

// Ad-hoc sign so macOS launches the modified bundle cleanly from the Dock / Finder.
execFileSync("codesign", ["--force", "--deep", "--sign", "-", appBundle], {
  stdio: "inherit",
});

console.log(`Built ${appBundle} (version ${version})`);
