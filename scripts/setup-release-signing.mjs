#!/usr/bin/env node
/**
 * One-time release signing setup script for Mel maintainers (M51 PR 1).
 *
 * Generates an Ed25519 keypair in memory:
 * - Refuses to overwrite an existing real key in `desktop/update-public-key.pem`
 *   or an existing `MEL_RELEASE_SIGNING_KEY` GitHub secret unless `--replace-key`
 *   is explicitly passed (since replacing it makes already-installed apps refuse
 *   later updates).
 * - Never overwrites an existing backup file, and resolves real paths (F213) so
 *   a symlinked folder cannot place the backup inside the git repository.
 * - Saves in safe order:
 *     1. Optional 0600 local backup (strictly outside the repo).
 *     2. GitHub Actions secret `MEL_RELEASE_SIGNING_KEY` via `gh secret set`
 *        (piped over stdin; NEVER printed or logged).
 *     3. SPKI public key at `desktop/update-public-key.pem`.
 *   If any step fails, prints exactly what was and was not saved.
 *
 * Usage:
 *   node scripts/setup-release-signing.mjs [--repo owner/name] [--backup /safe/path/key.pem] [--no-backup] [--replace-key] [--dry-run]
 */

import { spawnSync } from "node:child_process";
import * as crypto from "node:crypto";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import * as readline from "node:readline/promises";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(__dirname, "..");

export const DEFAULT_SECRET_NAME = "MEL_RELEASE_SIGNING_KEY";
export const DEFAULT_PUBLIC_KEY_PATH = path.join(repoRoot, "desktop", "update-public-key.pem");

export function expandHomePath(rawPath, homeDir = os.homedir()) {
  const trimmed = String(rawPath || "").trim();
  if (!trimmed) return "";
  if (trimmed === "~") return homeDir;
  if (trimmed.startsWith("~/")) {
    return path.join(homeDir, trimmed.slice(2));
  }
  return trimmed;
}

export function isPathInsideDir(targetPath, dirPath) {
  const resolvedTarget = path.resolve(targetPath);
  const resolvedDir = path.resolve(dirPath);
  const rel = path.relative(resolvedDir, resolvedTarget);
  return rel === "" || (!rel.startsWith("..") && !path.isAbsolute(rel));
}

/**
 * Resolve a path through symlinks by walking up to the nearest existing ancestor
 * and calling `fs.realpathSync` there, then re-attaching the remaining segments (F213).
 */
export function resolveRealPath(targetPath) {
  const abs = path.resolve(targetPath);
  const pending = [];
  let cur = abs;
  while (true) {
    try {
      const realBase = fs.realpathSync(cur);
      return pending.length > 0 ? path.join(realBase, ...pending.reverse()) : realBase;
    } catch {
      const parent = path.dirname(cur);
      if (parent === cur) {
        return abs;
      }
      pending.push(path.basename(cur));
      cur = parent;
    }
  }
}

function pathExistsEvenIfDanglingSymlink(targetPath) {
  try {
    fs.lstatSync(targetPath);
    return true;
  } catch {
    return false;
  }
}

export function isRealEd25519PublicKeyFile(filePath) {
  if (!filePath || !fs.existsSync(filePath)) return false;
  try {
    const raw = fs.readFileSync(filePath, "utf-8").trim();
    if (!raw.includes("-----BEGIN PUBLIC KEY-----")) return false;
    const keyObj = crypto.createPublicKey(raw);
    return keyObj.asymmetricKeyType === "ed25519";
  } catch {
    return false;
  }
}

export function validateBackupPath(rawPath, { repoDir = repoRoot, homeDir = os.homedir() } = {}) {
  const expanded = expandHomePath(rawPath, homeDir);
  if (!expanded) {
    return { ok: false, error: "Backup path cannot be empty." };
  }
  const resolved = path.resolve(expanded);
  const realRepoDir = resolveRealPath(repoDir);
  const realTarget = resolveRealPath(resolved);

  if (isPathInsideDir(resolved, repoDir) || isPathInsideDir(realTarget, realRepoDir)) {
    return {
      ok: false,
      error: `Refusing to save the private key inside the git repository (${realRepoDir}). Choose a location outside the repo (for example an encrypted drive or ~/.config/mel/).`,
    };
  }

  if (pathExistsEvenIfDanglingSymlink(resolved) || pathExistsEvenIfDanglingSymlink(realTarget)) {
    return {
      ok: false,
      error: `Refusing to overwrite existing backup file: ${resolved}. Choose a new file name so an earlier backup key cannot be lost.`,
    };
  }

  return { ok: true, resolvedPath: realTarget };
}

export function generateEd25519KeypairPem() {
  const { publicKey, privateKey } = crypto.generateKeyPairSync("ed25519");
  const publicKeyPem = publicKey.export({ type: "spki", format: "pem" }).toString();
  const privateKeyPem = privateKey.export({ type: "pkcs8", format: "pem" }).toString();
  return { publicKeyPem, privateKeyPem };
}

export function writePrivateKeyBackup(destPath, privateKeyPem, { repoDir = repoRoot } = {}) {
  const check = validateBackupPath(destPath, { repoDir });
  if (!check.ok) {
    throw new Error(check.error);
  }
  const target = check.resolvedPath;
  fs.mkdirSync(path.dirname(target), { recursive: true, mode: 0o700 });
  // Re-verify real path after directory creation so a symlinked parent cannot redirect into the repo.
  const finalRealTarget = resolveRealPath(target);
  const realRepoDir = resolveRealPath(repoDir);
  if (isPathInsideDir(finalRealTarget, realRepoDir)) {
    throw new Error(
      `Refusing to save the private key inside the git repository (${realRepoDir}).`,
    );
  }
  // Use `wx` (O_CREAT | O_EXCL) so an existing backup file can never be overwritten.
  fs.writeFileSync(finalRealTarget, privateKeyPem, {
    encoding: "utf-8",
    mode: 0o600,
    flag: "wx",
  });
  fs.chmodSync(finalRealTarget, 0o600);
  return finalRealTarget;
}

export function checkGitHubSecretExists({ repo, secretName = DEFAULT_SECRET_NAME } = {}) {
  const args = ["secret", "list"];
  if (repo) {
    args.push("--repo", repo);
  }
  const res = spawnSync("gh", args, {
    cwd: repoRoot,
    encoding: "utf-8",
    stdio: ["ignore", "pipe", "pipe"],
  });
  if (res.error) {
    throw new Error(`Could not run \`gh secret list\`: ${res.error.message}`);
  }
  if (res.status !== 0) {
    const detail = (res.stderr || res.stdout || "").trim();
    throw new Error(
      `Could not check existing GitHub secrets via \`gh secret list\` (exit ${res.status})${detail ? `: ${detail}` : ""}`,
    );
  }
  const lines = String(res.stdout || "")
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter(Boolean);
  for (const line of lines) {
    const name = line.split(/\s+/)[0];
    if (name === secretName) {
      return true;
    }
  }
  return false;
}

function storeSecretInGitHub(privateKeyPem, { repo, secretName = DEFAULT_SECRET_NAME } = {}) {
  const args = ["secret", "set", secretName];
  if (repo) {
    args.push("--repo", repo);
  }
  const res = spawnSync("gh", args, {
    cwd: repoRoot,
    input: privateKeyPem,
    encoding: "utf-8",
    stdio: ["pipe", "pipe", "pipe"],
  });
  if (res.error) {
    throw new Error(`Could not run \`gh secret set\`: ${res.error.message}`);
  }
  if (res.status !== 0) {
    const detail = (res.stderr || res.stdout || "").trim();
    throw new Error(
      `\`gh secret set ${secretName}\` failed (exit ${res.status})${detail ? `: ${detail}` : ""}`,
    );
  }
}

function formatStateSummary({ backupSavedPath, backupRequested, secretSaved, publicKeySaved, publicKeyOut }) {
  const lines = ["Current state:"];
  if (backupSavedPath) {
    lines.push(`  - Local backup: SAVED at ${backupSavedPath}`);
  } else if (backupRequested) {
    lines.push("  - Local backup: NOT saved");
  } else {
    lines.push("  - Local backup: not requested");
  }
  lines.push(
    `  - GitHub secret ${DEFAULT_SECRET_NAME}: ${secretSaved ? "SAVED" : "NOT saved"}`,
  );
  lines.push(
    `  - Public key ${publicKeyOut}: ${publicKeySaved ? "SAVED" : "NOT saved"}`,
  );
  return lines.join("\n");
}

function parseArgs(argv) {
  const opts = {
    repo: null,
    backup: null,
    noBackup: false,
    replaceKey: false,
    dryRun: false,
    publicKeyOut: DEFAULT_PUBLIC_KEY_PATH,
    help: false,
  };
  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i];
    if (arg === "--repo" && argv[i + 1]) opts.repo = argv[++i];
    else if (arg === "--backup" && argv[i + 1]) opts.backup = argv[++i];
    else if (arg === "--no-backup") opts.noBackup = true;
    else if (arg === "--replace-key") opts.replaceKey = true;
    else if (arg === "--dry-run") opts.dryRun = true;
    else if (arg === "--public-key-out" && argv[i + 1]) opts.publicKeyOut = path.resolve(argv[++i]);
    else if (arg === "--help" || arg === "-h") opts.help = true;
    else throw new Error(`Unknown or incomplete argument: ${arg}`);
  }
  return opts;
}

async function runCli() {
  const opts = parseArgs(process.argv.slice(2));
  if (opts.help) {
    console.log(
      [
        "Usage: node scripts/setup-release-signing.mjs [options]",
        "",
        "Generates an Ed25519 signing keypair for Mel macOS updates:",
        "  1. Optionally saves a 0600 backup copy strictly outside the repository (never overwrites).",
        `  2. Stores the private key in GitHub Actions secret ${DEFAULT_SECRET_NAME} (never printed).`,
        "  3. Writes the public key to desktop/update-public-key.pem.",
        "",
        "Options:",
        "  --repo <owner/name>     Target GitHub repository (defaults to current repo)",
        "  --backup <path>         Save a 0600 backup of the private key to <path> (outside repo)",
        "  --no-backup             Skip saving a local backup file",
        "  --replace-key           Explicitly replace an existing signing key / GitHub secret",
        "  --public-key-out <path> Override public key output path",
        "  --dry-run               Validate and simulate without calling GitHub or writing files",
      ].join("\n"),
    );
    return;
  }

  // Guard 1: Refuse to overwrite an existing real public key unless --replace-key is passed.
  const publicKeyAlreadyConfigured = isRealEd25519PublicKeyFile(opts.publicKeyOut);
  if (publicKeyAlreadyConfigured && !opts.replaceKey) {
    throw new Error(
      `Refusing to replace existing Ed25519 public key at ${opts.publicKeyOut}. ` +
        "Already-installed copies of Mel.app trust this public key and will refuse later updates signed with a different key. " +
        "If you really intend to rotate the signing key, re-run with --replace-key.",
    );
  }

  // Guard 2: Refuse to overwrite an existing GitHub secret unless --replace-key is passed.
  if (!opts.dryRun) {
    const secretAlreadyExists = checkGitHubSecretExists({ repo: opts.repo });
    if (secretAlreadyExists && !opts.replaceKey) {
      throw new Error(
        `Refusing to replace existing GitHub secret ${DEFAULT_SECRET_NAME}. ` +
          "Already-installed copies of Mel.app trust the matching public key and will refuse later updates if the secret is replaced. " +
          "If you really intend to rotate the signing key, re-run with --replace-key.",
      );
    }
  }

  let backupPath = opts.backup;
  if (!opts.noBackup && !backupPath && process.stdin.isTTY && !opts.dryRun) {
    const rl = readline.createInterface({ input: process.stdin, output: process.stdout });
    try {
      const answer = await rl.question(
        "Optional backup file path for the private key (outside this repo, e.g. ~/mel-release-signing-key.pem; press Enter to skip): ",
      );
      if (answer.trim()) {
        backupPath = answer.trim();
      }
    } finally {
      rl.close();
    }
  }

  if (backupPath) {
    const check = validateBackupPath(backupPath, { repoDir: repoRoot });
    if (!check.ok) {
      throw new Error(check.error);
    }
    backupPath = check.resolvedPath;
  }

  // Generate fresh Ed25519 keypair in memory. Never print privateKeyPem.
  const { publicKeyPem, privateKeyPem } = generateEd25519KeypairPem();

  if (opts.dryRun) {
    console.log("[dry-run] Generated Ed25519 keypair (private key not printed).");
    if (backupPath) {
      console.log(`[dry-run] 1. Would save 0600 private key backup to ${backupPath}.`);
    } else {
      console.log("[dry-run] 1. Would skip local backup file.");
    }
    console.log(`[dry-run] 2. Would store private key in GitHub secret ${DEFAULT_SECRET_NAME}.`);
    console.log(`[dry-run] 3. Would write public key to ${opts.publicKeyOut}.`);
    return;
  }

  let backupSavedPath = null;
  let secretSaved = false;
  let publicKeySaved = false;
  const backupRequested = Boolean(backupPath);

  // 1. Save optional 0600 backup FIRST (strictly outside the repo, never overwriting).
  if (backupPath) {
    try {
      backupSavedPath = writePrivateKeyBackup(backupPath, privateKeyPem, { repoDir: repoRoot });
      console.log(`Saved 0600 private key backup to ${backupSavedPath}. Keep it safe and offline.`);
    } catch (err) {
      const reason = err instanceof Error ? err.message : String(err);
      throw new Error(
        `Failed to write private key backup: ${reason}\n` +
          formatStateSummary({
            backupSavedPath,
            backupRequested,
            secretSaved,
            publicKeySaved,
            publicKeyOut: opts.publicKeyOut,
          }),
      );
    }
  } else {
    console.log("Skipped local backup file (no backup path provided).");
  }

  // 2. Store private key in GitHub secret without printing it.
  try {
    storeSecretInGitHub(privateKeyPem, { repo: opts.repo });
    secretSaved = true;
    console.log(`Stored private key in GitHub Actions secret ${DEFAULT_SECRET_NAME}.`);
  } catch (err) {
    const reason = err instanceof Error ? err.message : String(err);
    throw new Error(
      `${reason}\n` +
        formatStateSummary({
          backupSavedPath,
          backupRequested,
          secretSaved,
          publicKeySaved,
          publicKeyOut: opts.publicKeyOut,
        }),
    );
  }

  // 3. Write public key into the repo for Mel.app.
  try {
    fs.mkdirSync(path.dirname(opts.publicKeyOut), { recursive: true });
    fs.writeFileSync(opts.publicKeyOut, publicKeyPem, "utf-8");
    publicKeySaved = true;
    console.log(`Wrote Ed25519 public key to ${opts.publicKeyOut}.`);
    console.log("Next: review `git diff desktop/update-public-key.pem`, commit it, and push.");
  } catch (err) {
    const reason = err instanceof Error ? err.message : String(err);
    throw new Error(
      `Failed to write public key to ${opts.publicKeyOut}: ${reason}\n` +
        formatStateSummary({
          backupSavedPath,
          backupRequested,
          secretSaved,
          publicKeySaved,
          publicKeyOut: opts.publicKeyOut,
        }),
    );
  }
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  runCli().catch((err) => {
    console.error(`ERROR: ${err instanceof Error ? err.message : String(err)}`);
    process.exit(1);
  });
}
