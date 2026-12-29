#!/usr/bin/env node
/**
 * One-time release signing setup script for Mel maintainers (M51 PR 1).
 *
 * Generates an Ed25519 keypair in memory:
 * - Stores the private key directly in GitHub Actions secret `MEL_RELEASE_SIGNING_KEY`
 *   via `gh secret set` (piped over stdin; NEVER printed or logged).
 * - Optionally saves a 0600 backup copy of the private key to a user-chosen path
 *   strictly OUTSIDE the git repository.
 * - Writes the SPKI public key to `desktop/update-public-key.pem` so it can be
 *   committed and bundled inside Mel.app.
 *
 * Usage:
 *   node scripts/setup-release-signing.mjs [--repo owner/name] [--backup /safe/path/key.pem] [--no-backup] [--dry-run]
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

export function validateBackupPath(rawPath, { repoDir = repoRoot, homeDir = os.homedir() } = {}) {
  const expanded = expandHomePath(rawPath, homeDir);
  if (!expanded) {
    return { ok: false, error: "Backup path cannot be empty." };
  }
  const resolved = path.resolve(expanded);
  if (isPathInsideDir(resolved, repoDir)) {
    return {
      ok: false,
      error: `Refusing to save the private key inside the git repository (${repoDir}). Choose a location outside the repo (for example an encrypted drive or ~/.config/mel/).`,
    };
  }
  return { ok: true, resolvedPath: resolved };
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
  fs.writeFileSync(target, privateKeyPem, { encoding: "utf-8", mode: 0o600 });
  fs.chmodSync(target, 0o600);
  return target;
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

function parseArgs(argv) {
  const opts = {
    repo: null,
    backup: null,
    noBackup: false,
    dryRun: false,
    publicKeyOut: DEFAULT_PUBLIC_KEY_PATH,
    help: false,
  };
  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i];
    if (arg === "--repo" && argv[i + 1]) opts.repo = argv[++i];
    else if (arg === "--backup" && argv[i + 1]) opts.backup = argv[++i];
    else if (arg === "--no-backup") opts.noBackup = true;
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
        `  1. Stores the private key in GitHub Actions secret ${DEFAULT_SECRET_NAME} (never printed).`,
        "  2. Lets you save a 0600 backup copy outside the repository.",
        "  3. Writes the public key to desktop/update-public-key.pem.",
        "",
        "Options:",
        "  --repo <owner/name>     Target GitHub repository (defaults to current repo)",
        "  --backup <path>         Save a 0600 backup of the private key to <path> (outside repo)",
        "  --no-backup             Skip saving a local backup file",
        "  --public-key-out <path> Override public key output path",
        "  --dry-run               Generate and verify without calling GitHub or writing files",
      ].join("\n"),
    );
    return;
  }

  // Generate fresh Ed25519 keypair in memory. Never print privateKeyPem.
  const { publicKeyPem, privateKeyPem } = generateEd25519KeypairPem();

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

  if (opts.dryRun) {
    console.log("[dry-run] Generated Ed25519 keypair (private key not printed).");
    console.log(`[dry-run] Would store private key in GitHub secret ${DEFAULT_SECRET_NAME}.`);
    console.log(`[dry-run] Would write public key to ${opts.publicKeyOut}.`);
    if (backupPath) {
      console.log(`[dry-run] Would save 0600 private key backup to ${backupPath}.`);
    }
    return;
  }

  // 1. Store private key in GitHub secret without printing it.
  storeSecretInGitHub(privateKeyPem, { repo: opts.repo });
  console.log(`Stored private key in GitHub Actions secret ${DEFAULT_SECRET_NAME}.`);

  // 2. Save optional 0600 backup strictly outside the repo.
  if (backupPath) {
    const saved = writePrivateKeyBackup(backupPath, privateKeyPem, { repoDir: repoRoot });
    console.log(`Saved 0600 private key backup to ${saved}. Keep it safe and offline.`);
  } else {
    console.log("Skipped local backup file (no backup path provided).");
  }

  // 3. Write public key into the repo for Mel.app.
  fs.mkdirSync(path.dirname(opts.publicKeyOut), { recursive: true });
  fs.writeFileSync(opts.publicKeyOut, publicKeyPem, "utf-8");
  console.log(`Wrote Ed25519 public key to ${opts.publicKeyOut}.`);
  console.log("Next: review `git diff desktop/update-public-key.pem`, commit it, and push.");
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  runCli().catch((err) => {
    console.error(`ERROR: ${err instanceof Error ? err.message : String(err)}`);
    process.exit(1);
  });
}
