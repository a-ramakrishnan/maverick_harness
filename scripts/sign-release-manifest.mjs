#!/usr/bin/env node
/**
 * Sign and verify Mel's macOS update manifest (`mel-update-macos-arm64.json`) with Ed25519 (M51 PR 1).
 *
 * Modes:
 *   --sign             Sign the release zip using MEL_RELEASE_SIGNING_KEY (env) and verify against --public-key.
 *   --verify           Verify an existing signed manifest against --public-key (and --zip if given).
 *   --practice         Generate an ephemeral throwaway Ed25519 keypair, sign & verify the zip,
 *                      and self-test that tampering, wrong keys, and missing signatures fail.
 *   --check-public-key Verify that --public-key holds a real Ed25519 public key (F212).
 *                      Pass --warn-only on practice runs to warn instead of failing.
 *
 * Security: Never prints or logs private key material.
 */

import * as crypto from "node:crypto";
import * as fs from "node:fs";
import * as path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(__dirname, "..");

export const UPDATE_MANIFEST_SCHEMA_VERSION = 1;
export const DEFAULT_MIN_MACOS = "13.0";

export function canonicalManifestBytes(payload) {
  const canonical = JSON.stringify({
    schemaVersion: payload.schemaVersion,
    version: payload.version,
    filename: payload.filename,
    size: payload.size,
    sha256: String(payload.sha256).toLowerCase(),
    minMacOS: payload.minMacOS,
  });
  return Buffer.from(canonical, "utf-8");
}

export function sha256File(filePath) {
  const hash = crypto.createHash("sha256");
  hash.update(fs.readFileSync(filePath));
  return hash.digest("hex");
}

function decodeKeyPem(raw) {
  const trimmed = String(raw || "").trim();
  if (!trimmed) return "";
  if (trimmed.includes("-----BEGIN ")) {
    return trimmed;
  }
  // Allow base64-encoded PEM in GitHub secrets as well as raw multi-line PEM.
  try {
    const decoded = Buffer.from(trimmed, "base64").toString("utf-8").trim();
    if (decoded.includes("-----BEGIN ")) {
      return decoded;
    }
  } catch {
    // fall through
  }
  return trimmed;
}

export function parseEd25519PublicKey(pem) {
  const decoded = decodeKeyPem(pem);
  if (!decoded || !decoded.includes("-----BEGIN PUBLIC KEY-----")) {
    throw new Error(
      "Missing or unconfigured Ed25519 public key. Run `node scripts/setup-release-signing.mjs` first.",
    );
  }
  const keyObj = crypto.createPublicKey(decoded);
  if (keyObj.asymmetricKeyType !== "ed25519") {
    throw new Error(`Expected an Ed25519 public key, got ${String(keyObj.asymmetricKeyType)}.`);
  }
  return keyObj;
}

export function parseEd25519PrivateKey(pem) {
  const decoded = decodeKeyPem(pem);
  if (!decoded || !decoded.includes("-----BEGIN PRIVATE KEY-----")) {
    throw new Error(
      "MEL_RELEASE_SIGNING_KEY is missing or not a valid PKCS#8 Ed25519 private key.",
    );
  }
  const keyObj = crypto.createPrivateKey(decoded);
  if (keyObj.asymmetricKeyType !== "ed25519") {
    throw new Error(`Expected an Ed25519 private key, got ${String(keyObj.asymmetricKeyType)}.`);
  }
  return keyObj;
}

export function buildManifestPayload({ zipPath, version, minMacOS = DEFAULT_MIN_MACOS }) {
  if (!zipPath || !fs.existsSync(zipPath)) {
    throw new Error(`Release app archive not found: ${zipPath}`);
  }
  const cleanVersion = String(version || "").trim().replace(/^v/, "");
  if (!/^\d+\.\d+\.\d+(?:-[0-9A-Za-z.-]+)?$/.test(cleanVersion)) {
    throw new Error(`Invalid release version: ${version}`);
  }
  const cleanMinMacOS = String(minMacOS || DEFAULT_MIN_MACOS).trim();
  if (!/^\d+(?:\.\d+){0,2}$/.test(cleanMinMacOS)) {
    throw new Error(`Invalid minimum macOS version: ${minMacOS}`);
  }
  const stat = fs.statSync(zipPath);
  if (!stat.isFile() || stat.size <= 0) {
    throw new Error(`Release app archive is empty or not a regular file: ${zipPath}`);
  }
  return {
    schemaVersion: UPDATE_MANIFEST_SCHEMA_VERSION,
    version: cleanVersion,
    filename: path.basename(zipPath),
    size: stat.size,
    sha256: sha256File(zipPath),
    minMacOS: cleanMinMacOS,
  };
}

export function signManifestPayload(payload, privateKeyObj) {
  const bytes = canonicalManifestBytes(payload);
  const signature = crypto.sign(null, bytes, privateKeyObj).toString("base64");
  return {
    ...payload,
    signature,
  };
}

export function verifySignedManifest(manifest, publicKeyObj, { zipPath, expectedVersion } = {}) {
  if (!manifest || typeof manifest !== "object") {
    throw new Error("Signed manifest is not a JSON object.");
  }
  if (manifest.schemaVersion !== UPDATE_MANIFEST_SCHEMA_VERSION) {
    throw new Error(`Unsupported manifest schemaVersion: ${String(manifest.schemaVersion)}`);
  }
  if (
    typeof manifest.version !== "string" ||
    !/^\d+\.\d+\.\d+(?:-[0-9A-Za-z.-]+)?$/.test(manifest.version)
  ) {
    throw new Error(`Invalid manifest version: ${String(manifest.version)}`);
  }
  if (
    typeof manifest.filename !== "string" ||
    !manifest.filename ||
    manifest.filename.includes("/") ||
    manifest.filename.includes("\\") ||
    manifest.filename.includes("..")
  ) {
    throw new Error(`Invalid manifest filename: ${String(manifest.filename)}`);
  }
  if (!Number.isInteger(manifest.size) || manifest.size <= 0) {
    throw new Error(`Invalid manifest size: ${String(manifest.size)}`);
  }
  if (typeof manifest.sha256 !== "string" || !/^[0-9a-f]{64}$/.test(manifest.sha256)) {
    throw new Error(`Invalid manifest sha256: ${String(manifest.sha256)}`);
  }
  if (
    typeof manifest.minMacOS !== "string" ||
    !/^\d+(?:\.\d+){0,2}$/.test(manifest.minMacOS)
  ) {
    throw new Error(`Invalid manifest minMacOS: ${String(manifest.minMacOS)}`);
  }
  if (typeof manifest.signature !== "string" || !manifest.signature.trim()) {
    throw new Error("Manifest signature is missing.");
  }
  const sigBytes = Buffer.from(manifest.signature.trim(), "base64");
  if (sigBytes.length !== 64) {
    throw new Error(`Invalid Ed25519 signature length: ${sigBytes.length} bytes (expected 64).`);
  }

  const bytes = canonicalManifestBytes(manifest);
  const valid = crypto.verify(null, bytes, publicKeyObj, sigBytes);
  if (!valid) {
    throw new Error("Ed25519 signature verification failed.");
  }

  if (expectedVersion) {
    const cleanExpected = String(expectedVersion).trim().replace(/^v/, "");
    if (manifest.version !== cleanExpected) {
      throw new Error(
        `Manifest version (${manifest.version}) does not match expected version (${cleanExpected}).`,
      );
    }
  }

  if (zipPath) {
    if (!fs.existsSync(zipPath)) {
      throw new Error(`Release archive not found for verification: ${zipPath}`);
    }
    const stat = fs.statSync(zipPath);
    const actualFilename = path.basename(zipPath);
    const actualSha = sha256File(zipPath);
    if (manifest.filename !== actualFilename) {
      throw new Error(
        `Manifest filename (${manifest.filename}) does not match archive (${actualFilename}).`,
      );
    }
    if (manifest.size !== stat.size) {
      throw new Error(
        `Manifest size (${manifest.size}) does not match archive size (${stat.size}).`,
      );
    }
    if (manifest.sha256 !== actualSha) {
      throw new Error(
        `Manifest SHA-256 (${manifest.sha256}) does not match archive SHA-256 (${actualSha}).`,
      );
    }
  }
}

function parseArgs(argv) {
  const opts = {
    mode: null,
    zip: null,
    version: null,
    minMacOS: DEFAULT_MIN_MACOS,
    publicKey: path.join(repoRoot, "desktop", "update-public-key.pem"),
    out: null,
    manifest: null,
    warnOnly: false,
  };
  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i];
    if (arg === "--sign") opts.mode = "sign";
    else if (arg === "--verify") opts.mode = "verify";
    else if (arg === "--practice") opts.mode = "practice";
    else if (arg === "--check-public-key") opts.mode = "check-public-key";
    else if (arg === "--warn-only") opts.warnOnly = true;
    else if (arg === "--zip" && argv[i + 1]) opts.zip = path.resolve(argv[++i]);
    else if (arg === "--version" && argv[i + 1]) opts.version = argv[++i];
    else if (arg === "--min-macos" && argv[i + 1]) opts.minMacOS = argv[++i];
    else if (arg === "--public-key" && argv[i + 1]) opts.publicKey = path.resolve(argv[++i]);
    else if (arg === "--out" && argv[i + 1]) opts.out = path.resolve(argv[++i]);
    else if (arg === "--manifest" && argv[i + 1]) opts.manifest = path.resolve(argv[++i]);
    else {
      throw new Error(`Unknown or incomplete argument: ${arg}`);
    }
  }
  return opts;
}

function runCli() {
  const opts = parseArgs(process.argv.slice(2));
  if (!opts.mode) {
    throw new Error("Specify one of --sign, --verify, --practice, or --check-public-key.");
  }

  if (opts.mode === "check-public-key") {
    let reason = "";
    try {
      if (!fs.existsSync(opts.publicKey)) {
        throw new Error(`Public key file not found: ${opts.publicKey}`);
      }
      const publicKeyPem = fs.readFileSync(opts.publicKey, "utf-8");
      parseEd25519PublicKey(publicKeyPem);
      console.log(`Verified Ed25519 release signing public key at ${opts.publicKey}.`);
      return;
    } catch (err) {
      reason = err instanceof Error ? err.message : String(err);
    }

    if (opts.warnOnly) {
      console.warn(
        `::warning::${opts.publicKey} does not contain a real Ed25519 public key (${reason}). ` +
          "Practice runs continue with a throwaway key, but tag releases will stop until you run `node scripts/setup-release-signing.mjs`.",
      );
      return;
    }
    throw new Error(
      `Release signing public key check failed for ${opts.publicKey}: ${reason}`,
    );
  }

  if (opts.mode === "sign") {
    const rawPrivateKey = process.env["MEL_RELEASE_SIGNING_KEY"];
    if (!rawPrivateKey || !rawPrivateKey.trim()) {
      throw new Error(
        "MEL_RELEASE_SIGNING_KEY secret is missing. Publishing cannot proceed without the release signing key.",
      );
    }
    const privateKeyObj = parseEd25519PrivateKey(rawPrivateKey);
    const publicKeyPem = fs.readFileSync(opts.publicKey, "utf-8");
    const publicKeyObj = parseEd25519PublicKey(publicKeyPem);

    // Ensure the secret private key corresponds to the committed public key inside Mel.app.
    const derivedPubDer = crypto
      .createPublicKey(privateKeyObj)
      .export({ type: "spki", format: "der" });
    const expectedPubDer = publicKeyObj.export({ type: "spki", format: "der" });
    if (!derivedPubDer.equals(expectedPubDer)) {
      throw new Error(
        "MEL_RELEASE_SIGNING_KEY does not match desktop/update-public-key.pem. Refusing to publish.",
      );
    }

    const payload = buildManifestPayload({
      zipPath: opts.zip,
      version: opts.version,
      minMacOS: opts.minMacOS,
    });
    const signed = signManifestPayload(payload, privateKeyObj);
    verifySignedManifest(signed, publicKeyObj, {
      zipPath: opts.zip,
      expectedVersion: opts.version,
    });

    const outPath = opts.out ?? path.join(path.dirname(opts.zip), "mel-update-macos-arm64.json");
    fs.mkdirSync(path.dirname(outPath), { recursive: true });
    fs.writeFileSync(outPath, JSON.stringify(signed, null, 2) + "\n", "utf-8");
    console.log(
      `Signed and verified ${path.basename(outPath)} for Mel ${signed.version} (${signed.filename}, ${signed.size} bytes, min macOS ${signed.minMacOS}).`,
    );
    return;
  }

  if (opts.mode === "verify") {
    if (!opts.manifest || !fs.existsSync(opts.manifest)) {
      throw new Error(`Signed manifest not found: ${opts.manifest}`);
    }
    const publicKeyPem = fs.readFileSync(opts.publicKey, "utf-8");
    const publicKeyObj = parseEd25519PublicKey(publicKeyPem);
    const manifest = JSON.parse(fs.readFileSync(opts.manifest, "utf-8"));
    verifySignedManifest(manifest, publicKeyObj, {
      zipPath: opts.zip ?? undefined,
      expectedVersion: opts.version ?? undefined,
    });
    console.log(
      `Verified Ed25519 signature of ${path.basename(opts.manifest)} (Mel ${manifest.version}, ${manifest.filename}).`,
    );
    return;
  }

  if (opts.mode === "practice") {
    // Exercise the exact signing + verification code path with an ephemeral throwaway keypair.
    const { publicKey, privateKey } = crypto.generateKeyPairSync("ed25519");
    const { publicKey: wrongPublicKey } = crypto.generateKeyPairSync("ed25519");

    const payload = buildManifestPayload({
      zipPath: opts.zip,
      version: opts.version,
      minMacOS: opts.minMacOS,
    });
    const signed = signManifestPayload(payload, privateKey);

    // 1. Valid manifest must pass.
    verifySignedManifest(signed, publicKey, {
      zipPath: opts.zip,
      expectedVersion: opts.version,
    });

    // 2. Tampered field must fail.
    let tamperedFailed = false;
    try {
      verifySignedManifest({ ...signed, size: signed.size + 1 }, publicKey);
    } catch {
      tamperedFailed = true;
    }
    if (!tamperedFailed) {
      throw new Error("Practice self-check failed: tampered manifest was unexpectedly accepted.");
    }

    // 3. Wrong public key must fail.
    let wrongKeyFailed = false;
    try {
      verifySignedManifest(signed, wrongPublicKey);
    } catch {
      wrongKeyFailed = true;
    }
    if (!wrongKeyFailed) {
      throw new Error("Practice self-check failed: wrong public key was unexpectedly accepted.");
    }

    // 4. Missing signature must fail.
    let missingSigFailed = false;
    try {
      verifySignedManifest({ ...signed, signature: "" }, publicKey);
    } catch {
      missingSigFailed = true;
    }
    if (!missingSigFailed) {
      throw new Error("Practice self-check failed: missing signature was unexpectedly accepted.");
    }

    if (opts.out) {
      fs.mkdirSync(path.dirname(opts.out), { recursive: true });
      fs.writeFileSync(opts.out, JSON.stringify(signed, null, 2) + "\n", "utf-8");
    }
    console.log(
      `Practice signing succeeded with throwaway Ed25519 key for Mel ${signed.version} (verified valid, tampered, wrong-key, and missing-signature checks).`,
    );
  }
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  try {
    runCli();
  } catch (err) {
    console.error(`ERROR: ${err instanceof Error ? err.message : String(err)}`);
    process.exit(1);
  }
}
