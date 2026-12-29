import * as crypto from "node:crypto";
import * as fs from "node:fs";
import * as path from "node:path";

declare const __MEL_UPDATE_PUBLIC_KEY__: string | undefined;

export const UPDATE_MANIFEST_FILENAME = "mel-update-macos-arm64.json";
export const UPDATE_MANIFEST_SCHEMA_VERSION = 1;

export interface UpdateManifestPayload {
  schemaVersion: 1;
  version: string;
  filename: string;
  size: number;
  sha256: string;
  minMacOS: string;
}

export interface SignedUpdateManifest extends UpdateManifestPayload {
  signature: string;
}

export type ManifestVerifyResult =
  | { ok: true; manifest: SignedUpdateManifest }
  | { ok: false; reason: string };

function readPublicKeyFallback(): string {
  try {
    const keyPath = path.resolve(__dirname, "..", "update-public-key.pem");
    if (fs.existsSync(keyPath)) {
      return fs.readFileSync(keyPath, "utf-8").trim();
    }
  } catch {
    // ignore
  }
  return "";
}

/**
 * Bundled Ed25519 public key embedded into Mel.app at build time (M51 PR 1).
 */
export const MEL_UPDATE_PUBLIC_KEY: string =
  typeof __MEL_UPDATE_PUBLIC_KEY__ === "string" && __MEL_UPDATE_PUBLIC_KEY__.trim()
    ? __MEL_UPDATE_PUBLIC_KEY__.trim()
    : readPublicKeyFallback();

/**
 * Canonical deterministic UTF-8 bytes signed by `scripts/sign-release-manifest.mjs`.
 */
export function canonicalManifestBytes(payload: UpdateManifestPayload): Buffer {
  const canonical = JSON.stringify({
    schemaVersion: payload.schemaVersion,
    version: payload.version,
    filename: payload.filename,
    size: payload.size,
    sha256: payload.sha256.toLowerCase(),
    minMacOS: payload.minMacOS,
  });
  return Buffer.from(canonical, "utf-8");
}

function parsePublicKey(pem: string): crypto.KeyObject | null {
  const trimmed = pem.trim();
  if (!trimmed || !trimmed.includes("-----BEGIN PUBLIC KEY-----")) {
    return null;
  }
  try {
    const keyObj = crypto.createPublicKey(trimmed);
    if (keyObj.asymmetricKeyType !== "ed25519") {
      return null;
    }
    return keyObj;
  } catch {
    return null;
  }
}

/**
 * Sign a manifest payload with an Ed25519 private key PEM (used in tests).
 */
export function signUpdateManifest(
  payload: UpdateManifestPayload,
  privateKeyPem: string | crypto.KeyObject,
): SignedUpdateManifest {
  const keyObj =
    typeof privateKeyPem === "string" ? crypto.createPrivateKey(privateKeyPem) : privateKeyPem;
  const sig = crypto.sign(null, canonicalManifestBytes(payload), keyObj).toString("base64");
  return {
    ...payload,
    signature: sig,
  };
}

/**
 * Strictly parse and verify an Ed25519-signed `mel-update-macos-arm64.json` manifest.
 */
export function verifySignedUpdateManifest(
  raw: unknown,
  publicKeyPem: string = MEL_UPDATE_PUBLIC_KEY,
): ManifestVerifyResult {
  const keyObj = parsePublicKey(publicKeyPem);
  if (!keyObj) {
    return {
      ok: false,
      reason: "Release verification public key is missing or invalid in this build of Mel.",
    };
  }

  let obj: unknown = raw;
  if (typeof raw === "string") {
    try {
      obj = JSON.parse(raw);
    } catch {
      return { ok: false, reason: "Update manifest is not valid JSON." };
    }
  }
  if (!obj || typeof obj !== "object" || Array.isArray(obj)) {
    return { ok: false, reason: "Update manifest is not a JSON object." };
  }
  const rec = obj as Record<string, unknown>;

  if (rec["schemaVersion"] !== UPDATE_MANIFEST_SCHEMA_VERSION) {
    return {
      ok: false,
      reason: `Unsupported update manifest schema (${String(rec["schemaVersion"] ?? "missing")}).`,
    };
  }

  const version = rec["version"];
  if (
    typeof version !== "string" ||
    !/^\d+\.\d+\.\d+(?:-[0-9A-Za-z.-]+)?$/.test(version.trim())
  ) {
    return { ok: false, reason: "Update manifest has an invalid version." };
  }

  const filename = rec["filename"];
  if (
    typeof filename !== "string" ||
    !filename.trim() ||
    filename.includes("/") ||
    filename.includes("\\") ||
    filename.includes("..") ||
    !filename.endsWith(".zip")
  ) {
    return { ok: false, reason: "Update manifest has an invalid app filename." };
  }

  const size = rec["size"];
  if (typeof size !== "number" || !Number.isInteger(size) || size <= 0) {
    return { ok: false, reason: "Update manifest has an invalid file size." };
  }

  const sha256 = rec["sha256"];
  if (typeof sha256 !== "string" || !/^[0-9a-f]{64}$/.test(sha256)) {
    return { ok: false, reason: "Update manifest has an invalid SHA-256 digest." };
  }

  const minMacOS = rec["minMacOS"];
  if (typeof minMacOS !== "string" || !/^\d+(?:\.\d+){0,2}$/.test(minMacOS.trim())) {
    return { ok: false, reason: "Update manifest has an invalid minimum macOS version." };
  }

  const signature = rec["signature"];
  if (typeof signature !== "string" || !signature.trim()) {
    return { ok: false, reason: "Update manifest signature is missing." };
  }
  const sigBytes = Buffer.from(signature.trim(), "base64");
  if (sigBytes.length !== 64) {
    return { ok: false, reason: "Update manifest signature has an invalid length." };
  }

  const payload: UpdateManifestPayload = {
    schemaVersion: 1,
    version: version.trim(),
    filename: filename.trim(),
    size,
    sha256,
    minMacOS: minMacOS.trim(),
  };

  let valid = false;
  try {
    valid = crypto.verify(null, canonicalManifestBytes(payload), keyObj, sigBytes);
  } catch {
    valid = false;
  }
  if (!valid) {
    return { ok: false, reason: "Update manifest Ed25519 signature verification failed." };
  }

  return {
    ok: true,
    manifest: {
      ...payload,
      signature: signature.trim(),
    },
  };
}
