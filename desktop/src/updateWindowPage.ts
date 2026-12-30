import { STARTING_PAGE_DATA_PREFIX } from "./security";
import type { UpdateCheckResult } from "./updateChecker";
import type { UpdateDownloadProgress } from "./updateInstaller";

function escapeHtml(text: string): string {
  return text
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

export type UpdateWindowState =
  | { status: "checking"; currentVersion: string }
  | UpdateCheckResult
  | {
      status: "downloading";
      currentVersion: string;
      targetVersion: string;
      progress: UpdateDownloadProgress;
    }
  | {
      status: "preparing_replace";
      currentVersion: string;
      targetVersion: string;
      detail: string;
      cancellable?: boolean;
    }
  | {
      status: "blocked";
      currentVersion: string;
      targetVersion: string;
      heading: string;
      message: string;
      steps: string[];
      releaseUrl: string;
    }
  | {
      status: "download_error";
      currentVersion: string;
      targetVersion: string;
      heading: string;
      message: string;
      detail?: string | null;
      releaseUrl: string;
    };

/**
 * Render the standalone "Mel Updates" dialog page as a self-contained inline data URL.
 * Zero external requests, zero scripts, and all release notes / errors are strictly HTML-escaped.
 */
export function buildUpdateWindowDataUrl(state: UpdateWindowState): string {
  let heading = "Checking for updates…";
  let subtitle = `Current version: Mel v${state.currentVersion}`;
  let bodyHtml = "";
  let showSpinner = false;
  let primaryButton: { label: string; href: string } | null = null;
  let secondaryButton: { label: string; href: string } | null = {
    label: "Close",
    href: "mel-action://close-update-window",
  };
  let tertiaryButton: { label: string; href: string } | null = null;

  if (state.status === "checking") {
    showSpinner = true;
    heading = "Checking for updates…";
    subtitle = `Mel v${state.currentVersion} is checking GitHub Releases.`;
  } else if (state.status === "up_to_date") {
    heading = "You're on the latest version";
    subtitle = state.olderRefused
      ? `Mel v${state.currentVersion} is newer than the latest release (v${state.latestVersion}). Mel never offers older versions.`
      : `Mel v${state.currentVersion} is up to date.`;
    primaryButton = {
      label: "Close",
      href: "mel-action://close-update-window",
    };
    secondaryButton = {
      label: "Check Again",
      href: "mel-action://check-updates-again",
    };
  } else if (state.status === "macos_too_old") {
    // F214: state which macOS version is required and show NO Update button.
    heading = `Mel v${state.latestVersion} requires macOS ${state.requiredMacOS} or newer`;
    subtitle = `This Mac is running macOS ${state.currentMacOS}. Update macOS before updating Mel.`;
    if (state.whatsNew.trim()) {
      bodyHtml = `
        <div class="notes-section">
          <div class="notes-label">What's new in v${escapeHtml(state.latestVersion)}</div>
          <pre class="notes">${escapeHtml(state.whatsNew.trim())}</pre>
        </div>
      `;
    }
    primaryButton = {
      label: "Close",
      href: "mel-action://close-update-window",
    };
    secondaryButton = {
      label: "Check Again",
      href: "mel-action://check-updates-again",
    };
  } else if (state.status === "update_available") {
    heading = `Mel v${state.latestVersion} is available`;
    subtitle = `You have Mel v${state.currentVersion}. Signature verified (Ed25519) · requires macOS ${state.manifest.minMacOS}+.`;
    const notesText = state.whatsNew.trim() || "No release notes provided.";
    bodyHtml = `
      <div class="notes-section">
        <div class="notes-label">What's new</div>
        <pre class="notes">${escapeHtml(notesText)}</pre>
      </div>
    `;
    primaryButton = {
      label: `Update Mel to v${state.latestVersion}`,
      href: "mel-action://start-update",
    };
    secondaryButton = {
      label: "Close",
      href: "mel-action://close-update-window",
    };
  } else if (state.status === "downloading") {
    showSpinner = true;
    heading = state.progress.headline;
    subtitle = state.progress.detail;
    const pct = state.progress.percent;
    bodyHtml =
      pct !== null
        ? `
          <div class="progress-wrap" role="progressbar" aria-valuenow="${pct}" aria-valuemin="0" aria-valuemax="100">
            <div class="progress-bar" style="width:${Math.max(0, Math.min(100, pct))}%"></div>
          </div>
          <p class="hint">Mel will verify the download before replacing anything.</p>
        `
        : `<p class="hint">Mel will verify the download before replacing anything.</p>`;
    primaryButton = null;
    secondaryButton = {
      label: "Cancel",
      href: "mel-action://cancel-update",
    };
  } else if (state.status === "preparing_replace") {
    showSpinner = true;
    heading = `Installing Mel v${state.targetVersion}…`;
    subtitle = state.detail;
    bodyHtml = `<p class="hint">Mel will close briefly, replace the app, update its engine, and reopen your last chat.</p>`;
    primaryButton = null;
    secondaryButton =
      state.cancellable === false
        ? null
        : {
            label: "Cancel",
            href: "mel-action://cancel-update",
          };
  } else if (state.status === "blocked") {
    heading = state.heading;
    subtitle = state.message;
    const stepItems = state.steps
      .filter((s) => s.trim().length > 0)
      .map((s) => `<li>${escapeHtml(s)}</li>`)
      .join("");
    bodyHtml = stepItems ? `<ol class="steps">${stepItems}</ol>` : "";
    primaryButton = {
      label: "Try Again",
      href: "mel-action://start-update",
    };
    secondaryButton = {
      label: "Download manually",
      href: "mel-action://open-release-page",
    };
    tertiaryButton = {
      label: "Close",
      href: "mel-action://close-update-window",
    };
  } else if (state.status === "download_error") {
    heading = state.heading;
    subtitle = state.message;
    bodyHtml =
      state.detail && state.detail.trim()
        ? `<pre class="err">${escapeHtml(state.detail.trim())}</pre>`
        : "";
    primaryButton = {
      label: "Try Again",
      href: "mel-action://start-update",
    };
    secondaryButton = {
      label: "Download manually",
      href: "mel-action://open-release-page",
    };
    tertiaryButton = {
      label: "Close",
      href: "mel-action://close-update-window",
    };
  } else if (state.status === "no_internet") {
    heading = "Could not reach GitHub";
    subtitle = state.message;
    primaryButton = {
      label: "Try Again",
      href: "mel-action://check-updates-again",
    };
  } else if (state.status === "github_busy") {
    heading = "GitHub is busy";
    subtitle = state.message;
    primaryButton = {
      label: "Try Again",
      href: "mel-action://check-updates-again",
    };
  } else if (state.status === "bad_signature") {
    heading = "Update refused — bad signature";
    subtitle =
      "The latest release's signature is missing or could not be verified, so Mel will not offer it.";
    bodyHtml = `<pre class="err">${escapeHtml(state.detail)}</pre>`;
    primaryButton = {
      label: "Try Again",
      href: "mel-action://check-updates-again",
    };
  }

  const actionsHtml = [
    primaryButton
      ? `<a class="btn" href="${escapeHtml(primaryButton.href)}">${escapeHtml(primaryButton.label)}</a>`
      : "",
    secondaryButton
      ? `<a class="btn btn-secondary" href="${escapeHtml(secondaryButton.href)}">${escapeHtml(secondaryButton.label)}</a>`
      : "",
    tertiaryButton
      ? `<a class="btn btn-secondary" href="${escapeHtml(tertiaryButton.href)}">${escapeHtml(tertiaryButton.label)}</a>`
      : "",
  ]
    .filter(Boolean)
    .join("");

  const html = `<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width,initial-scale=1" />
  <meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline';" />
  <title>Mel Updates</title>
  <style>
    :root { color-scheme: light dark; }
    * { box-sizing: border-box; }
    html, body {
      margin: 0;
      padding: 0;
      width: 100%;
      height: 100%;
      font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", system-ui, sans-serif;
      background: #fafafa;
      color: #18181b;
      display: flex;
      align-items: stretch;
      justify-content: center;
    }
    @media (prefers-color-scheme: dark) {
      html, body { background: #18181b; color: #f4f4f5; }
      .sub, .hint { color: #a1a1aa; }
      .notes, .steps { background: rgba(255,255,255,0.05); border-color: rgba(255,255,255,0.12); color: #e4e4e7; }
      .notes-label { color: #a1a1aa; }
      .progress-wrap { background: rgba(255,255,255,0.12); }
      .progress-bar { background: #f4f4f5; }
      .err { background: rgba(239,68,68,0.14); border-color: rgba(239,68,68,0.35); color: #fecaca; }
      .spinner { border-color: rgba(255,255,255,0.16); border-top-color: #f4f4f5; }
      .btn { background: #f4f4f5; color: #18181b; }
      .btn:hover { background: #e4e4e7; }
      .btn-secondary { background: transparent; color: #f4f4f5; border-color: rgba(255,255,255,0.22); }
      .btn-secondary:hover { background: rgba(255,255,255,0.08); }
    }
    .card {
      width: 100%;
      height: 100%;
      padding: 24px 24px 20px;
      display: flex;
      flex-direction: column;
      gap: 12px;
    }
    .header {
      display: flex;
      align-items: flex-start;
      gap: 12px;
    }
    .spinner {
      margin-top: 2px;
      width: 18px;
      height: 18px;
      flex-shrink: 0;
      border-radius: 50%;
      border: 2px solid rgba(24,24,27,0.15);
      border-top-color: #18181b;
      animation: spin 0.85s linear infinite;
    }
    @keyframes spin { to { transform: rotate(360deg); } }
    h1 {
      margin: 0 0 4px;
      font-size: 16px;
      font-weight: 600;
      letter-spacing: -0.01em;
    }
    .sub {
      margin: 0;
      font-size: 12.5px;
      color: #52525b;
      line-height: 1.45;
    }
    .hint {
      margin: 4px 0 0;
      font-size: 12px;
      color: #71717a;
      line-height: 1.45;
    }
    .progress-wrap {
      width: 100%;
      height: 8px;
      border-radius: 999px;
      background: rgba(24,24,27,0.1);
      overflow: hidden;
      margin-top: 6px;
    }
    .progress-bar {
      height: 100%;
      border-radius: 999px;
      background: #18181b;
      transition: width 150ms ease-out;
    }
    .steps {
      margin: 4px 0 0;
      padding: 12px 14px 12px 28px;
      border-radius: 8px;
      border: 1px solid rgba(24,24,27,0.12);
      background: #ffffff;
      font-size: 12px;
      line-height: 1.55;
      color: #27272a;
    }
    .steps li + li {
      margin-top: 4px;
    }
    .notes-section {
      flex: 1;
      min-height: 0;
      display: flex;
      flex-direction: column;
      gap: 6px;
    }
    .notes-label {
      font-size: 11px;
      font-weight: 600;
      letter-spacing: 0.03em;
      text-transform: uppercase;
      color: #71717a;
    }
    .notes {
      flex: 1;
      margin: 0;
      padding: 10px 12px;
      border-radius: 8px;
      border: 1px solid rgba(24,24,27,0.12);
      background: #ffffff;
      font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", system-ui, sans-serif;
      font-size: 12px;
      line-height: 1.5;
      white-space: pre-wrap;
      word-break: break-word;
      overflow-y: auto;
    }
    .err {
      margin: 0;
      padding: 10px 12px;
      border-radius: 8px;
      border: 1px solid rgba(220,38,38,0.28);
      background: rgba(220,38,38,0.06);
      color: #991b1b;
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      font-size: 11.5px;
      line-height: 1.45;
      white-space: pre-wrap;
      word-break: break-word;
      max-height: 140px;
      overflow-y: auto;
    }
    .actions {
      margin-top: auto;
      display: flex;
      justify-content: flex-end;
      flex-wrap: wrap;
      gap: 8px;
      padding-top: 6px;
    }
    .btn {
      display: inline-flex;
      align-items: center;
      justify-content: center;
      padding: 7px 14px;
      border-radius: 7px;
      background: #18181b;
      color: #fafafa;
      font-size: 12.5px;
      font-weight: 500;
      text-decoration: none;
      border: 1px solid transparent;
    }
    .btn:hover { background: #27272a; }
    .btn-secondary {
      background: transparent;
      color: #18181b;
      border-color: rgba(24,24,27,0.2);
    }
    .btn-secondary:hover { background: rgba(24,24,27,0.06); }
  </style>
</head>
<body>
  <main class="card">
    <div class="header">
      ${showSpinner ? '<div class="spinner" aria-hidden="true"></div>' : ""}
      <div>
        <h1>${escapeHtml(heading)}</h1>
        <p class="sub">${escapeHtml(subtitle)}</p>
      </div>
    </div>
    ${bodyHtml}
    <div class="actions">${actionsHtml}</div>
  </main>
</body>
</html>`;

  return `${STARTING_PAGE_DATA_PREFIX}${encodeURIComponent(html)}`;
}
