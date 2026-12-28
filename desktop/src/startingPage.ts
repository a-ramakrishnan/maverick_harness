import { STARTING_PAGE_DATA_PREFIX } from "./security";

function escapeHtml(text: string): string {
  return text
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

export type StartingPageActionHref =
  | "mel-action://retry"
  | "mel-action://choose-folder"
  | "mel-action://open-anyway";

export interface StartingPageOptions {
  heading?: string;
  subtitle?: string;
  error?: string | null;
  actionLabel?: string | null;
  actionHref?: StartingPageActionHref | null;
  secondaryActionLabel?: string | null;
  secondaryActionHref?: StartingPageActionHref | null;
}

/**
 * Render the inline Light-mode "Starting Mel…" screen (or error/folder-picker view with Retry).
 * Uses zero external assets or scripts so it loads instantaneously with sandbox ON.
 */
export function buildStartingPageHtml(options: StartingPageOptions = {}): string {
  const isError = Boolean(options.error && options.error.trim()) || Boolean(options.actionLabel);
  const heading = escapeHtml(
    options.heading ?? (isError ? "Could not start Mel" : "Starting Mel…"),
  );
  const subtitle = escapeHtml(
    options.subtitle ??
      (isError
        ? "Check that Mel is installed and up to date."
        : "Launching the local Mel engine on 127.0.0.1"),
  );
  const errorBlock =
    options.error && options.error.trim()
      ? `<pre class="err">${escapeHtml(options.error)}</pre>`
      : isError
        ? ""
        : `<div class="spinner" aria-hidden="true"></div>`;
  const actionButtons: string[] = [];
  if (options.actionLabel && options.actionHref) {
    actionButtons.push(
      `<a class="btn" href="${escapeHtml(options.actionHref)}">${escapeHtml(options.actionLabel)}</a>`,
    );
  }
  if (options.secondaryActionLabel && options.secondaryActionHref) {
    actionButtons.push(
      `<a class="btn btn-secondary" href="${escapeHtml(options.secondaryActionHref)}">${escapeHtml(options.secondaryActionLabel)}</a>`,
    );
  }
  const actionBlock =
    actionButtons.length > 0 ? `<div class="actions">${actionButtons.join("")}</div>` : "";

  return `<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline';" />
  <title>Mel</title>
  <style>
    :root { color-scheme: light; }
    * { box-sizing: border-box; }
    html, body {
      margin: 0;
      padding: 0;
      height: 100%;
      background: #fafafa;
      color: #18181b;
      font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", "Segoe UI", sans-serif;
      -webkit-font-smoothing: antialiased;
    }
    .wrap {
      display: flex;
      align-items: center;
      justify-content: center;
      height: 100%;
      padding: 32px;
    }
    .card {
      max-width: 520px;
      width: 100%;
      background: #ffffff;
      border: 1px solid #e4e4e7;
      border-radius: 14px;
      padding: 28px 32px;
      text-align: center;
      box-shadow: 0 4px 20px rgba(0, 0, 0, 0.04);
    }
    .badge {
      display: inline-flex;
      align-items: center;
      justify-content: center;
      width: 44px;
      height: 44px;
      border-radius: 12px;
      background: #18181b;
      color: #ffffff;
      font-weight: 700;
      font-size: 18px;
      letter-spacing: -0.02em;
      margin-bottom: 16px;
    }
    h1 {
      margin: 0 0 8px;
      font-size: 18px;
      font-weight: 600;
    }
    p {
      margin: 0;
      font-size: 13px;
      color: #52525b;
      line-height: 1.5;
    }
    .spinner {
      width: 24px;
      height: 24px;
      margin: 20px auto 0;
      border-radius: 999px;
      border: 2.5px solid #e4e4e7;
      border-top-color: #18181b;
      animation: spin 0.8s linear infinite;
    }
    @keyframes spin { to { transform: rotate(360deg); } }
    .err {
      margin: 16px 0 0;
      padding: 12px 14px;
      background: #fef2f2;
      border: 1px solid #fecaca;
      border-radius: 8px;
      color: #991b1b;
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      font-size: 12px;
      text-align: left;
      white-space: pre-wrap;
      word-break: break-word;
    }
    .actions {
      margin-top: 18px;
      display: flex;
      justify-content: center;
      gap: 10px;
    }
    .btn {
      display: inline-flex;
      align-items: center;
      justify-content: center;
      padding: 8px 18px;
      border-radius: 8px;
      background: #18181b;
      color: #ffffff;
      text-decoration: none;
      font-size: 13px;
      font-weight: 500;
    }
    .btn:hover { background: #27272a; }
    .btn-secondary {
      background: #ffffff;
      color: #18181b;
      border: 1px solid #d4d4d8;
    }
    .btn-secondary:hover { background: #f4f4f5; }
  </style>
</head>
<body>
  <main class="wrap">
    <section class="card" role="status" aria-live="polite">
      <div class="badge">M</div>
      <h1>${heading}</h1>
      <p>${subtitle}</p>
      ${errorBlock}
      ${actionBlock}
    </section>
  </main>
</body>
</html>`;
}

export function buildStartingPageDataUrl(options: StartingPageOptions = {}): string {
  return `${STARTING_PAGE_DATA_PREFIX}${encodeURIComponent(buildStartingPageHtml(options))}`;
}
