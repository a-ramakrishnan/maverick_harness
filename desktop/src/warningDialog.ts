import { STARTING_PAGE_DATA_PREFIX } from "./security";

export interface WarningParentWindowLike {
  isDestroyed(): boolean;
  isLoading(): boolean;
  getURL(): string;
  onDidFinishLoad(cb: () => void): () => void;
  onClosed(cb: () => void): () => void;
}

export interface WarningDialogOptions {
  type: "warning";
  title: string;
  message: string;
  detail: string;
  buttons: string[];
  defaultId: number;
}

/**
 * Returns true if the URL is empty or our transient "Starting Mel…" / "Restarting Mel…"
 * spinner screen, where a startup warning sheet should wait until the real page loads (F227).
 */
export function isTransientStartingSpinnerUrl(url: string): boolean {
  if (!url) return true;
  if (!url.startsWith(STARTING_PAGE_DATA_PREFIX)) return false;
  try {
    const decoded = decodeURIComponent(url.slice(STARTING_PAGE_DATA_PREFIX.length));
    return decoded.includes('class="spinner"');
  } catch {
    return false;
  }
}

function sleepMs(ms: number): Promise<void> {
  return new Promise((resolve) => {
    const t = setTimeout(resolve, ms);
    t.unref?.();
  });
}

/**
 * Wait until the main BrowserWindow exists and has finished loading a non-spinner page,
 * then present the warning dialog attached to that parent window so it never blocks app
 * startup as an unattached app-modal dialog (F227).
 */
export async function presentWarningDialogAttachedToMainWindow<
  TWin extends WarningParentWindowLike,
>(options: {
  title: string;
  detail: string;
  ensureAppReady: () => Promise<void>;
  getMainWindow: () => TWin | null;
  showAttached: (win: TWin, opts: WarningDialogOptions) => Promise<void>;
  showUnattached: (opts: WarningDialogOptions) => Promise<void>;
  waitForWindowMs?: number;
  waitForLoadMs?: number;
  pollIntervalMs?: number;
}): Promise<void> {
  await options.ensureAppReady();

  const dialogOpts: WarningDialogOptions = {
    type: "warning",
    title: options.title,
    message: options.title,
    detail: options.detail,
    buttons: ["OK"],
    defaultId: 0,
  };

  const waitForWindowMs = options.waitForWindowMs ?? 500;
  const waitForLoadMs = options.waitForLoadMs ?? 10_000;
  const pollIntervalMs = options.pollIntervalMs ?? 20;

  let win = options.getMainWindow();
  if (!win || win.isDestroyed()) {
    const deadline = Date.now() + waitForWindowMs;
    while ((!win || win.isDestroyed()) && Date.now() < deadline) {
      await sleepMs(pollIntervalMs);
      win = options.getMainWindow();
    }
  }

  if (!win || win.isDestroyed()) {
    await options.showUnattached(dialogOpts);
    return;
  }

  const isLoaded = (w: TWin) =>
    !w.isDestroyed() && !w.isLoading() && !isTransientStartingSpinnerUrl(w.getURL());

  if (!isLoaded(win)) {
    const targetWin = win;
    await new Promise<void>((resolve) => {
      let settled = false;
      let timer: ReturnType<typeof setTimeout> | null = null;
      let offLoad: (() => void) | null = null;
      let offClosed: (() => void) | null = null;

      const done = () => {
        if (settled) return;
        settled = true;
        if (timer) {
          clearTimeout(timer);
          timer = null;
        }
        offLoad?.();
        offClosed?.();
        resolve();
      };

      offLoad = targetWin.onDidFinishLoad(() => {
        if (isLoaded(targetWin)) {
          done();
        }
      });
      offClosed = targetWin.onClosed(() => {
        done();
      });
      timer = setTimeout(done, waitForLoadMs);
      timer.unref?.();

      // Re-check after registering listeners in case load completed synchronously.
      if (isLoaded(targetWin)) {
        done();
      }
    });
  }

  const finalWin = options.getMainWindow();
  if (finalWin && !finalWin.isDestroyed()) {
    await options.showAttached(finalWin, dialogOpts);
  } else {
    await options.showUnattached(dialogOpts);
  }
}
