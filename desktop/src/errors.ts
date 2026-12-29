import type { HealthCheckResponse, LauncherErrorKind } from "../../shared/mel-launcher";
import type { StartingPageActionHref } from "./startingPage";

export type DesktopErrorKind = LauncherErrorKind | "ollama_not_running" | "no_folder";

export interface FormattedDesktopError {
  kind: DesktopErrorKind | "unknown";
  heading: string;
  subtitle: string;
  detail: string | null;
  actionLabel: string;
  actionHref: StartingPageActionHref;
  secondaryActionLabel?: string | null;
  secondaryActionHref?: StartingPageActionHref | null;
}

/**
 * Detect when Ollama is configured/expected (no other models available or default model is Ollama)
 * but the local Ollama service isn't running.
 */
export function detectOllamaNotRunning(health: HealthCheckResponse | null | undefined): string | null {
  if (!health) return null;
  const unavail = health.unavailable_providers ?? {};
  const ollamaReason = unavail["ollama"];
  if (!ollamaReason) return null;

  const models = Array.isArray(health.models) ? health.models : [];
  const defaultModel = typeof health.default_model === "string" ? health.default_model : "";
  if (models.length === 0 || defaultModel.startsWith("ollama:")) {
    return `Ollama isn't running (${ollamaReason}). Start Ollama and click Retry.`;
  }
  return null;
}

/**
 * Produce concise, actionable error screens with Retry (or Choose folder…) for M46 Phase 5 & F145.
 */
export function formatDesktopError(options: {
  kind?: DesktopErrorKind | null;
  rawMessage?: string | null;
}): FormattedDesktopError {
  const kind = options.kind ?? null;
  const raw = options.rawMessage?.trim() || null;

  if (kind === "no_folder") {
    return {
      kind: "no_folder",
      heading: "Choose a project folder",
      subtitle: raw ?? "Mel needs a project folder to start (not / or your home folder).",
      detail: null,
      actionLabel: "Choose folder…",
      actionHref: "mel-action://choose-folder",
    };
  }

  if (kind === "missing_mel") {
    return {
      kind: "missing_mel",
      heading: "Mel isn't installed",
      subtitle:
        "Could not find the `mel` command on your Mac. Install Mel (`uv tool install --compile-bytecode git+https://github.com/a-ramakrishnan/maverick_harness`) or set a custom path in desktop settings, then click Retry.",
      detail: raw,
      actionLabel: "Retry",
      actionHref: "mel-action://retry",
    };
  }

  if (kind === "outdated_mel" || kind === "incompatible_api") {
    return {
      kind,
      heading: "Update Mel",
      subtitle: "Your installed `mel` is too old for the desktop app. Update Mel and click Retry.",
      detail: raw,
      actionLabel: "Retry",
      actionHref: "mel-action://retry",
    };
  }

  if (kind === "newer_db_schema") {
    return {
      kind: "newer_db_schema",
      heading: "Update Mel",
      subtitle:
        "Your saved chats were created by a newer version of Mel. Update Mel to open them, then click Retry.",
      detail: raw,
      actionLabel: "Retry",
      actionHref: "mel-action://retry",
    };
  }

  if (kind === "db_locked") {
    return {
      kind: "db_locked",
      heading: "Another Mel server is already open",
      subtitle:
        "Another `mel --serve` process is already using your chat database. Stop it and click Retry.",
      detail: raw,
      actionLabel: "Retry",
      actionHref: "mel-action://retry",
    };
  }

  if (kind === "ollama_not_running") {
    return {
      kind: "ollama_not_running",
      heading: "Ollama isn't running",
      subtitle:
        "Start Ollama on your Mac and click Retry, or open Mel anyway to add API keys or view saved chats.",
      detail: raw,
      actionLabel: "Retry",
      actionHref: "mel-action://retry",
      secondaryActionLabel: "Open Mel anyway",
      secondaryActionHref: "mel-action://open-anyway",
    };
  }

  return {
    kind: kind ?? "unknown",
    heading: "Could not start Mel",
    subtitle: "Check that Mel is installed and try again.",
    detail: raw,
    actionLabel: "Retry",
    actionHref: "mel-action://retry",
  };
}
