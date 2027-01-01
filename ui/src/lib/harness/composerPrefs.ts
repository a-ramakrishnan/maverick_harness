export type SendKeyMode = "enter" | "cmd_enter";

const SEND_KEY_STORAGE_KEY = "mel.sendKeyMode";
const listeners = new Set<(mode: SendKeyMode) => void>();

export function readSendKeyMode(): SendKeyMode {
  if (typeof window === "undefined") return "enter";
  try {
    const raw = window.localStorage.getItem(SEND_KEY_STORAGE_KEY);
    return raw === "cmd_enter" ? "cmd_enter" : "enter";
  } catch {
    return "enter";
  }
}

export function writeSendKeyMode(mode: SendKeyMode): void {
  if (typeof window !== "undefined") {
    try {
      window.localStorage.setItem(SEND_KEY_STORAGE_KEY, mode);
    } catch {
      // Ignore storage errors (private browsing / restricted storage).
    }
  }
  for (const listener of listeners) {
    listener(mode);
  }
}

export function subscribeSendKeyMode(listener: (mode: SendKeyMode) => void): () => void {
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
}
