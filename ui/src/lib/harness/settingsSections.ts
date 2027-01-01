export type SettingsSection =
  "general" | "new-chats" | "models" | "permissions" | "advanced" | "developer";

export const SETTINGS_SECTIONS: ReadonlyArray<{
  id: SettingsSection;
  label: string;
}> = [
  { id: "general", label: "General" },
  { id: "new-chats", label: "New chats" },
  { id: "models", label: "Models" },
  { id: "permissions", label: "Permissions" },
  { id: "advanced", label: "Advanced" },
  { id: "developer", label: "Developer" },
];

export const VALID_SETTINGS_SECTIONS = new Set<string>(SETTINGS_SECTIONS.map((s) => s.id));

export function normalizeSettingsSection(raw: unknown): SettingsSection {
  if (typeof raw === "string" && VALID_SETTINGS_SECTIONS.has(raw)) {
    return raw as SettingsSection;
  }
  return "general";
}

export function isMelDesktopApp(): boolean {
  return typeof navigator !== "undefined" && /\bElectron\b/i.test(navigator.userAgent);
}
