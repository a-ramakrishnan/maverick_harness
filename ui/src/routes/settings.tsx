import { createFileRoute, Link, useNavigate } from "@tanstack/react-router";
import {
  Activity,
  BarChart3,
  Check,
  Copy,
  FlaskConical,
  KeyRound,
  Network,
  RefreshCw,
  ShieldAlert,
  Trash2,
} from "lucide-react";
import { useCallback, useEffect, useMemo, useState } from "react";
import { toast } from "sonner";

import {
  BASE_URL,
  getApiToken,
  listAllowedCommands,
  removeAllowedCommand,
  setApiToken,
  USE_MOCK_DATA,
  type AllowedCommandEntry,
  type AppearanceMode,
  type SafeDefaultPermissionMode,
  type Sandbox,
  type SendKeySetting,
  type TextSizeMode,
} from "@/api/client";
import { Tag } from "@/components/common/Tag";
import { Button } from "@/components/ui/button";
import { Switch } from "@/components/ui/switch";
import {
  isMelDesktopApp,
  normalizeSettingsSection,
  SETTINGS_SECTIONS,
  VALID_SETTINGS_SECTIONS,
  type SettingsSection,
} from "@/lib/harness/settingsSections";
import { cn } from "@/lib/utils";
import { useHarnessState, useHarnessStore } from "@/store/harness-store";

export { isMelDesktopApp, normalizeSettingsSection, SETTINGS_SECTIONS, type SettingsSection };

function readInitialDesktopNotifications(): boolean {
  if (typeof window === "undefined") return true;
  const val = (window as unknown as { __melDesktopNotificationsEnabled?: unknown })
    .__melDesktopNotificationsEnabled;
  return typeof val === "boolean" ? val : true;
}

function triggerDesktopAction(url: string): void {
  const a = document.createElement("a");
  a.href = url;
  a.style.display = "none";
  document.body.appendChild(a);
  a.click();
  a.remove();
}

function enginePortLabel(): string {
  if (BASE_URL) {
    try {
      const parsed = new URL(BASE_URL);
      if (parsed.port) return `:${parsed.port}`;
    } catch {
      // ignore invalid URL
    }
  }
  if (typeof window !== "undefined" && window.location.port) {
    return `:${window.location.port}`;
  }
  return ":8420";
}

function formatLimitUsd(val: number | null | undefined): string {
  if (val === null || val === undefined) return "No limit";
  return `$${val.toFixed(2)}`;
}

function formatLimitTokens(val: number | null | undefined): string {
  if (val === null || val === undefined) return "No limit";
  return `${val.toLocaleString()} tokens`;
}

export const Route = createFileRoute("/settings")({
  validateSearch: (search: Record<string, unknown>): { section?: SettingsSection } => {
    const raw = search["section"];
    return typeof raw === "string" && VALID_SETTINGS_SECTIONS.has(raw)
      ? { section: raw as SettingsSection }
      : {};
  },
  head: () => ({
    meta: [{ title: "Settings · Mel Harness" }],
  }),
  component: SettingsRoute,
});

function SectionCard({
  title,
  description,
  children,
}: {
  title: string;
  description?: string;
  children: React.ReactNode;
}) {
  return (
    <section className="min-w-0 overflow-x-hidden rounded-xl border border-border/80 bg-card p-4 shadow-xs sm:p-5">
      <div className="mb-3 space-y-0.5">
        <h2 className="text-sm font-semibold text-foreground">{title}</h2>
        {description && <p className="text-xs break-words text-muted-foreground">{description}</p>}
      </div>
      <div className="min-w-0 space-y-4">{children}</div>
    </section>
  );
}

function SegmentedRow<T extends string>({
  label,
  hint,
  ariaLabel,
  value,
  options,
  onChange,
  disabled = false,
}: {
  label: string;
  hint?: string;
  ariaLabel: string;
  value: T;
  options: ReadonlyArray<{ value: T; label: string }>;
  onChange: (next: T) => void;
  disabled?: boolean;
}) {
  return (
    <div className="flex flex-col gap-2 sm:flex-row sm:items-center sm:justify-between sm:gap-4">
      <div className="min-w-0">
        <div className="text-xs font-medium text-foreground">{label}</div>
        {hint && <p className="mt-0.5 text-xs text-muted-foreground">{hint}</p>}
      </div>
      <div
        role="group"
        aria-label={ariaLabel}
        className="inline-flex shrink-0 flex-wrap rounded-lg bg-muted p-0.5"
      >
        {options.map((opt) => (
          <Button
            key={opt.value}
            type="button"
            variant="ghost"
            size="sm"
            disabled={disabled}
            aria-pressed={value === opt.value}
            onClick={() => onChange(opt.value)}
            className={cn(
              "h-7 rounded-md px-2.5 text-xs font-medium",
              value === opt.value
                ? "bg-card text-foreground shadow-xs hover:bg-card"
                : "text-muted-foreground hover:bg-transparent hover:text-foreground",
            )}
          >
            {opt.label}
          </Button>
        ))}
      </div>
    </div>
  );
}

export function SettingsPageContent({ section }: { section: SettingsSection }) {
  const store = useHarnessStore();
  const state = useHarnessState();
  const navigate = useNavigate();
  const inDesktopApp = isMelDesktopApp();

  const userSettings = state.userSettings ?? {
    appearance: "system" as AppearanceMode,
    text_size: "default" as TextSizeMode,
    send_key: "enter" as SendKeySetting,
    default_model: "",
    default_permission_mode: "supervised" as SafeDefaultPermissionMode,
    default_use_worktree: false,
    default_sandbox: "local" as Sandbox,
    trace_summaries: false,
  };
  const snap = state.settingsSnapshot;

  useEffect(() => {
    // F266: probe local Ollama/LM Studio models only when opening Models or New chats;
    // other sections read saved settings immediately without blocking on local servers.
    const needsLocalProbe = section === "models" || section === "new-chats";
    void store.refreshSettings({ probeLocal: needsLocalProbe });
  }, [store, section]);

  // Mac app notifications state (read-only from main process, toggled via mel-action://set-notifications).
  const [notificationsEnabled, setNotificationsEnabled] = useState<boolean>(() =>
    readInitialDesktopNotifications(),
  );
  useEffect(() => {
    if (!inDesktopApp) return;
    const onSync = (event: Event) => {
      const detail = (event as CustomEvent<{ enabled?: unknown }>).detail;
      if (typeof detail?.enabled === "boolean") {
        setNotificationsEnabled(detail.enabled);
      }
    };
    window.addEventListener("mel:desktop-notifications", onSync);
    return () => window.removeEventListener("mel:desktop-notifications", onSync);
  }, [inDesktopApp]);

  // Models section state (keys require explicit Save; never pre-filled with real key!).
  const [openaiKey, setOpenaiKey] = useState("");
  const [anthropicKey, setAnthropicKey] = useState("");
  const [openrouterKey, setOpenrouterKey] = useState("");
  const [ollamaUrl, setOllamaUrl] = useState(
    snap?.providers.ollama.base_url ?? "http://localhost:11434/v1",
  );
  const [lmstudioUrl, setLmstudioUrl] = useState(
    snap?.providers.lmstudio.base_url ?? "http://localhost:1234/v1",
  );
  const [sessionOnly, setSessionOnly] = useState(false);
  const [savingKeys, setSavingKeys] = useState(false);
  const [savingRole, setSavingRole] = useState<string | null>(null);
  // F270: ask before replacing a role/fallback list that holds multiple models.
  const [pendingListChange, setPendingListChange] = useState<{
    role: string;
    currentList: string[];
    nextValue: string;
  } | null>(null);

  useEffect(() => {
    if (snap?.providers.ollama.base_url) {
      setOllamaUrl(snap.providers.ollama.base_url);
    }
    if (snap?.providers.lmstudio.base_url) {
      setLmstudioUrl(snap.providers.lmstudio.base_url);
    }
  }, [snap?.providers.ollama.base_url, snap?.providers.lmstudio.base_url]);

  // Permissions section: allowed commands across all projects.
  const [allowedCommands, setAllowedCommands] = useState<AllowedCommandEntry[]>([]);
  const [allowedCommandsWarning, setAllowedCommandsWarning] = useState<string | null>(null);
  const [loadingCommands, setLoadingCommands] = useState(false);

  const reloadAllowedCommands = useCallback(async () => {
    setLoadingCommands(true);
    try {
      const res = await listAllowedCommands({ allProjects: true });
      setAllowedCommands(res.entries ?? []);
      setAllowedCommandsWarning(res.warning ?? null);
    } catch {
      setAllowedCommands([]);
    } finally {
      setLoadingCommands(false);
    }
  }, []);

  useEffect(() => {
    if (section === "permissions") {
      void reloadAllowedCommands();
    }
  }, [section, reloadAllowedCommands]);

  const commandsByProject = useMemo(() => {
    const groups = new Map<string, AllowedCommandEntry[]>();
    for (const entry of allowedCommands) {
      const key = entry.project_root || "Workspace";
      const list = groups.get(key) ?? [];
      list.push(entry);
      groups.set(key, list);
    }
    return Array.from(groups.entries());
  }, [allowedCommands]);

  // Advanced section: API bearer token input (starts empty so existing token is never echoed back).
  const [tokenInput, setTokenInput] = useState<string>("");
  const [hasToken, setHasToken] = useState<boolean>(() => Boolean(getApiToken()));
  const [copiedPath, setCopiedPath] = useState<string | null>(null);

  const copyPath = async (pathText: string) => {
    try {
      await navigator.clipboard.writeText(pathText);
      setCopiedPath(pathText);
      setTimeout(() => setCopiedPath((cur) => (cur === pathText ? null : cur)), 1500);
    } catch {
      toast.error("Could not copy to clipboard.");
    }
  };

  const handleSaveKeys = async (e: React.FormEvent) => {
    e.preventDefault();
    setSavingKeys(true);
    try {
      const payload: Record<string, unknown> = {
        save_to_env: !sessionOnly,
      };
      if (openaiKey.trim() && !snap?.providers.openai.env_override) {
        payload["openai_api_key"] = openaiKey.trim();
      }
      if (anthropicKey.trim() && !snap?.providers.anthropic.env_override) {
        payload["anthropic_api_key"] = anthropicKey.trim();
      }
      if (openrouterKey.trim() && !snap?.providers.openrouter.env_override) {
        payload["openrouter_api_key"] = openrouterKey.trim();
      }
      if (
        ollamaUrl.trim() &&
        !snap?.providers.ollama.env_override &&
        ollamaUrl.trim() !== (snap?.providers.ollama.base_url ?? "")
      ) {
        payload["ollama_base_url"] = ollamaUrl.trim();
      }
      if (
        lmstudioUrl.trim() &&
        !snap?.providers.lmstudio.env_override &&
        lmstudioUrl.trim() !== (snap?.providers.lmstudio.base_url ?? "")
      ) {
        payload["lmstudio_base_url"] = lmstudioUrl.trim();
      }
      const res = await store.saveSettingsKeys(payload);
      if (res) {
        setOpenaiKey("");
        setAnthropicKey("");
        setOpenrouterKey("");
        toast.success(
          sessionOnly ? "Saved for this session (until Mel closes)." : "Saved to ~/.maverick/.env.",
        );
      }
    } finally {
      setSavingKeys(false);
    }
  };

  const commitRoleChange = async (role: string, nextPayload: string | string[] | null) => {
    setSavingRole(role);
    try {
      const res = await store.updateRoleModels({ [role]: nextPayload });
      if (res) {
        setPendingListChange(null);
        toast.success(`Updated ${role} model.`);
      }
    } finally {
      setSavingRole(null);
    }
  };

  const handleRoleChange = (role: string, value: string, currentList: string[]) => {
    if (currentList.length > 1) {
      setPendingListChange({ role, currentList, nextValue: value });
      return;
    }
    void commitRoleChange(role, value || null);
  };

  const handleRemoveCommand = async (entryId: string) => {
    try {
      await removeAllowedCommand(entryId);
      setAllowedCommands((prev) => prev.filter((item) => item.id !== entryId));
      toast.success("Removed allowed command.");
    } catch {
      toast.error("Could not remove allowed command.");
    }
  };

  const availableModels = useMemo(() => {
    const list = snap?.models?.length ? snap.models : state.models;
    const set = new Set(list);
    if (userSettings.default_model) set.add(userSettings.default_model);
    return Array.from(set);
  }, [snap?.models, state.models, userSettings.default_model]);

  const title = SETTINGS_SECTIONS.find((s) => s.id === section)?.label ?? "Settings";

  return (
    <div className="mx-auto w-full max-w-3xl px-4 py-6 sm:px-6">
      {/* Compact mobile section switcher when sidebar is collapsed on narrow screens */}
      <div className="mb-4 flex flex-wrap gap-1.5 sm:hidden" aria-label="Settings sections">
        {SETTINGS_SECTIONS.map((s) => (
          <Button
            key={s.id}
            type="button"
            variant={s.id === section ? "secondary" : "ghost"}
            size="sm"
            className="h-7 px-2.5 text-xs"
            onClick={() => void navigate({ to: "/settings", search: { section: s.id } })}
          >
            {s.label}
          </Button>
        ))}
      </div>

      <header className="mb-5">
        <h1 className="text-lg font-semibold tracking-tight text-foreground">{title}</h1>
        {snap?.warnings && snap.warnings.length > 0 && (
          <div
            role="status"
            className="mt-3 rounded-lg border border-warning/40 bg-warning/10 px-3 py-2 text-xs text-foreground"
          >
            {snap.warnings.map((w, idx) => (
              <p key={idx}>{w}</p>
            ))}
          </div>
        )}
      </header>

      <div className="space-y-4">
        {section === "general" && (
          <>
            <SectionCard
              title="Display & input"
              description="Saved in ~/.maverick/settings.json and shared between the browser and Mel.app."
            >
              <SegmentedRow<AppearanceMode>
                label="Appearance"
                ariaLabel="Appearance"
                value={userSettings.appearance}
                options={[
                  { value: "system", label: "System" },
                  { value: "light", label: "Light" },
                  { value: "dark", label: "Dark" },
                ]}
                onChange={(appearance) => void store.updateUserSettings({ appearance })}
              />
              <SegmentedRow<TextSizeMode>
                label="Text size"
                ariaLabel="Text size"
                value={userSettings.text_size}
                options={[
                  { value: "small", label: "Small" },
                  { value: "default", label: "Default" },
                  { value: "large", label: "Large" },
                ]}
                onChange={(text_size) => void store.updateUserSettings({ text_size })}
              />
              <SegmentedRow<SendKeySetting>
                label="Enter key"
                hint={
                  userSettings.send_key === "enter"
                    ? "Enter sends · Shift+Enter adds a new line."
                    : "Cmd+Enter sends · Enter adds a new line."
                }
                ariaLabel="Enter key"
                value={userSettings.send_key}
                options={[
                  { value: "enter", label: "Enter sends" },
                  { value: "cmd_enter", label: "Cmd+Enter sends" },
                ]}
                onChange={(send_key) => void store.updateUserSettings({ send_key })}
              />
              <div className="flex flex-col gap-1 sm:flex-row sm:items-center sm:justify-between">
                <div>
                  <div className="text-xs font-medium text-foreground">Steps placement</div>
                  <p className="mt-0.5 text-xs text-muted-foreground">
                    Steps currently appear in the chat. Placing steps at the side is coming soon.
                  </p>
                </div>
                <Tag className="w-fit shrink-0">Steps in the chat</Tag>
              </div>
            </SectionCard>

            {inDesktopApp && (
              <SectionCard
                title="Mac app"
                description="Desktop settings available only inside Mel.app."
              >
                <div className="flex items-center justify-between gap-4">
                  <div>
                    <div className="text-xs font-medium text-foreground">Notifications</div>
                    <p className="mt-0.5 text-xs text-muted-foreground">
                      Notify when a chat needs approval, asks a question, finishes, or fails while
                      Mel isn&apos;t in front.
                    </p>
                  </div>
                  <Switch
                    checked={notificationsEnabled}
                    aria-label="Enable notifications"
                    onCheckedChange={(checked) => {
                      setNotificationsEnabled(checked);
                      triggerDesktopAction(
                        `mel-action://set-notifications?enabled=${checked ? "1" : "0"}`,
                      );
                    }}
                  />
                </div>
                <div className="flex items-center justify-between gap-4 border-t border-border/60 pt-3">
                  <div>
                    <div className="text-xs font-medium text-foreground">Updates</div>
                    <p className="mt-0.5 text-xs text-muted-foreground">
                      Check GitHub Releases only when you click.
                    </p>
                  </div>
                  <Button asChild variant="outline" size="sm" className="h-8 gap-2 text-xs">
                    <a href="mel-action://check-for-updates">
                      <RefreshCw className="size-3.5 text-muted-foreground" />
                      Check for updates
                    </a>
                  </Button>
                </div>
              </SectionCard>
            )}
          </>
        )}

        {section === "new-chats" && (
          <SectionCard
            title="Defaults for new chats"
            description="Applies to new chats started in the browser or Mel.app. Existing chats keep their own settings."
          >
            <div className="flex flex-col gap-2 sm:flex-row sm:items-center sm:justify-between sm:gap-4">
              <div>
                <label
                  htmlFor="settings-default-model"
                  className="text-xs font-medium text-foreground"
                >
                  Default model
                </label>
                <p className="mt-0.5 text-xs text-muted-foreground">
                  Model pre-selected when starting a new chat.
                </p>
              </div>
              <select
                id="settings-default-model"
                aria-label="Default model"
                value={userSettings.default_model}
                onChange={(e) => void store.updateUserSettings({ default_model: e.target.value })}
                className="h-8 max-w-full rounded-md border border-border bg-background px-2.5 font-mono text-xs text-foreground focus:border-primary focus:outline-none sm:w-64"
              >
                <option value="">Auto (server default)</option>
                {availableModels.map((m) => (
                  <option key={m} value={m}>
                    {m}
                  </option>
                ))}
              </select>
            </div>

            <SegmentedRow<SafeDefaultPermissionMode>
              label="Default permission level"
              hint="Full access can never be saved as a default."
              ariaLabel="Default permission level"
              value={userSettings.default_permission_mode}
              options={[
                { value: "supervised", label: "Ask before edits & commands" },
                { value: "auto_edits", label: "Auto-accept edits" },
              ]}
              onChange={(default_permission_mode) =>
                void store.updateUserSettings({ default_permission_mode })
              }
            />

            <SegmentedRow<"folder" | "worktree">
              label="Project folder or own copy"
              hint={
                userSettings.default_sandbox === "docker"
                  ? "Own copy (worktree) isn't supported with Docker yet; switch to This Mac first."
                  : "Own copy starts a Git worktree from HEAD so your working tree stays clean."
              }
              ariaLabel="Project folder or own copy"
              value={
                userSettings.default_sandbox === "docker"
                  ? "folder"
                  : userSettings.default_use_worktree
                    ? "worktree"
                    : "folder"
              }
              disabled={userSettings.default_sandbox === "docker"}
              options={[
                { value: "folder", label: "Project folder" },
                { value: "worktree", label: "Own copy" },
              ]}
              onChange={(val) =>
                void store.updateUserSettings({ default_use_worktree: val === "worktree" })
              }
            />

            <SegmentedRow<Sandbox>
              label="Where commands run"
              hint="Applies to new chats."
              ariaLabel="Where commands run"
              value={userSettings.default_sandbox}
              options={[
                { value: "local", label: "This Mac" },
                { value: "docker", label: "Docker" },
              ]}
              onChange={(default_sandbox) =>
                void store.updateUserSettings({
                  default_sandbox,
                  ...(default_sandbox === "docker" ? { default_use_worktree: false } : {}),
                })
              }
            />
          </SectionCard>
        )}

        {section === "models" && (
          <>
            <SectionCard
              title="API keys & local servers"
              description="Keys are never shown again once saved — only Saved or Not set. Keys are saved only to ~/.maverick/.env (or kept in memory until Mel closes), never in settings.json."
            >
              <form onSubmit={(e) => void handleSaveKeys(e)} className="space-y-4">
                {(
                  [
                    {
                      id: "openai",
                      label: "OpenAI API key",
                      placeholder: "sk-…",
                      value: openaiKey,
                      setValue: setOpenaiKey,
                      info: snap?.providers.openai,
                    },
                    {
                      id: "anthropic",
                      label: "Anthropic API key",
                      placeholder: "sk-ant-…",
                      value: anthropicKey,
                      setValue: setAnthropicKey,
                      info: snap?.providers.anthropic,
                    },
                    {
                      id: "openrouter",
                      label: "OpenRouter API key",
                      placeholder: "sk-or-…",
                      value: openrouterKey,
                      setValue: setOpenrouterKey,
                      info: snap?.providers.openrouter,
                    },
                  ] as const
                ).map((item) => {
                  const statusText = item.info?.configured ? "Saved" : "Not set";
                  const envOverride = Boolean(item.info?.env_override);
                  return (
                    <div key={item.id} className="space-y-1.5">
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <label
                          htmlFor={`key-${item.id}`}
                          className="flex items-center gap-1.5 text-xs font-medium text-foreground"
                        >
                          <KeyRound className="size-3.5 text-muted-foreground" />
                          {item.label}
                        </label>
                        <div className="flex items-center gap-1.5">
                          <Tag tone={item.info?.configured ? "success" : "neutral"}>
                            {statusText}
                          </Tag>
                          {item.info?.source === "session" && (
                            <Tag tone="warning">Only until Mel closes</Tag>
                          )}
                          {envOverride && <Tag tone="info">Set by environment</Tag>}
                        </div>
                      </div>
                      <input
                        id={`key-${item.id}`}
                        type="password"
                        autoComplete="off"
                        disabled={envOverride}
                        value={item.value}
                        onChange={(e) => item.setValue(e.target.value)}
                        placeholder={
                          envOverride
                            ? "Set by environment (unset in shell to edit here)"
                            : item.info?.configured
                              ? "Enter a new key to replace…"
                              : item.placeholder
                        }
                        className="w-full rounded-md border border-border bg-background px-3 py-1.5 font-mono text-xs text-foreground placeholder:text-muted-foreground focus:border-primary focus:outline-none disabled:opacity-60"
                      />
                    </div>
                  );
                })}

                <div className="grid min-w-0 gap-3 border-t border-border/60 pt-3 sm:grid-cols-2">
                  <div className="min-w-0 space-y-1.5">
                    <div className="flex flex-wrap items-center justify-between gap-1.5">
                      <label htmlFor="ollama-url" className="text-xs font-medium text-foreground">
                        Ollama address
                      </label>
                      <div className="flex flex-wrap items-center gap-1">
                        {snap?.providers.ollama.has_password && (
                          <Tag tone="neutral">Password saved</Tag>
                        )}
                        {snap?.providers.ollama.env_override && (
                          <Tag tone="info">Set by environment</Tag>
                        )}
                      </div>
                    </div>
                    <input
                      id="ollama-url"
                      type="text"
                      disabled={Boolean(snap?.providers.ollama.env_override)}
                      value={ollamaUrl}
                      onChange={(e) => setOllamaUrl(e.target.value)}
                      className="min-w-0 w-full rounded-md border border-border bg-background px-3 py-1.5 font-mono text-xs text-foreground focus:border-primary focus:outline-none disabled:opacity-60"
                    />
                    <p className="text-xs break-words text-muted-foreground">
                      {snap?.providers.ollama.detected_models.length
                        ? `${snap.providers.ollama.detected_models.length} local model(s) detected`
                        : "No Ollama models detected"}
                    </p>
                  </div>

                  <div className="min-w-0 space-y-1.5">
                    <div className="flex flex-wrap items-center justify-between gap-1.5">
                      <label htmlFor="lmstudio-url" className="text-xs font-medium text-foreground">
                        LM Studio address
                      </label>
                      <div className="flex flex-wrap items-center gap-1">
                        {snap?.providers.lmstudio.has_password && (
                          <Tag tone="neutral">Password saved</Tag>
                        )}
                        {snap?.providers.lmstudio.env_override && (
                          <Tag tone="info">Set by environment</Tag>
                        )}
                      </div>
                    </div>
                    <input
                      id="lmstudio-url"
                      type="text"
                      disabled={Boolean(snap?.providers.lmstudio.env_override)}
                      value={lmstudioUrl}
                      onChange={(e) => setLmstudioUrl(e.target.value)}
                      className="min-w-0 w-full rounded-md border border-border bg-background px-3 py-1.5 font-mono text-xs text-foreground focus:border-primary focus:outline-none disabled:opacity-60"
                    />
                    <p className="text-xs break-words text-muted-foreground">
                      {snap?.providers.lmstudio.detected_models.length
                        ? `${snap.providers.lmstudio.detected_models.length} local model(s) detected`
                        : "No LM Studio models detected"}
                    </p>
                  </div>
                </div>

                <div className="flex flex-wrap items-center justify-between gap-3 border-t border-border/60 pt-3">
                  <label className="flex items-center gap-2 text-xs text-foreground">
                    <input
                      type="checkbox"
                      checked={sessionOnly}
                      onChange={(e) => setSessionOnly(e.target.checked)}
                      className="size-3.5 rounded border-border accent-primary"
                    />
                    Only until Mel closes
                  </label>
                  <Button
                    type="submit"
                    size="sm"
                    disabled={savingKeys}
                    className="h-8 px-4 text-xs"
                  >
                    {savingKeys ? "Saving…" : "Save"}
                  </Button>
                </div>
              </form>
            </SectionCard>

            <SectionCard
              title="Model per role"
              description="Saved to ~/.maverick/config.toml (comments preserved) and used across the Web UI, Mac app, terminal, VS Code, and Zed."
            >
              {snap?.config_error && (
                <div
                  role="alert"
                  className="rounded-lg border border-destructive/40 bg-destructive/10 px-3 py-2 text-xs text-destructive"
                >
                  {snap.config_error}
                </div>
              )}
              <div className="divide-y divide-border/60">
                {(snap?.role_models ?? []).map((entry) => {
                  const userVal = entry.user_value[0] ?? "";
                  const hasList = entry.user_value.length > 1;
                  const projVal = entry.project_value.join(", ");
                  const options = Array.from(new Set([...availableModels, ...entry.user_value]));
                  const pending = pendingListChange?.role === entry.role ? pendingListChange : null;
                  return (
                    <div key={entry.role} className="space-y-2 py-2.5 first:pt-0 last:pb-0">
                      <div className="flex min-w-0 flex-col gap-2 sm:flex-row sm:items-center sm:justify-between">
                        <div className="min-w-0">
                          <div className="flex flex-wrap items-center gap-1.5">
                            <span className="font-mono text-xs font-medium text-foreground">
                              {entry.role}
                            </span>
                            {entry.project_override && <Tag tone="info">Set by project</Tag>}
                            {hasList && !entry.project_override && (
                              <Tag tone="neutral">{entry.user_value.length} models</Tag>
                            )}
                          </div>
                          <p className="mt-0.5 break-all font-mono text-xs text-muted-foreground">
                            {entry.project_override
                              ? `Project override: ${projVal}`
                              : hasList
                                ? `List: ${entry.user_value.join(", ")}`
                                : entry.effective_model
                                  ? `Active: ${entry.effective_model}`
                                  : "Auto"}
                          </p>
                        </div>
                        <select
                          aria-label={`Model for ${entry.role} role`}
                          disabled={
                            entry.project_override ||
                            Boolean(snap?.config_error) ||
                            savingRole === entry.role
                          }
                          value={entry.project_override ? "" : userVal}
                          onChange={(e) =>
                            handleRoleChange(entry.role, e.target.value, entry.user_value)
                          }
                          className="h-8 min-w-0 w-full max-w-full rounded-md border border-border bg-background px-2.5 font-mono text-xs text-foreground focus:border-primary focus:outline-none disabled:opacity-60 sm:w-64"
                        >
                          <option value="">
                            {entry.project_override
                              ? `Set by project (${projVal})`
                              : "Auto (inherit)"}
                          </option>
                          {options.map((m) => (
                            <option key={m} value={m}>
                              {m}
                            </option>
                          ))}
                        </select>
                      </div>
                      {pending && (
                        <div
                          role="alertdialog"
                          aria-label={`Confirm updating ${entry.role} model list`}
                          className="space-y-2 rounded-lg border border-warning/40 bg-warning/10 px-3 py-2 text-xs text-foreground"
                        >
                          <p className="break-words">
                            <span className="font-mono font-medium">{entry.role}</span> has{" "}
                            {pending.currentList.length} models ({pending.currentList.join(", ")}).
                            {pending.nextValue
                              ? ` Update only the first entry to ${pending.nextValue}, or replace the whole list?`
                              : " Clear all models in this list?"}
                          </p>
                          <div className="flex flex-wrap gap-1.5">
                            {pending.nextValue && (
                              <Button
                                type="button"
                                size="sm"
                                variant="secondary"
                                className="h-7 px-2.5 text-xs"
                                onClick={() => {
                                  const nextList = [
                                    pending.nextValue,
                                    ...pending.currentList
                                      .slice(1)
                                      .filter((m) => m !== pending.nextValue),
                                  ];
                                  void commitRoleChange(entry.role, nextList);
                                }}
                              >
                                Update first only
                              </Button>
                            )}
                            <Button
                              type="button"
                              size="sm"
                              variant="outline"
                              className="h-7 px-2.5 text-xs"
                              onClick={() =>
                                void commitRoleChange(entry.role, pending.nextValue || null)
                              }
                            >
                              {pending.nextValue ? "Replace list" : "Clear list"}
                            </Button>
                            <Button
                              type="button"
                              size="sm"
                              variant="ghost"
                              className="h-7 px-2.5 text-xs"
                              onClick={() => setPendingListChange(null)}
                            >
                              Cancel
                            </Button>
                          </div>
                        </div>
                      )}
                    </div>
                  );
                })}
                {snap?.fallback && (
                  <div className="space-y-2 pt-2.5">
                    <div className="flex min-w-0 flex-col gap-2 sm:flex-row sm:items-center sm:justify-between">
                      <div className="min-w-0">
                        <div className="flex flex-wrap items-center gap-1.5">
                          <span className="font-mono text-xs font-medium text-foreground">
                            fallback
                          </span>
                          {snap.fallback.project_override && <Tag tone="info">Set by project</Tag>}
                          {snap.fallback.user_value.length > 1 &&
                            !snap.fallback.project_override && (
                              <Tag tone="neutral">{snap.fallback.user_value.length} models</Tag>
                            )}
                        </div>
                        <p className="mt-0.5 break-all font-mono text-xs text-muted-foreground">
                          {snap.fallback.project_override
                            ? `Project override: ${snap.fallback.project_value.join(", ")}`
                            : snap.fallback.user_value.length > 1
                              ? `List: ${snap.fallback.user_value.join(", ")}`
                              : snap.fallback.effective_models.length
                                ? `Active: ${snap.fallback.effective_models.join(", ")}`
                                : "None"}
                        </p>
                      </div>
                      <select
                        aria-label="Model for fallback role"
                        disabled={
                          snap.fallback.project_override ||
                          Boolean(snap.config_error) ||
                          savingRole === "fallback"
                        }
                        value={
                          snap.fallback.project_override ? "" : (snap.fallback.user_value[0] ?? "")
                        }
                        onChange={(e) =>
                          handleRoleChange("fallback", e.target.value, snap.fallback.user_value)
                        }
                        className="h-8 min-w-0 w-full max-w-full rounded-md border border-border bg-background px-2.5 font-mono text-xs text-foreground focus:border-primary focus:outline-none disabled:opacity-60 sm:w-64"
                      >
                        <option value="">
                          {snap.fallback.project_override
                            ? `Set by project (${snap.fallback.project_value.join(", ")})`
                            : "None"}
                        </option>
                        {Array.from(new Set([...availableModels, ...snap.fallback.user_value])).map(
                          (m) => (
                            <option key={m} value={m}>
                              {m}
                            </option>
                          ),
                        )}
                      </select>
                    </div>
                    {pendingListChange?.role === "fallback" && (
                      <div
                        role="alertdialog"
                        aria-label="Confirm updating fallback model list"
                        className="space-y-2 rounded-lg border border-warning/40 bg-warning/10 px-3 py-2 text-xs text-foreground"
                      >
                        <p className="break-words">
                          <span className="font-mono font-medium">fallback</span> has{" "}
                          {pendingListChange.currentList.length} models (
                          {pendingListChange.currentList.join(", ")}).
                          {pendingListChange.nextValue
                            ? ` Update only the first entry to ${pendingListChange.nextValue}, or replace the whole list?`
                            : " Clear all models in this list?"}
                        </p>
                        <div className="flex flex-wrap gap-1.5">
                          {pendingListChange.nextValue && (
                            <Button
                              type="button"
                              size="sm"
                              variant="secondary"
                              className="h-7 px-2.5 text-xs"
                              onClick={() => {
                                const nextList = [
                                  pendingListChange.nextValue,
                                  ...pendingListChange.currentList
                                    .slice(1)
                                    .filter((m) => m !== pendingListChange.nextValue),
                                ];
                                void commitRoleChange("fallback", nextList);
                              }}
                            >
                              Update first only
                            </Button>
                          )}
                          <Button
                            type="button"
                            size="sm"
                            variant="outline"
                            className="h-7 px-2.5 text-xs"
                            onClick={() =>
                              void commitRoleChange("fallback", pendingListChange.nextValue || null)
                            }
                          >
                            {pendingListChange.nextValue ? "Replace list" : "Clear list"}
                          </Button>
                          <Button
                            type="button"
                            size="sm"
                            variant="ghost"
                            className="h-7 px-2.5 text-xs"
                            onClick={() => setPendingListChange(null)}
                          >
                            Cancel
                          </Button>
                        </div>
                      </div>
                    )}
                  </div>
                )}
              </div>
            </SectionCard>
          </>
        )}

        {section === "permissions" && (
          <>
            <SectionCard
              title="Allowed commands per project"
              description="Commands you chose 'Always allow in this project' for."
            >
              {allowedCommandsWarning && (
                <p className="text-xs text-warning">{allowedCommandsWarning}</p>
              )}
              {loadingCommands ? (
                <p className="text-xs text-muted-foreground">Loading allowed commands…</p>
              ) : commandsByProject.length === 0 ? (
                <p className="text-xs text-muted-foreground">
                  No project commands are saved as always-allowed yet.
                </p>
              ) : (
                <div className="space-y-4">
                  {commandsByProject.map(([projectRoot, entries]) => (
                    <div key={projectRoot} className="space-y-1.5">
                      <div className="truncate font-mono text-xs font-medium text-muted-foreground">
                        {projectRoot}
                      </div>
                      <ul className="divide-y divide-border/60 rounded-lg border border-border/70">
                        {entries.map((entry) => (
                          <li
                            key={entry.id}
                            className="flex items-center justify-between gap-3 px-3 py-2"
                          >
                            <div className="min-w-0">
                              <div className="truncate font-mono text-xs text-foreground">
                                {entry.command}
                              </div>
                              <div className="mt-0.5 flex flex-wrap items-center gap-1.5 text-xs text-muted-foreground">
                                <span>{entry.sandbox_type}</span>
                                {entry.cwd_rel && entry.cwd_rel !== "." && (
                                  <span className="font-mono">· {entry.cwd_rel}</span>
                                )}
                              </div>
                            </div>
                            <Button
                              type="button"
                              variant="ghost"
                              size="sm"
                              aria-label={`Remove allowed command ${entry.command}`}
                              onClick={() => void handleRemoveCommand(entry.id)}
                              className="h-7 shrink-0 gap-1 px-2 text-xs text-muted-foreground hover:text-destructive"
                            >
                              <Trash2 className="size-3.5" />
                              Remove
                            </Button>
                          </li>
                        ))}
                      </ul>
                    </div>
                  ))}
                </div>
              )}
            </SectionCard>

            <SectionCard
              title="Connected tools (MCP)"
              description="Configured in ~/.maverick/mcp.json or <project>/.maverick/mcp.json."
            >
              {snap?.mcp_errors && snap.mcp_errors.length > 0 && (
                <div className="rounded-lg border border-warning/40 bg-warning/10 px-3 py-2 text-xs text-foreground">
                  {snap.mcp_errors.map((err, i) => (
                    <p key={i}>{err}</p>
                  ))}
                </div>
              )}
              {!snap || snap.mcp_servers.length === 0 ? (
                <p className="text-xs text-muted-foreground">No MCP servers configured.</p>
              ) : (
                <ul className="divide-y divide-border/60 rounded-lg border border-border/70">
                  {snap.mcp_servers.map((srv) => (
                    <li
                      key={`${srv.source}-${srv.name}`}
                      className="flex flex-wrap items-center justify-between gap-2 px-3 py-2"
                    >
                      <div className="min-w-0">
                        <div className="font-mono text-xs font-medium text-foreground">
                          {srv.name}
                        </div>
                        {srv.reason && (
                          <p className="text-xs text-muted-foreground">{srv.reason}</p>
                        )}
                      </div>
                      <div className="flex items-center gap-1.5">
                        {srv.transport && <Tag>{srv.transport}</Tag>}
                        <Tag>{srv.source}</Tag>
                        <Tag tone={srv.status === "ready" ? "success" : "warning"}>
                          {srv.status}
                        </Tag>
                      </div>
                    </li>
                  ))}
                </ul>
              )}
            </SectionCard>

            <SectionCard
              title="Full access"
              description="Full access cannot be turned on from this page."
            >
              <div className="flex flex-wrap items-start justify-between gap-3">
                <div className="flex items-start gap-2.5">
                  <ShieldAlert className="mt-0.5 size-4 shrink-0 text-muted-foreground" />
                  <div className="space-y-1 text-xs text-muted-foreground">
                    <p className="font-medium text-foreground">
                      Status: {state.allowApiAutoApprove ? "On" : "Off"}
                    </p>
                    <p>
                      To allow Full access for a run, start Mel from the terminal with{" "}
                      <code className="rounded bg-muted px-1 py-0.5 font-mono text-foreground">
                        mel --serve --allow-api-auto-approve
                      </code>
                      . It is never saved as a default.
                    </p>
                  </div>
                </div>
                <Tag tone={state.allowApiAutoApprove ? "warning" : "neutral"}>
                  {state.allowApiAutoApprove ? "On" : "Off"}
                </Tag>
              </div>
            </SectionCard>
          </>
        )}

        {section === "advanced" && (
          <>
            <SectionCard
              title="Cost & token limits"
              description="Configured via CLI flags, ~/.maverick/budget.toml, or <project>/.maverick/budget.toml."
            >
              <dl className="grid grid-cols-2 gap-3 text-xs">
                <div className="rounded-lg border border-border/70 bg-background/50 p-2.5">
                  <dt className="text-muted-foreground">Max turn cost</dt>
                  <dd className="mt-0.5 font-mono font-medium text-foreground">
                    {formatLimitUsd(snap?.budget_limits.max_turn_cost_usd)}
                  </dd>
                </div>
                <div className="rounded-lg border border-border/70 bg-background/50 p-2.5">
                  <dt className="text-muted-foreground">Max session cost</dt>
                  <dd className="mt-0.5 font-mono font-medium text-foreground">
                    {formatLimitUsd(snap?.budget_limits.max_session_cost_usd)}
                  </dd>
                </div>
                <div className="rounded-lg border border-border/70 bg-background/50 p-2.5">
                  <dt className="text-muted-foreground">Max turn tokens</dt>
                  <dd className="mt-0.5 font-mono font-medium text-foreground">
                    {formatLimitTokens(snap?.budget_limits.max_turn_tokens)}
                  </dd>
                </div>
                <div className="rounded-lg border border-border/70 bg-background/50 p-2.5">
                  <dt className="text-muted-foreground">Max session tokens</dt>
                  <dd className="mt-0.5 font-mono font-medium text-foreground">
                    {formatLimitTokens(snap?.budget_limits.max_session_tokens)}
                  </dd>
                </div>
              </dl>
            </SectionCard>

            <SectionCard title="Diagnostics & engine">
              <div className="flex items-center justify-between gap-4">
                <div>
                  <div className="text-xs font-medium text-foreground">Trace summaries</div>
                  <p className="mt-0.5 text-xs text-muted-foreground">
                    Generate a short summary for new chats when they end. Applies to new chats.
                  </p>
                </div>
                <Switch
                  checked={userSettings.trace_summaries}
                  aria-label="Trace summaries"
                  onCheckedChange={(trace_summaries) =>
                    void store.updateUserSettings({ trace_summaries })
                  }
                />
              </div>

              <div className="border-t border-border/60 pt-3">
                <div className="mb-1.5 text-xs font-medium text-foreground">Engine status</div>
                <div className="flex flex-wrap items-center gap-2 rounded-lg border border-border/70 bg-background/60 px-3 py-2 font-mono text-xs">
                  <span
                    className={cn(
                      "size-2 rounded-full",
                      state.connectionError ? "bg-destructive" : "bg-success",
                    )}
                  />
                  <span className={state.connectionError ? "text-destructive" : "text-success"}>
                    {state.connectionError ? "Disconnected" : "Engine ready"}
                  </span>
                  <span className="text-muted-foreground">· {enginePortLabel()}</span>
                  {state.serverVersion && (
                    <span className="text-muted-foreground">· v{state.serverVersion}</span>
                  )}
                  {USE_MOCK_DATA && <Tag className="ml-auto">mock</Tag>}
                </div>
                {state.connectionError && (
                  <p role="alert" className="mt-1.5 font-mono text-xs text-destructive">
                    {state.connectionError}
                  </p>
                )}
              </div>

              {!USE_MOCK_DATA && (
                <div className="border-t border-border/60 pt-3">
                  <div className="flex items-center justify-between gap-2">
                    <label
                      htmlFor="settings-access-token"
                      className="block text-xs font-medium text-foreground"
                    >
                      Access token
                    </label>
                    <Tag tone={hasToken ? "success" : "neutral"}>
                      {hasToken ? "Saved" : "Not set"}
                    </Tag>
                  </div>
                  <p className="mt-0.5 text-xs text-muted-foreground">
                    API Bearer token used to authenticate with the local Mel server.
                  </p>
                  <div className="mt-2 flex gap-2">
                    <input
                      id="settings-access-token"
                      type="password"
                      value={tokenInput}
                      onChange={(e) => setTokenInput(e.target.value)}
                      onKeyDown={(e) => {
                        if (e.key === "Enter" && tokenInput.trim()) {
                          setApiToken(tokenInput.trim());
                          setHasToken(true);
                          setTokenInput("");
                          void store.refresh();
                          toast.success("Access token applied.");
                        }
                      }}
                      placeholder={
                        hasToken ? "Paste a new Bearer token to replace…" : "Paste Bearer token…"
                      }
                      aria-label="API Bearer Token"
                      className="min-w-0 flex-1 rounded-md border border-border bg-background px-3 py-1.5 font-mono text-xs text-foreground placeholder:text-muted-foreground focus:border-primary focus:outline-none"
                    />
                    <Button
                      type="button"
                      variant="outline"
                      size="sm"
                      disabled={!tokenInput.trim()}
                      className="h-8 px-3 text-xs"
                      onClick={() => {
                        setApiToken(tokenInput.trim());
                        setHasToken(true);
                        setTokenInput("");
                        void store.refresh();
                        toast.success("Access token applied.");
                      }}
                    >
                      Apply
                    </Button>
                    {hasToken && (
                      <Button
                        type="button"
                        variant="ghost"
                        size="sm"
                        className="h-8 px-2.5 text-xs text-muted-foreground hover:text-destructive"
                        onClick={() => {
                          setApiToken("");
                          setHasToken(false);
                          setTokenInput("");
                          void store.refresh();
                          toast.success("Access token cleared.");
                        }}
                      >
                        Clear
                      </Button>
                    )}
                  </div>
                </div>
              )}

              <div className="space-y-2 border-t border-border/60 pt-3">
                <div className="text-xs font-medium text-foreground">Settings files</div>
                {(
                  [
                    {
                      label: "Settings file",
                      path: snap?.settings_path ?? "~/.maverick/settings.json",
                    },
                    {
                      label: "Model config",
                      path: snap?.config_path ?? "~/.maverick/config.toml",
                    },
                  ] as const
                ).map((file) => (
                  <div
                    key={file.label}
                    className="flex items-center justify-between gap-2 rounded-lg border border-border/70 bg-background/50 px-3 py-1.5"
                  >
                    <div className="min-w-0">
                      <div className="text-xs text-muted-foreground">{file.label}</div>
                      <div className="truncate font-mono text-xs text-foreground">{file.path}</div>
                    </div>
                    <Button
                      type="button"
                      variant="ghost"
                      size="sm"
                      aria-label={`Copy ${file.label} path`}
                      onClick={() => void copyPath(file.path)}
                      className="h-7 shrink-0 gap-1 px-2 text-xs"
                    >
                      {copiedPath === file.path ? (
                        <>
                          <Check className="size-3.5" />
                          Copied
                        </>
                      ) : (
                        <>
                          <Copy className="size-3.5" />
                          Copy path
                        </>
                      )}
                    </Button>
                  </div>
                ))}
              </div>
            </SectionCard>
          </>
        )}

        {section === "developer" && (
          <SectionCard
            title="Developer tools"
            description="Inspect runs, parallel swarms, evaluations, and telemetry."
          >
            <div className="grid gap-2.5 sm:grid-cols-2">
              {(
                [
                  {
                    to: "/swarm" as const,
                    label: "Swarm",
                    desc: "Run multiple parallel tasks across workers.",
                    icon: Network,
                  },
                  {
                    to: "/evals" as const,
                    label: "Evals",
                    desc: "Run evaluation suites and compare trials.",
                    icon: FlaskConical,
                  },
                  {
                    to: "/traces" as const,
                    label: "Traces",
                    desc: "Inspect full step-by-step run traces and tool calls.",
                    icon: Activity,
                  },
                  {
                    to: "/telemetry" as const,
                    label: "Telemetry",
                    desc: "View usage, cost, and check summaries across runs.",
                    icon: BarChart3,
                  },
                ] as const
              ).map(({ to, label, desc, icon: Icon }) => (
                <Link
                  key={to}
                  to={to}
                  className="flex items-start gap-3 rounded-lg border border-border/80 bg-background/50 p-3 transition-colors hover:border-primary/40 hover:bg-accent/50"
                >
                  <Icon className="mt-0.5 size-4 shrink-0 text-muted-foreground" />
                  <div className="min-w-0">
                    <div className="text-xs font-semibold text-foreground">{label}</div>
                    <p className="mt-0.5 text-xs text-muted-foreground">{desc}</p>
                  </div>
                </Link>
              ))}
            </div>
          </SectionCard>
        )}
      </div>
    </div>
  );
}

function SettingsRoute() {
  const { section } = Route.useSearch();
  const activeSection = normalizeSettingsSection(section);
  return (
    <div className="h-full min-h-0 overflow-y-auto bg-background">
      <SettingsPageContent section={activeSection} />
    </div>
  );
}
