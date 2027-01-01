import { Link, useLocation, useNavigate } from "@tanstack/react-router";
import {
  Activity,
  BarChart3,
  ChevronRight,
  ExternalLink,
  FlaskConical,
  Folder,
  GitBranch,
  KeyRound,
  MessageSquare,
  Network,
  PanelLeft,
  Pencil,
  Plus,
  RefreshCw,
  Settings2,
  Terminal,
  Trash2,
} from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";

import {
  BASE_URL,
  getApiToken,
  MAX_SESSION_TITLE_LEN,
  setApiToken,
  USE_MOCK_DATA,
  type PermissionMode,
  type Sandbox,
  type SessionInfo,
} from "@/api/client";
import { AgentTag, StatusDot, Tag } from "@/components/common/Tag";
import { Button } from "@/components/ui/button";
import { Switch } from "@/components/ui/switch";
import { PERMISSION_MODE_META, resolvePermissionMode } from "@/lib/harness/approval";
import { formatTokens } from "@/lib/harness/format";
import { shortModel } from "@/lib/harness/models";
import { cn } from "@/lib/utils";
import { useHarnessState, useHarnessStore } from "@/store/harness-store";
import { Logo } from "./Logo";
import { SettingsModal } from "./SettingsModal";
import { ThemeToggle } from "./ThemeToggle";

const VIEWS = [
  { to: "/", label: "Chat", icon: MessageSquare },
  { to: "/swarm", label: "Swarm", icon: Network },
  { to: "/evals", label: "Evals", icon: FlaskConical },
  { to: "/traces", label: "Traces", icon: Activity },
  { to: "/telemetry", label: "Telemetry", icon: BarChart3 },
] as const;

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

function isMelDesktopApp(): boolean {
  return typeof navigator !== "undefined" && /\bElectron\b/i.test(navigator.userAgent);
}

export const SIDEBAR_SETTINGS_OPEN_STORAGE_KEY = "mel.sidebarSettingsOpen";

function readSidebarSettingsOpen(): boolean {
  try {
    if (typeof window === "undefined" || !window.localStorage) return false;
    return window.localStorage.getItem(SIDEBAR_SETTINGS_OPEN_STORAGE_KEY) === "1";
  } catch {
    return false;
  }
}

function writeSidebarSettingsOpen(open: boolean): void {
  try {
    if (typeof window === "undefined" || !window.localStorage) return;
    window.localStorage.setItem(SIDEBAR_SETTINGS_OPEN_STORAGE_KEY, open ? "1" : "0");
  } catch {
    // Ignore storage errors (private mode / restricted environments).
  }
}

const SANDBOXES: Sandbox[] = ["local", "docker"];

function sessionProjectKey(s: SessionInfo): string {
  if (s.has_workspace === false) return "";
  return (s.project_root || s.workspace_root || "").trim();
}

function projectDisplayName(projectPath: string, folderless = false): string {
  if (folderless) return "No folder";
  if (!projectPath) return "Workspace";
  return projectPath.split("/").filter(Boolean).pop() ?? projectPath;
}

interface SessionProjectGroup {
  key: string;
  name: string;
  path: string;
  sessions: SessionInfo[];
}

function groupSessionsByProject(sessions: SessionInfo[]): SessionProjectGroup[] {
  const byKey = new Map<string, SessionProjectGroup>();
  const ordered: SessionProjectGroup[] = [];
  for (const s of sessions) {
    const folderless = s.has_workspace === false;
    const key = sessionProjectKey(s);
    const groupKey = folderless ? "__no_folder__" : key || "__default__";
    let group = byKey.get(groupKey);
    if (!group) {
      group = {
        key: groupKey,
        name: projectDisplayName(key, folderless),
        path: key,
        sessions: [],
      };
      byKey.set(groupKey, group);
      ordered.push(group);
    }
    group.sessions.push(s);
  }
  return ordered;
}

export function AppSidebar() {
  const store = useHarnessStore();
  const {
    sessions,
    terminalSessions = [],
    sandbox,
    useWorktree,
    permissionMode,
    traceSummaries,
    allowApiAutoApprove,
    connectionError,
  } = useHarnessState();
  const location = useLocation();
  const navigate = useNavigate();
  const [collapsed, setCollapsed] = useState(false);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [sidebarSettingsOpen, setSidebarSettingsOpen] = useState<boolean>(() =>
    readSidebarSettingsOpen(),
  );
  const [confirmDeleteId, setConfirmDeleteId] = useState<string | null>(null);

  const toggleSidebarSettings = () => {
    setSidebarSettingsOpen((prev) => {
      const next = !prev;
      writeSidebarSettingsOpen(next);
      return next;
    });
  };
  const [renamingId, setRenamingId] = useState<string | null>(null);
  const [renameDraft, setRenameDraft] = useState("");
  const renameInputRef = useRef<HTMLInputElement>(null);
  const renameHandledRef = useRef(false);
  const inDesktopApp = isMelDesktopApp();

  useEffect(() => {
    if (renamingId) {
      renameInputRef.current?.focus();
      renameInputRef.current?.select();
    }
  }, [renamingId]);

  const startRename = (s: SessionInfo) => {
    renameHandledRef.current = false;
    setRenamingId(s.session_id);
    setRenameDraft(s.title);
  };

  const cancelRename = () => {
    renameHandledRef.current = true;
    setRenamingId(null);
    setRenameDraft("");
  };

  const commitRename = (sessionId: string) => {
    if (renameHandledRef.current) return;
    renameHandledRef.current = true;
    const raw = renameDraft;
    setRenamingId(null);
    void store.renameSession(sessionId, raw);
  };

  // Start collapsed on narrow screens so the chat keeps its room.
  useEffect(() => {
    if (window.innerWidth < 900) setCollapsed(true);
  }, []);

  const onChat = location.pathname === "/";
  const searchObj = location.search as { session?: string; new?: boolean };
  const isNewChatView = onChat && Boolean(searchObj.new);
  const activeSession =
    onChat && !isNewChatView ? (searchObj.session ?? sessions[0]?.session_id) : undefined;
  const sessionGroups = useMemo(() => groupSessionsByProject(sessions), [sessions]);

  const applyToken = (value: string) => {
    const trimmed = value.trim();
    if (trimmed === getApiToken()) return;
    setApiToken(trimmed);
    void store.refresh();
  };

  return (
    <aside
      aria-label="Primary"
      className={cn(
        "flex h-full shrink-0 flex-col overflow-hidden border-r border-sidebar-border bg-sidebar transition-[width] duration-200 motion-reduce:transition-none",
        collapsed ? "w-14" : "w-60",
      )}
    >
      <div
        className={cn(
          "flex shrink-0 items-center gap-2.5 px-4 py-2.5",
          collapsed && "flex-col px-3 py-2.5",
        )}
      >
        <Logo className="size-7 shrink-0" />
        {!collapsed && (
          <span className="min-w-0 truncate text-sm font-bold tracking-tight">Mel</span>
        )}
        <Button
          variant="ghost"
          size="icon"
          type="button"
          onClick={() => setCollapsed((c) => !c)}
          aria-label={collapsed ? "Expand sidebar" : "Collapse sidebar"}
          className={cn(
            "size-7 shrink-0 rounded-lg text-muted-foreground hover:text-foreground",
            !collapsed && "ml-auto",
          )}
        >
          <PanelLeft className="size-4" />
        </Button>
      </div>

      <div
        data-testid="sidebar-scroll-body"
        className="flex min-h-0 flex-1 flex-col overflow-y-auto"
      >
        {!collapsed && (
          <div className="mx-3 flex shrink-0 items-center gap-2 rounded-md border border-border/70 bg-card px-2.5 py-1 font-mono text-xs shadow-xs">
            <span
              className={cn(
                "size-1.5 rounded-full shadow-[0_0_0_3px]",
                connectionError
                  ? "bg-destructive shadow-destructive/15"
                  : "bg-success shadow-success/10",
              )}
            />
            <span className="truncate text-muted-foreground">
              <span
                className={cn("font-medium", connectionError ? "text-destructive" : "text-success")}
              >
                {connectionError ? "Disconnected" : "Engine ready"}
              </span>{" "}
              · {enginePortLabel()}
            </span>
            {USE_MOCK_DATA && <Tag className="ml-auto">mock</Tag>}
          </div>
        )}

        {!collapsed && !USE_MOCK_DATA && (
          <div className="mx-3 mt-1.5 shrink-0 space-y-1.5">
            <input
              type="password"
              defaultValue={getApiToken()}
              placeholder="Paste Bearer token…"
              aria-label="API Bearer Token"
              onBlur={(e) => applyToken(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter") applyToken(e.currentTarget.value);
              }}
              className="w-full rounded-md border border-border/70 bg-card px-2.5 py-1 font-mono text-xs text-foreground placeholder:text-muted-foreground focus:border-primary focus:outline-none"
            />
            {connectionError && (
              <p
                role="alert"
                className="rounded-md border border-destructive/30 bg-destructive/10 px-2 py-1 font-mono text-xs leading-snug text-destructive"
              >
                {connectionError}
              </p>
            )}
          </div>
        )}

        {!collapsed && (
          <p className="mt-2.5 shrink-0 px-4 text-xs font-medium text-muted-foreground uppercase">
            Workspace
          </p>
        )}
        <nav
          className={cn("mt-1 shrink-0 space-y-0.5 px-3", collapsed && "mt-4")}
          aria-label="Views"
        >
          {VIEWS.map(({ to, label, icon: Icon }) => (
            <Link
              key={to}
              to={to}
              activeOptions={{ exact: true, includeSearch: false }}
              title={label}
              className={cn(
                "flex items-center gap-2.5 rounded-md px-3 py-1 text-xs font-medium text-muted-foreground transition-all hover:bg-sidebar-accent hover:text-sidebar-accent-foreground",
                collapsed && "justify-center px-0",
              )}
              activeProps={{
                className:
                  "border border-border bg-card text-foreground shadow-xs hover:bg-card hover:text-foreground",
              }}
            >
              <Icon className="size-4 shrink-0" />
              {!collapsed && label}
            </Link>
          ))}
        </nav>

        <div
          data-testid="sidebar-sessions-section"
          className={cn(
            "mt-2 flex flex-1 flex-col overflow-hidden",
            onChat && !collapsed ? "min-h-[236px]" : "min-h-0",
          )}
        >
          {onChat && !collapsed && (
            <>
              <div className="flex shrink-0 items-center justify-between px-4 pb-1">
                <span className="font-mono text-xs font-medium tracking-wider text-muted-foreground uppercase">
                  Sessions
                </span>
                <span className="rounded-md bg-muted px-1.5 py-0.5 font-mono text-xs text-muted-foreground">
                  {sessions.length}
                </span>
              </div>
              <div className="shrink-0 px-3">
                <Button
                  variant="outline"
                  type="button"
                  onClick={() => {
                    void navigate({ to: "/", search: { new: true } });
                  }}
                  className={cn(
                    "mt-1.5 h-8 w-full justify-start gap-2 border-dashed bg-transparent px-3 text-xs text-muted-foreground hover:border-primary/50 hover:bg-primary/5 hover:text-primary",
                    isNewChatView && "border-primary/60 bg-primary/5 text-primary",
                  )}
                >
                  <Plus className="size-3.5" /> New Session
                </Button>
              </div>
              <div
                aria-label="Sessions grouped by project"
                className="mt-1.5 min-h-0 flex-1 space-y-2 overflow-y-auto px-3 pb-2"
              >
                {sessionGroups.map((group) => (
                  <div key={group.key} className="space-y-1">
                    <div
                      className="flex items-center gap-1.5 px-1.5 pt-0.5 text-xs font-medium text-muted-foreground"
                      title={group.path || group.name}
                    >
                      <Folder className="size-3 shrink-0" />
                      <span className="min-w-0 flex-1 truncate font-mono">{group.name}</span>
                      <span className="font-mono text-xs opacity-75">{group.sessions.length}</span>
                    </div>
                    <ul className="space-y-1">
                      {group.sessions.map((s) => {
                        const isRenaming = renamingId === s.session_id;
                        return (
                          <li key={s.session_id} className="group/row relative">
                            {isRenaming ? (
                              <div className="rounded-lg border border-primary/60 bg-card px-2.5 py-2 shadow-xs">
                                <input
                                  ref={renameInputRef}
                                  type="text"
                                  aria-label="Rename chat"
                                  maxLength={MAX_SESSION_TITLE_LEN}
                                  value={renameDraft}
                                  onChange={(e) => setRenameDraft(e.target.value)}
                                  onBlur={() => commitRename(s.session_id)}
                                  onKeyDown={(e) => {
                                    if (e.key === "Enter") {
                                      e.preventDefault();
                                      commitRename(s.session_id);
                                    } else if (e.key === "Escape") {
                                      e.preventDefault();
                                      cancelRename();
                                    }
                                  }}
                                  className="w-full rounded border border-border bg-background px-1.5 py-0.5 text-xs font-medium text-foreground focus:border-primary focus:outline-none"
                                />
                              </div>
                            ) : (
                              <>
                                <Link
                                  to="/"
                                  search={{ session: s.session_id }}
                                  aria-current={s.session_id === activeSession ? "page" : undefined}
                                  className={cn(
                                    "block rounded-lg border border-transparent px-3 py-2 pr-8 transition-all hover:bg-sidebar-accent/70",
                                    s.session_id === activeSession &&
                                      "border-border/80 bg-card shadow-xs",
                                  )}
                                >
                                  <span className="flex items-center gap-2">
                                    <StatusDot status={s.status} />
                                    <span
                                      className="min-w-0 flex-1 truncate text-xs font-medium"
                                      onDoubleClick={(e) => {
                                        e.preventDefault();
                                        e.stopPropagation();
                                        startRename(s);
                                      }}
                                    >
                                      {s.title}
                                    </span>
                                    <span
                                      className="font-mono text-xs text-muted-foreground"
                                      title="Turns"
                                    >
                                      {s.turns}t
                                    </span>
                                  </span>
                                  <span className="mt-1 flex flex-wrap items-center gap-1 pl-4">
                                    <AgentTag agent={s.agent_name} />
                                    <Tag className="min-w-0 shrink overflow-hidden text-ellipsis">
                                      {shortModel(s.model_spec)}
                                    </Tag>
                                    {s.workspace_missing && <Tag tone="danger">folder deleted</Tag>}
                                  </span>
                                </Link>
                                <button
                                  type="button"
                                  aria-label={`Rename ${s.title}`}
                                  title="Rename chat"
                                  onClick={(e) => {
                                    e.preventDefault();
                                    e.stopPropagation();
                                    startRename(s);
                                  }}
                                  className="absolute top-2 right-1.5 rounded p-1 text-muted-foreground opacity-0 transition-opacity hover:bg-muted hover:text-foreground focus-visible:opacity-100 group-hover/row:opacity-100"
                                >
                                  <Pencil className="size-3" />
                                </button>
                              </>
                            )}
                          </li>
                        );
                      })}
                    </ul>
                  </div>
                ))}
              </div>
            </>
          )}
        </div>

        {onChat && !collapsed && terminalSessions.length > 0 && (
          <div
            aria-label="Terminal sessions"
            className="shrink-0 border-t border-sidebar-border/80 pt-2.5 pb-2"
          >
            <div className="flex items-center justify-between px-4 pb-2">
              <span className="flex items-center gap-1.5 font-mono text-xs font-medium tracking-wider text-muted-foreground uppercase">
                <Terminal className="size-3" />
                Terminal sessions
              </span>
              <span className="rounded-md bg-muted px-1.5 py-0.5 font-mono text-xs text-muted-foreground">
                {terminalSessions.length}
              </span>
            </div>
            <ul className="max-h-48 space-y-1.5 overflow-y-auto px-3">
              {terminalSessions.map((ts) => {
                const confirming = confirmDeleteId === ts.session_id;
                return (
                  <li
                    key={ts.session_id}
                    className="rounded-lg border border-border/60 bg-card/60 px-2.5 py-2"
                  >
                    <div className="flex items-center gap-1.5">
                      <span className="min-w-0 flex-1 truncate text-xs font-medium">
                        {ts.title}
                      </span>
                      <span className="font-mono text-xs text-muted-foreground" title="Turns">
                        {ts.turns}t
                      </span>
                    </div>
                    <div className="mt-1.5 flex flex-wrap items-center gap-1">
                      <Tag className="min-w-0 shrink overflow-hidden text-ellipsis">
                        {shortModel(ts.model_spec)}
                      </Tag>
                      {ts.in_use && <Tag tone="warning">in use</Tag>}
                    </div>
                    {confirming ? (
                      <div className="mt-2 flex items-center gap-1.5">
                        <Button
                          type="button"
                          size="sm"
                          variant="destructive"
                          className="h-6 flex-1 px-2 text-xs"
                          onClick={async () => {
                            setConfirmDeleteId(null);
                            await store.deleteTerminalSession(ts.session_id);
                          }}
                        >
                          Confirm delete
                        </Button>
                        <Button
                          type="button"
                          size="sm"
                          variant="outline"
                          className="h-6 px-2 text-xs"
                          onClick={() => setConfirmDeleteId(null)}
                        >
                          Cancel
                        </Button>
                      </div>
                    ) : (
                      <div className="mt-2 flex items-center gap-1.5">
                        <Button
                          type="button"
                          size="sm"
                          variant="outline"
                          className="h-6 flex-1 justify-center gap-1 px-2 text-xs"
                          onClick={async () => {
                            const info = await store.openTerminalSession(ts.session_id);
                            if (info) {
                              void navigate({
                                to: "/",
                                search: { session: info.session_id },
                              });
                            }
                          }}
                        >
                          <ExternalLink className="size-2.5" />
                          Open in Web UI
                        </Button>
                        <Button
                          type="button"
                          size="sm"
                          variant="ghost"
                          disabled={ts.in_use}
                          aria-label={`Delete ${ts.title}`}
                          title={
                            ts.in_use
                              ? "Cannot delete while open in a terminal"
                              : "Delete terminal session"
                          }
                          className="h-6 px-1.5 text-xs text-muted-foreground hover:text-destructive"
                          onClick={() => setConfirmDeleteId(ts.session_id)}
                        >
                          <Trash2 className="size-3" />
                        </Button>
                      </div>
                    )}
                  </li>
                );
              })}
            </ul>
          </div>
        )}

        {collapsed ? (
          <div className="flex shrink-0 justify-center border-t border-sidebar-border py-2.5">
            <ThemeToggle collapsed />
          </div>
        ) : (
          <div
            data-testid="sidebar-bottom-panel"
            className="shrink-0 space-y-2 border-t border-sidebar-border px-3.5 py-2.5"
          >
            {(() => {
              const current = sessions.find((s) => s.session_id === activeSession) ?? sessions[0];
              if (!current) return null;
              const ctxUsed = current.context_tokens ?? 0;
              const ctxWin = current.context_window ?? 0;
              const pct = ctxWin > 0 ? Math.min(100, Math.round((ctxUsed / ctxWin) * 100)) : 0;
              const compactions = current.compactions ?? 0;
              return (
                <div
                  aria-label="Session status"
                  className="space-y-1.5 rounded-lg border border-border/70 bg-card/70 px-2.5 py-2 font-mono text-xs"
                >
                  <div className="truncate font-medium text-foreground" title={current.model_spec}>
                    {shortModel(current.model_spec)}
                  </div>
                  <div className="text-muted-foreground">
                    {current.sandbox} ·{" "}
                    {PERMISSION_MODE_META[resolvePermissionMode(current)].shortLabel}
                  </div>
                  <div className="flex items-center justify-between text-muted-foreground">
                    <span>
                      Context {formatTokens(ctxUsed)}
                      {ctxWin > 0 ? ` / ${formatTokens(ctxWin)} (${pct}%)` : ""}
                    </span>
                    <span>
                      {compactions} {compactions === 1 ? "compact" : "compacts"}
                    </span>
                  </div>
                  {ctxWin > 0 && (
                    <div
                      role="progressbar"
                      aria-label="Context gauge"
                      aria-valuenow={pct}
                      aria-valuemin={0}
                      aria-valuemax={100}
                      className="h-1.5 w-full overflow-hidden rounded-full bg-muted"
                    >
                      <div
                        className={cn(
                          "h-full rounded-full transition-all",
                          pct >= 80 ? "bg-destructive" : pct >= 60 ? "bg-amber-500" : "bg-primary",
                        )}
                        style={{ width: `${pct}%` }}
                      />
                    </div>
                  )}
                </div>
              );
            })()}
            <Button
              variant="ghost"
              size="sm"
              type="button"
              data-testid="sidebar-settings-toggle"
              aria-expanded={sidebarSettingsOpen}
              onClick={toggleSidebarSettings}
              className="h-7 w-full justify-start gap-2 px-2 text-xs font-medium text-muted-foreground hover:bg-sidebar-accent hover:text-foreground"
            >
              <Settings2 className="size-3.5 shrink-0" />
              <span>Settings</span>
              <ChevronRight
                className={cn(
                  "ml-auto size-3.5 shrink-0 transition-transform",
                  sidebarSettingsOpen && "rotate-90",
                )}
              />
            </Button>
            {sidebarSettingsOpen && (
              <div data-testid="sidebar-settings-panel" className="space-y-2 pt-1">
                <div className="flex items-center justify-between gap-2">
                  <span className="flex items-center gap-1.5 text-xs font-medium text-muted-foreground">
                    <Terminal className="size-3" /> Sandbox
                  </span>
                  <div role="group" aria-label="Sandbox" className="flex rounded-lg bg-muted p-0.5">
                    {SANDBOXES.map((value) => (
                      <Button
                        variant="ghost"
                        key={value}
                        type="button"
                        aria-pressed={sandbox === value}
                        onClick={() => store.setSandbox(value)}
                        className={cn(
                          "h-6 rounded-md px-2.5 py-0.5 font-mono text-xs capitalize",
                          sandbox === value
                            ? "bg-card text-foreground shadow-xs hover:bg-card"
                            : "text-muted-foreground hover:bg-transparent hover:text-foreground",
                        )}
                      >
                        {value}
                      </Button>
                    ))}
                  </div>
                </div>
                <div className="space-y-1.5">
                  <span className="text-xs font-medium text-muted-foreground">
                    Default Permissions <span className="text-xs opacity-70">(new)</span>
                  </span>
                  <div
                    role="group"
                    aria-label="Default permission mode"
                    className="flex rounded-lg bg-muted p-0.5"
                  >
                    {(allowApiAutoApprove
                      ? (["supervised", "auto_edits", "full_access"] as const)
                      : (["supervised", "auto_edits"] as const)
                    ).map((value: PermissionMode) => (
                      <Button
                        variant="ghost"
                        key={value}
                        type="button"
                        aria-pressed={permissionMode === value}
                        onClick={() => store.setDefaultPermissionMode(value)}
                        className={cn(
                          "h-6 flex-1 rounded-md px-1.5 py-0.5 font-mono text-xs",
                          permissionMode === value
                            ? "bg-card text-foreground shadow-xs hover:bg-card"
                            : "text-muted-foreground hover:bg-transparent hover:text-foreground",
                        )}
                      >
                        {value === "supervised" ? "Ask" : value === "auto_edits" ? "Edits" : "Full"}
                      </Button>
                    ))}
                  </div>
                </div>
                <label
                  className={cn(
                    "flex items-center justify-between gap-2",
                    sandbox === "docker" && "opacity-60",
                  )}
                  title={
                    sandbox === "docker"
                      ? "Worktrees aren't supported with Docker yet; switch sandbox to local."
                      : "Starts from HEAD (no uncommitted changes or gitignored files like .env, node_modules, or .venv)."
                  }
                >
                  <span className="flex items-center gap-1.5 text-xs font-medium text-muted-foreground">
                    <GitBranch className="size-3" /> Worktree{" "}
                    <span className="text-xs opacity-70">(new)</span>
                  </span>
                  <Switch
                    checked={sandbox === "docker" ? false : useWorktree}
                    disabled={sandbox === "docker"}
                    onCheckedChange={(v) => store.setUseWorktree(v)}
                    aria-label="Isolated Worktree (new sessions)"
                  />
                </label>
                <label
                  className="flex items-center justify-between gap-2"
                  title="Applies to new sessions"
                >
                  <span className="text-xs font-medium text-muted-foreground">
                    Trace Summaries <span className="text-xs opacity-70">(new)</span>
                  </span>
                  <Switch
                    checked={traceSummaries}
                    onCheckedChange={(v) => store.setTraceSummaries(v)}
                    aria-label="Trace Summaries (new sessions)"
                  />
                </label>
                <div>
                  <Button
                    variant="outline"
                    size="sm"
                    type="button"
                    onClick={() => setSettingsOpen(true)}
                    className="mb-2 h-8 w-full justify-start gap-2 text-xs"
                  >
                    <KeyRound className="size-3.5 text-muted-foreground" /> Provider Keys
                  </Button>
                  <p className="mb-1.5 text-xs font-medium text-muted-foreground">Appearance</p>
                  <ThemeToggle />
                </div>
              </div>
            )}
          </div>
        )}
      </div>
      {inDesktopApp && (
        <div
          data-testid="desktop-updates-footer"
          className={cn(
            "shrink-0 border-t border-sidebar-border",
            collapsed ? "px-2 py-2" : "px-3.5 py-2",
          )}
        >
          {collapsed ? (
            <Button
              asChild
              variant="ghost"
              size="icon"
              className="mx-auto flex size-8 text-muted-foreground hover:text-foreground"
            >
              <a
                href="mel-action://check-for-updates"
                title="Check for updates"
                aria-label="Check for updates"
              >
                <RefreshCw className="size-4" />
              </a>
            </Button>
          ) : (
            <Button
              asChild
              variant="outline"
              size="sm"
              className="h-8 w-full justify-start gap-2 text-xs"
            >
              <a href="mel-action://check-for-updates">
                <RefreshCw className="size-3.5 text-muted-foreground" /> Check for updates
              </a>
            </Button>
          )}
        </div>
      )}
      <SettingsModal open={settingsOpen} onOpenChange={setSettingsOpen} />
    </aside>
  );
}
