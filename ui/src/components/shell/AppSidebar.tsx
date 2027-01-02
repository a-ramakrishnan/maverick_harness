import { Link, useLocation, useNavigate } from "@tanstack/react-router";
import {
  ArrowLeft,
  ExternalLink,
  Folder,
  PanelLeft,
  Pencil,
  Plus,
  Settings,
  Terminal,
  Trash2,
} from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";

import { MAX_SESSION_TITLE_LEN, type SessionInfo } from "@/api/client";
import { AgentTag, StatusDot, Tag } from "@/components/common/Tag";
import { Button } from "@/components/ui/button";
import { shortModel } from "@/lib/harness/models";
import { cn } from "@/lib/utils";
import {
  normalizeSettingsSection,
  SETTINGS_SECTIONS,
  type SettingsSection,
} from "@/lib/harness/settingsSections";
import { useHarnessState, useHarnessStore } from "@/store/harness-store";
import { Logo } from "./Logo";

const DEVELOPER_PATHS = new Set(["/swarm", "/evals", "/traces", "/telemetry"]);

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
  const { sessions, terminalSessions = [], lastChatSearch, connectionError } = useHarnessState();
  const location = useLocation();
  const navigate = useNavigate();
  const [collapsed, setCollapsed] = useState(false);
  const [confirmDeleteId, setConfirmDeleteId] = useState<string | null>(null);
  const [renamingId, setRenamingId] = useState<string | null>(null);
  const [renameDraft, setRenameDraft] = useState("");
  const renameInputRef = useRef<HTMLInputElement>(null);
  const renameHandledRef = useRef(false);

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

  const isSettingsMode =
    location.pathname === "/settings" || DEVELOPER_PATHS.has(location.pathname);
  const onChat = location.pathname === "/";
  const searchObj = location.search as {
    session?: string;
    new?: boolean;
    section?: SettingsSection;
  };
  const isNewChatView = onChat && Boolean(searchObj.new);
  const activeSession =
    onChat && !isNewChatView ? (searchObj.session ?? sessions[0]?.session_id) : undefined;
  const activeSettingsSection: SettingsSection = DEVELOPER_PATHS.has(location.pathname)
    ? "developer"
    : normalizeSettingsSection(searchObj.section);
  const sessionGroups = useMemo(() => groupSessionsByProject(sessions), [sessions]);

  const handleBackToChat = () => {
    const targetSearch = lastChatSearch ?? {};
    void navigate({ to: "/", search: targetSearch });
  };

  if (isSettingsMode) {
    return (
      <aside
        aria-label="Settings navigation"
        className={cn(
          "flex h-full shrink-0 flex-col overflow-hidden border-r border-sidebar-border bg-sidebar transition-[width] duration-200 motion-reduce:transition-none",
          collapsed ? "w-14" : "w-60",
        )}
      >
        <div
          className={cn(
            "flex shrink-0 items-center gap-2 px-3 py-2.5",
            collapsed && "flex-col px-2",
          )}
        >
          <Button
            type="button"
            variant="ghost"
            size={collapsed ? "icon" : "sm"}
            onClick={handleBackToChat}
            aria-label="Back to chat"
            title="Back to chat"
            data-testid="settings-back-button"
            className={cn(
              "text-xs font-medium text-muted-foreground hover:bg-sidebar-accent hover:text-foreground",
              collapsed ? "size-8" : "h-8 gap-1.5 px-2",
            )}
          >
            <ArrowLeft className="size-4 shrink-0" />
            {!collapsed && <span>Back</span>}
          </Button>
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

        {!collapsed && (
          <nav
            aria-label="Settings sections"
            className="flex min-h-0 flex-1 flex-col gap-0.5 overflow-y-auto px-3 py-1"
          >
            {SETTINGS_SECTIONS.map((sec) => {
              const active = activeSettingsSection === sec.id;
              return (
                <Link
                  key={sec.id}
                  to="/settings"
                  search={{ section: sec.id }}
                  aria-current={active ? "page" : undefined}
                  className={cn(
                    "flex items-center rounded-md px-3 py-2 text-xs font-medium transition-colors",
                    active
                      ? "bg-card text-foreground shadow-xs ring-1 ring-border/70"
                      : "text-muted-foreground hover:bg-sidebar-accent hover:text-foreground",
                  )}
                >
                  {sec.label}
                </Link>
              );
            })}
          </nav>
        )}
      </aside>
    );
  }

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

      {!collapsed && connectionError && (
        <div className="mx-3 mb-2 shrink-0 rounded-md border border-destructive/30 bg-destructive/10 px-2.5 py-1.5 text-xs text-destructive">
          <p role="alert" className="font-mono leading-snug">
            {connectionError}
          </p>
          <Link
            to="/settings"
            search={{ section: "advanced" }}
            className="mt-1 inline-block text-xs underline underline-offset-2"
          >
            Open Advanced settings
          </Link>
        </div>
      )}

      {collapsed ? (
        <div className="flex flex-1 flex-col items-center gap-2 pt-2">
          <Button
            variant="ghost"
            size="icon"
            type="button"
            title="New Session"
            aria-label="New Session"
            onClick={() => {
              void navigate({ to: "/", search: { new: true } });
            }}
            className="size-8 text-muted-foreground hover:text-foreground"
          >
            <Plus className="size-4" />
          </Button>
        </div>
      ) : (
        <div
          data-testid="sidebar-scroll-body"
          className="flex min-h-0 flex-1 flex-col overflow-y-auto"
        >
          <div
            data-testid="sidebar-sessions-section"
            className="flex min-h-[236px] flex-1 flex-col overflow-hidden"
          >
            <div className="shrink-0 px-3 pb-2">
              <Button
                variant="outline"
                type="button"
                onClick={() => {
                  void navigate({ to: "/", search: { new: true } });
                }}
                className={cn(
                  "h-8 w-full justify-start gap-2 border-dashed bg-transparent px-3 text-xs text-muted-foreground hover:border-primary/50 hover:bg-primary/5 hover:text-primary",
                  isNewChatView && "border-primary/60 bg-primary/5 text-primary",
                )}
              >
                <Plus className="size-3.5" /> New Session
              </Button>
            </div>

            <div
              aria-label="Sessions grouped by project"
              className="min-h-0 flex-1 space-y-2.5 overflow-y-auto px-3 pb-2"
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
          </div>

          {terminalSessions.length > 0 && (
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
              <ul className="max-h-40 space-y-1.5 overflow-y-auto px-3">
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
        </div>
      )}

      <div
        data-testid="sidebar-settings-footer"
        className={cn(
          "shrink-0 border-t border-sidebar-border",
          collapsed ? "px-2 py-2" : "px-3 py-2",
        )}
      >
        {collapsed ? (
          <Button
            asChild
            variant="ghost"
            size="icon"
            className="mx-auto flex size-8 text-muted-foreground hover:text-foreground"
          >
            <Link
              to="/settings"
              search={{ section: "general" }}
              data-testid="sidebar-settings-link"
              title="Settings"
              aria-label="Settings"
            >
              <Settings className="size-4" />
            </Link>
          </Button>
        ) : (
          <Button
            asChild
            variant="ghost"
            size="sm"
            className="h-8 w-full justify-start gap-2 px-2.5 text-xs font-medium text-muted-foreground hover:bg-sidebar-accent hover:text-foreground"
          >
            <Link
              to="/settings"
              search={{ section: "general" }}
              data-testid="sidebar-settings-link"
            >
              <Settings className="size-3.5 shrink-0" />
              <span>Settings</span>
            </Link>
          </Button>
        )}
      </div>
    </aside>
  );
}
