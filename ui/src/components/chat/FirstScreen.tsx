import {
  AlertTriangle,
  Check,
  ChevronDown,
  Folder,
  FolderOpen,
  GitBranch,
  Loader2,
  MessageSquare,
} from "lucide-react";
import { useEffect, useMemo, useRef, useState, type FormEvent } from "react";

import {
  extractApiErrorMessage,
  getNewChatDefaultModel,
  inspectWorkspaceFolder,
  pickWorkspaceFolder,
  type AgentName,
  type PermissionMode,
  type WorkspaceEntry,
} from "@/api/client";
import { Composer } from "@/components/chat/Composer";
import type { MonoOption } from "@/components/common/MonoSelect";
import { Button } from "@/components/ui/button";
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover";
import { AGENTS } from "@/lib/harness/models";
import { cn } from "@/lib/utils";
import {
  emptyFirstScreenDraft,
  useHarnessState,
  useHarnessStore,
  type FirstScreenDraft,
  type FirstScreenFolderChoice,
} from "@/store/harness-store";

function shortPathDisplay(fullPath: string): string {
  const parts = fullPath.split("/").filter(Boolean);
  if (parts.length <= 2) return fullPath;
  return `…/${parts.slice(-2).join("/")}`;
}

export function FirstScreen({
  initialFolder,
  onCreatedAndSent,
}: {
  initialFolder?: WorkspaceEntry | null | undefined;
  onCreatedAndSent: (sessionId: string) => void;
}) {
  const store = useHarnessStore();
  const state = useHarnessState();

  // Persist first-screen text & choices in the store across chat switches; fall back to
  // local React state only in unit tests that pass a minimal mock store without draft helpers.
  const [localDraft, setLocalDraft] = useState<FirstScreenDraft>(() => emptyFirstScreenDraft());
  const hasStoreDraft = typeof store.updateFirstScreenDraft === "function";
  const savedDraft: FirstScreenDraft = hasStoreDraft
    ? (state.firstScreenDraft ?? emptyFirstScreenDraft())
    : localDraft;

  const patchDraft = (patch: Partial<FirstScreenDraft>) => {
    if (hasStoreDraft) {
      store.updateFirstScreenDraft(patch);
    } else {
      setLocalDraft((prev) => ({ ...prev, ...patch }));
    }
  };

  const resetDraft = () => {
    if (typeof store.clearFirstScreenDraft === "function") {
      store.clearFirstScreenDraft();
    } else {
      setLocalDraft(emptyFirstScreenDraft());
    }
  };

  const knownFolders = useMemo(() => {
    const out: WorkspaceEntry[] = [];
    const seen = new Set<string>();
    const push = (entry: WorkspaceEntry | null | undefined) => {
      if (!entry || !entry.path || seen.has(entry.path)) return;
      seen.add(entry.path);
      out.push(entry);
    };
    push(initialFolder);
    push(state.currentWorkspace);
    for (const w of state.recentWorkspaces ?? []) push(w);
    return out;
  }, [initialFolder, state.currentWorkspace, state.recentWorkspaces]);

  // Derive defaults from the loaded store values unless the user has explicitly changed them.
  const defaultFolderChoice: FirstScreenFolderChoice = useMemo(() => {
    const first = initialFolder ?? state.currentWorkspace;
    if (first && first.path) {
      return {
        kind: "folder",
        path: first.path,
        name: first.name,
        isGitRepo: first.is_git_repo,
      };
    }
    return { kind: "none" };
  }, [initialFolder, state.currentWorkspace]);

  const folderChoice: FirstScreenFolderChoice = savedDraft.folderTouched
    ? (savedDraft.folderChoice ?? { kind: "none" })
    : defaultFolderChoice;

  const useWorktree: boolean =
    state.sandbox === "docker"
      ? false
      : savedDraft.worktreeTouched
        ? savedDraft.useWorktree
        : Boolean(state.useWorktree);

  const agentName: AgentName = savedDraft.agentName || "build";
  const [resolvedDefaultModel, setResolvedDefaultModel] = useState<string>("");
  const selectedFolderPath = folderChoice.kind === "folder" ? folderChoice.path : "";
  const settingsDefaultModel = state.userSettings?.default_model ?? "";
  const roleModelsKey = JSON.stringify(
    state.settingsSnapshot?.role_models?.map((r) => [r.role, r.user_value, r.project_value]) ?? [],
  );

  // Keep the displayed model in sync with what the server will actually use for the
  // chosen folder and agent (agent worker/role -> project main -> Settings default -> --model -> user main -> auto).
  useEffect(() => {
    if (savedDraft.modelTouched && savedDraft.modelSpec) return;
    let cancelled = false;
    const reqOpts = {
      ...(selectedFolderPath ? { workspaceRoot: selectedFolderPath } : { noWorkspace: true }),
      agentName,
    };
    void getNewChatDefaultModel(reqOpts)
      .then((res) => {
        if (!cancelled && res && typeof res.model_spec === "string") {
          setResolvedDefaultModel(res.model_spec);
        }
      })
      .catch(() => {
        if (!cancelled) setResolvedDefaultModel("");
      });
    return () => {
      cancelled = true;
    };
  }, [
    selectedFolderPath,
    agentName,
    savedDraft.modelTouched,
    savedDraft.modelSpec,
    state.defaultModel,
    settingsDefaultModel,
    roleModelsKey,
  ]);

  const effectiveModel =
    (savedDraft.modelTouched && savedDraft.modelSpec
      ? savedDraft.modelSpec
      : resolvedDefaultModel || state.defaultModel) ||
    state.models[0] ||
    "";
  const defaultPermissionMode: PermissionMode =
    state.permissionMode === "full_access" && !state.allowApiAutoApprove
      ? "supervised"
      : state.permissionMode;
  const permissionMode: PermissionMode =
    savedDraft.permissionTouched && savedDraft.permissionMode
      ? savedDraft.permissionMode === "full_access" && !state.allowApiAutoApprove
        ? "supervised"
        : savedDraft.permissionMode
      : defaultPermissionMode;
  const planMode = Boolean(savedDraft.planMode);
  const draft = savedDraft.draft;

  const [folderMenuOpen, setFolderMenuOpen] = useState(false);
  const [picking, setPicking] = useState(false);
  const [inspectingPath, setInspectingPath] = useState(false);
  const [manualPath, setManualPath] = useState("");
  const [folderError, setFolderError] = useState<string | null>(null);
  const [sendError, setSendError] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const submittingRef = useRef(false);

  const agentOptions = useMemo<MonoOption[]>(() => {
    return AGENTS.map((a) => ({ value: a.name, description: a.description }));
  }, []);

  const modelOptions = useMemo<MonoOption[]>(() => {
    const available = state.models;
    const base = available.length > 0 ? available : effectiveModel ? [effectiveModel] : [];
    const list =
      effectiveModel && !base.includes(effectiveModel) ? [effectiveModel, ...base] : base;
    return list.map((m) => ({ value: m }));
  }, [state.models, effectiveModel]);

  const showWorkModeToggle =
    folderChoice.kind === "folder" && folderChoice.isGitRepo && state.sandbox !== "docker";

  const handleFolderMenuOpenChange = (next: boolean) => {
    setFolderMenuOpen(next);
    if (next) {
      setFolderError(null);
      void store.refreshWorkspaces?.();
    }
  };

  const handlePickFolder = async () => {
    setFolderError(null);
    setPicking(true);
    try {
      const initialDir =
        folderChoice.kind === "folder" ? folderChoice.path : state.currentWorkspace?.path;
      const res = await pickWorkspaceFolder(initialDir);
      if (res.cancelled || !res.path) return;
      const name = res.workspace?.name || res.path.split("/").filter(Boolean).pop() || res.path;
      const isGit = res.workspace?.is_git_repo ?? false;
      patchDraft({
        folderChoice: { kind: "folder", path: res.path, name, isGitRepo: isGit },
        folderTouched: true,
        ...(isGit ? {} : { useWorktree: false, worktreeTouched: true }),
      });
      setFolderMenuOpen(false);
      setSendError(null);
    } catch (err) {
      setFolderError(extractApiErrorMessage(err, "Could not open folder picker."));
    } finally {
      setPicking(false);
    }
  };

  const handleManualPathSubmit = async (e: FormEvent) => {
    e.preventDefault();
    const trimmed = manualPath.trim();
    if (!trimmed || inspectingPath) return;
    setFolderError(null);
    setInspectingPath(true);
    try {
      // F264: ask the server to validate the typed path and report whether it is a Git repo
      // so Own copy is offered when appropriate.
      const res = await inspectWorkspaceFolder(trimmed);
      const ws = res.workspace;
      const isGit = Boolean(ws.is_git_repo);
      patchDraft({
        folderChoice: {
          kind: "folder",
          path: ws.path,
          name: ws.name || ws.path.split("/").filter(Boolean).pop() || ws.path,
          isGitRepo: isGit,
        },
        folderTouched: true,
        ...(isGit ? {} : { useWorktree: false, worktreeTouched: true }),
      });
      setManualPath("");
      setFolderMenuOpen(false);
      setSendError(null);
    } catch (err) {
      setFolderError(extractApiErrorMessage(err, "Could not use that folder."));
    } finally {
      setInspectingPath(false);
    }
  };

  const handleSend = () => {
    const cleaned = draft.trim();
    if (!cleaned || submittingRef.current) return;
    submittingRef.current = true;
    setSubmitting(true);
    setSendError(null);

    void (async () => {
      try {
        const isNoWorkspace = folderChoice.kind === "none";
        // Set plan_mode atomically in the create request so if plan mode fails,
        // no chat is created, nothing is sent, and the typed text stays.
        // Only send model_spec when the user explicitly picked a model on the first screen;
        // otherwise let the server resolve it fresh (project main -> Settings default -> --model -> user config main -> auto).
        const created = await store.createSession({
          agent_name: agentName,
          ...(savedDraft.modelTouched && savedDraft.modelSpec
            ? { model_spec: savedDraft.modelSpec }
            : {}),
          permission_mode: permissionMode,
          ...(planMode ? { plan_mode: true } : {}),
          ...(isNoWorkspace
            ? { no_workspace: true, use_worktree: false }
            : {
                workspace_root: folderChoice.path,
                use_worktree: showWorkModeToggle ? useWorktree : false,
              }),
          throwOnError: true,
        });
        if (!created) {
          setSendError("Could not start a new chat.");
          return;
        }
        resetDraft();
        onCreatedAndSent(created.session_id);
        store.sendPrompt(created.session_id, cleaned);
      } catch (err) {
        // Failure keeps the typed text and choices so nothing is lost.
        setSendError(extractApiErrorMessage(err, "Could not start chat."));
      } finally {
        submittingRef.current = false;
        setSubmitting(false);
      }
    })();
  };

  return (
    <div
      data-testid="first-screen"
      className="flex min-h-0 flex-1 flex-col items-center justify-center overflow-y-auto px-4 py-8 sm:px-7"
    >
      <div className="w-full max-w-3xl space-y-4">
        <div className="text-center">
          <h1 className="text-lg font-semibold tracking-tight text-foreground sm:text-xl">
            What would you like to work on?
          </h1>
          <p className="mt-1 text-xs text-muted-foreground">
            Send a message to start a chat. You can pick a project folder now or add one later.
          </p>
        </div>

        {sendError && (
          <div
            role="alert"
            className="flex items-start gap-2 rounded-lg border border-destructive/35 bg-destructive/10 px-3.5 py-2.5 text-xs text-destructive"
          >
            <AlertTriangle className="mt-0.5 size-4 shrink-0" />
            <span className="min-w-0 break-words">{sendError}</span>
          </div>
        )}

        <Composer
          value={draft}
          onChange={(next) => patchDraft({ draft: next })}
          onSend={handleSend}
          onStop={() => {}}
          busy={false}
          disabled={submitting}
          disabledReason="Starting chat…"
          model={effectiveModel}
          agentName={agentName}
          agentOptions={agentOptions}
          onChangeAgent={(next) => patchDraft({ agentName: next })}
          modelOptions={modelOptions}
          onChangeModel={(next) => patchDraft({ modelSpec: next, modelTouched: true })}
          permissionMode={permissionMode}
          allowApiAutoApprove={state.allowApiAutoApprove}
          onChangePermissionMode={(next) =>
            patchDraft({ permissionMode: next, permissionTouched: true })
          }
          planMode={planMode}
          planModeSupported={state.serverCapabilities?.plan_mode !== false}
          onTogglePlanMode={(next) => patchDraft({ planMode: next })}
          hasEvents={false}
        />

        {/* Below the message box: folder selector + Work in this folder / own copy */}
        <div className="flex flex-wrap items-center justify-center gap-2.5">
          <Popover open={folderMenuOpen} onOpenChange={handleFolderMenuOpenChange}>
            <PopoverTrigger asChild>
              <Button
                variant="outline"
                size="sm"
                type="button"
                disabled={submitting}
                aria-label="Project folder"
                aria-haspopup="dialog"
                aria-expanded={folderMenuOpen}
                className="h-8 max-w-full gap-1.5 px-3 text-xs font-medium"
              >
                {folderChoice.kind === "folder" ? (
                  <>
                    <Folder className="size-3.5 shrink-0 text-muted-foreground" />
                    <span className="max-w-[24ch] truncate font-mono">{folderChoice.name}</span>
                  </>
                ) : (
                  <>
                    <MessageSquare className="size-3.5 shrink-0 text-muted-foreground" />
                    <span>No folder yet</span>
                  </>
                )}
                <ChevronDown className="size-3.5 shrink-0 text-muted-foreground" />
              </Button>
            </PopoverTrigger>
            <PopoverContent
              align="center"
              side="bottom"
              className="w-80 max-w-[calc(100vw-2rem)] p-2"
              aria-label="Choose a folder for this chat"
            >
              <div className="space-y-2">
                {knownFolders.length > 0 && (
                  <div className="space-y-0.5">
                    <p className="px-2 pb-0.5 font-mono text-xs font-medium tracking-wider text-muted-foreground uppercase">
                      Recent folders
                    </p>
                    <div className="max-h-44 space-y-0.5 overflow-y-auto">
                      {knownFolders.map((entry) => {
                        const selected =
                          folderChoice.kind === "folder" && folderChoice.path === entry.path;
                        return (
                          <button
                            key={entry.path}
                            type="button"
                            onClick={() => {
                              patchDraft({
                                folderChoice: {
                                  kind: "folder",
                                  path: entry.path,
                                  name: entry.name,
                                  isGitRepo: entry.is_git_repo,
                                },
                                folderTouched: true,
                                ...(entry.is_git_repo
                                  ? {}
                                  : { useWorktree: false, worktreeTouched: true }),
                              });
                              setFolderMenuOpen(false);
                              setSendError(null);
                            }}
                            title={entry.path}
                            className="flex w-full items-start gap-2 rounded-md px-2 py-1.5 text-left text-xs transition-colors hover:bg-accent"
                          >
                            <Folder className="mt-0.5 size-3.5 shrink-0 text-muted-foreground" />
                            <span className="min-w-0 flex-1">
                              <span className="flex items-center gap-1.5">
                                <span className="truncate font-medium text-foreground">
                                  {entry.name}
                                </span>
                                {entry.is_git_repo && (
                                  <GitBranch
                                    className="size-3 shrink-0 text-muted-foreground/70"
                                    aria-label="Git repository"
                                  />
                                )}
                                {selected && (
                                  <Check className="ml-auto size-3.5 shrink-0 text-primary" />
                                )}
                              </span>
                              <span className="block truncate font-mono text-xs text-muted-foreground">
                                {shortPathDisplay(entry.path)}
                              </span>
                            </span>
                          </button>
                        );
                      })}
                    </div>
                  </div>
                )}

                <div className="space-y-1 border-t border-border/70 pt-2">
                  {state.workspacePickerSupported ? (
                    <Button
                      variant="outline"
                      size="sm"
                      type="button"
                      disabled={picking}
                      onClick={() => void handlePickFolder()}
                      className="h-8 w-full justify-start gap-2 text-xs"
                    >
                      {picking ? (
                        <Loader2 className="size-3.5 animate-spin" />
                      ) : (
                        <FolderOpen className="size-3.5" />
                      )}
                      <span>Choose folder…</span>
                    </Button>
                  ) : (
                    <form onSubmit={(e) => void handleManualPathSubmit(e)} className="flex gap-1.5">
                      <input
                        type="text"
                        aria-label="Folder path"
                        value={manualPath}
                        onChange={(e) => setManualPath(e.target.value)}
                        placeholder="/path/to/project"
                        disabled={inspectingPath}
                        className="min-w-0 flex-1 rounded-md border border-border bg-background px-2 py-1 font-mono text-xs text-foreground placeholder:text-muted-foreground focus:border-primary focus:outline-none"
                      />
                      <Button
                        variant="outline"
                        size="sm"
                        type="submit"
                        disabled={inspectingPath || !manualPath.trim()}
                        className="h-7 px-2.5 text-xs"
                      >
                        {inspectingPath ? <Loader2 className="size-3 animate-spin" /> : "Use"}
                      </Button>
                    </form>
                  )}

                  <button
                    type="button"
                    onClick={() => {
                      patchDraft({
                        folderChoice: { kind: "none" },
                        folderTouched: true,
                        useWorktree: false,
                        worktreeTouched: true,
                      });
                      setFolderMenuOpen(false);
                      setSendError(null);
                    }}
                    className="flex w-full items-center gap-2 rounded-md px-2.5 py-1.5 text-left text-xs text-foreground transition-colors hover:bg-accent"
                  >
                    <MessageSquare className="size-3.5 shrink-0 text-muted-foreground" />
                    <span className="flex-1">No folder yet</span>
                    {folderChoice.kind === "none" && (
                      <Check className="size-3.5 shrink-0 text-primary" />
                    )}
                  </button>
                </div>

                {folderError && (
                  <div
                    role="alert"
                    className="flex items-start gap-1.5 rounded-md border border-destructive/35 bg-destructive/10 px-2.5 py-2 text-xs text-destructive"
                  >
                    <AlertTriangle className="mt-0.5 size-3.5 shrink-0" />
                    <span className="min-w-0 break-words">{folderError}</span>
                  </div>
                )}
              </div>
            </PopoverContent>
          </Popover>

          {showWorkModeToggle && (
            <div
              role="group"
              aria-label="Folder mode"
              className="inline-flex items-center rounded-md border border-border/80 bg-muted/40 p-0.5"
            >
              <button
                type="button"
                disabled={submitting}
                aria-pressed={!useWorktree}
                onClick={() => patchDraft({ useWorktree: false, worktreeTouched: true })}
                className={cn(
                  "rounded px-2.5 py-1 text-xs font-medium transition-colors",
                  !useWorktree
                    ? "bg-card text-foreground shadow-xs"
                    : "text-muted-foreground hover:text-foreground",
                )}
              >
                Work in this folder
              </button>
              <button
                type="button"
                disabled={submitting}
                aria-pressed={useWorktree}
                onClick={() => patchDraft({ useWorktree: true, worktreeTouched: true })}
                className={cn(
                  "rounded px-2.5 py-1 text-xs font-medium transition-colors",
                  useWorktree
                    ? "bg-card text-foreground shadow-xs"
                    : "text-muted-foreground hover:text-foreground",
                )}
              >
                Own copy
              </button>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
