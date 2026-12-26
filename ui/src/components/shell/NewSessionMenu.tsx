import { AlertTriangle, Folder, FolderOpen, GitBranch, Loader2, Plus } from "lucide-react";
import { useState } from "react";

import {
  extractApiErrorMessage,
  pickWorkspaceFolder,
  type SessionInfo,
  type WorkspaceEntry,
} from "@/api/client";
import { Button } from "@/components/ui/button";
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover";
import { cn } from "@/lib/utils";
import { useHarnessState, useHarnessStore } from "@/store/harness-store";

function shortPathDisplay(fullPath: string): string {
  const parts = fullPath.split("/").filter(Boolean);
  if (parts.length <= 2) return fullPath;
  return `…/${parts.slice(-2).join("/")}`;
}

export function NewSessionMenu({ onCreated }: { onCreated: (info: SessionInfo) => void }) {
  const store = useHarnessStore();
  const {
    sandbox,
    useWorktree,
    currentWorkspace,
    recentWorkspaces = [],
    workspacePickerSupported,
  } = useHarnessState();

  const [open, setOpen] = useState(false);
  const [picking, setPicking] = useState(false);
  const [creatingPath, setCreatingPath] = useState<string | null>(null);
  const [menuError, setMenuError] = useState<string | null>(null);
  const [worktreeConflict, setWorktreeConflict] = useState<WorkspaceEntry | null>(null);

  const worktreeActive = sandbox !== "docker" && useWorktree;
  const busy = picking || creatingPath !== null;

  const handleOpenChange = (next: boolean) => {
    setOpen(next);
    if (next) {
      setMenuError(null);
      setWorktreeConflict(null);
      void store.refreshWorkspaces?.();
    }
  };

  const startInFolder = async (
    entry: WorkspaceEntry | null,
    opts?: { disableWorktree?: boolean },
  ) => {
    setMenuError(null);
    setWorktreeConflict(null);

    const disableWorktree = Boolean(opts?.disableWorktree);
    if (entry && worktreeActive && !disableWorktree && !entry.is_git_repo) {
      setWorktreeConflict(entry);
      return;
    }

    const pathKey = entry?.path ?? "__default__";
    setCreatingPath(pathKey);
    try {
      if (disableWorktree) {
        store.setUseWorktree(false);
      }
      const info = await store.createSession({
        ...(entry ? { workspace_root: entry.path } : {}),
        ...(disableWorktree ? { use_worktree: false } : {}),
        throwOnError: true,
      });
      if (info) {
        setOpen(false);
        setMenuError(null);
        setWorktreeConflict(null);
        onCreated(info);
      }
    } catch (error) {
      const msg = extractApiErrorMessage(error, "Could not start session in that folder.");
      setMenuError(msg);
      // Keep the menu open so the user sees why it was refused and can pick another folder.
    } finally {
      setCreatingPath(null);
    }
  };

  const handleChooseFolder = async () => {
    setMenuError(null);
    setWorktreeConflict(null);
    setPicking(true);
    try {
      const res = await pickWorkspaceFolder(currentWorkspace?.path);
      if (res.cancelled || !res.path || !res.workspace) {
        // Cancel changes nothing and keeps the menu open.
        return;
      }
      if (worktreeActive && !res.workspace.is_git_repo) {
        setWorktreeConflict(res.workspace);
        return;
      }
      await startInFolder(res.workspace);
    } catch (error) {
      const msg = extractApiErrorMessage(error, "Could not open folder picker.");
      setMenuError(msg);
    } finally {
      setPicking(false);
    }
  };

  const renderFolderRow = (entry: WorkspaceEntry, labelPrefix?: string) => {
    const isNonGitWithWorktree = worktreeActive && !entry.is_git_repo;
    const isRowBusy = creatingPath === entry.path;
    return (
      <button
        key={entry.path}
        type="button"
        disabled={busy}
        onClick={() => void startInFolder(entry)}
        title={entry.path}
        className={cn(
          "flex w-full items-start gap-2 rounded-md px-2.5 py-2 text-left text-xs transition-colors hover:bg-accent disabled:opacity-60",
          isNonGitWithWorktree && "text-muted-foreground",
        )}
      >
        {isRowBusy ? (
          <Loader2 className="mt-0.5 size-3.5 shrink-0 animate-spin text-primary" />
        ) : (
          <Folder className="mt-0.5 size-3.5 shrink-0 text-muted-foreground" />
        )}
        <span className="min-w-0 flex-1">
          <span className="flex items-center gap-1.5">
            <span className="truncate font-medium text-foreground">{entry.name}</span>
            {labelPrefix && (
              <span className="shrink-0 rounded bg-muted px-1 py-0.2 font-mono text-[9px] text-muted-foreground">
                {labelPrefix}
              </span>
            )}
            {entry.is_git_repo ? (
              <GitBranch
                className="ml-auto size-3 shrink-0 text-muted-foreground/70"
                aria-label="Git repository"
              />
            ) : worktreeActive ? (
              <span className="ml-auto shrink-0 font-mono text-[9px] text-amber-600 dark:text-amber-400">
                no git
              </span>
            ) : null}
          </span>
          <span className="block truncate font-mono text-[10px] text-muted-foreground">
            {shortPathDisplay(entry.path)}
          </span>
        </span>
      </button>
    );
  };

  return (
    <Popover open={open} onOpenChange={handleOpenChange}>
      <PopoverTrigger asChild>
        <Button
          variant="outline"
          type="button"
          aria-haspopup="dialog"
          aria-expanded={open}
          className="mt-2 h-9 w-full justify-start gap-2 border-dashed bg-transparent px-3 text-xs text-muted-foreground hover:border-primary/50 hover:bg-primary/5 hover:text-primary"
        >
          <Plus className="size-3.5" /> New Session
        </Button>
      </PopoverTrigger>
      <PopoverContent
        align="start"
        side="bottom"
        className="w-72 p-2"
        aria-label="Choose a folder for new session"
      >
        <div className="space-y-2">
          <div>
            <p className="px-2 pb-1 font-mono text-[10px] font-medium tracking-wider text-muted-foreground uppercase">
              Current folder
            </p>
            {currentWorkspace ? (
              renderFolderRow(currentWorkspace, "current")
            ) : (
              <button
                type="button"
                disabled={busy}
                onClick={() => void startInFolder(null)}
                className="flex w-full items-center gap-2 rounded-md px-2.5 py-2 text-left text-xs transition-colors hover:bg-accent disabled:opacity-60"
              >
                <Folder className="size-3.5 shrink-0 text-muted-foreground" />
                <span className="font-medium text-foreground">Default workspace</span>
              </button>
            )}
          </div>

          {recentWorkspaces.length > 0 && (
            <div className="border-t border-border/70 pt-2">
              <p className="px-2 pb-1 font-mono text-[10px] font-medium tracking-wider text-muted-foreground uppercase">
                Recent folders
              </p>
              <div className="max-h-48 space-y-0.5 overflow-y-auto">
                {recentWorkspaces.map((entry) => renderFolderRow(entry))}
              </div>
            </div>
          )}

          {workspacePickerSupported !== false && (
            <div className="border-t border-border/70 pt-2">
              <button
                type="button"
                disabled={busy}
                onClick={() => void handleChooseFolder()}
                className="flex w-full items-center gap-2 rounded-md px-2.5 py-2 text-left text-xs font-medium text-primary transition-colors hover:bg-primary/10 disabled:opacity-60"
              >
                {picking ? (
                  <Loader2 className="size-3.5 shrink-0 animate-spin" />
                ) : (
                  <FolderOpen className="size-3.5 shrink-0" />
                )}
                <span>{picking ? "Waiting for folder window…" : "Choose folder…"}</span>
              </button>
            </div>
          )}

          {worktreeConflict && (
            <div
              role="alert"
              className="space-y-2 rounded-md border border-amber-500/40 bg-amber-500/10 p-2.5 text-[11px] leading-snug text-foreground"
            >
              <p className="flex items-start gap-1.5">
                <AlertTriangle className="mt-0.5 size-3.5 shrink-0 text-amber-600 dark:text-amber-400" />
                <span>
                  Worktree is on, but{" "}
                  <span className="font-mono font-medium">{worktreeConflict.name}</span> is not a
                  Git project. Turn off Worktree to start a chat here, or choose a Git repository.
                </span>
              </p>
              <Button
                type="button"
                size="sm"
                variant="outline"
                disabled={busy}
                onClick={() => void startInFolder(worktreeConflict, { disableWorktree: true })}
                className="h-7 w-full text-[11px]"
              >
                Turn off Worktree &amp; start here
              </Button>
            </div>
          )}

          {menuError && (
            <div
              role="alert"
              className="rounded-md border border-destructive/35 bg-destructive/10 p-2.5 text-[11px] leading-snug text-destructive"
            >
              {menuError}
            </div>
          )}
        </div>
      </PopoverContent>
    </Popover>
  );
}
