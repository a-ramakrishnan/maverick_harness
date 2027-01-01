import { AlertTriangle, Folder, FolderOpen, GitBranch, Loader2 } from "lucide-react";
import { useMemo, useState, type FormEvent } from "react";

import {
  extractApiErrorMessage,
  pickWorkspaceFolder,
  type Sandbox,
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

export function AttachFolderPopover({
  sessionId,
  sandbox,
  disabled = false,
  buttonLabel = "Choose folder",
  buttonVariant = "outline",
  buttonSize = "sm",
  buttonClassName,
  align = "start",
  compactLabelOnMobile = false,
}: {
  sessionId: string;
  sandbox: Sandbox;
  disabled?: boolean | undefined;
  buttonLabel?: string | undefined;
  buttonVariant?: "outline" | "default" | "secondary" | "ghost" | undefined;
  buttonSize?: "sm" | "default" | undefined;
  buttonClassName?: string | undefined;
  align?: "start" | "center" | "end" | undefined;
  compactLabelOnMobile?: boolean | undefined;
}) {
  const store = useHarnessStore();
  const { currentWorkspace, recentWorkspaces = [], workspacePickerSupported } = useHarnessState();

  const [open, setOpen] = useState(false);
  const [picking, setPicking] = useState(false);
  const [attachingPath, setAttachingPath] = useState<string | null>(null);
  const [manualPath, setManualPath] = useState("");
  const [useWorktree, setUseWorktree] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const busy = picking || attachingPath !== null;
  const worktreeSupported = sandbox !== "docker";

  const recentEntries = useMemo(() => {
    const out: WorkspaceEntry[] = [];
    const seen = new Set<string>();
    if (currentWorkspace) {
      seen.add(currentWorkspace.path);
      out.push(currentWorkspace);
    }
    for (const entry of recentWorkspaces) {
      if (seen.has(entry.path)) continue;
      seen.add(entry.path);
      out.push(entry);
    }
    return out;
  }, [currentWorkspace, recentWorkspaces]);

  const handleOpenChange = (next: boolean) => {
    if (disabled && next) return;
    setOpen(next);
    if (next) {
      setError(null);
      void store.refreshWorkspaces?.();
    }
  };

  const attachFolder = async (folderPath: string, isGitRepo?: boolean) => {
    setError(null);
    const applyWorktree = worktreeSupported && useWorktree && isGitRepo !== false;
    setAttachingPath(folderPath);
    try {
      const updated = await store.attachWorkspace(sessionId, {
        workspace_root: folderPath,
        use_worktree: applyWorktree,
        throwOnError: true,
      });
      if (updated) {
        setOpen(false);
        setManualPath("");
        setError(null);
      }
    } catch (err) {
      setError(extractApiErrorMessage(err, "Could not attach that folder."));
    } finally {
      setAttachingPath(null);
    }
  };

  const handleNativePick = async () => {
    setError(null);
    setPicking(true);
    try {
      const res = await pickWorkspaceFolder(currentWorkspace?.path);
      if (res.cancelled || !res.path) return;
      await attachFolder(res.path, res.workspace?.is_git_repo);
    } catch (err) {
      setError(extractApiErrorMessage(err, "Could not open folder picker."));
    } finally {
      setPicking(false);
    }
  };

  const handleManualSubmit = async (e: FormEvent) => {
    e.preventDefault();
    const trimmed = manualPath.trim();
    if (!trimmed || busy) return;
    await attachFolder(trimmed);
  };

  return (
    <Popover open={open} onOpenChange={handleOpenChange}>
      <PopoverTrigger asChild>
        <Button
          variant={buttonVariant}
          size={buttonSize}
          type="button"
          disabled={disabled}
          aria-label={buttonLabel}
          aria-haspopup="dialog"
          aria-expanded={open}
          title={
            disabled
              ? "Wait for Mel to finish before choosing a folder"
              : "Attach a project folder to this chat"
          }
          className={cn(
            compactLabelOnMobile
              ? "h-7 shrink-0 gap-1.5 px-2 text-xs sm:px-2.5"
              : "h-7 gap-1.5 px-2.5 text-xs",
            buttonClassName,
          )}
        >
          <FolderOpen className="size-3.5 shrink-0" />
          <span className={compactLabelOnMobile ? "hidden sm:inline" : undefined}>
            {buttonLabel}
          </span>
        </Button>
      </PopoverTrigger>
      <PopoverContent
        align={align}
        side="bottom"
        className="w-80 max-w-[calc(100vw-2rem)] p-2.5"
        aria-label="Choose a folder for this chat"
      >
        <div className="space-y-2.5">
          <div>
            <p className="text-xs font-medium text-foreground">Attach a folder to this chat</p>
            <p className="mt-0.5 text-xs text-muted-foreground">
              The folder is chosen once for this chat. Project tools and checks will ask for
              approval as usual.
            </p>
          </div>

          {worktreeSupported && (
            <div
              role="group"
              aria-label="How to work in Git folders"
              className="grid grid-cols-2 gap-1 rounded-md border border-border/80 bg-muted/40 p-0.5"
            >
              <button
                type="button"
                aria-pressed={!useWorktree}
                onClick={() => setUseWorktree(false)}
                className={cn(
                  "rounded px-2 py-1 text-xs font-medium transition-colors",
                  !useWorktree
                    ? "bg-card text-foreground shadow-xs"
                    : "text-muted-foreground hover:text-foreground",
                )}
              >
                Work in this folder
              </button>
              <button
                type="button"
                aria-pressed={useWorktree}
                onClick={() => setUseWorktree(true)}
                className={cn(
                  "rounded px-2 py-1 text-xs font-medium transition-colors",
                  useWorktree
                    ? "bg-card text-foreground shadow-xs"
                    : "text-muted-foreground hover:text-foreground",
                )}
              >
                Own copy
              </button>
            </div>
          )}

          {recentEntries.length > 0 && (
            <div className="space-y-0.5">
              <p className="px-1.5 pb-0.5 font-mono text-xs font-medium tracking-wider text-muted-foreground uppercase">
                Recent folders
              </p>
              <div className="max-h-44 space-y-0.5 overflow-y-auto">
                {recentEntries.map((entry) => {
                  const rowBusy = attachingPath === entry.path;
                  return (
                    <button
                      key={entry.path}
                      type="button"
                      disabled={busy}
                      onClick={() => void attachFolder(entry.path, entry.is_git_repo)}
                      title={entry.path}
                      className="flex w-full items-start gap-2 rounded-md px-2 py-1.5 text-left text-xs transition-colors hover:bg-accent disabled:opacity-60"
                    >
                      {rowBusy ? (
                        <Loader2 className="mt-0.5 size-3.5 shrink-0 animate-spin text-primary" />
                      ) : (
                        <Folder className="mt-0.5 size-3.5 shrink-0 text-muted-foreground" />
                      )}
                      <span className="min-w-0 flex-1">
                        <span className="flex items-center gap-1.5">
                          <span className="truncate font-medium text-foreground">{entry.name}</span>
                          {entry.is_git_repo && (
                            <GitBranch
                              className="ml-auto size-3 shrink-0 text-muted-foreground/70"
                              aria-label="Git repository"
                            />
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

          <div className="border-t border-border/70 pt-2">
            {workspacePickerSupported ? (
              <Button
                variant="outline"
                size="sm"
                type="button"
                disabled={busy}
                onClick={() => void handleNativePick()}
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
              <form onSubmit={(e) => void handleManualSubmit(e)} className="flex gap-1.5">
                <input
                  type="text"
                  aria-label="Folder path"
                  value={manualPath}
                  onChange={(e) => setManualPath(e.target.value)}
                  placeholder="/path/to/project"
                  disabled={busy}
                  className="min-w-0 flex-1 rounded-md border border-border bg-background px-2 py-1 font-mono text-xs text-foreground placeholder:text-muted-foreground focus:border-primary focus:outline-none"
                />
                <Button
                  variant="outline"
                  size="sm"
                  type="submit"
                  disabled={busy || !manualPath.trim()}
                  className="h-7 px-2.5 text-xs"
                >
                  Attach
                </Button>
              </form>
            )}
          </div>

          {error && (
            <div
              role="alert"
              className="flex items-start gap-1.5 rounded-md border border-destructive/35 bg-destructive/10 px-2.5 py-2 text-xs text-destructive"
            >
              <AlertTriangle className="mt-0.5 size-3.5 shrink-0" />
              <span className="min-w-0 break-words">{error}</span>
            </div>
          )}
        </div>
      </PopoverContent>
    </Popover>
  );
}
