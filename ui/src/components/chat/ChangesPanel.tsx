import {
  ChevronRight,
  FileCode2,
  GitPullRequest,
  MessageSquarePlus,
  RefreshCw,
} from "lucide-react";
import { useCallback, useEffect, useState } from "react";

import { getSessionDiff, type DiffScope, type FileDiff, type SessionDiff } from "@/api/client";
import { GitPrDialog } from "@/components/chat/GitPrDialog";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";

const SCOPES: ReadonlyArray<{ value: DiffScope; label: string }> = [
  { value: "turn", label: "This turn" },
  { value: "uncommitted", label: "Uncommitted" },
  { value: "branch", label: "Whole branch" },
];

const STATUS_BADGE: Record<FileDiff["status"], { label: string; cls: string }> = {
  added: { label: "A", cls: "border-success/30 bg-success/10 text-success" },
  modified: { label: "M", cls: "border-info/30 bg-info/10 text-info" },
  deleted: { label: "D", cls: "border-destructive/30 bg-destructive/10 text-destructive" },
  renamed: { label: "R", cls: "border-warning/30 bg-warning/10 text-warning" },
};

function FileDiffCard({
  file,
  defaultOpen,
  highlighted = false,
  onCommentLine,
}: {
  file: FileDiff;
  defaultOpen: boolean;
  highlighted?: boolean;
  onCommentLine: (filePath: string, lineNumber: number) => void;
}) {
  const [open, setOpen] = useState(defaultOpen || highlighted);
  useEffect(() => {
    if (highlighted) setOpen(true);
  }, [highlighted]);
  const badge = STATUS_BADGE[file.status];
  return (
    <div
      className={cn(
        "overflow-hidden rounded-lg border bg-card",
        highlighted ? "border-primary/70 ring-1 ring-primary/40" : "border-border/80",
      )}
    >
      <button
        type="button"
        aria-expanded={open}
        onClick={() => setOpen((o) => !o)}
        className="flex w-full items-center gap-2 px-2.5 py-2 text-left text-xs hover:bg-accent/50"
      >
        <ChevronRight
          className={cn(
            "size-3 shrink-0 text-muted-foreground transition-transform",
            open && "rotate-90",
          )}
        />
        <span
          className={cn(
            "shrink-0 rounded border px-1 py-0.2 font-mono text-xs font-semibold",
            badge.cls,
          )}
        >
          {badge.label}
        </span>
        <span className="min-w-0 flex-1 truncate font-mono text-xs" title={file.path}>
          {file.path}
        </span>
        {file.generated && (
          <span className="shrink-0 rounded bg-muted px-1 py-0.2 font-mono text-xs text-muted-foreground">
            gen
          </span>
        )}
        <span className="shrink-0 font-mono text-xs">
          <span className="text-success">+{file.additions}</span>{" "}
          <span className="text-destructive">-{file.deletions}</span>
        </span>
      </button>
      {open && (
        <div className="border-t border-border/60 bg-background">
          {file.secret ? (
            <p className="px-3 py-2 font-mono text-xs text-muted-foreground">
              Secret file changed (contents hidden)
            </p>
          ) : file.binary ? (
            <p className="px-3 py-2 font-mono text-xs text-muted-foreground">Binary file changed</p>
          ) : file.too_large ? (
            <p className="px-3 py-2 font-mono text-xs text-muted-foreground">
              Diff omitted (file too large or diff budget reached)
            </p>
          ) : file.hunks.length === 0 ? (
            <p className="px-3 py-2 font-mono text-xs text-muted-foreground">No text hunks</p>
          ) : (
            file.hunks.map((hunk, hi) => (
              <div key={`${file.path}-h-${hi}`} className="border-b border-border/40 last:border-0">
                <div className="bg-muted/50 px-2.5 py-1 font-mono text-xs text-muted-foreground">
                  {hunk.header}
                </div>
                <div className="overflow-x-auto font-mono text-xs leading-5">
                  {hunk.lines.map((line, li) => {
                    const targetLine = line.new_line ?? line.old_line ?? 1;
                    const prefix = line.kind === "add" ? "+" : line.kind === "del" ? "-" : " ";
                    return (
                      <button
                        key={`${file.path}-h-${hi}-l-${li}`}
                        type="button"
                        onClick={() => onCommentLine(file.path, targetLine)}
                        title={`Comment on ${file.path}:${targetLine}`}
                        aria-label={`Comment on ${file.path}:${targetLine}`}
                        className={cn(
                          "group flex w-full items-start gap-1.5 px-2 text-left transition-colors hover:brightness-95",
                          line.kind === "add" && "bg-success/10 text-foreground",
                          line.kind === "del" && "bg-destructive/10 text-foreground",
                          line.kind === "context" && "hover:bg-muted/60",
                        )}
                      >
                        <span className="w-7 shrink-0 text-right text-xs text-muted-foreground/70 select-none">
                          {line.old_line ?? ""}
                        </span>
                        <span className="w-7 shrink-0 text-right text-xs text-muted-foreground/70 select-none">
                          {line.new_line ?? ""}
                        </span>
                        <span
                          className={cn(
                            "w-3 shrink-0 select-none",
                            line.kind === "add" && "text-success",
                            line.kind === "del" && "text-destructive",
                            line.kind === "context" && "text-muted-foreground",
                          )}
                        >
                          {prefix}
                        </span>
                        <span className="min-w-0 flex-1 whitespace-pre">{line.text}</span>
                        <MessageSquarePlus className="mt-0.5 size-3 shrink-0 text-primary opacity-0 transition-opacity group-hover:opacity-100" />
                      </button>
                    );
                  })}
                </div>
              </div>
            ))
          )}
        </div>
      )}
    </div>
  );
}

const TURN_START_REF_RE = /^refs\/mel\/turn-starts\/[^/]+\/(\d+)$/;

function formatDiffBaseRef(baseRef: string): string {
  const m = TURN_START_REF_RE.exec(baseRef);
  if (m) return `start of turn ${m[1]}`;
  return baseRef;
}

export function ChangesPanel({
  sessionId,
  refreshKey,
  focusFile = null,
  requestedScope = null,
  onCommentLine,
}: {
  sessionId: string;
  refreshKey: number;
  focusFile?: string | null | undefined;
  requestedScope?: { scope: DiffScope; seq: number } | null | undefined;
  onCommentLine: (filePath: string, lineNumber: number) => void;
}) {
  const [scope, setScope] = useState<DiffScope>(requestedScope?.scope ?? "uncommitted");
  const [diff, setDiff] = useState<SessionDiff | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [gitDialogOpen, setGitDialogOpen] = useState(false);

  useEffect(() => {
    if (requestedScope) {
      setScope(requestedScope.scope);
    }
  }, [requestedScope]);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const next = await getSessionDiff(sessionId, scope);
      setDiff(next);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load diff");
    } finally {
      setLoading(false);
    }
  }, [sessionId, scope]);

  useEffect(() => {
    void load();
  }, [load, refreshKey]);

  const totalAdd = diff?.files.reduce((acc, f) => acc + f.additions, 0) ?? 0;
  const totalDel = diff?.files.reduce((acc, f) => acc + f.deletions, 0) ?? 0;

  return (
    <div className="flex flex-col gap-3 px-3 py-3" aria-label="Changes panel">
      <div className="flex items-center gap-1.5">
        <div role="group" aria-label="Diff scope" className="flex flex-1 rounded-lg bg-muted p-0.5">
          {SCOPES.map((s) => (
            <Button
              key={s.value}
              variant="ghost"
              type="button"
              aria-pressed={scope === s.value}
              onClick={() => setScope(s.value)}
              className={cn(
                "h-7 flex-1 rounded-md px-1.5 py-0.5 text-xs",
                scope === s.value
                  ? "bg-card text-foreground shadow-xs hover:bg-card"
                  : "text-muted-foreground hover:bg-transparent hover:text-foreground",
              )}
            >
              {s.label}
            </Button>
          ))}
        </div>
        <Button
          variant="ghost"
          size="icon"
          type="button"
          aria-label="Refresh changes"
          title="Refresh diff"
          disabled={loading}
          onClick={() => void load()}
          className="size-7 shrink-0 text-muted-foreground"
        >
          <RefreshCw className={cn("size-3.5", loading && "animate-spin")} />
        </Button>
        {diff?.is_git_repo && (
          <Button
            variant="outline"
            size="sm"
            type="button"
            aria-label="Commit or open PR"
            title="Commit, push, or open PR"
            onClick={() => setGitDialogOpen(true)}
            className="h-7 shrink-0 gap-1 px-2 text-xs"
          >
            <GitPullRequest className="size-3" /> PR
          </Button>
        )}
      </div>

      {error ? (
        <p
          role="alert"
          className="rounded-md border border-destructive/30 bg-destructive/5 px-2.5 py-2 text-xs text-destructive"
        >
          {error}
        </p>
      ) : diff && !diff.is_git_repo ? (
        <div className="py-8 text-center text-xs text-muted-foreground">
          <FileCode2 className="mx-auto mb-2 size-5 opacity-60" />
          Workspace is not a git repository.
        </div>
      ) : diff && diff.files.length === 0 ? (
        <div className="py-8 text-center text-xs text-muted-foreground">
          <FileCode2 className="mx-auto mb-2 size-5 opacity-60" />
          No changes in this scope.
        </div>
      ) : diff ? (
        <>
          <div className="flex items-center justify-between font-mono text-xs text-muted-foreground">
            <span>
              {diff.files.length} {diff.files.length === 1 ? "file" : "files"}
              {diff.base_ref ? ` · base ${formatDiffBaseRef(diff.base_ref)}` : ""}
            </span>
            <span>
              <span className="text-success">+{totalAdd}</span>{" "}
              <span className="text-destructive">-{totalDel}</span>
            </span>
          </div>
          <p className="text-xs text-muted-foreground">
            Click any line to add a review comment to the composer.
          </p>
          {diff.truncated && (
            <p className="rounded border border-warning/30 bg-warning/10 px-2 py-1 text-xs text-warning">
              Some large file hunks were omitted; all changed files remain listed.
            </p>
          )}
          <div className="space-y-2">
            {diff.files.map((file) => (
              <FileDiffCard
                key={`${scope}-${file.path}`}
                file={file}
                defaultOpen={!file.generated && !file.too_large && diff.files.length <= 5}
                highlighted={Boolean(focusFile && file.path === focusFile)}
                onCommentLine={onCommentLine}
              />
            ))}
          </div>
        </>
      ) : null}
      <GitPrDialog
        sessionId={sessionId}
        open={gitDialogOpen}
        onOpenChange={setGitDialogOpen}
        onCommitted={() => void load()}
      />
    </div>
  );
}
