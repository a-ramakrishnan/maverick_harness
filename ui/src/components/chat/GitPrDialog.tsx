import { GitCommitHorizontal, GitPullRequest, Loader2, ShieldAlert, Upload } from "lucide-react";
import { useEffect, useState } from "react";
import { toast } from "sonner";

import * as api from "@/api/client";
import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";

export function GitPrDialog({
  sessionId,
  open,
  onOpenChange,
  onCommitted,
}: {
  sessionId: string;
  open: boolean;
  onOpenChange: (open: boolean) => void;
  onCommitted?: () => void;
}) {
  const [status, setStatus] = useState<api.GitStatusSummary | null>(null);
  const [draftSource, setDraftSource] = useState<string>("");
  const [currentBranch, setCurrentBranch] = useState("");
  const [branch, setBranch] = useState("");
  const [baseBranch, setBaseBranch] = useState("main");
  const [message, setMessage] = useState("");
  const [prTitle, setPrTitle] = useState("");
  const [prBody, setPrBody] = useState("");
  const [fileEntries, setFileEntries] = useState<api.DraftFileEntry[]>([]);
  const [selectedPaths, setSelectedPaths] = useState<string[]>([]);
  const [excludedSecrets, setExcludedSecrets] = useState<string[]>([]);
  const [draftPr, setDraftPr] = useState(false);
  const [loadingDraft, setLoadingDraft] = useState(false);
  const [busyAction, setBusyAction] = useState<"commit" | "push" | "pr" | null>(null);
  const [lastCommitSha, setLastCommitSha] = useState("");
  const [prUrl, setPrUrl] = useState("");

  useEffect(() => {
    if (!open) return;
    let active = true;
    setLoadingDraft(true);
    setLastCommitSha("");
    setPrUrl("");
    void Promise.all([api.getSessionGitStatus(sessionId), api.draftSessionCommit(sessionId)])
      .then(([st, draft]) => {
        if (!active) return;
        setStatus(st);
        setCurrentBranch(draft.current_branch || st.branch);
        setBranch(draft.branch || st.branch);
        setBaseBranch(draft.base_branch || st.base_branch || "main");
        setMessage(draft.message);
        setPrTitle(draft.pr_title);
        setPrBody(draft.pr_body);
        setDraftSource(draft.source);
        const entries: api.DraftFileEntry[] =
          draft.file_entries ??
          draft.files.map((path) => ({ path, status: "modified", selected: true }));
        setFileEntries(entries);
        setSelectedPaths(entries.filter((e) => e.selected).map((e) => e.path));
        setExcludedSecrets(draft.excluded_secrets ?? []);
      })
      .catch((err) => {
        if (!active) return;
        toast.error(err instanceof Error ? err.message : "Failed to draft commit message");
      })
      .finally(() => {
        if (active) setLoadingDraft(false);
      });
    return () => {
      active = false;
    };
  }, [open, sessionId]);

  const toggleFile = (filePath: string) => {
    setSelectedPaths((prev) =>
      prev.includes(filePath) ? prev.filter((p) => p !== filePath) : [...prev, filePath],
    );
  };

  const handleCommit = async () => {
    if (!message.trim() || selectedPaths.length === 0) return;
    setBusyAction("commit");
    try {
      const res = await api.commitSessionChanges(sessionId, {
        message: message.trim(),
        confirmed: true,
        paths: selectedPaths,
        ...(branch.trim() ? { branch: branch.trim() } : {}),
      });
      setLastCommitSha(res.commit_sha.slice(0, 8));
      setBranch(res.branch);
      setCurrentBranch(res.branch);
      const committedSet = new Set(res.files_committed);
      setFileEntries((prev) => prev.filter((e) => !committedSet.has(e.path)));
      setSelectedPaths((prev) => prev.filter((p) => !committedSet.has(p)));
      toast.success(`Committed ${res.commit_sha.slice(0, 8)} on ${res.branch}`);
      const nextStatus = await api.getSessionGitStatus(sessionId);
      setStatus(nextStatus);
      onCommitted?.();
    } catch (err) {
      toast.error(err instanceof Error ? err.message : "Commit failed");
    } finally {
      setBusyAction(null);
    }
  };

  const handlePush = async () => {
    setBusyAction("push");
    try {
      const res = await api.pushSessionBranch(sessionId, {
        confirmed: true,
        ...(branch.trim() ? { branch: branch.trim() } : {}),
      });
      toast.success(`Pushed ${res.branch} to ${res.remote}`);
    } catch (err) {
      toast.error(err instanceof Error ? err.message : "Push failed");
    } finally {
      setBusyAction(null);
    }
  };

  const handleOpenPr = async () => {
    if (!prTitle.trim()) return;
    setBusyAction("pr");
    try {
      const res = await api.openSessionPr(sessionId, {
        title: prTitle.trim(),
        body: prBody,
        ...(baseBranch.trim() ? { base: baseBranch.trim() } : {}),
        ...(branch.trim() ? { head: branch.trim() } : {}),
        draft: draftPr,
        confirmed: true,
      });
      setPrUrl(res.url);
      toast.success("Pull request created");
    } catch (err) {
      toast.error(err instanceof Error ? err.message : "PR creation failed");
    } finally {
      setBusyAction(null);
    }
  };

  const safePrHref =
    prUrl.startsWith("https://") || prUrl.startsWith("http://") ? prUrl : undefined;

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="max-w-lg max-h-[85vh] overflow-y-auto">
        <DialogHeader>
          <DialogTitle className="flex items-center gap-2 text-base">
            <GitPullRequest className="size-4 text-primary" /> Commit, Push &amp; Pull Request
          </DialogTitle>
          <DialogDescription className="text-xs">
            Review files and edit messages before running — nothing commits, pushes, or opens a PR
            until you click a confirmation button below.
          </DialogDescription>
        </DialogHeader>

        {loadingDraft ? (
          <div className="flex items-center justify-center gap-2 py-8 text-xs text-muted-foreground">
            <Loader2 className="size-4 animate-spin" /> Drafting commit &amp; PR summary...
          </div>
        ) : (
          <div className="space-y-3 text-xs">
            <div className="grid grid-cols-2 gap-2.5">
              <label className="space-y-1">
                <span className="font-medium text-muted-foreground">Branch</span>
                <input
                  type="text"
                  value={branch}
                  onChange={(e) => setBranch(e.target.value)}
                  aria-label="Target branch"
                  className="h-8 w-full rounded-md border border-input bg-background px-2.5 font-mono text-xs"
                />
                {currentBranch && branch.trim() && currentBranch !== branch.trim() && (
                  <span className="block text-[10px] text-muted-foreground">
                    Will branch from <span className="font-mono">{currentBranch}</span>
                  </span>
                )}
              </label>
              <label className="space-y-1">
                <span className="font-medium text-muted-foreground">Base branch (PR)</span>
                <input
                  type="text"
                  value={baseBranch}
                  onChange={(e) => setBaseBranch(e.target.value)}
                  aria-label="Base branch"
                  className="h-8 w-full rounded-md border border-input bg-background px-2.5 font-mono text-xs"
                />
              </label>
            </div>

            {fileEntries.length > 0 && (
              <div className="space-y-1.5">
                <div className="flex items-center justify-between font-medium text-muted-foreground">
                  <span>
                    Files to commit ({selectedPaths.length}/{fileEntries.length})
                  </span>
                </div>
                <div className="max-h-32 space-y-1 overflow-y-auto rounded-md border border-input bg-background/60 p-2">
                  {fileEntries.map((entry) => {
                    const checked = selectedPaths.includes(entry.path);
                    return (
                      <label
                        key={entry.path}
                        className="flex cursor-pointer items-center justify-between gap-2 rounded px-1 py-0.5 hover:bg-muted/50"
                      >
                        <span className="flex min-w-0 items-center gap-2">
                          <input
                            type="checkbox"
                            checked={checked}
                            onChange={() => toggleFile(entry.path)}
                            aria-label={`Include ${entry.path}`}
                          />
                          <span className="truncate font-mono text-[11px]">{entry.path}</span>
                          {!entry.selected && (
                            <span className="shrink-0 text-[10px] text-muted-foreground">
                              (outside session)
                            </span>
                          )}
                        </span>
                        <span className="shrink-0 font-mono text-[10px] uppercase text-muted-foreground">
                          {entry.status}
                        </span>
                      </label>
                    );
                  })}
                </div>
                <p className="text-[10.5px] leading-snug text-muted-foreground">
                  Files edited via <span className="font-mono">write_file</span>/
                  <span className="font-mono">edit_file</span> are pre-selected. Files changed by
                  shell commands (for example <span className="font-mono">sed -i</span>) appear
                  unticked so you can review them first.
                </p>
              </div>
            )}

            {excludedSecrets.length > 0 && (
              <div className="flex items-start gap-2 rounded-md border border-amber-500/40 bg-amber-500/10 px-2.5 py-1.5 text-[11px] text-amber-700 dark:text-amber-300">
                <ShieldAlert className="mt-0.5 size-3.5 shrink-0" />
                <span>
                  Sensitive files excluded and blocked from commit:{" "}
                  <span className="font-mono">{excludedSecrets.join(", ")}</span>
                </span>
              </div>
            )}

            <label className="block space-y-1">
              <span className="flex items-center justify-between font-medium text-muted-foreground">
                <span>Commit message</span>
                {draftSource && (
                  <span className="font-mono text-[10px] opacity-70">draft: {draftSource}</span>
                )}
              </span>
              <input
                type="text"
                value={message}
                onChange={(e) => setMessage(e.target.value)}
                aria-label="Commit message"
                className="h-8 w-full rounded-md border border-input bg-background px-2.5 font-mono text-xs"
              />
            </label>

            <label className="block space-y-1">
              <span className="font-medium text-muted-foreground">PR title</span>
              <input
                type="text"
                value={prTitle}
                onChange={(e) => setPrTitle(e.target.value)}
                aria-label="PR title"
                className="h-8 w-full rounded-md border border-input bg-background px-2.5 text-xs"
              />
            </label>

            <label className="block space-y-1">
              <span className="font-medium text-muted-foreground">PR description</span>
              <textarea
                rows={4}
                value={prBody}
                onChange={(e) => setPrBody(e.target.value)}
                aria-label="PR description"
                className="w-full rounded-md border border-input bg-background p-2.5 font-mono text-[11px]"
              />
            </label>

            <label className="flex items-center gap-2 text-xs text-muted-foreground">
              <input
                type="checkbox"
                checked={draftPr}
                onChange={(e) => setDraftPr(e.target.checked)}
              />
              Open as draft PR
            </label>

            {lastCommitSha && (
              <p className="rounded border border-success/30 bg-success/10 px-2.5 py-1.5 font-mono text-[11px] text-success">
                Committed {lastCommitSha} on {branch}
              </p>
            )}
            {safePrHref && (
              <p className="rounded border border-info/30 bg-info/10 px-2.5 py-1.5 text-[11px]">
                PR opened:{" "}
                <a
                  href={safePrHref}
                  target="_blank"
                  rel="noreferrer"
                  className="font-mono underline"
                >
                  {safePrHref}
                </a>
              </p>
            )}
          </div>
        )}

        <DialogFooter className="flex flex-wrap gap-2 sm:justify-between">
          <Button
            type="button"
            variant="outline"
            size="sm"
            disabled={
              loadingDraft || busyAction !== null || !message.trim() || selectedPaths.length === 0
            }
            onClick={() => void handleCommit()}
            className="gap-1.5 text-xs"
          >
            <GitCommitHorizontal className="size-3.5" />
            {busyAction === "commit" ? "Committing..." : "Confirm & Commit"}
          </Button>
          <div className="flex gap-2">
            <Button
              type="button"
              variant="outline"
              size="sm"
              disabled={loadingDraft || busyAction !== null}
              onClick={() => void handlePush()}
              className="gap-1.5 text-xs"
            >
              <Upload className="size-3.5" />
              {busyAction === "push" ? "Pushing..." : "Confirm & Push"}
            </Button>
            <Button
              type="button"
              size="sm"
              disabled={
                loadingDraft || busyAction !== null || !prTitle.trim() || !status?.gh_available
              }
              title={status && !status.gh_available ? "Install GitHub CLI (gh) to open PRs" : ""}
              onClick={() => void handleOpenPr()}
              className="gap-1.5 text-xs"
            >
              <GitPullRequest className="size-3.5" />
              {busyAction === "pr" ? "Opening PR..." : "Confirm & Open PR"}
            </Button>
          </div>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}
