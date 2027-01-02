import {
  AlertTriangle,
  Eraser,
  Folder,
  GitBranch,
  MoreHorizontal,
  PanelRight,
  Pencil,
  Undo2,
} from "lucide-react";
import { useEffect, useRef, useState } from "react";

import { MAX_SESSION_TITLE_LEN, type SessionInfo } from "@/api/client";
import { AttachFolderPopover } from "@/components/chat/AttachFolderPopover";
import { StatusDot, Tag } from "@/components/common/Tag";
import { Button } from "@/components/ui/button";
import { focusFirstMenuItem, handleMenuKeyDown } from "@/lib/harness/menuNav";
import { useHarnessStore } from "@/store/harness-store";

type ConfirmKind = "clear" | "revert" | null;

export function ControlBar({
  session,
  hasEvents,
  inspectorOpen,
  onToggleInspector,
}: {
  session: SessionInfo;
  hasEvents: boolean;
  inspectorOpen: boolean;
  onToggleInspector: () => void;
}) {
  const store = useHarnessStore();
  const id = session.session_id;
  const [editingTitle, setEditingTitle] = useState(false);
  const [titleDraft, setTitleDraft] = useState(session.title);
  const [menuOpen, setMenuOpen] = useState(false);
  const [confirmKind, setConfirmKind] = useState<ConfirmKind>(null);
  const titleInputRef = useRef<HTMLInputElement>(null);
  const titleHandledRef = useRef(false);
  const menuContainerRef = useRef<HTMLDivElement>(null);
  const menuListRef = useRef<HTMLDivElement>(null);
  const cancelBtnRef = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    setEditingTitle(false);
    setTitleDraft(session.title);
    setMenuOpen(false);
    setConfirmKind(null);
  }, [id, session.title]);

  useEffect(() => {
    if (editingTitle) {
      titleInputRef.current?.focus();
      titleInputRef.current?.select();
    }
  }, [editingTitle]);

  useEffect(() => {
    if (confirmKind) {
      cancelBtnRef.current?.focus();
    }
  }, [confirmKind]);

  useEffect(() => {
    if (!menuOpen) return;
    window.requestAnimationFrame(() => focusFirstMenuItem(menuListRef.current));
    const onPointerDown = (ev: MouseEvent) => {
      if (menuContainerRef.current && !menuContainerRef.current.contains(ev.target as Node)) {
        setMenuOpen(false);
      }
    };
    document.addEventListener("mousedown", onPointerDown);
    return () => document.removeEventListener("mousedown", onPointerDown);
  }, [menuOpen]);

  const startEditingTitle = () => {
    titleHandledRef.current = false;
    setMenuOpen(false);
    setTitleDraft(session.title);
    setEditingTitle(true);
  };

  const cancelEditingTitle = () => {
    titleHandledRef.current = true;
    setEditingTitle(false);
    setTitleDraft(session.title);
  };

  const commitEditingTitle = () => {
    if (titleHandledRef.current) return;
    titleHandledRef.current = true;
    const raw = titleDraft;
    setEditingTitle(false);
    void store.renameSession(id, raw);
  };

  const busy =
    session.status === "running" ||
    session.status === "awaiting_approval" ||
    session.status === "awaiting_input";
  const hasWorkspace = session.has_workspace !== false;
  const canRevertToStart = Boolean(
    hasWorkspace && session.checkpoints?.includes(0) && session.turns > 0,
  );
  const projectPath = hasWorkspace ? session.project_root || session.workspace_root || "" : "";
  const projectName = projectPath.split("/").filter(Boolean).pop() ?? "";

  const handleConfirm = () => {
    const kind = confirmKind;
    setConfirmKind(null);
    if (kind === "clear") {
      void store.clear(id);
    } else if (kind === "revert") {
      void store.revert(id, 0);
    }
  };

  return (
    <header className="shrink-0 border-b border-border/80 bg-card">
      <div className="flex min-h-12 items-center gap-2 px-3 py-2 sm:px-6">
        {/* Project / Chat title */}
        <div className="flex min-w-0 flex-1 items-center gap-1.5 overflow-hidden sm:gap-2">
          <StatusDot status={session.status} />
          {!hasWorkspace ? (
            <>
              <span className="hidden shrink-0 items-center gap-1 rounded-md border border-border/80 bg-muted/50 px-2 py-0.5 font-mono text-xs text-muted-foreground sm:inline-flex">
                No folder
              </span>
              <AttachFolderPopover
                sessionId={id}
                sandbox={session.sandbox}
                disabled={busy}
                buttonLabel="Choose folder"
                compactLabelOnMobile
              />
              <span
                aria-hidden
                className="hidden shrink-0 text-xs text-muted-foreground/60 sm:inline"
              >
                /
              </span>
            </>
          ) : (
            projectName && (
              <>
                <span
                  className="inline-flex max-w-[18ch] shrink-0 items-center gap-1 truncate font-mono text-xs text-muted-foreground"
                  title={session.workspace_root || session.project_root}
                >
                  <Folder className="size-3.5 shrink-0" />
                  <span className="truncate">{projectName}</span>
                </span>
                <span aria-hidden className="shrink-0 text-xs text-muted-foreground/60">
                  /
                </span>
              </>
            )
          )}
          {editingTitle ? (
            <input
              ref={titleInputRef}
              type="text"
              aria-label="Chat title"
              maxLength={MAX_SESSION_TITLE_LEN}
              value={titleDraft}
              onChange={(e) => setTitleDraft(e.target.value)}
              onBlur={commitEditingTitle}
              onKeyDown={(e) => {
                if (e.key === "Enter") {
                  e.preventDefault();
                  commitEditingTitle();
                } else if (e.key === "Escape") {
                  e.preventDefault();
                  cancelEditingTitle();
                }
              }}
              className="min-w-0 flex-1 rounded-md border border-primary/60 bg-background px-2 py-0.5 text-sm leading-snug font-semibold text-foreground focus:outline-none sm:max-w-lg"
            />
          ) : (
            <h1
              className="min-w-0 truncate text-sm leading-snug font-semibold text-foreground sm:text-base"
              onDoubleClick={startEditingTitle}
              title={`${session.title} — double-click to rename`}
            >
              {session.title}
            </h1>
          )}
          {session.plan_mode && <Tag tone="pinned">planning</Tag>}
          {session.workspace_missing && <Tag tone="danger">folder deleted</Tag>}
          {session.use_worktree && session.worktree_branch && (
            <span
              className="hidden items-center gap-1 font-mono text-xs text-muted-foreground md:inline-flex"
              title={session.workspace_root || session.worktree_branch}
            >
              <GitBranch className="size-3 shrink-0" />
              <span className="max-w-[16ch] truncate">{session.worktree_branch}</span>
            </span>
          )}
        </div>

        {/* Right: Chat actions menu + Inspector toggle */}
        <div className="flex shrink-0 items-center gap-1">
          <div
            ref={menuContainerRef}
            className="relative"
            onKeyDown={(e) => {
              if (e.key === "Escape" && menuOpen) {
                e.preventDefault();
                e.stopPropagation();
                setMenuOpen(false);
              }
            }}
          >
            <Button
              variant="ghost"
              size="icon"
              type="button"
              aria-label="Chat actions"
              aria-haspopup="menu"
              aria-expanded={menuOpen}
              title="Rename, clear, or revert chat"
              onClick={() => setMenuOpen((o) => !o)}
              className="size-8 text-muted-foreground hover:text-foreground"
            >
              <MoreHorizontal className="size-4" />
            </Button>
            {menuOpen && (
              <div
                ref={menuListRef}
                role="menu"
                aria-label="Chat actions menu"
                onKeyDown={(e) => handleMenuKeyDown(e, () => setMenuOpen(false))}
                className="absolute top-full right-0 z-30 mt-1 w-52 max-w-[calc(100vw-2rem)] rounded-lg border border-border bg-popover p-1 shadow-lg"
              >
                <button
                  type="button"
                  role="menuitem"
                  onClick={startEditingTitle}
                  className="flex w-full items-center gap-2 rounded-md px-2.5 py-1.5 text-left text-xs text-foreground transition-colors hover:bg-accent"
                >
                  <Pencil className="size-3.5 shrink-0 text-muted-foreground" />
                  <span>Rename chat</span>
                </button>
                {canRevertToStart && (
                  <button
                    type="button"
                    role="menuitem"
                    disabled={busy}
                    onClick={() => {
                      setMenuOpen(false);
                      setConfirmKind("revert");
                    }}
                    className="flex w-full items-center gap-2 rounded-md px-2.5 py-1.5 text-left text-xs text-foreground transition-colors hover:bg-accent disabled:cursor-not-allowed disabled:opacity-50"
                  >
                    <Undo2 className="size-3.5 shrink-0 text-muted-foreground" />
                    <span>Revert to start</span>
                  </button>
                )}
                <button
                  type="button"
                  role="menuitem"
                  disabled={!hasEvents || busy}
                  onClick={() => {
                    setMenuOpen(false);
                    setConfirmKind("clear");
                  }}
                  className="flex w-full items-center gap-2 rounded-md px-2.5 py-1.5 text-left text-xs text-destructive transition-colors hover:bg-destructive/10 disabled:cursor-not-allowed disabled:opacity-50"
                >
                  <Eraser className="size-3.5 shrink-0" />
                  <span>Clear chat</span>
                </button>
              </div>
            )}
          </div>

          <Button
            variant="ghost"
            size="icon"
            type="button"
            onClick={onToggleInspector}
            aria-label={inspectorOpen ? "Hide inspector" : "Show inspector"}
            title={inspectorOpen ? "Hide inspector" : "Show inspector"}
            aria-pressed={inspectorOpen}
            className="hidden size-8 text-muted-foreground hover:text-foreground lg:flex"
          >
            <PanelRight className="size-4" />
          </Button>
        </div>
      </div>

      {/* F219: Confirmation dialog before Clear or Revert to start */}
      {confirmKind && (
        <div
          role="alertdialog"
          aria-modal="true"
          aria-labelledby="mel-confirm-title"
          aria-describedby="mel-confirm-desc"
          onKeyDown={(e) => {
            if (e.key === "Escape") {
              e.preventDefault();
              e.stopPropagation();
              setConfirmKind(null);
            }
          }}
          className="fixed inset-0 z-50 flex items-center justify-center bg-background/70 p-4 backdrop-blur-xs"
        >
          <div className="w-full max-w-md rounded-lg border border-border bg-card p-5 shadow-xl">
            <div className="flex items-start gap-3">
              <AlertTriangle className="mt-0.5 size-5 shrink-0 text-destructive" />
              <div className="min-w-0 flex-1 space-y-1.5">
                <h2 id="mel-confirm-title" className="text-sm font-semibold text-foreground">
                  {confirmKind === "clear" ? "Clear this chat?" : "Revert workspace to start?"}
                </h2>
                <p id="mel-confirm-desc" className="text-xs leading-relaxed text-muted-foreground">
                  {confirmKind === "clear"
                    ? "This removes all messages, steps, saved thinking, and undo checkpoints from this chat. Files already saved on disk are not changed."
                    : "This restores workspace files to their state before turn 1 and removes all messages and later turns from this chat. A backup copy is saved first."}
                </p>
              </div>
            </div>
            <div className="mt-4 flex items-center justify-end gap-2">
              <Button
                ref={cancelBtnRef}
                type="button"
                variant="outline"
                size="sm"
                className="h-8 text-xs"
                onClick={() => setConfirmKind(null)}
              >
                Cancel
              </Button>
              <Button
                type="button"
                variant="destructive"
                size="sm"
                className="h-8 text-xs"
                onClick={handleConfirm}
              >
                {confirmKind === "clear" ? "Clear chat" : "Revert to start"}
              </Button>
            </div>
          </div>
        </div>
      )}
    </header>
  );
}
