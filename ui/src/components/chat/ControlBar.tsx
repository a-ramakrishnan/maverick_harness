import {
  CheckCircle2,
  ClipboardList,
  Eraser,
  Folder,
  GitBranch,
  Package,
  PanelRight,
  Pencil,
  Undo2,
} from "lucide-react";
import { useEffect, useRef, useState } from "react";

import {
  MAX_SESSION_TITLE_LEN,
  type AgentName,
  type PermissionMode,
  type SessionInfo,
} from "@/api/client";
import { ModelSelect, MonoSelect } from "@/components/common/MonoSelect";
import { StatusDot, Tag } from "@/components/common/Tag";
import { Button } from "@/components/ui/button";
import { PERMISSION_MODE_META, resolvePermissionMode } from "@/lib/harness/approval";
import { formatTokens } from "@/lib/harness/format";
import { AGENTS } from "@/lib/harness/models";
import { formatCacheHitPct, type Usage } from "@/lib/harness/usage";
import { useHarnessState, useHarnessStore } from "@/store/harness-store";

const AGENT_OPTIONS = AGENTS.map((a) => ({ value: a.name, description: a.description }));

function formatUsd(val: number | null | undefined): string {
  if (val === null || val === undefined) return "–";
  if (val === 0) return "$0.00";
  if (val < 0.01) return `$${val.toFixed(4)}`;
  return `$${val.toFixed(2)}`;
}

export function ControlBar({
  session,
  usage,
  hasEvents,
  inspectorOpen,
  onToggleInspector,
}: {
  session: SessionInfo;
  usage: Usage;
  hasEvents: boolean;
  inspectorOpen: boolean;
  onToggleInspector: () => void;
}) {
  const store = useHarnessStore();
  const { allowApiAutoApprove, serverCapabilities } = useHarnessState();
  const id = session.session_id;
  const [editingTitle, setEditingTitle] = useState(false);
  const [titleDraft, setTitleDraft] = useState(session.title);
  const titleInputRef = useRef<HTMLInputElement>(null);
  const titleHandledRef = useRef(false);

  useEffect(() => {
    setEditingTitle(false);
    setTitleDraft(session.title);
  }, [id, session.title]);

  useEffect(() => {
    if (editingTitle) {
      titleInputRef.current?.focus();
      titleInputRef.current?.select();
    }
  }, [editingTitle]);

  const startEditingTitle = () => {
    titleHandledRef.current = false;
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
  const currentPermMode = resolvePermissionMode(session);
  const busy =
    session.status === "running" ||
    session.status === "awaiting_approval" ||
    session.status === "awaiting_input";
  const statusLabel =
    session.status === "awaiting_input"
      ? "waiting for your answer"
      : session.status.replaceAll("_", " ");
  const planModeSupported = serverCapabilities?.plan_mode !== false;
  const permissionOptions = (
    ["supervised", "auto_edits", "full_access"] as const satisfies readonly PermissionMode[]
  ).map((mode) => ({
    value: mode,
    label: PERMISSION_MODE_META[mode].label,
    description:
      mode === "full_access" && !allowApiAutoApprove
        ? "Requires --allow-api-auto-approve"
        : PERMISSION_MODE_META[mode].description,
    disabled: mode === "full_access" && !allowApiAutoApprove,
  }));
  return (
    <header className="shrink-0 border-b border-border/80 bg-card">
      <div className="flex items-start gap-3 px-5 pt-5 pb-4 sm:px-7">
        <div className="min-w-0 flex-1">
          <p className="mb-2 text-xs font-medium text-muted-foreground">
            Workspace <span className="text-muted-foreground">/ Chat</span>
          </p>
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
              className="w-full max-w-xl rounded-md border border-primary/60 bg-background px-2 py-0.5 text-lg leading-snug font-semibold text-foreground focus:outline-none sm:text-xl"
            />
          ) : (
            <div className="group flex items-center gap-1.5">
              <h1
                className="truncate text-lg leading-snug font-semibold sm:text-xl"
                onDoubleClick={startEditingTitle}
                title="Double-click to rename chat"
              >
                {session.title}
              </h1>
              <Button
                variant="ghost"
                size="icon"
                type="button"
                aria-label="Rename chat"
                title="Rename chat"
                onClick={startEditingTitle}
                className="size-7 shrink-0 text-muted-foreground opacity-70 transition-opacity hover:text-foreground hover:opacity-100 focus-visible:opacity-100"
              >
                <Pencil className="size-3.5" />
              </Button>
            </div>
          )}
          <div className="mt-2 flex items-center gap-2 text-xs text-muted-foreground">
            <StatusDot status={session.status} />
            <span className="capitalize">{statusLabel}</span>
            {session.plan_mode && <Tag tone="pinned">planning</Tag>}
            <span aria-hidden>·</span>
            <span>{session.turns} turns</span>
            {(session.project_root || session.workspace_root) && (
              <>
                <span aria-hidden>·</span>
                <span
                  className="inline-flex max-w-[28ch] items-center gap-1 truncate font-mono text-xs"
                  title={session.workspace_root || session.project_root}
                >
                  <Folder className="size-3 shrink-0" />
                  <span className="truncate">
                    {(session.project_root || session.workspace_root || "")
                      .split("/")
                      .filter(Boolean)
                      .pop()}
                  </span>
                </span>
                {session.workspace_missing && <Tag tone="danger">folder deleted</Tag>}
              </>
            )}
            {session.use_worktree && session.worktree_branch && (
              <>
                <span aria-hidden>·</span>
                <span
                  className="inline-flex items-center gap-1 font-mono text-xs text-foreground/80"
                  title={session.workspace_root || session.worktree_branch}
                >
                  <GitBranch className="size-3" />
                  {session.worktree_branch}
                </span>
              </>
            )}
          </div>
        </div>
        <Button
          variant="outline"
          size="icon"
          type="button"
          onClick={onToggleInspector}
          aria-label={inspectorOpen ? "Hide inspector" : "Show inspector"}
          title={inspectorOpen ? "Hide inspector" : "Show inspector"}
          aria-pressed={inspectorOpen}
          className="hidden size-9 text-muted-foreground lg:flex"
        >
          <PanelRight className="size-4" />
        </Button>
      </div>
      <div className="grid grid-cols-[4.25rem_minmax(0,1fr)_2rem_2rem] items-center gap-2 border-t border-border/60 bg-card px-5 py-2.5 sm:flex sm:flex-wrap sm:px-7">
        <MonoSelect
          label="Agent persona"
          value={session.agent_name}
          options={AGENT_OPTIONS}
          onChange={(v) => void store.setAgent(id, v as AgentName)}
          className="w-full sm:w-32"
        />
        <ModelSelect
          value={session.model_spec}
          onChange={(v) => void store.setModel(id, v)}
          className="w-full min-w-0 sm:w-60"
        />
        <MonoSelect
          label="Permission mode"
          value={currentPermMode}
          options={permissionOptions}
          onChange={(v) => void store.setSessionPermissionMode(id, v as PermissionMode)}
          className="col-span-2 w-full sm:w-36"
        />
        {planModeSupported && (
          <Button
            variant={session.plan_mode ? "secondary" : "outline"}
            size="sm"
            type="button"
            className={
              session.plan_mode
                ? "h-8 gap-1.5 border border-pinned/40 bg-pinned/10 px-2.5 text-xs text-pinned hover:bg-pinned/20"
                : "h-8 gap-1.5 px-2.5 text-xs text-muted-foreground hover:text-foreground"
            }
            aria-label="Plan mode"
            aria-pressed={Boolean(session.plan_mode)}
            title={
              session.plan_mode
                ? "Plan mode is on — click to turn off without approving a plan"
                : "Turn on plan mode (writes disabled until plan approved)"
            }
            disabled={busy}
            onClick={() => void store.setPlanMode(id, !session.plan_mode)}
          >
            <ClipboardList className="size-3.5" />
            {session.plan_mode ? "Planning" : "Plan"}
          </Button>
        )}
        <Button
          variant="outline"
          size="sm"
          type="button"
          className="h-8 gap-1.5 px-2.5 text-xs text-muted-foreground hover:text-foreground"
          aria-label="Verify"
          title={session.verify_status || "Run project verify command now"}
          disabled={busy}
          onClick={() => void store.verifyNow(id)}
        >
          <CheckCircle2 className="size-3.5" />
          Verify
        </Button>
        <Button
          variant="ghost"
          size="sm"
          className="h-8 w-8 px-0 text-muted-foreground"
          aria-label="Compact"
          title="Compact context"
          disabled={!hasEvents}
          onClick={() => void store.compact(id)}
        >
          <Package className="size-3.5" />
        </Button>
        {session.checkpoints?.includes(0) && session.turns > 0 && (
          <Button
            variant="ghost"
            size="sm"
            className="h-8 w-8 px-0 text-muted-foreground"
            aria-label="Revert to start"
            title="Revert workspace and conversation to turn 0"
            disabled={busy}
            onClick={() => void store.revert(id, 0)}
          >
            <Undo2 className="size-3.5" />
          </Button>
        )}
        <Button
          variant="ghost"
          size="sm"
          className="h-8 w-8 px-0 text-muted-foreground"
          aria-label="Clear"
          title="Clear timeline"
          disabled={!hasEvents}
          onClick={() => void store.clear(id)}
        >
          <Eraser className="size-3.5" />
        </Button>
        <div
          aria-label="Live usage"
          className="col-span-4 ml-auto flex flex-wrap items-center gap-1.5 py-1 font-mono text-xs text-muted-foreground"
        >
          <span className="font-medium text-foreground">{formatTokens(usage.input_tokens)}</span> in
          ·{" "}
          <span className="text-success">
            {formatCacheHitPct(usage.input_tokens, usage.cache_read_tokens, {
              cacheWriteTokens: usage.cache_write_tokens,
              modelSpec: session.model_spec,
            })}
          </span>{" "}
          cached ·{" "}
          <span className="font-medium text-foreground">{formatTokens(usage.output_tokens)}</span>{" "}
          out ·{" "}
          <Tag>
            {usage.requests} {usage.requests === 1 ? "request" : "requests"}
          </Tag>
          {session.budget && (
            <span
              aria-label="Session cost and budget"
              className="inline-flex items-center gap-1.5 pl-1"
            >
              <span>·</span>
              {session.budget.session_cost_usd !== null || session.budget.turn_cost_usd !== null ? (
                <span>
                  turn{" "}
                  <span className="font-medium text-foreground">
                    {formatUsd(session.budget.turn_cost_usd)}
                  </span>{" "}
                  / session{" "}
                  <span className="font-medium text-foreground">
                    {formatUsd(session.budget.session_cost_usd)}
                  </span>
                </span>
              ) : (
                <span>
                  session{" "}
                  <span className="font-medium text-foreground">
                    {formatTokens(session.budget.session_tokens)} tok
                  </span>
                </span>
              )}
              {session.budget.progress_ratio !== null && (
                <span
                  className="inline-flex items-center gap-1.5"
                  title={session.budget.progress_label ?? "Budget usage"}
                >
                  <span
                    role="progressbar"
                    aria-label="Budget progress"
                    aria-valuemin={0}
                    aria-valuemax={100}
                    aria-valuenow={Math.min(100, Math.round(session.budget.progress_ratio * 100))}
                    className="inline-block h-1.5 w-16 overflow-hidden rounded-full bg-muted"
                  >
                    <span
                      className={`block h-full transition-all ${
                        session.budget.progress_ratio >= 1
                          ? "bg-destructive"
                          : session.budget.progress_ratio >= 0.8
                            ? "bg-warning"
                            : "bg-primary"
                      }`}
                      style={{
                        width: `${Math.min(100, Math.max(2, Math.round(session.budget.progress_ratio * 100)))}%`,
                      }}
                    />
                  </span>
                  <span className="text-xs">
                    {session.budget.progress_label ??
                      `${Math.round(session.budget.progress_ratio * 100)}%`}
                  </span>
                </span>
              )}
            </span>
          )}
        </div>
      </div>
    </header>
  );
}
