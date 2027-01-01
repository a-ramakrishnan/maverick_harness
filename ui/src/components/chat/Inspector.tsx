import {
  AlertTriangle,
  Check,
  Circle,
  FileDiff,
  FolderGit2,
  ListTodo,
  Loader2,
  Minus,
  Pin,
  Plug,
  Shield,
  SlidersHorizontal,
} from "lucide-react";
import { useEffect, useState, type ReactNode } from "react";

import {
  clearAllowedCommands,
  getSessionPolicy,
  getWorkspaceContext,
  removeAllowedCommand,
  workspaceContext as fallbackWorkspaceContext,
  type DiffScope,
  type McpServerStatus,
  type PermissionMode,
  type ProjectLspApprovalSummary,
  type ProjectMcpApprovalSummary,
  type RiskClass,
  type Sandbox,
  type SessionPolicySummary,
  type TodoItem,
  type WorkspaceContext,
} from "@/api/client";
import { ChangesPanel } from "@/components/chat/ChangesPanel";
import { BarList } from "@/components/common/BarList";
import { Tag } from "@/components/common/Tag";
import { Button } from "@/components/ui/button";
import { formatTokens } from "@/lib/harness/format";
import { cachedPct, type Usage } from "@/lib/harness/usage";
import { cn } from "@/lib/utils";

function Panel({ title, count, children }: { title: string; count?: number; children: ReactNode }) {
  return (
    <section className="border-b border-border/70 px-4 py-5">
      <h2 className="mb-3 flex items-center gap-2 text-xs font-semibold text-foreground">
        {title}
        {count !== undefined && (
          <span className="ml-auto rounded border border-border bg-card px-1.5 py-0.5 font-mono text-xs font-normal text-muted-foreground">
            {count.toString().padStart(2, "0")}
          </span>
        )}
      </h2>
      {children}
    </section>
  );
}

function Row({ label, value }: { label: string; value: ReactNode }) {
  return (
    <div className="flex items-baseline justify-between gap-3 text-xs">
      <dt className="text-muted-foreground">{label}</dt>
      <dd className="font-mono tabular-nums">{value}</dd>
    </div>
  );
}

const RISK_CLASSES: RiskClass[] = ["read", "write_local", "exec", "egress", "external"];

export function Inspector({
  sessionId,
  refreshKey,
  pins,
  todos = [],
  onClearTodos,
  usage,
  mcpServers = [],
  projectMcpApproval = null,
  projectLspApproval = null,
  busy = false,
  onResolveProjectMcp,
  onResolveProjectLsp,
  sandbox = "local",
  permissionMode,
  hasWorkspace = true,
  workspaceMissing = false,
  activeTab,
  onTabChange,
  focusDiffFile = null,
  requestedDiffScope = null,
  onCommentLine,
}: {
  sessionId: string;
  refreshKey: number;
  pins: string[];
  todos?: TodoItem[] | undefined;
  onClearTodos?: (() => void) | undefined;
  usage: Usage;
  mcpServers?: McpServerStatus[] | undefined;
  projectMcpApproval?: ProjectMcpApprovalSummary | null | undefined;
  projectLspApproval?: ProjectLspApprovalSummary | null | undefined;
  busy?: boolean | undefined;
  onResolveProjectMcp?:
    ((decision: "approve" | "decline", fingerprint: string) => void) | undefined;
  onResolveProjectLsp?:
    ((decision: "approve" | "decline", fingerprint: string) => void) | undefined;
  sandbox?: Sandbox | undefined;
  permissionMode?: PermissionMode | undefined;
  hasWorkspace?: boolean | undefined;
  workspaceMissing?: boolean | undefined;
  activeTab?: "details" | "changes" | undefined;
  onTabChange?: ((next: "details" | "changes") => void) | undefined;
  focusDiffFile?: string | null | undefined;
  requestedDiffScope?: { scope: DiffScope; seq: number } | null | undefined;
  onCommentLine: (filePath: string, lineNumber: number) => void;
}) {
  const [localTab, setLocalTab] = useState<"details" | "changes">("details");
  const tab = activeTab ?? localTab;
  const setTab = (next: "details" | "changes") => {
    setLocalTab(next);
    onTabChange?.(next);
  };
  const [policy, setPolicy] = useState<SessionPolicySummary | null>(null);
  const [wsCtx, setWsCtx] = useState<WorkspaceContext | null>(fallbackWorkspaceContext);
  const pct = cachedPct(usage.input_tokens, usage.cache_read_tokens);

  useEffect(() => {
    let active = true;
    void getWorkspaceContext(sessionId)
      .then((res) => {
        if (active) setWsCtx(res);
      })
      .catch(() => {
        if (active) setWsCtx(fallbackWorkspaceContext);
      });
    return () => {
      active = false;
    };
  }, [sessionId, refreshKey]);

  const folderless = !hasWorkspace || wsCtx?.has_workspace === false;
  const folderMissing = !folderless && (workspaceMissing || wsCtx?.exists === false);

  useEffect(() => {
    if (folderMissing) {
      setPolicy(null);
      return;
    }
    let active = true;
    void getSessionPolicy(sessionId)
      .then((res) => {
        if (active) setPolicy(res);
      })
      .catch(() => {
        // Ignore when offline or mocked out in unit tests
      });
    return () => {
      active = false;
    };
  }, [sessionId, refreshKey, permissionMode, folderMissing]);
  return (
    <aside
      aria-label="Inspector"
      className={cn(
        "hidden shrink-0 overflow-y-auto border-l border-border/80 bg-background lg:block",
        tab === "changes" ? "w-80 xl:w-96" : "w-64 xl:w-72",
      )}
    >
      <div className="flex items-center gap-1 border-b border-border px-2.5 py-2">
        <Button
          variant="ghost"
          size="sm"
          type="button"
          aria-pressed={tab === "details"}
          onClick={() => setTab("details")}
          className={cn(
            "h-7 flex-1 gap-1.5 text-xs",
            tab === "details"
              ? "bg-card text-foreground shadow-xs"
              : "text-muted-foreground hover:text-foreground",
          )}
        >
          <SlidersHorizontal className="size-3.5" /> Details
        </Button>
        <Button
          variant="ghost"
          size="sm"
          type="button"
          aria-pressed={tab === "changes"}
          onClick={() => setTab("changes")}
          className={cn(
            "h-7 flex-1 gap-1.5 text-xs",
            tab === "changes"
              ? "bg-card text-foreground shadow-xs"
              : "text-muted-foreground hover:text-foreground",
          )}
        >
          <FileDiff className="size-3.5" /> Changes
        </Button>
      </div>
      {tab === "changes" ? (
        folderless ? (
          <div className="px-4 py-6 text-xs text-muted-foreground">
            No folder is attached to this chat yet. Choose a folder to inspect or track file
            changes.
          </div>
        ) : (
          <ChangesPanel
            sessionId={sessionId}
            refreshKey={refreshKey}
            focusFile={focusDiffFile}
            requestedScope={requestedDiffScope}
            onCommentLine={onCommentLine}
          />
        )
      ) : (
        <>
          <Panel title="Pinned Rules" count={pins.length}>
            {pins.length === 0 ? (
              <p className="text-xs text-muted-foreground">
                No pinned rules. Add a <span className="font-mono text-pinned">!PIN -&gt;</span>{" "}
                line to a prompt to keep it through compaction.
              </p>
            ) : (
              <ul className="space-y-2.5">
                {pins.map((rule) => (
                  <li
                    key={rule}
                    className="flex items-start gap-2 rounded-lg border border-pinned/20 bg-pinned/5 px-2.5 py-2"
                  >
                    <Pin className="mt-0.5 size-3 shrink-0 text-pinned" />
                    <span className="min-w-0 break-words text-xs leading-relaxed text-foreground">
                      {rule}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </Panel>

          <Panel title="Todo List" count={todos.length}>
            {todos.length === 0 ? (
              <p className="text-xs text-muted-foreground">
                No active todos. Multi-step runs populate this list automatically via{" "}
                <span className="font-mono">todo_write</span>.
              </p>
            ) : (
              <div className="space-y-2.5">
                <ul className="space-y-1.5" aria-label="Session todo list">
                  {todos.map((item, idx) => (
                    <li
                      key={`${idx}-${item.text}`}
                      className="flex items-start gap-2 rounded-md border border-border/70 bg-card/70 px-2.5 py-1.5 text-xs"
                    >
                      {item.status === "completed" ? (
                        <Check
                          className="mt-0.5 size-3.5 shrink-0 text-success"
                          aria-label="completed"
                        />
                      ) : item.status === "in_progress" ? (
                        <Loader2
                          className="mt-0.5 size-3.5 shrink-0 text-info"
                          aria-label="in progress"
                        />
                      ) : (
                        <Circle
                          className="mt-0.5 size-3.5 shrink-0 text-muted-foreground"
                          aria-label="pending"
                        />
                      )}
                      <span
                        className={cn(
                          "min-w-0 flex-1 break-words leading-relaxed",
                          item.status === "completed" && "text-muted-foreground line-through",
                        )}
                      >
                        {item.text}
                      </span>
                    </li>
                  ))}
                </ul>
                {onClearTodos && (
                  <Button
                    variant="outline"
                    size="sm"
                    type="button"
                    disabled={busy}
                    onClick={onClearTodos}
                    className="h-7 w-full gap-1.5 text-xs"
                  >
                    <ListTodo className="size-3.5" />
                    Clear todos
                  </Button>
                )}
              </div>
            )}
          </Panel>

          <Panel title="Loaded Context">
            {folderless ? (
              <div className="space-y-1 text-xs text-muted-foreground">
                <p className="font-medium text-foreground">No folder attached</p>
                <p className="leading-snug">
                  This chat can talk and use the web. Choose a folder when you want Mel to work on
                  files or run commands.
                </p>
              </div>
            ) : wsCtx ? (
              wsCtx.exists === false ? (
                <div
                  role="alert"
                  className="space-y-1.5 rounded-md border border-destructive/35 bg-destructive/10 p-2.5 text-xs"
                >
                  <p className="flex items-center gap-1.5 font-medium text-destructive">
                    <AlertTriangle className="size-3.5 shrink-0" />
                    Folder deleted
                  </p>
                  <p className="break-all font-mono text-xs text-foreground/80">
                    {wsCtx.workspace}
                  </p>
                  <p className="text-xs leading-snug text-muted-foreground">
                    {wsCtx.missing_reason ||
                      "This chat's folder no longer exists on disk. Start a new session in an existing folder."}
                  </p>
                </div>
              ) : (
                <div className="space-y-3">
                  <p
                    className="flex items-center gap-2 border-b border-border/50 py-1.5 font-mono text-xs last:border-0"
                    title={wsCtx.workspace}
                  >
                    <FolderGit2 className="size-3.5 shrink-0 text-muted-foreground" />
                    <span className="truncate">{wsCtx.workspace}</span>
                  </p>
                  <ul className="space-y-1">
                    {wsCtx.instruction_files.map((f) => (
                      <li
                        key={f.name}
                        className="flex items-center gap-2 border-b border-border/50 py-1.5 font-mono text-xs last:border-0"
                      >
                        {f.detected ? (
                          <Check className="size-3.5 text-success" />
                        ) : (
                          <Minus className="size-3.5 text-muted-foreground" />
                        )}
                        {f.name}
                        <span className="ml-auto font-sans text-xs text-muted-foreground">
                          {f.detected ? "detected" : "not found"}
                        </span>
                      </li>
                    ))}
                  </ul>
                  <div>
                    <p className="mb-1.5 font-mono text-xs text-muted-foreground">
                      .maverick/skills/
                    </p>
                    <div className="flex flex-wrap gap-1">
                      {wsCtx.skills.length > 0 ? (
                        wsCtx.skills.map((skill) => (
                          <Tag key={skill} tone="info">
                            {skill}
                          </Tag>
                        ))
                      ) : (
                        <span className="text-xs text-muted-foreground">None detected</span>
                      )}
                    </div>
                  </div>
                </div>
              )
            ) : (
              <p className="text-xs text-muted-foreground">
                The engine did not report a workspace.
              </p>
            )}
          </Panel>

          <Panel title="MCP Servers" count={mcpServers.length}>
            {projectMcpApproval && (
              <div className="mb-3 space-y-2 rounded-md border border-warning/40 bg-warning/10 p-2.5 text-xs">
                <p className="font-medium text-foreground">
                  {projectMcpApproval.state === "changed"
                    ? "Project MCP config changed"
                    : "Project MCP awaiting approval"}
                </p>
                <p className="truncate font-mono text-xs text-muted-foreground">
                  {projectMcpApproval.config_path}
                </p>
                <ul className="space-y-1.5">
                  {projectMcpApproval.servers
                    .filter((s) => !s.disabled)
                    .map((s) => (
                      <li key={s.name} className="space-y-0.5 text-xs">
                        <div className="font-mono font-medium">
                          {s.name} ({s.transport})
                        </div>
                        {s.command_display && (
                          <div className="break-all font-mono text-xs text-muted-foreground">
                            {s.command_display}
                          </div>
                        )}
                        {s.url_display && (
                          <div className="break-all font-mono text-xs text-muted-foreground">
                            {s.url_display}
                          </div>
                        )}
                        {s.env_vars.length > 0 && (
                          <div className="flex flex-wrap gap-1 pt-0.5">
                            {s.env_vars.map((v) => (
                              <Tag
                                key={v}
                                tone={s.sensitive_env_vars.includes(v) ? "danger" : "neutral"}
                              >
                                {v}
                              </Tag>
                            ))}
                          </div>
                        )}
                        {s.runs_on_host && (
                          <div className="text-xs text-amber-600 dark:text-amber-400">
                            Runs on this machine
                          </div>
                        )}
                        {s.risk_summary && (
                          <div className="break-words font-mono text-xs text-muted-foreground">
                            risk: {s.risk_summary}
                          </div>
                        )}
                        {s.always_ask && s.always_ask.length > 0 && (
                          <div className="break-words font-mono text-xs text-muted-foreground">
                            always_ask: {s.always_ask.join(", ")}
                          </div>
                        )}
                        {s.risk_read_warning && (
                          <div className="text-xs text-amber-600 dark:text-amber-400">
                            {s.risk_read_warning}
                          </div>
                        )}
                        {s.dynamic_runner_warning && (
                          <div className="text-xs text-destructive">{s.dynamic_runner_warning}</div>
                        )}
                        {s.repo_code_warning && (
                          <div className="text-xs text-amber-600 dark:text-amber-400">
                            {s.repo_code_warning}
                          </div>
                        )}
                      </li>
                    ))}
                </ul>
                {onResolveProjectMcp && (
                  <div className="flex items-center gap-1.5 pt-1">
                    <Button
                      size="sm"
                      type="button"
                      disabled={busy}
                      onClick={() => onResolveProjectMcp("approve", projectMcpApproval.fingerprint)}
                      className="h-7 flex-1 text-xs"
                    >
                      Approve
                    </Button>
                    <Button
                      size="sm"
                      variant="outline"
                      type="button"
                      disabled={busy}
                      onClick={() => onResolveProjectMcp("decline", projectMcpApproval.fingerprint)}
                      className="h-7 flex-1 text-xs"
                    >
                      Decline
                    </Button>
                  </div>
                )}
              </div>
            )}
            {projectLspApproval && projectLspApproval.needs_approval && (
              <div className="mb-2.5 space-y-2 rounded-md border border-amber-500/40 bg-amber-500/10 p-2.5 text-xs">
                <div className="flex items-start justify-between gap-2">
                  <div className="font-medium text-foreground">
                    {projectLspApproval.status === "changed"
                      ? "Project LSP changed since approval"
                      : "Project LSP awaiting approval"}
                  </div>
                  <Tag tone="warning">{projectLspApproval.status}</Tag>
                </div>
                <p className="text-xs text-muted-foreground">
                  Approve once to allow project-local language servers, Python, and TypeScript in
                  this workspace.
                </p>
                <ul className="space-y-1">
                  {projectLspApproval.artifacts.map((art) => (
                    <li
                      key={`${art.kind}-${art.path}`}
                      className="rounded border border-border/60 bg-background/60 px-2 py-1 text-xs"
                    >
                      <span className="font-medium">{art.label}: </span>
                      <span className="break-all font-mono text-xs text-muted-foreground">
                        {art.path}
                      </span>
                    </li>
                  ))}
                </ul>
                {onResolveProjectLsp && (
                  <div className="flex items-center gap-1.5 pt-1">
                    <Button
                      size="sm"
                      type="button"
                      disabled={busy}
                      onClick={() => onResolveProjectLsp("approve", projectLspApproval.fingerprint)}
                      className="h-7 flex-1 text-xs"
                    >
                      Approve LSP
                    </Button>
                    <Button
                      size="sm"
                      variant="outline"
                      type="button"
                      disabled={busy}
                      onClick={() => onResolveProjectLsp("decline", projectLspApproval.fingerprint)}
                      className="h-7 flex-1 text-xs"
                    >
                      Decline
                    </Button>
                  </div>
                )}
              </div>
            )}
            {mcpServers.length === 0 ? (
              <p className="text-xs text-muted-foreground">No MCP servers configured.</p>
            ) : (
              <ul className="space-y-2">
                {mcpServers.map((srv) => (
                  <li
                    key={srv.name}
                    className="space-y-1 rounded-md border border-border/60 bg-card/50 px-2.5 py-2 text-xs"
                  >
                    <div className="flex items-center gap-1.5">
                      <Plug className="size-3 shrink-0 text-muted-foreground" />
                      <span className="truncate font-mono text-xs font-medium">{srv.name}</span>
                      <Tag
                        className="ml-auto"
                        tone={
                          srv.state === "connected"
                            ? "success"
                            : srv.state === "failed"
                              ? "danger"
                              : srv.state === "pending_approval"
                                ? "warning"
                                : "neutral"
                        }
                      >
                        {srv.state === "connected"
                          ? `${srv.tool_count} ${srv.tool_count === 1 ? "tool" : "tools"}`
                          : srv.state === "pending_approval"
                            ? "awaiting approval"
                            : srv.state}
                      </Tag>
                    </div>
                    {srv.reason && (
                      <p className="break-words text-xs leading-snug text-muted-foreground">
                        {srv.reason}
                      </p>
                    )}
                    {sandbox === "docker" && srv.runs_on_host && (
                      <p className="text-xs text-amber-600 dark:text-amber-400">
                        Runs on this machine
                      </p>
                    )}
                    {srv.state === "connected" && srv.tools.length > 0 && (
                      <div className="flex flex-wrap gap-1 pt-0.5">
                        {srv.tools.map((t) => {
                          const cls = srv.tool_risks?.[t];
                          const isAlways = srv.always_ask_tools?.includes(t) ?? false;
                          const label = cls
                            ? isAlways
                              ? `${t} (${cls}, always_ask)`
                              : `${t} (${cls})`
                            : isAlways
                              ? `${t} (always_ask)`
                              : t;
                          return (
                            <Tag
                              key={t}
                              tone={isAlways ? "danger" : cls === "read" ? "info" : "neutral"}
                            >
                              {label}
                            </Tag>
                          );
                        })}
                      </div>
                    )}
                    {srv.dropped_tools && srv.dropped_tools.length > 0 && (
                      <p className="break-words text-xs text-muted-foreground">
                        Dropped: {srv.dropped_tools.join("; ")}
                      </p>
                    )}
                    {srv.warnings && srv.warnings.length > 0 && (
                      <p className="break-words text-xs text-amber-600 dark:text-amber-400">
                        Warning: {srv.warnings.join("; ")}
                      </p>
                    )}
                  </li>
                ))}
              </ul>
            )}
          </Panel>

          <Panel title="Permissions">
            {policy ? (
              <div className="space-y-2.5 text-xs">
                <div className="flex items-center gap-1.5">
                  <Shield className="size-3.5 shrink-0 text-muted-foreground" />
                  <span className="text-muted-foreground">Mode</span>
                  <Tag
                    className="ml-auto"
                    tone={
                      policy.mode === "full_access"
                        ? "danger"
                        : policy.mode === "auto_edits"
                          ? "warning"
                          : "neutral"
                    }
                  >
                    {policy.mode}
                  </Tag>
                </div>
                {policy.provenance_check && (
                  <div className="flex items-center justify-between text-xs">
                    <span className="text-muted-foreground">Provenance check</span>
                    <Tag
                      tone={
                        policy.provenance_check === "always"
                          ? "info"
                          : policy.provenance_check === "off"
                            ? "danger"
                            : "neutral"
                      }
                    >
                      {policy.provenance_check}
                    </Tag>
                  </div>
                )}
                {policy.auto_allow_read_only_commands !== undefined && (
                  <div className="flex items-center justify-between text-xs">
                    <span className="text-muted-foreground">Read-only commands</span>
                    <Tag tone={policy.auto_allow_read_only_commands ? "success" : "neutral"}>
                      {policy.auto_allow_read_only_commands ? "on" : "off"}
                    </Tag>
                  </div>
                )}
                <dl className="space-y-1 rounded-md border border-border/60 bg-card/50 px-2.5 py-2">
                  {RISK_CLASSES.map((cls) => {
                    const action = policy.class_actions[cls] ?? "ask";
                    return (
                      <div key={cls} className="flex items-center justify-between text-xs">
                        <dt className="font-mono text-muted-foreground">{cls}</dt>
                        <dd>
                          <Tag tone={action === "allow" ? "success" : "warning"}>{action}</Tag>
                        </dd>
                      </div>
                    );
                  })}
                </dl>
                {policy.allowed_commands && policy.allowed_commands.length > 0 && (
                  <div className="space-y-1.5" aria-label="Allowed commands in this project">
                    <div className="flex items-center justify-between gap-2">
                      <p className="text-xs text-muted-foreground">
                        Allowed commands ({policy.allowed_commands.length})
                      </p>
                      <button
                        type="button"
                        className="text-xs text-destructive hover:underline"
                        onClick={() => {
                          void clearAllowedCommands(sessionId).then(() =>
                            getSessionPolicy(sessionId).then((res) => setPolicy(res)),
                          );
                        }}
                      >
                        Remove all
                      </button>
                    </div>
                    <ul className="space-y-1">
                      {policy.allowed_commands.map((entry) => (
                        <li
                          key={entry.id}
                          className="flex items-start justify-between gap-1.5 rounded border border-border/60 bg-card/50 px-2 py-1.5 text-xs"
                        >
                          <div className="min-w-0 flex-1">
                            <p className="break-all font-mono text-foreground">{entry.command}</p>
                            <p className="mt-0.5 text-xs text-muted-foreground">
                              {entry.cwd_rel !== "." ? `${entry.cwd_rel} · ` : ""}
                              {entry.sandbox_type}
                            </p>
                          </div>
                          <button
                            type="button"
                            aria-label={`Remove allowed command ${entry.command}`}
                            className="shrink-0 text-xs text-muted-foreground hover:text-destructive"
                            onClick={() => {
                              void removeAllowedCommand(entry.id).then(() =>
                                getSessionPolicy(sessionId).then((res) => setPolicy(res)),
                              );
                            }}
                          >
                            Remove
                          </button>
                        </li>
                      ))}
                    </ul>
                  </div>
                )}
                {policy.allowed_tools.length > 0 && (
                  <div className="space-y-1">
                    <p className="text-xs text-muted-foreground">Allow always</p>
                    <div className="flex flex-wrap gap-1">
                      {policy.allowed_tools.map((t) => (
                        <Tag key={t} tone="info">
                          {t}
                        </Tag>
                      ))}
                    </div>
                  </div>
                )}
                {policy.always_ask.length > 0 && (
                  <div className="space-y-1">
                    <p className="text-xs text-muted-foreground">Always ask</p>
                    <div className="flex flex-wrap gap-1">
                      {policy.always_ask.map((t) => (
                        <Tag key={t} tone="danger">
                          {t}
                        </Tag>
                      ))}
                    </div>
                  </div>
                )}
                {policy.evaluators.length > 0 && (
                  <div className="space-y-1">
                    <p className="text-xs text-muted-foreground">Rules &amp; plugins</p>
                    <ul className="space-y-1 text-xs text-muted-foreground">
                      {policy.evaluators.map((ev) => (
                        <li
                          key={`${ev.origin}-${ev.name}`}
                          className="break-words font-mono text-xs"
                        >
                          [{ev.origin}] {ev.name}
                          {ev.detail ? `: ${ev.detail}` : ""}
                        </li>
                      ))}
                    </ul>
                  </div>
                )}
                {policy.warnings.length > 0 && (
                  <div className="space-y-1">
                    {policy.warnings.map((w, i) => (
                      <p key={i} className="break-words text-xs text-amber-600 dark:text-amber-400">
                        {w}
                      </p>
                    ))}
                  </div>
                )}
              </div>
            ) : folderMissing ? (
              <p className="text-xs text-muted-foreground">
                Unavailable — this chat&apos;s folder was deleted.
              </p>
            ) : (
              <p className="text-xs text-muted-foreground">Loading policy…</p>
            )}
          </Panel>

          <Panel title="Session Usage">
            <dl className="space-y-2.5">
              <Row label="Input tokens" value={formatTokens(usage.input_tokens)} />
              <div>
                <Row
                  label="Cached tokens"
                  value={
                    <>
                      {formatTokens(usage.cache_read_tokens)}{" "}
                      <span className="text-success">{pct}%</span>
                    </>
                  }
                />
                <div
                  role="progressbar"
                  aria-label="Cached tokens"
                  aria-valuenow={pct}
                  aria-valuemin={0}
                  aria-valuemax={100}
                  className="mt-1.5 h-1.5 overflow-hidden rounded-full bg-muted"
                >
                  <div className="h-full rounded-full bg-success" style={{ width: `${pct}%` }} />
                </div>
              </div>
              <Row label="Output tokens" value={formatTokens(usage.output_tokens)} />
              <Row label="Total steps" value={usage.requests} />
            </dl>
            <h3 className="mt-4 mb-2 text-xs text-muted-foreground">Tool calls</h3>
            <BarList
              data={usage.tool_calls.map((t) => ({ label: t.tool_name, value: t.count }))}
              empty="No tool calls yet"
            />
          </Panel>
        </>
      )}
    </aside>
  );
}
