import { FileDiff, ShieldAlert } from "lucide-react";

import type { ApprovalDecision, HarnessEvent, PermissionMode, RiskClass } from "@/api/client";
import { Tag } from "@/components/common/Tag";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";

function formatFileSize(bytes: number): string {
  const safe = Math.max(0, bytes);
  if (safe < 1024) return `${safe} B`;
  if (safe < 1024 * 1024) return `${(safe / 1024).toFixed(1)} KB`;
  return `${(safe / (1024 * 1024)).toFixed(1)} MB`;
}

const BUILTIN_TOOL_NAMES = new Set([
  "read_file",
  "glob_files",
  "grep_search",
  "load_skill",
  "recall_output",
  "write_file",
  "edit_file",
  "run_bash",
  "delegate_task",
  "web_fetch",
  "web_search",
]);

function riskTone(risk?: RiskClass): "info" | "warning" | "danger" | "neutral" {
  switch (risk) {
    case "read":
      return "info";
    case "write_local":
      return "warning";
    case "exec":
    case "egress":
    case "external":
      return "danger";
    default:
      return "neutral";
  }
}

function formatWhyLabel(source?: string, mode?: PermissionMode): string {
  if (!source) return "";
  if (source === "hard_floor") return "hard floor";
  if (source === "hard_deny") return "hard deny";
  if (source === "provenance") return "agent-written file";
  if (source === "plan_mode") return "plan mode";
  if (source === "mode") return mode ? `mode (${mode})` : "mode";
  if (source === "read") return "read-only";
  if (source === "allowed_tools") return "allowed for session";
  if (source === "project_allowlist") return "allowed for this project";
  if (source === "read_only_command") return "read-only command";
  if (source === "git_viewing_session") return "Git viewing (session)";
  if (source.startsWith("evaluator:")) {
    const rest = source.slice("evaluator:".length);
    if (rest.startsWith("broken:")) {
      return `policy error (${rest.slice("broken:".length)})`;
    }
    const colonIdx = rest.indexOf(":");
    if (colonIdx !== -1) {
      return `rule ${rest.slice(colonIdx + 1)}`;
    }
    return `evaluator ${rest}`;
  }
  return source;
}

export type ApprovalBannerSurface = "browser" | "desktop" | "vscode";

function detectApprovalSurface(): ApprovalBannerSurface {
  if (typeof navigator !== "undefined" && /\bElectron\b/i.test(navigator.userAgent)) {
    return "desktop";
  }
  return "browser";
}

export function ApprovalBanner({
  approval,
  pendingCount,
  onDecide,
  onViewDiff,
  onOpenPreviewDiff,
  allowSession = true,
  permissionMode,
  surface,
}: {
  approval: Extract<HarnessEvent, { event_type: "ApprovalRequired" }>;
  pendingCount?: number | undefined;
  onDecide: (decision: ApprovalDecision) => void;
  onViewDiff?: ((filePath: string) => void) | undefined;
  onOpenPreviewDiff?: (() => void) | undefined;
  allowSession?: boolean;
  permissionMode?: PermissionMode | undefined;
  surface?: ApprovalBannerSurface | undefined;
}) {
  const effectiveSurface = surface ?? detectApprovalSurface();
  const provenanceFiles = approval.provenance ?? [];
  const isProvenance = approval.policy_source === "provenance" || provenanceFiles.length > 0;
  const isOnceOnly = Boolean(approval.once_only || approval.hard_floor || isProvenance);
  const isEditTool = approval.tool_name === "write_file" || approval.tool_name === "edit_file";
  const isWebTool = approval.tool_name === "web_fetch" || approval.tool_name === "web_search";
  const isPerToolAllow = isWebTool || !BUILTIN_TOOL_NAMES.has(approval.tool_name);
  const canAllowSessionWithoutFlag = isEditTool || isWebTool;
  const allowSessionDisabled = !allowSession && !canAllowSessionWithoutFlag;
  const canAlwaysAllowProject =
    !isOnceOnly && approval.tool_name === "run_bash" && Boolean(approval.always_allow_eligible);
  const canAllowGitViewingSession =
    !isOnceOnly &&
    approval.tool_name === "run_bash" &&
    Boolean(approval.git_viewing_session_eligible);
  const commandText =
    approval.tool_name === "run_bash" && typeof approval.args["command"] === "string"
      ? approval.args["command"]
      : "";
  const allowSessionLabel = isEditTool
    ? "Allow edits for this session"
    : isPerToolAllow
      ? `Allow ${approval.tool_name} for this session`
      : "Allow everything for this session";
  const allowUntilChangedLabel =
    provenanceFiles.length > 1
      ? "Allow these files until they change"
      : "Allow this file until it changes";
  const whyLabel = formatWhyLabel(approval.policy_source, permissionMode);
  const webTarget =
    approval.tool_name === "web_fetch" && typeof approval.args["url"] === "string"
      ? { label: "URL", value: approval.args["url"] }
      : approval.tool_name === "web_search" && typeof approval.args["query"] === "string"
        ? { label: "Query", value: approval.args["query"] }
        : null;

  return (
    <section
      aria-label="Approval required"
      className={cn(
        "rounded-xl border p-4 shadow-panel",
        isOnceOnly ? "border-destructive/40 bg-destructive/5" : "border-warning/35 bg-warning/5",
      )}
    >
      <div className="flex flex-wrap items-center gap-2">
        <ShieldAlert className={cn("size-4", isOnceOnly ? "text-destructive" : "text-warning")} />
        <h2 className="text-sm font-medium">
          Approval Required —{" "}
          <span className={cn("font-mono", isOnceOnly ? "text-destructive" : "text-warning")}>
            {approval.tool_name}
          </span>
        </h2>
        {pendingCount !== undefined && pendingCount > 1 && (
          <Tag tone="warning">1 of {pendingCount}</Tag>
        )}
        {approval.risk_class && (
          <Tag tone={riskTone(approval.risk_class)}>{approval.risk_class}</Tag>
        )}
        {whyLabel && <span className="text-[11px] text-muted-foreground">why: {whyLabel}</span>}
      </div>
      {provenanceFiles.length > 0 && (
        <div className="mt-2.5 space-y-2" aria-label="Agent-written files">
          {provenanceFiles.map((item) => (
            <div
              key={item.path}
              className="rounded-md border border-destructive/30 bg-background/90 p-2.5 text-xs"
            >
              <div className="flex flex-wrap items-center justify-between gap-2">
                <p className="font-medium text-foreground">{item.reason_note}</p>
                <div className="flex items-center gap-2">
                  <span className="font-mono text-[10.5px] text-muted-foreground">
                    {formatFileSize(item.size_bytes)}
                    {item.is_binary ? " · binary" : ""}
                  </span>
                  {item.in_workspace && onViewDiff && (
                    <Button
                      type="button"
                      size="sm"
                      variant="ghost"
                      className="h-6 gap-1 px-1.5 text-[11px] text-primary"
                      onClick={() => onViewDiff(item.rel_path ?? item.display_path)}
                    >
                      <FileDiff className="size-3" /> View diff
                    </Button>
                  )}
                </div>
              </div>
              {item.is_binary ? (
                <p className="mt-1.5 font-mono text-[11px] text-muted-foreground">
                  Binary file ({formatFileSize(item.size_bytes)}) — no preview
                </p>
              ) : (
                <pre className="mt-1.5 max-h-48 overflow-auto rounded border border-border/70 bg-muted/30 px-2.5 py-2 font-mono text-[11px] leading-relaxed">
                  {item.preview_lines.length > 0 ? item.preview_lines.join("\n") : "(empty file)"}
                  {item.truncated
                    ? `\n… (${Math.max(0, item.total_lines - item.preview_lines.length)} more lines)`
                    : ""}
                </pre>
              )}
            </div>
          ))}
        </div>
      )}
      {webTarget && (
        <div className="mt-2 flex items-baseline gap-1.5 rounded-md border border-border bg-background/80 px-3 py-1.5 text-xs">
          <span className="shrink-0 font-medium text-muted-foreground">{webTarget.label}:</span>
          <span className="min-w-0 break-all font-mono text-foreground">{webTarget.value}</span>
        </div>
      )}
      <pre className="mt-2 max-h-32 overflow-auto rounded-md border border-border bg-background px-3 py-2 font-mono text-[11.5px] leading-relaxed">
        {JSON.stringify(approval.args, null, 2)}
      </pre>
      {provenanceFiles.length === 0 && (
        <p className="mt-2 text-xs text-muted-foreground">{approval.reason}</p>
      )}
      {canAlwaysAllowProject && (
        <p className="mt-1.5 text-[11px] text-muted-foreground">
          Always allow runs exact command{" "}
          <span className="font-mono text-foreground">{commandText}</span> in{" "}
          <span className="font-medium text-foreground">
            {approval.project_name || approval.project_root || "this project"}
          </span>
          {approval.command_cwd && approval.command_cwd !== "."
            ? ` (folder: ${approval.command_cwd})`
            : ""}
          .
        </p>
      )}
      <div className="mt-3 flex flex-wrap items-center gap-2">
        <Button size="sm" className="h-8 text-xs" onClick={() => onDecide("allow")}>
          {isProvenance ? "Allow once" : isOnceOnly ? "Allow once only" : "Allow Once"}
        </Button>
        {canAllowGitViewingSession && (
          <Button
            size="sm"
            variant="outline"
            className="h-8 text-xs"
            onClick={() => onDecide("allow_git_viewing_session")}
          >
            Allow Git viewing commands in this session
          </Button>
        )}
        {canAlwaysAllowProject && (
          <Button
            size="sm"
            variant="outline"
            className="h-8 text-xs"
            onClick={() => onDecide("allow_project")}
          >
            Always allow in this project
          </Button>
        )}
        {isProvenance && (
          <Button
            size="sm"
            variant="outline"
            className="h-8 text-xs"
            onClick={() => onDecide("allow_until_changed")}
          >
            {allowUntilChangedLabel}
          </Button>
        )}
        {!isOnceOnly && (
          <Button
            size="sm"
            variant="outline"
            className="h-8 text-xs"
            disabled={allowSessionDisabled}
            title={
              allowSessionDisabled
                ? "Disabled unless the server starts with --allow-api-auto-approve"
                : ""
            }
            onClick={() => onDecide("allow_session")}
          >
            {allowSessionLabel}
          </Button>
        )}
        <Button
          size="sm"
          variant="outline"
          className="h-8 border-destructive/40 text-xs text-destructive hover:bg-destructive/10 hover:text-destructive"
          onClick={() => onDecide("deny")}
        >
          Deny
        </Button>
        {isEditTool && onOpenPreviewDiff && (
          <Button
            size="sm"
            variant="ghost"
            className="h-8 gap-1.5 text-xs text-primary"
            onClick={onOpenPreviewDiff}
          >
            <FileDiff className="size-3.5" /> Open diff
          </Button>
        )}
      </div>
      {!isOnceOnly && allowSessionDisabled && (
        <p className="mt-2 text-[11px] text-muted-foreground">
          {effectiveSurface === "vscode" ? (
            <>
              Enable{" "}
              <code className="rounded bg-muted px-1 py-0.5 font-mono text-[10.5px] text-foreground">
                mel.allowApiAutoApprove
              </code>{" "}
              in VS Code settings to enable &ldquo;{allowSessionLabel}&rdquo;.
            </>
          ) : effectiveSurface === "desktop" ? (
            <>
              &ldquo;{allowSessionLabel}&rdquo; is off in Mel Desktop (enable{" "}
              <code className="rounded bg-muted px-1 py-0.5 font-mono text-[10.5px] text-foreground">
                allowApiAutoApprove
              </code>{" "}
              in{" "}
              <code className="rounded bg-muted px-1 py-0.5 font-mono text-[10.5px] text-foreground">
                settings.json
              </code>{" "}
              to turn it on).
            </>
          ) : (
            <>
              Restart with{" "}
              <code className="rounded bg-muted px-1 py-0.5 font-mono text-[10.5px] text-foreground">
                mel --serve --allow-api-auto-approve
              </code>{" "}
              to enable &ldquo;{allowSessionLabel}&rdquo;.
            </>
          )}
        </p>
      )}
    </section>
  );
}
