import { ShieldAlert } from "lucide-react";

import type { ApprovalDecision, HarnessEvent, PermissionMode, RiskClass } from "@/api/client";
import { Tag } from "@/components/common/Tag";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";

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
  if (source === "mode") return mode ? `mode (${mode})` : "mode";
  if (source === "read") return "read-only";
  if (source === "allowed_tools") return "allowed for session";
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

export function ApprovalBanner({
  approval,
  onDecide,
  allowSession = true,
  permissionMode,
}: {
  approval: Extract<HarnessEvent, { event_type: "ApprovalRequired" }>;
  onDecide: (decision: ApprovalDecision) => void;
  allowSession?: boolean;
  permissionMode?: PermissionMode | undefined;
}) {
  const isOnceOnly = Boolean(approval.once_only || approval.hard_floor);
  const isEditTool = approval.tool_name === "write_file" || approval.tool_name === "edit_file";
  const isPerToolAllow =
    approval.tool_name === "web_fetch" ||
    approval.tool_name === "web_search" ||
    !BUILTIN_TOOL_NAMES.has(approval.tool_name);
  const allowSessionLabel = isEditTool
    ? "Allow edits for this session"
    : isPerToolAllow
      ? `Allow ${approval.tool_name} for this session`
      : "Allow everything for this session";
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
        {approval.risk_class && (
          <Tag tone={riskTone(approval.risk_class)}>{approval.risk_class}</Tag>
        )}
        {whyLabel && <span className="text-[11px] text-muted-foreground">why: {whyLabel}</span>}
      </div>
      {webTarget && (
        <div className="mt-2 flex items-baseline gap-1.5 rounded-md border border-border bg-background/80 px-3 py-1.5 text-xs">
          <span className="shrink-0 font-medium text-muted-foreground">{webTarget.label}:</span>
          <span className="min-w-0 break-all font-mono text-foreground">{webTarget.value}</span>
        </div>
      )}
      <pre className="mt-2 max-h-32 overflow-auto rounded-md border border-border bg-background px-3 py-2 font-mono text-[11.5px] leading-relaxed">
        {JSON.stringify(approval.args, null, 2)}
      </pre>
      <p className="mt-2 text-xs text-muted-foreground">{approval.reason}</p>
      <div className="mt-3 flex flex-wrap items-center gap-2">
        <Button size="sm" className="h-8 text-xs" onClick={() => onDecide("allow")}>
          {isOnceOnly ? "Allow once only" : "Allow Once"}
        </Button>
        {!isOnceOnly && (
          <Button
            size="sm"
            variant="outline"
            className="h-8 text-xs"
            disabled={!allowSession}
            title={
              allowSession ? "" : "Disabled unless the server starts with --allow-api-auto-approve"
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
      </div>
    </section>
  );
}
