import { ShieldAlert } from "lucide-react";

import type { ApprovalDecision, HarnessEvent } from "@/api/client";
import { Button } from "@/components/ui/button";

export function ApprovalBanner({
  approval,
  onDecide,
  allowSession = true,
}: {
  approval: Extract<HarnessEvent, { event_type: "ApprovalRequired" }>;
  onDecide: (decision: ApprovalDecision) => void;
  allowSession?: boolean;
}) {
  const isEditTool = approval.tool_name === "write_file" || approval.tool_name === "edit_file";
  const allowSessionLabel = isEditTool
    ? "Allow edits for this session"
    : "Allow everything for this session";

  return (
    <section
      aria-label="Approval required"
      className="rounded-xl border border-warning/35 bg-warning/5 p-4 shadow-panel"
    >
      <div className="flex items-center gap-2">
        <ShieldAlert className="size-4 text-warning" />
        <h2 className="text-sm font-medium">
          Approval Required — <span className="font-mono text-warning">{approval.tool_name}</span>
        </h2>
      </div>
      <pre className="mt-2 max-h-32 overflow-auto rounded-md border border-border bg-background px-3 py-2 font-mono text-[11.5px] leading-relaxed">
        {JSON.stringify(approval.args, null, 2)}
      </pre>
      <p className="mt-2 text-xs text-muted-foreground">{approval.reason}</p>
      <div className="mt-3 flex flex-wrap gap-2">
        <Button size="sm" className="h-8 text-xs" onClick={() => onDecide("allow")}>
          Allow Once
        </Button>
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
