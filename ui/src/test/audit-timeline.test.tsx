import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import type { HarnessEvent } from "@/api/client";
import { TimelineCard } from "@/components/chat/Timeline";
import { buildTimeline } from "@/lib/harness/timeline";

describe("PermissionDecision timeline rendering", () => {
  it("folds PermissionDecision events into timeline items and renders outcome, who, and why", () => {
    const events: HarnessEvent[] = [
      {
        event_type: "PermissionDecision",
        ts: "2026-12-16T10:00:00Z",
        tool_name: "write_file",
        tool_call_id: "cid_1",
        args: { path: "src/app.py" },
        risk_class: "write_local",
        outcome: "approved_session",
        source: "mode",
        reason: "Requires approval in supervised mode.",
        decided_by: "user_web",
        agent_name: "build",
      },
      {
        event_type: "PermissionDecision",
        ts: "2026-12-16T10:00:01Z",
        tool_name: "run_bash",
        tool_call_id: "cid_2",
        args: { command: "psql prod" },
        risk_class: "exec",
        outcome: "denied_rule",
        source: "evaluator:project_policy:no-prod-db",
        reason: "Never query prod.",
        decided_by: "policy",
        agent_name: "explore",
      },
    ];

    const items = buildTimeline(events);
    expect(items).toHaveLength(2);
    expect(items[0]?.kind).toBe("decision");
    expect(items[1]?.kind).toBe("decision");

    render(
      <div>
        {items.map((item) => (
          <TimelineCard key={item.id} item={item} />
        ))}
      </div>,
    );

    expect(screen.getByLabelText("Permission decision for write_file")).toBeInTheDocument();
    expect(screen.getByText("approved (session)")).toBeInTheDocument();
    expect(screen.getByText(/by you \(Web UI\)/)).toBeInTheDocument();
    expect(screen.getByText("denied (rule)")).toBeInTheDocument();
    expect(screen.getByText(/evaluator:project_policy:no-prod-db/)).toBeInTheDocument();
    expect(screen.getByText("[explore]")).toBeInTheDocument();
  });
});
