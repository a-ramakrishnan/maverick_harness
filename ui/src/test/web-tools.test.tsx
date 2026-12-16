import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import type { HarnessEvent } from "@/api/client";
import { ApprovalBanner } from "@/components/chat/ApprovalBanner";

describe("ApprovalBanner web_fetch and web_search prompts", () => {
  it("displays URL, egress tag, and per-tool session button for web_fetch", () => {
    const onDecide = vi.fn();
    const approval: Extract<HarnessEvent, { event_type: "ApprovalRequired" }> = {
      event_type: "ApprovalRequired",
      ts: "2026-12-16T10:00:00Z",
      call_id: "appr_wf_1",
      tool_name: "web_fetch",
      args: { url: "https://docs.python.org/3/library/asyncio.html" },
      reason: "Risk class 'egress': requires approval in supervised mode.",
      risk_class: "egress",
      policy_source: "mode",
      once_only: false,
      hard_floor: false,
    };

    render(
      <ApprovalBanner
        approval={approval}
        allowSession={true}
        permissionMode="supervised"
        onDecide={onDecide}
      />,
    );

    expect(screen.getByText("egress")).toBeInTheDocument();
    expect(screen.getByText("URL:")).toBeInTheDocument();
    expect(screen.getByText("https://docs.python.org/3/library/asyncio.html")).toBeInTheDocument();

    const sessionBtn = screen.getByRole("button", {
      name: "Allow web_fetch for this session",
    });
    expect(sessionBtn).toBeInTheDocument();
    fireEvent.click(sessionBtn);
    expect(onDecide).toHaveBeenCalledWith("allow_session");
  });

  it("displays Query and per-tool session button for web_search", () => {
    const onDecide = vi.fn();
    const approval: Extract<HarnessEvent, { event_type: "ApprovalRequired" }> = {
      event_type: "ApprovalRequired",
      ts: "2026-12-16T10:00:00Z",
      call_id: "appr_ws_1",
      tool_name: "web_search",
      args: { query: "pydantic ai ssrf", max_results: 5 },
      reason: "Risk class 'egress': requires approval in auto_edits mode.",
      risk_class: "egress",
      policy_source: "mode",
      once_only: false,
      hard_floor: false,
    };

    render(
      <ApprovalBanner
        approval={approval}
        allowSession={true}
        permissionMode="auto_edits"
        onDecide={onDecide}
      />,
    );

    expect(screen.getByText("egress")).toBeInTheDocument();
    expect(screen.getByText("Query:")).toBeInTheDocument();
    expect(screen.getByText("pydantic ai ssrf")).toBeInTheDocument();
    expect(
      screen.getByRole("button", { name: "Allow web_search for this session" }),
    ).toBeInTheDocument();
  });

  it("hides session button when a url_hosts rule marks web_fetch once-only", () => {
    const approval: Extract<HarnessEvent, { event_type: "ApprovalRequired" }> = {
      event_type: "ApprovalRequired",
      ts: "2026-12-16T10:00:00Z",
      call_id: "appr_wf_rule_1",
      tool_name: "web_fetch",
      args: { url: "https://staging.example.com/status" },
      reason: "Confirm before fetching staging.",
      risk_class: "egress",
      policy_source: "evaluator:project_policy:ask-staging-host",
      once_only: true,
    };

    render(
      <ApprovalBanner
        approval={approval}
        allowSession={true}
        permissionMode="full_access"
        onDecide={vi.fn()}
      />,
    );

    expect(screen.getByText("https://staging.example.com/status")).toBeInTheDocument();
    expect(screen.getByText(/why: rule ask-staging-host/i)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Allow once only" })).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /for this session/i })).not.toBeInTheDocument();
  });
});
