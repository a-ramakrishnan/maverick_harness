import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import * as api from "@/api/client";
import type { HarnessEvent, SessionInfo, SessionPolicySummary } from "@/api/client";
import { ApprovalBanner } from "@/components/chat/ApprovalBanner";
import { Inspector } from "@/components/chat/Inspector";
import { HarnessStore } from "@/store/harness-store";

describe("ApprovalBanner plain titles, truthful reasons, and once-only prompts", () => {
  beforeEach(() => {
    vi.useFakeTimers();
  });
  afterEach(() => {
    vi.useRealTimers();
  });

  it("shows MCP tool name, inputs list, and MCP tool session choice inside Allow more", () => {
    const onDecide = vi.fn();
    const approval: Extract<HarnessEvent, { event_type: "ApprovalRequired" }> = {
      event_type: "ApprovalRequired",
      ts: "2026-12-15T10:00:00Z",
      call_id: "appr_mcp_1",
      tool_name: "github_create_issue",
      args: { title: "Bug" },
      reason: "Risk class 'external': requires approval in supervised mode.",
      risk_class: "external",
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

    expect(screen.getByText(/Mel wants to use/)).toBeInTheDocument();
    expect(screen.getByText("github_create_issue")).toBeInTheDocument();
    expect(screen.getByText("Bug")).toBeInTheDocument();
    act(() => {
      vi.advanceTimersByTime(500);
    });
    fireEvent.click(screen.getByRole("button", { name: /Allow more/i }));
    const sessionBtn = screen.getByRole("menuitem", {
      name: "Allow github_create_issue for this session",
    });
    expect(sessionBtn).toBeInTheDocument();
    fireEvent.click(sessionBtn);
    expect(onDecide).toHaveBeenCalledWith("allow_session");
  });

  it("hides Allow more and marks card risky on once-only hard-floor prompts", () => {
    const onDecide = vi.fn();
    const approval: Extract<HarnessEvent, { event_type: "ApprovalRequired" }> = {
      event_type: "ApprovalRequired",
      ts: "2026-12-15T10:00:00Z",
      call_id: "appr_floor_1",
      tool_name: "write_file",
      args: { path: ".maverick/mcp.json", content: "{}" },
      reason: "Hard floor: edits Mel's config.",
      risk_class: "write_local",
      policy_source: "hard_floor",
      once_only: true,
      hard_floor: true,
    };

    render(
      <ApprovalBanner
        approval={approval}
        allowSession={true}
        permissionMode="full_access"
        onDecide={onDecide}
      />,
    );

    expect(screen.getByLabelText("Approval required")).toHaveAttribute("data-risky", "true");
    expect(screen.getByText("Mel asks every time for this.")).toBeInTheDocument();
    expect(screen.getByText("Hard floor: edits Mel's config.")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Allow once" })).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /Allow more/i })).not.toBeInTheDocument();
  });

  it("shows rule reason and hides Allow more for once-only rule prompts", () => {
    const approval: Extract<HarnessEvent, { event_type: "ApprovalRequired" }> = {
      event_type: "ApprovalRequired",
      ts: "2026-12-15T10:00:00Z",
      call_id: "appr_rule_1",
      tool_name: "run_bash",
      args: { command: "psql prod" },
      reason: "[no-prod-db] Check prod queries",
      risk_class: "exec",
      policy_source: "evaluator:project_policy:no-prod-db",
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

    expect(screen.getByLabelText("Approval required")).toHaveAttribute("data-risky", "true");
    expect(screen.getByText("[no-prod-db] Check prod queries")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Allow once" })).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /Allow more/i })).not.toBeInTheDocument();
  });
});

describe("HarnessStore.decide uses server-returned permission_mode instead of guessing", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  function seedStoreWithApproval(
    toolName: string,
    extra: Partial<Extract<HarnessEvent, { event_type: "ApprovalRequired" }>> = {},
  ): HarnessStore {
    const store = new HarnessStore();
    const info: SessionInfo = {
      session_id: "sess-p5",
      title: "Policy test",
      agent_name: "build",
      model_spec: "openai:gpt-6.1-terra",
      sandbox: "local",
      permission_mode: "supervised",
      auto_approve: false,
      status: "awaiting_approval",
      turns: 1,
      input_tokens: 0,
      output_tokens: 0,
      cache_read_tokens: 0,
      requests: 0,
    };
    const ev: HarnessEvent = {
      event_type: "ApprovalRequired",
      ts: "2026-12-15T10:00:00Z",
      call_id: "call_1",
      tool_name: toolName,
      args: {},
      reason: "Needs approval",
      ...extra,
    };
    // Access internal state cleanly for focused unit test
    (store as unknown as { state: Record<string, unknown> }).state = {
      ...store.getState(),
      sessions: [info],
      events: { "sess-p5": [ev] },
    };
    return store;
  }

  it("keeps permission_mode as supervised after allow_session on an MCP tool", async () => {
    const store = seedStoreWithApproval("github_create_issue", {
      risk_class: "external",
      policy_source: "mode",
    });
    vi.spyOn(api, "submitApproval").mockResolvedValue({
      call_id: "call_1",
      approved: true,
      hard_floor: false,
      once_only: false,
      permission_mode: "supervised",
      auto_approve: false,
      allowed_tools: ["github_create_issue"],
    });

    await store.decide("sess-p5", "allow_session");

    const updated = store.getState().sessions.find((s) => s.session_id === "sess-p5");
    expect(updated?.permission_mode).toBe("supervised");
    expect(updated?.auto_approve).toBe(false);
  });

  it("keeps permission_mode unchanged after a floor approval", async () => {
    const store = seedStoreWithApproval("write_file", {
      risk_class: "write_local",
      policy_source: "hard_floor",
      once_only: true,
      hard_floor: true,
    });
    vi.spyOn(api, "submitApproval").mockResolvedValue({
      call_id: "call_1",
      approved: true,
      hard_floor: true,
      once_only: true,
      permission_mode: "supervised",
      auto_approve: false,
      allowed_tools: [],
    });

    await store.decide("sess-p5", "allow_session");

    const updated = store.getState().sessions.find((s) => s.session_id === "sess-p5");
    expect(updated?.permission_mode).toBe("supervised");
    expect(updated?.auto_approve).toBe(false);
    const events = store.getState().events["sess-p5"] ?? [];
    const resolved = events.find((e) => e.event_type === "ApprovalResolved");
    expect(resolved && resolved.event_type === "ApprovalResolved" ? resolved.decision : null).toBe(
      "allow",
    );
  });
});

describe("Inspector Permissions panel & MCP tool risk classes", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  it("displays the policy mode table, allow_always, always_ask, rules, and MCP tool classes", async () => {
    const policySummary: SessionPolicySummary = {
      mode: "auto_edits",
      class_actions: {
        read: "allow",
        write_local: "allow",
        exec: "ask",
        egress: "ask",
        external: "ask",
      },
      allowed_tools: ["github_create_issue"],
      always_ask: ["github_merge_pull_request"],
      tools: [],
      evaluators: [
        {
          name: "project_policy",
          origin: "file",
          detail: "1 rule(s) from .maverick/policy.toml (no-prod-db)",
        },
      ],
      warnings: [],
    };
    vi.spyOn(api, "getSessionPolicy").mockResolvedValue(policySummary);

    render(
      <Inspector
        sessionId="sess-p5"
        refreshKey={1}
        pins={[]}
        usage={{
          input_tokens: 100,
          output_tokens: 50,
          cache_read_tokens: 0,
          requests: 1,
          tool_calls: [],
        }}
        mcpServers={[
          {
            name: "github",
            state: "connected",
            reason: "",
            source: "user",
            transport: "http",
            read_only: false,
            runs_on_host: false,
            tool_count: 2,
            tools: ["github_search_issues", "github_merge_pull_request"],
            dropped_tools: [],
            tool_risks: {
              github_search_issues: "read",
              github_merge_pull_request: "external",
            },
            always_ask_tools: ["github_merge_pull_request"],
          },
        ]}
        onCommentLine={vi.fn()}
      />,
    );

    expect(screen.getByText("github_search_issues (read)")).toBeInTheDocument();
    expect(
      screen.getByText("github_merge_pull_request (external, always_ask)"),
    ).toBeInTheDocument();

    await waitFor(() => {
      expect(screen.getByText("auto_edits")).toBeInTheDocument();
    });
    expect(screen.getByText("write_local")).toBeInTheDocument();
    expect(screen.getByText("github_create_issue")).toBeInTheDocument();
    expect(screen.getByText("github_merge_pull_request")).toBeInTheDocument();
    expect(screen.getByText(/no-prod-db/)).toBeInTheDocument();
  });
});
