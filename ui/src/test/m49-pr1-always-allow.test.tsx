import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import * as api from "@/api/client";
import type { HarnessEvent, SessionPolicySummary } from "@/api/client";
import { ApprovalBanner } from "@/components/chat/ApprovalBanner";
import { Inspector } from "@/components/chat/Inspector";
import { TimelineCard } from "@/components/chat/Timeline";
import { buildTimeline } from "@/lib/harness/timeline";

afterEach(() => {
  cleanup();
  vi.useRealTimers();
  vi.restoreAllMocks();
});

describe("M49 PR 1 + F130 UI: ApprovalBanner, Inspector allowed commands, and Timeline label", () => {
  it("shows 'Always allow in this project' for eligible run_bash even without --allow-api-auto-approve and explains why 'Allow everything' is disabled (F130)", () => {
    const onDecide = vi.fn();
    const approval: Extract<HarnessEvent, { event_type: "ApprovalRequired" }> = {
      event_type: "ApprovalRequired",
      ts: "2026-12-28T06:00:00Z",
      call_id: "appr_1",
      tool_name: "run_bash",
      args: { command: "pytest -v", workdir: "." },
      reason: "Tool 'run_bash' requires approval",
      risk_class: "exec",
      always_allow_eligible: true,
      project_name: "coding-harness",
      command_cwd: ".",
    };

    vi.useFakeTimers();
    render(
      <ApprovalBanner
        approval={approval}
        allowSession={false}
        permissionMode="supervised"
        onDecide={onDecide}
      />,
    );

    // Phase 2: wider choices live inside the "Allow more" menu.
    act(() => {
      vi.advanceTimersByTime(500);
    });
    fireEvent.click(screen.getByRole("button", { name: /Allow more/i }));
    const projBtn = screen.getByRole("menuitem", { name: /Always allow in this project/i });
    expect((projBtn as HTMLButtonElement).disabled).toBe(false);
    expect(screen.getByText(/coding-harness/)).toBeTruthy();

    // F130: "Allow everything for this session" is disabled with a visible explanation next to it.
    const sessBtn = screen.getByRole("menuitem", { name: "Allow everything for this session" });
    expect((sessBtn as HTMLButtonElement).disabled).toBe(true);
    expect(screen.getByText(/mel --serve --allow-api-auto-approve/)).toBeTruthy();

    fireEvent.click(projBtn);
    expect(onDecide).toHaveBeenCalledWith("allow_project");
  });

  it("hides 'Always allow in this project' for ineligible commands like rm or git push", () => {
    const approval: Extract<HarnessEvent, { event_type: "ApprovalRequired" }> = {
      event_type: "ApprovalRequired",
      ts: "2026-12-28T06:00:00Z",
      call_id: "appr_rm",
      tool_name: "run_bash",
      args: { command: "rm -rf build" },
      reason: "Tool 'run_bash' requires approval",
      risk_class: "exec",
      always_allow_eligible: false,
    };

    vi.useFakeTimers();
    render(
      <ApprovalBanner
        approval={approval}
        allowSession={false}
        permissionMode="supervised"
        onDecide={vi.fn()}
      />,
    );

    act(() => {
      vi.advanceTimersByTime(500);
    });
    fireEvent.click(screen.getByRole("button", { name: /Allow more/i }));
    expect(screen.queryByRole("menuitem", { name: /Always allow in this project/i })).toBeNull();
  });

  it("F130: allows 'Allow edits for this session' and web_fetch allow_session without --allow-api-auto-approve", () => {
    const onDecide = vi.fn();
    const editApproval: Extract<HarnessEvent, { event_type: "ApprovalRequired" }> = {
      event_type: "ApprovalRequired",
      ts: "2026-12-28T06:00:00Z",
      call_id: "appr_edit",
      tool_name: "edit_file",
      args: { path: "app.py", old_text: "a", new_text: "b" },
      reason: "Requires approval",
      risk_class: "write_local",
    };

    vi.useFakeTimers();
    const { rerender } = render(
      <ApprovalBanner
        approval={editApproval}
        allowSession={false}
        permissionMode="supervised"
        onDecide={onDecide}
      />,
    );

    act(() => {
      vi.advanceTimersByTime(500);
    });
    fireEvent.click(screen.getByRole("button", { name: /Allow more/i }));
    const editBtn = screen.getByRole("menuitem", { name: "Allow edits for this session" });
    expect((editBtn as HTMLButtonElement).disabled).toBe(false);
    expect(screen.queryByText(/--allow-api-auto-approve/)).toBeNull();
    fireEvent.click(editBtn);
    expect(onDecide).toHaveBeenCalledWith("allow_session");

    const webApproval: Extract<HarnessEvent, { event_type: "ApprovalRequired" }> = {
      event_type: "ApprovalRequired",
      ts: "2026-12-28T06:00:00Z",
      call_id: "appr_web",
      tool_name: "web_fetch",
      args: { url: "https://example.com" },
      reason: "Requires approval",
      risk_class: "egress",
    };

    rerender(
      <ApprovalBanner
        approval={webApproval}
        allowSession={false}
        permissionMode="supervised"
        onDecide={onDecide}
      />,
    );

    act(() => {
      vi.advanceTimersByTime(500);
    });
    fireEvent.click(screen.getByRole("button", { name: /Allow more/i }));
    const webBtn = screen.getByRole("menuitem", { name: /Allow web access for this session/i });
    expect((webBtn as HTMLButtonElement).disabled).toBe(false);
  });

  it("Phase 3: renders allowed commands in Inspector with Remove and Remove all", async () => {
    const summaryWithCmd: SessionPolicySummary = {
      mode: "supervised",
      class_actions: {
        read: "allow",
        write_local: "ask",
        exec: "ask",
        egress: "ask",
        external: "ask",
      },
      allowed_tools: [],
      always_ask: [],
      tools: [],
      evaluators: [],
      warnings: [],
      project_root: "/tmp/proj",
      allowed_commands: [
        {
          id: "cmd_1",
          project_root: "/tmp/proj",
          command: "pytest -v",
          cwd_rel: ".",
          sandbox_type: "local",
          created_at: "2026-12-28T06:00:00Z",
          session_id: "sess_1",
        },
      ],
    };
    const emptySummary: SessionPolicySummary = { ...summaryWithCmd, allowed_commands: [] };

    const policySpy = vi
      .spyOn(api, "getSessionPolicy")
      .mockResolvedValueOnce(summaryWithCmd)
      .mockResolvedValueOnce(emptySummary);
    const removeSpy = vi
      .spyOn(api, "removeAllowedCommand")
      .mockResolvedValue({ removed: true, id: "cmd_1" });

    render(
      <Inspector
        sessionId="sess_1"
        refreshKey={1}
        pins={[]}
        todos={[]}
        usage={{
          input_tokens: 0,
          output_tokens: 0,
          cache_read_tokens: 0,
          requests: 0,
          tool_calls: [],
        }}
        mcpServers={[]}
        sandbox="local"
        permissionMode="supervised"
        activeTab="details"
        onTabChange={vi.fn()}
        onCommentLine={vi.fn()}
      />,
    );

    await waitFor(() => {
      expect(screen.getByText("pytest -v")).toBeTruthy();
    });
    fireEvent.click(screen.getByRole("button", { name: "Remove allowed command pytest -v" }));
    await waitFor(() => {
      expect(removeSpy).toHaveBeenCalledWith("cmd_1");
      expect(policySpy).toHaveBeenCalledTimes(2);
    });
  });

  it("Phase 3: renders 'allowed for this project' label in chat timeline", () => {
    const events: HarnessEvent[] = [
      {
        event_type: "PermissionDecision",
        ts: "2026-12-28T06:00:00Z",
        tool_name: "run_bash",
        tool_call_id: "tc_1",
        args: { command: "pytest -v" },
        risk_class: "exec",
        outcome: "allowed_auto",
        source: "project_allowlist",
        reason: "Allowed for this project",
        decided_by: "policy",
      },
    ];
    const items = buildTimeline(events);
    render(
      <div>
        {items.map((item) => (
          <TimelineCard key={item.id} item={item} />
        ))}
      </div>,
    );
    expect(screen.getAllByText(/allowed for this project/i).length).toBeGreaterThanOrEqual(1);
  });

  it("F169: shows surface-specific hint under disabled Allow everything button for browser, desktop, and VS Code", () => {
    const approval: Extract<HarnessEvent, { event_type: "ApprovalRequired" }> = {
      event_type: "ApprovalRequired",
      ts: "2026-12-28T06:00:00Z",
      call_id: "appr_hint",
      tool_name: "run_bash",
      args: { command: "pytest -v" },
      reason: "Tool 'run_bash' requires approval",
      risk_class: "exec",
      always_allow_eligible: true,
    };

    vi.useFakeTimers();
    // 1. Browser
    const { rerender } = render(
      <ApprovalBanner
        approval={approval}
        allowSession={false}
        permissionMode="supervised"
        surface="browser"
        onDecide={vi.fn()}
      />,
    );
    act(() => {
      vi.advanceTimersByTime(500);
    });
    fireEvent.click(screen.getByRole("button", { name: /Allow more/i }));
    expect(screen.getByText(/mel --serve --allow-api-auto-approve/)).toBeTruthy();

    // 2. VS Code panel
    rerender(
      <ApprovalBanner
        approval={approval}
        allowSession={false}
        permissionMode="supervised"
        surface="vscode"
        onDecide={vi.fn()}
      />,
    );
    expect(screen.getByText(/mel\.allowApiAutoApprove/)).toBeTruthy();
    expect(screen.queryByText(/mel --serve/)).toBeNull();

    // 3. Mel Desktop (explicit surface AND auto-detected via Electron userAgent)
    rerender(
      <ApprovalBanner
        approval={approval}
        allowSession={false}
        permissionMode="supervised"
        surface="desktop"
        onDecide={vi.fn()}
      />,
    );
    expect(screen.getByText(/Mel Desktop/)).toBeTruthy();
    expect(screen.getByText(/allowApiAutoApprove/)).toBeTruthy();
    expect(screen.queryByText(/mel --serve/)).toBeNull();

    const uaSpy = vi
      .spyOn(window.navigator, "userAgent", "get")
      .mockReturnValue("Mozilla/5.0 Electron/45.0.0 Chrome/130.0.0.0");
    rerender(
      <ApprovalBanner
        approval={approval}
        allowSession={false}
        permissionMode="supervised"
        onDecide={vi.fn()}
      />,
    );
    expect(screen.getByText(/Mel Desktop/)).toBeTruthy();
    expect(screen.queryByText(/mel --serve/)).toBeNull();
    uaSpy.mockRestore();
  });
});
