import { act, cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import type { HarnessEvent } from "@/api/client";
import { ApprovalBanner } from "@/components/chat/ApprovalBanner";

beforeEach(() => {
  vi.useFakeTimers();
});
afterEach(() => {
  cleanup();
  vi.useRealTimers();
});

function makeProvenanceApproval(
  overrides: Partial<Extract<HarnessEvent, { event_type: "ApprovalRequired" }>> = {},
): Extract<HarnessEvent, { event_type: "ApprovalRequired" }> {
  return {
    event_type: "ApprovalRequired",
    ts: "2026-12-18T10:00:00Z",
    call_id: "appr_prov_1",
    tool_name: "run_bash",
    args: { command: "python3 hello.py" },
    reason: "Runs `hello.py`, written by the agent 2 min ago, not reviewed",
    risk_class: "exec",
    hard_floor: true,
    once_only: true,
    policy_source: "provenance",
    provenance: [
      {
        path: "/repo/hello.py",
        display_path: "hello.py",
        rel_path: "hello.py",
        in_workspace: true,
        origin: "write_file",
        created_at: "2026-12-18T09:58:00Z",
        size_bytes: 128,
        is_binary: false,
        preview_lines: ["import sys", "print('hello from agent')"],
        total_lines: 2,
        truncated: false,
        reason_note: "Runs `hello.py`, written by the agent 2 min ago, not reviewed",
      },
    ],
    ...overrides,
  };
}

describe("M11 provenance ApprovalBanner", () => {
  it("renders note, preview, View diff link, and Allow until it changes without allow-for-session", () => {
    const onDecide = vi.fn();
    const onViewDiff = vi.fn();
    render(
      <ApprovalBanner
        approval={makeProvenanceApproval()}
        allowSession={true}
        permissionMode="auto_edits"
        onDecide={onDecide}
        onViewDiff={onViewDiff}
      />,
    );

    expect(
      screen.getByText("Runs `hello.py`, written by the agent 2 min ago, not reviewed"),
    ).toBeInTheDocument();
    expect(screen.getByText(/print\('hello from agent'\)/)).toBeInTheDocument();
    expect(screen.getByText("128 B")).toBeInTheDocument();
    expect(screen.getByLabelText("Approval required")).toHaveAttribute("data-risky", "true");

    // Diff link triggers callback with workspace-relative path
    fireEvent.click(screen.getByRole("button", { name: /view diff/i }));
    expect(onViewDiff).toHaveBeenCalledWith("hello.py");

    // Open Allow more menu: Allow this file until it changes is present, no allow-for-session
    act(() => {
      vi.advanceTimersByTime(500);
    });
    fireEvent.click(screen.getByRole("button", { name: /allow more/i }));
    expect(screen.queryByRole("menuitem", { name: /for this session/i })).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("menuitem", { name: /allow this file until it changes/i }));
    expect(onDecide).toHaveBeenCalledWith("allow_until_changed");

    // Allow once and Deny also work
    fireEvent.click(screen.getByRole("button", { name: /^allow once$/i }));
    expect(onDecide).toHaveBeenCalledWith("allow");

    fireEvent.click(screen.getByRole("button", { name: /^deny$/i }));
    expect(onDecide).toHaveBeenCalledWith("deny");
  });

  it("shows binary notice without preview and lists multiple agent-made files together", () => {
    const onDecide = vi.fn();
    render(
      <ApprovalBanner
        approval={makeProvenanceApproval({
          args: { command: "./tool.bin && bash helper.sh" },
          provenance: [
            {
              path: "/repo/tool.bin",
              display_path: "tool.bin",
              rel_path: "tool.bin",
              in_workspace: true,
              origin: "bash_download",
              created_at: "2026-12-18T09:59:00Z",
              size_bytes: 4096,
              is_binary: true,
              preview_lines: [],
              total_lines: 0,
              truncated: false,
              reason_note: "Runs `tool.bin`, downloaded by the agent 1 min ago, not reviewed",
            },
            {
              path: "/tmp/helper.sh",
              display_path: "/tmp/helper.sh",
              rel_path: null,
              in_workspace: false,
              origin: "bash_download",
              created_at: "2026-12-18T09:59:30Z",
              size_bytes: 32,
              is_binary: false,
              preview_lines: ["#!/bin/sh", "echo helper"],
              total_lines: 2,
              truncated: false,
              reason_note: "Runs `/tmp/helper.sh`, downloaded by the agent just now, not reviewed",
            },
          ],
        })}
        allowSession={true}
        onDecide={onDecide}
        onViewDiff={vi.fn()}
      />,
    );

    expect(
      screen.getByText("Runs `tool.bin`, downloaded by the agent 1 min ago, not reviewed"),
    ).toBeInTheDocument();
    expect(screen.getByText(/Binary file \(4\.0 KB\) — no preview/)).toBeInTheDocument();
    expect(
      screen.getByText("Runs `/tmp/helper.sh`, downloaded by the agent just now, not reviewed"),
    ).toBeInTheDocument();
    expect(screen.getByText(/echo helper/)).toBeInTheDocument();
    act(() => {
      vi.advanceTimersByTime(500);
    });
    fireEvent.click(screen.getByRole("button", { name: /allow more/i }));
    expect(
      screen.getByRole("menuitem", { name: /allow these files until they change/i }),
    ).toBeInTheDocument();
    // Only the in-workspace file gets a View diff button
    expect(screen.getAllByRole("button", { name: /view diff/i })).toHaveLength(1);
  });
});
