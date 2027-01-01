import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import * as api from "@/api/client";
import type { SessionInfo } from "@/api/client";
import { ApprovalBanner } from "@/components/chat/ApprovalBanner";
import { pendingApproval, pendingApprovals, type TimelineEntry } from "@/lib/harness/timeline";
import { HarnessStore } from "@/store/harness-store";
import { VscodePanelApp } from "@/vscode/VscodePanelApp";
import type { ApprovalEvent, ExtensionToWebviewMessage, PanelSnapshot } from "@/vscode/protocol";

function makeApprovalEvent(
  callId: string,
  toolName: string,
  args: Record<string, unknown>,
  ts: string,
): ApprovalEvent {
  return {
    event_type: "ApprovalRequired",
    ts,
    call_id: callId,
    tool_name: toolName,
    args,
    reason: `Approve ${callId}`,
    risk_class: "write_local",
  };
}

function makeResolvedEvent(callId: string, decision: "allow" | "deny", ts: string): TimelineEntry {
  return {
    event_type: "ApprovalResolved",
    ts,
    call_id: callId,
    decision,
  };
}

function makeSession(overrides: Partial<SessionInfo> = {}): SessionInfo {
  return {
    session_id: "sess-f142",
    title: "Approval queue test",
    agent_name: "build",
    model_spec: "openai:gpt-4o",
    sandbox: "local",
    workspace_root: "/tmp/proj",
    project_root: "/tmp/proj",
    permission_mode: "supervised",
    auto_approve: false,
    status: "awaiting_approval",
    turns: 1,
    input_tokens: 0,
    output_tokens: 0,
    cache_read_tokens: 0,
    requests: 0,
    context_tokens: 0,
    context_window: 128000,
    compactions: 0,
    ...overrides,
  };
}

function makeVscodeSnapshot(overrides: Partial<PanelSnapshot> = {}): PanelSnapshot {
  const sess = makeSession();
  return {
    serverState: "ready",
    serverError: null,
    serverVersion: "0.12.0",
    attachMode: false,
    workspaceRoot: "/tmp/proj",
    sessions: [sess],
    activeSessionId: sess.session_id,
    activeSession: sess,
    readOnly: false,
    readOnlyReason: null,
    events: [],
    streaming: true,
    models: ["openai:gpt-4o"],
    unavailableProviders: {},
    roles: [],
    workers: [],
    allowApiAutoApprove: true,
    serverCapabilities: {
      interaction: true,
      plan_mode: true,
      sleep: true,
      steer: true,
      interrupt: true,
    },
    pendingApproval: null,
    pendingApprovals: [],
    pendingQuestion: null,
    notice: null,
    ...overrides,
  };
}

describe("F142: queued approvals in timeline, Web UI, and VS Code panel", () => {
  afterEach(() => {
    vi.useRealTimers();
    vi.restoreAllMocks();
  });

  it("matches by call_id oldest-first: ask A, ask B, answer B, ask C, answer C still shows A (including after reload)", () => {
    const askA = makeApprovalEvent(
      "call_A",
      "write_file",
      { path: "a.py" },
      "2026-12-27T00:00:01Z",
    );
    const askB = makeApprovalEvent(
      "call_B",
      "write_file",
      { path: "b.py" },
      "2026-12-27T00:00:02Z",
    );
    const ansB = makeResolvedEvent("call_B", "allow", "2026-12-27T00:00:03Z");
    const askC = makeApprovalEvent("call_C", "run_bash", { command: "ls" }, "2026-12-27T00:00:04Z");
    const ansC = makeResolvedEvent("call_C", "deny", "2026-12-27T00:00:05Z");

    const step1: TimelineEntry[] = [askA, askB];
    expect(pendingApprovals(step1, "awaiting_approval").map((e) => e.call_id)).toEqual([
      "call_A",
      "call_B",
    ]);
    expect(pendingApproval(step1, "awaiting_approval")?.call_id).toBe("call_A");

    const step2: TimelineEntry[] = [askA, askB, ansB];
    expect(pendingApprovals(step2, "running").map((e) => e.call_id)).toEqual(["call_A"]);
    expect(pendingApproval(step2, "running")?.call_id).toBe("call_A");

    const step3: TimelineEntry[] = [askA, askB, ansB, askC];
    expect(pendingApprovals(step3, "awaiting_approval").map((e) => e.call_id)).toEqual([
      "call_A",
      "call_C",
    ]);

    // After reload with full persisted log: A is still the unanswered approval
    const reloadedEvents: TimelineEntry[] = [askA, askB, ansB, askC, ansC];
    expect(pendingApprovals(reloadedEvents, "awaiting_approval").map((e) => e.call_id)).toEqual([
      "call_A",
    ]);
    expect(pendingApproval(reloadedEvents, "awaiting_approval")?.call_id).toBe("call_A");
  });

  it("Web UI ApprovalBanner + HarnessStore show 1 of 2 and advance on both Allow and Deny targeting the displayed call_id", async () => {
    const askA = makeApprovalEvent(
      "call_A",
      "write_file",
      { path: "a.py" },
      "2026-12-27T00:00:01Z",
    );
    const askB = makeApprovalEvent("call_B", "edit_file", { path: "b.py" }, "2026-12-27T00:00:02Z");
    const askC = makeApprovalEvent(
      "call_C",
      "run_bash",
      { command: "pwd" },
      "2026-12-27T00:00:03Z",
    );

    const store = new HarnessStore();
    (store as unknown as { state: Record<string, unknown> }).state = {
      ...(store as unknown as { state: Record<string, unknown> }).state,
      sessions: [makeSession()],
      events: { "sess-f142": [askA, askB, askC] },
    };

    const submitSpy = vi.spyOn(api, "submitApproval").mockResolvedValue({
      call_id: "ok",
      approved: true,
    });

    const getQueue = () =>
      pendingApprovals(
        store.getState().events["sess-f142"] ?? [],
        store.getState().sessions[0]?.status,
      );

    vi.useFakeTimers({ shouldAdvanceTime: true });
    const { rerender } = render(
      <ApprovalBanner
        approval={getQueue()[0]!}
        pendingCount={getQueue().length}
        onDecide={(d) => void store.decide("sess-f142", d, getQueue()[0]!.call_id)}
      />,
    );

    expect(screen.getByText("1 of 3")).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: /a\.py/ })).toBeInTheDocument();

    // Allow A -> moves to B (1 of 2) and keeps status awaiting_approval
    act(() => {
      vi.advanceTimersByTime(500);
    });
    fireEvent.click(screen.getByRole("button", { name: "Allow once" }));
    await waitFor(() => {
      expect(submitSpy).toHaveBeenCalledWith("sess-f142", "call_A", "allow");
    });
    expect(store.getState().sessions[0]?.status).toBe("awaiting_approval");
    expect(getQueue().map((e) => e.call_id)).toEqual(["call_B", "call_C"]);

    rerender(
      <ApprovalBanner
        approval={getQueue()[0]!}
        pendingCount={getQueue().length}
        onDecide={(d) => void store.decide("sess-f142", d, getQueue()[0]!.call_id)}
      />,
    );
    expect(screen.getByText("1 of 2")).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: /b\.py/ })).toBeInTheDocument();

    // Deny B -> moves to C (single remaining)
    act(() => {
      vi.advanceTimersByTime(500);
    });
    fireEvent.click(screen.getByRole("button", { name: "Deny" }));
    await waitFor(() => {
      expect(submitSpy).toHaveBeenCalledWith("sess-f142", "call_B", "deny");
    });
    expect(getQueue().map((e) => e.call_id)).toEqual(["call_C"]);

    rerender(
      <ApprovalBanner
        approval={getQueue()[0]!}
        pendingCount={getQueue().length}
        onDecide={(d) => void store.decide("sess-f142", d, getQueue()[0]!.call_id)}
      />,
    );
    expect(screen.queryByText(/1 of/)).not.toBeInTheDocument();
    expect(screen.getByText(/pwd/)).toBeInTheDocument();
  });

  it("VS Code panel keeps A visible across ask A, ask B, answer B, ask C, answer C and after reload", () => {
    const posted: unknown[] = [];
    const vscodeApi = {
      postMessage: (msg: unknown) => {
        posted.push(msg);
      },
      getState: () => undefined,
      setState: () => undefined,
    };

    const askA = makeApprovalEvent(
      "call_A",
      "write_file",
      { path: "a.py" },
      "2026-12-27T00:00:01Z",
    );
    const askB = makeApprovalEvent(
      "call_B",
      "write_file",
      { path: "b.py" },
      "2026-12-27T00:00:02Z",
    );
    const ansB = makeResolvedEvent("call_B", "allow", "2026-12-27T00:00:03Z");
    const askC = makeApprovalEvent("call_C", "run_bash", { command: "ls" }, "2026-12-27T00:00:04Z");
    const ansC = makeResolvedEvent("call_C", "deny", "2026-12-27T00:00:05Z");

    const send = (ev: TimelineEntry) => {
      const msg: ExtensionToWebviewMessage = {
        type: "event",
        sessionId: "sess-f142",
        event: ev,
      };
      act(() => {
        window.dispatchEvent(new MessageEvent("message", { data: msg }));
      });
    };

    vi.useFakeTimers();
    const { unmount } = render(
      <VscodePanelApp vscodeApi={vscodeApi} initialSnapshot={makeVscodeSnapshot()} />,
    );

    send(askA);
    expect(screen.getByRole("heading", { name: /a\.py/ })).toBeInTheDocument();

    send(askB);
    expect(screen.getByText("1 of 2")).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: /a\.py/ })).toBeInTheDocument();

    send(ansB);
    expect(screen.queryByText("1 of 2")).not.toBeInTheDocument();
    expect(screen.getByRole("heading", { name: /a\.py/ })).toBeInTheDocument();

    send(askC);
    expect(screen.getByText("1 of 2")).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: /a\.py/ })).toBeInTheDocument();

    send(ansC);
    expect(screen.queryByText("1 of 2")).not.toBeInTheDocument();
    expect(screen.getByRole("heading", { name: /a\.py/ })).toBeInTheDocument();

    // Clicking Allow sends call_A (the request currently on screen)
    act(() => {
      vi.advanceTimersByTime(500);
    });
    fireEvent.click(screen.getByRole("button", { name: "Allow once" }));
    expect(posted).toContainEqual({
      type: "resolveApproval",
      callId: "call_A",
      decision: "allow",
    });

    unmount();

    // Reloaded snapshot with persisted events still shows A
    render(
      <VscodePanelApp
        vscodeApi={vscodeApi}
        initialSnapshot={makeVscodeSnapshot({
          events: [askA, askB, ansB, askC, ansC],
          pendingApproval: null,
          pendingApprovals: undefined,
        })}
      />,
    );
    expect(screen.getByRole("heading", { name: /a\.py/ })).toBeInTheDocument();
  });
});
