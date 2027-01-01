import { act, fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import { VscodePanelApp } from "@/vscode/VscodePanelApp";
import type {
  ExtensionToWebviewMessage,
  PanelSnapshot,
  VsCodeApi,
  WebviewToExtensionMessage,
} from "@/vscode/protocol";

function makeSnapshot(overrides: Partial<PanelSnapshot> = {}): PanelSnapshot {
  const session = {
    session_id: "sess-vscode-1",
    title: "Fix login bug",
    agent_name: "build" as const,
    model_spec: "anthropic:claude-haiku-5-5",
    sandbox: "local" as const,
    workspace_root: "/private/tmp/repo",
    permission_mode: "supervised" as const,
    auto_approve: false,
    status: "idle" as const,
    turns: 1,
    input_tokens: 1200,
    output_tokens: 300,
    cache_read_tokens: 600,
    requests: 2,
    context_tokens: 4000,
    context_window: 200000,
    checkpoints: [0, 1],
    budget: {
      turn_cost_usd: 0.002,
      session_cost_usd: 0.005,
      turn_tokens: 900,
      session_tokens: 1500,
      limits: {
        max_turn_cost_usd: 0.1,
        max_session_cost_usd: 1.0,
        max_turn_tokens: null,
        max_session_tokens: null,
      },
      progress_ratio: 0.5,
      progress_kind: "session_cost",
      progress_label: "$0.005 / $1.00",
    },
  };
  return {
    serverState: "ready",
    serverError: null,
    serverVersion: "0.10.1",
    attachMode: false,
    workspaceRoot: "/private/tmp/repo",
    sessions: [session],
    activeSessionId: session.session_id,
    activeSession: session,
    readOnly: false,
    readOnlyReason: null,
    events: [],
    streaming: false,
    models: ["anthropic:claude-haiku-5-5", "openai:gpt-5.4"],
    unavailableProviders: { ollama: "Ollama not running" },
    roles: [],
    workers: [
      {
        name: "build",
        description: "Full-access coding agent",
        source: "builtin",
        read_only: false,
        max_steps: 40,
        can_delegate: true,
      },
    ],
    allowApiAutoApprove: false,
    pendingApproval: null,
    notice: null,
    ...overrides,
  };
}

describe("VscodePanelApp", () => {
  it("posts ready and sendPrompt via postMessage without ever calling fetch", () => {
    const fetchSpy = vi.spyOn(globalThis, "fetch");
    const sent: WebviewToExtensionMessage[] = [];
    const api: VsCodeApi = {
      postMessage: (m) => sent.push(m),
      getState: () => undefined,
      setState: () => {},
    };

    render(<VscodePanelApp vscodeApi={api} initialSnapshot={makeSnapshot()} />);
    expect(sent[0]).toEqual({ type: "ready" });

    // Budget bar renders
    expect(screen.getByLabelText("Budget progress")).toBeInTheDocument();

    // Send a prompt via Composer
    const input = screen.getByLabelText("Prompt");
    fireEvent.change(input, { target: { value: "Run pytest" } });
    fireEvent.click(screen.getByLabelText("Send prompt"));

    expect(sent).toContainEqual({ type: "sendPrompt", prompt: "Run pytest" });
    expect(fetchSpy).not.toHaveBeenCalled();
    fetchSpy.mockRestore();
  });

  it("shows read-only lock banner and hides composer when session is locked in another window", () => {
    const api: VsCodeApi = {
      postMessage: () => {},
      getState: () => undefined,
      setState: () => {},
    };

    render(
      <VscodePanelApp
        vscodeApi={api}
        initialSnapshot={makeSnapshot({
          readOnly: true,
          readOnlyReason: "Session is open in another Mel window.",
        })}
      />,
    );

    expect(screen.getByLabelText("Read-only session")).toHaveTextContent(
      "Session is open in another Mel window.",
    );
    expect(screen.queryByLabelText("Prompt")).not.toBeInTheDocument();
  });

  it("streams events from extension host and opens approval diff on button click", () => {
    const sent: WebviewToExtensionMessage[] = [];
    const api: VsCodeApi = {
      postMessage: (m) => sent.push(m),
      getState: () => undefined,
      setState: () => {},
    };

    vi.useFakeTimers();
    try {
      render(<VscodePanelApp vscodeApi={api} initialSnapshot={makeSnapshot()} />);

      const approvalMsg: ExtensionToWebviewMessage = {
        type: "event",
        sessionId: "sess-vscode-1",
        event: {
          event_type: "ApprovalRequired",
          ts: "2026-12-22T00:00:01Z",
          call_id: "call_diff_1",
          tool_name: "edit_file",
          args: { path: "app.py" },
          reason: "Approve edit",
          risk_class: "write_local",
        },
      };
      act(() => {
        window.dispatchEvent(new MessageEvent("message", { data: approvalMsg }));
      });

      fireEvent.click(screen.getByRole("button", { name: /Open full diff/i }));
      expect(sent).toContainEqual({ type: "openApprovalDiff", callId: "call_diff_1" });

      act(() => {
        vi.advanceTimersByTime(500);
      });
      fireEvent.click(screen.getByRole("button", { name: /Allow once/i }));
      expect(sent).toContainEqual({
        type: "resolveApproval",
        callId: "call_diff_1",
        decision: "allow",
      });
    } finally {
      vi.useRealTimers();
    }
  });
});
