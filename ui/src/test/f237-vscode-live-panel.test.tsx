import { act, fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import type { SessionInfo } from "@/api/client";
import type { ExtensionToWebviewMessage, PanelSnapshot, VsCodeApi } from "@/vscode/protocol";
import { VscodePanelApp } from "@/vscode/VscodePanelApp";

function makeSession(
  id: string,
  title: string,
  status: SessionInfo["status"] = "idle",
): SessionInfo {
  return {
    session_id: id,
    title,
    agent_name: "build",
    model_spec: "ollama:qwen3.5:9b",
    sandbox: "local",
    workspace_root: "/tmp/ws",
    permission_mode: "supervised",
    auto_approve: false,
    status,
    turns: 0,
    input_tokens: 0,
    output_tokens: 0,
    cache_read_tokens: 0,
    requests: 0,
  };
}

function makeSnapshot(overrides: Partial<PanelSnapshot> = {}): PanelSnapshot {
  const s1 = makeSession("s1", "Chat A", "idle");
  return {
    serverState: "ready",
    serverError: null,
    serverVersion: "0.14.0",
    attachMode: false,
    workspaceRoot: "/tmp/ws",
    sessions: [s1],
    activeSessionId: s1.session_id,
    activeSession: s1,
    readOnly: false,
    readOnlyReason: null,
    events: [],
    thinking: [],
    liveTurnState: null,
    streaming: false,
    models: ["ollama:qwen3.5:9b"],
    unavailableProviders: {},
    roles: [],
    workers: [],
    allowApiAutoApprove: false,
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

function makeVsCodeApi(): VsCodeApi {
  return {
    postMessage: vi.fn(),
    getState: vi.fn(),
    setState: vi.fn(),
  };
}

function dispatchHostMessage(msg: ExtensionToWebviewMessage) {
  act(() => {
    window.dispatchEvent(new MessageEvent("message", { data: msg }));
  });
}

describe("F237: VscodePanelApp live answer, thinking, stage, and concurrent command output", () => {
  it("grows thinking, two concurrent command outputs, and answer live, then replaces them with final results and persists saved thinking on reload", () => {
    const api = makeVsCodeApi();
    const s1 = makeSession("s1", "Chat A", "running");
    const snap = makeSnapshot({
      sessions: [s1],
      activeSessionId: "s1",
      activeSession: s1,
      streaming: true,
      events: [
        {
          seq: 1,
          event_type: "TurnStarted",
          ts: "2026-12-31T10:00:00Z",
          prompt: "Check both services",
          agent_name: "build",
        } as PanelSnapshot["events"][number],
      ],
    });

    const { unmount } = render(<VscodePanelApp vscodeApi={api} initialSnapshot={snap} />);

    // 1. Live thinking grows and status line reflects stage
    dispatchHostMessage({
      type: "liveUpdate",
      sessionId: "s1",
      update: {
        stage: "thinking",
        stageSinceMs: Date.now() - 1000,
        thinkingDelta: "Step 1: inspect ",
      },
    });
    expect(screen.getByText(/Step 1: inspect/)).toBeInTheDocument();

    dispatchHostMessage({
      type: "liveUpdate",
      sessionId: "s1",
      update: { thinkingDelta: "both commands." },
    });
    expect(screen.getByText(/Step 1: inspect both commands\./)).toBeInTheDocument();

    // Saved AssistantThinking clears live thinking and adds folded thinking entry
    dispatchHostMessage({
      type: "thinking",
      sessionId: "s1",
      entry: {
        id: 11,
        session_id: "s1",
        turn_index: 1,
        after_seq: 1,
        request_index: 1,
        text: "Step 1: inspect both commands.",
        duration_ms: 4000,
        ts: "2026-12-31T10:00:04Z",
      },
    });
    expect(screen.queryByTestId("live-thinking-box")).not.toBeInTheDocument();

    // 2. Two concurrent commands start and stream live output independently
    dispatchHostMessage({
      type: "event",
      sessionId: "s1",
      event: {
        seq: 2,
        event_type: "ToolCallStarted",
        ts: "2026-12-31T10:00:05Z",
        tool_name: "run_bash",
        tool_call_id: "call_alpha",
        args: '{"command":"echo alpha"}',
      } as PanelSnapshot["events"][number],
    });
    dispatchHostMessage({
      type: "event",
      sessionId: "s1",
      event: {
        seq: 3,
        event_type: "ToolCallStarted",
        ts: "2026-12-31T10:00:05Z",
        tool_name: "run_bash",
        tool_call_id: "call_beta",
        args: '{"command":"echo beta"}',
      } as PanelSnapshot["events"][number],
    });

    dispatchHostMessage({
      type: "liveUpdate",
      sessionId: "s1",
      update: {
        stage: "running_step",
        toolName: "run_bash",
        toolOutputs: {
          call_alpha: { text: "alpha line 1\n" },
          call_beta: { text: "beta line 1\n" },
        },
      },
    });
    expect(screen.getByText(/alpha line 1/)).toBeInTheDocument();
    expect(screen.getByText(/beta line 1/)).toBeInTheDocument();

    dispatchHostMessage({
      type: "liveUpdate",
      sessionId: "s1",
      update: {
        toolOutputs: {
          call_alpha: { text: "alpha line 2\n" },
          call_beta: { text: "beta line 2\n" },
        },
      },
    });
    expect(screen.getByText(/alpha line 2/)).toBeInTheDocument();
    expect(screen.getByText(/beta line 2/)).toBeInTheDocument();

    // Finishing call_alpha replaces only call_alpha's live box while call_beta keeps streaming
    dispatchHostMessage({
      type: "event",
      sessionId: "s1",
      event: {
        seq: 4,
        event_type: "ToolCallFinished",
        ts: "2026-12-31T10:00:06Z",
        tool_name: "run_bash",
        tool_call_id: "call_alpha",
        output_preview: "exit_code: 0\n--- stdout ---\nalpha line 1\nalpha line 2",
        input_tokens: 10,
        output_tokens: 5,
        cache_read_tokens: 0,
        requests: 1,
      } as PanelSnapshot["events"][number],
    });
    expect(screen.getByText(/beta line 2/)).toBeInTheDocument();

    dispatchHostMessage({
      type: "event",
      sessionId: "s1",
      event: {
        seq: 5,
        event_type: "ToolCallFinished",
        ts: "2026-12-31T10:00:07Z",
        tool_name: "run_bash",
        tool_call_id: "call_beta",
        output_preview: "exit_code: 0\n--- stdout ---\nbeta line 1\nbeta line 2",
        input_tokens: 20,
        output_tokens: 10,
        cache_read_tokens: 0,
        requests: 1,
      } as PanelSnapshot["events"][number],
    });

    // 3. Live answer grows and is replaced by final AssistantReply without doubling
    dispatchHostMessage({
      type: "liveUpdate",
      sessionId: "s1",
      update: { stage: "writing", textDelta: "Both services " },
    });
    dispatchHostMessage({
      type: "liveUpdate",
      sessionId: "s1",
      update: { textDelta: "are healthy." },
    });
    expect(screen.getByText(/Both services are healthy\./)).toBeInTheDocument();

    dispatchHostMessage({
      type: "event",
      sessionId: "s1",
      event: {
        seq: 6,
        event_type: "AssistantReply",
        ts: "2026-12-31T10:00:08Z",
        text: "Both services are healthy.",
        input_tokens: 30,
        output_tokens: 15,
        cache_read_tokens: 0,
        requests: 2,
      } as PanelSnapshot["events"][number],
    });
    expect(screen.getAllByText(/Both services are healthy\./)).toHaveLength(1);
    unmount();

    // 4. Reload with saved thinking in snapshot -> thinking is still there and readable
    const reloadedSnap = makeSnapshot({
      sessions: [makeSession("s1", "Chat A", "idle")],
      activeSessionId: "s1",
      activeSession: makeSession("s1", "Chat A", "idle"),
      streaming: false,
      events: [
        {
          seq: 1,
          event_type: "TurnStarted",
          ts: "2026-12-31T10:00:00Z",
          prompt: "Check both services",
          agent_name: "build",
        } as PanelSnapshot["events"][number],
        {
          seq: 6,
          event_type: "AssistantReply",
          ts: "2026-12-31T10:00:08Z",
          text: "Both services are healthy.",
          input_tokens: 30,
          output_tokens: 15,
          cache_read_tokens: 0,
          requests: 2,
        } as PanelSnapshot["events"][number],
      ],
      thinking: [
        {
          id: 11,
          session_id: "s1",
          turn_index: 1,
          after_seq: 1,
          request_index: 1,
          text: "Step 1: inspect both commands.",
          duration_ms: 4000,
          ts: "2026-12-31T10:00:04Z",
        },
      ],
    });
    render(<VscodePanelApp vscodeApi={api} initialSnapshot={reloadedSnap} />);
    const thoughtBtn = screen.getByRole("button", { name: /Thought for 4s/i });
    fireEvent.click(thoughtBtn);
    expect(screen.getByText(/Step 1: inspect both commands\./)).toBeInTheDocument();
  });

  it("hide/show liveState replacement never doubles text, and switching chats never leaks live text into the wrong chat", () => {
    const api = makeVsCodeApi();
    const s1 = makeSession("s1", "Chat A", "running");
    const s2 = makeSession("s2", "Chat B", "idle");
    const snap = makeSnapshot({
      sessions: [s1, s2],
      activeSessionId: "s1",
      activeSession: s1,
      streaming: true,
      events: [
        {
          seq: 1,
          event_type: "TurnStarted",
          ts: "2026-12-31T10:00:00Z",
          prompt: "Stream A",
          agent_name: "build",
        } as PanelSnapshot["events"][number],
      ],
    });

    render(<VscodePanelApp vscodeApi={api} initialSnapshot={snap} />);

    // Initial live chunk while visible
    dispatchHostMessage({
      type: "liveUpdate",
      sessionId: "s1",
      update: { stage: "writing", textDelta: "Part one " },
    });
    expect(screen.getByText(/Part one/)).toBeInTheDocument();

    // Panel hidden while "Part two" streamed, then shown -> host sends one `liveState`
    dispatchHostMessage({
      type: "liveState",
      sessionId: "s1",
      live: {
        stage: "writing",
        stageSinceMs: Date.now(),
        text: "Part one Part two",
        thinking: "",
        toolOutputs: {},
      },
    });
    expect(screen.getByText("Part one Part two")).toBeInTheDocument();
    expect(screen.queryByText(/Part one Part one/)).not.toBeInTheDocument();

    // Switch to Chat B via `state` snapshot
    dispatchHostMessage({
      type: "state",
      snapshot: makeSnapshot({
        sessions: [s1, s2],
        activeSessionId: "s2",
        activeSession: s2,
        streaming: false,
        events: [],
        liveTurnState: null,
      }),
    });
    expect(screen.queryByText(/Part one/)).not.toBeInTheDocument();

    // Stale liveUpdate or liveState for Chat A arriving after switch is ignored completely
    dispatchHostMessage({
      type: "liveUpdate",
      sessionId: "s1",
      update: { stage: "writing", textDelta: "Stale text from A" },
    });
    dispatchHostMessage({
      type: "liveState",
      sessionId: "s1",
      live: {
        stage: "writing",
        stageSinceMs: Date.now(),
        text: "Stale state from A",
        thinking: "",
        toolOutputs: {},
      },
    });
    expect(screen.queryByText(/Stale text from A/)).not.toBeInTheDocument();
    expect(screen.queryByText(/Stale state from A/)).not.toBeInTheDocument();
  });

  it("PR #152 check 1: applies reset before new delta when coalesced in one message, for both text and thinking", () => {
    const api = makeVsCodeApi();
    const s1 = makeSession("s1", "Chat A", "running");
    const snap = makeSnapshot({
      sessions: [s1],
      activeSessionId: "s1",
      activeSession: s1,
      streaming: true,
      events: [
        {
          seq: 1,
          event_type: "TurnStarted",
          ts: "2026-12-31T10:00:00Z",
          prompt: "Retry on fallback",
          agent_name: "build",
        } as PanelSnapshot["events"][number],
      ],
    });

    render(<VscodePanelApp vscodeApi={api} initialSnapshot={snap} />);

    // Initial stale thinking and answer arrive
    dispatchHostMessage({
      type: "liveUpdate",
      sessionId: "s1",
      update: {
        stage: "thinking",
        thinkingDelta: "Old wrong thinking.",
        textDelta: "Old wrong answer.",
      },
    });
    expect(screen.getByText(/Old wrong thinking\./)).toBeInTheDocument();
    expect(screen.getByText(/Old wrong answer\./)).toBeInTheDocument();

    // Reset + new text/thinking arrive joined in one coalesced liveUpdate message
    dispatchHostMessage({
      type: "liveUpdate",
      sessionId: "s1",
      update: {
        stage: "writing",
        thinkingReset: true,
        thinkingDelta: "Fresh thinking.",
        textReset: true,
        textDelta: "Fresh answer.",
      },
    });
    expect(screen.queryByText(/Old wrong thinking/)).not.toBeInTheDocument();
    expect(screen.queryByText(/Old wrong answer/)).not.toBeInTheDocument();
    expect(screen.getByText(/Fresh thinking\./)).toBeInTheDocument();
    expect(screen.getByText(/Fresh answer\./)).toBeInTheDocument();
  });
});
