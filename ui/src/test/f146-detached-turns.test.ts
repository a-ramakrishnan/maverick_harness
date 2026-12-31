import { beforeEach, describe, expect, it, vi } from "vitest";

import type { HarnessEvent, SessionInfo } from "@/api/client";

const mocks = vi.hoisted(() => ({
  getHealth: vi.fn(),
  listSessions: vi.fn(),
  listTerminalSessions: vi.fn(),
  getRecentWorkspaces: vi.fn(),
  getSessionEvents: vi.fn(),
  streamTurn: vi.fn(),
  streamSessionEvents: vi.fn(),
  cancelSessionTurn: vi.fn(),
  listSessionCheckpoints: vi.fn(),
  submitApproval: vi.fn(),
  submitHumanInput: vi.fn(),
  steerSession: vi.fn(),
  queueSessionPrompt: vi.fn(),
  interruptSession: vi.fn(),
  toastError: vi.fn(),
}));

vi.mock("sonner", () => ({
  toast: {
    error: mocks.toastError,
    success: vi.fn(),
    warning: vi.fn(),
    info: vi.fn(),
  },
}));

vi.mock("@/api/client", async () => {
  const actual = await vi.importActual<typeof import("@/api/client")>("@/api/client");
  return {
    ...actual,
    USE_MOCK_DATA: false,
    getHealth: mocks.getHealth,
    listSessions: mocks.listSessions,
    listTerminalSessions: mocks.listTerminalSessions,
    getRecentWorkspaces: mocks.getRecentWorkspaces,
    getSessionEvents: mocks.getSessionEvents,
    streamTurn: mocks.streamTurn,
    streamSessionEvents: mocks.streamSessionEvents,
    cancelSessionTurn: mocks.cancelSessionTurn,
    listSessionCheckpoints: mocks.listSessionCheckpoints,
    submitApproval: mocks.submitApproval,
    submitHumanInput: mocks.submitHumanInput,
    steerSession: mocks.steerSession,
    queueSessionPrompt: mocks.queueSessionPrompt,
    interruptSession: mocks.interruptSession,
  };
});

import { HarnessStore } from "@/store/harness-store";

function makeSession(overrides: Partial<SessionInfo> = {}): SessionInfo {
  return {
    session_id: "sess-1",
    title: "Detached chat",
    agent_name: "build",
    model_spec: "openai:gpt-4o",
    sandbox: "local",
    permission_mode: "supervised",
    auto_approve: false,
    status: "running",
    turns: 0,
    input_tokens: 0,
    output_tokens: 0,
    cache_read_tokens: 0,
    requests: 0,
    ...overrides,
  };
}

describe("F146: Web UI detached turns, reconnect, deduplication, and Stop", () => {
  beforeEach(() => {
    vi.resetAllMocks();
    mocks.getHealth.mockResolvedValue({
      status: "ok",
      agents: ["build"],
      providers: ["openai"],
      default_model: "openai:gpt-4o",
      models: ["openai:gpt-4o"],
      allow_api_auto_approve: false,
      capabilities: {
        interaction: true,
        plan_mode: true,
        sleep: true,
        steer: true,
        interrupt: true,
        detached_turns: true,
      },
    });
    mocks.listTerminalSessions.mockResolvedValue([]);
    mocks.getRecentWorkspaces.mockResolvedValue(null);
    mocks.listSessionCheckpoints.mockResolvedValue([]);
  });

  it("re-attaches to a running session after reload with after_seq and deduplicates events", async () => {
    const saved: Array<HarnessEvent & { seq?: number }> = [
      {
        event_type: "TurnStarted",
        ts: "2026-12-27T00:00:01Z",
        prompt: "run job",
        agent_name: "build",
        seq: 1,
      },
      {
        event_type: "ToolCallStarted",
        ts: "2026-12-27T00:00:02Z",
        tool_name: "read_file",
        args: '{"path":"a.py"}',
        tool_call_id: "c1",
        seq: 2,
      },
    ];
    mocks.listSessions.mockResolvedValue([makeSession({ status: "running" })]);
    mocks.getSessionEvents.mockResolvedValue(saved);

    mocks.streamSessionEvents.mockImplementation(async function* () {
      // Simulate duplicate seq=2 followed by saved seq=3, ephemeral live text, and seq=4
      yield {
        event_type: "ToolCallStarted",
        ts: "2026-12-27T00:00:02Z",
        tool_name: "read_file",
        args: '{"path":"a.py"}',
        tool_call_id: "c1",
        seq: 2,
      };
      yield {
        event_type: "ToolCallFinished",
        ts: "2026-12-27T00:00:03Z",
        tool_name: "read_file",
        tool_call_id: "c1",
        output_preview: "ok",
        input_tokens: 10,
        output_tokens: 5,
        cache_read_tokens: 0,
        requests: 1,
        seq: 3,
      };
      yield {
        event_type: "AssistantTextDelta",
        ts: "2026-12-27T00:00:03.500Z",
        text: "Part 1 Part 2",
      };
      yield {
        event_type: "AssistantReply",
        ts: "2026-12-27T00:00:04Z",
        text: "Part 1 Part 2",
        model_spec: "openai:gpt-4o",
        input_tokens: 10,
        output_tokens: 5,
        cache_read_tokens: 0,
        requests: 1,
        duration_ms: 50,
        seq: 4,
      };
    });

    const store = new HarnessStore();
    await store.refresh();
    await new Promise((r) => setTimeout(r, 20));

    expect(mocks.streamSessionEvents).toHaveBeenCalledWith("sess-1", 2, expect.any(AbortSignal));
    const events = store.getState().events["sess-1"] ?? [];
    const seqs = events.map((e) => (e as { seq?: number }).seq);
    expect(seqs).toEqual([1, 2, 3, 4]);
    expect(events.some((e) => e.event_type === "AssistantTextDelta")).toBe(false);
    expect(store.getState().sessions[0]?.status).toBe("idle");
  });

  it("Stop goes through cancelSessionTurn and does not abort the SSE stream on failure", async () => {
    mocks.listSessions.mockResolvedValue([makeSession({ status: "running" })]);
    mocks.getSessionEvents.mockResolvedValue([
      {
        event_type: "TurnStarted",
        ts: "2026-12-27T00:00:01Z",
        prompt: "long work",
        agent_name: "build",
        seq: 1,
      },
    ]);

    let capturedSignal: AbortSignal | undefined;
    let releaseStream!: () => void;
    mocks.streamSessionEvents.mockImplementation(
      (_id: string, _afterSeq: number, signal: AbortSignal) => {
        capturedSignal = signal;
        return {
          [Symbol.asyncIterator]() {
            return {
              next: () =>
                new Promise<IteratorResult<HarnessEvent>>((resolve) => {
                  releaseStream = () => resolve({ value: undefined, done: true });
                }),
            };
          },
        };
      },
    );

    mocks.cancelSessionTurn.mockRejectedValueOnce(new Error("network blip"));

    const store = new HarnessStore();
    await store.refresh();
    await new Promise((r) => setTimeout(r, 10));

    // Even if cancelSessionTurn fails, Stop must NOT abort the stream or append a fake TurnStopped
    store.stop("sess-1");
    await new Promise((r) => setTimeout(r, 15));

    expect(mocks.cancelSessionTurn).toHaveBeenCalledWith("sess-1");
    expect(capturedSignal?.aborted).toBe(false);
    const events = store.getState().events["sess-1"] ?? [];
    expect(events.some((e) => e.event_type === "TurnStopped")).toBe(false);

    releaseStream();
    await new Promise((r) => setTimeout(r, 10));
  });

  it("auto-reconnects with Reconnecting state instead of RunError when stream drops during three pending approvals", async () => {
    const approvalEvents: Array<HarnessEvent & { seq?: number }> = [
      {
        event_type: "TurnStarted",
        ts: "2026-12-27T00:00:01Z",
        prompt: "run 3 commands",
        agent_name: "build",
        seq: 1,
      },
      {
        event_type: "ApprovalRequired",
        ts: "2026-12-27T00:00:02Z",
        call_id: "c1",
        tool_name: "run_bash",
        args: { command: "echo 1" },
        reason: "Run echo 1",
        seq: 2,
      },
      {
        event_type: "ApprovalRequired",
        ts: "2026-12-27T00:00:03Z",
        call_id: "c2",
        tool_name: "run_bash",
        args: { command: "echo 2" },
        reason: "Run echo 2",
        seq: 3,
      },
      {
        event_type: "ApprovalRequired",
        ts: "2026-12-27T00:00:04Z",
        call_id: "c3",
        tool_name: "run_bash",
        args: { command: "echo 3" },
        reason: "Run echo 3",
        seq: 4,
      },
    ];

    mocks.listSessions
      .mockResolvedValueOnce([makeSession({ status: "idle" })])
      .mockResolvedValue([makeSession({ status: "awaiting_approval" })]);
    mocks.getSessionEvents
      .mockResolvedValueOnce([])
      // First reconnect attempt fails (network still changing)
      .mockRejectedValueOnce(new TypeError("Failed to fetch"))
      // Second reconnect attempt succeeds with all 3 approvals intact
      .mockResolvedValueOnce(approvalEvents);

    mocks.streamTurn.mockImplementation(async function* () {
      for (const ev of approvalEvents) {
        yield ev;
      }
      throw new TypeError("Error in input stream");
    });

    let finishReconnectedStream!: () => void;
    mocks.streamSessionEvents.mockImplementation(async function* () {
      await new Promise<void>((resolve) => {
        finishReconnectedStream = resolve;
      });
      yield {
        event_type: "AssistantReply",
        ts: "2026-12-27T00:00:10Z",
        text: "All 3 done",
        model_spec: "openai:gpt-4o",
        input_tokens: 10,
        output_tokens: 5,
        cache_read_tokens: 0,
        requests: 1,
        duration_ms: 50,
        seq: 5,
      };
    });

    const store = new HarnessStore({ reconnectDelaysMs: [15, 15] });
    await store.refresh();

    store.sendPrompt("sess-1", "run 3 commands");
    // Wait right after stream drops (before second reconnect succeeds)
    await new Promise((r) => setTimeout(r, 8));

    // Must show Reconnecting (NOT RunError / "Run failed") and keep awaiting_approval
    expect(store.getState().reconnectingSessions?.["sess-1"]).toBe(true);
    expect(store.getState().sessions[0]?.status).toBe("awaiting_approval");
    expect((store.getState().events["sess-1"] ?? []).some((e) => e.event_type === "RunError")).toBe(
      false,
    );

    // Wait for automatic reconnect retry to succeed and attach streamSessionEvents
    await new Promise((r) => setTimeout(r, 60));

    expect(store.getState().reconnectingSessions?.["sess-1"]).toBeUndefined();
    expect(mocks.streamSessionEvents).toHaveBeenCalledWith("sess-1", 4, expect.any(AbortSignal));
    const pendingIds = (store.getState().events["sess-1"] ?? [])
      .filter((e) => e.event_type === "ApprovalRequired")
      .map((e) => (e as { call_id: string }).call_id);
    expect(pendingIds).toEqual(["c1", "c2", "c3"]);

    finishReconnectedStream();
    await new Promise((r) => setTimeout(r, 15));
    expect(store.getState().sessions[0]?.status).toBe("idle");
    expect((store.getState().events["sess-1"] ?? []).some((e) => e.event_type === "RunError")).toBe(
      false,
    );
  });

  it("PR #130 fix 3a: restores unsent prompt and warns when connection was down before sending", async () => {
    mocks.listSessions.mockResolvedValue([makeSession({ status: "idle" })]);
    mocks.getSessionEvents
      .mockResolvedValueOnce([])
      // First reconnect fails while offline, second succeeds showing server never received the message
      .mockRejectedValueOnce(new TypeError("Failed to fetch"))
      .mockResolvedValueOnce([]);

    mocks.streamTurn.mockImplementation(() => ({
      [Symbol.asyncIterator]() {
        return {
          next: () => Promise.reject(new TypeError("Failed to fetch")),
        };
      },
    }));

    const store = new HarnessStore({ reconnectDelaysMs: [15, 15] });
    await store.refresh();

    store.sendPrompt("sess-1", "unsent message");
    await new Promise((r) => setTimeout(r, 8));

    // Reconnecting without claiming an active running task
    expect(store.getState().reconnectingSessions?.["sess-1"]).toBe(true);
    expect(store.getState().reconnectingHasActiveTask?.["sess-1"]).toBeFalsy();

    // Wait for reconnect to complete
    await new Promise((r) => setTimeout(r, 60));

    expect(store.getState().reconnectingSessions?.["sess-1"]).toBeUndefined();
    expect(store.getState().pendingRestore?.["sess-1"]?.messages).toEqual(["unsent message"]);
    expect(mocks.toastError).toHaveBeenCalledWith(expect.stringMatching(/wasn't sent/i));
    // Never sent twice!
    expect(mocks.streamTurn).toHaveBeenCalledTimes(1);
    expect(mocks.streamSessionEvents).not.toHaveBeenCalled();
  });

  it("PR #130 fix 3b: follows live turn without restoring or re-sending when cut just after server received the message", async () => {
    const startedEvent: HarnessEvent & { seq: number } = {
      event_type: "TurnStarted",
      ts: "2026-12-27T00:00:01Z",
      prompt: "already received",
      agent_name: "build",
      seq: 1,
    };

    mocks.listSessions
      .mockResolvedValueOnce([makeSession({ status: "idle" })])
      .mockResolvedValueOnce([makeSession({ status: "running" })]);
    mocks.getSessionEvents.mockResolvedValueOnce([]).mockResolvedValueOnce([startedEvent]);

    // Connection dropped before client received the first SSE chunk, even though server got the POST
    mocks.streamTurn.mockImplementation(() => ({
      [Symbol.asyncIterator]() {
        return {
          next: () => Promise.reject(new TypeError("Error in input stream")),
        };
      },
    }));

    mocks.streamSessionEvents.mockImplementation(async function* () {
      yield {
        event_type: "AssistantReply",
        ts: "2026-12-27T00:00:03Z",
        text: "Done!",
        model_spec: "openai:gpt-4o",
        input_tokens: 10,
        output_tokens: 5,
        cache_read_tokens: 0,
        requests: 1,
        duration_ms: 40,
        seq: 2,
      };
    });

    const store = new HarnessStore({ reconnectDelaysMs: [15] });
    await store.refresh();

    store.sendPrompt("sess-1", "already received");
    await new Promise((r) => setTimeout(r, 50));

    expect(store.getState().reconnectingSessions?.["sess-1"]).toBeUndefined();
    // Must NOT restore to input box, warn unsent, or send twice
    expect(store.getState().pendingRestore?.["sess-1"]).toBeUndefined();
    expect(mocks.toastError).not.toHaveBeenCalled();
    expect(mocks.streamTurn).toHaveBeenCalledTimes(1);
    expect(mocks.streamSessionEvents).toHaveBeenCalledWith("sess-1", 1, expect.any(AbortSignal));
    expect(store.getState().sessions[0]?.status).toBe("idle");
  });
});
