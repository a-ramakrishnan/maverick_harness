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
    vi.clearAllMocks();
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
        event_type: "AssistantTextDelta",
        ts: "2026-12-27T00:00:02Z",
        text: "Part 1 ",
        seq: 2,
      },
    ];
    mocks.listSessions.mockResolvedValue([makeSession({ status: "running" })]);
    mocks.getSessionEvents.mockResolvedValue(saved);

    mocks.streamSessionEvents.mockImplementation(async function* () {
      // Simulate duplicate seq=2 followed by live seq=3 and seq=4
      yield {
        event_type: "AssistantTextDelta",
        ts: "2026-12-27T00:00:02Z",
        text: "Part 1 ",
        seq: 2,
      };
      yield {
        event_type: "AssistantTextDelta",
        ts: "2026-12-27T00:00:03Z",
        text: "Part 2",
        seq: 3,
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

    expect(mocks.streamSessionEvents).toHaveBeenCalledWith(
      "sess-1",
      2,
      expect.any(AbortSignal),
      expect.objectContaining({ prevIn: 0 }),
    );
    const events = store.getState().events["sess-1"] ?? [];
    const seqs = events.map((e) => (e as { seq?: number }).seq);
    expect(seqs).toEqual([1, 2, 3, 4]);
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
});
