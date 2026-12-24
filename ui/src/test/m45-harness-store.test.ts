import { beforeEach, describe, expect, it, vi } from "vitest";

import type { HarnessEvent, SessionInfo } from "@/api/client";

const mocks = vi.hoisted(() => ({
  getHealth: vi.fn(),
  listSessions: vi.fn(),
  listTerminalSessions: vi.fn(),
  getSessionEvents: vi.fn(),
  listSessionCheckpoints: vi.fn(),
  streamTurn: vi.fn(),
  steerSession: vi.fn(),
  queueSessionPrompt: vi.fn(),
  interruptSession: vi.fn(),
  cancelSessionTurn: vi.fn(),
}));

vi.mock("@/api/client", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@/api/client")>();
  return {
    ...actual,
    USE_MOCK_DATA: false,
    getHealth: mocks.getHealth,
    listSessions: mocks.listSessions,
    listTerminalSessions: mocks.listTerminalSessions,
    getSessionEvents: mocks.getSessionEvents,
    listSessionCheckpoints: mocks.listSessionCheckpoints,
    streamTurn: mocks.streamTurn,
    steerSession: mocks.steerSession,
    queueSessionPrompt: mocks.queueSessionPrompt,
    interruptSession: mocks.interruptSession,
    cancelSessionTurn: mocks.cancelSessionTurn,
  };
});

import { HarnessStore } from "@/store/harness-store";

function makeSession(overrides: Partial<SessionInfo> = {}): SessionInfo {
  return {
    session_id: "sess-1",
    title: "Test session",
    agent_name: "build",
    model_spec: "anthropic:claude-haiku-5-5",
    sandbox: "local",
    permission_mode: "supervised",
    auto_approve: false,
    status: "idle",
    turns: 1,
    input_tokens: 100,
    output_tokens: 20,
    cache_read_tokens: 0,
    requests: 1,
    queued_prompts: [],
    pending_steers: [],
    ...overrides,
  };
}

function makeDeferredStream() {
  const queue: HarnessEvent[] = [];
  let notify: (() => void) | null = null;
  let closed = false;

  const push = (ev: HarnessEvent) => {
    queue.push(ev);
    notify?.();
    notify = null;
  };
  const close = () => {
    closed = true;
    notify?.();
    notify = null;
  };
  async function* gen(): AsyncGenerator<HarnessEvent> {
    while (true) {
      while (queue.length > 0) {
        yield queue.shift()!;
      }
      if (closed) return;
      await new Promise<void>((r) => {
        notify = r;
      });
    }
  }
  return { push, close, gen };
}

async function flushMicrotasks() {
  await Promise.resolve();
  await Promise.resolve();
  await new Promise((r) => setTimeout(r, 0));
}

describe("M45 Phase 4 — HarnessStore steer, queue, interrupt, stop, and error restore", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    mocks.getHealth.mockResolvedValue({
      status: "ok",
      default_model: "anthropic:claude-haiku-5-5",
      models: ["anthropic:claude-haiku-5-5"],
      allow_api_auto_approve: false,
      capabilities: {
        interaction: true,
        plan_mode: true,
        sleep: true,
        steer: true,
        interrupt: true,
      },
    });
    mocks.listTerminalSessions.mockResolvedValue([]);
    mocks.listSessionCheckpoints.mockResolvedValue([]);
    mocks.getSessionEvents.mockResolvedValue([]);
  });

  it("handles late steer queued, failed Steer/Queue/Interrupt restore, and Interrupt returned_steers", async () => {
    const sess = makeSession({ status: "running" });
    mocks.listSessions.mockResolvedValue([sess]);

    const store = new HarnessStore();
    await store.refresh();

    // Late steer returns status "queued" -> shows up in queued_prompts
    mocks.steerSession.mockResolvedValueOnce({
      status: "queued",
      queued: [{ queue_id: "q-1", prompt: "late steer", created_at: "" }],
      pending_steers: [],
    });
    await store.steerPrompt("sess-1", "late steer");
    expect(store.getState().sessions[0]?.queued_prompts).toEqual([
      { queue_id: "q-1", prompt: "late steer", created_at: "" },
    ]);

    // Failed Steer puts text back in pendingRestore
    mocks.steerSession.mockRejectedValueOnce(new Error("network down"));
    const okSteer = await store.steerPrompt("sess-1", "failed steer");
    expect(okSteer).toBe(false);
    const r1 = store.getState().pendingRestore?.["sess-1"];
    expect(r1?.messages).toEqual(["failed steer"]);
    store.consumeRestore("sess-1", r1!.token);

    // Failed Queue puts text back in pendingRestore
    mocks.queueSessionPrompt.mockRejectedValueOnce(new Error("queue failed"));
    const okQueue = await store.queuePrompt("sess-1", "failed queue");
    expect(okQueue).toBe(false);
    const r2 = store.getState().pendingRestore?.["sess-1"];
    expect(r2?.messages).toEqual(["failed queue"]);
    store.consumeRestore("sess-1", r2!.token);

    // Interrupt returns unused steers -> restored once; failed Interrupt restores prompt
    mocks.interruptSession.mockResolvedValueOnce({
      status: "interrupting",
      queued: [{ queue_id: "q-2", prompt: "new task", created_at: "" }],
      returned_steers: ["dropped steer 1"],
    });
    await store.interruptPrompt("sess-1", "new task");
    const r3 = store.getState().pendingRestore?.["sess-1"];
    expect(r3?.messages).toEqual(["dropped steer 1"]);
    store.consumeRestore("sess-1", r3!.token);

    mocks.interruptSession.mockRejectedValueOnce(new Error("interrupt failed"));
    const okInt = await store.interruptPrompt("sess-1", "failed interrupt");
    expect(okInt).toBe(false);
    expect(store.getState().pendingRestore?.["sess-1"]?.messages).toEqual(["failed interrupt"]);
  });

  it("restores returned messages ONCE on Stop whether SSE TurnStopped arrives before or after HTTP cancel", async () => {
    mocks.listSessions.mockResolvedValue([makeSession({ status: "idle" })]);
    const store = new HarnessStore();
    await store.refresh();

    // Case A: SSE TurnStopped arrives BEFORE HTTP cancel resolves
    const s1 = makeDeferredStream();
    mocks.streamTurn.mockReturnValueOnce(s1.gen());
    let resolveCancel!: (v: {
      status: string;
      returned_messages: string[];
      queued: [];
      pending_steers: [];
    }) => void;
    mocks.cancelSessionTurn.mockReturnValueOnce(
      new Promise((r) => {
        resolveCancel = r;
      }),
    );

    store.sendPrompt("sess-1", "long task");
    store.stop("sess-1");

    s1.push({
      event_type: "TurnStopped",
      ts: "2026-12-24T00:00:01Z",
      reason: "cancelled",
      returned_messages: ["waiting steer", "queued msg"],
    });
    await flushMicrotasks();
    resolveCancel({
      status: "cancelled",
      returned_messages: ["waiting steer", "queued msg"],
      queued: [],
      pending_steers: [],
    });
    s1.close();
    await flushMicrotasks();

    // Must appear ONCE, not twice!
    const restoredA = store.getState().pendingRestore?.["sess-1"];
    expect(restoredA?.messages).toEqual(["waiting steer", "queued msg"]);
    store.consumeRestore("sess-1", restoredA!.token);

    // Case B: Another window stops the session (this window never called stop()) -> NO restore
    const s2 = makeDeferredStream();
    mocks.streamTurn.mockReturnValueOnce(s2.gen());
    store.sendPrompt("sess-1", "another task");
    s2.push({
      event_type: "TurnStopped",
      ts: "2026-12-24T00:00:02Z",
      reason: "cancelled",
      returned_messages: ["other window steer"],
    });
    s2.close();
    await flushMicrotasks();
    expect(store.getState().pendingRestore?.["sess-1"]).toBeUndefined();
  });

  it("restores live RunError.returned_messages, but never restores on reload (refresh)", async () => {
    mocks.listSessions.mockResolvedValue([makeSession({ status: "idle" })]);
    mocks.getSessionEvents.mockResolvedValue([
      {
        event_type: "TurnStopped",
        ts: "2026-12-24T00:00:01Z",
        reason: "cancelled",
        returned_messages: ["historical steer"],
      },
      {
        event_type: "RunError",
        ts: "2026-12-24T00:00:02Z",
        message: "boom",
        returned_messages: ["historical error steer"],
        input_tokens: 0,
        output_tokens: 0,
        cache_read_tokens: 0,
        requests: 0,
      },
    ]);

    const store = new HarnessStore();
    await store.refresh();
    // Historical events loaded on refresh must NOT restore into input
    expect(store.getState().pendingRestore?.["sess-1"]).toBeUndefined();

    // Live RunError with returned_messages DOES restore
    const s = makeDeferredStream();
    mocks.streamTurn.mockReturnValueOnce(s.gen());
    store.sendPrompt("sess-1", "failing task");
    s.push({
      event_type: "RunError",
      ts: "2026-12-24T00:00:03Z",
      message: "provider_error: 503",
      returned_messages: ["unsent steer"],
      input_tokens: 0,
      output_tokens: 0,
      cache_read_tokens: 0,
      requests: 0,
    });
    s.close();
    await flushMicrotasks();
    expect(store.getState().pendingRestore?.["sess-1"]?.messages).toEqual(["unsent steer"]);
  });

  it("settles session status to idle after Interrupt with an instant reply (F101)", async () => {
    mocks.listSessions.mockResolvedValue([makeSession({ status: "idle" })]);
    const store = new HarnessStore();
    await store.refresh();

    const s = makeDeferredStream();
    mocks.streamTurn.mockReturnValueOnce(s.gen());
    let resolveInterrupt!: (v: {
      status: string;
      queued: { queue_id: string; prompt: string; created_at: string }[];
      returned_steers: string[];
    }) => void;
    mocks.interruptSession.mockReturnValueOnce(
      new Promise((r) => {
        resolveInterrupt = r;
      }),
    );

    store.sendPrompt("sess-1", "long task");
    s.push({
      event_type: "TurnStarted",
      ts: "2026-12-24T00:00:01Z",
      prompt: "long task",
      agent_name: "build",
    });
    await flushMicrotasks();

    const intPromise = store.interruptPrompt("sess-1", "quick question");

    // SSE delivers the entire interrupt + instant reply sequence while HTTP /interrupt is in flight:
    s.push({
      event_type: "QueueUpdated",
      ts: "2026-12-24T00:00:02Z",
      queued: [{ queue_id: "q-fast", prompt: "quick question", created_at: "" }],
    });
    s.push({
      event_type: "TurnStopped",
      ts: "2026-12-24T00:00:02Z",
      reason: "interrupted",
    });
    s.push({
      event_type: "QueueUpdated",
      ts: "2026-12-24T00:00:02Z",
      queued: [],
    });
    s.push({
      event_type: "TurnStarted",
      ts: "2026-12-24T00:00:02Z",
      prompt: "quick question",
      agent_name: "build",
    });
    await flushMicrotasks();

    // HTTP /interrupt resolves right before AssistantReply with stale queued=[q-fast]!
    resolveInterrupt({
      status: "interrupting",
      queued: [{ queue_id: "q-fast", prompt: "quick question", created_at: "" }],
      returned_steers: [],
    });
    await intPromise;

    s.push({
      event_type: "AssistantReply",
      ts: "2026-12-24T00:00:02Z",
      text: "Instant answer!",
      input_tokens: 10,
      output_tokens: 5,
      cache_read_tokens: 0,
      requests: 1,
    });
    s.close();
    await flushMicrotasks();

    // Session MUST settle to idle with empty queue (never stuck on "running").
    expect(store.getState().sessions[0]?.status).toBe("idle");
    expect(store.getState().sessions[0]?.queued_prompts).toEqual([]);
  });
});
