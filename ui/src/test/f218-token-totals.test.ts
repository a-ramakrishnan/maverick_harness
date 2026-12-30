import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import type { HarnessEvent, SessionInfo } from "@/api/client";
import { activeTurnMetrics, buildTimeline } from "@/lib/harness/timeline";
import { analyzeTrace } from "@/lib/harness/trace";
import { sumUsage } from "@/lib/harness/usage";

vi.mock("sonner", () => ({
  toast: {
    error: vi.fn(),
    success: vi.fn(),
    warning: vi.fn(),
    info: vi.fn(),
  },
}));

const TS = "2026-12-30T10:00:00.000Z";

function makeSession(overrides: Partial<SessionInfo> = {}): SessionInfo {
  return {
    session_id: "sess-f218",
    title: "Token test chat",
    agent_name: "build",
    model_spec: "anthropic:claude-haiku-5-5",
    sandbox: "local",
    auto_approve: false,
    status: "idle",
    turns: 0,
    input_tokens: 0,
    output_tokens: 0,
    cache_read_tokens: 0,
    requests: 0,
    ...overrides,
  };
}

/** Realistic engine events: cumulative per-turn running totals across 3 tool calls. */
function makeThreeToolEvents(): Array<HarnessEvent & { seq: number }> {
  return [
    {
      event_type: "TurnStarted",
      ts: TS,
      prompt: "inspect and fix",
      agent_name: "build",
      model_spec: "anthropic:claude-haiku-5-5",
      seq: 1,
    },
    {
      event_type: "ToolCallStarted",
      ts: TS,
      tool_name: "read_file",
      args: '{"path":"a.py"}',
      seq: 2,
    },
    {
      event_type: "ToolCallFinished",
      ts: TS,
      tool_name: "read_file",
      output_preview: "contents of a.py",
      input_tokens: 1200,
      output_tokens: 140,
      cache_read_tokens: 400,
      cache_write_tokens: 800,
      requests: 1,
      seq: 3,
    },
    {
      event_type: "ToolCallStarted",
      ts: TS,
      tool_name: "grep_search",
      args: '{"pattern":"foo"}',
      seq: 4,
    },
    {
      event_type: "ToolCallFinished",
      ts: TS,
      tool_name: "grep_search",
      output_preview: "a.py:12",
      input_tokens: 3100,
      output_tokens: 490,
      cache_read_tokens: 1600,
      cache_write_tokens: 800,
      requests: 3,
      seq: 5,
    },
    {
      event_type: "ToolCallStarted",
      ts: TS,
      tool_name: "edit_file",
      args: '{"path":"a.py"}',
      seq: 6,
    },
    {
      event_type: "ToolCallFinished",
      ts: TS,
      tool_name: "edit_file",
      output_preview: "updated a.py",
      input_tokens: 5800,
      output_tokens: 980,
      cache_read_tokens: 3500,
      cache_write_tokens: 800,
      requests: 6,
      seq: 7,
    },
  ];
}

function makeAssistantReplyEvent(seq = 8): HarnessEvent & { seq: number } {
  return {
    event_type: "AssistantReply",
    ts: TS,
    text: "Fixed a.py across 3 tool calls.",
    model_spec: "anthropic:claude-haiku-5-5",
    input_tokens: 8400,
    output_tokens: 1341,
    cache_read_tokens: 5200,
    cache_write_tokens: 800,
    requests: 9,
    duration_ms: 4200,
    seq,
  };
}

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

function sseResponseFromController(): {
  response: Response;
  push: (ev: HarnessEvent) => void;
  close: () => void;
  error: (err: unknown) => void;
} {
  const encoder = new TextEncoder();
  let streamCtrl!: ReadableStreamDefaultController<Uint8Array>;
  const stream = new ReadableStream<Uint8Array>({
    start(controller) {
      streamCtrl = controller;
    },
  });
  return {
    response: new Response(stream, {
      status: 200,
      headers: { "Content-Type": "text/event-stream" },
    }),
    push(ev: HarnessEvent) {
      streamCtrl.enqueue(encoder.encode(`data: ${JSON.stringify(ev)}\n\n`));
    },
    close() {
      streamCtrl.close();
    },
    error(err: unknown) {
      streamCtrl.error(err);
    },
  };
}

async function waitFor(predicate: () => boolean, timeoutMs = 1500): Promise<void> {
  const start = Date.now();
  while (!predicate()) {
    if (Date.now() - start > timeoutMs) {
      throw new Error("Timed out waiting for condition");
    }
    await new Promise((r) => setTimeout(r, 5));
  }
}

describe("F218: running token & step totals stay exact across live, reply, reload, reconnect, error, and stop", () => {
  let api: typeof import("@/api/client");
  let HarnessStore: (typeof import("@/store/harness-store"))["HarnessStore"];

  beforeEach(async () => {
    vi.resetModules();
    vi.stubEnv("VITE_USE_MOCK", "false");
    api = await import("@/api/client");
    ({ HarnessStore } = await import("@/store/harness-store"));
    expect(api.USE_MOCK_DATA).toBe(false);
  });

  afterEach(() => {
    vi.unstubAllEnvs();
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  it("shows exact engine totals live during 3 tool calls, after reply, and after reload & revert", async () => {
    const toolEvents = makeThreeToolEvents();
    const replyEvent = makeAssistantReplyEvent(8);
    const fullTurnEvents = [...toolEvents, replyEvent];
    const sse = sseResponseFromController();
    let sessionList: SessionInfo[] = [makeSession()];

    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      const method = (init?.method ?? "GET").toUpperCase();
      if (url.endsWith("/api/health")) {
        return jsonResponse({
          status: "ok",
          agents: ["build"],
          providers: ["anthropic"],
          default_model: "anthropic:claude-haiku-5-5",
          allow_api_auto_approve: false,
          capabilities: { detached_turns: true },
        });
      }
      if (url.endsWith("/api/sessions") && method === "GET") {
        return jsonResponse(sessionList);
      }
      if (url.endsWith("/api/terminal-sessions")) {
        return jsonResponse([]);
      }
      if (url.endsWith("/api/workspaces/recent")) {
        return jsonResponse({ current: "/tmp/proj", recent: [], picker_supported: false });
      }
      if (url.endsWith("/api/sessions/sess-f218/checkpoints")) {
        return jsonResponse([]);
      }
      if (url.endsWith("/api/sessions/sess-f218/events")) {
        return jsonResponse(sessionList[0]?.turns ? fullTurnEvents : []);
      }
      if (url.endsWith("/api/sessions/sess-f218/turns") && method === "POST") {
        return sse.response;
      }
      if (url.endsWith("/api/sessions/sess-f218/revert/1") && method === "POST") {
        return jsonResponse({
          session: sessionList[0],
          events: fullTurnEvents,
          reverted_to: 1,
        });
      }
      throw new Error(`Unexpected fetch: ${method} ${url}`);
    });
    vi.stubGlobal("fetch", fetchMock);

    const store = new HarnessStore({ syncPollIntervalMs: 0 });
    await store.refresh();

    store.sendPrompt("sess-f218", "inspect and fix");
    await waitFor(() =>
      fetchMock.mock.calls.some(([u]) => String(u).endsWith("/api/sessions/sess-f218/turns")),
    );

    // Step 1 live
    sse.push(toolEvents[0]!);
    sse.push(toolEvents[1]!);
    sse.push(toolEvents[2]!);
    await waitFor(() => (store.getState().events["sess-f218"]?.length ?? 0) === 3);
    let evs = store.getState().events["sess-f218"] ?? [];
    expect(activeTurnMetrics(evs)).toMatchObject({
      steps: 1,
      inputTokens: 1200,
      outputTokens: 140,
    });
    expect(sumUsage(evs)).toMatchObject({
      input_tokens: 1200,
      output_tokens: 140,
      cache_read_tokens: 400,
      cache_write_tokens: 800,
      requests: 1,
    });

    // Step 2 live
    sse.push(toolEvents[3]!);
    sse.push(toolEvents[4]!);
    await waitFor(() => (store.getState().events["sess-f218"]?.length ?? 0) === 5);
    evs = store.getState().events["sess-f218"] ?? [];
    expect(activeTurnMetrics(evs)).toMatchObject({
      steps: 3,
      inputTokens: 3100,
      outputTokens: 490,
    });
    expect(sumUsage(evs)).toMatchObject({
      input_tokens: 3100,
      output_tokens: 490,
      cache_read_tokens: 1600,
      cache_write_tokens: 800,
      requests: 3,
    });

    // Step 3 live (must NOT show delta 980-490=490 or 6-3=3)
    sse.push(toolEvents[5]!);
    sse.push(toolEvents[6]!);
    await waitFor(() => (store.getState().events["sess-f218"]?.length ?? 0) === 7);
    evs = store.getState().events["sess-f218"] ?? [];
    expect(activeTurnMetrics(evs)).toMatchObject({
      steps: 6,
      inputTokens: 5800,
      outputTokens: 980,
    });
    expect(sumUsage(evs)).toMatchObject({
      input_tokens: 5800,
      output_tokens: 980,
      cache_read_tokens: 3500,
      cache_write_tokens: 800,
      requests: 6,
    });

    // Final AssistantReply (must NOT show last-step delta 1341-980=361 or 9-6=3)
    sessionList = [
      makeSession({
        status: "idle",
        turns: 1,
        input_tokens: 8400,
        output_tokens: 1341,
        cache_read_tokens: 5200,
        requests: 9,
      }),
    ];
    sse.push(replyEvent);
    sse.close();
    await waitFor(() => (store.getState().events["sess-f218"]?.length ?? 0) === 8);
    await waitFor(() => store.getState().sessions[0]?.status === "idle");

    evs = store.getState().events["sess-f218"] ?? [];
    const replyCard = buildTimeline(evs).find((item) => item.kind === "assistant");
    expect(replyCard).toMatchObject({
      kind: "assistant",
      steps: 9,
      input_tokens: 8400,
      output_tokens: 1341,
      cache_read_tokens: 5200,
      cache_write_tokens: 800,
    });
    expect(sumUsage(evs)).toMatchObject({
      input_tokens: 8400,
      output_tokens: 1341,
      cache_read_tokens: 5200,
      cache_write_tokens: 800,
      requests: 9,
    });
    expect(analyzeTrace("sess-f218.jsonl", evs as HarnessEvent[])).toMatchObject({
      input_tokens: 8400,
      output_tokens: 1341,
      cache_read_tokens: 5200,
    });
    expect(store.getState().sessions[0]).toMatchObject({
      input_tokens: 8400,
      output_tokens: 1341,
      cache_read_tokens: 5200,
      requests: 9,
    });

    // After a full page reload (fresh HarnessStore calling real getSessionEvents)
    const reloadedStore = new HarnessStore({ syncPollIntervalMs: 0 });
    await reloadedStore.refresh();
    const reloadedEvs = reloadedStore.getState().events["sess-f218"] ?? [];
    const reloadedReply = buildTimeline(reloadedEvs).find((item) => item.kind === "assistant");
    expect(reloadedReply).toMatchObject({
      kind: "assistant",
      steps: 9,
      input_tokens: 8400,
      output_tokens: 1341,
      cache_read_tokens: 5200,
      cache_write_tokens: 800,
    });
    expect(sumUsage(reloadedEvs)).toMatchObject({
      input_tokens: 8400,
      output_tokens: 1341,
      cache_read_tokens: 5200,
      cache_write_tokens: 800,
      requests: 9,
    });

    // Checkpoint revert also preserves raw running totals
    const reverted = await api.revertSession("sess-f218", 1);
    expect(sumUsage(reverted.events)).toMatchObject({
      input_tokens: 8400,
      output_tokens: 1341,
      cache_read_tokens: 5200,
      cache_write_tokens: 800,
      requests: 9,
    });

    store.dispose();
    reloadedStore.dispose();
  });

  it("shows exact engine totals live and after reply when the connection drops and reconnects mid-turn", async () => {
    const toolEvents = makeThreeToolEvents();
    const replyEvent = makeAssistantReplyEvent(8);
    // Events up to tool 2 (seq 1..5) arrive before connection drops; tool 3 (seq 6..7) + reply (seq 8) arrive after reconnect.
    const beforeDrop = toolEvents.slice(0, 5);
    const turnSse = sseResponseFromController();
    const reconnectSse = sseResponseFromController();
    let sessionList: SessionInfo[] = [makeSession({ status: "idle" })];
    let eventsCalls = 0;

    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      const method = (init?.method ?? "GET").toUpperCase();
      if (url.endsWith("/api/health")) {
        return jsonResponse({
          status: "ok",
          agents: ["build"],
          providers: ["anthropic"],
          default_model: "anthropic:claude-haiku-5-5",
          allow_api_auto_approve: false,
          capabilities: { detached_turns: true },
        });
      }
      if (url.endsWith("/api/sessions") && method === "GET") {
        return jsonResponse(sessionList);
      }
      if (url.endsWith("/api/terminal-sessions")) {
        return jsonResponse([]);
      }
      if (url.endsWith("/api/workspaces/recent")) {
        return jsonResponse({ current: "/tmp/proj", recent: [], picker_supported: false });
      }
      if (url.endsWith("/api/sessions/sess-f218/checkpoints")) {
        return jsonResponse([]);
      }
      if (url.endsWith("/api/sessions/sess-f218/events")) {
        eventsCalls += 1;
        return jsonResponse(eventsCalls === 1 ? [] : beforeDrop);
      }
      if (url.endsWith("/api/sessions/sess-f218/turns") && method === "POST") {
        sessionList = [makeSession({ status: "running", turns: 1 })];
        return turnSse.response;
      }
      if (url.includes("/api/sessions/sess-f218/stream?after_seq=5") && method === "GET") {
        return reconnectSse.response;
      }
      throw new Error(`Unexpected fetch: ${method} ${url}`);
    });
    vi.stubGlobal("fetch", fetchMock);

    const store = new HarnessStore({ reconnectDelaysMs: [10, 10], syncPollIntervalMs: 0 });
    await store.refresh();

    store.sendPrompt("sess-f218", "inspect and fix");
    await waitFor(() =>
      fetchMock.mock.calls.some(([u]) => String(u).endsWith("/api/sessions/sess-f218/turns")),
    );

    for (const ev of beforeDrop) {
      turnSse.push(ev);
    }
    await waitFor(() => (store.getState().events["sess-f218"]?.length ?? 0) === 5);

    // Drop the initial SSE stream cleanly like a network hiccup
    turnSse.error(new TypeError("Error in input stream"));

    // Wait for automatic reconnect to open GET /stream?after_seq=5
    await waitFor(() =>
      fetchMock.mock.calls.some(([u]) =>
        String(u).includes("/api/sessions/sess-f218/stream?after_seq=5"),
      ),
    );

    // Tool 3 arrives over the reconnected stream: live totals must be exact running totals
    reconnectSse.push(toolEvents[5]!);
    reconnectSse.push(toolEvents[6]!);
    await waitFor(() => (store.getState().events["sess-f218"]?.length ?? 0) === 7);

    let evs = store.getState().events["sess-f218"] ?? [];
    expect(activeTurnMetrics(evs)).toMatchObject({
      steps: 6,
      inputTokens: 5800,
      outputTokens: 980,
    });
    expect(sumUsage(evs)).toMatchObject({
      input_tokens: 5800,
      output_tokens: 980,
      cache_read_tokens: 3500,
      cache_write_tokens: 800,
      requests: 6,
    });

    // Final AssistantReply arrives over the reconnected stream
    sessionList = [
      makeSession({
        status: "idle",
        turns: 1,
        input_tokens: 8400,
        output_tokens: 1341,
        cache_read_tokens: 5200,
        requests: 9,
      }),
    ];
    reconnectSse.push(replyEvent);
    reconnectSse.close();
    await waitFor(() => (store.getState().events["sess-f218"]?.length ?? 0) === 8);
    await waitFor(() => store.getState().sessions[0]?.status === "idle");

    evs = store.getState().events["sess-f218"] ?? [];
    const replyCard = buildTimeline(evs).find((item) => item.kind === "assistant");
    expect(replyCard).toMatchObject({
      kind: "assistant",
      steps: 9,
      input_tokens: 8400,
      output_tokens: 1341,
      cache_read_tokens: 5200,
      cache_write_tokens: 800,
    });
    expect(sumUsage(evs)).toMatchObject({
      input_tokens: 8400,
      output_tokens: 1341,
      cache_read_tokens: 5200,
      cache_write_tokens: 800,
      requests: 9,
    });

    store.dispose();
  });

  it("preserves exact running totals on a failed turn (RunError), both live and after reload", async () => {
    const toolEvents = makeThreeToolEvents();
    const runErrorEvent: HarnessEvent & { seq: number } = {
      event_type: "RunError",
      ts: TS,
      kind: "max_steps",
      message: "Reached max step limit (7).",
      input_tokens: 7200,
      output_tokens: 1150,
      cache_read_tokens: 4100,
      cache_write_tokens: 800,
      requests: 7,
      duration_ms: 3500,
      seq: 8,
    };
    const failedTurnEvents = [...toolEvents, runErrorEvent];
    const sse = sseResponseFromController();
    let failed = false;

    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      const method = (init?.method ?? "GET").toUpperCase();
      if (url.endsWith("/api/health")) {
        return jsonResponse({
          status: "ok",
          agents: ["build"],
          providers: ["anthropic"],
          default_model: "anthropic:claude-haiku-5-5",
          allow_api_auto_approve: false,
          capabilities: { detached_turns: true },
        });
      }
      if (url.endsWith("/api/sessions") && method === "GET") {
        return jsonResponse([
          makeSession(
            failed
              ? {
                  status: "error",
                  turns: 1,
                  input_tokens: 7200,
                  output_tokens: 1150,
                  cache_read_tokens: 4100,
                  requests: 7,
                }
              : {},
          ),
        ]);
      }
      if (url.endsWith("/api/terminal-sessions")) return jsonResponse([]);
      if (url.endsWith("/api/workspaces/recent")) {
        return jsonResponse({ current: "/tmp/proj", recent: [], picker_supported: false });
      }
      if (url.endsWith("/api/sessions/sess-f218/checkpoints")) return jsonResponse([]);
      if (url.endsWith("/api/sessions/sess-f218/events")) {
        return jsonResponse(failed ? failedTurnEvents : []);
      }
      if (url.endsWith("/api/sessions/sess-f218/turns") && method === "POST") {
        return sse.response;
      }
      throw new Error(`Unexpected fetch: ${method} ${url}`);
    });
    vi.stubGlobal("fetch", fetchMock);

    const store = new HarnessStore({ syncPollIntervalMs: 0 });
    await store.refresh();

    store.sendPrompt("sess-f218", "inspect and fix");
    await waitFor(() =>
      fetchMock.mock.calls.some(([u]) => String(u).endsWith("/api/sessions/sess-f218/turns")),
    );

    for (const ev of toolEvents) sse.push(ev);
    failed = true;
    sse.push(runErrorEvent);
    sse.close();
    await waitFor(() => (store.getState().events["sess-f218"]?.length ?? 0) === 8);

    const liveEvs = store.getState().events["sess-f218"] ?? [];
    const errorCard = buildTimeline(liveEvs).find((item) => item.kind === "error");
    expect(errorCard).toMatchObject({
      kind: "error",
      input_tokens: 7200,
      output_tokens: 1150,
      cache_read_tokens: 4100,
      cache_write_tokens: 800,
    });
    expect(sumUsage(liveEvs)).toMatchObject({
      input_tokens: 7200,
      output_tokens: 1150,
      cache_read_tokens: 4100,
      cache_write_tokens: 800,
      requests: 7,
    });
    expect(analyzeTrace("failed.jsonl", liveEvs as HarnessEvent[])).toMatchObject({
      input_tokens: 7200,
      output_tokens: 1150,
      cache_read_tokens: 4100,
    });

    // Reload preserves exact failed-turn totals
    const reloaded = new HarnessStore({ syncPollIntervalMs: 0 });
    await reloaded.refresh();
    const reloadedEvs = reloaded.getState().events["sess-f218"] ?? [];
    expect(sumUsage(reloadedEvs)).toMatchObject({
      input_tokens: 7200,
      output_tokens: 1150,
      cache_read_tokens: 4100,
      cache_write_tokens: 800,
      requests: 7,
    });
    expect(buildTimeline(reloadedEvs).find((item) => item.kind === "error")).toMatchObject({
      input_tokens: 7200,
      output_tokens: 1150,
      cache_read_tokens: 4100,
      cache_write_tokens: 800,
    });

    // Edge case 1: a zero-usage RunError after 3 tool calls (no AssistantReply) preserves Tool 3 totals
    const zeroErrorEvents: HarnessEvent[] = [
      ...toolEvents,
      {
        event_type: "RunError",
        ts: TS,
        message: "runtime_error: stream failed",
        input_tokens: 0,
        output_tokens: 0,
        cache_read_tokens: 0,
        cache_write_tokens: 0,
        requests: 0,
      },
    ];
    expect(sumUsage(zeroErrorEvents)).toMatchObject({
      input_tokens: 5800,
      output_tokens: 980,
      cache_read_tokens: 3500,
      cache_write_tokens: 800,
      requests: 6,
    });
    expect(buildTimeline(zeroErrorEvents).find((item) => item.kind === "error")).toMatchObject({
      input_tokens: 5800,
      output_tokens: 980,
      cache_read_tokens: 3500,
      cache_write_tokens: 800,
    });
    expect(analyzeTrace("zero-err.jsonl", zeroErrorEvents)).toMatchObject({
      input_tokens: 5800,
      output_tokens: 980,
      cache_read_tokens: 3500,
    });

    // Edge case 2: doom-loop AssistantReply followed by zero-usage RunError does NOT double count
    const doomLoopEvents: HarnessEvent[] = [
      ...toolEvents,
      makeAssistantReplyEvent(8),
      {
        event_type: "RunError",
        ts: TS,
        kind: "doom_loop",
        message: "doom_loop",
        input_tokens: 0,
        output_tokens: 0,
        cache_read_tokens: 0,
        cache_write_tokens: 0,
        requests: 0,
      },
    ];
    expect(sumUsage(doomLoopEvents)).toMatchObject({
      input_tokens: 8400,
      output_tokens: 1341,
      cache_read_tokens: 5200,
      cache_write_tokens: 800,
      requests: 9,
    });

    store.dispose();
    reloaded.dispose();
  });

  it("preserves exact running totals on a stopped turn (TurnStopped), both live and after reload", async () => {
    const toolEvents = makeThreeToolEvents();
    const stoppedEvent: HarnessEvent & { seq: number } = {
      event_type: "TurnStopped",
      ts: TS,
      reason: "cancelled",
      seq: 8,
    };
    const stoppedTurnEvents = [...toolEvents, stoppedEvent];
    const sse = sseResponseFromController();
    let stopped = false;

    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      const method = (init?.method ?? "GET").toUpperCase();
      if (url.endsWith("/api/health")) {
        return jsonResponse({
          status: "ok",
          agents: ["build"],
          providers: ["anthropic"],
          default_model: "anthropic:claude-haiku-5-5",
          allow_api_auto_approve: false,
          capabilities: { detached_turns: true },
        });
      }
      if (url.endsWith("/api/sessions") && method === "GET") {
        return jsonResponse([
          makeSession(
            stopped
              ? {
                  status: "idle",
                  turns: 1,
                  input_tokens: 5800,
                  output_tokens: 980,
                  cache_read_tokens: 3500,
                  requests: 6,
                }
              : {},
          ),
        ]);
      }
      if (url.endsWith("/api/terminal-sessions")) return jsonResponse([]);
      if (url.endsWith("/api/workspaces/recent")) {
        return jsonResponse({ current: "/tmp/proj", recent: [], picker_supported: false });
      }
      if (url.endsWith("/api/sessions/sess-f218/checkpoints")) return jsonResponse([]);
      if (url.endsWith("/api/sessions/sess-f218/events")) {
        return jsonResponse(stopped ? stoppedTurnEvents : []);
      }
      if (url.endsWith("/api/sessions/sess-f218/turns") && method === "POST") {
        return sse.response;
      }
      throw new Error(`Unexpected fetch: ${method} ${url}`);
    });
    vi.stubGlobal("fetch", fetchMock);

    const store = new HarnessStore({ syncPollIntervalMs: 0 });
    await store.refresh();

    store.sendPrompt("sess-f218", "inspect and fix");
    await waitFor(() =>
      fetchMock.mock.calls.some(([u]) => String(u).endsWith("/api/sessions/sess-f218/turns")),
    );

    for (const ev of toolEvents) sse.push(ev);
    stopped = true;
    sse.push(stoppedEvent);
    sse.close();
    await waitFor(() => (store.getState().events["sess-f218"]?.length ?? 0) === 8);
    await waitFor(() => store.getState().sessions[0]?.status === "idle");

    const liveEvs = store.getState().events["sess-f218"] ?? [];
    expect(sumUsage(liveEvs)).toMatchObject({
      input_tokens: 5800,
      output_tokens: 980,
      cache_read_tokens: 3500,
      cache_write_tokens: 800,
      requests: 6,
    });
    expect(analyzeTrace("stopped.jsonl", liveEvs as HarnessEvent[])).toMatchObject({
      input_tokens: 5800,
      output_tokens: 980,
      cache_read_tokens: 3500,
    });

    // Reload preserves exact stopped-turn totals
    const reloaded = new HarnessStore({ syncPollIntervalMs: 0 });
    await reloaded.refresh();
    const reloadedEvs = reloaded.getState().events["sess-f218"] ?? [];
    expect(sumUsage(reloadedEvs)).toMatchObject({
      input_tokens: 5800,
      output_tokens: 980,
      cache_read_tokens: 3500,
      cache_write_tokens: 800,
      requests: 6,
    });

    // A second completed turn adds cleanly on top of the stopped turn
    const twoTurns: HarnessEvent[] = [
      ...stoppedTurnEvents,
      {
        event_type: "TurnStarted",
        ts: TS,
        prompt: "finish up",
        agent_name: "build",
        model_spec: "anthropic:claude-haiku-5-5",
      },
      {
        event_type: "AssistantReply",
        ts: TS,
        text: "All done.",
        model_spec: "anthropic:claude-haiku-5-5",
        input_tokens: 2000,
        output_tokens: 300,
        cache_read_tokens: 1500,
        cache_write_tokens: 100,
        requests: 2,
      },
    ];
    expect(sumUsage(twoTurns)).toMatchObject({
      input_tokens: 7800,
      output_tokens: 1280,
      cache_read_tokens: 5000,
      cache_write_tokens: 900,
      requests: 8,
    });

    store.dispose();
    reloaded.dispose();
  });
});
