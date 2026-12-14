import { afterEach, describe, expect, it, vi } from "vitest";

import * as api from "@/api/client";
import type { HarnessEvent } from "@/api/client";
import { needsApproval } from "@/lib/harness/approval";
import { collectPins } from "@/lib/harness/pins";
import { applyEvent } from "@/lib/harness/session";
import { buildTimeline, pendingApproval, type TimelineEntry } from "@/lib/harness/timeline";
import { analyzeTrace, parseJsonl } from "@/lib/harness/trace";
import { cachedPct, sumUsage } from "@/lib/harness/usage";
import { HarnessStore } from "@/store/harness-store";

const zero = { input_tokens: 0, output_tokens: 0, cache_read_tokens: 0, requests: 0 };
const ts = "2026-12-08T09:00:00.000Z";
const turn = (prompt: string): HarnessEvent => ({
  event_type: "TurnStarted",
  ts,
  prompt,
  agent_name: "build",
});
const error = (message: string): HarnessEvent => ({ event_type: "RunError", ts, message, ...zero });

const sampleSession = (overrides: Partial<api.SessionInfo> = {}): api.SessionInfo => ({
  session_id: "sess-test-1",
  title: "Test session",
  agent_name: "build",
  model_spec: "openai:gpt-6.1-terra",
  sandbox: "local",
  auto_approve: false,
  status: "idle",
  turns: 0,
  input_tokens: 0,
  output_tokens: 0,
  cache_read_tokens: 0,
  requests: 0,
  ...overrides,
});

describe("approval policy", () => {
  const off = { autoApprove: false, sessionAllowed: [] };

  it("asks for approval for run_bash, write_file and edit_file when Auto-Approve is off", () => {
    for (const tool of ["run_bash", "write_file", "edit_file"]) {
      expect(needsApproval(tool, off)).toBe(true);
    }
  });

  it("never asks for read-only tools", () => {
    for (const tool of ["read_file", "glob_files", "grep_search", "load_skill", "delegate_task"]) {
      expect(needsApproval(tool, off)).toBe(false);
    }
  });

  it("asks for nothing when Auto-Approve is on", () => {
    expect(needsApproval("run_bash", { autoApprove: true, sessionAllowed: [] })).toBe(false);
  });

  it("Always Allow (Session) skips later prompts for that tool only", () => {
    const opts = { autoApprove: false, sessionAllowed: new Set(["run_bash"]) };
    expect(needsApproval("run_bash", opts)).toBe(false);
    expect(needsApproval("edit_file", opts)).toBe(true);
  });

  it("auto_edits approves write_file and edit_file but asks for run_bash", () => {
    const opts = {
      autoApprove: false,
      permissionMode: "auto_edits" as const,
      sessionAllowed: [],
    };
    expect(needsApproval("read_file", opts)).toBe(false);
    expect(needsApproval("write_file", opts)).toBe(false);
    expect(needsApproval("edit_file", opts)).toBe(false);
    expect(needsApproval("run_bash", opts)).toBe(true);
  });
});

describe("pinned rules", () => {
  it("survive context compaction", () => {
    const events: TimelineEntry[] = [
      turn("Fix the test\n!PIN -> Never modify files under migrations/"),
      {
        event_type: "ContextCompacted",
        ts,
        before_messages: 24,
        after_messages: 8,
        tokens_before: 124000,
        tokens_after: 18000,
      },
      turn("Now add a regression test\n!PIN ->Run pytest -q first"),
    ];
    expect(collectPins(events)).toEqual([
      "Never modify files under migrations/",
      "Run pytest -q first",
    ]);
  });
});

describe("usage", () => {
  it("reports the cached share of input tokens as a whole percent", () => {
    expect(cachedPct(48200, 45308)).toBe(94);
    expect(cachedPct(0, 0)).toBe(0);
  });

  it("counts one final total per turn (using last ToolCallFinished on TurnStopped)", () => {
    const events: TimelineEntry[] = [
      // Turn 1: 2 tool calls + final reply (running totals: 100 -> 200 -> 300)
      turn("first"),
      { event_type: "ToolCallStarted", ts, tool_name: "read_file", args: "{}" },
      {
        event_type: "ToolCallFinished",
        ts,
        tool_name: "read_file",
        output_preview: "ok",
        input_tokens: 100,
        output_tokens: 10,
        cache_read_tokens: 0,
        requests: 1,
      },
      { event_type: "ToolCallStarted", ts, tool_name: "edit_file", args: "{}" },
      {
        event_type: "ToolCallFinished",
        ts,
        tool_name: "edit_file",
        output_preview: "ok",
        input_tokens: 200,
        output_tokens: 25,
        cache_read_tokens: 40,
        requests: 2,
      },
      {
        event_type: "AssistantReply",
        ts,
        text: "done",
        input_tokens: 300,
        output_tokens: 50,
        cache_read_tokens: 90,
        requests: 3,
      },
      // Turn 2: stopped after two tool calls with no reply (running totals: 150 -> 250)
      turn("stopped turn"),
      { event_type: "ToolCallStarted", ts, tool_name: "run_bash", args: "{}" },
      {
        event_type: "ToolCallFinished",
        ts,
        tool_name: "run_bash",
        output_preview: "ok",
        input_tokens: 150,
        output_tokens: 15,
        cache_read_tokens: 20,
        requests: 1,
      },
      { event_type: "ToolCallStarted", ts, tool_name: "run_bash", args: "{}" },
      {
        event_type: "ToolCallFinished",
        ts,
        tool_name: "run_bash",
        output_preview: "ok",
        input_tokens: 250,
        output_tokens: 30,
        cache_read_tokens: 60,
        requests: 2,
      },
      { event_type: "TurnStopped", ts, reason: "cancelled" },
    ];
    const u = sumUsage(events);
    expect(u.input_tokens).toBe(550);
    expect(u.output_tokens).toBe(80);
    expect(u.cache_read_tokens).toBe(150);
    expect(u.requests).toBe(5);
  });
});

describe("trace analysis", () => {
  it("classifies each failure kind from the run error", () => {
    const kind = (message: string) =>
      analyzeTrace("t.jsonl", [turn("x"), error(message)]).failure_kind;
    expect(kind("doom_loop: identical grep_search call repeated 3 times")).toBe("doom_loop");
    expect(kind("max_steps_exceeded: stopped after 40 steps")).toBe("max_steps_exceeded");
    expect(kind("policy_refusal: user denied run_bash")).toBe("policy_refusal");
    expect(kind("provider returned 502")).toBe("runtime_error");
    expect(analyzeTrace("t.jsonl", [turn("x")]).failure_kind).toBe("ok");
  });

  it("reads a JSONL trace and counts tool calls, skipping junk lines", () => {
    const text = [
      JSON.stringify(turn("x")),
      "not json",
      "",
      JSON.stringify({ event_type: "ToolCallStarted", ts, tool_name: "read_file", args: "{}" }),
      JSON.stringify({ event_type: "ToolCallStarted", ts, tool_name: "read_file", args: "{}" }),
      JSON.stringify({ something: "else" }),
    ].join("\n");
    const events = parseJsonl(text);
    expect(events).toHaveLength(3);
    expect(analyzeTrace("t.jsonl", events).tool_frequency).toEqual([
      { tool_name: "read_file", count: 2 },
    ]);
  });
});

describe("timeline", () => {
  it("pairs a finished tool call with its start and turns delegate_task into a delegation", () => {
    const events: TimelineEntry[] = [
      turn("x"),
      {
        event_type: "ToolCallStarted",
        ts,
        tool_name: "delegate_task",
        args: JSON.stringify({ agent: "explore", task: "find it" }),
      },
      {
        event_type: "ToolCallFinished",
        ts,
        tool_name: "delegate_task",
        output_preview: "found",
        ...zero,
      },
      { event_type: "ToolCallStarted", ts, tool_name: "run_bash", args: "{}" },
    ];
    const items = buildTimeline(events);
    expect(items[1]).toMatchObject({
      kind: "delegation",
      agent: "explore",
      status: "ok",
      summary: "found",
    });
    expect(items[2]).toMatchObject({ kind: "tool", tool_name: "run_bash", status: "running" });

    const withPin = buildTimeline([
      turn("x"),
      { event_type: "RulePinned", ts, rules: ["Never touch prod"] },
    ]);
    expect(withPin[1]).toMatchObject({ kind: "pin", rules: ["Never touch prod"] });
  });

  it("stops waiting on an approval once it is resolved", () => {
    const ask: TimelineEntry = {
      event_type: "ApprovalRequired",
      ts,
      call_id: "c1",
      tool_name: "run_bash",
      args: {},
      reason: "r",
    };
    expect(pendingApproval([turn("x"), ask])?.call_id).toBe("c1");
    expect(pendingApproval([turn("x"), ask], "awaiting_approval")?.call_id).toBe("c1");
    expect(pendingApproval([turn("x"), ask], "idle")).toBeNull();
    expect(
      pendingApproval([
        turn("x"),
        ask,
        { event_type: "ApprovalResolved", ts, call_id: "c1", decision: "allow" },
      ]),
    ).toBeNull();
  });
});

describe("HarnessStore server-first behavior", () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("keeps state unchanged when patchSession rejects a model switch", async () => {
    vi.spyOn(api, "createSession").mockResolvedValueOnce(sampleSession());
    vi.spyOn(api, "patchSession").mockRejectedValueOnce(new Error("409 Conflict"));

    const store = new HarnessStore();
    const created = await store.createSession();
    expect(created).not.toBeNull();
    const sid = created!.session_id;

    await store.setModel(sid, "ollama:qwen3-coder");

    expect(store.getState().sessions.find((s) => s.session_id === sid)!.model_spec).toBe(
      "openai:gpt-6.1-terra",
    );
  });

  it("refuses setAutoApprove when server disallows api auto-approve", async () => {
    const store = new HarnessStore();
    (store as unknown as { state: { allowApiAutoApprove: boolean } }).state.allowApiAutoApprove =
      false;
    const spy = vi.spyOn(api, "patchSession");
    await store.setAutoApprove(true);
    expect(spy).not.toHaveBeenCalled();
    expect(store.getState().autoApprove).toBe(false);
  });

  it("loads health flag, sessions, and event history on refresh", async () => {
    const sess = sampleSession({ turns: 1 });
    vi.spyOn(api, "getHealth").mockResolvedValueOnce({
      status: "ok",
      agents: ["build", "plan", "explore", "reviewer"],
      providers: ["openai", "openrouter", "ollama", "lmstudio"],
      default_model: "openai:gpt-6.1-terra",
      allow_api_auto_approve: false,
    });
    vi.spyOn(api, "listSessions").mockResolvedValueOnce([sess]);
    vi.spyOn(api, "getSessionEvents").mockResolvedValueOnce([turn("hello from reload")]);

    const store = new HarnessStore();
    await store.refresh();

    if (!api.USE_MOCK_DATA) {
      expect(store.getState().allowApiAutoApprove).toBe(false);
      expect(store.getState().sessions).toHaveLength(1);
      expect(store.getState().events[sess.session_id]).toHaveLength(1);
      expect(store.getState().connectionError).toBeNull();
    }
  });

  it("extracts #token= from URL hash, persists to sessionStorage, and scrubs the hash", () => {
    window.sessionStorage.clear();
    window.history.replaceState(null, "", "/#token=one-click-tok-99");
    expect(api.getApiToken()).toBe("one-click-tok-99");
    expect(window.location.hash).toBe("");
    expect(window.sessionStorage.getItem("maverick_api_token")).toBe("one-click-tok-99");
  });

  it("updates context_tokens and compactions from server context_tokens (not cumulative turn input_tokens)", () => {
    const s0 = sampleSession({ context_tokens: 0, context_window: 16_000, compactions: 0 });
    const s1 = applyEvent(s0, {
      event_type: "AssistantReply",
      ts,
      text: "done",
      input_tokens: 90_000,
      output_tokens: 200,
      cache_read_tokens: 0,
      requests: 10,
      context_tokens: 8_500,
      context_window: 16_000,
    });
    expect(s1.context_tokens).toBe(8_500);
    expect(s1.context_window).toBe(16_000);
    expect(s1.compactions).toBe(0);

    const s2 = applyEvent(s1, {
      event_type: "ContextCompacted",
      ts,
      before_messages: 20,
      after_messages: 6,
      tokens_before: 14_500,
      tokens_after: 5_200,
    });
    expect(s2.context_tokens).toBe(5_200);
    expect(s2.compactions).toBe(1);
  });
});
