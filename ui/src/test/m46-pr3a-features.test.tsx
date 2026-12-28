import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import type { HarnessEvent, SessionInfo } from "@/api/client";

const mocks = vi.hoisted(() => ({
  getHealth: vi.fn(),
  listSessions: vi.fn(),
  listTerminalSessions: vi.fn(),
  getRecentWorkspaces: vi.fn(),
  getSessionEvents: vi.fn(),
  createSession: vi.fn(),
  deleteSession: vi.fn(),
  patchSession: vi.fn(),
  streamTurn: vi.fn(),
  streamSessionEvents: vi.fn(),
  listSessionCheckpoints: vi.fn(),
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
    createSession: mocks.createSession,
    deleteSession: mocks.deleteSession,
    patchSession: mocks.patchSession,
    streamTurn: mocks.streamTurn,
    streamSessionEvents: mocks.streamSessionEvents,
    listSessionCheckpoints: mocks.listSessionCheckpoints,
  };
});

import { TimelineCard } from "@/components/chat/Timeline";
import { formatDateTimeTooltip, formatTime } from "@/lib/harness/format";
import { buildTimeline } from "@/lib/harness/timeline";
import { HarnessStore } from "@/store/harness-store";

beforeEach(() => {
  vi.clearAllMocks();
  mocks.getHealth.mockResolvedValue({
    status: "ok",
    agents: ["build"],
    providers: ["ollama"],
    default_model: "ollama:qwen3.5:9b",
    models: ["ollama:qwen3.5:9b"],
    allow_api_auto_approve: false,
    capabilities: { detached_turns: true },
  });
  mocks.listTerminalSessions.mockResolvedValue([]);
  mocks.getRecentWorkspaces.mockResolvedValue({
    current: null,
    recent: [],
    picker_supported: false,
  });
  mocks.listSessionCheckpoints.mockResolvedValue([]);
  mocks.patchSession.mockResolvedValue(undefined);
});

afterEach(() => {
  cleanup();
});

function makeSession(overrides: Partial<SessionInfo> = {}): SessionInfo {
  return {
    session_id: "sess-1",
    title: "Session 1",
    title_user_set: false,
    agent_name: "build",
    model_spec: "ollama:qwen3.5:9b",
    sandbox: "local",
    workspace_root: "/tmp/proj",
    permission_mode: "supervised",
    auto_approve: false,
    status: "idle",
    turns: 0,
    input_tokens: 0,
    output_tokens: 0,
    cache_read_tokens: 0,
    requests: 0,
    created_at: "2026-12-28T08:00:00Z",
    updated_at: "2026-12-28T08:00:00Z",
    ...overrides,
  };
}

describe("M46 PR 3A UI: F133 helper progress, F144 rename order, F153 local time, F154 cross-tab sync, F156 turn count", () => {
  it("F133: renders HelperProgress steps and stopped partial note in timeline", () => {
    const events: HarnessEvent[] = [
      {
        event_type: "HelperProgress",
        ts: "2026-12-28T08:21:00Z",
        helper_name: "explore",
        tool_name: "read_file",
        summary: "Read src/app.py",
        status: "running",
        step: 1,
      },
      {
        event_type: "HelperProgress",
        ts: "2026-12-28T08:21:05Z",
        helper_name: "explore",
        summary: "Helper 'explore' stopped after 1 step(s). Checked: Read src/app.py",
        status: "stopped",
        step: 1,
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
    expect(screen.getByText("Read src/app.py")).toBeTruthy();
    expect(screen.getByText(/Checked: Read src\/app\.py/)).toBeTruthy();
    expect(screen.getByText("stopped")).toBeTruthy();
  });

  it("F144: renaming the oldest chat keeps its position and updated_at; sending a message moves it up", async () => {
    const s3 = makeSession({
      session_id: "s3",
      title: "Newest",
      updated_at: "2026-12-28T08:03:00Z",
    });
    const s2 = makeSession({
      session_id: "s2",
      title: "Middle",
      updated_at: "2026-12-28T08:02:00Z",
    });
    const s1 = makeSession({
      session_id: "s1",
      title: "Oldest",
      updated_at: "2026-12-28T08:01:00Z",
    });

    mocks.listSessions.mockResolvedValue([s3, s2, s1]);
    mocks.getSessionEvents.mockResolvedValue([]);

    const store = new HarnessStore({ syncPollIntervalMs: 0 });
    await store.refresh();
    expect(store.getState().sessions.map((s) => s.session_id)).toEqual(["s3", "s2", "s1"]);

    await store.renameSession("s1", "Oldest Renamed");
    expect(store.getState().sessions.map((s) => s.session_id)).toEqual(["s3", "s2", "s1"]);
    const renamed = store.getState().sessions.find((s) => s.session_id === "s1");
    expect(renamed?.title).toBe("Oldest Renamed");
    expect(renamed?.updated_at).toBe("2026-12-28T08:01:00Z");

    // Sending a message moves s1 to the top
    mocks.streamTurn.mockImplementation(async function* () {
      yield {
        event_type: "TurnStarted",
        ts: "2026-12-28T08:10:00Z",
        prompt: "hi",
        agent_name: "build",
      };
    });
    store.sendPrompt("s1", "hi");
    expect(store.getState().sessions.map((s) => s.session_id)).toEqual(["s1", "s3", "s2"]);
    store.dispose();
  });

  it("F153: formats local time, includes date when not today, provides full date + timezone tooltip, and handles invalid timestamps", () => {
    const ts = "2026-12-28T08:21:00Z";
    const d = new Date(ts);
    const pad2 = (n: number) => String(n).padStart(2, "0");
    const expectedSameDay = `${pad2(d.getHours())}:${pad2(d.getMinutes())}:${pad2(d.getSeconds())}`;

    // Same local day -> HH:MM:SS
    expect(formatTime(ts, new Date(d.getFullYear(), d.getMonth(), d.getDate(), 12, 0, 0))).toBe(
      expectedSameDay,
    );
    if (process.env["TZ"] === "Asia/Kolkata") {
      expect(expectedSameDay).toBe("13:51:00");
    }
    // Different local day -> includes month/day
    const diffDay = formatTime(
      ts,
      new Date(d.getFullYear(), d.getMonth(), d.getDate() + 1, 12, 0, 0),
    );
    expect(diffDay).toContain(expectedSameDay);
    expect(diffDay).not.toBe(expectedSameDay);

    // Tooltip contains full YYYY-MM-DD HH:MM:SS and timezone
    const tip = formatDateTimeTooltip(ts);
    expect(tip).toMatch(/^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} \S+/);

    // Broken or missing timestamps never crash
    expect(formatTime("")).toBe("");
    expect(formatTime("not-a-timestamp")).toBe("not-a-timestamp");
    expect(formatDateTimeTooltip("not-a-timestamp")).toBe("not-a-timestamp");

    // Rendered TimelineCard puts full tooltip in title attribute
    const items = buildTimeline([
      { event_type: "TurnStarted", ts, prompt: "hello", agent_name: "build" },
    ]);
    render(<TimelineCard item={items[0]!} />);
    const timeEl = screen.getByTitle(tip);
    expect(timeEl).toBeTruthy();
  });

  it("F154: an open visible tab notices a task started in another tab and shows its approval", async () => {
    const idleSession = makeSession({ session_id: "sess-shared", status: "idle" });
    const runningSession = makeSession({
      session_id: "sess-shared",
      status: "awaiting_approval",
      updated_at: "2026-12-28T08:05:00Z",
    });
    const approvalEvent: HarnessEvent = {
      event_type: "ApprovalRequired",
      ts: "2026-12-28T08:05:01Z",
      call_id: "call_tab1",
      tool_name: "run_bash",
      args: { command: "pytest -q" },
      reason: "Requires approval",
      risk_class: "exec",
    };

    mocks.listSessions.mockResolvedValueOnce([idleSession]);
    mocks.getSessionEvents.mockResolvedValueOnce([]);
    mocks.streamSessionEvents.mockImplementation(async function* () {
      await new Promise((r) => setTimeout(r, 20));
      yield approvalEvent;
    });

    const tab2 = new HarnessStore({ syncPollIntervalMs: 0 });
    await tab2.refresh();
    expect(tab2.getState().sessions[0]?.status).toBe("idle");

    // Tab 1 starts a task and hits ApprovalRequired; Tab 2 syncs on focus/poll!
    mocks.listSessions.mockResolvedValue([runningSession]);
    mocks.getSessionEvents.mockResolvedValueOnce([
      {
        event_type: "TurnStarted",
        ts: "2026-12-28T08:05:00Z",
        prompt: "run tests",
        agent_name: "build",
      },
      approvalEvent,
    ]);

    await tab2.syncRunningSessions();
    expect(mocks.streamSessionEvents).toHaveBeenCalledWith(
      "sess-shared",
      expect.any(Number),
      expect.any(AbortSignal),
      expect.anything(),
    );
    const evs = tab2.getState().events["sess-shared"] ?? [];
    expect(evs.some((e) => e.event_type === "ApprovalRequired" && e.call_id === "call_tab1")).toBe(
      true,
    );
    tab2.dispose();
  });

  it("F156: reloading during a task refreshes the authoritative turn count when the stream ends", async () => {
    const runningTurn1 = makeSession({
      session_id: "sess-reload",
      status: "running",
      turns: 0,
    });
    const finishedTurn1 = makeSession({
      session_id: "sess-reload",
      status: "idle",
      turns: 1,
    });

    mocks.listSessions.mockResolvedValueOnce([runningTurn1]).mockResolvedValue([finishedTurn1]);
    mocks.getSessionEvents.mockResolvedValue([
      {
        event_type: "TurnStarted",
        ts: "2026-12-28T08:10:00Z",
        prompt: "do work",
        agent_name: "build",
      },
    ]);
    mocks.streamSessionEvents.mockImplementation(async function* () {
      yield {
        event_type: "TurnStopped",
        ts: "2026-12-28T08:10:05Z",
        reason: "cancelled",
      } as HarnessEvent;
    });

    const store = new HarnessStore({ syncPollIntervalMs: 0 });
    await store.refresh();
    // Wait for stream + post-stream listSessions() refresh
    await new Promise((r) => setTimeout(r, 40));

    expect(mocks.listSessions.mock.calls.length).toBeGreaterThanOrEqual(2);
    expect(store.getState().sessions[0]?.turns).toBe(1);
    expect(store.getState().sessions[0]?.status).toBe("idle");
    store.dispose();
  });

  it("F180: loads events for a chat created and finished in another tab, and ensureSessionEventsLoaded loads on open", async () => {
    const s1 = makeSession({ session_id: "s1", title: "Existing" });
    const s2 = makeSession({
      session_id: "s2",
      title: "Created in Tab 1",
      turns: 1,
      status: "idle",
      updated_at: "2026-12-28T08:15:00Z",
    });
    const s2Events: HarnessEvent[] = [
      {
        event_type: "TurnStarted",
        ts: "2026-12-28T08:14:55Z",
        prompt: "say hi",
        agent_name: "build",
      },
      {
        event_type: "AssistantReply",
        ts: "2026-12-28T08:15:00Z",
        text: "Hello from Tab 1!",
        model_spec: "ollama:qwen3.5:9b",
        input_tokens: 10,
        output_tokens: 5,
        cache_read_tokens: 0,
        requests: 1,
      },
    ];

    mocks.listSessions.mockResolvedValueOnce([s1]);
    mocks.getSessionEvents.mockImplementation(async (sid: string) =>
      sid === "s2" ? s2Events : [],
    );

    const tab2 = new HarnessStore({ syncPollIntervalMs: 0 });
    await tab2.refresh();
    expect(tab2.getState().events["s2"]).toBeUndefined();

    // Tab 1 creates and finishes s2; Tab 2 runs background sync
    mocks.listSessions.mockResolvedValue([s2, s1]);
    await tab2.syncRunningSessions();

    expect(tab2.getState().sessions.map((s) => s.session_id)).toEqual(["s2", "s1"]);
    const loaded = tab2.getState().events["s2"] ?? [];
    expect(
      loaded.some((e) => e.event_type === "AssistantReply" && e.text === "Hello from Tab 1!"),
    ).toBe(true);

    // Also verify ensureSessionEventsLoaded loads an unseen chat directly when opened
    const s3 = makeSession({ session_id: "s3", title: "Opened before sync", turns: 1 });
    const tab3 = new HarnessStore({ syncPollIntervalMs: 0 });
    mocks.listSessions.mockReset();
    mocks.listSessions.mockResolvedValueOnce([s3]);
    mocks.getSessionEvents.mockReset();
    mocks.getSessionEvents.mockResolvedValueOnce([]);
    await tab3.refresh();
    // Simulate unloaded state by clearing cached events for s3, then ensure load on open
    (tab3 as unknown as { state: { events: Record<string, HarnessEvent[]> } }).state.events = {};
    mocks.getSessionEvents.mockResolvedValueOnce(s2Events);
    await tab3.ensureSessionEventsLoaded("s3");
    expect((tab3.getState().events["s3"] ?? []).length).toBe(2);

    tab2.dispose();
    tab3.dispose();
  });

  it("F181: ignores stale syncRunningSessions response across create, delete, rename, and settings change and asks again", async () => {
    const base = makeSession({
      session_id: "s1",
      title: "Original",
      plan_mode: false,
      agent_name: "build",
    });

    const runHeldBackCase = async (kind: "create" | "delete" | "rename" | "change") => {
      vi.resetAllMocks();
      mocks.getHealth.mockResolvedValue({
        status: "ok",
        agents: ["build", "plan"],
        providers: ["ollama"],
        default_model: "ollama:qwen3.5:9b",
        models: ["ollama:qwen3.5:9b"],
        allow_api_auto_approve: false,
        capabilities: { detached_turns: true },
      });
      mocks.listTerminalSessions.mockResolvedValue([]);
      mocks.getRecentWorkspaces.mockResolvedValue({
        current: null,
        recent: [],
        picker_supported: false,
      });
      mocks.getSessionEvents.mockResolvedValue([]);
      mocks.patchSession.mockResolvedValue(undefined);
      mocks.deleteSession.mockResolvedValue({});

      mocks.listSessions.mockResolvedValueOnce([base]);
      const store = new HarnessStore({ syncPollIntervalMs: 0 });
      await store.refresh();

      // Start syncRunningSessions with a held-back stale response
      let releaseStale!: (v: SessionInfo[]) => void;
      const stalePromise = new Promise<SessionInfo[]>((resolve) => {
        releaseStale = resolve;
      });
      let updatedSnapshot: SessionInfo[] = [base];
      mocks.listSessions
        .mockImplementationOnce(() => stalePromise)
        .mockImplementation(async () => updatedSnapshot);

      const firstSync = store.syncRunningSessions();

      if (kind === "create") {
        const created = makeSession({ session_id: "s-new", title: "Brand New" });
        updatedSnapshot = [created, base];
        mocks.createSession.mockResolvedValueOnce(created);
        await store.createSession();
        releaseStale([base]);
        await firstSync;
        await new Promise((r) => setTimeout(r, 20));
        expect(store.getState().sessions.map((s) => s.session_id)).toEqual(["s-new", "s1"]);
      } else if (kind === "delete") {
        updatedSnapshot = [];
        await store.deleteSession("s1");
        releaseStale([base]);
        await firstSync;
        await new Promise((r) => setTimeout(r, 20));
        expect(store.getState().sessions).toEqual([]);
      } else if (kind === "rename") {
        updatedSnapshot = [{ ...base, title: "Renamed Live", title_user_set: true }];
        await store.renameSession("s1", "Renamed Live");
        releaseStale([base]);
        await firstSync;
        await new Promise((r) => setTimeout(r, 20));
        expect(store.getState().sessions[0]?.title).toBe("Renamed Live");
      } else {
        updatedSnapshot = [{ ...base, plan_mode: true }];
        await store.setPlanMode("s1", true);
        releaseStale([base]);
        await firstSync;
        await new Promise((r) => setTimeout(r, 20));
        expect(store.getState().sessions[0]?.plan_mode).toBe(true);
      }

      // Must have asked again after discarding the stale snapshot (initial refresh + stale + retry = 3+)
      expect(mocks.listSessions.mock.calls.length).toBeGreaterThanOrEqual(3);
      store.dispose();
    };

    await runHeldBackCase("create");
    await runHeldBackCase("delete");
    await runHeldBackCase("rename");
    await runHeldBackCase("change");
  });
});
