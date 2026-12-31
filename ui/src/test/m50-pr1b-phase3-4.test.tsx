import { fireEvent, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import type { HarnessEvent, SavedThinkingEntry, SessionInfo } from "@/api/client";
import {
  LiveCommandOutputBox,
  LiveThinkingBox,
  RunningTurnTimer,
  TurnGroupView,
} from "@/components/chat/Timeline";
import { AppSidebar, SIDEBAR_SETTINGS_OPEN_STORAGE_KEY } from "@/components/shell/AppSidebar";
import { appendLiveOutputRaw, renderLiveCommandOutput } from "@/lib/harness/liveOutput";
import type { TimelineEntry } from "@/lib/harness/timeline";
import { buildChatTurns, formatTurnStageLabel } from "@/lib/harness/turns";
import type { HarnessState } from "@/store/harness-store";

// Mock router & store hooks for AppSidebar F244 tests.
let mockSidebarState: HarnessState;
const mockStoreActions = {
  refresh: vi.fn(),
  setSandbox: vi.fn(),
  setDefaultPermissionMode: vi.fn(),
  setUseWorktree: vi.fn(),
  setTraceSummaries: vi.fn(),
  createSession: vi.fn(),
  deleteSession: vi.fn(),
  renameSession: vi.fn(),
  openTerminalSession: vi.fn(),
  deleteTerminalSession: vi.fn(),
};

const markdownRenderCounts = new Map<string, number>();

vi.mock("@/components/common/Markdown", () => ({
  Markdown: ({ children }: { children: string }) => {
    markdownRenderCounts.set(children, (markdownRenderCounts.get(children) ?? 0) + 1);
    return <div data-testid="mock-markdown">{children}</div>;
  },
}));

vi.mock("@tanstack/react-router", () => ({
  Link: ({ children, to, ...rest }: { children: React.ReactNode; to: string }) => (
    <a href={to} {...rest}>
      {children}
    </a>
  ),
  useLocation: () => ({ pathname: "/", search: { session: "sess-1" } }),
  useNavigate: () => vi.fn(),
}));

vi.mock("@/store/harness-store", async () => {
  const actual =
    await vi.importActual<typeof import("@/store/harness-store")>("@/store/harness-store");
  return {
    ...actual,
    useHarnessState: () => mockSidebarState,
    useHarnessStore: () => mockStoreActions,
  };
});

function makeSession(id: string, title: string): SessionInfo {
  return {
    session_id: id,
    title,
    agent_name: "build",
    model_spec: "ollama:qwen3.5:9b",
    sandbox: "local",
    workspace_root: "/tmp/demo-project",
    project_root: "/tmp/demo-project",
    permission_mode: "supervised",
    auto_approve: false,
    turns: 1,
    input_tokens: 100,
    output_tokens: 50,
    cache_read_tokens: 0,
    requests: 1,
    compactions: 0,
    context_tokens: 1000,
    context_window: 32000,
    status: "idle",
    created_at: "2026-12-31T00:00:00Z",
    updated_at: "2026-12-31T00:00:00Z",
  };
}

describe("M50 PR 1B Phase 3: live & saved thinking, preparing_next_step, and live command output", () => {
  it("renders carriage-return progress bars as one updating line without blank flicker", () => {
    expect(renderLiveCommandOutput("10%\r50%\r100%\n")).toBe("100%\n");
    expect(renderLiveCommandOutput("10%\r")).toBe("10%");
    expect(renderLiveCommandOutput("10%\r50%\r")).toBe("50%");
    expect(renderLiveCommandOutput("Header\r\n10%\r50%\r100%\nDone\n")).toBe(
      "Header\n100%\nDone\n",
    );

    // Incremental chunks update the single progress line in place.
    let raw = "";
    raw = appendLiveOutputRaw(raw, "Downloading\n10%\r");
    expect(renderLiveCommandOutput(raw)).toBe("Downloading\n10%");
    raw = appendLiveOutputRaw(raw, "50%\r");
    expect(renderLiveCommandOutput(raw)).toBe("Downloading\n50%");
    raw = appendLiveOutputRaw(raw, "100%\n");
    expect(renderLiveCommandOutput(raw)).toBe("Downloading\n100%\n");
  });

  it("renders LiveThinkingBox in grey, expands on click, and follows bottom only when near bottom", () => {
    const { rerender } = render(
      <LiveThinkingBox text={"Line 1\nLine 2\nLine 3\nLine 4\nLine 5"} />,
    );
    const box = screen.getByTestId("live-thinking-box");
    expect(box).toHaveClass("text-muted-foreground");
    const toggle = screen.getByRole("button", { name: /Thinking/i });
    expect(toggle).toHaveAttribute("aria-expanded", "false");
    expect(screen.getByText("Show all")).toBeInTheDocument();

    const scrollEl = screen.getByTestId("live-thinking-scroll");
    Object.defineProperty(scrollEl, "scrollHeight", { value: 400, configurable: true });
    Object.defineProperty(scrollEl, "clientHeight", { value: 80, configurable: true });
    scrollEl.scrollTop = 320;
    fireEvent.scroll(scrollEl);

    // At bottom -> follows new text
    rerender(<LiveThinkingBox text={"Line 1\nLine 2\nLine 3\nLine 4\nLine 5\nLine 6"} />);
    expect(scrollEl.scrollTop).toBe(400);

    // User scrolls up -> stays put when more thinking arrives
    scrollEl.scrollTop = 40;
    fireEvent.scroll(scrollEl);
    rerender(<LiveThinkingBox text={"Line 1\nLine 2\nLine 3\nLine 4\nLine 5\nLine 6\nLine 7"} />);
    expect(scrollEl.scrollTop).toBe(40);

    // Click expands to show all
    fireEvent.click(toggle);
    expect(toggle).toHaveAttribute("aria-expanded", "true");
    expect(screen.getByText("Show less")).toBeInTheDocument();
  });

  it("places saved thinking inside folded steps in exact chronological order and leaves old chats unchanged", () => {
    const events: TimelineEntry[] = [
      {
        seq: 1,
        event_type: "TurnStarted",
        ts: "2026-12-31T10:00:00Z",
        prompt: "Check app.py",
        agent_name: "build",
      } as HarnessEvent,
      {
        seq: 2,
        event_type: "ToolCallStarted",
        ts: "2026-12-31T10:00:05Z",
        tool_name: "read_file",
        tool_call_id: "c1",
        args: '{"path":"app.py"}',
      } as HarnessEvent,
      {
        seq: 3,
        event_type: "ToolCallFinished",
        ts: "2026-12-31T10:00:06Z",
        tool_name: "read_file",
        tool_call_id: "c1",
        output_preview: "1 | x = 1",
        input_tokens: 100,
        output_tokens: 20,
        cache_read_tokens: 0,
        requests: 1,
      } as HarnessEvent,
      {
        seq: 4,
        event_type: "AssistantReply",
        ts: "2026-12-31T10:00:19Z",
        text: "x is 1.",
        input_tokens: 150,
        output_tokens: 40,
        cache_read_tokens: 80,
        requests: 2,
        duration_ms: 19000,
      } as HarnessEvent,
    ];
    const savedThinking: SavedThinkingEntry[] = [
      {
        id: 1,
        turn_index: 1,
        after_seq: 1,
        request_index: 1,
        text: "First read app.py.",
        duration_ms: 4000,
        ts: "2026-12-31T10:00:04Z",
      },
      {
        id: 2,
        turn_index: 1,
        after_seq: 3,
        request_index: 2,
        text: "Now summarize x = 1.",
        duration_ms: 12000,
        ts: "2026-12-31T10:00:18Z",
      },
    ];

    // With saved thinking -> folded into steps in order: Thought 4s -> Read app.py -> Thought 12s
    const turns = buildChatTurns(events, { busy: false, thinking: savedThinking });
    expect(turns).toHaveLength(1);
    const turn = turns[0]!;
    expect(turn.stepCount).toBe(1); // still counts 1 tool step
    expect(turn.stepRows.map((r) => r.label)).toEqual([
      "Thought for 4s",
      "Read app.py",
      "Thought for 12s",
    ]);

    render(<TurnGroupView turn={turn} keepStepsOpen={true} />);
    const thought12Btn = screen.getByRole("button", { name: /Thought for 12s/i });
    fireEvent.click(thought12Btn);
    expect(screen.getByText("Now summarize x = 1.")).toBeInTheDocument();

    // Old chat without saved thinking looks identical to today (no thinking rows)
    const oldTurns = buildChatTurns(events, { busy: false });
    expect(oldTurns[0]!.stepRows.map((r) => r.label)).toEqual(["Read app.py"]);
  });

  it("formats preparing_next_step stage label in RunningTurnTimer", () => {
    expect(formatTurnStageLabel("running", "preparing_next_step")).toBe("Preparing the next step");
    render(
      <RunningTurnTimer
        status="running"
        startedAtMs={Date.now() - 5000}
        stageSinceMs={Date.now() - 2500}
        inputTokens={0}
        outputTokens={0}
        liveStage="preparing_next_step"
      />,
    );
    expect(screen.getByText("Preparing the next step")).toBeInTheDocument();
  });

  it("shows No output yet, streams live progress bar on one line, expands on click, and replaces on finish", () => {
    const runningEvents: TimelineEntry[] = [
      {
        seq: 1,
        event_type: "TurnStarted",
        ts: "2026-12-31T10:00:00Z",
        prompt: "Run build",
        agent_name: "build",
      } as HarnessEvent,
      {
        seq: 2,
        event_type: "ToolCallStarted",
        ts: "2026-12-31T10:00:01Z",
        tool_name: "run_bash",
        tool_call_id: "call_cmd_1",
        args: '{"command":"python build.py"}',
      } as HarnessEvent,
    ];
    const runningTurns = buildChatTurns(runningEvents, { busy: true });

    // Before output arrives -> "No output yet"
    const { rerender } = render(
      <TurnGroupView turn={runningTurns[0]!} keepStepsOpen={false} liveToolOutputs={{}} />,
    );
    expect(screen.getByText("No output yet")).toBeInTheDocument();

    // Live output with progress bar updates one line
    rerender(
      <TurnGroupView
        turn={runningTurns[0]!}
        keepStepsOpen={false}
        liveToolOutputs={{ call_cmd_1: "Building...\n10%\r50%\r100%\n" }}
      />,
    );
    const livePre = screen.getByTestId("live-command-output-scroll");
    expect(livePre.textContent).toBe("Building...\n100%\n");
    expect(livePre.textContent).not.toContain("10%");
    expect(livePre.textContent).not.toContain("50%");

    // Click Show more expands
    const moreBtn = screen.getByRole("button", { name: "Show more" });
    fireEvent.click(moreBtn);
    expect(screen.getByRole("button", { name: "Show less" })).toBeInTheDocument();

    // When command finishes, live box disappears and normal result replaces it
    const finishedEvents: TimelineEntry[] = [
      ...runningEvents,
      {
        seq: 3,
        event_type: "ToolCallFinished",
        ts: "2026-12-31T10:00:03Z",
        tool_name: "run_bash",
        tool_call_id: "call_cmd_1",
        output_preview: "exit_code: 0\n--- stdout ---\nBuilding...\n100%",
        input_tokens: 50,
        output_tokens: 10,
        cache_read_tokens: 0,
        requests: 1,
      } as HarnessEvent,
    ];
    const finishedTurns = buildChatTurns(finishedEvents, { busy: true });
    rerender(<TurnGroupView turn={finishedTurns[0]!} keepStepsOpen={false} liveToolOutputs={{}} />);
    expect(screen.queryByTestId("live-command-output")).not.toBeInTheDocument();
  });

  it("follows LiveCommandOutputBox only when scrolled to the bottom", () => {
    const { rerender } = render(<LiveCommandOutputBox rawOutput={"line 1\nline 2\n"} />);
    const pre = screen.getByTestId("live-command-output-scroll");
    Object.defineProperty(pre, "scrollHeight", { value: 500, configurable: true });
    Object.defineProperty(pre, "clientHeight", { value: 100, configurable: true });

    // Near bottom -> auto-follows
    pre.scrollTop = 400;
    fireEvent.scroll(pre);
    rerender(<LiveCommandOutputBox rawOutput={"line 1\nline 2\nline 3\n"} />);
    expect(pre.scrollTop).toBe(500);

    // Scrolled up -> holds position
    pre.scrollTop = 50;
    fireEvent.scroll(pre);
    rerender(<LiveCommandOutputBox rawOutput={"line 1\nline 2\nline 3\nline 4\n"} />);
    expect(pre.scrollTop).toBe(50);
  });

  it("does not re-render finished turns when live thinking or live command output arrives", () => {
    markdownRenderCounts.clear();
    const events: TimelineEntry[] = [
      {
        seq: 1,
        event_type: "TurnStarted",
        ts: "2026-12-31T10:00:00Z",
        prompt: "First",
        agent_name: "build",
      } as HarnessEvent,
      {
        seq: 2,
        event_type: "AssistantReply",
        ts: "2026-12-31T10:00:01Z",
        text: "First answer",
        input_tokens: 10,
        output_tokens: 10,
        cache_read_tokens: 0,
        requests: 1,
      } as HarnessEvent,
      {
        seq: 3,
        event_type: "TurnStarted",
        ts: "2026-12-31T10:00:02Z",
        prompt: "Second",
        agent_name: "build",
      } as HarnessEvent,
      {
        seq: 4,
        event_type: "ToolCallStarted",
        ts: "2026-12-31T10:00:03Z",
        tool_name: "run_bash",
        tool_call_id: "c_live",
        args: '{"command":"pytest"}',
      } as HarnessEvent,
    ];
    const turns = buildChatTurns(events, { busy: true });
    const stableRevert = vi.fn();

    function Wrapper({
      liveThinking,
      liveToolOutputs,
    }: {
      liveThinking: string;
      liveToolOutputs: Record<string, string>;
    }) {
      return (
        <div>
          <TurnGroupView
            turn={turns[0]!}
            keepStepsOpen={false}
            onRevert={stableRevert}
            liveText={undefined}
            liveThinking={undefined}
            liveToolOutputs={undefined}
          />
          <TurnGroupView
            turn={turns[1]!}
            keepStepsOpen={false}
            onRevert={stableRevert}
            liveText={undefined}
            liveThinking={liveThinking}
            liveToolOutputs={liveToolOutputs}
          />
        </div>
      );
    }

    const { rerender } = render(
      <Wrapper liveThinking="Think 1" liveToolOutputs={{ c_live: "out 1\n" }} />,
    );
    expect(markdownRenderCounts.get("First answer")).toBe(1);

    rerender(<Wrapper liveThinking="Think 1 + 2" liveToolOutputs={{ c_live: "out 1\nout 2\n" }} />);
    rerender(
      <Wrapper
        liveThinking="Think 1 + 2 + 3"
        liveToolOutputs={{ c_live: "out 1\nout 2\nout 3\n" }}
      />,
    );

    expect(screen.getByTestId("live-thinking-box")).toHaveTextContent("Think 1 + 2 + 3");
    expect(screen.getByTestId("live-command-output-scroll")).toHaveTextContent("out 3");
    expect(markdownRenderCounts.get("First answer")).toBe(1);
  });
});

describe("F244: AppSidebar folds settings behind one Settings button and remembers state", () => {
  beforeEach(() => {
    window.localStorage.clear();
    Object.defineProperty(window, "innerWidth", { value: 1280, configurable: true });
    Object.defineProperty(window, "innerHeight", { value: 860, configurable: true });
    mockSidebarState = {
      sessions: [
        makeSession("sess-1", "Chat One"),
        makeSession("sess-2", "Chat Two"),
        makeSession("sess-3", "Chat Three"),
        makeSession("sess-4", "Chat Four"),
        makeSession("sess-5", "Chat Five"),
        makeSession("sess-6", "Chat Six"),
      ],
      terminalSessions: [],
      events: {},
      thinking: {},
      liveTurnState: {},
      sandbox: "local",
      useWorktree: false,
      permissionMode: "supervised",
      autoApprove: false,
      traceSummaries: false,
      defaultModel: "ollama:qwen3.5:9b",
      models: ["ollama:qwen3.5:9b"],
      allowApiAutoApprove: true,
      connectionError: null,
    };
  });

  afterEach(() => {
    window.localStorage.clear();
  });

  it("folds Sandbox, Default Permissions, Worktree, Trace Summaries, Provider Keys, and Appearance behind Settings and persists state", () => {
    const { unmount } = render(<AppSidebar />);

    // By default Settings is closed so chats have maximum vertical room (at least 5 chats visible)
    const toggle = screen.getByTestId("sidebar-settings-toggle");
    expect(toggle).toHaveAttribute("aria-expanded", "false");
    expect(screen.queryByTestId("sidebar-settings-panel")).not.toBeInTheDocument();
    expect(screen.queryByRole("group", { name: "Sandbox" })).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /Provider Keys/i })).not.toBeInTheDocument();

    // All 6 chat titles are rendered in the sessions list
    for (const name of [
      "Chat One",
      "Chat Two",
      "Chat Three",
      "Chat Four",
      "Chat Five",
      "Chat Six",
    ]) {
      expect(screen.getByText(name)).toBeInTheDocument();
    }

    // Click Settings -> all 6 controls are reachable and persisted
    fireEvent.click(toggle);
    expect(toggle).toHaveAttribute("aria-expanded", "true");
    expect(window.localStorage.getItem(SIDEBAR_SETTINGS_OPEN_STORAGE_KEY)).toBe("1");
    expect(screen.getByRole("group", { name: "Sandbox" })).toBeInTheDocument();
    expect(screen.getByRole("group", { name: "Default permission mode" })).toBeInTheDocument();
    expect(
      screen.getByRole("switch", { name: "Isolated Worktree (new sessions)" }),
    ).toBeInTheDocument();
    expect(
      screen.getByRole("switch", { name: "Trace Summaries (new sessions)" }),
    ).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Provider Keys/i })).toBeInTheDocument();
    expect(screen.getByText("Appearance")).toBeInTheDocument();

    // Remount remembers open state
    unmount();
    const { unmount: unmount2 } = render(<AppSidebar />);
    expect(screen.getByTestId("sidebar-settings-toggle")).toHaveAttribute("aria-expanded", "true");
    expect(screen.getByTestId("sidebar-settings-panel")).toBeInTheDocument();

    // Closing remembers closed state
    fireEvent.click(screen.getByTestId("sidebar-settings-toggle"));
    expect(window.localStorage.getItem(SIDEBAR_SETTINGS_OPEN_STORAGE_KEY)).toBe("0");
    unmount2();

    render(<AppSidebar />);
    expect(screen.getByTestId("sidebar-settings-toggle")).toHaveAttribute("aria-expanded", "false");
  });
});

describe("M50 PR 1B store: live thinking, saved thinking, and live command output lifecycle", () => {
  it("handles AssistantThinkingDelta, AssistantThinking, LiveThinkingReset, ToolOutputDelta, and ToolCallFinished without polluting events", async () => {
    const { HarnessStore } = await import("@/store/harness-store");
    const store = new HarnessStore();
    const sid = "sess-live-1b";
    // Seed a session in the store's state via private set helper for direct stream-handling verification.
    const internal = store as unknown as {
      set: (fn: (s: HarnessState) => HarnessState) => void;
      consume: (
        id: string,
        stream: AsyncGenerator<HarnessEvent>,
        ctrl: AbortController,
      ) => Promise<void>;
    };
    internal.set((s) => ({
      ...s,
      sessions: [makeSession(sid, "Live 1B")],
      events: { ...s.events, [sid]: [] },
      thinking: { ...(s.thinking ?? {}), [sid]: [] },
    }));

    const ctrl = new AbortController();
    async function* fakeStream(): AsyncGenerator<HarnessEvent> {
      yield {
        event_type: "TurnStarted",
        ts: "2026-12-31T10:00:00Z",
        prompt: "Test",
        agent_name: "build",
      };
      yield {
        event_type: "TurnStage",
        ts: "2026-12-31T10:00:01Z",
        stage: "thinking",
        since: "2026-12-31T10:00:01Z",
      };
      yield {
        event_type: "AssistantThinkingDelta",
        ts: "2026-12-31T10:00:01Z",
        text: "Step 1 ",
        request_index: 1,
      };
      yield {
        event_type: "AssistantThinkingDelta",
        ts: "2026-12-31T10:00:02Z",
        text: "reasoning.",
        request_index: 1,
      };
      expect(store.getState().liveTurnState?.[sid]?.thinking).toBe("Step 1 reasoning.");

      yield {
        event_type: "TurnStage",
        ts: "2026-12-31T10:00:04Z",
        stage: "preparing_next_step",
        since: "2026-12-31T10:00:04Z",
      };
      expect(store.getState().liveTurnState?.[sid]?.stage).toBe("preparing_next_step");

      yield {
        event_type: "AssistantThinking",
        ts: "2026-12-31T10:00:05Z",
        id: 10,
        turn_index: 1,
        after_seq: 1,
        request_index: 1,
        text: "Step 1 reasoning.",
        duration_ms: 3000,
      };
      // Live thinking cleared atomically and saved in store.thinking[sid], NOT in store.events[sid]
      expect(store.getState().liveTurnState?.[sid]?.thinking).toBe("");
      expect(store.getState().thinking?.[sid]).toHaveLength(1);
      expect(store.getState().events[sid]?.some((e) => e.event_type === "AssistantThinking")).toBe(
        false,
      );

      // Live command output streams and clears when ToolCallFinished arrives
      yield {
        event_type: "ToolCallStarted",
        ts: "2026-12-31T10:00:05Z",
        tool_name: "run_bash",
        tool_call_id: "c_bash_1",
        args: '{"command":"echo hi"}',
      };
      yield {
        event_type: "ToolOutputDelta",
        ts: "2026-12-31T10:00:06Z",
        tool_call_id: "c_bash_1",
        tool_name: "run_bash",
        stream: "stdout",
        text: "10%\r50%\r",
      };
      expect(store.getState().liveTurnState?.[sid]?.toolOutputs?.["c_bash_1"]).toBe("10%\r50%\r");

      yield {
        event_type: "ToolCallFinished",
        ts: "2026-12-31T10:00:07Z",
        tool_name: "run_bash",
        tool_call_id: "c_bash_1",
        output_preview: "exit_code: 0\n--- stdout ---\n10%\n50%",
        input_tokens: 10,
        output_tokens: 10,
        cache_read_tokens: 0,
        requests: 1,
      };
      expect(store.getState().liveTurnState?.[sid]?.toolOutputs?.["c_bash_1"]).toBeUndefined();

      // LiveThinkingReset clears half thinking on model switch
      yield {
        event_type: "AssistantThinkingDelta",
        ts: "2026-12-31T10:00:08Z",
        text: "Half thinking",
        request_index: 2,
      };
      expect(store.getState().liveTurnState?.[sid]?.thinking).toBe("Half thinking");
      yield {
        event_type: "LiveThinkingReset",
        ts: "2026-12-31T10:00:09Z",
        reason: "model_switch",
        request_index: 2,
      };
      expect(store.getState().liveTurnState?.[sid]?.thinking).toBe("");

      yield {
        event_type: "AssistantReply",
        ts: "2026-12-31T10:00:10Z",
        text: "Done.",
        input_tokens: 20,
        output_tokens: 15,
        cache_read_tokens: 0,
        requests: 2,
      };
    }

    await internal.consume(sid, fakeStream(), ctrl);
    expect(store.getState().liveTurnState?.[sid]).toBeUndefined();
    expect(store.getState().thinking?.[sid]).toHaveLength(1);
  });
});

// ---------------------------------------------------------------------------
// Check 2 fixes: long-chat thinking cutoff (200 turns) & F247 single-click thinking
// ---------------------------------------------------------------------------

describe("M50 PR 1B Check 2: long-chat thinking cutoff & F247", () => {
  it("leaves out thinking before the first kept event in a 200-turn chat so no turn shows another turn's thinking", () => {
    // 200 turns × 4 events each = 800 events; server keeps only the newest 500 (seq 301..800).
    const allEvents: (HarnessEvent & { seq: number })[] = [];
    const allThinking: SavedThinkingEntry[] = [];
    let seq = 0;

    for (let t = 1; t <= 200; t += 1) {
      const turnStartSeq = ++seq;
      allEvents.push({
        event_type: "TurnStarted",
        ts: "2026-12-31T10:00:00Z",
        prompt: `Prompt ${t}`,
        agent_name: "build",
        seq: turnStartSeq,
      });
      allThinking.push({
        id: t,
        turn_index: t,
        after_seq: turnStartSeq,
        request_index: 1,
        text: `Private thinking for turn ${t}`,
        duration_ms: 1000,
        ts: "2026-12-31T10:00:01Z",
      });
      allEvents.push({
        event_type: "ToolCallStarted",
        ts: "2026-12-31T10:00:01Z",
        tool_name: "read_file",
        tool_call_id: `c_${t}`,
        args: `{"path":"f${t}.py"}`,
        seq: ++seq,
      });
      allEvents.push({
        event_type: "ToolCallFinished",
        ts: "2026-12-31T10:00:02Z",
        tool_name: "read_file",
        tool_call_id: `c_${t}`,
        output_preview: "ok",
        input_tokens: 10,
        output_tokens: 5,
        cache_read_tokens: 0,
        requests: 1,
        seq: ++seq,
      });
      allEvents.push({
        event_type: "AssistantReply",
        ts: "2026-12-31T10:00:03Z",
        text: `Answer ${t}`,
        input_tokens: 20,
        output_tokens: 10,
        cache_read_tokens: 0,
        requests: 1,
        seq: ++seq,
      });
    }

    // 1. Exact 500-event tail (starts at seq 301, TurnStarted of turn 76)
    const kept500 = allEvents.slice(-500);
    expect(kept500[0]!.seq).toBe(301);
    const turns = buildChatTurns(kept500, { busy: false, thinking: allThinking });
    expect(turns).toHaveLength(125); // turns 76..200

    for (let i = 0; i < turns.length; i += 1) {
      const turnNumber = 76 + i;
      const turn = turns[i]!;
      const thinkingTexts = turn.stepRows
        .filter((r) => r.kind === "single" && r.item.kind === "thinking")
        .map((r) => (r.kind === "single" && r.item.kind === "thinking" ? r.item.text : ""));
      expect(thinkingTexts).toEqual([`Private thinking for turn ${turnNumber}`]);
    }

    // 2. Mid-turn 500-event cut (starts at seq 302, mid-way through turn 76)
    const keptMidTurn = allEvents.slice(301); // seq 302..800 (499 events)
    expect(keptMidTurn[0]!.seq).toBe(302);
    // All thinking with after_seq < 302 (turns 1..76's thinking at after_seq=301) is dropped;
    // turns 77..200 each keep strictly their own thinking.
    const turnsMid = buildChatTurns(keptMidTurn, { busy: false, thinking: allThinking });
    const fullTurnsMid = turnsMid.filter((t) => t.userItem !== undefined);
    expect(fullTurnsMid).toHaveLength(124); // turns 77..200
    for (let i = 0; i < fullTurnsMid.length; i += 1) {
      const turnNumber = 77 + i;
      const turn = fullTurnsMid[i]!;
      const thinkingTexts = turn.stepRows
        .filter((r) => r.kind === "single" && r.item.kind === "thinking")
        .map((r) => (r.kind === "single" && r.item.kind === "thinking" ? r.item.text : ""));
      expect(thinkingTexts).toEqual([`Private thinking for turn ${turnNumber}`]);
    }
    // And the leading partial turn 76 fragment has ZERO thinking from turns 1..75
    const leadingFragment = turnsMid[0]!;
    expect(leadingFragment.userItem).toBeUndefined();
    const fragmentThinking = leadingFragment.stepRows.filter(
      (r) => r.kind === "single" && r.item.kind === "thinking",
    );
    expect(fragmentThinking).toHaveLength(0);
  });

  it("F247: when thinking is the only step in a turn, the first click shows its text directly", () => {
    const events: HarnessEvent[] = [
      {
        seq: 1,
        event_type: "TurnStarted",
        ts: "2026-12-31T10:00:00Z",
        prompt: "Explain briefly",
        agent_name: "build",
      } as HarnessEvent,
      {
        seq: 2,
        event_type: "AssistantReply",
        ts: "2026-12-31T10:00:13Z",
        text: "Here is the short explanation.",
        input_tokens: 100,
        output_tokens: 40,
        cache_read_tokens: 0,
        requests: 1,
      } as HarnessEvent,
    ];
    const thinking: SavedThinkingEntry[] = [
      {
        id: 1,
        turn_index: 1,
        after_seq: 1,
        request_index: 1,
        text: "Checked the edge cases first before answering.",
        duration_ms: 12_000,
        ts: "2026-12-31T10:00:12Z",
      },
    ];

    const turns = buildChatTurns(events, { busy: false, thinking });
    expect(turns).toHaveLength(1);
    render(<TurnGroupView turn={turns[0]!} keepStepsOpen={false} />);

    // Initially folded
    const headerBtn = screen.getByRole("button", { name: /Thought for 12s/i });
    expect(screen.queryByText(/Checked the edge cases first/)).not.toBeInTheDocument();

    // First click reveals the thinking text directly — no nested second button!
    fireEvent.click(headerBtn);
    expect(screen.getByText(/Checked the edge cases first/)).toBeInTheDocument();
    expect(screen.getAllByRole("button", { name: /Thought for 12s/i })).toHaveLength(1);

    // Second click collapses it again
    fireEvent.click(headerBtn);
    expect(screen.queryByText(/Checked the edge cases first/)).not.toBeInTheDocument();
  });
});
