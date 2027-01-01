import { act, cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import type { ReactNode } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import type { SessionInfo } from "@/api/client";
import { TurnGroupView } from "@/components/chat/Timeline";
import { AppSidebar } from "@/components/shell/AppSidebar";
import { buildTimeline, type TimelineEntry } from "@/lib/harness/timeline";
import { buildChatTurns, formatTurnStepSummary } from "@/lib/harness/turns";
import { Route } from "@/routes/index";
import type { HarnessState } from "@/store/harness-store";
import { VscodePanelApp } from "@/vscode/VscodePanelApp";
import type { PanelSnapshot } from "@/vscode/protocol";

const zeroUsage = { input_tokens: 0, output_tokens: 0, cache_read_tokens: 0, requests: 0 };

const markdownRenderCounts = new Map<string, number>();

vi.mock("@/components/common/Markdown", async () => {
  const actual = await vi.importActual<typeof import("@/components/common/Markdown")>(
    "@/components/common/Markdown",
  );
  return {
    ...actual,
    Markdown: ({ children }: { children: string }) => {
      markdownRenderCounts.set(children, (markdownRenderCounts.get(children) ?? 0) + 1);
      return <actual.Markdown>{children}</actual.Markdown>;
    },
  };
});

vi.mock("@tanstack/react-router", async () => {
  const actual =
    await vi.importActual<typeof import("@tanstack/react-router")>("@tanstack/react-router");
  return {
    ...actual,
    Link: ({ children, to }: { children: ReactNode; to?: string }) => <a href={to}>{children}</a>,
    useLocation: () => ({ pathname: "/", search: { session: "sess-c2" } }),
    useNavigate: () => vi.fn(),
  };
});

let mockState: HarnessState;
const mockStore = {
  refresh: vi.fn().mockResolvedValue(undefined),
  createSession: vi.fn(),
  sendPrompt: vi.fn(),
  queuePrompt: vi.fn(),
  steerPrompt: vi.fn(),
  interruptPrompt: vi.fn(),
  removeQueued: vi.fn(),
  stop: vi.fn(),
  decide: vi.fn(),
  submitInput: vi.fn(),
  setAgent: vi.fn(),
  setModel: vi.fn(),
  setSandbox: vi.fn(),
  setUseWorktree: vi.fn(),
  setDefaultPermissionMode: vi.fn(),
  setAutoApprove: vi.fn(),
  setTraceSummaries: vi.fn(),
  setSessionPermissionMode: vi.fn(),
  compact: vi.fn(),
  revert: vi.fn(),
  clear: vi.fn(),
  clearTodos: vi.fn(),
  ensureSessionEventsLoaded: vi.fn(),
  consumeRestore: vi.fn(),
  resolveProjectMcpApproval: vi.fn(),
  resolveProjectLspApproval: vi.fn(),
};

vi.mock("@/store/harness-store", async () => {
  const actual =
    await vi.importActual<typeof import("@/store/harness-store")>("@/store/harness-store");
  return {
    ...actual,
    useHarnessStore: () => mockStore,
    useHarnessState: () => mockState,
  };
});

function makeSession(overrides: Partial<SessionInfo> = {}): SessionInfo {
  return {
    session_id: "sess-c2",
    title: "Check 2 chat",
    agent_name: "build",
    model_spec: "ollama:qwen3.5:9b",
    sandbox: "local",
    auto_approve: false,
    status: "idle",
    turns: 1,
    input_tokens: 120,
    output_tokens: 40,
    cache_read_tokens: 0,
    requests: 2,
    context_tokens: 4000,
    context_window: 32000,
    compactions: 0,
    ...overrides,
  };
}

function makeMemoryStorage(): Storage {
  const map = new Map<string, string>();
  return {
    get length() {
      return map.size;
    },
    clear: () => map.clear(),
    getItem: (key: string) => map.get(key) ?? null,
    key: (index: number) => Array.from(map.keys())[index] ?? null,
    removeItem: (key: string) => {
      map.delete(key);
    },
    setItem: (key: string, value: string) => {
      map.set(key, value);
    },
  };
}

beforeEach(() => {
  vi.clearAllMocks();
  markdownRenderCounts.clear();
  Element.prototype.scrollIntoView = vi.fn();
  Object.defineProperty(window, "localStorage", {
    value: makeMemoryStorage(),
    configurable: true,
    writable: true,
  });
  vi.spyOn(Route, "useSearch").mockReturnValue({ session: "sess-c2" });
});

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

describe("PR #149 check 2 fixes", () => {
  it("idle chat never shows 'Working' after Compact, ModelSwitched, PlanModeChanged, or ChecksNote (Web UI & VS Code)", () => {
    const baseFinishedTurn: TimelineEntry[] = [
      {
        event_type: "TurnStarted",
        ts: "2026-12-31T10:00:00Z",
        prompt: "Say hello",
        agent_name: "build",
      },
      {
        event_type: "AssistantReply",
        ts: "2026-12-31T10:00:01Z",
        text: "Hello!",
        model_spec: "ollama:qwen3.5:9b",
        duration_ms: 1000,
        input_tokens: 50,
        output_tokens: 10,
        cache_read_tokens: 0,
        requests: 1,
      },
    ];

    const postAnswerEvents: Array<{ name: string; ev: TimelineEntry; expectedText: RegExp }> = [
      {
        name: "Compact",
        ev: {
          event_type: "ContextCompacted",
          ts: "2026-12-31T10:00:05Z",
          before_messages: 10,
          after_messages: 4,
          tokens_before: 5000,
          tokens_after: 1200,
        },
        expectedText: /Context compacted/,
      },
      {
        name: "ModelSwitched",
        ev: {
          event_type: "ModelSwitched",
          ts: "2026-12-31T10:00:06Z",
          model_spec: "openai:gpt-5",
        },
        expectedText: /Model switched/,
      },
      {
        name: "PlanModeChanged",
        ev: {
          event_type: "PlanModeChanged",
          ts: "2026-12-31T10:00:07Z",
          active: true,
          source: "user",
          permission_mode: "supervised",
        },
        expectedText: /Plan mode ON/,
      },
      {
        name: "ChecksNote",
        ev: {
          event_type: "ChecksNote",
          ts: "2026-12-31T10:00:08Z",
          note: "Check warning: file changed without verify",
          severity: "warn",
        },
        expectedText: /file changed without verify/,
      },
    ];

    const ChatView = Route.options.component!;

    for (const { ev, expectedText } of postAnswerEvents) {
      const events = [...baseFinishedTurn, ev];
      // Pure helper check: no standalone event counts as inProgress
      const turns = buildChatTurns(events, { busy: false });
      expect(turns.some((t) => t.inProgress)).toBe(false);

      // Web UI check
      mockState = {
        sessions: [makeSession({ status: "idle" })],
        events: { "sess-c2": events },
        liveTurnState: {},
        sandbox: "local",
        useWorktree: false,
        permissionMode: "supervised",
        autoApprove: false,
        traceSummaries: false,
        defaultModel: "ollama:qwen3.5:9b",
        models: ["ollama:qwen3.5:9b"],
        allowApiAutoApprove: false,
        connectionError: null,
      };
      const webRender = render(<ChatView />);
      expect(screen.getByText(expectedText)).toBeInTheDocument();
      expect(screen.queryByText(/Working ·/i)).not.toBeInTheDocument();
      expect(screen.queryByTestId("turn-steps-group")).not.toBeInTheDocument();
      webRender.unmount();

      // VS Code panel check
      const snapshot: PanelSnapshot = {
        serverState: "ready",
        serverError: null,
        serverVersion: "0.14.0",
        attachMode: false,
        workspaceRoot: "/tmp/proj",
        sessions: [makeSession({ status: "idle" })],
        activeSessionId: "sess-c2",
        activeSession: makeSession({ status: "idle" }),
        readOnly: false,
        readOnlyReason: null,
        events,
        streaming: false,
        reconnecting: false,
        reconnectingHasActiveTask: false,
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
      };
      const vsRender = render(
        <VscodePanelApp
          vscodeApi={{ postMessage: vi.fn(), getState: () => undefined, setState: vi.fn() }}
          initialSnapshot={snapshot}
        />,
      );
      expect(screen.getByText(expectedText)).toBeInTheDocument();
      expect(screen.queryByText(/Working ·/i)).not.toBeInTheDocument();
      expect(screen.queryByTestId("turn-steps-group")).not.toBeInTheDocument();
      vsRender.unmount();
    }
  });

  it("marks run_bash with non-zero exit_code (1 and 127) as failed with 'exit N' and counts in folded line, while exit_code 0 stays ok", () => {
    const events: TimelineEntry[] = [
      {
        event_type: "TurnStarted",
        ts: "2026-12-31T10:00:00Z",
        prompt: "Run three commands",
        agent_name: "build",
      },
      // exit_code: 0 -> ok
      {
        event_type: "ToolCallStarted",
        ts: "2026-12-31T10:00:01Z",
        tool_name: "run_bash",
        tool_call_id: "b0",
        args: JSON.stringify({ command: "echo hi" }),
      },
      {
        event_type: "PermissionDecision",
        ts: "2026-12-31T10:00:01Z",
        tool_name: "run_bash",
        tool_call_id: "b0",
        outcome: "allowed_auto",
        source: "read_only_command",
        reason: "read-only",
        decided_by: "policy",
      },
      {
        event_type: "ToolCallFinished",
        ts: "2026-12-31T10:00:01.200Z",
        tool_name: "run_bash",
        tool_call_id: "b0",
        output_preview: "exit_code: 0\nstdout:\nhi",
        ...zeroUsage,
      },
      // exit_code: 1 -> failed, "exit 1"
      {
        event_type: "ToolCallStarted",
        ts: "2026-12-31T10:00:02Z",
        tool_name: "run_bash",
        tool_call_id: "b1",
        args: JSON.stringify({ command: "pytest -q" }),
      },
      {
        event_type: "PermissionDecision",
        ts: "2026-12-31T10:00:02Z",
        tool_name: "run_bash",
        tool_call_id: "b1",
        outcome: "approved_once",
        source: "mode",
        reason: "approved",
        decided_by: "user_web",
      },
      {
        event_type: "ToolCallFinished",
        ts: "2026-12-31T10:00:02.500Z",
        tool_name: "run_bash",
        tool_call_id: "b1",
        output_preview: "exit_code: 1\nstdout:\n1 failed",
        ...zeroUsage,
      },
      // exit_code: 127 -> failed, "exit 127"
      {
        event_type: "ToolCallStarted",
        ts: "2026-12-31T10:00:03Z",
        tool_name: "run_bash",
        tool_call_id: "b127",
        args: JSON.stringify({ command: "nonexistent_cmd" }),
      },
      {
        event_type: "PermissionDecision",
        ts: "2026-12-31T10:00:03Z",
        tool_name: "run_bash",
        tool_call_id: "b127",
        outcome: "approved_once",
        source: "mode",
        reason: "approved",
        decided_by: "user_web",
      },
      {
        event_type: "ToolCallFinished",
        ts: "2026-12-31T10:00:03.200Z",
        tool_name: "run_bash",
        tool_call_id: "b127",
        output_preview: "exit_code: 127\nstderr:\ncommand not found",
        ...zeroUsage,
      },
      {
        event_type: "AssistantReply",
        ts: "2026-12-31T10:00:04Z",
        text: "Two commands failed.",
        duration_ms: 4000,
        ...zeroUsage,
      },
    ];

    const turns = buildChatTurns(events, { busy: false });
    const turn = turns[0]!;
    expect(turn.failedCount).toBe(2);
    expect(turn.stepRows.map((r) => r.status)).toEqual(["ok", "error", "error"]);
    expect(formatTurnStepSummary(turn)).toContain("3 steps · 2 failed");

    render(<TurnGroupView turn={turn} keepStepsOpen={false} />);
    const foldBtn = screen.getByRole("button", { name: /3 steps · 2 failed/i });
    fireEvent.click(foldBtn);

    expect(screen.getAllByLabelText("Succeeded")).toHaveLength(1);
    expect(screen.getAllByLabelText("Failed")).toHaveLength(2);
    expect(screen.getByText("exit 1")).toBeInTheDocument();
    expect(screen.getByText("exit 127")).toBeInTheDocument();
  });

  it("does not re-render finished turns when live text pieces arrive for the active turn", () => {
    const events: TimelineEntry[] = [
      {
        event_type: "TurnStarted",
        ts: "2026-12-31T10:00:00Z",
        prompt: "First question",
        agent_name: "build",
      },
      {
        event_type: "AssistantReply",
        ts: "2026-12-31T10:00:01Z",
        text: "Finished turn 1 answer.",
        model_spec: "ollama:qwen3.5:9b",
        duration_ms: 1000,
        input_tokens: 50,
        output_tokens: 10,
        cache_read_tokens: 0,
        requests: 1,
      },
      {
        event_type: "TurnStarted",
        ts: "2026-12-31T10:01:00Z",
        prompt: "Second question",
        agent_name: "build",
      },
    ];

    const runningSession = makeSession({ status: "running", turns: 2, checkpoints: [0, 1] });
    mockState = {
      sessions: [runningSession],
      events: { "sess-c2": events },
      liveTurnState: {
        "sess-c2": { stage: "writing", stageSinceMs: Date.now(), text: "Live piece 1" },
      },
      sandbox: "local",
      useWorktree: false,
      permissionMode: "supervised",
      autoApprove: false,
      traceSummaries: false,
      defaultModel: "ollama:qwen3.5:9b",
      models: ["ollama:qwen3.5:9b"],
      allowApiAutoApprove: false,
      connectionError: null,
    };

    const ChatView = Route.options.component!;
    const { rerender } = render(<ChatView />);
    expect(markdownRenderCounts.get("Finished turn 1 answer.")).toBe(1);

    // Stream 5 live text deltas on Turn 2; Turn 1 MUST NOT re-render!
    for (let i = 2; i <= 6; i++) {
      mockState = {
        ...mockState,
        liveTurnState: {
          "sess-c2": {
            stage: "writing",
            stageSinceMs: mockState.liveTurnState!["sess-c2"]!.stageSinceMs,
            text: `Live piece ${i}`,
          },
        },
      };
      rerender(<ChatView />);
    }

    expect(screen.getByTestId("live-answer-card")).toHaveTextContent("Live piece 6");
    expect(markdownRenderCounts.get("Finished turn 1 answer.")).toBe(1);
  });

  it("F240: excludes 20s approval wait from step duration, formats 90s as '1m 30s', and aligns slim bar with status line stage time", async () => {
    // 1. Edit approved after 20s, executes in 100ms -> shows NO time (<= 2s)
    const approvalEvents: TimelineEntry[] = [
      {
        event_type: "TurnStarted",
        ts: "2026-12-31T10:00:00.000Z",
        prompt: "Edit file",
        agent_name: "build",
      },
      {
        event_type: "ToolCallStarted",
        ts: "2026-12-31T10:00:00.100Z",
        tool_name: "edit_file",
        tool_call_id: "e_wait",
        args: JSON.stringify({ path: "cart.py" }),
      },
      {
        event_type: "ApprovalRequired",
        ts: "2026-12-31T10:00:00.150Z",
        call_id: "e_wait",
        tool_name: "edit_file",
        args: { path: "cart.py" },
        reason: "Requires approval",
      },
      {
        event_type: "PermissionDecision",
        ts: "2026-12-31T10:00:20.150Z",
        tool_name: "edit_file",
        tool_call_id: "e_wait",
        outcome: "approved_once",
        source: "mode",
        reason: "approved",
        decided_by: "user_web",
      },
      {
        event_type: "ToolCallFinished",
        ts: "2026-12-31T10:00:20.250Z",
        tool_name: "edit_file",
        tool_call_id: "e_wait",
        output_preview: "Edited cart.py",
        ...zeroUsage,
      },
      {
        event_type: "AssistantReply",
        ts: "2026-12-31T10:01:30.000Z",
        text: "Done.",
        duration_ms: 90_000,
        input_tokens: 100,
        output_tokens: 20,
        cache_read_tokens: 0,
        requests: 2,
      },
    ];

    const turns = buildChatTurns(approvalEvents, { busy: false });
    const turn = turns[0]!;
    // Step execution time excludes the 20s wait (~150ms total <= 2000ms)
    expect(turn.stepRows[0]?.durationMs).toBeLessThan(500);
    // 90 seconds formats as "1m 30s" (not "2m")
    expect(formatTurnStepSummary(turn)).toBe("Worked for 1m 30s · 1 step");

    const { unmount } = render(<TurnGroupView turn={turn} keepStepsOpen={true} />);
    const stepBtn = screen.getByRole("button", { name: /Edited cart\.py/i });
    expect(stepBtn.textContent).not.toMatch(/20\.\ds/);
    expect(stepBtn.textContent).not.toMatch(/\d+\.\ds/);
    unmount();

    // 2. Slim bar and status line agree on stage time (turn started 60s ago, stage started 12s ago)
    vi.useFakeTimers();
    try {
      const now = new Date("2026-12-31T10:01:00.000Z");
      vi.setSystemTime(now);
      mockState = {
        sessions: [makeSession({ status: "running", turns: 1 })],
        events: {
          "sess-c2": [
            {
              event_type: "TurnStarted",
              ts: "2026-12-31T10:00:00.000Z",
              prompt: "Long task",
              agent_name: "build",
            },
          ],
        },
        liveTurnState: {
          "sess-c2": {
            stage: "thinking",
            stageSinceMs: now.getTime() - 12_000,
            text: "",
          },
        },
        sandbox: "local",
        useWorktree: false,
        permissionMode: "supervised",
        autoApprove: false,
        traceSummaries: false,
        defaultModel: "ollama:qwen3.5:9b",
        models: ["ollama:qwen3.5:9b"],
        allowApiAutoApprove: false,
        connectionError: null,
      };
      const ChatView = Route.options.component!;
      render(<ChatView />);

      const logEl = screen.getByRole("log", { name: "Turn timeline" });
      Object.defineProperty(logEl, "scrollHeight", { value: 2000, configurable: true });
      Object.defineProperty(logEl, "clientHeight", { value: 500, configurable: true });
      Object.defineProperty(logEl, "scrollTop", { value: 0, writable: true, configurable: true });
      act(() => {
        fireEvent.scroll(logEl);
      });

      const statusLine = screen.getByRole("status", { name: "Turn elapsed timer" });
      const slimBar = screen.getByRole("button", { name: "Jump to current step" });
      expect(statusLine).toHaveTextContent("Thinking…");
      expect(statusLine).toHaveTextContent("12.0s");
      expect(slimBar).toHaveTextContent("Thinking… · 12.0s");
    } finally {
      vi.useRealTimers();
    }
  });

  it("F241: turn with one tool and two requests shows '1 step' on folded line and '2 requests' in footer and top bar", () => {
    const events: TimelineEntry[] = [
      {
        event_type: "TurnStarted",
        ts: "2026-12-31T10:00:00Z",
        prompt: "Read file",
        agent_name: "build",
      },
      {
        event_type: "ToolCallStarted",
        ts: "2026-12-31T10:00:01Z",
        tool_name: "read_file",
        tool_call_id: "r1",
        args: JSON.stringify({ path: "cart.py" }),
      },
      {
        event_type: "ToolCallFinished",
        ts: "2026-12-31T10:00:01.200Z",
        tool_name: "read_file",
        tool_call_id: "r1",
        output_preview: "x = 1",
        input_tokens: 50,
        output_tokens: 10,
        cache_read_tokens: 0,
        requests: 1,
      },
      {
        event_type: "AssistantReply",
        ts: "2026-12-31T10:00:02Z",
        text: "cart.py sets x = 1.",
        model_spec: "ollama:qwen3.5:9b",
        duration_ms: 2000,
        input_tokens: 120,
        output_tokens: 40,
        cache_read_tokens: 0,
        requests: 2,
      },
    ];

    mockState = {
      sessions: [makeSession({ status: "idle", turns: 1, requests: 2 })],
      events: { "sess-c2": events },
      liveTurnState: {},
      sandbox: "local",
      useWorktree: false,
      permissionMode: "supervised",
      autoApprove: false,
      traceSummaries: false,
      defaultModel: "ollama:qwen3.5:9b",
      models: ["ollama:qwen3.5:9b"],
      allowApiAutoApprove: false,
      connectionError: null,
    };

    const ChatView = Route.options.component!;
    render(<ChatView />);

    expect(screen.getByRole("button", { name: /1 step/i })).toBeInTheDocument();
    // Both answer footer and Composer usage popover say "2 requests"
    fireEvent.click(screen.getByRole("button", { name: "Context and usage" }));
    expect(screen.getAllByText("2 requests")).toHaveLength(2);
    expect(screen.queryByText("2 steps")).not.toBeInTheDocument();
  });

  it("F242: allowed read with 'Permission denied' output is NOT refused or failed; old chat without decisions still shows refused", () => {
    const allowedReadEvents: TimelineEntry[] = [
      {
        event_type: "TurnStarted",
        ts: "2026-12-31T10:00:00Z",
        prompt: "Read error log",
        agent_name: "build",
      },
      {
        event_type: "ToolCallStarted",
        ts: "2026-12-31T10:00:01Z",
        tool_name: "read_file",
        tool_call_id: "read_log",
        args: JSON.stringify({ path: "notes.txt" }),
      },
      {
        event_type: "PermissionDecision",
        ts: "2026-12-31T10:00:01Z",
        tool_name: "read_file",
        tool_call_id: "read_log",
        outcome: "allowed_auto",
        source: "read",
        reason: "read-only tool",
        decided_by: "policy",
      },
      {
        event_type: "ToolCallFinished",
        ts: "2026-12-31T10:00:01.100Z",
        tool_name: "read_file",
        tool_call_id: "read_log",
        output_preview: "Permission denied: sample text inside notes.txt",
        ...zeroUsage,
      },
    ];
    const allowedItems = buildTimeline(allowedReadEvents);
    const readTool = allowedItems.find((i) => i.kind === "tool");
    expect(readTool?.status).toBe("ok");

    // Old chat without PermissionDecision still falls back to output text -> refused
    const legacyEvents: TimelineEntry[] = [
      {
        event_type: "TurnStarted",
        ts: "2026-12-31T10:00:00Z",
        prompt: "Old edit",
        agent_name: "build",
      },
      {
        event_type: "ToolCallStarted",
        ts: "2026-12-31T10:00:01Z",
        tool_name: "edit_file",
        args: JSON.stringify({ path: "old.py" }),
      },
      {
        event_type: "ToolCallFinished",
        ts: "2026-12-31T10:00:01.100Z",
        tool_name: "edit_file",
        output_preview: "Permission denied: user rejected edit_file",
        ...zeroUsage,
      },
    ];
    const legacyItems = buildTimeline(legacyEvents);
    const legacyTool = legacyItems.find((i) => i.kind === "tool");
    expect(legacyTool?.status).toBe("refused");
  });

  it("F243: sidebar shows full qwen3.5:9b on its own line, drops wrapping subtitle, and keeps New Session + >=2 chats visible across 600–900px heights and 800/1400px widths", () => {
    mockState = {
      sessions: [
        makeSession({
          session_id: "sess-c2",
          title: "First chat",
          model_spec: "ollama:qwen3.5:9b",
        }),
        makeSession({
          session_id: "sess-c3",
          title: "Second chat",
          model_spec: "ollama:qwen3.5:9b",
        }),
        makeSession({
          session_id: "sess-c4",
          title: "Third chat",
          model_spec: "ollama:qwen3.5:9b",
        }),
      ],
      terminalSessions: [],
      events: {},
      sandbox: "local",
      useWorktree: false,
      permissionMode: "supervised",
      autoApprove: false,
      traceSummaries: false,
      defaultModel: "ollama:qwen3.5:9b",
      models: ["ollama:qwen3.5:9b"],
      allowApiAutoApprove: false,
      connectionError: null,
    };

    const viewports: Array<[number, number]> = [
      [1400, 900],
      [1400, 800],
      [1200, 700],
      [800, 600],
    ];

    for (const [width, height] of viewports) {
      Object.defineProperty(window, "innerWidth", { value: width, configurable: true });
      Object.defineProperty(window, "innerHeight", { value: height, configurable: true });
      const { unmount } = render(<AppSidebar />);
      if (width < 900) {
        fireEvent.click(screen.getByRole("button", { name: "Expand sidebar" }));
      }
      expect(screen.queryByText("Coding workspace")).not.toBeInTheDocument();

      // Whole sidebar body scrolls so low windows (600/700px) never crush New Session or chats,
      // while the sessions section reserves >= 236px (New Session + at least 2 chats).
      const scrollBody = screen.getByTestId("sidebar-scroll-body");
      expect(scrollBody.className).toContain("overflow-y-auto");

      const sessionsSection = screen.getByTestId("sidebar-sessions-section");
      expect(sessionsSection.className).toContain("min-h-[236px]");
      expect(sessionsSection.className).toContain("overflow-hidden");

      expect(
        within(sessionsSection).getByRole("button", { name: /New Session/i }),
      ).toBeInTheDocument();
      const list = within(sessionsSection).getByLabelText("Sessions grouped by project");
      expect(list.className).toContain("min-h-0");
      expect(list.className).toContain("overflow-y-auto");
      expect(within(list).getByText("First chat")).toBeInTheDocument();
      expect(within(list).getByText("Second chat")).toBeInTheDocument();

      const statusBox = screen.getByLabelText("Session status");
      const modelEl = within(statusBox).getByText("qwen3.5:9b");
      // Model name sits on its own dedicated block line (not sharing a flex row with sandbox/mode)
      expect(modelEl.tagName).toBe("DIV");
      expect(modelEl.textContent).toBe("qwen3.5:9b");
      expect(within(statusBox).getByText(/local · ask first/)).toBeInTheDocument();
      expect(screen.getByTestId("sidebar-bottom-panel").className).toContain("shrink-0");
      unmount();
    }
  });
});
