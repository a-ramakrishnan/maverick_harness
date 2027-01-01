import fs from "node:fs";
import path from "node:path";

import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import * as api from "@/api/client";
import type { HarnessEvent, SessionDiff, SessionInfo } from "@/api/client";
import { LiveAnswerCard, RunningTurnTimer, TurnGroupView } from "@/components/chat/Timeline";
import { shortModel } from "@/lib/harness/models";
import { buildTimeline, type TimelineEntry } from "@/lib/harness/timeline";
import {
  buildChatTurns,
  formatTurnStepSummary,
  KEEP_STEPS_OPEN_STORAGE_KEY,
} from "@/lib/harness/turns";
import { Route } from "@/routes/index";
import { HarnessStore, type HarnessState } from "@/store/harness-store";
import { VscodePanelApp } from "@/vscode/VscodePanelApp";
import type { PanelSnapshot } from "@/vscode/protocol";

const zeroUsage = { input_tokens: 0, output_tokens: 0, cache_read_tokens: 0, requests: 0 };

let mockState: HarnessState;
const mockRevert = vi.fn();
const mockSendPrompt = vi.fn();
const mockStop = vi.fn();
const mockDecide = vi.fn();
const mockSubmitInput = vi.fn();

vi.mock("@/store/harness-store", async () => {
  const actual =
    await vi.importActual<typeof import("@/store/harness-store")>("@/store/harness-store");
  return {
    ...actual,
    useHarnessStore: () => ({
      sendPrompt: mockSendPrompt,
      queuePrompt: vi.fn(),
      steerPrompt: vi.fn(),
      interruptPrompt: vi.fn(),
      removeQueued: vi.fn(),
      stop: mockStop,
      decide: mockDecide,
      submitInput: mockSubmitInput,
      setAgent: vi.fn(),
      setModel: vi.fn(),
      setSessionPermissionMode: vi.fn(),
      compact: vi.fn(),
      revert: mockRevert,
      clear: vi.fn(),
      clearTodos: vi.fn(),
      ensureSessionEventsLoaded: vi.fn(),
      consumeRestore: vi.fn(),
      resolveProjectMcpApproval: vi.fn(),
      resolveProjectLspApproval: vi.fn(),
    }),
    useHarnessState: () => mockState,
  };
});

function makeSession(overrides: Partial<SessionInfo> = {}): SessionInfo {
  return {
    session_id: "sess-m50",
    title: "Calm chat",
    agent_name: "build",
    model_spec: "ollama:qwen3.5:9b",
    sandbox: "local",
    auto_approve: false,
    status: "idle",
    turns: 1,
    input_tokens: 100,
    output_tokens: 40,
    cache_read_tokens: 0,
    requests: 1,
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
  Element.prototype.scrollIntoView = vi.fn();
  Object.defineProperty(window, "localStorage", {
    value: makeMemoryStorage(),
    configurable: true,
    writable: true,
  });
  vi.spyOn(Route, "useSearch").mockReturnValue({ session: "sess-m50" });
});

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

describe("M50 PR 1A Phase 3: F235 refused status, F236 id matching, and grouped steps", () => {
  it("F236: matches two same-name tool calls finishing in reverse order by tool_call_id", () => {
    const events: TimelineEntry[] = [
      {
        event_type: "TurnStarted",
        ts: "2026-12-30T10:00:00Z",
        prompt: "Read two files",
        agent_name: "build",
      },
      {
        event_type: "ToolCallStarted",
        ts: "2026-12-30T10:00:01Z",
        tool_name: "read_file",
        tool_call_id: "call_a",
        args: JSON.stringify({ path: "src/alpha.py" }),
      },
      {
        event_type: "ToolCallStarted",
        ts: "2026-12-30T10:00:01.100Z",
        tool_name: "read_file",
        tool_call_id: "call_b",
        args: JSON.stringify({ path: "src/beta.py" }),
      },
      // beta finishes BEFORE alpha!
      {
        event_type: "ToolCallFinished",
        ts: "2026-12-30T10:00:02Z",
        tool_name: "read_file",
        tool_call_id: "call_b",
        output_preview: "BETA_CONTENT",
        ...zeroUsage,
      },
      {
        event_type: "ToolCallFinished",
        ts: "2026-12-30T10:00:03Z",
        tool_name: "read_file",
        tool_call_id: "call_a",
        output_preview: "ALPHA_CONTENT",
        ...zeroUsage,
      },
    ];

    const items = buildTimeline(events);
    const tools = items.filter((i) => i.kind === "tool");
    expect(tools).toHaveLength(2);
    expect(tools[0]).toMatchObject({
      tool_call_id: "call_a",
      status: "ok",
      output: "ALPHA_CONTENT",
    });
    expect(tools[1]).toMatchObject({
      tool_call_id: "call_b",
      status: "ok",
      output: "BETA_CONTENT",
    });
  });

  it("F235: shows rejected, denied_rule, denied_unattended, and old-chat Permission denied steps as refused (including in folded summary)", () => {
    const events: TimelineEntry[] = [
      {
        event_type: "TurnStarted",
        ts: "2026-12-30T10:00:00Z",
        prompt: "Edit four files",
        agent_name: "build",
      },
      // 1. Rejected by user
      {
        event_type: "ToolCallStarted",
        ts: "2026-12-30T10:00:01Z",
        tool_name: "edit_file",
        tool_call_id: "c_rej",
        args: JSON.stringify({ path: "a.py" }),
      },
      {
        event_type: "PermissionDecision",
        ts: "2026-12-30T10:00:02Z",
        tool_name: "edit_file",
        tool_call_id: "c_rej",
        outcome: "rejected",
        source: "mode",
        reason: "User denied edit",
        decided_by: "user_web",
      },
      {
        event_type: "ToolCallFinished",
        ts: "2026-12-30T10:00:02Z",
        tool_name: "edit_file",
        tool_call_id: "c_rej",
        output_preview: "Permission denied: user rejected edit_file.",
        ...zeroUsage,
      },
      // 2. Denied by rule
      {
        event_type: "ToolCallStarted",
        ts: "2026-12-30T10:00:03Z",
        tool_name: "write_file",
        tool_call_id: "c_rule",
        args: JSON.stringify({ path: ".env" }),
      },
      {
        event_type: "PermissionDecision",
        ts: "2026-12-30T10:00:03Z",
        tool_name: "write_file",
        tool_call_id: "c_rule",
        outcome: "denied_rule",
        source: "hard_deny",
        reason: "Protected secret file",
        decided_by: "policy",
      },
      {
        event_type: "ToolCallFinished",
        ts: "2026-12-30T10:00:03Z",
        tool_name: "write_file",
        tool_call_id: "c_rule",
        output_preview: "Permission denied: blocked by hard deny rule.",
        ...zeroUsage,
      },
      // 3. Denied unattended
      {
        event_type: "ToolCallStarted",
        ts: "2026-12-30T10:00:04Z",
        tool_name: "run_bash",
        tool_call_id: "c_unatt",
        args: JSON.stringify({ command: "rm -rf build" }),
      },
      {
        event_type: "PermissionDecision",
        ts: "2026-12-30T10:00:04Z",
        tool_name: "run_bash",
        tool_call_id: "c_unatt",
        outcome: "denied_unattended",
        source: "mode",
        reason: "No interactive approver available",
        decided_by: "unattended",
      },
      {
        event_type: "ToolCallFinished",
        ts: "2026-12-30T10:00:04Z",
        tool_name: "run_bash",
        tool_call_id: "c_unatt",
        output_preview: "Permission denied: unattended mode.",
        ...zeroUsage,
      },
      // 4. Legacy chat without tool_call_id or PermissionDecision
      {
        event_type: "ToolCallStarted",
        ts: "2026-12-30T10:00:05Z",
        tool_name: "edit_file",
        args: JSON.stringify({ path: "legacy.py" }),
      },
      {
        event_type: "ToolCallFinished",
        ts: "2026-12-30T10:00:05Z",
        tool_name: "edit_file",
        output_preview: "Permission denied: could not edit legacy.py",
        ...zeroUsage,
      },
      {
        event_type: "AssistantReply",
        ts: "2026-12-30T10:00:06Z",
        text: "Done.",
        duration_ms: 6000,
        ...zeroUsage,
      },
    ];

    const turns = buildChatTurns(events);
    expect(turns).toHaveLength(1);
    const turn = turns[0]!;
    expect(turn.refusedCount).toBe(4);
    expect(formatTurnStepSummary(turn)).toContain("4 refused");
    for (const row of turn.stepRows) {
      expect(row.status).toBe("refused");
    }

    render(<TurnGroupView turn={turn} keepStepsOpen={false} />);
    // Folded button names the refusals explicitly and is a real keyboard-focusable button
    const foldBtn = screen.getByRole("button", { name: /4 steps · 4 refused/i });
    expect(foldBtn).toHaveAttribute("aria-expanded", "false");

    // Expand steps -> every step shows Refused icon & tag, never Succeeded
    fireEvent.click(foldBtn);
    expect(screen.getAllByLabelText("Refused")).toHaveLength(4);
    expect(screen.queryByLabelText("Succeeded")).not.toBeInTheDocument();

    // Clicking the first step reveals who decided and why
    fireEvent.click(screen.getByRole("button", { name: /Edit a\.py/i }));
    expect(screen.getByText(/you \(Web UI\)/)).toBeInTheDocument();
    expect(screen.getByText(/User denied edit/)).toBeInTheDocument();
  });

  it("collapses consecutive reads to 'Read N files', shows duration only > 2s, folds clean turns, keeps failed/stopped open, and persists 'Keep steps open'", () => {
    const cleanTurnEvents: TimelineEntry[] = [
      {
        event_type: "TurnStarted",
        ts: "2026-12-30T10:00:00Z",
        prompt: "Inspect and test",
        agent_name: "build",
      },
      // Three consecutive fast reads (< 2s each) -> collapsed into "Read 3 files"
      {
        event_type: "ToolCallStarted",
        ts: "2026-12-30T10:00:00.000Z",
        tool_name: "read_file",
        tool_call_id: "r1",
        args: JSON.stringify({ path: "src/a.py" }),
      },
      {
        event_type: "ToolCallFinished",
        ts: "2026-12-30T10:00:00.300Z",
        tool_name: "read_file",
        tool_call_id: "r1",
        output_preview: "a",
        ...zeroUsage,
      },
      {
        event_type: "ToolCallStarted",
        ts: "2026-12-30T10:00:00.400Z",
        tool_name: "read_file",
        tool_call_id: "r2",
        args: JSON.stringify({ path: "src/b.py" }),
      },
      {
        event_type: "ToolCallFinished",
        ts: "2026-12-30T10:00:00.700Z",
        tool_name: "read_file",
        tool_call_id: "r2",
        output_preview: "b",
        ...zeroUsage,
      },
      {
        event_type: "ToolCallStarted",
        ts: "2026-12-30T10:00:00.800Z",
        tool_name: "read_file",
        tool_call_id: "r3",
        args: JSON.stringify({ path: "src/c.py" }),
      },
      {
        event_type: "ToolCallFinished",
        ts: "2026-12-30T10:00:01.000Z",
        tool_name: "read_file",
        tool_call_id: "r3",
        output_preview: "c",
        ...zeroUsage,
      },
      // Slow bash step (3.5s > 2s) -> duration shown
      {
        event_type: "ToolCallStarted",
        ts: "2026-12-30T10:00:01.000Z",
        tool_name: "run_bash",
        tool_call_id: "b1",
        args: JSON.stringify({ command: "pytest -q" }),
      },
      {
        event_type: "ToolCallFinished",
        ts: "2026-12-30T10:00:04.500Z",
        tool_name: "run_bash",
        tool_call_id: "b1",
        output_preview: "1 passed",
        ...zeroUsage,
      },
      {
        event_type: "AssistantReply",
        ts: "2026-12-30T10:00:05.000Z",
        text: "All tests pass.",
        model_spec: "ollama:qwen3.5:9b",
        duration_ms: 5000,
        input_tokens: 100,
        output_tokens: 20,
        cache_read_tokens: 0,
        requests: 2,
      },
      // Second turn: failed -> stays OPEN by default
      {
        event_type: "TurnStarted",
        ts: "2026-12-30T10:01:00Z",
        prompt: "Run failing build",
        agent_name: "build",
      },
      {
        event_type: "ToolCallStarted",
        ts: "2026-12-30T10:01:01Z",
        tool_name: "edit_file",
        tool_call_id: "e1",
        args: JSON.stringify({ path: "src/cart.py" }),
      },
      {
        event_type: "ToolCallFinished",
        ts: "2026-12-30T10:01:01.200Z",
        tool_name: "edit_file",
        tool_call_id: "e1",
        output_preview: "ok",
        ...zeroUsage,
      },
      {
        event_type: "RunError",
        ts: "2026-12-30T10:01:02Z",
        message: "provider error",
        ...zeroUsage,
      },
      // Third turn: stopped -> stays OPEN by default
      {
        event_type: "TurnStarted",
        ts: "2026-12-30T10:02:00Z",
        prompt: "Long task",
        agent_name: "build",
      },
      {
        event_type: "ToolCallStarted",
        ts: "2026-12-30T10:02:01Z",
        tool_name: "run_bash",
        tool_call_id: "b2",
        args: JSON.stringify({ command: "sleep 60" }),
      },
      {
        event_type: "TurnStopped",
        ts: "2026-12-30T10:02:03Z",
        reason: "cancelled",
      },
    ];

    mockState = {
      sessions: [makeSession({ turns: 1, checkpoints: [0, 1] })],
      events: { "sess-m50": cleanTurnEvents },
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
    const { unmount } = render(<ChatView />);

    // Old filter row is gone; "Keep steps open" switch is present
    expect(screen.queryByText("Decisions only")).not.toBeInTheDocument();
    expect(screen.queryByText("Hide decisions")).not.toBeInTheDocument();
    const keepOpenSwitch = screen.getByRole("switch", { name: "Keep steps open" });
    expect(keepOpenSwitch).toHaveAttribute("aria-checked", "false");

    const groups = screen.getAllByTestId("turn-steps-group");
    expect(groups).toHaveLength(3);
    // Turn 1 (clean reply): folded by default
    expect(within(groups[0]!).getByRole("button", { name: /4 steps/i })).toHaveAttribute(
      "aria-expanded",
      "false",
    );
    // Turn 2 (failed): open by default
    expect(within(groups[1]!).getByText("Edited cart.py")).toBeInTheDocument();
    // Turn 3 (stopped): open by default
    expect(within(groups[2]!).getByText("Run sleep 60")).toBeInTheDocument();

    // Revert button on Turn 1 still targets turn 1
    fireEvent.click(screen.getByRole("button", { name: "Revert to turn 1" }));
    expect(mockRevert).toHaveBeenCalledWith("sess-m50", 1);

    // Toggle "Keep steps open" -> Turn 1 opens, shows "Read 3 files", and 3.5s on pytest only (not 0.3s)
    fireEvent.click(keepOpenSwitch);
    expect(keepOpenSwitch).toHaveAttribute("aria-checked", "true");
    expect(window.localStorage.getItem(KEEP_STEPS_OPEN_STORAGE_KEY)).toBe("1");
    expect(within(groups[0]!).getByText("Read 3 files")).toBeInTheDocument();
    expect(within(groups[0]!).getByText("Ran pytest -q")).toBeInTheDocument();
    expect(within(groups[0]!).getByText("3.5s")).toBeInTheDocument();
    expect(within(groups[0]!).queryByText("0.3s")).not.toBeInTheDocument();

    // Remounting ChatView remembers "Keep steps open" across chats/restarts!
    unmount();
    render(<ChatView />);
    expect(screen.getByRole("switch", { name: "Keep steps open" })).toHaveAttribute(
      "aria-checked",
      "true",
    );
    expect(screen.getByText("Read 3 files")).toBeInTheDocument();
  });

  it("handles a 200-step chat cleanly without mounting folded step details", () => {
    const events: TimelineEntry[] = [
      {
        event_type: "TurnStarted",
        ts: "2026-12-30T10:00:00Z",
        prompt: "Big refactor",
        agent_name: "build",
      },
    ];
    for (let i = 0; i < 200; i++) {
      events.push(
        {
          event_type: "ToolCallStarted",
          ts: "2026-12-30T10:00:01Z",
          tool_name: "edit_file",
          tool_call_id: `call_${i}`,
          args: JSON.stringify({ path: `src/file_${i}.py` }),
        },
        {
          event_type: "ToolCallFinished",
          ts: "2026-12-30T10:00:01.100Z",
          tool_name: "edit_file",
          tool_call_id: `call_${i}`,
          output_preview: `edited_${i}`,
          ...zeroUsage,
        },
      );
    }
    events.push({
      event_type: "AssistantReply",
      ts: "2026-12-30T10:02:00Z",
      text: "Refactored 200 files.",
      duration_ms: 120_000,
      ...zeroUsage,
    });

    const turns = buildChatTurns(events);
    expect(turns[0]?.stepCount).toBe(200);
    render(<TurnGroupView turn={turns[0]!} keepStepsOpen={false} />);

    // Folded by default: only the single summary button is mounted, not 200 step cards
    expect(screen.getByRole("button", { name: /Worked for 2m · 200 steps/i })).toHaveAttribute(
      "aria-expanded",
      "false",
    );
    expect(screen.queryByText("Edited file_0.py")).not.toBeInTheDocument();
  });
});

describe("M50 PR 1A Phase 4: live text, stages, slim bar, changes bar, and diff reload guard", () => {
  it("streams live text & stages in HarnessStore without saving them, replaces cleanly on AssistantReply, and LiveAnswerCard has no aria-live", async () => {
    vi.spyOn(api, "streamTurn").mockImplementation(async function* () {
      yield {
        event_type: "TurnStarted",
        ts: "2026-12-30T10:00:00Z",
        prompt: "explain",
        agent_name: "build",
      };
      yield {
        event_type: "TurnStage",
        ts: "2026-12-30T10:00:00.100Z",
        stage: "reading",
      };
      yield {
        event_type: "TurnStage",
        ts: "2026-12-30T10:00:00.200Z",
        stage: "writing",
      };
      yield {
        event_type: "AssistantTextDelta",
        ts: "2026-12-30T10:00:00.300Z",
        text: "Hello ",
      };
      yield {
        event_type: "AssistantTextDelta",
        ts: "2026-12-30T10:00:00.400Z",
        text: "world!",
      };
      await new Promise((r) => setTimeout(r, 10));
      yield {
        event_type: "AssistantReply",
        ts: "2026-12-30T10:00:01Z",
        text: "Hello world!",
        ...zeroUsage,
      };
    });

    const store = new HarnessStore({ syncPollIntervalMs: 0 });
    // Seed a session in store directly
    (store as unknown as { state: HarnessState }).state.sessions = [makeSession()];
    (store as unknown as { state: HarnessState }).state.events = { "sess-m50": [] };

    const snapshots: string[] = [];
    const unsub = store.subscribe(() => {
      const live = store.getState().liveTurnState?.["sess-m50"];
      if (live?.text) snapshots.push(live.text);
    });

    store.sendPrompt("sess-m50", "explain");
    await waitFor(() =>
      expect(
        store.getState().events["sess-m50"]?.some((e) => e.event_type === "AssistantReply"),
      ).toBe(true),
    );
    unsub();

    // Live pieces streamed in order
    expect(snapshots).toContain("Hello ");
    expect(snapshots).toContain("Hello world!");
    // Ephemeral state cleared on AssistantReply; ZERO live events in saved events array
    expect(store.getState().liveTurnState?.["sess-m50"]).toBeUndefined();
    const savedTypes = (store.getState().events["sess-m50"] ?? []).map((e) => e.event_type);
    expect(savedTypes).toEqual(["TurnStarted", "AssistantReply"]);
    store.dispose();

    // Accessibility: LiveAnswerCard must NOT have aria-live
    render(<LiveAnswerCard text="Streaming chunk..." />);
    const liveCard = screen.getByTestId("live-answer-card");
    expect(liveCard).not.toHaveAttribute("aria-live");
    expect(liveCard.querySelector("[aria-live]")).toBeNull();
  });

  it("renders honest stage labels in RunningTurnTimer without any percentage", () => {
    const { rerender } = render(
      <RunningTurnTimer
        status="running"
        startedAtMs={Date.now() - 5000}
        inputTokens={0}
        outputTokens={0}
        liveStage="reading"
      />,
    );
    expect(screen.getByRole("status", { name: "Turn elapsed timer" })).toHaveTextContent(
      "Reading the chat",
    );
    expect(screen.getByRole("status", { name: "Turn elapsed timer" }).textContent).not.toMatch(/%/);

    rerender(
      <RunningTurnTimer
        status="running"
        startedAtMs={Date.now() - 10_000}
        inputTokens={0}
        outputTokens={0}
        liveStage="running_step"
        liveToolName="verify"
        stageSinceMs={Date.now() - 2000}
      />,
    );
    expect(screen.getByRole("status", { name: "Turn elapsed timer" })).toHaveTextContent(
      "Running verify",
    );

    rerender(
      <RunningTurnTimer
        status="awaiting_approval"
        startedAtMs={Date.now() - 12_000}
        inputTokens={0}
        outputTokens={0}
      />,
    );
    expect(screen.getByRole("status", { name: "Turn elapsed timer" })).toHaveTextContent(
      "Waiting for you",
    );
  });

  it("shows changes bar after first edit, opens Changes on 'This turn', shows slim bar when scrolled away, and does NOT reload diffs per live text piece", async () => {
    Object.defineProperty(window, "innerWidth", { value: 1280, configurable: true });
    const diffPayload: SessionDiff = {
      scope: "turn",
      is_git_repo: true,
      base_ref: "refs/mel/turn-starts/sess-m50/1",
      truncated: false,
      raw_diff: "",
      files: [
        {
          path: "src/cart.py",
          old_path: "src/cart.py",
          status: "modified",
          binary: false,
          additions: 14,
          deletions: 3,
          hunks: [],
        },
        {
          path: "tests/test_cart.py",
          old_path: "tests/test_cart.py",
          status: "added",
          binary: false,
          additions: 0,
          deletions: 0,
          hunks: [],
        },
      ],
    };
    const diffSpy = vi.spyOn(api, "getSessionDiff").mockResolvedValue(diffPayload);

    const runningEvents: TimelineEntry[] = [
      {
        event_type: "TurnStarted",
        ts: "2026-12-30T10:00:00Z",
        prompt: "Update cart",
        agent_name: "build",
      },
      {
        event_type: "ToolCallStarted",
        ts: "2026-12-30T10:00:01Z",
        tool_name: "edit_file",
        tool_call_id: "e1",
        args: JSON.stringify({ path: "src/cart.py" }),
      },
      {
        event_type: "ToolCallFinished",
        ts: "2026-12-30T10:00:02Z",
        tool_name: "edit_file",
        tool_call_id: "e1",
        output_preview: "ok",
        ...zeroUsage,
      },
    ];

    mockState = {
      sessions: [makeSession({ status: "running", turns: 1 })],
      events: { "sess-m50": runningEvents },
      liveTurnState: {
        "sess-m50": {
          stage: "writing",
          stageSinceMs: Date.now() - 1000,
          text: "First piece ",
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
    const { rerender } = render(<ChatView />);

    // Changes bar appears after first edit
    const changesBar = await screen.findByRole("button", { name: "Open changes for this turn" });
    expect(changesBar).toHaveTextContent("2 files changed +14 −3");

    const callsAfterEdit = diffSpy.mock.calls.length;
    expect(callsAfterEdit).toBe(1);

    // Stream 10 live text updates -> getSessionDiff MUST NOT be called again!
    for (let i = 0; i < 10; i++) {
      mockState = {
        ...mockState,
        liveTurnState: {
          "sess-m50": {
            stage: "writing",
            stageSinceMs: Date.now() - 1000,
            text: `First piece ${"more ".repeat(i + 1)}`,
          },
        },
      };
      rerender(<ChatView />);
    }
    expect(diffSpy.mock.calls.length).toBe(callsAfterEdit);

    // Simulate scrolling up away from the bottom -> slim bar appears; click scrolls back
    const logEl = screen.getByRole("log", { name: "Turn timeline" });
    Object.defineProperty(logEl, "scrollHeight", { value: 2000, configurable: true });
    Object.defineProperty(logEl, "clientHeight", { value: 500, configurable: true });
    Object.defineProperty(logEl, "scrollTop", { value: 100, writable: true, configurable: true });
    fireEvent.scroll(logEl);

    const slimBar = await screen.findByRole("button", { name: "Jump to current step" });
    expect(slimBar).toHaveTextContent(/Writing/);
    expect(slimBar).toHaveTextContent(/2 files \+14 −3/);

    fireEvent.click(slimBar);
    expect(logEl.scrollTop).toBe(2000);
    expect(screen.queryByRole("button", { name: "Jump to current step" })).not.toBeInTheDocument();

    // Clicking the changes bar opens Inspector on Changes tab with "This turn" scope pressed
    fireEvent.click(changesBar);
    await waitFor(() =>
      expect(screen.getByRole("button", { name: "This turn" })).toHaveAttribute(
        "aria-pressed",
        "true",
      ),
    );
  });
});

describe("M50 PR 1A Phase 5: full model names, readable text >= 12px, darker light-mode orange", () => {
  it("shows full model names including Ollama tags like qwen3.5:9b", () => {
    expect(shortModel("ollama:qwen3.5:9b")).toBe("qwen3.5:9b");
    expect(shortModel("ollama:llama3.2:latest")).toBe("llama3.2:latest");
    expect(shortModel("openai:gpt-6.1-terra")).toBe("gpt-6.1-terra");
    expect(shortModel("anthropic:claude-sonnet-4-6")).toBe("claude-sonnet-4-6");
    expect(shortModel("openrouter:anthropic/claude-sonnet-4-6")).toBe("claude-sonnet-4-6");
    expect(shortModel("qwen3.5:9b")).toBe("qwen3.5:9b");
  });

  it("has zero sub-12px font size classes across UI source files and uses darker light-mode --warning", () => {
    const srcRoot = path.resolve(__dirname, "..");
    const sub12Pattern = /\btext-\[(?:[0-9]|1[01])(?:\.\d+)?px\]/;
    const offenders: string[] = [];

    const walk = (dir: string) => {
      for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
        const full = path.join(dir, entry.name);
        if (entry.isDirectory()) {
          if (entry.name === "test") continue;
          walk(full);
        } else if (entry.name.endsWith(".tsx") || entry.name.endsWith(".ts")) {
          const content = fs.readFileSync(full, "utf8");
          if (sub12Pattern.test(content)) {
            offenders.push(path.relative(srcRoot, full));
          }
        }
      }
    };
    walk(srcRoot);
    expect(offenders).toEqual([]);

    const css = fs.readFileSync(path.join(srcRoot, "styles.css"), "utf8");
    const rootBlock = css.slice(css.indexOf(":root {"), css.indexOf(".dark {"));
    const warnMatch = /--warning:\s*oklch\(([0-9.]+)/.exec(rootBlock);
    expect(warnMatch).not.toBeNull();
    // Lightness <= 0.54 guarantees >= 5:1 contrast on white
    expect(Number(warnMatch![1])).toBeLessThanOrEqual(0.54);
  });
});

describe("M50 PR 1A Phase 6: VS Code panel uses grouped steps with approvals, questions, and Revert intact", () => {
  it("renders grouped steps, refused summary, approvals, questions, and Revert in VscodePanelApp", () => {
    const postMessage = vi.fn();
    const snapshot: PanelSnapshot = {
      serverState: "ready",
      serverError: null,
      serverVersion: "0.14.0",
      attachMode: false,
      workspaceRoot: "/tmp/proj",
      sessions: [makeSession({ turns: 1, checkpoints: [0, 1], status: "awaiting_approval" })],
      activeSessionId: "sess-m50",
      activeSession: makeSession({ turns: 1, checkpoints: [0, 1], status: "awaiting_approval" }),
      readOnly: false,
      readOnlyReason: null,
      events: [
        {
          event_type: "TurnStarted",
          ts: "2026-12-30T10:00:00Z",
          prompt: "Check files",
          agent_name: "build",
        },
        {
          event_type: "ToolCallStarted",
          ts: "2026-12-30T10:00:01Z",
          tool_name: "edit_file",
          tool_call_id: "vs1",
          args: JSON.stringify({ path: "cart.py" }),
        },
        {
          event_type: "PermissionDecision",
          ts: "2026-12-30T10:00:01Z",
          tool_name: "edit_file",
          tool_call_id: "vs1",
          outcome: "rejected",
          source: "mode",
          reason: "Denied in VS Code",
          decided_by: "user_web",
        },
        {
          event_type: "ToolCallFinished",
          ts: "2026-12-30T10:00:02Z",
          tool_name: "edit_file",
          tool_call_id: "vs1",
          output_preview: "Permission denied: user rejected edit_file.",
          ...zeroUsage,
        },
        {
          event_type: "AssistantReply",
          ts: "2026-12-30T10:00:03Z",
          text: "Stopped after refusal.",
          duration_ms: 3000,
          ...zeroUsage,
        },
      ],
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
      pendingApproval: {
        event_type: "ApprovalRequired",
        ts: "2026-12-30T10:00:04Z",
        call_id: "appr_vs_1",
        tool_name: "run_bash",
        args: { command: "pytest -q" },
        reason: "Requires approval",
      },
      pendingApprovals: [
        {
          event_type: "ApprovalRequired",
          ts: "2026-12-30T10:00:04Z",
          call_id: "appr_vs_1",
          tool_name: "run_bash",
          args: { command: "pytest -q" },
          reason: "Requires approval",
        },
      ],
      pendingQuestion: {
        event_type: "QuestionAsked",
        ts: "2026-12-30T10:00:05Z",
        request_id: "q_vs_1",
        question: "Proceed with tests?",
        options: ["Yes", "No"],
        kind: "question",
      },
      notice: null,
    };

    vi.useFakeTimers();
    try {
      render(
        <VscodePanelApp
          vscodeApi={{ postMessage, getState: () => undefined, setState: vi.fn() }}
          initialSnapshot={snapshot}
        />,
      );

      // Grouped steps folded with refusal named explicitly + "Keep steps open" switch
      expect(screen.getByRole("switch", { name: "Keep steps open" })).toBeInTheDocument();
      expect(screen.getByRole("button", { name: /1 step · 1 refused/i })).toHaveAttribute(
        "aria-expanded",
        "false",
      );

      // Revert, Approval, and Question all still work
      fireEvent.click(screen.getByRole("button", { name: "Revert to turn 1" }));
      expect(postMessage).toHaveBeenCalledWith({ type: "revertTurn", turn: 1 });

      expect(screen.getByText("Proceed with tests?")).toBeInTheDocument();
      act(() => {
        vi.advanceTimersByTime(500);
      });
      fireEvent.click(screen.getByRole("button", { name: /Allow once/i }));
      expect(postMessage).toHaveBeenCalledWith({
        type: "resolveApproval",
        callId: "appr_vs_1",
        decision: "allow",
      });
    } finally {
      vi.useRealTimers();
    }
  });
});
