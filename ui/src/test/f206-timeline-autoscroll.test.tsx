import { RouterProvider, createMemoryHistory } from "@tanstack/react-router";
import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import type { ReactNode } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import type { HarnessEvent, SessionInfo } from "@/api/client";
import { getRouter } from "@/router";
import { Route } from "@/routes/index";
import type { HarnessState } from "@/store/harness-store";
import { VscodePanelApp } from "@/vscode/VscodePanelApp";
import type { ExtensionToWebviewMessage, PanelSnapshot, VsCodeApi } from "@/vscode/protocol";

let mockState: HarnessState;
const mockEnsureSessionEventsLoaded = vi.fn();
const mockSendPrompt = vi.fn();

const makeSession = (
  id: string,
  status: SessionInfo["status"] = "idle",
  turns = 1,
): SessionInfo => ({
  session_id: id,
  title: `Chat ${id}`,
  agent_name: "build",
  model_spec: "openai:gpt-6.1-terra",
  sandbox: "local",
  auto_approve: false,
  status,
  turns,
  input_tokens: 0,
  output_tokens: 0,
  cache_read_tokens: 0,
  requests: 0,
});

const makeTurnEvents = (prefix: string, count = 2): HarnessEvent[] => {
  const out: HarnessEvent[] = [];
  for (let i = 1; i <= count; i++) {
    out.push(
      {
        event_type: "TurnStarted",
        ts: `2026-12-29T10:00:0${i}.000Z`,
        prompt: `${prefix} prompt ${i}`,
        agent_name: "build",
      },
      {
        event_type: "AssistantReply",
        ts: `2026-12-29T10:00:1${i}.000Z`,
        text: `${prefix} reply ${i}`,
        input_tokens: 10,
        output_tokens: 10,
        cache_read_tokens: 0,
        requests: 1,
      },
    );
  }
  return out;
};

vi.mock("@/store/HarnessProvider", () => ({
  HarnessProvider: ({ children }: { children: ReactNode }) => <>{children}</>,
}));

vi.mock("@/components/shell/AppSidebar", () => ({
  AppSidebar: () => null,
}));

vi.mock("@/store/harness-store", () => ({
  useHarnessStore: () => ({
    sendPrompt: mockSendPrompt,
    queuePrompt: vi.fn(),
    steerPrompt: vi.fn(),
    removeQueued: vi.fn(),
    stop: vi.fn(),
    decide: vi.fn(),
    setAgent: vi.fn(),
    setModel: vi.fn(),
    setSessionPermissionMode: vi.fn(),
    compact: vi.fn(),
    revert: vi.fn(),
    clear: vi.fn(),
    resolveProjectMcpApproval: vi.fn(),
    resolveProjectLspApproval: vi.fn(),
    ensureSessionEventsLoaded: mockEnsureSessionEventsLoaded,
    syncRunningSessions: vi.fn().mockResolvedValue(undefined),
    refreshWorkspaces: vi.fn().mockResolvedValue(undefined),
    consumeRestore: vi.fn(),
  }),
  useHarnessState: () => mockState,
}));

function setScrollMetrics(
  el: HTMLElement,
  {
    scrollHeight,
    clientHeight,
    scrollTop,
  }: { scrollHeight: number; clientHeight: number; scrollTop?: number },
) {
  Object.defineProperty(el, "scrollHeight", { value: scrollHeight, configurable: true });
  Object.defineProperty(el, "clientHeight", { value: clientHeight, configurable: true });
  if (scrollTop !== undefined) {
    el.scrollTop = scrollTop;
  }
}

describe("F206 & F209: Web UI ChatView auto-scroll", () => {
  beforeEach(() => {
    mockEnsureSessionEventsLoaded.mockReset();
    mockSendPrompt.mockReset();
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("jumps straight to the latest message once messages load and draw, and when switching chats", () => {
    const sessA = makeSession("sess-a", "idle", 2);
    const sessB = makeSession("sess-b", "idle", 2);
    vi.spyOn(Route, "useSearch").mockReturnValue({ session: "sess-a" });

    // Start with sess-a events NOT loaded yet (undefined)
    mockState = {
      sessions: [sessA, sessB],
      events: {},
      sandbox: "local",
      useWorktree: false,
      permissionMode: "supervised",
      autoApprove: false,
      traceSummaries: false,
      defaultModel: "openai:gpt-6.1-terra",
      models: ["openai:gpt-6.1-terra"],
      allowApiAutoApprove: false,
      connectionError: null,
    };

    const ChatView = Route.options.component!;
    const { rerender } = render(<ChatView />);
    const timeline = screen.getByRole("log", { name: "Turn timeline" });
    setScrollMetrics(timeline, { scrollHeight: 1500, clientHeight: 400, scrollTop: 0 });

    // While events are still undefined, it hasn't jumped yet
    expect(timeline.scrollTop).toBe(0);

    // Events finish loading and are drawn -> jumps straight to the bottom
    mockState = {
      ...mockState,
      events: { "sess-a": makeTurnEvents("A", 2) },
    };
    rerender(<ChatView />);
    expect(timeline.scrollTop).toBe(1500);

    // User scrolls up to read older messages in sess-a
    timeline.scrollTop = 120;
    fireEvent.scroll(timeline);

    // Switch to sess-b (whose events are not loaded yet)
    vi.spyOn(Route, "useSearch").mockReturnValue({ session: "sess-b" });
    rerender(<ChatView />);
    // Still hasn't jumped until sess-b's messages are loaded
    setScrollMetrics(timeline, { scrollHeight: 2200, clientHeight: 400, scrollTop: 50 });

    mockState = {
      ...mockState,
      events: { ...mockState.events, "sess-b": makeTurnEvents("B", 3) },
    };
    rerender(<ChatView />);
    expect(timeline.scrollTop).toBe(2200);
  });

  it("F206 real router: open A, scroll up, open B, reopen A keeps both at the end", async () => {
    const sessA = makeSession("sess-a", "idle", 2);
    const sessB = makeSession("sess-b", "idle", 2);

    mockState = {
      sessions: [sessA, sessB],
      events: {
        "sess-a": makeTurnEvents("A", 2),
        "sess-b": makeTurnEvents("B", 2),
      },
      sandbox: "local",
      useWorktree: false,
      permissionMode: "supervised",
      autoApprove: false,
      traceSummaries: false,
      defaultModel: "openai:gpt-6.1-terra",
      models: ["openai:gpt-6.1-terra"],
      allowApiAutoApprove: false,
      connectionError: null,
    };

    // Implement Element.prototype.scrollTo so TanStack Router scrollRestoration
    // would genuinely restore saved scrollTop if it were still enabled on "/".
    const origScrollTo = Element.prototype.scrollTo;
    Element.prototype.scrollTo = function (
      this: Element,
      optionsOrX?: ScrollToOptions | number,
      y?: number,
    ) {
      if (typeof optionsOrX === "object" && optionsOrX !== null) {
        if (typeof optionsOrX.top === "number") this.scrollTop = optionsOrX.top;
        if (typeof optionsOrX.left === "number") this.scrollLeft = optionsOrX.left;
      } else if (typeof y === "number") {
        this.scrollTop = y;
      }
    };

    vi.stubEnv("VITE_STATIC_SPA", "true");
    try {
      const router = getRouter(createMemoryHistory({ initialEntries: ["/?session=sess-a"] }));
      expect(typeof router.options.scrollRestoration).toBe("function");
      const restoreFn = router.options.scrollRestoration as (opts: {
        location: { pathname: string };
      }) => boolean;
      expect(restoreFn({ location: { pathname: "/" } })).toBe(false);
      expect(restoreFn({ location: { pathname: "/traces" } })).toBe(true);

      await act(async () => {
        await router.load();
      });
      render(<RouterProvider router={router} />);

      const timeline = await screen.findByRole("log", { name: "Turn timeline" });
      await waitFor(() => {
        expect(screen.getByText("A reply 2")).toBeInTheDocument();
      });

      // Open A, give it scrollable height, then scroll up in A (capturing scroll on document)
      setScrollMetrics(timeline, { scrollHeight: 1600, clientHeight: 400, scrollTop: 120 });
      fireEvent.scroll(timeline);
      expect(timeline.scrollTop).toBe(120);

      // Navigate to B via the real router -> must land at the end (not A's scrolled-up 120)
      await act(async () => {
        await router.navigate({ to: "/", search: { session: "sess-b" } });
      });
      await waitFor(() => {
        expect(screen.getByText("B reply 2")).toBeInTheDocument();
      });
      expect(timeline.scrollTop).toBe(1600);

      // Reopen A via the real router -> must land at the end (not restored to 120)
      await act(async () => {
        await router.navigate({ to: "/", search: { session: "sess-a" } });
      });
      await waitFor(() => {
        expect(screen.getByText("A reply 2")).toBeInTheDocument();
      });
      expect(timeline.scrollTop).toBe(1600);
    } finally {
      vi.unstubAllEnvs();
      Element.prototype.scrollTo = origScrollTo;
    }
  });

  it("follows new messages while Mel is answering only when the user is near the end", () => {
    const sess = makeSession("sess-live", "running", 1);
    vi.spyOn(Route, "useSearch").mockReturnValue({ session: "sess-live" });

    const baseEvents: HarnessEvent[] = [
      ...makeTurnEvents("Init", 1),
      {
        event_type: "TurnStarted",
        ts: "2026-12-29T10:01:00.000Z",
        prompt: "Explain this",
        agent_name: "build",
      },
    ];
    mockState = {
      sessions: [sess],
      events: { "sess-live": baseEvents },
      sandbox: "local",
      useWorktree: false,
      permissionMode: "supervised",
      autoApprove: false,
      traceSummaries: false,
      defaultModel: "openai:gpt-6.1-terra",
      models: ["openai:gpt-6.1-terra"],
      allowApiAutoApprove: false,
      connectionError: null,
    };

    const ChatView = Route.options.component!;
    const { rerender } = render(<ChatView />);
    const timeline = screen.getByRole("log", { name: "Turn timeline" });

    // Near bottom (distance = 1200 - 780 - 400 = 20 <= 80)
    setScrollMetrics(timeline, { scrollHeight: 1200, clientHeight: 400, scrollTop: 780 });
    fireEvent.scroll(timeline);

    // Mel streams a new chunk and content grows -> follows to bottom
    setScrollMetrics(timeline, { scrollHeight: 1450, clientHeight: 400 });
    mockState = {
      ...mockState,
      events: {
        "sess-live": [
          ...baseEvents,
          {
            event_type: "AssistantTextDelta",
            ts: "2026-12-29T10:01:01.000Z",
            text: "First chunk of the answer...",
          },
        ],
      },
    };
    rerender(<ChatView />);
    expect(timeline.scrollTop).toBe(1450);

    // User scrolls up away from the end (distance = 1450 - 200 - 400 = 850 > 80)
    timeline.scrollTop = 200;
    fireEvent.scroll(timeline);

    // Mel streams another chunk -> must NOT yank user back to the bottom
    setScrollMetrics(timeline, { scrollHeight: 1900, clientHeight: 400 });
    mockState = {
      ...mockState,
      events: {
        "sess-live": [
          ...mockState.events["sess-live"]!,
          {
            event_type: "AssistantTextDelta",
            ts: "2026-12-29T10:01:02.000Z",
            text: "More streamed text...",
          },
        ],
      },
    };
    rerender(<ChatView />);
    expect(timeline.scrollTop).toBe(200);

    // User scrolls back near the end (distance = 1900 - 1460 - 400 = 40 <= 80)
    timeline.scrollTop = 1460;
    fireEvent.scroll(timeline);

    // Final AssistantReply arrives -> follows to the end again
    setScrollMetrics(timeline, { scrollHeight: 2100, clientHeight: 400 });
    mockState = {
      ...mockState,
      sessions: [makeSession("sess-live", "idle", 2)],
      events: {
        "sess-live": [
          ...mockState.events["sess-live"]!,
          {
            event_type: "AssistantReply",
            ts: "2026-12-29T10:01:03.000Z",
            text: "First chunk of the answer...More streamed text...",
            input_tokens: 50,
            output_tokens: 30,
            cache_read_tokens: 0,
            requests: 1,
          },
        ],
      },
    };
    rerender(<ChatView />);
    expect(timeline.scrollTop).toBe(2100);
  });

  it("F209: sending a message while scrolled up jumps to the end and resumes following, until user scrolls up again", () => {
    const sess = makeSession("sess-send", "idle", 2);
    vi.spyOn(Route, "useSearch").mockReturnValue({ session: "sess-send" });

    mockState = {
      sessions: [sess],
      events: { "sess-send": makeTurnEvents("Old", 2) },
      sandbox: "local",
      useWorktree: false,
      permissionMode: "supervised",
      autoApprove: false,
      traceSummaries: false,
      defaultModel: "openai:gpt-6.1-terra",
      models: ["openai:gpt-6.1-terra"],
      allowApiAutoApprove: false,
      connectionError: null,
    };

    const ChatView = Route.options.component!;
    const { rerender } = render(<ChatView />);
    const timeline = screen.getByRole("log", { name: "Turn timeline" });
    setScrollMetrics(timeline, { scrollHeight: 1500, clientHeight: 400, scrollTop: 1500 });

    // User scrolls up to read old messages
    timeline.scrollTop = 100;
    fireEvent.scroll(timeline);
    expect(timeline.scrollTop).toBe(100);

    // User types and sends a new message -> jumps straight to the end and re-enables following
    const textbox = screen.getByRole("textbox");
    fireEvent.change(textbox, { target: { value: "Follow-up question" } });
    fireEvent.click(screen.getByRole("button", { name: /Send/i }));

    expect(mockSendPrompt).toHaveBeenCalledWith("sess-send", "Follow-up question");
    expect(timeline.scrollTop).toBe(1500);

    // New turn starts and Mel streams -> follows automatically
    setScrollMetrics(timeline, { scrollHeight: 1850, clientHeight: 400 });
    mockState = {
      ...mockState,
      sessions: [makeSession("sess-send", "running", 2)],
      events: {
        "sess-send": [
          ...mockState.events["sess-send"]!,
          {
            event_type: "TurnStarted",
            ts: "2026-12-29T10:10:00.000Z",
            prompt: "Follow-up question",
            agent_name: "build",
          },
          {
            event_type: "AssistantTextDelta",
            ts: "2026-12-29T10:10:01.000Z",
            text: "Working on it...",
          },
        ],
      },
    };
    rerender(<ChatView />);
    expect(timeline.scrollTop).toBe(1850);

    // Scrolling up while Mel is answering still holds the page still
    timeline.scrollTop = 250;
    fireEvent.scroll(timeline);
    setScrollMetrics(timeline, { scrollHeight: 2200, clientHeight: 400 });
    mockState = {
      ...mockState,
      events: {
        "sess-send": [
          ...mockState.events["sess-send"]!,
          {
            event_type: "AssistantTextDelta",
            ts: "2026-12-29T10:10:02.000Z",
            text: "Still streaming...",
          },
        ],
      },
    };
    rerender(<ChatView />);
    expect(timeline.scrollTop).toBe(250);
  });
});

function makeSnapshot(overrides: Partial<PanelSnapshot> = {}): PanelSnapshot {
  const sess = makeSession("vsc-1", "idle", 2);
  return {
    serverState: "ready",
    serverError: null,
    serverVersion: "0.13.0",
    attachMode: false,
    workspaceRoot: "/tmp/project",
    sessions: [sess],
    activeSessionId: sess.session_id,
    activeSession: sess,
    readOnly: false,
    readOnlyReason: null,
    events: makeTurnEvents("V1", 2),
    streaming: false,
    reconnecting: false,
    reconnectingHasActiveTask: false,
    models: ["openai:gpt-6.1-terra"],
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

function sendExtensionMessage(msg: ExtensionToWebviewMessage) {
  act(() => {
    window.dispatchEvent(new MessageEvent("message", { data: msg }));
  });
}

describe("F206 & F209: VS Code VscodePanelApp auto-scroll", () => {
  it("jumps straight to the latest message on chat open/switch and only follows while near the end", () => {
    const vscodeApi: VsCodeApi = {
      postMessage: vi.fn(),
      getState: vi.fn(),
      setState: vi.fn(),
    };
    const sess1 = makeSession("vsc-1", "idle", 2);
    const sess2 = makeSession("vsc-2", "running", 1);

    // Start in connecting state with no session yet
    render(
      <VscodePanelApp
        vscodeApi={vscodeApi}
        initialSnapshot={makeSnapshot({
          activeSessionId: null,
          activeSession: null,
          events: [],
          sessions: [sess1, sess2],
        })}
      />,
    );

    const timeline = screen.getByRole("main");
    setScrollMetrics(timeline, { scrollHeight: 1600, clientHeight: 400, scrollTop: 0 });

    // Open vsc-1 with turns > 0 before events arrive (stays at 0), then events arrive -> jumps to 1600
    sendExtensionMessage({
      type: "state",
      snapshot: makeSnapshot({
        sessions: [sess1, sess2],
        activeSessionId: "vsc-1",
        activeSession: sess1,
        events: [],
      }),
    });
    expect(timeline.scrollTop).toBe(0);

    sendExtensionMessage({
      type: "state",
      snapshot: makeSnapshot({
        sessions: [sess1, sess2],
        activeSessionId: "vsc-1",
        activeSession: sess1,
        events: makeTurnEvents("V1", 2),
      }),
    });
    expect(timeline.scrollTop).toBe(1600);

    // User scrolls up in vsc-1, then switches to vsc-2 -> jumps straight to vsc-2's bottom
    timeline.scrollTop = 100;
    fireEvent.scroll(timeline);
    setScrollMetrics(timeline, { scrollHeight: 1800, clientHeight: 400 });

    sendExtensionMessage({
      type: "state",
      snapshot: makeSnapshot({
        sessions: [sess1, sess2],
        activeSessionId: "vsc-2",
        activeSession: sess2,
        streaming: true,
        events: [
          ...makeTurnEvents("V2", 1),
          {
            event_type: "TurnStarted",
            ts: "2026-12-29T10:05:00.000Z",
            prompt: "Stream reply",
            agent_name: "build",
          },
        ],
      }),
    });
    expect(timeline.scrollTop).toBe(1800);

    // Near bottom -> streaming event follows
    setScrollMetrics(timeline, { scrollHeight: 2050, clientHeight: 400 });
    sendExtensionMessage({
      type: "event",
      sessionId: "vsc-2",
      event: {
        event_type: "AssistantTextDelta",
        ts: "2026-12-29T10:05:01.000Z",
        text: "Streaming part 1...",
      },
    });
    expect(timeline.scrollTop).toBe(2050);

    // User scrolls up away from bottom -> streaming event does NOT yank back down
    timeline.scrollTop = 300;
    fireEvent.scroll(timeline);
    setScrollMetrics(timeline, { scrollHeight: 2400, clientHeight: 400 });
    sendExtensionMessage({
      type: "event",
      sessionId: "vsc-2",
      event: {
        event_type: "AssistantTextDelta",
        ts: "2026-12-29T10:05:02.000Z",
        text: "Streaming part 2...",
      },
    });
    expect(timeline.scrollTop).toBe(300);

    // User scrolls back near bottom -> next event resumes following
    timeline.scrollTop = 1960;
    fireEvent.scroll(timeline);
    setScrollMetrics(timeline, { scrollHeight: 2600, clientHeight: 400 });
    sendExtensionMessage({
      type: "event",
      sessionId: "vsc-2",
      event: {
        event_type: "AssistantReply",
        ts: "2026-12-29T10:05:03.000Z",
        text: "Streaming part 1...Streaming part 2...",
        input_tokens: 40,
        output_tokens: 20,
        cache_read_tokens: 0,
        requests: 1,
      },
    });
    expect(timeline.scrollTop).toBe(2600);
  });

  it("F209: sending a message while scrolled up jumps to the end and follows again, until user scrolls up", () => {
    const postMessage = vi.fn();
    const vscodeApi: VsCodeApi = {
      postMessage,
      getState: vi.fn(),
      setState: vi.fn(),
    };
    render(<VscodePanelApp vscodeApi={vscodeApi} initialSnapshot={makeSnapshot()} />);

    const timeline = screen.getByRole("main");
    setScrollMetrics(timeline, { scrollHeight: 1700, clientHeight: 400, scrollTop: 1700 });

    // User scrolls up to read earlier messages
    timeline.scrollTop = 80;
    fireEvent.scroll(timeline);
    expect(timeline.scrollTop).toBe(80);

    // User types and sends a new message -> jumps to end immediately
    const textbox = screen.getByRole("textbox");
    fireEvent.change(textbox, { target: { value: "Check build logs" } });
    fireEvent.click(screen.getByRole("button", { name: /Send/i }));

    expect(postMessage).toHaveBeenCalledWith({
      type: "sendPrompt",
      prompt: "Check build logs",
    });
    expect(timeline.scrollTop).toBe(1700);

    // Streaming events arrive -> follows automatically
    setScrollMetrics(timeline, { scrollHeight: 2100, clientHeight: 400 });
    sendExtensionMessage({
      type: "event",
      sessionId: "vsc-1",
      event: {
        event_type: "TurnStarted",
        ts: "2026-12-29T10:15:00.000Z",
        prompt: "Check build logs",
        agent_name: "build",
      },
    });
    expect(timeline.scrollTop).toBe(2100);

    setScrollMetrics(timeline, { scrollHeight: 2300, clientHeight: 400 });
    sendExtensionMessage({
      type: "event",
      sessionId: "vsc-1",
      event: {
        event_type: "AssistantTextDelta",
        ts: "2026-12-29T10:15:01.000Z",
        text: "Reading logs...",
      },
    });
    expect(timeline.scrollTop).toBe(2300);

    // Scrolling up while Mel is answering holds the page still
    timeline.scrollTop = 220;
    fireEvent.scroll(timeline);
    setScrollMetrics(timeline, { scrollHeight: 2650, clientHeight: 400 });
    sendExtensionMessage({
      type: "event",
      sessionId: "vsc-1",
      event: {
        event_type: "AssistantTextDelta",
        ts: "2026-12-29T10:15:02.000Z",
        text: "More log lines...",
      },
    });
    expect(timeline.scrollTop).toBe(220);
  });
});
