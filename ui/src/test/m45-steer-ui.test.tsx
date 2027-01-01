import { act, fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import type { SessionInfo } from "@/api/client";
import { Composer } from "@/components/chat/Composer";
import { TimelineCard } from "@/components/chat/Timeline";
import { applyEvent } from "@/lib/harness/session";
import { EventRow } from "@/routes/traces";
import {
  buildTimeline,
  pendingSteersFromEvents,
  prependReturnedMessages,
  type TimelineEntry,
} from "@/lib/harness/timeline";
import { VscodePanelApp } from "@/vscode/VscodePanelApp";
import type {
  ExtensionToWebviewMessage,
  PanelSnapshot,
  VsCodeApi,
  WebviewToExtensionMessage,
} from "@/vscode/protocol";

function makeSession(overrides: Partial<SessionInfo> = {}): SessionInfo {
  return {
    session_id: "sess-m45-1",
    title: "Refactor auth",
    agent_name: "build",
    model_spec: "anthropic:claude-haiku-5-5",
    sandbox: "local",
    permission_mode: "supervised",
    auto_approve: false,
    status: "running",
    turns: 1,
    input_tokens: 500,
    output_tokens: 100,
    cache_read_tokens: 200,
    requests: 1,
    queued_prompts: [],
    pending_steers: [],
    ...overrides,
  };
}

function makePanelSnapshot(overrides: Partial<PanelSnapshot> = {}): PanelSnapshot {
  const session = makeSession();
  return {
    serverState: "ready",
    serverError: null,
    serverVersion: "0.12.0",
    attachMode: false,
    workspaceRoot: "/tmp/repo",
    sessions: [session],
    activeSessionId: session.session_id,
    activeSession: session,
    readOnly: false,
    readOnlyReason: null,
    events: [],
    streaming: true,
    models: ["anthropic:claude-haiku-5-5"],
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
    pendingQuestion: null,
    notice: null,
    ...overrides,
  };
}

describe("M45 Phase 4 — Composer buttons, ⌘Enter, waiting steers & older servers", () => {
  it("shows single Send with Steer/Queue/Interrupt menu and Stop while busy; Enter steers and ⌘Enter queues", () => {
    const onSteer = vi.fn();
    const onQueue = vi.fn();
    const onInterrupt = vi.fn();
    const onStop = vi.fn();

    render(
      <Composer
        value="also check edge cases"
        onChange={() => {}}
        onSend={() => {}}
        onSteer={onSteer}
        onQueue={onQueue}
        onInterrupt={onInterrupt}
        onStop={onStop}
        pendingSteers={[{ steer_id: "st-1", text: "use sqlite" }]}
        queuedPrompts={[{ queue_id: "q-1", prompt: "run tests next", created_at: "" }]}
        supportsSteer
        supportsInterrupt
        busy
        model="anthropic:claude-haiku-5-5"
      />,
    );

    expect(screen.getByLabelText("Waiting steers")).toHaveTextContent(
      "Waiting for the next step (1)",
    );
    expect(screen.getByLabelText("Waiting steers")).toHaveTextContent("use sqlite");
    expect(screen.getByLabelText("Queued messages")).toHaveTextContent("run tests next");

    // Primary Send steers; menu offers Queue and Interrupt; Stop is always visible
    fireEvent.click(screen.getByLabelText("Correct Mel now"));
    fireEvent.click(screen.getByLabelText("More send options"));
    fireEvent.click(screen.getByRole("menuitem", { name: /Wait until done/i }));
    fireEvent.click(screen.getByLabelText("More send options"));
    fireEvent.click(screen.getByRole("menuitem", { name: /Stop and do this instead/i }));
    fireEvent.click(screen.getByRole("button", { name: "Stop" }));
    expect(onSteer).toHaveBeenCalledTimes(1);
    expect(onQueue).toHaveBeenCalledTimes(1);
    expect(onInterrupt).toHaveBeenCalledTimes(1);
    expect(onStop).toHaveBeenCalledTimes(1);

    // ⌘Enter while busy queues in default Enter-sends mode
    fireEvent.keyDown(screen.getByLabelText("Prompt"), { key: "Enter", metaKey: true });
    expect(onQueue).toHaveBeenCalledTimes(2);
    expect(onSteer).toHaveBeenCalledTimes(1);
  });

  it("hides Interrupt and falls back to Queue on 0.11.0 servers", () => {
    const onSteer = vi.fn();
    const onQueue = vi.fn();
    const onInterrupt = vi.fn();

    render(
      <Composer
        value="next prompt"
        onChange={() => {}}
        onSend={() => {}}
        onSteer={onSteer}
        onQueue={onQueue}
        onInterrupt={onInterrupt}
        onStop={() => {}}
        supportsSteer={false}
        supportsInterrupt={false}
        busy
        model="anthropic:claude-haiku-5-5"
      />,
    );

    fireEvent.click(screen.getByLabelText("More send options"));
    expect(
      screen.queryByRole("menuitem", { name: /Stop and do this instead/i }),
    ).not.toBeInTheDocument();
    expect(screen.getByLabelText("Queue message")).toBeInTheDocument();

    fireEvent.keyDown(screen.getByLabelText("Prompt"), { key: "Enter", metaKey: true });
    expect(onQueue).toHaveBeenCalledTimes(1);
    expect(onSteer).not.toHaveBeenCalled();
  });
});

describe("M45 Phase 4 — Timeline, reload recovery, and interrupted status", () => {
  it("tracks waiting steers across reload, clears on SteerDelivered, and renders timeline pills", () => {
    const events: TimelineEntry[] = [
      {
        event_type: "TurnStarted",
        ts: "2026-12-24T00:00:00Z",
        prompt: "Build feature",
        agent_name: "build",
      },
      {
        event_type: "SteerQueued",
        ts: "2026-12-24T00:00:01Z",
        steer_id: "s-1",
        text: "keep API compatible",
      },
      {
        event_type: "SteerQueued",
        ts: "2026-12-24T00:00:02Z",
        steer_id: "s-2",
        text: "add unit tests",
      },
      {
        event_type: "SteerDelivered",
        ts: "2026-12-24T00:00:03Z",
        steer_id: "s-1",
        text: "keep API compatible",
      },
    ];

    // After a reload mid-turn, only s-2 remains waiting
    expect(pendingSteersFromEvents(events, "running")).toEqual([
      { steer_id: "s-2", text: "add unit tests" },
    ]);

    // Timeline shows both queued and delivered events
    const items = buildTimeline(events);
    expect(items.some((i) => i.kind === "steer_queued" && i.steer_id === "s-1")).toBe(true);
    expect(items.some((i) => i.kind === "steer_delivered" && i.steer_id === "s-1")).toBe(true);

    const queuedItem = items.find((i) => i.kind === "steer_queued" && i.steer_id === "s-1")!;
    const deliveredItem = items.find((i) => i.kind === "steer_delivered" && i.steer_id === "s-1")!;
    const { rerender } = render(<TimelineCard item={queuedItem} />);
    expect(screen.getByText(/Steer queued.*keep API compatible/i)).toBeInTheDocument();
    rerender(<TimelineCard item={deliveredItem} />);
    expect(screen.getByText(/Steer delivered: keep API compatible/i)).toBeInTheDocument();
  });

  it("keeps session running on TurnStopped(interrupted) and renders Interrupted pill", () => {
    const sess = makeSession({
      status: "running",
      pending_steers: [{ steer_id: "s-1", text: "old steer" }],
    });
    const ev: TimelineEntry = {
      event_type: "TurnStopped",
      ts: "2026-12-24T00:00:05Z",
      reason: "interrupted",
    };
    const next = applyEvent(sess, ev);
    expect(next.status).toBe("running");
    expect(next.pending_steers).toEqual([]);

    const items = buildTimeline([ev]);
    render(<TimelineCard item={items[0]!} />);
    expect(screen.getByText("Interrupted")).toBeInTheDocument();
  });

  it("prepends returned messages in order before existing half-typed draft", () => {
    expect(prependReturnedMessages(["steer 1", "queued 2"], "half typed")).toBe(
      "steer 1\nqueued 2\nhalf typed",
    );
    expect(prependReturnedMessages(["steer 1"], "")).toBe("steer 1");
    expect(prependReturnedMessages([], "keep draft")).toBe("keep draft");
  });

  it("renders SteerReturned with its text and reason on the Traces page (F100)", () => {
    const { rerender } = render(
      <ul>
        <EventRow
          ev={{
            event_type: "SteerReturned",
            ts: "2026-12-24T00:00:06Z",
            steer_id: "st-4",
            text: "skip slow tests",
            reason: "cancelled",
          }}
        />
      </ul>,
    );
    expect(screen.getByText("SteerReturned")).toBeInTheDocument();
    expect(screen.getByText("Steer returned (cancelled): skip slow tests")).toBeInTheDocument();

    rerender(
      <ul>
        <EventRow
          ev={{
            event_type: "SteerReturned",
            ts: "2026-12-24T00:00:07Z",
            text: "use staging env",
          }}
        />
      </ul>,
    );
    expect(screen.getByText("Steer returned: use staging env")).toBeInTheDocument();
  });
});

describe("M45 Phase 4 — VscodePanelApp live steer, interrupt, restoreInput, and 0.11.0 compat", () => {
  it("sends interruptPrompt, tracks SteerQueued/SteerDelivered, and inserts restoreInput once before draft", () => {
    const sent: WebviewToExtensionMessage[] = [];
    const api: VsCodeApi = {
      postMessage: (m) => sent.push(m),
      getState: () => undefined,
      setState: () => {},
    };

    render(<VscodePanelApp vscodeApi={api} initialSnapshot={makePanelSnapshot()} />);

    const input = screen.getByLabelText("Prompt") as HTMLTextAreaElement;
    fireEvent.change(input, { target: { value: "interrupt now" } });
    fireEvent.click(screen.getByLabelText("More send options"));
    fireEvent.click(screen.getByRole("menuitem", { name: /Stop and do this instead/i }));
    expect(sent).toContainEqual({ type: "interruptPrompt", prompt: "interrupt now" });
    expect(input.value).toBe("");

    // Live SteerQueued shows waiting strip; SteerDelivered clears it
    act(() => {
      window.dispatchEvent(
        new MessageEvent("message", {
          data: {
            type: "event",
            sessionId: "sess-m45-1",
            event: {
              event_type: "SteerQueued",
              ts: "2026-12-24T00:00:01Z",
              steer_id: "st-9",
              text: "check error handling",
            },
          } satisfies ExtensionToWebviewMessage,
        }),
      );
    });
    expect(screen.getByLabelText("Waiting steers")).toHaveTextContent("check error handling");

    act(() => {
      window.dispatchEvent(
        new MessageEvent("message", {
          data: {
            type: "event",
            sessionId: "sess-m45-1",
            event: {
              event_type: "SteerDelivered",
              ts: "2026-12-24T00:00:02Z",
              steer_id: "st-9",
              text: "check error handling",
            },
          } satisfies ExtensionToWebviewMessage,
        }),
      );
    });
    expect(screen.queryByLabelText("Waiting steers")).not.toBeInTheDocument();

    // User has half-typed text; restoreInput prepends returned messages ONCE (duplicate token ignored)
    fireEvent.change(input, { target: { value: "my draft" } });
    const restoreMsg: ExtensionToWebviewMessage = {
      type: "restoreInput",
      sessionId: "sess-m45-1",
      messages: ["unused steer", "unused queued"],
      token: "tok-1",
    };
    act(() => {
      window.dispatchEvent(new MessageEvent("message", { data: restoreMsg }));
      window.dispatchEvent(new MessageEvent("message", { data: restoreMsg }));
    });
    expect(input.value).toBe("unused steer\nunused queued\nmy draft");

    // restoreInput for a different session is held until the user switches back to it (F102)
    act(() => {
      window.dispatchEvent(
        new MessageEvent("message", {
          data: {
            type: "restoreInput",
            sessionId: "other-session",
            messages: ["returned first"],
            token: "tok-2",
          } satisfies ExtensionToWebviewMessage,
        }),
      );
      window.dispatchEvent(
        new MessageEvent("message", {
          data: {
            type: "restoreInput",
            sessionId: "other-session",
            messages: ["returned second"],
            token: "tok-3",
          } satisfies ExtensionToWebviewMessage,
        }),
      );
    });
    // Current session's draft is untouched
    expect(input.value).toBe("unused steer\nunused queued\nmy draft");

    // Switch to other-session -> stashed returned text appears in order and does NOT leak sess-m45-1's draft
    const otherSess = makeSession({ session_id: "other-session", title: "Other" });
    act(() => {
      window.dispatchEvent(
        new MessageEvent("message", {
          data: {
            type: "state",
            snapshot: makePanelSnapshot({
              sessions: [makeSession(), otherSess],
              activeSessionId: "other-session",
              activeSession: otherSess,
              streaming: false,
            }),
          } satisfies ExtensionToWebviewMessage,
        }),
      );
    });
    expect(input.value).toBe("returned first\nreturned second");

    // Switching back to sess-m45-1 restores sess-m45-1's own draft intact; clearing other-session stays empty
    act(() => {
      window.dispatchEvent(
        new MessageEvent("message", {
          data: {
            type: "state",
            snapshot: makePanelSnapshot({ activeSessionId: "sess-m45-1" }),
          } satisfies ExtensionToWebviewMessage,
        }),
      );
    });
    expect(input.value).toBe("unused steer\nunused queued\nmy draft");

    act(() => {
      window.dispatchEvent(
        new MessageEvent("message", {
          data: {
            type: "state",
            snapshot: makePanelSnapshot({
              sessions: [makeSession(), otherSess],
              activeSessionId: "other-session",
              activeSession: otherSess,
              streaming: false,
            }),
          } satisfies ExtensionToWebviewMessage,
        }),
      );
    });
    expect(input.value).toBe("returned first\nreturned second");
    fireEvent.change(input, { target: { value: "" } });
    act(() => {
      window.dispatchEvent(
        new MessageEvent("message", {
          data: {
            type: "state",
            snapshot: makePanelSnapshot({ activeSessionId: "sess-m45-1" }),
          } satisfies ExtensionToWebviewMessage,
        }),
      );
    });
    act(() => {
      window.dispatchEvent(
        new MessageEvent("message", {
          data: {
            type: "state",
            snapshot: makePanelSnapshot({
              sessions: [makeSession(), otherSess],
              activeSessionId: "other-session",
              activeSession: otherSess,
              streaming: false,
            }),
          } satisfies ExtensionToWebviewMessage,
        }),
      );
    });
    expect(input.value).toBe("");
  });

  it("works with a 0.11.0 server (hides Interrupt and falls back to Queue)", () => {
    const api: VsCodeApi = {
      postMessage: () => {},
      getState: () => undefined,
      setState: () => {},
    };
    render(
      <VscodePanelApp
        vscodeApi={api}
        initialSnapshot={makePanelSnapshot({
          serverVersion: "0.11.0",
          serverCapabilities: { interaction: false, plan_mode: false, sleep: false },
        })}
      />,
    );

    const input = screen.getByLabelText("Prompt") as HTMLTextAreaElement;
    fireEvent.change(input, { target: { value: "queued follow-up" } });
    fireEvent.click(screen.getByLabelText("More send options"));
    expect(
      screen.queryByRole("menuitem", { name: /Stop and do this instead/i }),
    ).not.toBeInTheDocument();
    expect(screen.getByLabelText("Queue message")).toBeInTheDocument();
  });
});
