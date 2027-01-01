import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import type { QueuedPrompt, SessionInfo } from "@/api/client";
import { Composer } from "@/components/chat/Composer";
import { ControlBar } from "@/components/chat/ControlBar";
import { TimelineCard } from "@/components/chat/Timeline";
import { buildTimeline } from "@/lib/harness/timeline";
import { HarnessContext, HarnessStore } from "@/store/harness-store";
import {
  type PanelSnapshot,
  type VsCodeApi,
  type WebviewToExtensionMessage,
} from "@/vscode/protocol";
import { VscodePanelApp } from "@/vscode/VscodePanelApp";

function makeSession(overrides: Partial<SessionInfo> = {}): SessionInfo {
  return {
    session_id: "sess-pr2b",
    title: "Fix cart total",
    agent_name: "build",
    model_spec: "ollama:qwen3.5:9b",
    sandbox: "local",
    workspace_root: "/tmp/demo-shop",
    project_root: "/tmp/demo-shop",
    permission_mode: "supervised",
    auto_approve: false,
    status: "idle",
    plan_mode: false,
    turns: 2,
    input_tokens: 4000,
    output_tokens: 500,
    cache_read_tokens: 1000,
    requests: 4,
    context_tokens: 4000,
    context_window: 32000,
    checkpoints: [0, 1, 2],
    queued_prompts: [],
    pending_steers: [],
    ...overrides,
  };
}

function makePanelSnapshot(overrides: Partial<PanelSnapshot> = {}): PanelSnapshot {
  const session = makeSession({ status: "running" });
  return {
    serverState: "ready",
    serverError: null,
    serverVersion: "0.14.0",
    attachMode: false,
    workspaceRoot: "/tmp/demo-shop",
    sessions: [session],
    activeSessionId: session.session_id,
    activeSession: session,
    readOnly: false,
    readOnlyReason: null,
    events: [],
    thinking: [],
    liveTurnState: null,
    streaming: true,
    models: ["ollama:qwen3.5:9b", "openai:gpt-5"],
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
      queue_edit: true,
      pending_model: true,
      file_mentions: true,
    },
    pendingApproval: null,
    pendingApprovals: [],
    pendingQuestion: null,
    notice: null,
    ...overrides,
  };
}

afterEach(() => {
  vi.useRealTimers();
});

describe("M50 PR 2B Phase 2 — Composer keys, IME, double-Enter, Esc priority & Interrupt menu", () => {
  it("Enter sends once (even on fast double press); Shift+Enter, empty box, and IME Enter do not send", () => {
    const onSend = vi.fn();
    render(
      <Composer
        value="hello mel"
        onChange={() => {}}
        onSend={onSend}
        onStop={() => {}}
        busy={false}
        model="ollama:qwen3.5:9b"
        sendKeyMode="enter"
      />,
    );
    const box = screen.getByLabelText("Prompt");

    // Shift+Enter does not send
    fireEvent.keyDown(box, { key: "Enter", shiftKey: true });
    expect(onSend).not.toHaveBeenCalled();

    // IME composing Enter does not send (Japanese/Chinese/Korean word confirm)
    fireEvent.compositionStart(box);
    fireEvent.keyDown(box, { key: "Enter" });
    fireEvent.compositionEnd(box);
    fireEvent.keyDown(box, { key: "Enter", keyCode: 229 });
    expect(onSend).not.toHaveBeenCalled();

    // Fast double Enter sends exactly ONCE
    fireEvent.keyDown(box, { key: "Enter" });
    fireEvent.keyDown(box, { key: "Enter" });
    expect(onSend).toHaveBeenCalledTimes(1);
  });

  it("ignores Enter when the message box is empty or whitespace", () => {
    const onSend = vi.fn();
    render(
      <Composer
        value="   "
        onChange={() => {}}
        onSend={onSend}
        onStop={() => {}}
        busy={false}
        model="ollama:qwen3.5:9b"
        sendKeyMode="enter"
      />,
    );
    fireEvent.keyDown(screen.getByLabelText("Prompt"), { key: "Enter" });
    expect(onSend).not.toHaveBeenCalled();
  });

  it("supports both Enter-sends and Cmd+Enter-sends modes in ready and busy states", () => {
    const onSend = vi.fn();
    const onSteer = vi.fn();
    const onQueue = vi.fn();

    const { rerender } = render(
      <Composer
        value="fix bug"
        onChange={() => {}}
        onSend={onSend}
        onSteer={onSteer}
        onQueue={onQueue}
        onStop={() => {}}
        busy={true}
        model="ollama:qwen3.5:9b"
        sendKeyMode="enter"
      />,
    );
    const box = screen.getByLabelText("Prompt");
    // In Enter-sends mode while busy: Enter steers, Cmd+Enter queues
    fireEvent.keyDown(box, { key: "Enter" });
    expect(onSteer).toHaveBeenCalledTimes(1);
    fireEvent.keyDown(box, { key: "Enter", metaKey: true });
    expect(onQueue).toHaveBeenCalledTimes(1);

    // Switch to Cmd+Enter-sends mode (idle)
    rerender(
      <Composer
        value="new task"
        onChange={() => {}}
        onSend={onSend}
        onSteer={onSteer}
        onQueue={onQueue}
        onStop={() => {}}
        busy={false}
        model="ollama:qwen3.5:9b"
        sendKeyMode="cmd_enter"
      />,
    );
    fireEvent.keyDown(box, { key: "Enter" });
    expect(onSend).not.toHaveBeenCalled();
    fireEvent.keyDown(box, { key: "Enter", metaKey: true });
    expect(onSend).toHaveBeenCalledTimes(1);

    // Cmd+Enter-sends mode (busy): Enter newline, Cmd+Enter steers, Cmd+Shift+Enter queues
    rerender(
      <Composer
        value="busy follow-up"
        onChange={() => {}}
        onSend={onSend}
        onSteer={onSteer}
        onQueue={onQueue}
        onStop={() => {}}
        busy={true}
        model="ollama:qwen3.5:9b"
        sendKeyMode="cmd_enter"
      />,
    );
    fireEvent.keyDown(box, { key: "Enter" });
    expect(onSteer).toHaveBeenCalledTimes(1);
    fireEvent.keyDown(box, { key: "Enter", metaKey: true });
    expect(onSteer).toHaveBeenCalledTimes(2);
    fireEvent.keyDown(box, { key: "Enter", metaKey: true, shiftKey: true });
    expect(onQueue).toHaveBeenCalledTimes(2);
  });

  it("Esc closes open menus/file-list first, does nothing when a card is open, and otherwise stops Mel keeping text", () => {
    const onStop = vi.fn();
    let draft = "keep my typed text";
    const { rerender } = render(
      <Composer
        value={draft}
        onChange={(v) => {
          draft = v;
        }}
        onSend={() => {}}
        onSteer={() => {}}
        onStop={onStop}
        busy={true}
        hasOpenCard={false}
        model="ollama:qwen3.5:9b"
        onVerifyNow={() => {}}
      />,
    );
    const box = screen.getByLabelText("Prompt") as HTMLTextAreaElement;

    // 1. Open + menu -> Esc closes only the menu, never stops Mel
    fireEvent.click(screen.getByRole("button", { name: "More actions" }));
    expect(screen.getByRole("menu", { name: "More actions menu" })).toBeInTheDocument();
    fireEvent.keyDown(box, { key: "Escape" });
    expect(screen.queryByRole("menu", { name: "More actions menu" })).not.toBeInTheDocument();
    expect(onStop).not.toHaveBeenCalled();

    // 2. When an approval/question card is open -> Esc does NOT stop Mel
    rerender(
      <Composer
        value={draft}
        onChange={() => {}}
        onSend={() => {}}
        onSteer={() => {}}
        onStop={onStop}
        busy={true}
        hasOpenCard={true}
        model="ollama:qwen3.5:9b"
        onVerifyNow={() => {}}
      />,
    );
    fireEvent.keyDown(box, { key: "Escape" });
    expect(onStop).not.toHaveBeenCalled();

    // 3. No menu or card open -> Esc stops Mel and keeps typed text
    rerender(
      <Composer
        value={draft}
        onChange={() => {}}
        onSend={() => {}}
        onSteer={() => {}}
        onStop={onStop}
        busy={true}
        hasOpenCard={false}
        model="ollama:qwen3.5:9b"
        onVerifyNow={() => {}}
      />,
    );
    fireEvent.keyDown(box, { key: "Escape" });
    expect(onStop).toHaveBeenCalledTimes(1);
    expect(box.value).toBe("keep my typed text");
  });

  it("opens Interrupt send menu via right-click, hold, and Down arrow when focused", () => {
    vi.useFakeTimers();
    const onInterrupt = vi.fn();
    render(
      <Composer
        value="do this instead"
        onChange={() => {}}
        onSend={() => {}}
        onSteer={() => {}}
        onQueue={() => {}}
        onInterrupt={onInterrupt}
        onStop={() => {}}
        busy={true}
        model="ollama:qwen3.5:9b"
      />,
    );
    const sendBtn = screen.getByRole("button", { name: "Correct Mel now" });

    // Right-click opens menu
    fireEvent.contextMenu(sendBtn);
    expect(screen.getByRole("menu", { name: "Send options" })).toBeInTheDocument();
    fireEvent.keyDown(screen.getByRole("menu", { name: "Send options" }), { key: "Escape" });
    expect(screen.queryByRole("menu", { name: "Send options" })).not.toBeInTheDocument();

    // Down arrow on focused send button opens menu
    sendBtn.focus();
    fireEvent.keyDown(sendBtn, { key: "ArrowDown" });
    expect(screen.getByRole("menu", { name: "Send options" })).toBeInTheDocument();
    fireEvent.click(screen.getByRole("menuitem", { name: /Stop and do this instead/i }));
    expect(onInterrupt).toHaveBeenCalledTimes(1);

    // Hold (long-press) opens menu
    fireEvent.pointerDown(sendBtn);
    act(() => {
      vi.advanceTimersByTime(420);
    });
    expect(screen.getByRole("menu", { name: "Send options" })).toBeInTheDocument();
    fireEvent.pointerUp(sendBtn);
  });

  it("@ mentions query project files, insert the chosen path without sending, and Esc closes only the list", async () => {
    const onSend = vi.fn();
    const onStop = vi.fn();
    const onListFiles = vi.fn().mockResolvedValue({
      files: ["src/cart.py", "src/utils.py"],
      truncated: false,
    });
    let current = "";
    const { rerender } = render(
      <Composer
        value={current}
        onChange={(v) => {
          current = v;
        }}
        onSend={onSend}
        onStop={onStop}
        busy={true}
        model="ollama:qwen3.5:9b"
        onListFiles={onListFiles}
      />,
    );

    const box = screen.getByLabelText("Prompt") as HTMLTextAreaElement;
    current = "check @ca";
    fireEvent.change(box, { target: { value: current, selectionStart: current.length } });
    rerender(
      <Composer
        value={current}
        onChange={(v) => {
          current = v;
        }}
        onSend={onSend}
        onStop={onStop}
        busy={true}
        model="ollama:qwen3.5:9b"
        onListFiles={onListFiles}
      />,
    );

    await screen.findByRole("option", { name: "src/cart.py" });
    expect(screen.getByRole("listbox", { name: "Project files" })).toBeInTheDocument();
    expect(onListFiles).toHaveBeenCalledWith("ca");

    // Esc closes ONLY the file list, never stops Mel
    fireEvent.keyDown(box, { key: "Escape" });
    expect(screen.queryByRole("listbox", { name: "Project files" })).not.toBeInTheDocument();
    expect(onStop).not.toHaveBeenCalled();

    // Re-open by continuing to type and pick second item with ArrowDown + Enter
    current = "check @car";
    fireEvent.change(box, { target: { value: current, selectionStart: current.length } });
    rerender(
      <Composer
        value={current}
        onChange={(v) => {
          current = v;
        }}
        onSend={onSend}
        onStop={onStop}
        busy={true}
        model="ollama:qwen3.5:9b"
        onListFiles={onListFiles}
      />,
    );
    await screen.findByRole("option", { name: "src/utils.py" });
    fireEvent.keyDown(box, { key: "ArrowDown" });
    fireEvent.keyDown(box, { key: "Enter" });
    expect(current).toBe("check src/utils.py ");
    expect(onSend).not.toHaveBeenCalled();
  });
});

describe("M50 PR 2B Phase 2 — Waiting messages UI, toolbar controls, F219 & F256", () => {
  it("supports editing (hold/save/cancel), reordering, Send now, and Paused state in waiting list", async () => {
    const onEditQueued = vi.fn().mockResolvedValue(true);
    const onReorderQueued = vi.fn().mockResolvedValue(true);
    const onSendQueued = vi.fn().mockResolvedValue(true);
    const onRemoveQueued = vi.fn();
    const onStop = vi.fn();

    const queued: QueuedPrompt[] = [
      { queue_id: "q1", prompt: "First waiting", created_at: "2027-01-01T00:00:00Z" },
      { queue_id: "q2", prompt: "Second waiting", created_at: "2027-01-01T00:00:01Z" },
    ];

    const { rerender } = render(
      <Composer
        value=""
        onChange={() => {}}
        onSend={() => {}}
        onStop={onStop}
        busy={true}
        model="ollama:qwen3.5:9b"
        queuedPrompts={queued}
        onEditQueued={onEditQueued}
        onReorderQueued={onReorderQueued}
        onSendQueued={onSendQueued}
        onRemoveQueued={onRemoveQueued}
      />,
    );

    // Reorder: move #2 up
    fireEvent.click(screen.getByLabelText("Move waiting message 2 up"));
    expect(onReorderQueued).toHaveBeenCalledWith(["q2", "q1"]);

    // Edit #1 -> holds it on server; Esc cancels only the edit (never stops Mel)
    fireEvent.click(screen.getByLabelText("Edit waiting message 1"));
    expect(onEditQueued).toHaveBeenCalledWith("q1", { held: true });
    const editBox = screen.getByLabelText("Edit text for waiting message 1");
    fireEvent.keyDown(editBox, { key: "Escape" });
    expect(onEditQueued).toHaveBeenCalledWith("q1", { held: false });
    expect(onStop).not.toHaveBeenCalled();

    // Edit #1 again and Save
    fireEvent.click(screen.getByLabelText("Edit waiting message 1"));
    const editBox2 = screen.getByLabelText("Edit text for waiting message 1");
    fireEvent.change(editBox2, { target: { value: "Edited first" } });
    fireEvent.click(screen.getByRole("button", { name: "Save" }));
    await waitFor(() => {
      expect(onEditQueued).toHaveBeenCalledWith("q1", {
        prompt: "Edited first",
        held: false,
      });
    });

    // Send now on #2 while busy
    fireEvent.click(screen.getByLabelText("Send waiting message 2"));
    expect(onSendQueued).toHaveBeenCalledWith("q2");

    // Reloaded / idle paused state shows "Paused" with Send and Remove
    rerender(
      <Composer
        value=""
        onChange={() => {}}
        onSend={() => {}}
        onStop={onStop}
        busy={false}
        model="ollama:qwen3.5:9b"
        queuedPrompts={[
          {
            queue_id: "q1",
            prompt: "Edited first",
            created_at: "2027-01-01T00:00:00Z",
            held: true,
            paused: true,
          },
        ]}
        onEditQueued={onEditQueued}
        onSendQueued={onSendQueued}
        onRemoveQueued={onRemoveQueued}
      />,
    );
    expect(screen.getByText("Paused (1)")).toBeInTheDocument();
    expect(screen.getByText("Paused")).toBeInTheDocument();
    expect(screen.getByLabelText("Send waiting message 1")).toBeInTheDocument();
    expect(screen.getByLabelText("Remove queued message 1")).toBeInTheDocument();
  });

  it("exposes all controls in the message box: + menu, full model name with pending tag, orange Full access, and usage popover", () => {
    const onTogglePlan = vi.fn();
    const onChangeAgent = vi.fn();
    const onChangeModel = vi.fn();
    const onChangePerm = vi.fn();
    const onCompact = vi.fn();
    const onVerify = vi.fn();

    const { rerender } = render(
      <Composer
        value=""
        onChange={() => {}}
        onSend={() => {}}
        onStop={() => {}}
        busy={false}
        model="ollama:qwen3.5:9b"
        pendingModel="openai:gpt-5"
        modelOptions={[{ value: "ollama:qwen3.5:9b" }, { value: "openai:gpt-5" }]}
        onChangeModel={onChangeModel}
        agentName="build"
        onChangeAgent={onChangeAgent}
        permissionMode="supervised"
        allowApiAutoApprove={false}
        onChangePermissionMode={onChangePerm}
        planMode={false}
        planModeSupported={true}
        onTogglePlanMode={onTogglePlan}
        onVerifyNow={onVerify}
        onCompact={onCompact}
        hasEvents={true}
        usage={{
          input_tokens: 4000,
          output_tokens: 500,
          cache_read_tokens: 1000,
          requests: 4,
          tool_calls: [],
        }}
        contextTokens={4000}
        contextWindow={32000}
        turns={2}
      />,
    );

    // Model shows pending model with "from the next message"
    expect(screen.getByText("gpt-5")).toBeInTheDocument();
    expect(screen.getByText("from the next message")).toBeInTheDocument();

    // + menu has Plan first, Run project checks, Shorten this chat, Pin rule, Agent
    fireEvent.click(screen.getByRole("button", { name: "More actions" }));
    fireEvent.click(screen.getByRole("menuitemcheckbox", { name: /Plan first/i }));
    expect(onTogglePlan).toHaveBeenCalledWith(true);

    fireEvent.click(screen.getByRole("button", { name: "More actions" }));
    fireEvent.click(screen.getByRole("menuitem", { name: /Shorten this chat/i }));
    expect(onCompact).toHaveBeenCalledTimes(1);

    fireEvent.click(screen.getByRole("button", { name: "More actions" }));
    fireEvent.click(screen.getByRole("menuitemradio", { name: /reviewer/i }));
    expect(onChangeAgent).toHaveBeenCalledWith("reviewer");

    // Permission picker disables Full access when allowApiAutoApprove is false
    fireEvent.click(screen.getByRole("button", { name: "Permission mode" }));
    expect(screen.getByRole("menuitemradio", { name: /Full access/i })).toBeDisabled();
    fireEvent.click(screen.getByRole("menuitemradio", { name: /Auto edits/i }));
    expect(onChangePerm).toHaveBeenCalledWith("auto_edits");

    // When Full access is active, button is styled orange (warning)
    rerender(
      <Composer
        value=""
        onChange={() => {}}
        onSend={() => {}}
        onStop={() => {}}
        busy={false}
        model="ollama:qwen3.5:9b"
        onChangeModel={onChangeModel}
        permissionMode="full_access"
        allowApiAutoApprove={true}
        onChangePermissionMode={onChangePerm}
        planMode={true}
        planModeSupported={true}
        onTogglePlanMode={onTogglePlan}
      />,
    );
    const permBtn = screen.getByRole("button", { name: "Permission mode" });
    expect(permBtn).toHaveTextContent("Full access");
    expect(permBtn.className).toContain("text-warning");
    expect(screen.getByText("qwen3.5:9b")).toBeInTheDocument();
  });

  it("F219: Clear and Revert to start ask first; Cancel changes nothing, Confirm runs them", () => {
    const store = new HarnessStore();
    const clearSpy = vi.spyOn(store, "clear").mockResolvedValue(undefined);
    const revertSpy = vi.spyOn(store, "revert").mockResolvedValue(true);
    const session = makeSession();

    render(
      <HarnessContext.Provider value={store}>
        <ControlBar
          session={session}
          hasEvents={true}
          inspectorOpen={false}
          onToggleInspector={() => {}}
        />
      </HarnessContext.Provider>,
    );

    // Clear: Cancel does nothing
    fireEvent.click(screen.getByRole("button", { name: "Chat actions" }));
    fireEvent.click(screen.getByRole("menuitem", { name: "Clear chat" }));
    expect(screen.getByRole("alertdialog")).toHaveTextContent(/removes all messages/i);
    expect(clearSpy).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole("button", { name: "Cancel" }));
    expect(screen.queryByRole("alertdialog")).not.toBeInTheDocument();
    expect(clearSpy).not.toHaveBeenCalled();

    // Clear: Confirm calls store.clear
    fireEvent.click(screen.getByRole("button", { name: "Chat actions" }));
    fireEvent.click(screen.getByRole("menuitem", { name: "Clear chat" }));
    fireEvent.click(screen.getByRole("button", { name: "Clear chat" }));
    expect(clearSpy).toHaveBeenCalledWith("sess-pr2b");

    // Revert to start: Cancel does nothing
    fireEvent.click(screen.getByRole("button", { name: "Chat actions" }));
    fireEvent.click(screen.getByRole("menuitem", { name: "Revert to start" }));
    expect(screen.getByRole("alertdialog")).toHaveTextContent(/restores workspace files/i);
    expect(revertSpy).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole("button", { name: "Cancel" }));
    expect(revertSpy).not.toHaveBeenCalled();

    // Revert to start: Confirm calls store.revert(id, 0)
    fireEvent.click(screen.getByRole("button", { name: "Chat actions" }));
    fireEvent.click(screen.getByRole("menuitem", { name: "Revert to start" }));
    fireEvent.click(screen.getByRole("button", { name: "Revert to start" }));
    expect(revertSpy).toHaveBeenCalledWith("sess-pr2b", 0);
  });

  it("F256: breaks a 300-letter word inside UserCard so it stays inside the card", () => {
    const longWord = "a".repeat(300);
    const items = buildTimeline([
      {
        event_type: "TurnStarted",
        ts: "2027-01-01T10:00:00Z",
        prompt: longWord,
        agent_name: "build",
      },
    ]);
    const userItem = items[0]!;
    const { container } = render(<TimelineCard item={userItem} />);
    const card = container.firstElementChild as HTMLElement;
    expect(card.className).toContain("min-w-0");
    expect(card.className).toContain("overflow-hidden");
    const paragraph = screen.getByText(longWord);
    expect(paragraph.className).toContain("break-words");
    expect(paragraph.className).toContain("[overflow-wrap:anywhere]");
  });

  it("VS Code panel shares keys, waiting list edit/reorder/send, and pending model display while keeping its top bar", () => {
    const sent: WebviewToExtensionMessage[] = [];
    const api: VsCodeApi = {
      postMessage: (m) => sent.push(m),
      getState: () => undefined,
      setState: () => {},
    };
    const session = makeSession({
      status: "running",
      pending_model_spec: "openai:gpt-5",
      queued_prompts: [
        { queue_id: "vq1", prompt: "First panel item", created_at: "" },
        { queue_id: "vq2", prompt: "Second panel item", created_at: "" },
      ],
    });
    render(
      <VscodePanelApp
        vscodeApi={api}
        initialSnapshot={makePanelSnapshot({
          sessions: [session],
          activeSession: session,
          activeSessionId: session.session_id,
        })}
      />,
    );

    // Pending model note in VS Code top bar
    expect(screen.getByText(/Using openai:gpt-5 from the next message/)).toBeInTheDocument();

    // Enter steers while busy, Cmd+Enter queues, Esc stops
    const box = screen.getByLabelText("Prompt");
    fireEvent.change(box, { target: { value: "steer msg" } });
    fireEvent.keyDown(box, { key: "Enter" });
    expect(sent).toContainEqual({ type: "steerPrompt", prompt: "steer msg" });

    fireEvent.change(box, { target: { value: "queue msg" } });
    fireEvent.keyDown(box, { key: "Enter", metaKey: true });
    expect(sent).toContainEqual({ type: "queuePrompt", prompt: "queue msg" });

    fireEvent.keyDown(box, { key: "Escape" });
    expect(sent).toContainEqual({ type: "cancelTurn" });

    // Waiting message edit / reorder / send now forward to extension host
    fireEvent.click(screen.getByLabelText("Move waiting message 2 up"));
    expect(sent).toContainEqual({ type: "reorderQueuedPrompts", queueIds: ["vq2", "vq1"] });

    fireEvent.click(screen.getByLabelText("Send waiting message 1"));
    expect(sent).toContainEqual({ type: "sendQueuedPrompt", queueId: "vq1" });

    fireEvent.click(screen.getByLabelText("Edit waiting message 2"));
    expect(sent).toContainEqual(
      expect.objectContaining({ type: "editQueuedPrompt", queueId: "vq2", held: true }),
    );
  });
});

describe("M50 PR 2B Check 1 fixes & F261–F262", () => {
  it("@ list: Enter/Tab never sends or picks stale results while new query loads", async () => {
    const onSend = vi.fn();
    let resolveFirst!: (res: { files: string[]; truncated: boolean }) => void;
    let resolveCart!: (res: { files: string[]; truncated: boolean }) => void;
    const onListFiles = vi.fn((q: string) => {
      if (q === "") {
        return new Promise<{ files: string[]; truncated: boolean }>((r) => {
          resolveFirst = r;
        });
      }
      return new Promise<{ files: string[]; truncated: boolean }>((r) => {
        resolveCart = r;
      });
    });

    let current = "";
    const { rerender } = render(
      <Composer
        value={current}
        onChange={(v) => {
          current = v;
        }}
        onSend={onSend}
        onStop={() => {}}
        busy={false}
        model="ollama:qwen3.5:9b"
        onListFiles={onListFiles}
      />,
    );
    const box = screen.getByLabelText("Prompt") as HTMLTextAreaElement;

    // Type "@" and press Enter while the FIRST list is still loading -> must NOT send or pick
    current = "@";
    fireEvent.change(box, { target: { value: current, selectionStart: 1 } });
    rerender(
      <Composer
        value={current}
        onChange={(v) => {
          current = v;
        }}
        onSend={onSend}
        onStop={() => {}}
        busy={false}
        model="ollama:qwen3.5:9b"
        onListFiles={onListFiles}
      />,
    );
    fireEvent.keyDown(box, { key: "Enter" });
    expect(onSend).not.toHaveBeenCalled();
    expect(current).toBe("@");

    // Wait for first fetch to be invoked, then resolve it with old.py
    await waitFor(() => expect(onListFiles).toHaveBeenCalledWith(""));
    act(() => {
      resolveFirst({ files: ["old.py"], truncated: false });
    });
    await screen.findByRole("option", { name: "old.py" });

    // Now type "cart" and press Enter immediately (before "cart" fetch finishes)
    current = "@cart";
    fireEvent.change(box, { target: { value: current, selectionStart: 5 } });
    rerender(
      <Composer
        value={current}
        onChange={(v) => {
          current = v;
        }}
        onSend={onSend}
        onStop={() => {}}
        busy={false}
        model="ollama:qwen3.5:9b"
        onListFiles={onListFiles}
      />,
    );
    fireEvent.keyDown(box, { key: "Enter" });
    fireEvent.keyDown(box, { key: "Tab" });
    expect(onSend).not.toHaveBeenCalled();
    expect(current).toBe("@cart");
    expect(screen.queryByRole("option", { name: "old.py" })).not.toBeInTheDocument();

    // Once "cart" resolves, Enter picks src/cart.py
    await waitFor(() => expect(onListFiles).toHaveBeenCalledWith("cart"));
    act(() => {
      resolveCart({ files: ["src/cart.py"], truncated: false });
    });
    await screen.findByRole("option", { name: "src/cart.py" });
    fireEvent.keyDown(box, { key: "Enter" });
    expect(current).toBe("src/cart.py ");
    expect(onSend).not.toHaveBeenCalled();
  });

  it("waiting-message editor uses multiline textarea, preserves line breaks, keeps edit on failed Save, and survives chat switch even when turn ends", async () => {
    const onEditQueued = vi
      .fn()
      .mockResolvedValueOnce(true) // hold
      .mockResolvedValueOnce(false) // failed save!
      .mockResolvedValueOnce(true); // successful save!

    const twoLine = "first line\nsecond line";
    let editingA: { queueId: string; draft: string } | null = null;
    const renderChat = (
      rerenderFn: ReturnType<typeof render>["rerender"] | null,
      opts: {
        busy: boolean;
        queued: QueuedPrompt[];
        editing: { queueId: string; draft: string } | null;
        onEditChange: (n: { queueId: string; draft: string } | null) => void;
      },
    ) => {
      const ui = (
        <Composer
          value=""
          onChange={() => {}}
          onSend={() => {}}
          onStop={() => {}}
          busy={opts.busy}
          model="ollama:qwen3.5:9b"
          queuedPrompts={opts.queued}
          onEditQueued={onEditQueued}
          editingQueue={opts.editing}
          onEditingQueueChange={opts.onEditChange}
        />
      );
      return rerenderFn ? rerenderFn(ui) : render(ui);
    };

    const queuedA: QueuedPrompt[] = [{ queue_id: "q-ml", prompt: twoLine, created_at: "" }];
    const rendered = renderChat(null, {
      busy: true,
      queued: queuedA,
      editing: editingA,
      onEditChange: (n) => {
        editingA = n;
      },
    }) as ReturnType<typeof render>;

    // Click Edit -> opens multiline textarea with two lines preserved
    fireEvent.click(screen.getByLabelText("Edit waiting message 1"));
    expect(editingA).toEqual({ queueId: "q-ml", draft: twoLine });
    renderChat(rendered.rerender, {
      busy: true,
      queued: queuedA,
      editing: editingA,
      onEditChange: (n) => {
        editingA = n;
      },
    });
    const editor = screen.getByLabelText("Edit text for waiting message 1") as HTMLTextAreaElement;
    expect(editor.tagName).toBe("TEXTAREA");
    expect(editor.value).toBe(twoLine);

    // Shift+Enter does NOT trigger save
    fireEvent.keyDown(editor, { key: "Enter", shiftKey: true });
    expect(onEditQueued).toHaveBeenCalledTimes(1); // only the initial hold

    // Change one letter in the two-line message
    const updatedTwoLine = "First line\nsecond line";
    fireEvent.change(editor, { target: { value: updatedTwoLine } });
    renderChat(rendered.rerender, {
      busy: true,
      queued: queuedA,
      editing: editingA,
      onEditChange: (n) => {
        editingA = n;
      },
    });

    // Failed Save keeps the editor open and preserves the draft text
    fireEvent.click(screen.getByRole("button", { name: "Save" }));
    await waitFor(() => expect(onEditQueued).toHaveBeenCalledTimes(2));
    expect(editingA).toEqual({ queueId: "q-ml", draft: updatedTwoLine });
    expect(screen.getByLabelText("Edit text for waiting message 1")).toBeInTheDocument();

    // Switch to chat B (no editing), then turn ends on chat A (item becomes paused), then switch back to chat A
    renderChat(rendered.rerender, {
      busy: false,
      queued: [],
      editing: null,
      onEditChange: () => {},
    });
    expect(screen.queryByLabelText("Edit text for waiting message 1")).not.toBeInTheDocument();

    const pausedQueuedA: QueuedPrompt[] = [
      { queue_id: "q-ml", prompt: twoLine, created_at: "", held: true, paused: true },
    ];
    renderChat(rendered.rerender, {
      busy: false,
      queued: pausedQueuedA,
      editing: editingA,
      onEditChange: (n) => {
        editingA = n;
      },
    });
    const restored = screen.getByLabelText(
      "Edit text for waiting message 1",
    ) as HTMLTextAreaElement;
    expect(restored.value).toBe(updatedTwoLine);

    // Successful Save preserves newline in saved prompt and closes editor
    fireEvent.click(screen.getByRole("button", { name: "Save" }));
    await waitFor(() =>
      expect(onEditQueued).toHaveBeenLastCalledWith("q-ml", {
        prompt: updatedTwoLine,
        held: false,
      }),
    );
    expect(editingA).toBeNull();
  });

  it("F261: Esc stops Mel after closing a menu or clicking a step, but never when a dialog, title input, or card is open", () => {
    const onStop = vi.fn();
    const { rerender } = render(
      <div>
        <button type="button">Worked for 5s</button>
        <input aria-label="Chat title" defaultValue="Title" />
        <Composer
          value="draft"
          onChange={() => {}}
          onSend={() => {}}
          onStop={onStop}
          busy={true}
          hasOpenCard={false}
          model="ollama:qwen3.5:9b"
          onVerifyNow={() => {}}
        />
      </div>,
    );

    // 1. Open + menu, press Esc -> closes menu and puts cursor back in message box; second Esc stops Mel
    fireEvent.click(screen.getByRole("button", { name: "More actions" }));
    expect(screen.getByRole("menu", { name: "More actions menu" })).toBeInTheDocument();
    fireEvent.keyDown(screen.getByRole("menu", { name: "More actions menu" }), { key: "Escape" });
    expect(screen.queryByRole("menu", { name: "More actions menu" })).not.toBeInTheDocument();
    expect(onStop).not.toHaveBeenCalled();
    expect(document.activeElement).toBe(screen.getByLabelText("Prompt"));
    fireEvent.keyDown(window, { key: "Escape" });
    expect(onStop).toHaveBeenCalledTimes(1);

    // 2. After clicking a step button (focus outside textarea) -> Esc still stops Mel
    const stepBtn = screen.getByRole("button", { name: "Worked for 5s" });
    stepBtn.focus();
    fireEvent.keyDown(window, { key: "Escape" });
    expect(onStop).toHaveBeenCalledTimes(2);

    // 3. When focus is in title edit input -> Esc does NOT stop Mel
    screen.getByLabelText("Chat title").focus();
    fireEvent.keyDown(window, { key: "Escape" });
    expect(onStop).toHaveBeenCalledTimes(2);

    // 4. When an approval/question card is open -> Esc does NOT stop Mel
    stepBtn.focus();
    rerender(
      <div>
        <button type="button">Worked for 5s</button>
        <Composer
          value="draft"
          onChange={() => {}}
          onSend={() => {}}
          onStop={onStop}
          busy={true}
          hasOpenCard={true}
          model="ollama:qwen3.5:9b"
          onVerifyNow={() => {}}
        />
      </div>,
    );
    fireEvent.keyDown(window, { key: "Escape" });
    expect(onStop).toHaveBeenCalledTimes(2);

    // 5. When a modal alertdialog is open -> Esc does NOT stop Mel
    rerender(
      <div>
        <div role="alertdialog" aria-modal="true">
          Confirm dialog
        </div>
        <Composer
          value="draft"
          onChange={() => {}}
          onSend={() => {}}
          onStop={onStop}
          busy={true}
          hasOpenCard={false}
          model="ollama:qwen3.5:9b"
          onVerifyNow={() => {}}
        />
      </div>,
    );
    fireEvent.keyDown(window, { key: "Escape" });
    expect(onStop).toHaveBeenCalledTimes(2);
  });

  it("F262: renders waiting message text on its own full-width line with action buttons underneath at 320px", () => {
    render(
      <div style={{ width: 320 }}>
        <Composer
          value=""
          onChange={() => {}}
          onSend={() => {}}
          onStop={() => {}}
          busy={true}
          model="ollama:qwen3.5:9b"
          queuedPrompts={[
            { queue_id: "q1", prompt: "First narrow waiting message", created_at: "" },
            { queue_id: "q2", prompt: "Second narrow waiting message", created_at: "" },
          ]}
          onEditQueued={() => {}}
          onReorderQueued={() => {}}
          onSendQueued={() => {}}
          onRemoveQueued={() => {}}
        />
      </div>,
    );
    const rows = screen.getAllByTestId("waiting-message-row");
    expect(rows).toHaveLength(2);
    for (const row of rows) {
      expect(row.className).toContain("flex-col");
      const textEl = row.firstElementChild as HTMLElement;
      expect(textEl.className).toContain("w-full");
      expect(textEl.className).toContain("whitespace-pre-wrap");
    }
  });
});
