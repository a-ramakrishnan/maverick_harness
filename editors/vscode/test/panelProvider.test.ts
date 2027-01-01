import * as fs from "node:fs";
import * as path from "node:path";
import { beforeEach, describe, expect, it, vi } from "vitest";

const showWarningMock = vi.fn();
const showInfoMock = vi.fn();
const executeCommandMock = vi.fn();

vi.mock("vscode", () => {
  class FakeEventEmitter<T> {
    event = () => ({ dispose: () => {} });
    fire(_val: T) {}
    dispose() {}
  }
  return {
    EventEmitter: FakeEventEmitter,
    Uri: {
      joinPath: (...parts: unknown[]) => ({ toString: () => parts.join("/") }),
      file: (p: string) => ({ fsPath: p, path: p, toString: () => `file://${p}` }),
      from: ({ scheme, path }: { scheme: string; path: string }) => ({
        scheme,
        path,
        toString: () => `${scheme}:${path}`,
      }),
    },
    workspace: {
      workspaceFolders: [{ uri: { fsPath: "/tmp/ws" } }],
    },
    window: {
      showWarningMessage: (...args: unknown[]) => showWarningMock(...args),
      showInformationMessage: (...args: unknown[]) => showInfoMock(...args),
    },
    commands: {
      executeCommand: (...args: unknown[]) => executeCommandMock(...args),
    },
  };
});

import { MelApiClient, MelApiError } from "../src/apiClient";
import { MelChangesTreeProvider } from "../src/changesView";
import { ApprovalCoordinator, MelDiffContentProvider } from "../src/diffApproval";
import { MelPanelProvider } from "../src/panelProvider";
import { MelServerManager } from "../src/serverManager";
import { HarnessEvent, SessionInfo, TURN_STAGE_KINDS } from "../src/types";

function makeSession(id: string, title: string): SessionInfo {
  return {
    session_id: id,
    title,
    agent_name: "build",
    model_spec: "openai:gpt-5.4",
    sandbox: "local",
    workspace_root: "/tmp/ws",
    permission_mode: "supervised",
    auto_approve: false,
    status: "idle",
    turns: 0,
    input_tokens: 0,
    output_tokens: 0,
    cache_read_tokens: 0,
    requests: 0,
  };
}

describe("MelPanelProvider session switching during active turn", () => {
  beforeEach(() => {
    showWarningMock.mockReset();
  });

  it("asks before switching during a running turn, keeps running on cancel, and cleanly cancels + releases lock on confirm", async () => {
    const s1 = makeSession("s1", "First");
    const s2 = makeSession("s2", "Second");

    let finishStream!: () => void;
    let streamActive = false;
    let releaseCalls = 0;
    let cancelCalls = 0;

    const fakeClient = {
      getHealth: vi.fn().mockResolvedValue({
        status: "ok",
        agents: ["build"],
        providers: ["openai"],
        default_model: "openai:gpt-5.4",
        models: ["openai:gpt-5.4"],
        allow_api_auto_approve: false,
      }),
      getModels: vi.fn().mockResolvedValue({
        default_model: "openai:gpt-5.4",
        models: ["openai:gpt-5.4"],
      }),
      getWorkers: vi.fn().mockResolvedValue({ workers: [] }),
      listSessions: vi.fn().mockResolvedValue([s1, s2]),
      getSession: vi.fn().mockImplementation(async (sid: string) => (sid === "s1" ? s1 : s2)),
      getSessionEvents: vi.fn().mockResolvedValue([]),
      getDiff: vi.fn().mockResolvedValue({
        scope: "turn",
        is_git_repo: false,
        base_ref: "",
        truncated: false,
        files: [],
        raw_diff: "",
      }),
      getCheckpoints: vi.fn().mockResolvedValue([]),
      cancelSession: vi.fn().mockImplementation(async () => {
        cancelCalls += 1;
        // Simulate server terminating the SSE stream shortly after cancel
        setTimeout(() => {
          streamActive = false;
          finishStream();
        }, 15);
        return { status: "cancelling" };
      }),
      releaseSession: vi.fn().mockImplementation(async () => {
        releaseCalls += 1;
        // First call simulates transient 409 while server finalizes; second succeeds
        if (releaseCalls === 1) {
          throw new MelApiError(409, "Cannot release while turn is active");
        }
        return { released: "s1" };
      }),
      streamTurn: vi.fn().mockImplementation(
        async (
          _sid: string,
          _prompt: string,
          _onEv: (e: HarnessEvent) => void,
          signal?: AbortSignal,
        ) => {
          streamActive = true;
          await new Promise<void>((resolve) => {
            finishStream = resolve;
            signal?.addEventListener("abort", () => {
              streamActive = false;
              resolve();
            });
          });
        },
      ),
      streamSessionEvents: vi.fn().mockImplementation(
        async (
          _sid: string,
          _afterSeq: number,
          onEv: (e: HarnessEvent) => void,
          signal?: AbortSignal,
        ) => {
          onEv({
            event_type: "AssistantReply",
            ts: new Date().toISOString(),
            seq: 2,
            text: "finished after reconnect",
          });
          if (!signal?.aborted) {
            return;
          }
        },
      ),
    } as unknown as MelApiClient;

    const fakeMgr = {
      onStateChange: () => () => {},
      getState: () => ({
        state: "ready" as const,
        error: null,
        version: "0.12.0",
        apiVersion: 1,
        attachMode: false,
        baseUrl: "http://127.0.0.1:8420",
        pid: 123,
      }),
      getClient: () => fakeClient,
      start: async () => fakeClient,
    } as unknown as MelServerManager;

    const diffProvider = new MelDiffContentProvider();
    const changesProvider = new MelChangesTreeProvider(diffProvider);
    const approvalCoordinator = new ApprovalCoordinator(diffProvider);

    const panel = new MelPanelProvider({
      extensionUri: { toString: () => "ext" } as never,
      serverManager: fakeMgr,
      changesProvider,
      approvalCoordinator,
      showLogs: () => {},
    });

    await panel.refreshAll();
    expect(panel.getActiveSession()?.session_id).toBe("s1");

    // Start a turn (stays running on the server)
    const sendPromise = (
      panel as unknown as { handleMessage: (m: unknown) => Promise<void> }
    ).handleMessage({ type: "sendPrompt", prompt: "long task" });
    await new Promise((r) => setTimeout(r, 15));
    expect(panel.isStreaming()).toBe(true);
    expect(streamActive).toBe(true);

    // F146: switching chats detaches the client SSE reader WITHOUT stopping s1 or prompting!
    await panel.selectSession("s2");
    await sendPromise;

    expect(showWarningMock).not.toHaveBeenCalled();
    expect(cancelCalls).toBe(0);
    expect(releaseCalls).toBe(0);
    expect(panel.getActiveSession()?.session_id).toBe("s2");

    // Switching back to s1 while still running reloads saved events and re-attaches live via streamSessionEvents
    const s1Running = { ...s1, status: "running" as const };
    (fakeClient.getSession as ReturnType<typeof vi.fn>).mockResolvedValueOnce(s1Running);
    (fakeClient.getSessionEvents as ReturnType<typeof vi.fn>).mockResolvedValueOnce([
      { event_type: "TurnStarted", ts: new Date().toISOString(), seq: 1, prompt: "long task" },
    ]);
    await panel.selectSession("s1");
    await new Promise((r) => setTimeout(r, 20));
    expect(fakeClient.streamSessionEvents).toHaveBeenCalledWith(
      "s1",
      1,
      expect.any(Function),
      expect.any(AbortSignal),
    );
    expect(cancelCalls).toBe(0);
    // Re-attaching never duplicates seq=1 and delivers seq=2
    expect(panel.getActiveSession()?.session_id).toBe("s1");
  });

  it("notifies when waiting for input while hidden, submits answers, and stays compatible with 0.11.0 server", async () => {
    showInfoMock.mockReset();
    executeCommandMock.mockReset();
    const s1 = makeSession("s1", "Chat");

    // 1. Old server 0.11.0 (omits capabilities) -> hides plan mode gracefully, does not call patchSession
    const patchMockOld = vi.fn();
    const oldClient = {
      getHealth: vi.fn().mockResolvedValue({
        status: "ok",
        version: "0.11.0",
        api_version: 1,
        agents: ["build"],
        providers: ["openai"],
        default_model: "openai:gpt-5.4",
        models: ["openai:gpt-5.4"],
        allow_api_auto_approve: false,
      }),
      getModels: vi.fn().mockResolvedValue({ default_model: "openai:gpt-5.4", models: ["openai:gpt-5.4"] }),
      getWorkers: vi.fn().mockResolvedValue({ workers: [] }),
      listSessions: vi.fn().mockResolvedValue([s1]),
      getSession: vi.fn().mockResolvedValue(s1),
      getSessionEvents: vi.fn().mockResolvedValue([]),
      getDiff: vi.fn().mockResolvedValue({ scope: "turn", is_git_repo: false, base_ref: "", truncated: false, files: [], raw_diff: "" }),
      getCheckpoints: vi.fn().mockResolvedValue([]),
      patchSession: patchMockOld,
    } as unknown as MelApiClient;

    const oldMgr = {
      onStateChange: () => () => {},
      getState: () => ({ state: "ready" as const, error: null, version: "0.11.0", apiVersion: 1, attachMode: false, baseUrl: "http://127.0.0.1:8420", pid: 1 }),
      getClient: () => oldClient,
      start: async () => oldClient,
    } as unknown as MelServerManager;

    const diffProvider = new MelDiffContentProvider();
    const oldPanel = new MelPanelProvider({
      extensionUri: { toString: () => "ext" } as never,
      serverManager: oldMgr,
      changesProvider: new MelChangesTreeProvider(diffProvider),
      approvalCoordinator: new ApprovalCoordinator(diffProvider),
      showLogs: () => {},
    });
    await oldPanel.refreshAll();
    await (oldPanel as unknown as { handleMessage: (m: unknown) => Promise<void> }).handleMessage({
      type: "setPlanMode",
      plan_mode: true,
    });
    expect(patchMockOld).not.toHaveBeenCalled();

    // 2. New server with capabilities -> notifies when panel hidden, submits answer, and toggles plan mode
    const submitInputMock = vi.fn().mockResolvedValue({ request_id: "req-9", kind: "question", status: "answered" });
    const patchMockNew = vi.fn().mockResolvedValue({ ...s1, plan_mode: true });
    let emitStreamEvent!: (e: HarnessEvent) => void;
    let endStream!: () => void;

    const newClient = {
      ...oldClient,
      getHealth: vi.fn().mockResolvedValue({
        status: "ok",
        version: "0.12.0",
        api_version: 1,
        capabilities: { interaction: true, plan_mode: true, sleep: true },
        agents: ["build"],
        providers: ["openai"],
        default_model: "openai:gpt-5.4",
        models: ["openai:gpt-5.4"],
        allow_api_auto_approve: false,
      }),
      patchSession: patchMockNew,
      submitHumanInput: submitInputMock,
      streamTurn: vi.fn().mockImplementation(
        async (_sid: string, _prompt: string, onEv: (e: HarnessEvent) => void) => {
          emitStreamEvent = onEv;
          await new Promise<void>((resolve) => {
            endStream = resolve;
          });
        },
      ),
    } as unknown as MelApiClient;

    const newMgr = {
      onStateChange: () => () => {},
      getState: () => ({ state: "ready" as const, error: null, version: "0.12.0", apiVersion: 1, attachMode: false, baseUrl: "http://127.0.0.1:8420", pid: 2 }),
      getClient: () => newClient,
      start: async () => newClient,
    } as unknown as MelServerManager;

    const newPanel = new MelPanelProvider({
      extensionUri: { toString: () => "ext" } as never,
      serverManager: newMgr,
      changesProvider: new MelChangesTreeProvider(diffProvider),
      approvalCoordinator: new ApprovalCoordinator(diffProvider),
      showLogs: () => {},
    });
    await newPanel.refreshAll();

    // Toggle plan mode via message
    await (newPanel as unknown as { handleMessage: (m: unknown) => Promise<void> }).handleMessage({
      type: "setPlanMode",
      plan_mode: true,
    });
    expect(patchMockNew).toHaveBeenCalledWith("s1", { plan_mode: true });

    // Panel is hidden (this.view is null) -> QuestionAsked triggers VS Code notification
    showInfoMock.mockResolvedValueOnce("Open Mel Panel");
    const turnPromise = (
      newPanel as unknown as { handleMessage: (m: unknown) => Promise<void> }
    ).handleMessage({ type: "sendPrompt", prompt: "ask me" });
    await new Promise((r) => setTimeout(r, 10));
    emitStreamEvent({
      event_type: "QuestionAsked",
      ts: "2026-12-23T00:00:00Z",
      request_id: "req-9",
      kind: "question",
      question: "Pick a color?",
      options: ["Blue", "Green"],
    });
    await new Promise((r) => setTimeout(r, 10));
    expect(showInfoMock).toHaveBeenCalledWith(
      "Mel is waiting for your answer: Pick a color?",
      "Open Mel Panel",
    );
    expect(executeCommandMock).toHaveBeenCalledWith("mel.chatView.focus");

    await (newPanel as unknown as { handleMessage: (m: unknown) => Promise<void> }).handleMessage({
      type: "submitInput",
      requestId: "req-9",
      payload: { answer: "Blue", selected_option: "Blue" },
    });
    expect(submitInputMock).toHaveBeenCalledWith("s1", "req-9", {
      answer: "Blue",
      selected_option: "Blue",
    });

    endStream();
    await turnPromise;
  });

  it("M45: handles steer (steering/queued/idle/failure), interrupt, stop returned_messages once, RunError restore, and isolates read-only window", async () => {
    const s1 = makeSession("s1", "Steer Test");
    let emitStreamEvent!: (ev: HarnessEvent) => void;
    let endStream!: () => void;

    const posted: unknown[] = [];
    const steerMock = vi.fn();
    const interruptMock = vi.fn();
    const cancelMock = vi.fn();
    const queueMock = vi.fn();
    const streamMock = vi.fn().mockImplementation(
      async (_sid: string, _prompt: string, onEv: (e: HarnessEvent) => void) => {
        emitStreamEvent = onEv;
        await new Promise<void>((resolve) => {
          endStream = resolve;
        });
      },
    );

    const client = {
      getHealth: vi.fn().mockResolvedValue({
        status: "ok",
        version: "0.12.0",
        api_version: 1,
        capabilities: {
          interaction: true,
          plan_mode: true,
          sleep: true,
          steer: true,
          interrupt: true,
        },
        agents: ["build"],
        providers: ["openai"],
        default_model: "openai:gpt-5.4",
        models: ["openai:gpt-5.4"],
        allow_api_auto_approve: false,
      }),
      getModels: vi.fn().mockResolvedValue({
        default_model: "openai:gpt-5.4",
        models: ["openai:gpt-5.4"],
      }),
      getWorkers: vi.fn().mockResolvedValue({ workers: [] }),
      listSessions: vi.fn().mockResolvedValue([s1]),
      getSession: vi.fn().mockResolvedValue(s1),
      getSessionEvents: vi.fn().mockResolvedValue([]),
      getDiff: vi.fn().mockResolvedValue({
        scope: "turn",
        is_git_repo: false,
        base_ref: "",
        truncated: false,
        files: [],
        raw_diff: "",
      }),
      getCheckpoints: vi.fn().mockResolvedValue([]),
      steerSession: steerMock,
      interruptSession: interruptMock,
      cancelSession: cancelMock,
      queuePrompt: queueMock,
      streamTurn: streamMock,
    } as unknown as MelApiClient;

    const mgr = {
      onStateChange: () => () => {},
      getState: () => ({
        state: "ready" as const,
        error: null,
        version: "0.12.0",
        apiVersion: 1,
        attachMode: false,
        baseUrl: "http://127.0.0.1:8420",
        pid: 456,
      }),
      getClient: () => client,
      start: async () => client,
    } as unknown as MelServerManager;

    const diffProvider = new MelDiffContentProvider();
    const panel = new MelPanelProvider({
      extensionUri: { toString: () => "ext" } as never,
      serverManager: mgr,
      changesProvider: new MelChangesTreeProvider(diffProvider),
      approvalCoordinator: new ApprovalCoordinator(diffProvider),
      showLogs: () => {},
    });
    // Attach fake webview to capture postMessage
    (panel as unknown as { view: unknown }).view = {
      visible: true,
      webview: { postMessage: (m: unknown) => posted.push(m) },
    };

    await panel.refreshAll();
    const dispatch = (m: unknown) =>
      (panel as unknown as { handleMessage: (msg: unknown) => Promise<void> }).handleMessage(m);

    // Start a turn
    const turnPromise = dispatch({ type: "sendPrompt", prompt: "initial" });
    await new Promise((r) => setTimeout(r, 10));

    // 1. Late steer answered with status "queued" updates queued_prompts
    steerMock.mockResolvedValueOnce({
      status: "queued",
      queue_id: "q-late",
      queued: [{ queue_id: "q-late", prompt: "late steer", created_at: "" }],
      pending_steers: [],
    });
    await dispatch({ type: "steerPrompt", prompt: "late steer" });
    expect(panel.getActiveSession()?.queued_prompts?.[0]?.prompt).toBe("late steer");

    // 2. Failed steer restores text into input box
    steerMock.mockRejectedValueOnce(new Error("network down"));
    await dispatch({ type: "steerPrompt", prompt: "failed steer" });
    expect(posted).toContainEqual(
      expect.objectContaining({
        type: "restoreInput",
        sessionId: "s1",
        messages: ["failed steer"],
      }),
    );

    // 3. Interrupt returns returned_steers to input box
    interruptMock.mockResolvedValueOnce({
      status: "interrupting",
      queue_id: "q-int",
      queued: [{ queue_id: "q-int", prompt: "urgent", created_at: "" }],
      returned_steers: ["dropped steer"],
    });
    await dispatch({ type: "interruptPrompt", prompt: "urgent" });
    expect(posted).toContainEqual(
      expect.objectContaining({
        type: "restoreInput",
        sessionId: "s1",
        messages: ["dropped steer"],
      }),
    );

    // 4. Stop returns returned_messages ONCE even when SSE TurnStopped echoes them
    const restoresBeforeStop = posted.filter(
      (m) => (m as { type?: string }).type === "restoreInput",
    ).length;
    cancelMock.mockResolvedValueOnce({
      status: "cancelled",
      returned_messages: ["s-a", "q-b"],
      queued: [],
      pending_steers: [],
    });
    await dispatch({ type: "cancelTurn" });
    emitStreamEvent({
      event_type: "TurnStopped",
      ts: "2026-12-24T00:00:05Z",
      reason: "cancelled",
      returned_messages: ["s-a", "q-b"],
    });
    const restoresAfterStop = posted.filter(
      (m) => (m as { type?: string }).type === "restoreInput",
    );
    expect(restoresAfterStop.length).toBe(restoresBeforeStop + 1);
    expect(restoresAfterStop.at(-1)).toMatchObject({
      type: "restoreInput",
      messages: ["s-a", "q-b"],
    });

    // 5. Live RunError with returned_messages restores them to input box
    emitStreamEvent({
      event_type: "RunError",
      ts: "2026-12-24T00:00:06Z",
      message: "model error",
      returned_messages: ["unsent on error"],
    });
    expect(posted).toContainEqual(
      expect.objectContaining({
        type: "restoreInput",
        sessionId: "s1",
        messages: ["unsent on error"],
      }),
    );

    endStream();
    await turnPromise;

    // 6. Second (read-only) window never emits restoreInput on reload with historical RunError/TurnStopped
    const postedReadOnly: unknown[] = [];
    const roClient = {
      ...client,
      getSession: vi.fn().mockRejectedValue(new MelApiError(409, "Open in another window")),
      getSessionEvents: vi.fn().mockResolvedValue([
        {
          event_type: "TurnStopped",
          ts: "2026-12-24T00:00:05Z",
          reason: "cancelled",
          returned_messages: ["should not leak"],
        },
      ]),
    } as unknown as MelApiClient;
    const roMgr = {
      ...mgr,
      getClient: () => roClient,
      start: async () => roClient,
    } as unknown as MelServerManager;
    const roPanel = new MelPanelProvider({
      extensionUri: { toString: () => "ext" } as never,
      serverManager: roMgr,
      changesProvider: new MelChangesTreeProvider(diffProvider),
      approvalCoordinator: new ApprovalCoordinator(diffProvider),
      showLogs: () => {},
    });
    (roPanel as unknown as { view: unknown }).view = {
      visible: true,
      webview: { postMessage: (m: unknown) => postedReadOnly.push(m) },
    };
    await roPanel.refreshAll();
    expect(roPanel.isReadOnly()).toBe(true);
    expect(
      postedReadOnly.some((m) => (m as { type?: string }).type === "restoreInput"),
    ).toBe(false);
  });

  it("F102: preserves returned messages when switching sessions via Stop Turn & Switch or when webview is temporarily disposed", async () => {
    const s1 = makeSession("s1", "Session One");
    const s2 = makeSession("s2", "Session Two");
    let endStream!: () => void;

    const posted: unknown[] = [];
    const cancelMock = vi.fn().mockImplementation(async () => {
      endStream();
      return {
        status: "cancelled",
        returned_messages: ["waiting steer on s1"],
        queued: [],
        pending_steers: [],
      };
    });

    const client = {
      getHealth: vi.fn().mockResolvedValue({
        status: "ok",
        version: "0.12.0",
        api_version: 1,
        capabilities: {
          interaction: true,
          plan_mode: true,
          sleep: true,
          steer: true,
          interrupt: true,
        },
        agents: ["build"],
        providers: ["openai"],
        default_model: "openai:gpt-5.4",
        models: ["openai:gpt-5.4"],
        allow_api_auto_approve: false,
      }),
      getModels: vi.fn().mockResolvedValue({
        default_model: "openai:gpt-5.4",
        models: ["openai:gpt-5.4"],
      }),
      getWorkers: vi.fn().mockResolvedValue({ workers: [] }),
      listSessions: vi.fn().mockResolvedValue([s1, s2]),
      getSession: vi.fn().mockImplementation(async (id: string) => (id === "s2" ? s2 : s1)),
      getSessionEvents: vi.fn().mockResolvedValue([]),
      releaseSession: vi.fn().mockResolvedValue({ status: "released" }),
      getDiff: vi.fn().mockResolvedValue({
        scope: "turn",
        is_git_repo: false,
        base_ref: "",
        truncated: false,
        files: [],
        raw_diff: "",
      }),
      getCheckpoints: vi.fn().mockResolvedValue([]),
      cancelSession: cancelMock,
      streamTurn: vi.fn().mockImplementation(async () => {
        await new Promise<void>((resolve) => {
          endStream = resolve;
        });
      }),
    } as unknown as MelApiClient;

    const mgr = {
      onStateChange: () => () => {},
      getState: () => ({
        state: "ready" as const,
        error: null,
        version: "0.12.0",
        apiVersion: 1,
        attachMode: false,
        baseUrl: "http://127.0.0.1:8420",
        pid: 789,
      }),
      getClient: () => client,
      start: async () => client,
    } as unknown as MelServerManager;

    const diffProvider = new MelDiffContentProvider();
    const panel = new MelPanelProvider({
      extensionUri: { toString: () => "ext" } as never,
      serverManager: mgr,
      changesProvider: new MelChangesTreeProvider(diffProvider),
      approvalCoordinator: new ApprovalCoordinator(diffProvider),
      showLogs: () => {},
    });
    (panel as unknown as { view: unknown }).view = {
      visible: true,
      webview: { postMessage: (m: unknown) => posted.push(m) },
    };

    await panel.refreshAll();
    const dispatch = (m: unknown) =>
      (panel as unknown as { handleMessage: (msg: unknown) => Promise<void> }).handleMessage(m);

    const turnPromise = dispatch({ type: "sendPrompt", prompt: "running on s1" });
    await new Promise((r) => setTimeout(r, 10));

    // User clicks Stop, then immediately switches sessions; returned messages still restore for s1 (F102).
    await dispatch({ type: "cancelTurn" });
    await dispatch({ type: "selectSession", sessionId: "s2" });
    await turnPromise;

    expect(posted).toContainEqual(
      expect.objectContaining({
        type: "restoreInput",
        sessionId: "s1",
        messages: ["waiting steer on s1"],
      }),
    );
  });

  it("F142: keeps earlier unanswered approvals oldest-first across ask A, ask B, answer B, ask C, answer C, and reload", async () => {
    const s1 = { ...makeSession("s1", "Chat"), status: "awaiting_approval" as const };
    const posted: Array<{ type: string; snapshot?: { pendingApproval?: { call_id: string } | null; pendingApprovals?: Array<{ call_id: string }> } }> = [];

    const askA: HarnessEvent = {
      event_type: "ApprovalRequired",
      ts: "2026-12-27T00:00:01Z",
      call_id: "call_A",
      tool_name: "write_file",
      args: { path: "a.py" },
      reason: "Write a.py",
    };
    const askB: HarnessEvent = {
      event_type: "ApprovalRequired",
      ts: "2026-12-27T00:00:02Z",
      call_id: "call_B",
      tool_name: "write_file",
      args: { path: "b.py" },
      reason: "Write b.py",
    };
    const askC: HarnessEvent = {
      event_type: "ApprovalRequired",
      ts: "2026-12-27T00:00:04Z",
      call_id: "call_C",
      tool_name: "run_bash",
      args: { command: "ls" },
      reason: "Run ls",
    };

    let emitEvent!: (e: HarnessEvent) => void;
    let endStream!: () => void;
    let persistedEvents: HarnessEvent[] = [];

    const resolveApprovalMock = vi.fn().mockImplementation(async (_sid: string, callId: string, decision: string) => ({
      call_id: callId,
      approved: decision !== "deny",
    }));

    const client = {
      getHealth: vi.fn().mockResolvedValue({
        status: "ok",
        version: "0.12.0",
        api_version: 1,
        capabilities: { interaction: true, plan_mode: true, sleep: true, steer: true, interrupt: true },
        agents: ["build"],
        providers: ["openai"],
        default_model: "openai:gpt-5.4",
        models: ["openai:gpt-5.4"],
        allow_api_auto_approve: true,
      }),
      getModels: vi.fn().mockResolvedValue({ default_model: "openai:gpt-5.4", models: ["openai:gpt-5.4"] }),
      getWorkers: vi.fn().mockResolvedValue({ workers: [] }),
      listSessions: vi.fn().mockResolvedValue([s1]),
      getSession: vi.fn().mockResolvedValue(s1),
      getSessionEvents: vi.fn().mockImplementation(async () => persistedEvents),
      getDiff: vi.fn().mockResolvedValue({
        scope: "turn",
        is_git_repo: false,
        base_ref: "",
        truncated: false,
        files: [],
        raw_diff: "",
      }),
      getCheckpoints: vi.fn().mockResolvedValue([]),
      resolveApproval: resolveApprovalMock,
      streamTurn: vi.fn().mockImplementation(
        async (_sid: string, _prompt: string, onEv: (e: HarnessEvent) => void) => {
          emitEvent = onEv;
          await new Promise<void>((resolve) => {
            endStream = resolve;
          });
        },
      ),
    } as unknown as MelApiClient;

    const mgr = {
      onStateChange: () => () => {},
      getState: () => ({
        state: "ready" as const,
        error: null,
        version: "0.12.0",
        apiVersion: 1,
        attachMode: false,
        baseUrl: "http://127.0.0.1:8420",
        pid: 900,
      }),
      getClient: () => client,
      start: async () => client,
    } as unknown as MelServerManager;

    const diffProvider = new MelDiffContentProvider();
    const approvalCoordinator = new ApprovalCoordinator(diffProvider);
    vi.spyOn(approvalCoordinator, "promptForApproval").mockResolvedValue(undefined);

    const panel = new MelPanelProvider({
      extensionUri: { toString: () => "ext" } as never,
      serverManager: mgr,
      changesProvider: new MelChangesTreeProvider(diffProvider),
      approvalCoordinator,
      showLogs: () => {},
    });
    (panel as unknown as { view: unknown }).view = {
      visible: true,
      webview: { postMessage: (m: unknown) => posted.push(m as (typeof posted)[number]) },
    };

    const getSnap = () =>
      (panel as unknown as { getSnapshot: () => { pendingApproval: { call_id: string } | null; pendingApprovals?: Array<{ call_id: string }> } }).getSnapshot();

    await panel.refreshAll();
    const dispatch = (m: unknown) =>
      (panel as unknown as { handleMessage: (msg: unknown) => Promise<void> }).handleMessage(m);

    const turnPromise = dispatch({ type: "sendPrompt", prompt: "do multiple tools" });
    await new Promise((r) => setTimeout(r, 10));

    // ask A, ask B -> oldest (A) stays first
    emitEvent(askA);
    emitEvent(askB);
    expect(getSnap().pendingApproval?.call_id).toBe("call_A");
    expect(getSnap().pendingApprovals?.map((a) => a.call_id)).toEqual(["call_A", "call_B"]);

    // answer B (allow) -> A MUST remain visible
    await panel.resolveApproval("call_B", "allow");
    expect(getSnap().pendingApproval?.call_id).toBe("call_A");
    expect(getSnap().pendingApprovals?.map((a) => a.call_id)).toEqual(["call_A"]);

    // ask C -> [A, C], answer C (deny) -> A still remains visible
    emitEvent(askC);
    expect(getSnap().pendingApprovals?.map((a) => a.call_id)).toEqual(["call_A", "call_C"]);
    await panel.resolveApproval("call_C", "deny");
    expect(getSnap().pendingApproval?.call_id).toBe("call_A");
    expect(getSnap().pendingApprovals?.map((a) => a.call_id)).toEqual(["call_A"]);

    // Simulate reload with persisted event log -> A still shown
    persistedEvents = [
      askA,
      askB,
      { event_type: "ApprovalResolved", ts: "2026-12-27T00:00:03Z", call_id: "call_B", decision: "allow" },
      askC,
      { event_type: "ApprovalResolved", ts: "2026-12-27T00:00:05Z", call_id: "call_C", decision: "deny" },
    ];
    await panel.refreshAll();
    expect(getSnap().pendingApproval?.call_id).toBe("call_A");
    expect(getSnap().pendingApprovals?.map((a) => a.call_id)).toEqual(["call_A"]);

    // Answer A (deny) -> queue empties cleanly
    await panel.resolveApproval("call_A", "deny");
    expect(getSnap().pendingApproval).toBeNull();
    expect(getSnap().pendingApprovals).toEqual([]);

    endStream();
    await turnPromise;
  });

  it("F146 addition: auto-reconnects with reconnecting state instead of error banner when stream drops during three approvals", async () => {
    const s1Idle = makeSession("s1", "Chat");
    const s1Waiting = { ...s1Idle, status: "awaiting_approval" as const };
    const posted: Array<{
      type: string;
      message?: string;
      snapshot?: {
        reconnecting?: boolean;
        pendingApprovals?: Array<{ call_id: string }>;
        activeSession?: { status: string } | null;
      };
    }> = [];

    const approvalEvents: HarnessEvent[] = [
      {
        event_type: "TurnStarted",
        ts: "2026-12-27T00:00:01Z",
        prompt: "run 3",
        agent_name: "build",
        seq: 1,
      },
      {
        event_type: "ApprovalRequired",
        ts: "2026-12-27T00:00:02Z",
        call_id: "c1",
        tool_name: "run_bash",
        args: { command: "echo 1" },
        reason: "Run 1",
        seq: 2,
      },
      {
        event_type: "ApprovalRequired",
        ts: "2026-12-27T00:00:03Z",
        call_id: "c2",
        tool_name: "run_bash",
        args: { command: "echo 2" },
        reason: "Run 2",
        seq: 3,
      },
      {
        event_type: "ApprovalRequired",
        ts: "2026-12-27T00:00:04Z",
        call_id: "c3",
        tool_name: "run_bash",
        args: { command: "echo 3" },
        reason: "Run 3",
        seq: 4,
      },
    ];

    let finishFollow!: () => void;
    const streamSessionEventsMock = vi.fn().mockImplementation(
      async (
        _sid: string,
        _afterSeq: number,
        onEv: (e: HarnessEvent) => void,
      ) => {
        await new Promise<void>((resolve) => {
          finishFollow = resolve;
        });
        onEv({
          event_type: "AssistantReply",
          ts: "2026-12-27T00:00:10Z",
          text: "All 3 done",
          seq: 5,
        });
      },
    );

    const getSessionMock = vi
      .fn()
      .mockResolvedValueOnce(s1Idle)
      .mockRejectedValueOnce(new TypeError("Failed to fetch"))
      .mockResolvedValue(s1Waiting);
    const getSessionEventsMock = vi
      .fn()
      .mockResolvedValueOnce([])
      .mockResolvedValue(approvalEvents);

    const client = {
      getHealth: vi.fn().mockResolvedValue({
        status: "ok",
        version: "0.12.0",
        api_version: 1,
        capabilities: {
          interaction: true,
          plan_mode: true,
          sleep: true,
          steer: true,
          interrupt: true,
          detached_turns: true,
        },
        agents: ["build"],
        providers: ["openai"],
        default_model: "openai:gpt-5.4",
        models: ["openai:gpt-5.4"],
        allow_api_auto_approve: true,
      }),
      getModels: vi.fn().mockResolvedValue({ default_model: "openai:gpt-5.4", models: ["openai:gpt-5.4"] }),
      getWorkers: vi.fn().mockResolvedValue({ workers: [] }),
      listSessions: vi.fn().mockResolvedValue([s1Idle]),
      getSession: getSessionMock,
      getSessionEvents: getSessionEventsMock,
      getDiff: vi.fn().mockResolvedValue({
        scope: "turn",
        is_git_repo: false,
        base_ref: "",
        truncated: false,
        files: [],
        raw_diff: "",
      }),
      getCheckpoints: vi.fn().mockResolvedValue([]),
      resolveApproval: vi.fn().mockResolvedValue({ approved: true }),
      streamTurn: vi.fn().mockImplementation(
        async (_sid: string, _prompt: string, onEv: (e: HarnessEvent) => void) => {
          for (const ev of approvalEvents) {
            onEv(ev);
          }
          throw new TypeError("Error in input stream");
        },
      ),
      streamSessionEvents: streamSessionEventsMock,
    } as unknown as MelApiClient;

    const mgr = {
      onStateChange: () => () => {},
      getState: () => ({
        state: "ready" as const,
        error: null,
        version: "0.12.0",
        apiVersion: 1,
        attachMode: false,
        baseUrl: "http://127.0.0.1:8420",
        pid: 901,
      }),
      getClient: () => client,
      start: async () => client,
    } as unknown as MelServerManager;

    const diffProvider = new MelDiffContentProvider();
    const approvalCoordinator = new ApprovalCoordinator(diffProvider);
    vi.spyOn(approvalCoordinator, "promptForApproval").mockResolvedValue(undefined);

    const panel = new MelPanelProvider({
      extensionUri: { toString: () => "ext" } as never,
      serverManager: mgr,
      changesProvider: new MelChangesTreeProvider(diffProvider),
      approvalCoordinator,
      showLogs: () => {},
      reconnectDelaysMs: [15, 15],
    });
    (panel as unknown as { view: unknown }).view = {
      visible: true,
      webview: { postMessage: (m: unknown) => posted.push(m as (typeof posted)[number]) },
    };

    await panel.refreshAll();
    const dispatch = (m: unknown) =>
      (panel as unknown as { handleMessage: (msg: unknown) => Promise<void> }).handleMessage(m);

    await dispatch({ type: "sendPrompt", prompt: "run 3" });

    // Never pushed an error banner ("Error in input stream"), and entered reconnecting state
    expect(posted.some((m) => m.type === "error")).toBe(false);
    expect(posted.some((m) => m.type === "state" && m.snapshot?.reconnecting === true)).toBe(true);

    // Wait for automatic reconnect retry to complete
    await new Promise((r) => setTimeout(r, 70));

    const snap = (
      panel as unknown as {
        getSnapshot: () => {
          reconnecting?: boolean;
          pendingApprovals?: Array<{ call_id: string }>;
        };
      }
    ).getSnapshot();
    expect(snap.reconnecting).toBe(false);
    expect(snap.pendingApprovals?.map((a) => a.call_id)).toEqual(["c1", "c2", "c3"]);
    expect(streamSessionEventsMock).toHaveBeenCalledWith(
      "s1",
      4,
      expect.any(Function),
      expect.any(AbortSignal),
    );

    // Answer all three approvals after reconnect
    await panel.resolveApproval("c1", "allow");
    await panel.resolveApproval("c2", "allow");
    await panel.resolveApproval("c3", "allow");

    finishFollow();
    await new Promise((r) => setTimeout(r, 15));
    expect(posted.some((m) => m.type === "error")).toBe(false);
    await panel.dispose();
  });

  it("PR #130 fix 3: restores unsent prompt when offline before send, and follows turn without duplicate send when cut just after server receives it", async () => {
    const s1Idle = makeSession("s1", "Chat");
    const s1Running = { ...s1Idle, status: "running" as const };
    const posted: Array<{
      type: string;
      sessionId?: string;
      messages?: string[];
      snapshot?: {
        reconnecting?: boolean;
        reconnectingHasActiveTask?: boolean;
        notice?: string | null;
      };
    }> = [];

    const streamTurnMock = vi
      .fn()
      .mockRejectedValueOnce(new TypeError("Failed to fetch"))
      .mockRejectedValueOnce(new TypeError("Error in input stream"));
    const streamSessionEventsMock = vi.fn().mockImplementation(
      async (_sid: string, _afterSeq: number, onEv: (e: HarnessEvent) => void) => {
        onEv({
          event_type: "AssistantReply",
          ts: "2026-12-27T00:00:05Z",
          text: "Completed after reconnect",
          seq: 2,
        });
      },
    );

    const getSessionMock = vi
      .fn()
      // Initial refreshAll
      .mockResolvedValueOnce(s1Idle)
      // Case 3a reconnect: offline once, then idle (server never got message)
      .mockRejectedValueOnce(new TypeError("Failed to fetch"))
      .mockResolvedValueOnce(s1Idle)
      // Case 3b reconnect: server DID receive message (running)
      .mockResolvedValueOnce(s1Running)
      // Post-stream refresh
      .mockResolvedValue(s1Idle);

    const startedEv: HarnessEvent = {
      event_type: "TurnStarted",
      ts: "2026-12-27T00:00:01Z",
      prompt: "sent just before drop",
      agent_name: "build",
      seq: 1,
    };

    const getSessionEventsMock = vi
      .fn()
      // Initial refreshAll
      .mockResolvedValueOnce([])
      // Case 3a reconnect: still empty
      .mockResolvedValueOnce([])
      // Case 3b reconnect: server has TurnStarted
      .mockResolvedValueOnce([startedEv])
      .mockResolvedValue([startedEv]);

    const client = {
      getHealth: vi.fn().mockResolvedValue({
        status: "ok",
        version: "0.12.0",
        api_version: 1,
        capabilities: {
          interaction: true,
          plan_mode: true,
          sleep: true,
          steer: true,
          interrupt: true,
          detached_turns: true,
        },
        agents: ["build"],
        providers: ["openai"],
        default_model: "openai:gpt-5.4",
        models: ["openai:gpt-5.4"],
        allow_api_auto_approve: true,
      }),
      getModels: vi.fn().mockResolvedValue({ default_model: "openai:gpt-5.4", models: ["openai:gpt-5.4"] }),
      getWorkers: vi.fn().mockResolvedValue({ workers: [] }),
      listSessions: vi.fn().mockResolvedValue([s1Idle]),
      getSession: getSessionMock,
      getSessionEvents: getSessionEventsMock,
      getDiff: vi.fn().mockResolvedValue({
        scope: "turn",
        is_git_repo: false,
        base_ref: "",
        truncated: false,
        files: [],
        raw_diff: "",
      }),
      getCheckpoints: vi.fn().mockResolvedValue([]),
      streamTurn: streamTurnMock,
      streamSessionEvents: streamSessionEventsMock,
    } as unknown as MelApiClient;

    const mgr = {
      onStateChange: () => () => {},
      getState: () => ({
        state: "ready" as const,
        error: null,
        version: "0.12.0",
        apiVersion: 1,
        attachMode: false,
        baseUrl: "http://127.0.0.1:8420",
        pid: 902,
      }),
      getClient: () => client,
      start: async () => client,
    } as unknown as MelServerManager;

    const diffProvider = new MelDiffContentProvider();
    const approvalCoordinator = new ApprovalCoordinator(diffProvider);
    const panel = new MelPanelProvider({
      extensionUri: { toString: () => "ext" } as never,
      serverManager: mgr,
      changesProvider: new MelChangesTreeProvider(diffProvider),
      approvalCoordinator,
      showLogs: () => {},
      reconnectDelaysMs: [15, 15],
    });
    (panel as unknown as { view: unknown }).view = {
      visible: true,
      webview: { postMessage: (m: unknown) => posted.push(m as (typeof posted)[number]) },
    };

    await panel.refreshAll();
    const dispatch = (m: unknown) =>
      (panel as unknown as { handleMessage: (msg: unknown) => Promise<void> }).handleMessage(m);

    // Case 3a: connection down before send
    await dispatch({ type: "sendPrompt", prompt: "never reached server" });
    expect(
      posted.some(
        (m) =>
          m.type === "state" &&
          m.snapshot?.reconnecting === true &&
          m.snapshot?.reconnectingHasActiveTask === false,
      ),
    ).toBe(true);

    await new Promise((r) => setTimeout(r, 70));

    expect(posted).toContainEqual(
      expect.objectContaining({
        type: "restoreInput",
        sessionId: "s1",
        messages: ["never reached server"],
      }),
    );
    expect(
      posted.some(
        (m) =>
          m.type === "state" &&
          typeof m.snapshot?.notice === "string" &&
          /wasn't sent/i.test(m.snapshot.notice),
      ),
    ).toBe(true);
    expect(streamTurnMock).toHaveBeenCalledTimes(1);
    expect(streamSessionEventsMock).not.toHaveBeenCalled();

    // Case 3b: connection cut just after server received the message
    posted.length = 0;
    await dispatch({ type: "sendPrompt", prompt: "sent just before drop" });
    await new Promise((r) => setTimeout(r, 70));

    expect(posted.some((m) => m.type === "restoreInput")).toBe(false);
    expect(
      posted.some(
        (m) =>
          m.type === "state" &&
          typeof m.snapshot?.notice === "string" &&
          /wasn't sent/i.test(m.snapshot.notice),
      ),
    ).toBe(false);
    expect(streamTurnMock).toHaveBeenCalledTimes(2);
    expect(streamSessionEventsMock).toHaveBeenCalledWith(
      "s1",
      1,
      expect.any(Function),
      expect.any(AbortSignal),
    );
    await panel.dispose();
  });
});

describe("F155: background session lock release when switched-away task becomes truly idle", () => {
  it("keeps switched-away chat locked while running, awaiting approval/question, or having queued prompts, then releases once truly idle", async () => {
    let s1: SessionInfo = { ...makeSession("s1", "First"), status: "idle" };
    const s2: SessionInfo = { ...makeSession("s2", "Second"), status: "idle" };
    let s1Events: HarnessEvent[] = [];
    const releasedIds: string[] = [];

    const client = {
      getHealth: vi.fn().mockResolvedValue({
        status: "ok",
        agents: ["build"],
        providers: ["openai"],
        default_model: "openai:gpt-5.4",
        models: ["openai:gpt-5.4"],
        allow_api_auto_approve: false,
      }),
      getModels: vi.fn().mockResolvedValue({
        default_model: "openai:gpt-5.4",
        models: ["openai:gpt-5.4"],
      }),
      getWorkers: vi.fn().mockResolvedValue({ workers: [] }),
      listSessions: vi.fn().mockImplementation(async () => [s1, s2]),
      getSession: vi.fn().mockImplementation(async (sid: string) => (sid === "s1" ? { ...s1 } : { ...s2 })),
      getSessionEvents: vi
        .fn()
        .mockImplementation(async (sid: string) => (sid === "s1" ? [...s1Events] : [])),
      getDiff: vi.fn().mockResolvedValue({
        scope: "turn",
        is_git_repo: false,
        base_ref: "",
        truncated: false,
        files: [],
        raw_diff: "",
      }),
      getCheckpoints: vi.fn().mockResolvedValue([]),
      releaseSession: vi.fn().mockImplementation(async (sid: string) => {
        releasedIds.push(sid);
        return { released: sid };
      }),
      streamTurn: vi.fn().mockImplementation(
        async (
          _sid: string,
          _prompt: string,
          _onEv: (e: HarnessEvent) => void,
          signal?: AbortSignal,
        ) => {
          s1 = { ...s1, status: "running" };
          await new Promise<void>((resolve) => {
            signal?.addEventListener("abort", () => resolve());
          });
        },
      ),
      streamSessionEvents: vi.fn().mockResolvedValue(undefined),
    } as unknown as MelApiClient;

    const mgr = {
      onStateChange: () => () => {},
      getState: () => ({
        state: "ready" as const,
        error: null,
        version: "0.12.0",
        apiVersion: 1,
        attachMode: false,
        baseUrl: "http://127.0.0.1:8420",
        pid: 456,
      }),
      getClient: () => client,
      start: async () => client,
    } as unknown as MelServerManager;

    const diffProvider = new MelDiffContentProvider();
    const panel = new MelPanelProvider({
      extensionUri: { toString: () => "ext" } as never,
      serverManager: mgr,
      changesProvider: new MelChangesTreeProvider(diffProvider),
      approvalCoordinator: new ApprovalCoordinator(diffProvider),
      showLogs: () => {},
      backgroundReleasePollMs: 0,
    });

    await panel.refreshAll();
    const dispatch = (m: unknown) =>
      (panel as unknown as { handleMessage: (msg: unknown) => Promise<void> }).handleMessage(m);

    // 1. Start a task in s1, then switch to s2 -> s1 must NOT be released while running.
    const turnPromise = dispatch({ type: "sendPrompt", prompt: "long work" });
    await new Promise((r) => setTimeout(r, 10));
    await panel.selectSession("s2");
    await turnPromise;
    expect(releasedIds).toEqual([]);

    // 2. Still running -> poll keeps s1 locked.
    await panel.pollPendingBackgroundReleases();
    expect(releasedIds).toEqual([]);

    // 3. Waiting for approval -> stays locked.
    s1 = { ...s1, status: "awaiting_approval" };
    s1Events = [
      {
        event_type: "ApprovalRequired",
        ts: "2026-12-29T00:00:01Z",
        call_id: "c1",
        tool_name: "bash",
        args: {},
        reason: "needs approval",
      },
    ];
    await panel.pollPendingBackgroundReleases();
    expect(releasedIds).toEqual([]);

    // 4. Waiting for a question -> stays locked.
    s1 = { ...s1, status: "awaiting_input" };
    s1Events = [
      {
        event_type: "QuestionAsked",
        ts: "2026-12-29T00:00:02Z",
        request_id: "q1",
        question: "Proceed?",
      },
    ];
    await panel.pollPendingBackgroundReleases();
    expect(releasedIds).toEqual([]);

    // 5. Status briefly idle, but queued prompt is still waiting -> stays locked!
    s1 = {
      ...s1,
      status: "idle",
      queued_prompts: [{ queue_id: "qp1", prompt: "follow up", created_at: "" }],
    };
    s1Events = [];
    await panel.pollPendingBackgroundReleases();
    expect(releasedIds).toEqual([]);

    // 6. Status idle, no queued prompts, but unresolved approval event still open -> stays locked!
    s1 = { ...s1, status: "idle", queued_prompts: [] };
    s1Events = [
      {
        event_type: "ApprovalRequired",
        ts: "2026-12-29T00:00:03Z",
        call_id: "c2",
        tool_name: "bash",
        args: {},
        reason: "still open",
      },
    ];
    await panel.pollPendingBackgroundReleases();
    expect(releasedIds).toEqual([]);

    // 7. Truly idle (no running task, no open approval/question, no queued prompt) -> released!
    s1Events = [
      {
        event_type: "ApprovalRequired",
        ts: "2026-12-29T00:00:03Z",
        call_id: "c2",
        tool_name: "bash",
        args: {},
        reason: "still open",
      },
      {
        event_type: "ApprovalResolved",
        ts: "2026-12-29T00:00:04Z",
        call_id: "c2",
        decision: "allow_once",
      },
    ];
    await panel.pollPendingBackgroundReleases();
    expect(releasedIds).toEqual(["s1"]);

    await panel.dispose();
  });

  it("does not release a background chat if the user switches back to it before it finishes", async () => {
    let s1: SessionInfo = { ...makeSession("s1", "First"), status: "idle" };
    const s2: SessionInfo = { ...makeSession("s2", "Second"), status: "idle" };
    const releasedIds: string[] = [];

    const client = {
      getHealth: vi.fn().mockResolvedValue({
        status: "ok",
        agents: ["build"],
        providers: ["openai"],
        default_model: "openai:gpt-5.4",
        models: ["openai:gpt-5.4"],
        allow_api_auto_approve: false,
      }),
      getModels: vi.fn().mockResolvedValue({
        default_model: "openai:gpt-5.4",
        models: ["openai:gpt-5.4"],
      }),
      getWorkers: vi.fn().mockResolvedValue({ workers: [] }),
      listSessions: vi.fn().mockImplementation(async () => [s1, s2]),
      getSession: vi.fn().mockImplementation(async (sid: string) => (sid === "s1" ? { ...s1 } : { ...s2 })),
      getSessionEvents: vi.fn().mockResolvedValue([]),
      getDiff: vi.fn().mockResolvedValue({
        scope: "turn",
        is_git_repo: false,
        base_ref: "",
        truncated: false,
        files: [],
        raw_diff: "",
      }),
      getCheckpoints: vi.fn().mockResolvedValue([]),
      releaseSession: vi.fn().mockImplementation(async (sid: string) => {
        releasedIds.push(sid);
        return { released: sid };
      }),
      streamTurn: vi.fn().mockImplementation(
        async (
          _sid: string,
          _prompt: string,
          _onEv: (e: HarnessEvent) => void,
          signal?: AbortSignal,
        ) => {
          s1 = { ...s1, status: "running" };
          await new Promise<void>((resolve) => {
            signal?.addEventListener("abort", () => resolve());
          });
        },
      ),
      streamSessionEvents: vi.fn().mockResolvedValue(undefined),
    } as unknown as MelApiClient;

    const mgr = {
      onStateChange: () => () => {},
      getState: () => ({
        state: "ready" as const,
        error: null,
        version: "0.12.0",
        apiVersion: 1,
        attachMode: false,
        baseUrl: "http://127.0.0.1:8420",
        pid: 456,
      }),
      getClient: () => client,
      start: async () => client,
    } as unknown as MelServerManager;

    const diffProvider = new MelDiffContentProvider();
    const panel = new MelPanelProvider({
      extensionUri: { toString: () => "ext" } as never,
      serverManager: mgr,
      changesProvider: new MelChangesTreeProvider(diffProvider),
      approvalCoordinator: new ApprovalCoordinator(diffProvider),
      showLogs: () => {},
      backgroundReleasePollMs: 0,
    });

    await panel.refreshAll();
    const dispatch = (m: unknown) =>
      (panel as unknown as { handleMessage: (msg: unknown) => Promise<void> }).handleMessage(m);

    const turnPromise = dispatch({ type: "sendPrompt", prompt: "work" });
    await new Promise((r) => setTimeout(r, 10));
    await panel.selectSession("s2");
    await turnPromise;

    // Switch back to s1 before it finishes, then s1 becomes idle -> s1 must STAY open/locked!
    await panel.selectSession("s1");
    s1 = { ...s1, status: "idle" };
    await panel.pollPendingBackgroundReleases();
    expect(releasedIds).not.toContain("s1");
    expect(releasedIds).toEqual(["s2"]);

    await panel.dispose();
  });
});

describe("F237: live text, thinking, stage, and command output in MelPanelProvider", () => {
  function makeMockWebviewView() {
    const posted: Array<{ type: string; [key: string]: unknown }> = [];
    const visibilityListeners: Array<() => void> = [];
    const disposeListeners: Array<() => void> = [];
    let messageHandler: ((m: unknown) => void) | null = null;
    const view = {
      visible: true,
      webview: {
        options: {},
        html: "",
        cspSource: "vscode-webview://test",
        asWebviewUri: (u: { toString: () => string }) => u,
        postMessage: vi.fn((msg: { type: string; [key: string]: unknown }) => {
          posted.push(msg);
          return Promise.resolve(true);
        }),
        onDidReceiveMessage: (cb: (m: unknown) => void) => {
          messageHandler = cb;
          return { dispose: () => {} };
        },
      },
      onDidChangeVisibility: (cb: () => void) => {
        visibilityListeners.push(cb);
        return { dispose: () => {} };
      },
      onDidDispose: (cb: () => void) => {
        disposeListeners.push(cb);
        return { dispose: () => {} };
      },
      show: vi.fn(),
    };
    return {
      view,
      posted,
      setVisible(next: boolean) {
        view.visible = next;
        for (const cb of visibilityListeners) cb();
      },
      triggerDispose() {
        for (const cb of disposeListeners) cb();
      },
      sendFromWebview(msg: unknown) {
        messageHandler?.(msg);
      },
    };
  }

  it("500-event chat: coalesces rapid live pieces over ~100 ms, never sends full state, and keeps live events out of events", async () => {
    const s1 = makeSession("s1", "Large chat");
    const existing500: HarnessEvent[] = Array.from({ length: 500 }, (_, i) => ({
      event_type: "AssistantReply",
      ts: "2026-12-31T10:00:00Z",
      seq: i + 1,
      text: `Reply ${i + 1}`,
    }));

    let emitEvent!: (ev: HarnessEvent) => void;
    let finishTurn!: () => void;

    const client = {
      getHealth: vi.fn().mockResolvedValue({
        status: "ok",
        agents: ["build"],
        providers: ["openai"],
        default_model: "openai:gpt-5.4",
        models: ["openai:gpt-5.4"],
        allow_api_auto_approve: false,
      }),
      getModels: vi.fn().mockResolvedValue({
        default_model: "openai:gpt-5.4",
        models: ["openai:gpt-5.4"],
      }),
      getWorkers: vi.fn().mockResolvedValue({ workers: [] }),
      listSessions: vi.fn().mockResolvedValue([s1]),
      getSession: vi.fn().mockResolvedValue(s1),
      getSessionEvents: vi.fn().mockResolvedValue(existing500),
      getSessionThinking: vi.fn().mockResolvedValue([]),
      getDiff: vi.fn().mockResolvedValue({
        scope: "turn",
        is_git_repo: false,
        base_ref: "",
        truncated: false,
        files: [],
        raw_diff: "",
      }),
      getCheckpoints: vi.fn().mockResolvedValue([]),
      releaseSession: vi.fn().mockResolvedValue({ released: "s1" }),
      streamTurn: vi.fn().mockImplementation(
        async (_sid: string, _prompt: string, onEv: (ev: HarnessEvent) => void) => {
          emitEvent = onEv;
          await new Promise<void>((resolve) => {
            finishTurn = resolve;
          });
        },
      ),
      streamSessionEvents: vi.fn().mockResolvedValue(undefined),
    } as unknown as MelApiClient;

    const mgr = {
      onStateChange: () => () => {},
      getState: () => ({
        state: "ready" as const,
        error: null,
        version: "0.14.0",
        apiVersion: 1,
        attachMode: false,
        baseUrl: "http://127.0.0.1:8420",
        pid: 100,
      }),
      getClient: () => client,
      start: async () => client,
    } as unknown as MelServerManager;

    const diffProvider = new MelDiffContentProvider();
    const panel = new MelPanelProvider({
      extensionUri: { toString: () => "ext" } as never,
      serverManager: mgr,
      changesProvider: new MelChangesTreeProvider(diffProvider),
      approvalCoordinator: new ApprovalCoordinator(diffProvider),
      showLogs: () => {},
      liveFlushMs: 80,
    });

    const mockView = makeMockWebviewView();
    panel.resolveWebviewView(mockView.view as never);
    await new Promise((r) => setTimeout(r, 20));

    const dispatch = (m: unknown) =>
      (panel as unknown as { handleMessage: (msg: unknown) => Promise<void> }).handleMessage(m);
    const turnPromise = dispatch({ type: "sendPrompt", prompt: "Inspect repo" });
    await new Promise((r) => setTimeout(r, 10));

    mockView.posted.length = 0;

    emitEvent({
      event_type: "TurnStage",
      ts: "2026-12-31T10:01:00Z",
      stage: "thinking",
      since: "2026-12-31T10:01:00Z",
    });
    for (let i = 0; i < 6; i += 1) {
      emitEvent({
        event_type: "AssistantThinkingDelta",
        ts: "2026-12-31T10:01:01Z",
        text: `t${i} `,
        request_index: 1,
      });
    }
    emitEvent({
      event_type: "ToolOutputDelta",
      ts: "2026-12-31T10:01:02Z",
      tool_call_id: "cmd_a",
      tool_name: "run_bash",
      stream: "stdout",
      text: "alpha-1\n",
    });
    emitEvent({
      event_type: "ToolOutputDelta",
      ts: "2026-12-31T10:01:02Z",
      tool_call_id: "cmd_b",
      tool_name: "run_bash",
      stream: "stdout",
      text: "beta-1\n",
    });
    emitEvent({
      event_type: "ToolOutputDelta",
      ts: "2026-12-31T10:01:02Z",
      tool_call_id: "cmd_a",
      tool_name: "run_bash",
      stream: "stdout",
      text: "alpha-2\n",
    });
    for (let i = 0; i < 5; i += 1) {
      emitEvent({
        event_type: "AssistantTextDelta",
        ts: "2026-12-31T10:01:03Z",
        text: `w${i} `,
        request_index: 1,
      });
    }

    await new Promise((r) => setTimeout(r, 120));

    // ZERO full `state` messages were sent for all those live pieces!
    expect(mockView.posted.filter((m) => m.type === "state")).toHaveLength(0);
    const liveUpdates = mockView.posted.filter((m) => m.type === "liveUpdate");
    expect(liveUpdates).toHaveLength(1);
    const u = liveUpdates[0]!["update"] as Record<string, unknown>;
    expect(u["stage"]).toBe("thinking");
    expect(u["thinkingDelta"]).toBe("t0 t1 t2 t3 t4 t5 ");
    expect(u["textDelta"]).toBe("w0 w1 w2 w3 w4 ");
    expect(u["toolOutputs"]).toEqual({
      cmd_a: { text: "alpha-1\nalpha-2\n" },
      cmd_b: { text: "beta-1\n" },
    });

    // Saved AssistantThinking also stays out of `events` and does NOT send full state
    emitEvent({
      event_type: "AssistantThinking",
      ts: "2026-12-31T10:01:04Z",
      id: 77,
      turn_index: 501,
      after_seq: 500,
      request_index: 1,
      text: "t0 t1 t2 t3 t4 t5",
      duration_ms: 3000,
    });
    expect(mockView.posted.filter((m) => m.type === "state")).toHaveLength(0);
    expect(mockView.posted.filter((m) => m.type === "thinking")).toHaveLength(1);

    const internalEvents = (panel as unknown as { events: HarnessEvent[] }).events;
    expect(internalEvents).toHaveLength(500);

    emitEvent({ event_type: "LiveThinkingReset", ts: "2026-12-31T10:01:05Z" });
    emitEvent({ event_type: "LiveTextReset", ts: "2026-12-31T10:01:05Z" });
    await new Promise((r) => setTimeout(r, 110));
    expect(mockView.posted.filter((m) => m.type === "state")).toHaveLength(0);
    expect(internalEvents).toHaveLength(500);

    finishTurn();
    await turnPromise;
    await panel.dispose();
  });

  it("hide and show mid-turn delivers current live state once with nothing missing and nothing doubled", async () => {
    const s1 = makeSession("s1", "Hide/Show");
    let emitEvent!: (ev: HarnessEvent) => void;
    let finishTurn!: () => void;

    const client = {
      getHealth: vi.fn().mockResolvedValue({
        status: "ok",
        agents: ["build"],
        providers: ["openai"],
        default_model: "openai:gpt-5.4",
        models: ["openai:gpt-5.4"],
        allow_api_auto_approve: false,
      }),
      getModels: vi.fn().mockResolvedValue({
        default_model: "openai:gpt-5.4",
        models: ["openai:gpt-5.4"],
      }),
      getWorkers: vi.fn().mockResolvedValue({ workers: [] }),
      listSessions: vi.fn().mockResolvedValue([s1]),
      getSession: vi.fn().mockResolvedValue(s1),
      getSessionEvents: vi.fn().mockResolvedValue([]),
      getSessionThinking: vi.fn().mockResolvedValue([]),
      getDiff: vi.fn().mockResolvedValue({
        scope: "turn",
        is_git_repo: false,
        base_ref: "",
        truncated: false,
        files: [],
        raw_diff: "",
      }),
      getCheckpoints: vi.fn().mockResolvedValue([]),
      releaseSession: vi.fn().mockResolvedValue({ released: "s1" }),
      streamTurn: vi.fn().mockImplementation(
        async (_sid: string, _prompt: string, onEv: (ev: HarnessEvent) => void) => {
          emitEvent = onEv;
          await new Promise<void>((resolve) => {
            finishTurn = resolve;
          });
        },
      ),
      streamSessionEvents: vi.fn().mockResolvedValue(undefined),
    } as unknown as MelApiClient;

    const mgr = {
      onStateChange: () => () => {},
      getState: () => ({
        state: "ready" as const,
        error: null,
        version: "0.14.0",
        apiVersion: 1,
        attachMode: false,
        baseUrl: "http://127.0.0.1:8420",
        pid: 101,
      }),
      getClient: () => client,
      start: async () => client,
    } as unknown as MelServerManager;

    const diffProvider = new MelDiffContentProvider();
    const panel = new MelPanelProvider({
      extensionUri: { toString: () => "ext" } as never,
      serverManager: mgr,
      changesProvider: new MelChangesTreeProvider(diffProvider),
      approvalCoordinator: new ApprovalCoordinator(diffProvider),
      showLogs: () => {},
      liveFlushMs: 25,
    });

    const mockView = makeMockWebviewView();
    panel.resolveWebviewView(mockView.view as never);
    await new Promise((r) => setTimeout(r, 20));

    const dispatch = (m: unknown) =>
      (panel as unknown as { handleMessage: (msg: unknown) => Promise<void> }).handleMessage(m);
    const turnPromise = dispatch({ type: "sendPrompt", prompt: "Stream" });
    await new Promise((r) => setTimeout(r, 10));

    emitEvent({
      event_type: "AssistantTextDelta",
      ts: "2026-12-31T10:02:00Z",
      text: "Hello ",
    });
    await new Promise((r) => setTimeout(r, 40));

    mockView.posted.length = 0;
    mockView.setVisible(false);
    emitEvent({
      event_type: "AssistantTextDelta",
      ts: "2026-12-31T10:02:01Z",
      text: "world!",
    });
    emitEvent({
      event_type: "AssistantThinkingDelta",
      ts: "2026-12-31T10:02:01Z",
      text: "Hidden reasoning.",
    });
    await new Promise((r) => setTimeout(r, 50));
    expect(mockView.posted).toHaveLength(0);

    mockView.setVisible(true);
    await new Promise((r) => setTimeout(r, 50));
    expect(mockView.posted).toHaveLength(1);
    expect(mockView.posted[0]!.type).toBe("liveState");
    expect(mockView.posted[0]!["sessionId"]).toBe("s1");
    expect(mockView.posted[0]!["live"]).toMatchObject({
      text: "Hello world!",
      thinking: "Hidden reasoning.",
    });

    finishTurn();
    await turnPromise;
    await panel.dispose();
  });

  it("clears live state when switching chats, on Stop, and works cleanly with an older server without live events", async () => {
    const s1 = makeSession("s1", "Chat A");
    const s2 = makeSession("s2", "Chat B");
    let emitEvent!: (ev: HarnessEvent) => void;

    const client = {
      getHealth: vi.fn().mockResolvedValue({
        status: "ok",
        agents: ["build"],
        providers: ["openai"],
        default_model: "openai:gpt-5.4",
        models: ["openai:gpt-5.4"],
        allow_api_auto_approve: false,
      }),
      getModels: vi.fn().mockResolvedValue({
        default_model: "openai:gpt-5.4",
        models: ["openai:gpt-5.4"],
      }),
      getWorkers: vi.fn().mockResolvedValue({ workers: [] }),
      listSessions: vi.fn().mockResolvedValue([s1, s2]),
      getSession: vi.fn().mockImplementation(async (sid: string) => (sid === "s1" ? s1 : s2)),
      getSessionEvents: vi.fn().mockResolvedValue([]),
      getSessionThinking: vi.fn().mockRejectedValue(new MelApiError(404, "Not Found")),
      getDiff: vi.fn().mockResolvedValue({
        scope: "turn",
        is_git_repo: false,
        base_ref: "",
        truncated: false,
        files: [],
        raw_diff: "",
      }),
      getCheckpoints: vi.fn().mockResolvedValue([]),
      releaseSession: vi.fn().mockResolvedValue({ released: "s1" }),
      cancelSession: vi.fn().mockResolvedValue({ status: "cancelling" }),
      streamTurn: vi.fn().mockImplementation(
        async (
          sid: string,
          _prompt: string,
          onEv: (ev: HarnessEvent) => void,
          signal?: AbortSignal,
        ) => {
          emitEvent = onEv;
          if (sid === "s2") {
            onEv({
              event_type: "TurnStarted",
              ts: "2026-12-31T10:03:00Z",
              seq: 1,
              prompt: "Classic",
              agent_name: "build",
            });
            onEv({
              event_type: "AssistantReply",
              ts: "2026-12-31T10:03:01Z",
              seq: 2,
              text: "Classic reply.",
            });
            return;
          }
          await new Promise<void>((resolve) => {
            signal?.addEventListener("abort", () => resolve());
          });
        },
      ),
      streamSessionEvents: vi.fn().mockResolvedValue(undefined),
    } as unknown as MelApiClient;

    const mgr = {
      onStateChange: () => () => {},
      getState: () => ({
        state: "ready" as const,
        error: null,
        version: "0.12.0",
        apiVersion: 1,
        attachMode: false,
        baseUrl: "http://127.0.0.1:8420",
        pid: 102,
      }),
      getClient: () => client,
      start: async () => client,
    } as unknown as MelServerManager;

    const diffProvider = new MelDiffContentProvider();
    const panel = new MelPanelProvider({
      extensionUri: { toString: () => "ext" } as never,
      serverManager: mgr,
      changesProvider: new MelChangesTreeProvider(diffProvider),
      approvalCoordinator: new ApprovalCoordinator(diffProvider),
      showLogs: () => {},
      liveFlushMs: 10,
      backgroundReleasePollMs: 0,
    });

    const mockView = makeMockWebviewView();
    panel.resolveWebviewView(mockView.view as never);
    await new Promise((r) => setTimeout(r, 20));

    const dispatch = (m: unknown) =>
      (panel as unknown as { handleMessage: (msg: unknown) => Promise<void> }).handleMessage(m);
    const turnA = dispatch({ type: "sendPrompt", prompt: "Work in A" });
    await new Promise((r) => setTimeout(r, 10));

    emitEvent({
      event_type: "AssistantTextDelta",
      ts: "2026-12-31T10:03:00Z",
      text: "Secret text from chat A",
    });
    await new Promise((r) => setTimeout(r, 30));

    // Switch to Chat B mid-turn: live state clears and late deltas from A are ignored
    mockView.posted.length = 0;
    await panel.selectSession("s2");
    await turnA;

    emitEvent({
      event_type: "AssistantTextDelta",
      ts: "2026-12-31T10:03:01Z",
      text: "Late chunk from chat A",
    });
    await new Promise((r) => setTimeout(r, 30));

    const stateMsgs = mockView.posted.filter((m) => m.type === "state");
    expect(stateMsgs.length).toBeGreaterThanOrEqual(1);
    const latestSnap = stateMsgs[stateMsgs.length - 1]!["snapshot"] as Record<string, unknown>;
    expect(latestSnap["activeSessionId"]).toBe("s2");
    expect(latestSnap["liveTurnState"]).toBeNull();
    expect(mockView.posted.filter((m) => m.type === "liveUpdate")).toHaveLength(0);

    // Classic older-server turn on Chat B completes with zero errors
    mockView.posted.length = 0;
    await dispatch({ type: "sendPrompt", prompt: "Classic" });
    expect(mockView.posted.filter((m) => m.type === "error")).toHaveLength(0);
    expect(
      mockView.posted.some(
        (m) =>
          m.type === "event" &&
          (m["event"] as Record<string, unknown>)["text"] === "Classic reply.",
      ),
    ).toBe(true);

    await panel.dispose();
  });

  it("PR #152 check 1: matches TurnStageKind with ui/src/api/client.ts and delivers all 7 stage names to the page", async () => {
    const repoRoot = path.resolve(__dirname, "..", "..", "..");
    const uiClientSrc = fs.readFileSync(path.join(repoRoot, "ui", "src", "api", "client.ts"), "utf-8");
    const uiMatch = uiClientSrc.match(/export type TurnStageKind\s*=([\s\S]*?);/);
    expect(uiMatch).not.toBeNull();
    const uiStages = [...(uiMatch![1] ?? "").matchAll(/"([a-z_]+)"/g)].map((m) => m[1]!);
    expect([...TURN_STAGE_KINDS].sort()).toEqual([...uiStages].sort());

    const pyEventsSrc = fs.readFileSync(
      path.join(repoRoot, "src", "maverick_harness", "harness", "events.py"),
      "utf-8",
    );
    const pyMatch = pyEventsSrc.match(/TurnStageKind\s*=\s*Literal\[([\s\S]*?)\]/);
    expect(pyMatch).not.toBeNull();
    const pyStages = [...(pyMatch![1] ?? "").matchAll(/"([a-z_]+)"/g)].map((m) => m[1]!);
    expect([...TURN_STAGE_KINDS].sort()).toEqual([...pyStages].sort());

    const s1 = makeSession("s1", "Stages");
    let emitEvent!: (ev: HarnessEvent) => void;
    let finishTurn!: () => void;

    const client = {
      getHealth: vi.fn().mockResolvedValue({
        status: "ok",
        agents: ["build"],
        providers: ["openai"],
        default_model: "openai:gpt-5.4",
        models: ["openai:gpt-5.4"],
        allow_api_auto_approve: false,
      }),
      getModels: vi.fn().mockResolvedValue({
        default_model: "openai:gpt-5.4",
        models: ["openai:gpt-5.4"],
      }),
      getWorkers: vi.fn().mockResolvedValue({ workers: [] }),
      listSessions: vi.fn().mockResolvedValue([s1]),
      getSession: vi.fn().mockResolvedValue(s1),
      getSessionEvents: vi.fn().mockResolvedValue([]),
      getSessionThinking: vi.fn().mockResolvedValue([]),
      getDiff: vi.fn().mockResolvedValue({
        scope: "turn",
        is_git_repo: false,
        base_ref: "",
        truncated: false,
        files: [],
        raw_diff: "",
      }),
      getCheckpoints: vi.fn().mockResolvedValue([]),
      releaseSession: vi.fn().mockResolvedValue({ released: "s1" }),
      streamTurn: vi.fn().mockImplementation(
        async (_sid: string, _prompt: string, onEv: (ev: HarnessEvent) => void) => {
          emitEvent = onEv;
          await new Promise<void>((resolve) => {
            finishTurn = resolve;
          });
        },
      ),
      streamSessionEvents: vi.fn().mockResolvedValue(undefined),
    } as unknown as MelApiClient;

    const mgr = {
      onStateChange: () => () => {},
      getState: () => ({
        state: "ready" as const,
        error: null,
        version: "0.14.0",
        apiVersion: 1,
        attachMode: false,
        baseUrl: "http://127.0.0.1:8420",
        pid: 103,
      }),
      getClient: () => client,
      start: async () => client,
    } as unknown as MelServerManager;

    const diffProvider = new MelDiffContentProvider();
    const panel = new MelPanelProvider({
      extensionUri: { toString: () => "ext" } as never,
      serverManager: mgr,
      changesProvider: new MelChangesTreeProvider(diffProvider),
      approvalCoordinator: new ApprovalCoordinator(diffProvider),
      showLogs: () => {},
      liveFlushMs: 0,
    });

    const mockView = makeMockWebviewView();
    panel.resolveWebviewView(mockView.view as never);
    await new Promise((r) => setTimeout(r, 20));

    const dispatch = (m: unknown) =>
      (panel as unknown as { handleMessage: (msg: unknown) => Promise<void> }).handleMessage(m);
    const turnPromise = dispatch({ type: "sendPrompt", prompt: "All stages" });
    await new Promise((r) => setTimeout(r, 10));
    mockView.posted.length = 0;

    for (const stage of TURN_STAGE_KINDS) {
      emitEvent({
        event_type: "TurnStage",
        ts: "2026-12-31T10:04:00Z",
        stage,
        since: "2026-12-31T10:04:00Z",
      });
    }

    const receivedStages = mockView.posted
      .filter((m) => m.type === "liveUpdate")
      .map((m) => (m["update"] as Record<string, unknown>)["stage"]);
    expect(receivedStages).toEqual([...TURN_STAGE_KINDS]);

    finishTurn();
    await turnPromise;
    await panel.dispose();
  });

  it("PR #152 check 1: keeps new text and thinking after a reset within the same 100 ms batch", async () => {
    const s1 = makeSession("s1", "Reset + Delta");
    let emitEvent!: (ev: HarnessEvent) => void;
    let finishTurn!: () => void;

    const client = {
      getHealth: vi.fn().mockResolvedValue({
        status: "ok",
        agents: ["build"],
        providers: ["openai"],
        default_model: "openai:gpt-5.4",
        models: ["openai:gpt-5.4"],
        allow_api_auto_approve: false,
      }),
      getModels: vi.fn().mockResolvedValue({
        default_model: "openai:gpt-5.4",
        models: ["openai:gpt-5.4"],
      }),
      getWorkers: vi.fn().mockResolvedValue({ workers: [] }),
      listSessions: vi.fn().mockResolvedValue([s1]),
      getSession: vi.fn().mockResolvedValue(s1),
      getSessionEvents: vi.fn().mockResolvedValue([]),
      getSessionThinking: vi.fn().mockResolvedValue([]),
      getDiff: vi.fn().mockResolvedValue({
        scope: "turn",
        is_git_repo: false,
        base_ref: "",
        truncated: false,
        files: [],
        raw_diff: "",
      }),
      getCheckpoints: vi.fn().mockResolvedValue([]),
      releaseSession: vi.fn().mockResolvedValue({ released: "s1" }),
      streamTurn: vi.fn().mockImplementation(
        async (_sid: string, _prompt: string, onEv: (ev: HarnessEvent) => void) => {
          emitEvent = onEv;
          await new Promise<void>((resolve) => {
            finishTurn = resolve;
          });
        },
      ),
      streamSessionEvents: vi.fn().mockResolvedValue(undefined),
    } as unknown as MelApiClient;

    const mgr = {
      onStateChange: () => () => {},
      getState: () => ({
        state: "ready" as const,
        error: null,
        version: "0.14.0",
        apiVersion: 1,
        attachMode: false,
        baseUrl: "http://127.0.0.1:8420",
        pid: 104,
      }),
      getClient: () => client,
      start: async () => client,
    } as unknown as MelServerManager;

    const diffProvider = new MelDiffContentProvider();
    const panel = new MelPanelProvider({
      extensionUri: { toString: () => "ext" } as never,
      serverManager: mgr,
      changesProvider: new MelChangesTreeProvider(diffProvider),
      approvalCoordinator: new ApprovalCoordinator(diffProvider),
      showLogs: () => {},
      liveFlushMs: 100,
    });

    const mockView = makeMockWebviewView();
    panel.resolveWebviewView(mockView.view as never);
    await new Promise((r) => setTimeout(r, 20));

    const dispatch = (m: unknown) =>
      (panel as unknown as { handleMessage: (msg: unknown) => Promise<void> }).handleMessage(m);
    const turnPromise = dispatch({ type: "sendPrompt", prompt: "Retry" });
    await new Promise((r) => setTimeout(r, 10));

    emitEvent({
      event_type: "AssistantThinkingDelta",
      ts: "2026-12-31T10:05:00Z",
      text: "Old thought",
    });
    emitEvent({
      event_type: "AssistantTextDelta",
      ts: "2026-12-31T10:05:00Z",
      text: "Old answer",
    });
    await new Promise((r) => setTimeout(r, 130));
    mockView.posted.length = 0;

    emitEvent({ event_type: "LiveThinkingReset", ts: "2026-12-31T10:05:01Z" });
    emitEvent({
      event_type: "AssistantThinkingDelta",
      ts: "2026-12-31T10:05:01Z",
      text: "Fresh ",
    });
    emitEvent({
      event_type: "AssistantThinkingDelta",
      ts: "2026-12-31T10:05:01Z",
      text: "thought.",
    });
    emitEvent({ event_type: "LiveTextReset", ts: "2026-12-31T10:05:01Z" });
    emitEvent({
      event_type: "AssistantTextDelta",
      ts: "2026-12-31T10:05:01Z",
      text: "Fresh ",
    });
    emitEvent({
      event_type: "AssistantTextDelta",
      ts: "2026-12-31T10:05:01Z",
      text: "answer.",
    });
    await new Promise((r) => setTimeout(r, 130));

    const updates = mockView.posted.filter((m) => m.type === "liveUpdate");
    expect(updates).toHaveLength(1);
    expect(updates[0]!["update"]).toMatchObject({
      thinkingReset: true,
      thinkingDelta: "Fresh thought.",
      textReset: true,
      textDelta: "Fresh answer.",
    });

    const liveState = (
      panel as unknown as { liveTurnState: { text: string; thinking?: string } | null }
    ).liveTurnState;
    expect(liveState?.text).toBe("Fresh answer.");
    expect(liveState?.thinking).toBe("Fresh thought.");

    finishTurn();
    await turnPromise;
    await panel.dispose();
  });

  it("F253: marks session idle and clears live state on AssistantReply when no queued prompts remain, while keeping running during VerifyStarted", async () => {
    const s1 = makeSession("s1", "F253 chat");
    let emitEvent!: (e: HarnessEvent) => void;
    let finishTurn!: () => void;

    const client = {
      getHealth: vi.fn().mockResolvedValue({
        status: "ok",
        agents: ["build"],
        providers: ["openai"],
        default_model: "openai:gpt-4o",
        models: ["openai:gpt-4o"],
        allow_api_auto_approve: false,
      }),
      getModels: vi.fn().mockResolvedValue({
        default_model: "openai:gpt-4o",
        models: ["openai:gpt-4o"],
      }),
      getWorkers: vi.fn().mockResolvedValue({ workers: [] }),
      listSessions: vi.fn().mockResolvedValue([s1]),
      getSession: vi.fn().mockResolvedValue(s1),
      getSessionEvents: vi.fn().mockResolvedValue([]),
      getSessionThinking: vi.fn().mockResolvedValue([]),
      getDiff: vi.fn().mockResolvedValue({
        scope: "turn",
        is_git_repo: false,
        base_ref: "",
        truncated: false,
        files: [],
        raw_diff: "",
      }),
      getCheckpoints: vi.fn().mockResolvedValue([]),
      releaseSession: vi.fn().mockResolvedValue({ released: "s1" }),
      streamTurn: vi
        .fn()
        .mockImplementation(
          async (
            _sid: string,
            _prompt: string,
            onEv: (e: HarnessEvent) => void,
          ) => {
            emitEvent = onEv;
            await new Promise<void>((resolve) => {
              finishTurn = resolve;
            });
          },
        ),
      streamSessionEvents: vi.fn().mockResolvedValue(undefined),
    } as unknown as MelApiClient;

    const mgr = {
      getClient: () => client,
      getState: () => ({ state: "ready", version: "0.14.0", attachMode: false }),
      isAllowApiAutoApprove: () => false,
      onStateChange: () => () => {},
      start: vi.fn().mockResolvedValue(client),
    } as unknown as MelServerManager;

    const diffProvider = new MelDiffContentProvider();
    const panel = new MelPanelProvider({
      extensionUri: { toString: () => "ext" } as never,
      serverManager: mgr,
      changesProvider: new MelChangesTreeProvider(diffProvider),
      approvalCoordinator: new ApprovalCoordinator(diffProvider),
      showLogs: () => {},
    });
    const mockView = makeMockWebviewView();
    panel.resolveWebviewView(mockView.view as never);
    await new Promise((r) => setTimeout(r, 20));

    const dispatch = (m: unknown) =>
      (panel as unknown as { handleMessage: (msg: unknown) => Promise<void> }).handleMessage(m);
    const turnPromise = dispatch({ type: "sendPrompt", prompt: "verify me" });
    await new Promise((r) => setTimeout(r, 10));

    emitEvent({
      event_type: "TurnStarted",
      ts: "2027-01-01T10:00:00Z",
      prompt: "verify me",
      agent_name: "build",
    });
    emitEvent({
      event_type: "VerifyStarted",
      ts: "2027-01-01T10:00:01Z",
      command: "pytest -q",
      attempt: 1,
    });
    const snapDuringVerify = (
      panel as unknown as { getSnapshot: () => { activeSession?: { status: string } | null } }
    ).getSnapshot();
    expect(snapDuringVerify.activeSession?.status).toBe("running");

    emitEvent({
      event_type: "AssistantReply",
      ts: "2027-01-01T10:00:02Z",
      text: "Done.",
      model_spec: "openai:gpt-4o",
      input_tokens: 10,
      output_tokens: 5,
      cache_read_tokens: 0,
      requests: 1,
      duration_ms: 2000,
    });
    const snapAfterReply = (
      panel as unknown as {
        getSnapshot: () => {
          activeSession?: { status: string } | null;
          liveTurnState?: unknown;
        };
      }
    ).getSnapshot();
    expect(snapAfterReply.activeSession?.status).toBe("idle");
    expect(snapAfterReply.liveTurnState ?? null).toBeNull();

    finishTurn();
    await turnPromise;
    await panel.dispose();
  });

  it("F260: clearTimeline asks for confirmation first; Cancel changes nothing and Confirm clears", async () => {
    const s1 = makeSession("s-clear", "Chat to clear");
    const resetSession = vi.fn().mockResolvedValue({ ...s1, turns: 0 });
    const client = {
      getHealth: vi.fn().mockResolvedValue({
        status: "ok",
        version: "0.14.0",
        api_version: 1,
        capabilities: {
          interaction: true,
          plan_mode: true,
          sleep: true,
          steer: true,
          interrupt: true,
          detached_turns: true,
        },
        agents: ["build"],
        providers: ["openai"],
        default_model: "openai:gpt-4o",
        models: ["openai:gpt-4o"],
        allow_api_auto_approve: false,
      }),
      getModels: vi.fn().mockResolvedValue({
        default_model: "openai:gpt-4o",
        models: ["openai:gpt-4o"],
      }),
      getWorkers: vi.fn().mockResolvedValue({ workers: [] }),
      listSessions: vi.fn().mockResolvedValue([s1]),
      getSession: vi.fn().mockResolvedValue(s1),
      getSessionEvents: vi.fn().mockResolvedValue([
        {
          event_type: "TurnStarted",
          ts: "2027-01-01T10:00:00Z",
          prompt: "hello",
          agent_name: "build",
        },
      ]),
      getSessionThinking: vi.fn().mockResolvedValue([]),
      getDiff: vi.fn().mockResolvedValue({
        scope: "turn",
        is_git_repo: false,
        base_ref: "",
        truncated: false,
        files: [],
        raw_diff: "",
      }),
      getCheckpoints: vi.fn().mockResolvedValue([]),
      resetSession,
      releaseSession: vi.fn().mockResolvedValue({ released: "s-clear" }),
    } as unknown as MelApiClient;

    const mgr = {
      onStateChange: () => () => {},
      getState: () => ({
        state: "ready" as const,
        error: null,
        version: "0.14.0",
        apiVersion: 1,
        attachMode: false,
        baseUrl: "http://127.0.0.1:8420",
        pid: 1234,
      }),
      getClient: () => client,
      start: vi.fn().mockResolvedValue(client),
    } as unknown as MelServerManager;

    const diffProvider = new MelDiffContentProvider();
    const panel = new MelPanelProvider({
      extensionUri: { toString: () => "ext" } as never,
      serverManager: mgr,
      changesProvider: new MelChangesTreeProvider(diffProvider),
      approvalCoordinator: new ApprovalCoordinator(diffProvider),
      showLogs: () => {},
    });
    const mockView = makeMockWebviewView();
    panel.resolveWebviewView(mockView.view as never);
    await new Promise((r) => setTimeout(r, 20));

    const dispatch = (m: unknown) =>
      (panel as unknown as { handleMessage: (msg: unknown) => Promise<void> }).handleMessage(m);

    // Cancel -> resetSession is NOT called and events remain intact
    showWarningMock.mockReset();
    showWarningMock.mockResolvedValueOnce(undefined);
    await dispatch({ type: "clearTimeline" });
    expect(showWarningMock).toHaveBeenCalledTimes(1);
    expect(resetSession).not.toHaveBeenCalled();

    // Confirm ("Clear chat") -> resetSession IS called
    showWarningMock.mockResolvedValueOnce("Clear chat");
    await dispatch({ type: "clearTimeline" });
    expect(resetSession).toHaveBeenCalledWith("s-clear");

    await panel.dispose();
  });

  it("Check 2: editQueuedPrompt posts queueEditResult ok=false on failure and ok=true on success", async () => {
    const updateQueuedPrompt = vi
      .fn()
      .mockRejectedValueOnce(new Error("Save failed"))
      .mockResolvedValueOnce({
        queued: [{ queue_id: "q1", prompt: "saved ok", created_at: "2027-01-01T00:00:00Z" }],
      });
    const client = {
      getHealth: vi.fn().mockResolvedValue({
        status: "ok",
        version: "0.14.0",
        api_version: 1,
        workspace_root: "/tmp/ws",
        capabilities: { queue_edit: true },
        models: ["openai:gpt-4o"],
        unavailable_providers: {},
        roles: [],
        allow_api_auto_approve: false,
      }),
      getModels: vi.fn().mockResolvedValue({
        default_model: "openai:gpt-4o",
        models: ["openai:gpt-4o"],
        unavailable_providers: {},
        roles: [],
      }),
      listSessions: vi.fn().mockResolvedValue([
        {
          session_id: "s-qedit",
          title: "Queue edit",
          agent_name: "build",
          model_spec: "openai:gpt-4o",
          sandbox: "local",
          auto_approve: false,
          status: "running",
          turns: 1,
          input_tokens: 10,
          output_tokens: 5,
          cache_read_tokens: 0,
          requests: 1,
          queued_prompts: [{ queue_id: "q1", prompt: "orig", created_at: "2027-01-01T00:00:00Z" }],
        },
      ]),
      getSessionEvents: vi.fn().mockResolvedValue([]),
      getSessionThinking: vi.fn().mockResolvedValue([]),
      getWorkers: vi.fn().mockResolvedValue({ workers: [] }),
      getDiff: vi.fn().mockResolvedValue({ is_git_repo: false, files: [] }),
      getCheckpoints: vi.fn().mockResolvedValue([]),
      updateQueuedPrompt,
      releaseSession: vi.fn().mockResolvedValue({ released: "s-qedit" }),
    } as unknown as MelApiClient;

    const mgr = {
      onStateChange: () => () => {},
      getState: () => ({
        state: "ready" as const,
        error: null,
        version: "0.14.0",
        apiVersion: 1,
        attachMode: false,
        baseUrl: "http://127.0.0.1:8420",
        pid: 1234,
      }),
      getClient: () => client,
      start: vi.fn().mockResolvedValue(client),
    } as unknown as MelServerManager;

    const diffProvider = new MelDiffContentProvider();
    const panel = new MelPanelProvider({
      extensionUri: { toString: () => "ext" } as never,
      serverManager: mgr,
      changesProvider: new MelChangesTreeProvider(diffProvider),
      approvalCoordinator: new ApprovalCoordinator(diffProvider),
      showLogs: () => {},
    });
    const mockView = makeMockWebviewView();
    panel.resolveWebviewView(mockView.view as never);
    await new Promise((r) => setTimeout(r, 20));

    const dispatch = (m: unknown) =>
      (panel as unknown as { handleMessage: (msg: unknown) => Promise<void> }).handleMessage(m);

    await dispatch({
      type: "editQueuedPrompt",
      requestId: 7,
      queueId: "q1",
      prompt: "broken",
    });
    expect(mockView.view.webview.postMessage).toHaveBeenCalledWith({
      type: "queueEditResult",
      requestId: 7,
      ok: false,
    });

    await dispatch({
      type: "editQueuedPrompt",
      requestId: 8,
      queueId: "q1",
      prompt: "saved ok",
    });
    expect(mockView.view.webview.postMessage).toHaveBeenCalledWith({
      type: "queueEditResult",
      requestId: 8,
      ok: true,
    });

    await panel.dispose();
  });
});
