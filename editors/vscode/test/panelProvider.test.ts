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
import { HarnessEvent, SessionInfo } from "../src/types";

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
        async (_sid: string, _prompt: string, _onEv: (e: HarnessEvent) => void) => {
          streamActive = true;
          await new Promise<void>((resolve) => {
            finishStream = resolve;
          });
        },
      ),
    } as unknown as MelApiClient;

    const fakeMgr = {
      onStateChange: () => () => {},
      getState: () => ({
        state: "ready" as const,
        error: null,
        version: "0.10.1",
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

    // Start a turn (stays running until cancelled)
    const sendPromise = (
      panel as unknown as { handleMessage: (m: unknown) => Promise<void> }
    ).handleMessage({ type: "sendPrompt", prompt: "long task" });
    await new Promise((r) => setTimeout(r, 15));
    expect(panel.isStreaming()).toBe(true);
    expect(streamActive).toBe(true);

    // 1. User declines switch -> turn keeps running, stays on s1, no cancel/release
    showWarningMock.mockResolvedValueOnce(undefined);
    await panel.selectSession("s2");
    expect(panel.getActiveSession()?.session_id).toBe("s1");
    expect(panel.isStreaming()).toBe(true);
    expect(cancelCalls).toBe(0);
    expect(releaseCalls).toBe(0);

    // 2. User confirms "Stop Turn & Switch" -> cancels cleanly, waits for stream, releases lock (retrying 409), switches to s2
    showWarningMock.mockResolvedValueOnce("Stop Turn & Switch");
    await panel.selectSession("s2");
    await sendPromise;

    expect(cancelCalls).toBe(1);
    expect(releaseCalls).toBe(2);
    expect(panel.isStreaming()).toBe(false);
    expect(panel.getActiveSession()?.session_id).toBe("s2");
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
});
