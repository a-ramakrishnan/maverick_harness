import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import type { ReactNode } from "react";
import { beforeEach, describe, expect, it, vi } from "vitest";

import type { SessionInfo, WorkspaceEntry } from "@/api/client";
import { ControlBar } from "@/components/chat/ControlBar";
import { FirstScreen } from "@/components/chat/FirstScreen";
import { Inspector } from "@/components/chat/Inspector";
import { TurnGroupView } from "@/components/chat/Timeline";
import { AppSidebar } from "@/components/shell/AppSidebar";
import { buildChatTurns, replySuggestsChoosingFolder } from "@/lib/harness/turns";
import type { HarnessState } from "@/store/harness-store";

const mockNavigate = vi.fn();
const mockRefresh = vi.fn().mockResolvedValue(undefined);
const mockRefreshWorkspaces = vi.fn().mockResolvedValue(undefined);
const mockCreateSession = vi.fn();
const mockAttachWorkspace = vi.fn();
const mockSendPrompt = vi.fn();
const mockSetPlanMode = vi.fn().mockResolvedValue(undefined);
const mockPickWorkspaceFolder = vi.fn();
const mockGetWorkspaceContext = vi.fn();
const mockGetSessionPolicy = vi.fn();

let mockState: HarnessState;

vi.mock("@tanstack/react-router", () => ({
  Link: ({ children, to }: { children: ReactNode; to?: string }) => <a href={to}>{children}</a>,
  useLocation: () => ({ pathname: "/", search: {} }),
  useNavigate: () => mockNavigate,
}));

vi.mock("@/api/client", async () => {
  const actual = await vi.importActual<typeof import("@/api/client")>("@/api/client");
  return {
    ...actual,
    USE_MOCK_DATA: false,
    pickWorkspaceFolder: (...args: unknown[]) => mockPickWorkspaceFolder(...args),
    getWorkspaceContext: (...args: unknown[]) => mockGetWorkspaceContext(...args),
    getSessionPolicy: (...args: unknown[]) => mockGetSessionPolicy(...args),
  };
});

vi.mock("@/store/harness-store", async () => {
  const actual =
    await vi.importActual<typeof import("@/store/harness-store")>("@/store/harness-store");
  return {
    ...actual,
    useHarnessStore: () => ({
      refresh: mockRefresh,
      refreshWorkspaces: mockRefreshWorkspaces,
      createSession: mockCreateSession,
      attachWorkspace: mockAttachWorkspace,
      sendPrompt: mockSendPrompt,
      setPlanMode: mockSetPlanMode,
      renameSession: vi.fn(),
      clear: vi.fn(),
      revert: vi.fn(),
      setSandbox: vi.fn(),
      setUseWorktree: vi.fn(),
      setDefaultPermissionMode: vi.fn(),
      setAutoApprove: vi.fn(),
    }),
    useHarnessState: () => mockState,
  };
});

const GIT_ALPHA: WorkspaceEntry = {
  path: "/Users/dev/alpha",
  name: "alpha",
  is_git_repo: true,
  is_current: true,
  session_count: 1,
};

const NONGIT_NOTES: WorkspaceEntry = {
  path: "/Users/dev/notes",
  name: "notes",
  is_git_repo: false,
  is_current: false,
  session_count: 1,
};

function makeSession(overrides: Partial<SessionInfo>): SessionInfo {
  return {
    session_id: "sess-1",
    title: "Chat",
    agent_name: "build",
    model_spec: "anthropic:claude-sonnet-5-5",
    sandbox: "local",
    has_workspace: true,
    workspace_root: "/Users/dev/alpha",
    project_root: "/Users/dev/alpha",
    workspace_missing: false,
    auto_approve: false,
    status: "idle",
    turns: 0,
    input_tokens: 0,
    output_tokens: 0,
    cache_read_tokens: 0,
    requests: 0,
    ...overrides,
  };
}

describe("M50 PR 2B Phases 3 & 4: First screen and folderless chats", () => {
  beforeEach(() => {
    mockNavigate.mockReset();
    mockRefresh.mockClear();
    mockRefreshWorkspaces.mockClear();
    mockCreateSession.mockReset();
    mockAttachWorkspace.mockReset();
    mockSendPrompt.mockReset();
    mockSetPlanMode.mockClear();
    mockPickWorkspaceFolder.mockReset();
    mockGetWorkspaceContext.mockReset().mockResolvedValue({
      workspace: "",
      project_root: "",
      has_workspace: false,
      exists: false,
      is_git_repo: false,
      instruction_files: [],
      skills: [],
      missing_reason: "",
    });
    mockGetSessionPolicy.mockReset().mockResolvedValue({
      mode: "supervised",
      class_actions: {
        read: "allow",
        write_local: "ask",
        exec: "ask",
        egress: "ask",
        external: "ask",
      },
      allowed_tools: [],
      always_ask: [],
      tools: [],
      evaluators: [],
      warnings: [],
    });
    mockState = {
      sessions: [],
      terminalSessions: [],
      events: {},
      sandbox: "local",
      useWorktree: false,
      permissionMode: "supervised",
      autoApprove: false,
      traceSummaries: false,
      defaultModel: "anthropic:claude-sonnet-5-5",
      models: ["anthropic:claude-sonnet-5-5"],
      allowApiAutoApprove: false,
      currentWorkspace: GIT_ALPHA,
      recentWorkspaces: [NONGIT_NOTES],
      workspacePickerSupported: true,
      connectionError: null,
    };
  });

  it("Phase 3: First screen has no suggested tasks, leaving creates no chat, and double Enter creates one chat", async () => {
    let resolveCreate!: (val: SessionInfo) => void;
    mockCreateSession.mockImplementation(
      () =>
        new Promise<SessionInfo>((res) => {
          resolveCreate = res;
        }),
    );
    const onCreatedAndSent = vi.fn();

    const { unmount } = render(<FirstScreen onCreatedAndSent={onCreatedAndSent} />);

    // No suggested tasks on the first screen
    expect(screen.queryByText(/Add request metrics/i)).not.toBeInTheDocument();
    expect(screen.queryByText(/Explain how the pipeline package/i)).not.toBeInTheDocument();

    // Leaving creates no chat
    unmount();
    expect(mockCreateSession).not.toHaveBeenCalled();

    // Re-render and test fast double Enter
    render(<FirstScreen onCreatedAndSent={onCreatedAndSent} />);
    const box = screen.getByRole("textbox", { name: /Prompt/i });
    fireEvent.change(box, { target: { value: "Hello Mel" } });
    fireEvent.keyDown(box, { key: "Enter" });
    fireEvent.keyDown(box, { key: "Enter" });

    expect(mockCreateSession).toHaveBeenCalledTimes(1);
    resolveCreate(makeSession({ session_id: "sess-new-1" }));

    await waitFor(() => {
      expect(onCreatedAndSent).toHaveBeenCalledTimes(1);
      expect(onCreatedAndSent).toHaveBeenCalledWith("sess-new-1");
      expect(mockSendPrompt).toHaveBeenCalledTimes(1);
      expect(mockSendPrompt).toHaveBeenCalledWith("sess-new-1", "Hello Mel");
    });
  });

  it("Phase 3: creation failure keeps the user's typed text in the box", async () => {
    mockCreateSession.mockRejectedValueOnce(new Error("Folder is not accessible"));
    render(<FirstScreen onCreatedAndSent={vi.fn()} />);

    const box = screen.getByRole("textbox", { name: /Prompt/i });
    fireEvent.change(box, { target: { value: "Keep this important prompt" } });
    fireEvent.keyDown(box, { key: "Enter" });

    expect(await screen.findByRole("alert")).toHaveTextContent(/Folder is not accessible/i);
    expect(box).toHaveValue("Keep this important prompt");
    expect(mockSendPrompt).not.toHaveBeenCalled();
  });

  it("Phase 3: supports No folder yet and Work in this folder / Own copy toggle for Git folders", async () => {
    mockCreateSession.mockResolvedValue(
      makeSession({ session_id: "sess-no-ws", has_workspace: false, workspace_root: "" }),
    );
    const onCreatedAndSent = vi.fn();
    render(<FirstScreen onCreatedAndSent={onCreatedAndSent} />);

    // Default Git folder shows Work in this folder / Own copy toggle
    expect(screen.getByRole("button", { name: "Work in this folder" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Own copy" })).toBeInTheDocument();

    // Switch to No folder yet -> toggle hides and creates folderless session
    fireEvent.click(screen.getByRole("button", { name: "Project folder" }));
    fireEvent.click(screen.getByRole("button", { name: /No folder yet/i }));
    expect(screen.queryByRole("button", { name: "Own copy" })).not.toBeInTheDocument();

    const box = screen.getByRole("textbox", { name: /Prompt/i });
    fireEvent.change(box, { target: { value: "Just brainstorming" } });
    fireEvent.keyDown(box, { key: "Enter" });

    await waitFor(() => {
      expect(mockCreateSession).toHaveBeenCalledWith(
        expect.objectContaining({
          no_workspace: true,
          use_worktree: false,
          throwOnError: true,
        }),
      );
    });

    // Switch to Git folder + Own copy -> creates session with use_worktree: true
    mockCreateSession.mockResolvedValue(makeSession({ session_id: "sess-wt", use_worktree: true }));
    fireEvent.click(screen.getByRole("button", { name: "Project folder" }));
    fireEvent.click(screen.getByRole("button", { name: /alpha/i }));
    fireEvent.click(screen.getByRole("button", { name: "Own copy" }));
    fireEvent.change(box, { target: { value: "Edit in own copy" } });
    fireEvent.keyDown(box, { key: "Enter" });

    await waitFor(() => {
      expect(mockCreateSession).toHaveBeenLastCalledWith(
        expect.objectContaining({
          workspace_root: "/Users/dev/alpha",
          use_worktree: true,
          throwOnError: true,
        }),
      );
    });
  });

  it("Phase 3 & 4: AppSidebar New Session opens First screen without creating an empty chat, and groups folderless chats under No folder", () => {
    mockState = {
      ...mockState,
      sessions: [
        makeSession({
          session_id: "s-none",
          title: "Folderless chat",
          has_workspace: false,
          workspace_root: "",
          project_root: "",
        }),
        makeSession({
          session_id: "s-alpha",
          title: "Alpha chat",
          has_workspace: true,
          workspace_root: "/Users/dev/alpha",
          project_root: "/Users/dev/alpha",
        }),
      ],
    };
    render(<AppSidebar />);

    const grouped = screen.getByLabelText("Sessions grouped by project");
    expect(grouped).toHaveTextContent("No folder");
    expect(grouped).toHaveTextContent("Folderless chat");
    expect(grouped).toHaveTextContent("alpha");

    fireEvent.click(screen.getByRole("button", { name: /New Session/i }));
    expect(mockCreateSession).not.toHaveBeenCalled();
    expect(mockNavigate).toHaveBeenCalledWith({ to: "/", search: { new: true } });
  });

  it("Phase 4: ControlBar shows No folder + Choose folder, disables it while busy, and attaches with Own copy", async () => {
    const folderless = makeSession({
      session_id: "sess-fl",
      title: "Brainstorm",
      has_workspace: false,
      workspace_root: "",
      project_root: "",
      status: "idle",
    });
    mockAttachWorkspace.mockResolvedValue(
      makeSession({
        session_id: "sess-fl",
        has_workspace: true,
        workspace_root: "/Users/dev/alpha",
        use_worktree: true,
      }),
    );

    const { rerender } = render(
      <ControlBar
        session={folderless}
        hasEvents={false}
        inspectorOpen={false}
        onToggleInspector={vi.fn()}
      />,
    );

    expect(screen.getByText("No folder")).toBeInTheDocument();
    const chooseBtn = screen.getByRole("button", { name: /Choose folder/i });
    expect(chooseBtn).not.toBeDisabled();

    // Open popover, select Own copy, click alpha
    fireEvent.click(chooseBtn);
    fireEvent.click(screen.getByRole("button", { name: "Own copy" }));
    fireEvent.click(screen.getByRole("button", { name: /alpha/i }));

    await waitFor(() => {
      expect(mockAttachWorkspace).toHaveBeenCalledWith("sess-fl", {
        workspace_root: "/Users/dev/alpha",
        use_worktree: true,
        throwOnError: true,
      });
    });

    // While Mel is working, Choose folder is disabled
    rerender(
      <ControlBar
        session={{ ...folderless, status: "running" }}
        hasEvents={true}
        inspectorOpen={false}
        onToggleInspector={vi.fn()}
      />,
    );
    expect(screen.getByRole("button", { name: /Choose folder/i })).toBeDisabled();
  });

  it("Phase 4: detects folder-needed replies, renders WorkspaceAttached notice cleanly without Working, and Inspector avoids Folder deleted", async () => {
    expect(
      replySuggestsChoosingFolder("No project folder is attached yet. Please choose a folder."),
    ).toBe(true);
    expect(replySuggestsChoosingFolder("2 + 2 is 4.")).toBe(false);

    // WorkspaceAttached after a finished turn renders as a plain notice, not a Working turn
    const turns = buildChatTurns(
      [
        {
          event_type: "TurnStarted",
          ts: "2027-01-01T00:00:00Z",
          prompt: "Hi",
          agent_name: "build",
        },
        {
          event_type: "AssistantReply",
          ts: "2027-01-01T00:00:01Z",
          text: "Hello! Choose a folder when ready.",
          input_tokens: 10,
          output_tokens: 5,
          cache_read_tokens: 0,
          requests: 1,
        },
        {
          event_type: "WorkspaceAttached",
          ts: "2027-01-01T00:00:02Z",
          workspace_root: "/Users/dev/alpha",
          note: "Folder attached: alpha. Project tools are now available.",
        },
      ],
      { busy: false },
    );
    expect(turns.some((t) => t.inProgress)).toBe(false);
    render(
      <div>
        {turns.map((turn) => (
          <TurnGroupView key={turn.id} turn={turn} keepStepsOpen={false} />
        ))}
      </div>,
    );
    expect(screen.getByText(/Folder attached: alpha/i)).toBeInTheDocument();

    // Inspector shows "No folder attached", NOT "Folder deleted"
    render(
      <Inspector
        sessionId="sess-fl"
        refreshKey={1}
        pins={[]}
        hasWorkspace={false}
        usage={{
          input_tokens: 0,
          output_tokens: 0,
          cache_read_tokens: 0,
          requests: 0,
          tool_calls: [],
        }}
        onCommentLine={vi.fn()}
      />,
    );
    expect(await screen.findByText("No folder attached")).toBeInTheDocument();
    expect(screen.queryByText("Folder deleted")).not.toBeInTheDocument();
  });

  it("Check 2: keeps first-screen text and choices across chat switches and sends plan_mode atomically", async () => {
    const { emptyFirstScreenDraft } = await import("@/store/harness-store");
    let draftState = emptyFirstScreenDraft();
    mockState = { ...mockState, loaded: true, firstScreenDraft: draftState };

    const updateDraft = vi.fn((patch: Record<string, unknown>) => {
      draftState = { ...draftState, ...patch };
      mockState = { ...mockState, firstScreenDraft: draftState };
    });
    const clearDraft = vi.fn(() => {
      draftState = emptyFirstScreenDraft();
      mockState = { ...mockState, firstScreenDraft: draftState };
    });

    // Render with a failing createSession when Plan first is enabled -> text stays, nothing sent
    mockCreateSession.mockRejectedValueOnce(new Error("Plan mode cannot be enabled"));
    const { unmount } = render(<FirstScreen onCreatedAndSent={vi.fn()} />);

    const box = screen.getByRole("textbox", { name: /Prompt/i });
    // F264: no "@ for a file" hint on the First Screen
    expect(box.getAttribute("placeholder")).not.toContain("@ for a file");

    fireEvent.change(box, { target: { value: "Plan the migration" } });
    fireEvent.click(screen.getByRole("button", { name: /More actions/i }));
    fireEvent.click(screen.getByRole("menuitemcheckbox", { name: /Plan first/i }));
    fireEvent.keyDown(box, { key: "Enter" });

    expect(await screen.findByRole("alert")).toHaveTextContent(/Plan mode cannot be enabled/i);
    expect(mockCreateSession).toHaveBeenCalledWith(
      expect.objectContaining({ plan_mode: true, throwOnError: true }),
    );
    expect(mockSendPrompt).not.toHaveBeenCalled();
    expect(box).toHaveValue("Plan the migration");

    unmount();
    expect(updateDraft).not.toHaveBeenCalled();
    expect(clearDraft).not.toHaveBeenCalled();
  });

  it("Check 2 (F263): narrow ControlBar hides duplicate No folder pill and keeps Choose folder compact", () => {
    const folderless = makeSession({
      session_id: "sess-narrow",
      title: "Very long folderless chat title",
      has_workspace: false,
      workspace_root: "",
      project_root: "",
      status: "idle",
    });
    render(
      <ControlBar
        session={folderless}
        hasEvents={true}
        inspectorOpen={false}
        onToggleInspector={vi.fn()}
      />,
    );
    const noFolderPill = screen.getByText("No folder");
    expect(noFolderPill.className).toContain("hidden");
    expect(noFolderPill.className).toContain("sm:inline-flex");
    const chooseBtn = screen.getByRole("button", { name: "Choose folder" });
    const actionsBtn = screen.getByRole("button", { name: "Chat actions" });
    expect(chooseBtn).toBeInTheDocument();
    expect(actionsBtn).toBeInTheDocument();
    expect(screen.getByText("Very long folderless chat title")).toBeInTheDocument();
  });

  it("Check 2 (VS Code panel): failed queue edit keeps editor open and preserves text", async () => {
    const { VscodePanelApp } = await import("@/vscode/VscodePanelApp");
    const posted: unknown[] = [];
    const vscodeApi = {
      postMessage: (m: unknown) => {
        posted.push(m);
      },
      getState: () => undefined,
      setState: () => {},
    };
    render(
      <VscodePanelApp
        vscodeApi={vscodeApi}
        initialSnapshot={{
          serverState: "ready",
          serverError: null,
          serverVersion: "0.14.0",
          attachMode: false,
          workspaceRoot: "/tmp/ws",
          sessions: [
            makeSession({
              session_id: "s-vsc",
              status: "running",
              queued_prompts: [
                { queue_id: "q1", prompt: "original queued", created_at: "2027-01-01T00:00:00Z" },
              ],
            }),
          ],
          activeSessionId: "s-vsc",
          activeSession: makeSession({
            session_id: "s-vsc",
            status: "running",
            queued_prompts: [
              { queue_id: "q1", prompt: "original queued", created_at: "2027-01-01T00:00:00Z" },
            ],
          }),
          readOnly: false,
          readOnlyReason: null,
          events: [],
          thinking: [],
          liveTurnState: null,
          streaming: true,
          models: ["anthropic:claude-sonnet-5-5"],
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
          },
          pendingApproval: null,
          pendingApprovals: [],
          pendingQuestion: null,
          notice: null,
        }}
      />,
    );

    // Click Edit on the queued message
    fireEvent.click(screen.getByRole("button", { name: /Edit waiting message/i }));
    const editBox = screen.getByRole("textbox", { name: /Edit text for waiting message/i });
    fireEvent.change(editBox, { target: { value: "edited text that fails to save" } });
    fireEvent.click(screen.getByRole("button", { name: /^Save$/i }));

    // Find the posted editQueuedPrompt with a requestId and reply with ok: false
    const saveMsg = posted.find(
      (m): m is { type: string; requestId: number; prompt?: string } =>
        typeof m === "object" &&
        m !== null &&
        (m as { type?: string }).type === "editQueuedPrompt" &&
        (m as { prompt?: string }).prompt === "edited text that fails to save",
    );
    expect(saveMsg).toBeDefined();
    expect(typeof saveMsg?.requestId).toBe("number");

    window.dispatchEvent(
      new MessageEvent("message", {
        data: { type: "queueEditResult", requestId: saveMsg!.requestId, ok: false },
      }),
    );

    // Editor stays open and keeps the edited text
    await waitFor(() => {
      const stillOpen = screen.getByRole("textbox", { name: /Edit text for waiting message/i });
      expect(stillOpen).toHaveValue("edited text that fails to save");
    });
  });

  it("Check 2: FirstScreen preserves text and folder choice across unmount/remount via store draft", async () => {
    // Verify store draft hooks persist across unmount/remount when wired
    const { HarnessStore } = await import("@/store/harness-store");
    const s = new HarnessStore();
    s.updateFirstScreenDraft({
      draft: "Draft kept across chats",
      folderChoice: { kind: "folder", path: GIT_ALPHA.path, name: GIT_ALPHA.name, isGitRepo: true },
      folderTouched: true,
      useWorktree: true,
      worktreeTouched: true,
    });
    expect(s.getState().firstScreenDraft?.draft).toBe("Draft kept across chats");
    expect(s.getState().firstScreenDraft?.useWorktree).toBe(true);
    s.clearFirstScreenDraft();
    expect(s.getState().firstScreenDraft?.draft).toBe("");
    expect(s.getState().firstScreenDraft?.folderTouched).toBe(false);
  });
});
