import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import type { ReactNode } from "react";
import { beforeEach, describe, expect, it, vi } from "vitest";

import type { SessionInfo, WorkspaceContext, WorkspaceEntry } from "@/api/client";
import { FirstScreen } from "@/components/chat/FirstScreen";
import { Inspector } from "@/components/chat/Inspector";
import { AppSidebar } from "@/components/shell/AppSidebar";
import type { HarnessState } from "@/store/harness-store";

const mockNavigate = vi.fn();
const mockRefresh = vi.fn().mockResolvedValue(undefined);
const mockRefreshWorkspaces = vi.fn().mockResolvedValue(undefined);
const mockCreateSession = vi.fn();
const mockSendPrompt = vi.fn();
const mockSetUseWorktree = vi.fn();
const mockPickWorkspaceFolder = vi.fn();
const mockInspectWorkspaceFolder = vi.fn();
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
    inspectWorkspaceFolder: (...args: unknown[]) => mockInspectWorkspaceFolder(...args),
    getWorkspaceContext: (...args: unknown[]) => mockGetWorkspaceContext(...args),
    getSessionPolicy: (...args: unknown[]) => mockGetSessionPolicy(...args),
  };
});

vi.mock("@/store/harness-store", async () => {
  const actual = await vi.importActual<typeof import("@/store/harness-store")>(
    "@/store/harness-store",
  );
  return {
    ...actual,
    useHarnessStore: () => ({
      refresh: mockRefresh,
      refreshWorkspaces: mockRefreshWorkspaces,
      createSession: mockCreateSession,
      sendPrompt: mockSendPrompt,
      setSandbox: vi.fn(),
      setUseWorktree: mockSetUseWorktree,
      setDefaultPermissionMode: vi.fn(),
      setAutoApprove: vi.fn(),
    }),
    useHarnessState: () => mockState,
  };
});

const CURRENT_WS: WorkspaceEntry = {
  path: "/Users/dev/alpha",
  name: "alpha",
  is_git_repo: true,
  is_current: true,
  session_count: 1,
};

const RECENT_GIT_WS: WorkspaceEntry = {
  path: "/Users/dev/beta",
  name: "beta",
  is_git_repo: true,
  is_current: false,
  session_count: 2,
};

const RECENT_NONGIT_WS: WorkspaceEntry = {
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
    workspace_root: "/Users/dev/alpha",
    project_root: "/Users/dev/alpha",
    workspace_missing: false,
    auto_approve: false,
    status: "idle",
    turns: 1,
    input_tokens: 100,
    output_tokens: 50,
    cache_read_tokens: 0,
    requests: 1,
    ...overrides,
  };
}

describe("M46 PR 1: Folder picker, sidebar grouping, and Loaded Context", () => {
  beforeEach(() => {
    mockNavigate.mockReset();
    mockRefresh.mockClear();
    mockRefreshWorkspaces.mockClear();
    mockCreateSession.mockReset();
    mockSendPrompt.mockReset();
    mockSetUseWorktree.mockReset();
    mockPickWorkspaceFolder.mockReset();
    mockInspectWorkspaceFolder.mockReset();
    mockGetWorkspaceContext.mockReset();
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
      loaded: true,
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
      currentWorkspace: CURRENT_WS,
      recentWorkspaces: [RECENT_GIT_WS, RECENT_NONGIT_WS],
      workspacePickerSupported: true,
      connectionError: null,
    };
  });

  it("offers recent folders and Choose folder… on FirstScreen, and sends chosen folder", async () => {
    mockCreateSession.mockResolvedValue(
      makeSession({ session_id: "sess-beta", workspace_root: RECENT_GIT_WS.path }),
    );
    const onCreatedAndSent = vi.fn();
    render(<FirstScreen onCreatedAndSent={onCreatedAndSent} />);

    fireEvent.click(screen.getByRole("button", { name: "Project folder" }));
    expect(screen.getByText("Recent folders")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Choose folder…/i })).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /beta/i }));
    const box = screen.getByRole("textbox", { name: /Prompt/i });
    fireEvent.change(box, { target: { value: "Hello beta" } });
    fireEvent.keyDown(box, { key: "Enter" });

    await waitFor(() => {
      expect(mockCreateSession).toHaveBeenCalledWith(
        expect.objectContaining({ workspace_root: "/Users/dev/beta", throwOnError: true }),
      );
    });
    expect(onCreatedAndSent).toHaveBeenCalledWith("sess-beta");
  });

  it("keeps the menu open and shows why when a picked folder is refused, and ignores Cancel", async () => {
    mockPickWorkspaceFolder.mockResolvedValueOnce({
      cancelled: true,
      path: null,
      workspace: null,
    });
    render(<FirstScreen onCreatedAndSent={vi.fn()} />);

    fireEvent.click(screen.getByRole("button", { name: "Project folder" }));
    fireEvent.click(screen.getByRole("button", { name: /Choose folder…/i }));

    await waitFor(() => expect(mockPickWorkspaceFolder).toHaveBeenCalledTimes(1));
    expect(mockCreateSession).not.toHaveBeenCalled();
    expect(screen.getByRole("button", { name: /Choose folder…/i })).toBeInTheDocument();

    mockPickWorkspaceFolder.mockRejectedValueOnce(
      new Error(
        "POST /api/workspaces/pick failed (400: Refusing to use overly broad home directory '/Users/dev' as workspace_root.)",
      ),
    );
    fireEvent.click(screen.getByRole("button", { name: /Choose folder…/i }));

    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent(/overly broad home directory/i);
    expect(screen.getByRole("button", { name: /Choose folder…/i })).toBeInTheDocument();
  });

  it("hides Own copy for non-Git folders and disables worktree when sending", async () => {
    mockState = { ...mockState, useWorktree: true };
    mockCreateSession.mockResolvedValue(
      makeSession({ session_id: "sess-notes", workspace_root: RECENT_NONGIT_WS.path }),
    );
    render(<FirstScreen onCreatedAndSent={vi.fn()} />);

    fireEvent.click(screen.getByRole("button", { name: "Project folder" }));
    fireEvent.click(screen.getByRole("button", { name: /notes/i }));

    expect(screen.queryByRole("button", { name: "Own copy" })).not.toBeInTheDocument();

    const box = screen.getByRole("textbox", { name: /Prompt/i });
    fireEvent.change(box, { target: { value: "Work in notes" } });
    fireEvent.keyDown(box, { key: "Enter" });

    await waitFor(() => {
      expect(mockCreateSession).toHaveBeenCalledWith(
        expect.objectContaining({
          workspace_root: "/Users/dev/notes",
          use_worktree: false,
          throwOnError: true,
        }),
      );
    });
  });

  it("groups sidebar sessions by project (using original repo for worktrees) and marks deleted folders", () => {
    mockState = {
      ...mockState,
      sessions: [
        makeSession({
          session_id: "s1",
          title: "Alpha main",
          workspace_root: "/Users/dev/alpha",
          project_root: "/Users/dev/alpha",
        }),
        makeSession({
          session_id: "s2",
          title: "Alpha worktree",
          workspace_root: "/Users/dev/.maverick/worktrees/s2",
          project_root: "/Users/dev/alpha",
          use_worktree: true,
        }),
        makeSession({
          session_id: "s3",
          title: "Deleted project chat",
          workspace_root: "/Users/dev/gone",
          project_root: "/Users/dev/gone",
          workspace_missing: true,
        }),
      ],
    };
    render(<AppSidebar />);

    const grouped = screen.getByLabelText("Sessions grouped by project");
    expect(grouped).toHaveTextContent("alpha");
    expect(grouped).toHaveTextContent("gone");
    expect(grouped).toHaveTextContent("Alpha main");
    expect(grouped).toHaveTextContent("Alpha worktree");
    expect(grouped).toHaveTextContent("folder deleted");
  });

  it("makes Loaded Context follow the open chat and explains deleted folders", async () => {
    const ctxA: WorkspaceContext = {
      workspace: "/Users/dev/alpha",
      exists: true,
      instruction_files: [{ name: "CLAUDE.md", detected: true }],
      skills: ["alpha-skill"],
    };
    const ctxB: WorkspaceContext = {
      workspace: "/Users/dev/beta",
      exists: true,
      instruction_files: [{ name: "AGENTS.md", detected: true }],
      skills: ["beta-skill"],
    };
    const ctxDeleted: WorkspaceContext = {
      workspace: "/Users/dev/gone",
      exists: false,
      instruction_files: [],
      skills: [],
      missing_reason: "This chat's folder no longer exists: '/Users/dev/gone'.",
    };

    mockGetWorkspaceContext.mockImplementation((sid: string) => {
      if (sid === "sess-a") return Promise.resolve(ctxA);
      if (sid === "sess-b") return Promise.resolve(ctxB);
      return Promise.resolve(ctxDeleted);
    });

    const baseUsage = {
      input_tokens: 0,
      output_tokens: 0,
      cache_read_tokens: 0,
      requests: 0,
      tool_calls: [],
    };

    const { rerender } = render(
      <Inspector
        sessionId="sess-a"
        refreshKey={1}
        pins={[]}
        usage={baseUsage}
        onCommentLine={vi.fn()}
      />,
    );

    expect(await screen.findByText("/Users/dev/alpha")).toBeInTheDocument();
    expect(screen.getByText("alpha-skill")).toBeInTheDocument();

    rerender(
      <Inspector
        sessionId="sess-b"
        refreshKey={1}
        pins={[]}
        usage={baseUsage}
        onCommentLine={vi.fn()}
      />,
    );

    expect(await screen.findByText("/Users/dev/beta")).toBeInTheDocument();
    expect(screen.getByText("beta-skill")).toBeInTheDocument();

    rerender(
      <Inspector
        sessionId="sess-gone"
        refreshKey={1}
        pins={[]}
        usage={baseUsage}
        workspaceMissing
        onCommentLine={vi.fn()}
      />,
    );

    expect(await screen.findByText("Folder deleted")).toBeInTheDocument();
    expect(screen.getByText(/no longer exists/i)).toBeInTheDocument();
  });

  it("F137: starts on No folder yet when started in home/root (currentWorkspace is null)", () => {
    mockState = {
      ...mockState,
      currentWorkspace: null,
      recentWorkspaces: [RECENT_GIT_WS],
    };
    render(<FirstScreen onCreatedAndSent={vi.fn()} />);

    expect(screen.getByRole("button", { name: "Project folder" })).toHaveTextContent(
      /No folder yet/i,
    );
    expect(screen.queryByRole("button", { name: /Default workspace/i })).not.toBeInTheDocument();
  });

  it("F138 & F264: non-Mac systems get a path input that inspects Git status and surfaces invalid paths", async () => {
    mockState = {
      ...mockState,
      workspacePickerSupported: false,
      currentWorkspace: CURRENT_WS,
      recentWorkspaces: [RECENT_GIT_WS],
    };
    mockInspectWorkspaceFolder.mockRejectedValueOnce(
      new Error("Workspace directory not found: '/bad'"),
    );
    mockInspectWorkspaceFolder.mockResolvedValueOnce({
      workspace: {
        path: "/Users/dev/gamma",
        name: "gamma",
        is_git_repo: true,
        is_current: false,
        session_count: 0,
      },
    });
    render(<FirstScreen onCreatedAndSent={vi.fn()} />);

    fireEvent.click(screen.getByRole("button", { name: "Project folder" }));
    expect(screen.queryByRole("button", { name: /Choose folder…/i })).not.toBeInTheDocument();
    const pathInput = screen.getByLabelText("Folder path");

    // Refused manual path keeps menu open and displays error
    fireEvent.change(pathInput, { target: { value: "/bad" } });
    fireEvent.click(screen.getByRole("button", { name: /^Use$/i }));
    expect(await screen.findByRole("alert")).toHaveTextContent(/not found/i);
    expect(screen.getByLabelText("Folder path")).toBeInTheDocument();

    // Valid Git manual path selects gamma AND offers Own copy
    fireEvent.change(pathInput, { target: { value: "/Users/dev/gamma" } });
    fireEvent.click(screen.getByRole("button", { name: /^Use$/i }));
    await waitFor(() => {
      expect(screen.getByRole("button", { name: "Project folder" })).toHaveTextContent("gamma");
    });
    expect(screen.getByRole("button", { name: "Own copy" })).toBeInTheDocument();
  });
});
