import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";

import type { SessionInfo, WorkspaceEntry } from "@/api/client";
import { Route } from "@/routes/index";
import { HarnessContext, HarnessStore } from "@/store/harness-store";

const mockNavigate = vi.fn();
let mockSearch: { session?: string; new?: boolean } = {};

vi.mock("@tanstack/react-router", async () => {
  const actual =
    await vi.importActual<typeof import("@tanstack/react-router")>("@tanstack/react-router");
  return {
    ...actual,
    createFileRoute: () => (opts: { component: unknown; validateSearch?: unknown }) => ({
      ...opts,
      options: opts,
      useSearch: () => mockSearch,
    }),
    useNavigate: () => mockNavigate,
  };
});

const mockGetHealth = vi.fn();
const mockListSessions = vi.fn();
const mockListTerminalSessions = vi.fn();
const mockGetRecentWorkspaces = vi.fn();
const mockGetSessionEvents = vi.fn();
const mockGetSessionThinking = vi.fn();
const mockCreateSession = vi.fn();

vi.mock("@/api/client", async () => {
  const actual = await vi.importActual<typeof import("@/api/client")>("@/api/client");
  return {
    ...actual,
    USE_MOCK_DATA: false,
    getHealth: (...args: unknown[]) => mockGetHealth(...args),
    listSessions: (...args: unknown[]) => mockListSessions(...args),
    listTerminalSessions: (...args: unknown[]) => mockListTerminalSessions(...args),
    getRecentWorkspaces: (...args: unknown[]) => mockGetRecentWorkspaces(...args),
    getSessionEvents: (...args: unknown[]) => mockGetSessionEvents(...args),
    getSessionThinking: (...args: unknown[]) => mockGetSessionThinking(...args),
    createSession: (...args: unknown[]) => mockCreateSession(...args),
    getSessionDiff: vi.fn().mockResolvedValue({ is_git_repo: false, files: [] }),
    getWorkspaceContext: vi.fn().mockResolvedValue({
      workspace: "/Users/dev/project",
      exists: true,
      instruction_files: [],
      skills: [],
    }),
    getSessionPolicy: vi.fn().mockResolvedValue({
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
    }),
  };
});

const PROJECT_WS: WorkspaceEntry = {
  path: "/Users/dev/project",
  name: "project",
  is_git_repo: true,
  is_current: true,
  session_count: 1,
};

function makeSession(overrides: Partial<SessionInfo>): SessionInfo {
  return {
    session_id: "sess-1",
    title: "Existing chat",
    agent_name: "build",
    model_spec: "anthropic:claude-sonnet-5-5",
    sandbox: "local",
    has_workspace: true,
    workspace_root: "/Users/dev/project",
    project_root: "/Users/dev/project",
    workspace_missing: false,
    auto_approve: false,
    permission_mode: "supervised",
    status: "idle",
    turns: 1,
    input_tokens: 100,
    output_tokens: 50,
    cache_read_tokens: 0,
    requests: 1,
    ...overrides,
  };
}

describe("M50 PR 2B Check 2: loading guard, /?new=true reload, and preserved first-screen drafts", () => {
  beforeEach(() => {
    mockNavigate.mockReset();
    mockSearch = {};
    mockGetHealth.mockReset();
    mockListSessions.mockReset();
    mockListTerminalSessions.mockReset().mockResolvedValue([]);
    mockGetRecentWorkspaces.mockReset();
    mockGetSessionEvents.mockReset().mockResolvedValue([]);
    mockGetSessionThinking.mockReset().mockResolvedValue([]);
    mockCreateSession.mockReset();
  });

  it("shows loading state during slow history load instead of FirstScreen, then renders loaded chat", async () => {
    let resolveSessions!: (val: SessionInfo[]) => void;
    mockGetHealth.mockResolvedValue({
      status: "ok",
      version: "0.14.0",
      api_version: 1,
      workspace_root: PROJECT_WS.path,
      workspace_is_git: true,
      capabilities: { plan_mode: true, workspaces: true },
      default_model: "anthropic:claude-sonnet-5-5",
      models: ["anthropic:claude-sonnet-5-5"],
      allow_api_auto_approve: false,
    });
    mockListSessions.mockImplementation(
      () =>
        new Promise<SessionInfo[]>((res) => {
          resolveSessions = res;
        }),
    );
    mockGetRecentWorkspaces.mockResolvedValue({
      current: PROJECT_WS,
      recent: [],
      picker_supported: true,
    });

    const store = new HarnessStore({ syncPollIntervalMs: 0 });
    store.start();
    const ChatView = Route.options.component as () => React.JSX.Element;

    render(
      <HarnessContext.Provider value={store}>
        <ChatView />
      </HarnessContext.Provider>,
    );

    // While sessions are still loading, show loading indicator — NOT FirstScreen or a textarea!
    expect(screen.getByTestId("chat-loading")).toBeInTheDocument();
    expect(screen.queryByTestId("first-screen")).not.toBeInTheDocument();
    expect(screen.queryByRole("textbox")).not.toBeInTheDocument();

    // Finish loading sessions
    await act(async () => {
      resolveSessions([makeSession({ session_id: "sess-loaded", title: "My existing chat" })]);
      await Promise.resolve();
    });

    expect(await screen.findByText("My existing chat")).toBeInTheDocument();
    expect(screen.queryByTestId("chat-loading")).not.toBeInTheDocument();
    store.dispose();
  });

  it("reloading on /?new=true waits for load, shows current folder, and keeps typed text across chat switches", async () => {
    mockSearch = { new: true };
    mockGetHealth.mockResolvedValue({
      status: "ok",
      version: "0.14.0",
      api_version: 1,
      workspace_root: PROJECT_WS.path,
      workspace_is_git: true,
      capabilities: { plan_mode: true, workspaces: true },
      default_model: "anthropic:claude-sonnet-5-5",
      models: ["anthropic:claude-sonnet-5-5", "openai:gpt-4o"],
      allow_api_auto_approve: false,
    });
    mockListSessions.mockResolvedValue([
      makeSession({ session_id: "sess-other", title: "Other chat" }),
    ]);
    mockGetRecentWorkspaces.mockResolvedValue({
      current: PROJECT_WS,
      recent: [],
      picker_supported: true,
    });

    const store = new HarnessStore({ syncPollIntervalMs: 0 });
    store.start();
    const ChatView = Route.options.component as () => React.JSX.Element;

    const { rerender } = render(
      <HarnessContext.Provider value={store}>
        <ChatView />
      </HarnessContext.Provider>,
    );

    // Once loaded, FirstScreen shows the loaded project folder (NOT "No folder yet")
    const folderBtn = await screen.findByRole("button", { name: "Project folder" });
    expect(folderBtn).toHaveTextContent("project");
    expect(screen.getByRole("button", { name: "Own copy" })).toBeInTheDocument();

    // Type text and toggle Own copy
    const box = screen.getByRole("textbox", { name: /Prompt/i });
    fireEvent.change(box, { target: { value: "Unsent first screen message" } });
    fireEvent.click(screen.getByRole("button", { name: "Own copy" }));

    // Open another chat
    mockSearch = { session: "sess-other" };
    rerender(
      <HarnessContext.Provider value={store}>
        <ChatView />
      </HarnessContext.Provider>,
    );
    expect(await screen.findByText("Other chat")).toBeInTheDocument();

    // Return to /?new=true -> typed text and Own copy choice are still preserved!
    mockSearch = { new: true };
    rerender(
      <HarnessContext.Provider value={store}>
        <ChatView />
      </HarnessContext.Provider>,
    );
    await waitFor(() => {
      expect(screen.getByRole("textbox", { name: /Prompt/i })).toHaveValue(
        "Unsent first screen message",
      );
      expect(screen.getByRole("button", { name: "Own copy" })).toHaveAttribute(
        "aria-pressed",
        "true",
      );
    });
    store.dispose();
  });
});
