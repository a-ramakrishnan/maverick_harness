import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import type { ReactNode } from "react";
import { beforeEach, describe, expect, it, vi } from "vitest";

import type { SessionInfo, TerminalSessionInfo } from "@/api/client";
import { AppSidebar } from "@/components/shell/AppSidebar";
import type { HarnessState } from "@/store/harness-store";

const mockNavigate = vi.fn();
const mockOpenTerminalSession = vi.fn();
const mockDeleteTerminalSession = vi.fn();

const IDLE_TERM: TerminalSessionInfo = {
  session_id: "tui-1111aaaa",
  title: "Refactor parser loop",
  agent_name: "build",
  model_spec: "openai:gpt-6.1-terra",
  workspace_root: "/workspace/repo",
  turns: 3,
  input_tokens: 1200,
  output_tokens: 340,
  cache_read_tokens: 200,
  requests: 3,
  compactions: 0,
  created_at: "2026-12-16T08:00:00Z",
  updated_at: "2026-12-16T08:05:00Z",
  in_use: false,
};

const IN_USE_TERM: TerminalSessionInfo = {
  session_id: "tui-2222bbbb",
  title: "Active terminal session",
  agent_name: "explore",
  model_spec: "anthropic:claude-sonnet-4-6",
  workspace_root: "/workspace/repo",
  turns: 1,
  input_tokens: 400,
  output_tokens: 100,
  cache_read_tokens: 0,
  requests: 1,
  compactions: 0,
  created_at: "2026-12-16T09:00:00Z",
  updated_at: "2026-12-16T09:01:00Z",
  in_use: true,
};

let mockState: HarnessState;

vi.mock("@tanstack/react-router", () => ({
  Link: ({ children, to }: { children: ReactNode; to?: string }) => <a href={to}>{children}</a>,
  useLocation: () => ({ pathname: "/", search: {} }),
  useNavigate: () => mockNavigate,
}));

vi.mock("@/api/client", async () => {
  const actual = await vi.importActual<typeof import("@/api/client")>("@/api/client");
  return { ...actual, USE_MOCK_DATA: false };
});

vi.mock("@/store/harness-store", () => ({
  useHarnessStore: () => ({
    refresh: vi.fn(),
    createSession: vi.fn(),
    openTerminalSession: mockOpenTerminalSession,
    deleteTerminalSession: mockDeleteTerminalSession,
    setSandbox: vi.fn(),
    setUseWorktree: vi.fn(),
    setDefaultPermissionMode: vi.fn(),
    setAutoApprove: vi.fn(),
  }),
  useHarnessState: () => mockState,
}));

describe("AppSidebar Terminal sessions section", () => {
  beforeEach(() => {
    mockNavigate.mockReset();
    mockOpenTerminalSession.mockReset();
    mockDeleteTerminalSession.mockReset();
    mockState = {
      sessions: [],
      terminalSessions: [IDLE_TERM, IN_USE_TERM],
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
  });

  it("shows terminal sessions, 'in use' badge, and disables Delete while in use", () => {
    render(<AppSidebar />);

    expect(screen.getByLabelText("Terminal sessions")).toBeInTheDocument();
    expect(screen.getByText("Refactor parser loop")).toBeInTheDocument();
    expect(screen.getByText("Active terminal session")).toBeInTheDocument();
    expect(screen.getByText("in use")).toBeInTheDocument();

    const idleDeleteBtn = screen.getByRole("button", { name: "Delete Refactor parser loop" });
    const inUseDeleteBtn = screen.getByRole("button", {
      name: "Delete Active terminal session",
    });
    expect(idleDeleteBtn).not.toBeDisabled();
    expect(inUseDeleteBtn).toBeDisabled();

    // Open in Web UI remains enabled even for an in-use terminal session
    const openButtons = screen.getAllByRole("button", { name: /Open in Web UI/i });
    expect(openButtons).toHaveLength(2);
    expect(openButtons[0]).not.toBeDisabled();
    expect(openButtons[1]).not.toBeDisabled();
  });

  it("opens a copy in the Web UI and navigates to the new session", async () => {
    const copied: SessionInfo = {
      session_id: "sess-copied-99",
      title: IDLE_TERM.title,
      agent_name: "build",
      model_spec: IDLE_TERM.model_spec,
      sandbox: "local",
      permission_mode: "supervised",
      auto_approve: false,
      status: "idle",
      turns: 3,
      input_tokens: 1200,
      output_tokens: 340,
      cache_read_tokens: 200,
      requests: 3,
    };
    mockOpenTerminalSession.mockResolvedValueOnce(copied);

    render(<AppSidebar />);
    const openButtons = screen.getAllByRole("button", { name: /Open in Web UI/i });
    fireEvent.click(openButtons[0]!);

    await waitFor(() => {
      expect(mockOpenTerminalSession).toHaveBeenCalledWith("tui-1111aaaa");
      expect(mockNavigate).toHaveBeenCalledWith({
        to: "/",
        search: { session: "sess-copied-99" },
      });
    });
  });

  it("asks for confirmation before deleting a terminal session", async () => {
    mockDeleteTerminalSession.mockResolvedValueOnce(true);

    render(<AppSidebar />);
    const deleteBtn = screen.getByRole("button", { name: "Delete Refactor parser loop" });
    fireEvent.click(deleteBtn);

    // Must NOT delete immediately before confirmation
    expect(mockDeleteTerminalSession).not.toHaveBeenCalled();
    const confirmBtn = screen.getByRole("button", { name: "Confirm delete" });
    const cancelBtn = screen.getByRole("button", { name: "Cancel" });
    expect(confirmBtn).toBeInTheDocument();
    expect(cancelBtn).toBeInTheDocument();

    // Cancel aborts without deleting
    fireEvent.click(cancelBtn);
    expect(mockDeleteTerminalSession).not.toHaveBeenCalled();
    expect(screen.queryByRole("button", { name: "Confirm delete" })).not.toBeInTheDocument();

    // Re-click Delete and confirm
    fireEvent.click(screen.getByRole("button", { name: "Delete Refactor parser loop" }));
    fireEvent.click(screen.getByRole("button", { name: "Confirm delete" }));

    await waitFor(() => {
      expect(mockDeleteTerminalSession).toHaveBeenCalledWith("tui-1111aaaa");
    });
  });
});
