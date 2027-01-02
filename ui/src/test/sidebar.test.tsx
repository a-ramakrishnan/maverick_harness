import { fireEvent, render, screen } from "@testing-library/react";
import type { ReactNode } from "react";
import { beforeEach, describe, expect, it, vi } from "vitest";

import { setApiToken } from "@/api/client";
import { AppSidebar } from "@/components/shell/AppSidebar";
import type { HarnessState } from "@/store/harness-store";

const mockRefresh = vi.fn().mockResolvedValue(undefined);
const mockNavigate = vi.fn();
let mockLocation: { pathname: string; search: Record<string, unknown> } = {
  pathname: "/",
  search: {},
};
let mockState: HarnessState = {
  sessions: [],
  terminalSessions: [],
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

vi.mock("@tanstack/react-router", () => ({
  Link: ({ children, to, ...rest }: { children: ReactNode; to?: string; [k: string]: unknown }) => (
    <a href={to} data-testid={rest["data-testid"] as string | undefined}>
      {children}
    </a>
  ),
  useLocation: () => mockLocation,
  useNavigate: () => mockNavigate,
}));

vi.mock("@/api/client", async () => {
  const actual = await vi.importActual<typeof import("@/api/client")>("@/api/client");
  return { ...actual, USE_MOCK_DATA: false };
});

vi.mock("@/store/harness-store", () => ({
  useHarnessStore: () => ({
    refresh: mockRefresh,
    createSession: vi.fn(),
    setSandbox: vi.fn(),
    setUseWorktree: vi.fn(),
    setDefaultPermissionMode: vi.fn(),
    setAutoApprove: vi.fn(),
  }),
  useHarnessState: () => mockState,
}));

describe("AppSidebar plain navigation & Settings switch", () => {
  beforeEach(() => {
    window.sessionStorage.clear();
    mockRefresh.mockClear();
    mockNavigate.mockClear();
    mockLocation = { pathname: "/", search: {} };
    mockState = {
      sessions: [],
      terminalSessions: [],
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

  it("displays an alert with link to Advanced settings when connectionError is set", () => {
    setApiToken("bad-token");
    mockState = { ...mockState, connectionError: "401 Unauthorized" };
    render(<AppSidebar />);

    expect(screen.getByRole("alert")).toHaveTextContent("401 Unauthorized");
    expect(screen.getByRole("link", { name: /Open Advanced settings/i })).toBeInTheDocument();
  });

  it("shows New Session, chats grouped by folder, and Settings pinned at the bottom", () => {
    mockState = {
      ...mockState,
      sessions: [
        {
          session_id: "sess-g1",
          title: "Gauge session",
          agent_name: "build",
          model_spec: "ollama:qwen3.5:4b",
          sandbox: "docker",
          auto_approve: false,
          status: "idle",
          turns: 2,
          input_tokens: 16_000,
          output_tokens: 400,
          cache_read_tokens: 0,
          requests: 3,
          context_tokens: 16_000,
          context_window: 32_000,
          compactions: 1,
          workspace_root: "/tmp/proj-alpha",
          project_root: "/tmp/proj-alpha",
        },
      ],
    };
    render(<AppSidebar />);

    expect(screen.getByRole("button", { name: /New Session/i })).toBeInTheDocument();
    expect(screen.getByText("proj-alpha")).toBeInTheDocument();
    expect(screen.getByText("Gauge session")).toBeInTheDocument();
    const settingsLink = screen.getByTestId("sidebar-settings-link");
    expect(settingsLink).toHaveAttribute("href", "/settings");
    expect(settingsLink.closest('[data-testid="sidebar-settings-footer"]')).not.toBeNull();
  });

  it("turns the left panel itself into the Settings sections list with Back (no second menu)", () => {
    mockLocation = { pathname: "/settings", search: { section: "models" } };
    mockState = { ...mockState, lastChatSearch: { session: "sess-42" } };
    render(<AppSidebar />);

    // Chat list and New Session are replaced by the Settings navigation
    expect(screen.queryByRole("button", { name: /New Session/i })).not.toBeInTheDocument();
    expect(screen.getByRole("navigation", { name: "Settings sections" })).toBeInTheDocument();
    for (const label of [
      "General",
      "New chats",
      "Models",
      "Permissions",
      "Advanced",
      "Developer",
    ]) {
      expect(screen.getByRole("link", { name: label })).toBeInTheDocument();
    }

    fireEvent.click(screen.getByTestId("settings-back-button"));
    expect(mockNavigate).toHaveBeenCalledWith({ to: "/", search: { session: "sess-42" } });
  });
});
