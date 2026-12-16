import { fireEvent, render, screen } from "@testing-library/react";
import type { ReactNode } from "react";
import { beforeEach, describe, expect, it, vi } from "vitest";

import { getApiToken, setApiToken } from "@/api/client";
import { AppSidebar } from "@/components/shell/AppSidebar";
import type { HarnessState } from "@/store/harness-store";

const mockRefresh = vi.fn().mockResolvedValue(undefined);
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
  Link: ({ children, to }: { children: ReactNode; to?: string }) => <a href={to}>{children}</a>,
  useLocation: () => ({ pathname: "/", search: {} }),
  useNavigate: () => vi.fn(),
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

describe("AppSidebar live connection & token", () => {
  beforeEach(() => {
    window.sessionStorage.clear();
    mockRefresh.mockClear();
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

  it("refreshes when a new token is entered and skips refresh when unchanged", () => {
    render(<AppSidebar />);
    const input = screen.getByLabelText("API Bearer Token");

    fireEvent.blur(input, { target: { value: "" } });
    expect(mockRefresh).not.toHaveBeenCalled();

    fireEvent.change(input, { target: { value: "tok-123" } });
    fireEvent.keyDown(input, { key: "Enter" });
    expect(getApiToken()).toBe("tok-123");
    expect(mockRefresh).toHaveBeenCalledTimes(1);

    fireEvent.blur(input, { target: { value: "tok-123" } });
    expect(mockRefresh).toHaveBeenCalledTimes(1);
  });

  it("displays Disconnected status and alert when connectionError is set", () => {
    setApiToken("bad-token");
    mockState = { ...mockState, connectionError: "401 Unauthorized" };
    render(<AppSidebar />);

    expect(screen.getByText("Disconnected")).toBeInTheDocument();
    expect(screen.getByRole("alert")).toHaveTextContent("401 Unauthorized");
  });

  it("renders the active session status and context gauge", () => {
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
        },
      ],
    };
    render(<AppSidebar />);
    expect(screen.getByLabelText("Session status")).toBeInTheDocument();
    expect(screen.getByLabelText("Context gauge")).toHaveAttribute("aria-valuenow", "50");
    expect(screen.getByText(/1 compact$/)).toBeInTheDocument();
  });

  it("disables the Worktree switch when Docker sandbox is selected and explains HEAD behavior", () => {
    mockState = { ...mockState, sandbox: "local", useWorktree: false };
    const { rerender } = render(<AppSidebar />);
    const wtSwitch = screen.getByRole("switch", { name: "Isolated Worktree (new sessions)" });
    expect(wtSwitch).not.toBeDisabled();
    expect(wtSwitch.closest("label")).toHaveAttribute(
      "title",
      expect.stringContaining("Starts from HEAD"),
    );

    mockState = { ...mockState, sandbox: "docker", useWorktree: true };
    rerender(<AppSidebar />);
    const disabledSwitch = screen.getByRole("switch", { name: "Isolated Worktree (new sessions)" });
    expect(disabledSwitch).toBeDisabled();
    expect(disabledSwitch).toHaveAttribute("aria-checked", "false");
  });
});
