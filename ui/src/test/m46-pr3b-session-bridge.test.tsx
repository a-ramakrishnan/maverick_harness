import { act, fireEvent, render, screen } from "@testing-library/react";
import { useState } from "react";
import { beforeEach, describe, expect, it, vi } from "vitest";

import type { SessionInfo } from "@/api/client";
import { DesktopSessionBridge } from "@/routes/__root";
import { Route as ChatRoute } from "@/routes/index";
import type { HarnessState } from "@/store/harness-store";

const mockNavigate = vi.fn();
const mockSyncRunningSessions = vi.fn().mockResolvedValue(undefined);
const mockEnsureSessionEventsLoaded = vi.fn().mockResolvedValue(undefined);
const mockRefreshWorkspaces = vi.fn().mockResolvedValue(undefined);

let currentSearchSession = "sess-a";
let mockState: HarnessState;

vi.mock("@tanstack/react-router", async () => {
  const actual =
    await vi.importActual<typeof import("@tanstack/react-router")>("@tanstack/react-router");
  return {
    ...actual,
    useRouter: () => ({
      navigate: mockNavigate,
    }),
  };
});

vi.mock("@/store/harness-store", () => ({
  useHarnessStore: () => ({
    syncRunningSessions: mockSyncRunningSessions,
    ensureSessionEventsLoaded: mockEnsureSessionEventsLoaded,
    refreshWorkspaces: mockRefreshWorkspaces,
    sendPrompt: vi.fn(),
    queuePrompt: vi.fn(),
    steerPrompt: vi.fn(),
    interruptPrompt: vi.fn(),
    removeQueued: vi.fn(),
    stop: vi.fn(),
    decide: vi.fn(),
    setAgent: vi.fn(),
    setModel: vi.fn(),
    setSessionPermissionMode: vi.fn(),
    compact: vi.fn(),
    revert: vi.fn(),
    clear: vi.fn(),
    consumeRestore: vi.fn(),
    resolveProjectMcpApproval: vi.fn(),
  }),
  useHarnessState: () => mockState,
}));

vi.mock("@/components/chat/Inspector", () => ({
  Inspector: () => null,
}));

vi.mock("@/components/chat/ControlBar", () => ({
  ControlBar: ({ session }: { session: SessionInfo }) => (
    <div data-testid="active-chat-title">{session.title}</div>
  ),
}));

function makeSession(overrides: Partial<SessionInfo>): SessionInfo {
  return {
    session_id: "sess-a",
    title: "Chat A",
    status: "idle",
    agent_name: "build",
    model_spec: "openai:gpt-5",
    permission_mode: "supervised",
    auto_approve: false,
    sandbox: "local",
    workspace_root: "/tmp/proj-a",
    turns: 0,
    input_tokens: 0,
    output_tokens: 0,
    cache_read_tokens: 0,
    requests: 0,
    created_at: "2026-12-28T10:00:00Z",
    updated_at: "2026-12-28T10:00:00Z",
    ...overrides,
  };
}

describe("F189: DesktopSessionBridge switches chat in-page without erasing unsent drafts", () => {
  beforeEach(() => {
    Element.prototype.scrollIntoView = vi.fn();
    mockNavigate.mockReset();
    mockSyncRunningSessions.mockClear();
    mockEnsureSessionEventsLoaded.mockClear();
    mockRefreshWorkspaces.mockClear();
    currentSearchSession = "sess-a";
    vi.spyOn(ChatRoute, "useSearch").mockImplementation(() => ({ session: currentSearchSession }));
  });

  it("handles mel:open-session in-page, syncs sessions, and preserves unsent text in chat A", async () => {
    const sessA = makeSession({ session_id: "sess-a", title: "Chat A" });
    const sessB = makeSession({ session_id: "sess-b", title: "Chat B" });
    mockState = {
      sessions: [sessA, sessB],
      events: { "sess-a": [], "sess-b": [] },
      sandbox: "local",
      useWorktree: false,
      permissionMode: "supervised",
      autoApprove: false,
      traceSummaries: false,
      defaultModel: "openai:gpt-5",
      models: ["openai:gpt-5"],
      allowApiAutoApprove: false,
      connectionError: null,
    };

    const ChatComponent = ChatRoute.options.component!;
    let setTick!: (n: number) => void;
    function Harness() {
      const [, _setTick] = useState(0);
      setTick = _setTick;
      return (
        <>
          <DesktopSessionBridge />
          <ChatComponent />
        </>
      );
    }

    mockNavigate.mockImplementation(async (opts: { search?: { session?: string } }) => {
      if (opts?.search?.session) {
        currentSearchSession = opts.search.session;
        setTick(Math.random());
      }
    });

    render(<Harness />);
    expect(screen.getByTestId("active-chat-title").textContent).toBe("Chat A");

    const textarea = screen.getByRole("textbox") as HTMLTextAreaElement;
    fireEvent.change(textarea, { target: { value: "unsent draft in chat A" } });
    expect(textarea.value).toBe("unsent draft in chat A");

    // Dispatch mel:open-session for Chat B (e.g. folder drop or notification click).
    let notCancelled = true;
    await act(async () => {
      notCancelled = window.dispatchEvent(
        new CustomEvent("mel:open-session", {
          detail: { sessionId: "sess-b" },
          cancelable: true,
        }),
      );
    });
    expect(notCancelled).toBe(false);
    expect(mockNavigate).toHaveBeenCalledWith({ to: "/", search: { session: "sess-b" } });
    expect(mockSyncRunningSessions).toHaveBeenCalled();
    expect(mockRefreshWorkspaces).toHaveBeenCalled();
    expect(screen.getByTestId("active-chat-title").textContent).toBe("Chat B");
    expect((screen.getByRole("textbox") as HTMLTextAreaElement).value).toBe("");

    // Switch back to Chat A -> unsent draft is still intact!
    await act(async () => {
      window.dispatchEvent(
        new CustomEvent("mel:open-session", {
          detail: { sessionId: "sess-a" },
          cancelable: true,
        }),
      );
    });
    expect(screen.getByTestId("active-chat-title").textContent).toBe("Chat A");
    expect((screen.getByRole("textbox") as HTMLTextAreaElement).value).toBe(
      "unsent draft in chat A",
    );
  });
});
