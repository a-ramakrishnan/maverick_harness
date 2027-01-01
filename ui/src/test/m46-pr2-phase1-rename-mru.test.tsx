import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import * as api from "@/api/client";
import type { SessionInfo } from "@/api/client";
import { ControlBar } from "@/components/chat/ControlBar";
import { AppSidebar } from "@/components/shell/AppSidebar";
import { HarnessContext, HarnessStore } from "@/store/harness-store";

const mockNavigate = vi.fn();
let mockLocation: { pathname: string; search: { session?: string } } = {
  pathname: "/",
  search: {},
};

vi.mock("@tanstack/react-router", () => ({
  Link: ({
    children,
    className,
    title,
    ...rest
  }: {
    children?: React.ReactNode;
    className?: string;
    title?: string;
    [k: string]: unknown;
  }) => (
    <a
      className={className}
      title={title}
      aria-current={rest["aria-current"] as "page" | undefined}
      href="#mock"
    >
      {children}
    </a>
  ),
  useLocation: () => mockLocation,
  useNavigate: () => mockNavigate,
}));

vi.mock("@/components/shell/NewSessionMenu", () => ({
  NewSessionMenu: () => <div data-testid="mock-new-session-menu" />,
}));

vi.mock("@/components/shell/SettingsModal", () => ({
  SettingsModal: () => null,
}));

vi.mock("@/components/shell/ThemeToggle", () => ({
  ThemeToggle: () => <button type="button">Theme</button>,
}));

function makeSession(overrides: Partial<SessionInfo> = {}): SessionInfo {
  return {
    session_id: "sess-1",
    title: "New session",
    title_user_set: false,
    agent_name: "build",
    model_spec: "openai:gpt-4o",
    sandbox: "local",
    workspace_root: "/tmp/alpha",
    project_root: "/tmp/alpha",
    workspace_missing: false,
    permission_mode: "supervised",
    auto_approve: false,
    status: "idle",
    turns: 0,
    input_tokens: 0,
    output_tokens: 0,
    cache_read_tokens: 0,
    requests: 0,
    context_tokens: 0,
    context_window: 128000,
    compactions: 0,
    created_at: "2026-12-26T10:00:00Z",
    updated_at: "2026-12-26T10:00:00Z",
    ...overrides,
  };
}

function seedStore(store: HarnessStore, sessions: SessionInfo[]) {
  (store as unknown as { state: Record<string, unknown> }).state = {
    ...(store as unknown as { state: Record<string, unknown> }).state,
    sessions,
    events: Object.fromEntries(sessions.map((s) => [s.session_id, []])),
    connectionError: null,
  };
}

const EMPTY_USAGE = {
  input_tokens: 0,
  output_tokens: 0,
  cache_read_tokens: 0,
  requests: 0,
  tool_calls: [],
};

describe("M46 PR 2 phase 1: M47 chat rename & F140 MRU ordering", () => {
  beforeEach(() => {
    mockNavigate.mockReset();
    mockLocation = { pathname: "/", search: {} };
    Object.defineProperty(window, "innerWidth", { value: 1400, configurable: true });
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("renames from the sidebar row with Enter, cancels on Escape, and ignores blank names", async () => {
    const store = new HarnessStore();
    seedStore(store, [makeSession({ session_id: "sess-a", title: "Original chat" })]);
    const patchSpy = vi.spyOn(api, "patchSession").mockResolvedValue(undefined);

    render(
      <HarnessContext.Provider value={store}>
        <AppSidebar />
      </HarnessContext.Provider>,
    );

    // Escape cancels without calling patchSession
    fireEvent.click(screen.getByRole("button", { name: "Rename Original chat" }));
    const inputEsc = screen.getByRole("textbox", { name: "Rename chat" });
    fireEvent.change(inputEsc, { target: { value: "Discarded name" } });
    fireEvent.keyDown(inputEsc, { key: "Escape" });
    expect(patchSpy).not.toHaveBeenCalled();
    expect(screen.getByText("Original chat")).toBeInTheDocument();

    // Blank name keeps old title without calling patchSession
    fireEvent.click(screen.getByRole("button", { name: "Rename Original chat" }));
    const inputBlank = screen.getByRole("textbox", { name: "Rename chat" });
    fireEvent.change(inputBlank, { target: { value: "   " } });
    fireEvent.keyDown(inputBlank, { key: "Enter" });
    expect(patchSpy).not.toHaveBeenCalled();
    expect(screen.getByText("Original chat")).toBeInTheDocument();

    // Enter saves new name with special characters
    const special = 'Fix <bug> & "quotes" 🚀';
    fireEvent.click(screen.getByRole("button", { name: "Rename Original chat" }));
    const inputSave = screen.getByRole("textbox", { name: "Rename chat" });
    fireEvent.change(inputSave, { target: { value: special } });
    fireEvent.keyDown(inputSave, { key: "Enter" });

    await waitFor(() => {
      expect(patchSpy).toHaveBeenCalledWith("sess-a", { title: special });
    });
    expect(screen.getByText(special)).toBeInTheDocument();
    expect(store.getState().sessions[0]?.title_user_set).toBe(true);
  });

  it("renames from the chat header even while a turn is running and limits long names", async () => {
    const store = new HarnessStore();
    const runningSession = makeSession({
      session_id: "sess-run",
      title: "Running task",
      status: "running",
      turns: 1,
    });
    seedStore(store, [runningSession]);
    const patchSpy = vi.spyOn(api, "patchSession").mockResolvedValue(undefined);

    const { rerender } = render(
      <HarnessContext.Provider value={store}>
        <ControlBar
          session={store.getState().sessions[0]!}
          hasEvents={false}
          inspectorOpen={true}
          onToggleInspector={() => undefined}
        />
      </HarnessContext.Provider>,
    );

    // Escape cancels
    fireEvent.click(screen.getByRole("button", { name: "Chat actions" }));
    fireEvent.click(screen.getByRole("menuitem", { name: "Rename chat" }));
    const headerInput = screen.getByRole("textbox", { name: "Chat title" });
    expect(headerInput).toHaveAttribute("maxLength", String(api.MAX_SESSION_TITLE_LEN));
    fireEvent.change(headerInput, { target: { value: "Nevermind" } });
    fireEvent.keyDown(headerInput, { key: "Escape" });
    expect(patchSpy).not.toHaveBeenCalled();

    // Save during running turn
    fireEvent.click(screen.getByRole("button", { name: "Chat actions" }));
    fireEvent.click(screen.getByRole("menuitem", { name: "Rename chat" }));
    const headerInput2 = screen.getByRole("textbox", { name: "Chat title" });
    fireEvent.change(headerInput2, { target: { value: "Live header rename" } });
    fireEvent.keyDown(headerInput2, { key: "Enter" });

    await waitFor(() => {
      expect(patchSpy).toHaveBeenCalledWith("sess-run", { title: "Live header rename" });
    });

    rerender(
      <HarnessContext.Provider value={store}>
        <ControlBar
          session={store.getState().sessions[0]!}
          hasEvents={false}
          inspectorOpen={true}
          onToggleInspector={() => undefined}
        />
      </HarnessContext.Provider>,
    );
    expect(screen.getByRole("heading", { name: "Live header rename" })).toBeInTheDocument();

    // Direct store rename clamps very long names to MAX_SESSION_TITLE_LEN
    const longTitle = "X".repeat(api.MAX_SESSION_TITLE_LEN + 50);
    await store.renameSession("sess-run", longTitle);
    expect(store.getState().sessions[0]?.title).toHaveLength(api.MAX_SESSION_TITLE_LEN);
  });

  it("never lets HarnessStore auto-naming overwrite a rename done before the first message", async () => {
    const store = new HarnessStore();
    seedStore(store, [makeSession({ session_id: "sess-pre", title: "New session", turns: 0 })]);
    vi.spyOn(api, "patchSession").mockResolvedValue(undefined);
    vi.spyOn(api, "streamTurn").mockImplementation(async function* () {
      yield {
        event_type: "AssistantReply",
        ts: "2026-12-26T10:01:00Z",
        text: "Done.",
        model_spec: "openai:gpt-4o",
        input_tokens: 10,
        output_tokens: 5,
        cache_read_tokens: 0,
        requests: 1,
      };
    });

    await store.renameSession("sess-pre", "Chosen before turn 1");
    expect(store.getState().sessions[0]?.title).toBe("Chosen before turn 1");
    expect(store.getState().sessions[0]?.title_user_set).toBe(true);

    store.sendPrompt("sess-pre", "First prompt that must not replace the user title");
    expect(store.getState().sessions[0]?.title).toBe("Chosen before turn 1");
  });

  it("F140: lists the most recently used project and chat first and selects it on reload", () => {
    const store = new HarnessStore();
    // Server returns sessions sorted MRU-first: alpha (used most recently), gamma, beta
    seedStore(store, [
      makeSession({
        session_id: "sess-alpha",
        title: "Alpha latest",
        workspace_root: "/tmp/proj-alpha",
        project_root: "/tmp/proj-alpha",
        updated_at: "2026-12-26T12:00:00Z",
      }),
      makeSession({
        session_id: "sess-gamma",
        title: "Gamma second",
        workspace_root: "/tmp/proj-gamma",
        project_root: "/tmp/proj-gamma",
        updated_at: "2026-12-26T11:00:00Z",
      }),
      makeSession({
        session_id: "sess-beta",
        title: "Beta oldest",
        workspace_root: "/tmp/proj-beta",
        project_root: "/tmp/proj-beta",
        updated_at: "2026-12-26T10:00:00Z",
      }),
    ]);

    render(
      <HarnessContext.Provider value={store}>
        <AppSidebar />
      </HarnessContext.Provider>,
    );

    const grouped = screen.getByLabelText("Sessions grouped by project");
    const links = within(grouped).getAllByRole("link");
    expect(links.map((el) => el.textContent)).toEqual([
      expect.stringContaining("Alpha latest"),
      expect.stringContaining("Gamma second"),
      expect.stringContaining("Beta oldest"),
    ]);
    // Reloading "/" without ?session= opens the first (most recently used) chat
    expect(links[0]).toHaveAttribute("aria-current", "page");
  });
});
