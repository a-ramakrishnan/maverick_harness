import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";

import * as api from "@/api/client";
import type { SessionInfo } from "@/api/client";
import { Route } from "@/routes/index";
import type { HarnessState } from "@/store/harness-store";

let mockState: HarnessState;
const mockQueuePrompt = vi.fn();
const mockSteerPrompt = vi.fn();
const mockRemoveQueued = vi.fn();
const mockResolveProjectMcpApproval = vi.fn();

const makeSession = (status: SessionInfo["status"]): SessionInfo => ({
  session_id: "sess-1",
  title: "Approval test",
  agent_name: "build",
  model_spec: "openai:gpt-6.1-terra",
  sandbox: "local",
  auto_approve: false,
  status,
  turns: 0,
  input_tokens: 0,
  output_tokens: 0,
  cache_read_tokens: 0,
  requests: 0,
});

const staleApprovalEvents = [
  {
    event_type: "TurnStarted" as const,
    ts: "2026-12-09T10:00:00.000Z",
    prompt: "Run command",
    agent_name: "build",
  },
  {
    event_type: "ApprovalRequired" as const,
    ts: "2026-12-09T10:00:01.000Z",
    call_id: "appr_1",
    tool_name: "run_bash",
    args: { command: "ls" },
    reason: "Tool 'run_bash' requires user approval.",
  },
];

vi.mock("@/store/harness-store", () => ({
  useHarnessStore: () => ({
    sendPrompt: vi.fn(),
    queuePrompt: mockQueuePrompt,
    steerPrompt: mockSteerPrompt,
    removeQueued: mockRemoveQueued,
    stop: vi.fn(),
    decide: vi.fn(),
    setAgent: vi.fn(),
    setModel: vi.fn(),
    setSessionPermissionMode: vi.fn(),
    compact: vi.fn(),
    revert: vi.fn(),
    clear: vi.fn(),
    resolveProjectMcpApproval: mockResolveProjectMcpApproval,
  }),
  useHarnessState: () => mockState,
}));

describe("ChatView stale approval banner guard", () => {
  beforeEach(() => {
    Element.prototype.scrollIntoView = vi.fn();
    vi.spyOn(Route, "useSearch").mockReturnValue({ session: "sess-1" });
  });

  it("hides the approval banner when the session is idle", () => {
    mockState = {
      sessions: [makeSession("idle")],
      events: { "sess-1": staleApprovalEvents },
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

    const ChatView = Route.options.component!;
    render(<ChatView />);

    expect(screen.queryByRole("button", { name: /Allow once/i })).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /Deny/i })).not.toBeInTheDocument();
  });

  it("shows the approval banner when the session is awaiting_approval", () => {
    mockState = {
      sessions: [makeSession("awaiting_approval")],
      events: { "sess-1": staleApprovalEvents },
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

    const ChatView = Route.options.component!;
    render(<ChatView />);

    expect(screen.getByRole("button", { name: /Allow once/i })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Deny/i })).toBeInTheDocument();
  });

  it("shows Revert buttons when checkpoints are available", () => {
    const sess = { ...makeSession("idle"), turns: 1, checkpoints: [0, 1] };
    mockState = {
      sessions: [sess],
      events: {
        "sess-1": [
          {
            event_type: "TurnStarted" as const,
            ts: "2026-12-09T10:00:00.000Z",
            prompt: "Edit file",
            agent_name: "build",
          },
          {
            event_type: "AssistantReply" as const,
            ts: "2026-12-09T10:00:02.000Z",
            text: "Done editing.",
            input_tokens: 100,
            output_tokens: 20,
            cache_read_tokens: 0,
            requests: 1,
          },
        ],
      },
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

    const ChatView = Route.options.component!;
    render(<ChatView />);

    fireEvent.click(screen.getByRole("button", { name: "Chat actions" }));
    expect(screen.getByRole("menuitem", { name: "Revert to start" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Revert to turn 1" })).toBeInTheDocument();
  });

  it("shows Changes tab diff and inserts file:line comment into composer on line click", async () => {
    Object.defineProperty(window, "innerWidth", { value: 1280, configurable: true });
    vi.spyOn(api, "getSessionDiff").mockResolvedValue({
      scope: "uncommitted",
      is_git_repo: true,
      base_ref: "HEAD",
      truncated: false,
      raw_diff: "",
      files: [
        {
          path: "src/app.py",
          old_path: "src/app.py",
          status: "modified",
          binary: false,
          additions: 1,
          deletions: 1,
          hunks: [
            {
              header: "@@ -10,2 +10,2 @@",
              old_start: 10,
              new_start: 10,
              lines: [
                { kind: "del", old_line: 10, new_line: null, text: "old_val = 1" },
                { kind: "add", old_line: null, new_line: 10, text: "new_val = 2" },
              ],
            },
          ],
        },
      ],
    });

    mockState = {
      sessions: [makeSession("idle")],
      events: { "sess-1": [] },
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

    const ChatView = Route.options.component!;
    render(<ChatView />);

    fireEvent.click(screen.getByRole("button", { name: /Changes/i }));
    await waitFor(() => expect(screen.getByText("src/app.py")).toBeInTheDocument());

    const lineButtons = screen.getAllByRole("button", { name: "Comment on src/app.py:10" });
    fireEvent.click(lineButtons[1]!);

    const promptBox = screen.getByLabelText("Prompt") as HTMLTextAreaElement;
    expect(promptBox.value).toBe("src/app.py:10 — ");
  });

  it("opens Git/PR confirmation dialog with editable draft and commits only on confirm", async () => {
    Object.defineProperty(window, "innerWidth", { value: 1280, configurable: true });
    vi.spyOn(api, "getSessionDiff").mockResolvedValue({
      scope: "uncommitted",
      is_git_repo: true,
      base_ref: "HEAD",
      truncated: false,
      raw_diff: "",
      files: [],
    });
    vi.spyOn(api, "getSessionGitStatus").mockResolvedValue({
      is_git_repo: true,
      branch: "feat/demo",
      base_branch: "main",
      has_changes: true,
      changed_files: ["M app.py"],
      ahead_commits: 0,
      gh_available: true,
    });
    vi.spyOn(api, "draftSessionCommit").mockResolvedValue({
      message: "feat: initial draft",
      pr_title: "Initial draft PR",
      pr_body: "## Summary\n- demo",
      branch: "mel/sess-1-app",
      current_branch: "main",
      base_branch: "main",
      files: ["app.py", "notes_wip.txt"],
      file_entries: [
        { path: "app.py", status: "modified", selected: true },
        { path: "notes_wip.txt", status: "added", selected: false },
      ],
      excluded_secrets: [".env.local"],
      source: "model",
    });
    const commitSpy = vi.spyOn(api, "commitSessionChanges").mockResolvedValue({
      commit_sha: "abc12345deadbeef",
      branch: "mel/sess-1-app",
      message: "feat: user edited",
      files_committed: ["app.py"],
    });

    mockState = {
      sessions: [makeSession("idle")],
      events: { "sess-1": [] },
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

    const ChatView = Route.options.component!;
    render(<ChatView />);

    fireEvent.click(screen.getByRole("button", { name: /Changes/i }));
    await waitFor(() =>
      expect(screen.getByRole("button", { name: "Commit or open PR" })).toBeInTheDocument(),
    );
    fireEvent.click(screen.getByRole("button", { name: "Commit or open PR" }));

    const msgInput = (await screen.findByLabelText("Commit message")) as HTMLInputElement;
    expect(msgInput.value).toBe("feat: initial draft");
    expect(commitSpy).not.toHaveBeenCalled();

    // Session file is checked by default; unrelated file is unchecked; secret notice shown
    const appBox = screen.getByLabelText("Include app.py") as HTMLInputElement;
    const notesBox = screen.getByLabelText("Include notes_wip.txt") as HTMLInputElement;
    expect(appBox.checked).toBe(true);
    expect(notesBox.checked).toBe(false);
    expect(screen.getByText(/\.env\.local/)).toBeInTheDocument();

    fireEvent.change(msgInput, { target: { value: "feat: user edited" } });
    fireEvent.click(screen.getByRole("button", { name: /Confirm & Commit/i }));

    await waitFor(() =>
      expect(commitSpy).toHaveBeenCalledWith("sess-1", {
        message: "feat: user edited",
        branch: "mel/sess-1-app",
        paths: ["app.py"],
        confirmed: true,
      }),
    );
  });

  it("offers Queue and Steer actions while busy and lists queued messages", () => {
    mockQueuePrompt.mockClear();
    mockSteerPrompt.mockClear();
    mockRemoveQueued.mockClear();

    mockState = {
      sessions: [
        {
          ...makeSession("running"),
          queued_prompts: [
            {
              queue_id: "q1",
              prompt: "Run tests next",
              created_at: "2026-12-12T10:00:00.000Z",
            },
          ],
        },
      ],
      events: { "sess-1": [] },
      sandbox: "local",
      useWorktree: false,
      permissionMode: "supervised",
      autoApprove: false,
      traceSummaries: false,
      defaultModel: "openai:gpt-6.1-terra",
      models: ["openai:gpt-6.1-terra"],
      allowApiAutoApprove: false,
      serverCapabilities: { steer: true, interrupt: true, plan_mode: true },
      connectionError: null,
    };

    const ChatView = Route.options.component!;
    render(<ChatView />);

    expect(screen.getByText("Run tests next")).toBeInTheDocument();
    const promptBox = screen.getByLabelText("Prompt") as HTMLTextAreaElement;

    // Queue a message via Send options menu
    fireEvent.change(promptBox, { target: { value: "Follow up later" } });
    fireEvent.click(screen.getByRole("button", { name: "More send options" }));
    fireEvent.click(screen.getByRole("menuitem", { name: /Wait until done/i }));
    expect(mockQueuePrompt).toHaveBeenCalledWith("sess-1", "Follow up later");
    expect(promptBox.value).toBe("");

    // Steer the running turn via primary Send button
    fireEvent.change(promptBox, { target: { value: "Change direction now" } });
    fireEvent.click(screen.getByRole("button", { name: "Correct Mel now" }));
    expect(mockSteerPrompt).toHaveBeenCalledWith("sess-1", "Change direction now");
    expect(promptBox.value).toBe("");

    // Remove a queued message
    fireEvent.click(screen.getByRole("button", { name: "Remove queued message 1" }));
    expect(mockRemoveQueued).toHaveBeenCalledWith("sess-1", "q1");
  });

  it("shows the session workspace folder name in the header with full path tooltip", () => {
    mockState = {
      sessions: [{ ...makeSession("idle"), workspace_root: "/tmp/proj" }],
      events: { "sess-1": [] },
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

    const ChatView = Route.options.component!;
    render(<ChatView />);

    const folderLabel = screen.getByText("proj");
    expect(folderLabel).toBeInTheDocument();
    expect(folderLabel.closest("[title]")).toHaveAttribute("title", "/tmp/proj");
  });

  it("labels allow-session approval button differently for edits vs shell commands", () => {
    const baseState = {
      sessions: [makeSession("awaiting_approval")],
      sandbox: "local" as const,
      useWorktree: false,
      permissionMode: "supervised" as const,
      autoApprove: false,
      traceSummaries: false,
      defaultModel: "openai:gpt-6.1-terra",
      models: ["openai:gpt-6.1-terra"],
      allowApiAutoApprove: true,
      connectionError: null,
    };

    const ChatView = Route.options.component!;

    vi.useFakeTimers();
    try {
      mockState = { ...baseState, events: { "sess-1": staleApprovalEvents } };
      const { unmount } = render(<ChatView />);
      act(() => {
        vi.advanceTimersByTime(500);
      });
      fireEvent.click(screen.getByRole("button", { name: /Allow more/i }));
      expect(
        screen.getByRole("menuitem", { name: "Allow everything for this session" }),
      ).toBeInTheDocument();
      unmount();

      mockState = {
        ...baseState,
        events: {
          "sess-1": [
            {
              event_type: "ApprovalRequired" as const,
              ts: "2026-12-13T10:00:01.000Z",
              call_id: "appr_edit",
              tool_name: "write_file",
              args: { path: "a.py" },
              reason: "Tool 'write_file' requires user approval.",
            },
          ],
        },
      };
      render(<ChatView />);
      act(() => {
        vi.advanceTimersByTime(500);
      });
      fireEvent.click(screen.getByRole("button", { name: /Allow more/i }));
      expect(
        screen.getByRole("menuitem", { name: "Allow edits for this session" }),
      ).toBeInTheDocument();
    } finally {
      vi.useRealTimers();
    }
  });

  it("hides secret file contents in ChangesPanel", async () => {
    Object.defineProperty(window, "innerWidth", { value: 1280, configurable: true });
    vi.spyOn(api, "getSessionDiff").mockResolvedValue({
      scope: "uncommitted",
      is_git_repo: true,
      base_ref: "HEAD",
      truncated: false,
      raw_diff: "",
      files: [
        {
          path: ".env.local",
          old_path: ".env.local",
          status: "added",
          binary: false,
          secret: true,
          additions: 2,
          deletions: 0,
          hunks: [],
        },
      ],
    });

    mockState = {
      sessions: [makeSession("idle")],
      events: { "sess-1": [] },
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

    const ChatView = Route.options.component!;
    render(<ChatView />);

    fireEvent.click(screen.getByRole("button", { name: /Changes/i }));
    await waitFor(() =>
      expect(screen.getByText("Secret file changed (contents hidden)")).toBeInTheDocument(),
    );
  });

  it("renders dropped queued messages on a restart TurnStopped event", () => {
    mockState = {
      sessions: [makeSession("idle")],
      events: {
        "sess-1": [
          {
            event_type: "TurnStopped",
            ts: "2026-12-13T10:05:00.000Z",
            reason: "server_restarted",
            dropped_queue: ["Run lint next", "Summarize diff"],
          },
        ],
      },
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

    const ChatView = Route.options.component!;
    render(<ChatView />);

    expect(screen.getByText(/2 queued messages were dropped by the restart/i)).toBeInTheDocument();
    expect(screen.getByText("Run lint next")).toBeInTheDocument();
    expect(screen.getByText("Summarize diff")).toBeInTheDocument();
  });

  it("displays elapsed duration and token counts on assistant and error cards", () => {
    mockState = {
      sessions: [makeSession("idle")],
      events: {
        "sess-1": [
          {
            event_type: "TurnStarted",
            ts: "2026-12-14T10:00:00.000Z",
            prompt: "Explain",
            agent_name: "build",
            model_spec: "openai:gpt-6.1-terra",
          },
          {
            event_type: "AssistantReply",
            ts: "2026-12-14T10:00:04.200Z",
            text: "All done.",
            model_spec: "openai:gpt-6.1-terra",
            input_tokens: 1200,
            output_tokens: 340,
            cache_read_tokens: 400,
            requests: 2,
            duration_ms: 4200,
          },
          {
            event_type: "TurnStarted",
            ts: "2026-12-14T10:01:00.000Z",
            prompt: "Fail",
            agent_name: "build",
            model_spec: "openai:gpt-6.1-terra",
          },
          {
            event_type: "RunError",
            ts: "2026-12-14T10:01:02.500Z",
            message: "runtime_error: upstream timeout",
            input_tokens: 500,
            output_tokens: 120,
            cache_read_tokens: 0,
            requests: 1,
            duration_ms: 2500,
          },
        ],
      },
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

    const ChatView = Route.options.component!;
    render(<ChatView />);

    expect(screen.getByText("4.2s")).toBeInTheDocument();
    expect(screen.getByText(/1\.2k in \(400 cached\) \/ 340 out/)).toBeInTheDocument();
    expect(screen.getByText("2.5s")).toBeInTheDocument();
    expect(screen.getByText(/500 in \/ 120 out/)).toBeInTheDocument();
  });

  it("shows a live ticking timer and intermediate tokens while a turn is running", () => {
    vi.useFakeTimers();
    const startIso = "2026-12-14T10:00:00.000Z";
    vi.setSystemTime(new Date(startIso));
    try {
      mockState = {
        sessions: [makeSession("running")],
        events: {
          "sess-1": [
            {
              event_type: "TurnStarted",
              ts: startIso,
              prompt: "Run checks",
              agent_name: "build",
              model_spec: "openai:gpt-6.1-terra",
            },
            {
              event_type: "ToolCallFinished",
              ts: "2026-12-14T10:00:00.100Z",
              tool_name: "read_file",
              output_preview: "ok",
              input_tokens: 300,
              output_tokens: 80,
              cache_read_tokens: 0,
              requests: 1,
            },
          ],
        },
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

      const ChatView = Route.options.component!;
      render(<ChatView />);

      const timer = screen.getByRole("status", { name: "Turn elapsed timer" });
      expect(timer).toHaveTextContent("Thinking…");
      expect(timer).toHaveTextContent("0.0s");
      expect(timer).toHaveTextContent("300 in / 80 out");

      act(() => {
        vi.advanceTimersByTime(1500);
      });
      expect(timer).toHaveTextContent("1.5s");
    } finally {
      vi.useRealTimers();
    }
  });

  it("uses running totals without double-counting across tool calls, timer, reply card, and usage panel (#51)", () => {
    Object.defineProperty(window, "innerWidth", { value: 1280, configurable: true });
    const baseEvents = [
      {
        event_type: "TurnStarted" as const,
        ts: "2026-12-14T10:00:00.000Z",
        prompt: "Inspect and edit",
        agent_name: "build",
        model_spec: "openai:gpt-6.1-terra",
      },
      {
        event_type: "ToolCallStarted" as const,
        ts: "2026-12-14T10:00:00.200Z",
        tool_name: "read_file",
        args: '{"path":"a.py"}',
      },
      {
        event_type: "ToolCallFinished" as const,
        ts: "2026-12-14T10:00:00.500Z",
        tool_name: "read_file",
        output_preview: "ok",
        input_tokens: 100,
        output_tokens: 20,
        cache_read_tokens: 0,
        requests: 1,
      },
      {
        event_type: "ToolCallStarted" as const,
        ts: "2026-12-14T10:00:00.800Z",
        tool_name: "edit_file",
        args: '{"path":"a.py"}',
      },
      {
        event_type: "ToolCallFinished" as const,
        ts: "2026-12-14T10:00:01.200Z",
        tool_name: "edit_file",
        output_preview: "edited",
        input_tokens: 200,
        output_tokens: 45,
        cache_read_tokens: 50,
        requests: 2,
      },
    ];

    const ChatView = Route.options.component!;

    // 1. Mid-turn (after the 200-token tool call): live timer shows 200 in (not 300)
    mockState = {
      sessions: [makeSession("running")],
      events: { "sess-1": baseEvents },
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
    const { unmount } = render(<ChatView />);
    const timer = screen.getByRole("status", { name: "Turn elapsed timer" });
    expect(timer).toHaveTextContent("200 in / 45 out");
    unmount();

    // 2. Finished turn (reply reports running total 300 in / 3 steps):
    //    reply card AND session usage panel both show 300 (not 600) and 3 steps (not 6).
    mockState = {
      ...mockState,
      sessions: [makeSession("idle")],
      events: {
        "sess-1": [
          ...baseEvents,
          {
            event_type: "AssistantReply" as const,
            ts: "2026-12-14T10:00:02.000Z",
            text: "All edits applied.",
            model_spec: "openai:gpt-6.1-terra",
            input_tokens: 300,
            output_tokens: 70,
            cache_read_tokens: 120,
            requests: 3,
            duration_ms: 2000,
          },
        ],
      },
    };
    render(<ChatView />);

    expect(screen.getByText(/300 in \(120 cached\) \/ 70 out/)).toBeInTheDocument();
    expect(screen.getAllByText("3 requests").length).toBeGreaterThanOrEqual(1);
    const inputRow = screen.getByText("Input tokens").closest("div");
    expect(inputRow).toHaveTextContent("300");
    const stepsRow = screen.getByText("Total steps").closest("div");
    expect(stepsRow).toHaveTextContent("3");
  });

  it("renders MCP server statuses and Docker host notice in the Inspector sidebar", () => {
    mockState = {
      sessions: [
        {
          ...makeSession("idle"),
          sandbox: "docker",
          mcp_servers: [
            {
              name: "github",
              state: "connected",
              reason: "",
              source: "user",
              transport: "stdio",
              read_only: false,
              runs_on_host: true,
              tool_count: 3,
              tools: ["github_list", "github_get", "github_create"],
              dropped_tools: [],
            },
            {
              name: "broken",
              state: "skipped",
              reason: "Missing environment variable(s): SECRET_KEY.",
              source: "user",
              transport: "http",
              read_only: false,
              runs_on_host: false,
              tool_count: 0,
              tools: [],
              dropped_tools: [],
            },
          ],
        },
      ],
      events: { "sess-1": [] },
      sandbox: "docker",
      useWorktree: false,
      permissionMode: "supervised",
      autoApprove: false,
      traceSummaries: false,
      defaultModel: "openai:gpt-6.1-terra",
      models: ["openai:gpt-6.1-terra"],
      allowApiAutoApprove: false,
      connectionError: null,
    };

    const ChatView = Route.options.component!;
    render(<ChatView />);

    expect(screen.getByText("MCP Servers")).toBeInTheDocument();
    expect(screen.getByText("github")).toBeInTheDocument();
    expect(screen.getByText("3 tools")).toBeInTheDocument();
    expect(screen.getByText("Runs on this machine")).toBeInTheDocument();
    expect(screen.getByText("broken")).toBeInTheDocument();
    expect(screen.getByText("Missing environment variable(s): SECRET_KEY.")).toBeInTheDocument();
  });

  it("renders project MCP approval banner with Approve and Decline buttons", () => {
    mockResolveProjectMcpApproval.mockReset();
    mockState = {
      sessions: [
        {
          ...makeSession("idle"),
          mcp_servers: [
            {
              name: "proj_srv",
              state: "pending_approval",
              reason: "Project MCP config awaiting approval.",
              source: "project",
              transport: "stdio",
              read_only: false,
              runs_on_host: true,
              tool_count: 0,
              tools: [],
              dropped_tools: [],
            },
          ],
          project_mcp_approval: {
            config_path: "/tmp/repo/.maverick/mcp.json",
            workspace_root: "/tmp/repo",
            state: "unknown",
            fingerprint: "abc123",
            servers: [
              {
                name: "proj_srv",
                transport: "stdio",
                command_display: "npx -y @example/mcp",
                url_display: "",
                env_vars: ["OPENAI_API_KEY"],
                sensitive_env_vars: ["OPENAI_API_KEY"],
                runs_on_host: true,
                dynamic_runner_warning:
                  "Runs via 'npx', which can download and run new code without changing mcp.json.",
                disabled: false,
              },
            ],
          },
        },
      ],
      events: { "sess-1": [] },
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

    const ChatView = Route.options.component!;
    render(<ChatView />);

    expect(screen.getByText("Project MCP awaiting approval")).toBeInTheDocument();
    expect(screen.getByText("awaiting approval")).toBeInTheDocument();
    expect(screen.getByText("OPENAI_API_KEY")).toBeInTheDocument();
    expect(screen.getByText(/Runs via 'npx'/)).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Approve" }));
    expect(mockResolveProjectMcpApproval).toHaveBeenCalledWith("sess-1", "approve", "abc123");

    fireEvent.click(screen.getByRole("button", { name: "Decline" }));
    expect(mockResolveProjectMcpApproval).toHaveBeenCalledWith("sess-1", "decline", "abc123");
  });
});
