import { render, screen } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";

import type { SessionInfo } from "@/api/client";
import { Route } from "@/routes/index";
import type { HarnessState } from "@/store/harness-store";

let mockState: HarnessState;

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
    stop: vi.fn(),
    decide: vi.fn(),
    setAgent: vi.fn(),
    setModel: vi.fn(),
    setSessionPermissionMode: vi.fn(),
    compact: vi.fn(),
    revert: vi.fn(),
    clear: vi.fn(),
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

    expect(screen.getByRole("button", { name: "Revert to start" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Revert to turn 1" })).toBeInTheDocument();
  });
});
