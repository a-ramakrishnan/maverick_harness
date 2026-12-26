import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import type { ProjectLspApprovalSummary, SessionInfo } from "@/api/client";
import { Inspector } from "@/components/chat/Inspector";
import { VscodePanelApp } from "@/vscode/VscodePanelApp";
import type { PanelSnapshot, VsCodeApi, WebviewToExtensionMessage } from "@/vscode/protocol";

const SAMPLE_LSP_APPROVAL: ProjectLspApprovalSummary = {
  status: "unknown",
  needs_approval: true,
  fingerprint: "fp-lsp-1234",
  artifacts: [
    { kind: "python_server", label: "python server", path: ".venv/bin/pyright-langserver" },
    { kind: "python", label: "project Python", path: ".venv/bin/python" },
  ],
  summary: "Project LSP artifacts in /repo",
  workspace_root: "/repo",
};

describe("M40 Project LSP approval UI", () => {
  it("renders project LSP approval in Web UI Inspector and calls approve/decline with fingerprint", () => {
    const onResolve = vi.fn();
    render(
      <Inspector
        sessionId="sess-1"
        refreshKey={1}
        pins={[]}
        todos={[]}
        usage={{
          input_tokens: 0,
          output_tokens: 0,
          cache_read_tokens: 0,
          requests: 0,
          tool_calls: [],
        }}
        mcpServers={[]}
        projectLspApproval={SAMPLE_LSP_APPROVAL}
        onResolveProjectLsp={onResolve}
        onCommentLine={vi.fn()}
      />,
    );

    expect(screen.getByText("Project LSP awaiting approval")).toBeTruthy();
    expect(screen.getByText(".venv/bin/pyright-langserver")).toBeTruthy();

    fireEvent.click(screen.getByRole("button", { name: "Approve LSP" }));
    expect(onResolve).toHaveBeenCalledWith("approve", "fp-lsp-1234");

    fireEvent.click(screen.getByRole("button", { name: "Decline" }));
    expect(onResolve).toHaveBeenCalledWith("decline", "fp-lsp-1234");
  });

  it("renders changed project LSP approval card in VS Code panel and posts resolveProjectLsp", () => {
    const posted: WebviewToExtensionMessage[] = [];
    const vscodeApi: VsCodeApi = {
      postMessage: (m) => posted.push(m),
      getState: () => undefined,
      setState: () => {},
    };
    const changedApproval: ProjectLspApprovalSummary = {
      ...SAMPLE_LSP_APPROVAL,
      status: "changed",
      fingerprint: "fp-lsp-changed-99",
    };
    const session: SessionInfo = {
      session_id: "vs-1",
      title: "Test Session",
      agent_name: "build",
      model_spec: "openai:gpt-4o-mini",
      sandbox: "local",
      auto_approve: false,
      status: "idle",
      turns: 0,
      input_tokens: 0,
      output_tokens: 0,
      cache_read_tokens: 0,
      requests: 0,
      project_lsp_approval: changedApproval,
    };
    const snapshot: PanelSnapshot = {
      serverState: "ready",
      serverError: null,
      serverVersion: "0.11.0",
      attachMode: false,
      workspaceRoot: "/repo",
      sessions: [session],
      activeSessionId: "vs-1",
      activeSession: session,
      readOnly: false,
      readOnlyReason: null,
      events: [],
      streaming: false,
      models: ["openai:gpt-4o-mini"],
      unavailableProviders: {},
      roles: [],
      workers: [],
      allowApiAutoApprove: false,
      pendingApproval: null,
      pendingQuestion: null,
      notice: null,
    };

    render(<VscodePanelApp vscodeApi={vscodeApi} initialSnapshot={snapshot} />);

    expect(screen.getByText("Project LSP changed since approval")).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Approve LSP" }));
    expect(posted).toContainEqual({
      type: "resolveProjectLsp",
      decision: "approve",
      fingerprint: "fp-lsp-changed-99",
    });

    fireEvent.click(screen.getByRole("button", { name: "Decline" }));
    expect(posted).toContainEqual({
      type: "resolveProjectLsp",
      decision: "decline",
      fingerprint: "fp-lsp-changed-99",
    });
  });
});
