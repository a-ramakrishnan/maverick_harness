import { beforeEach, describe, expect, it, vi } from "vitest";

const executeCommandMock = vi.fn();
const showInfoMock = vi.fn();
const showWarnMock = vi.fn();

vi.mock("vscode", () => {
  class FakeEventEmitter<T> {
    private listeners: Array<(e: T) => void> = [];
    event = (cb: (e: T) => void) => {
      this.listeners.push(cb);
      return { dispose: () => {} };
    };
    fire(val: T) {
      for (const l of this.listeners) l(val);
    }
    dispose() {
      this.listeners = [];
    }
  }
  return {
    EventEmitter: FakeEventEmitter,
    Uri: {
      from: ({ scheme, path }: { scheme: string; path: string }) => ({
        scheme,
        path,
        toString: () => `${scheme}:${path}`,
      }),
    },
    commands: {
      executeCommand: (...args: unknown[]) => executeCommandMock(...args),
    },
    window: {
      showInformationMessage: (...args: unknown[]) => showInfoMock(...args),
      showWarningMessage: (...args: unknown[]) => showWarnMock(...args),
    },
  };
});

import {
  ApprovalCoordinator,
  buildApprovalChoices,
  describePreviewIssue,
  formatToolApprovalMessage,
  MelDiffContentProvider,
} from "../src/diffApproval";
import { ApprovalRequiredEvent } from "../src/types";

describe("diffApproval", () => {
  beforeEach(() => {
    executeCommandMock.mockReset();
    showInfoMock.mockReset();
    showWarnMock.mockReset();
  });

  it("flags binary, too-large, and error previews cleanly", () => {
    expect(describePreviewIssue(null)).toMatch(/No file diff preview/);
    expect(
      describePreviewIssue({
        path: "a.bin",
        is_new: false,
        is_binary: true,
        too_large: false,
        original: null,
        proposed: null,
      }),
    ).toMatch(/Binary file/);
    expect(
      describePreviewIssue({
        path: "big.txt",
        is_new: false,
        is_binary: false,
        too_large: true,
        original: null,
        proposed: null,
      }),
    ).toMatch(/exceeds the diff preview size cap/);
    expect(
      describePreviewIssue({
        path: "a.py",
        is_new: false,
        is_binary: false,
        too_large: false,
        original: "a\n",
        proposed: "b\n",
      }),
    ).toBeNull();
  });

  it("opens vscode.diff for edit_file approvals and resolves Allow once", async () => {
    const provider = new MelDiffContentProvider();
    const coordinator = new ApprovalCoordinator(provider);
    const decided: Array<{ callId: string; decision: string }> = [];

    showInfoMock.mockResolvedValue("Allow Once");

    const approval: ApprovalRequiredEvent = {
      event_type: "ApprovalRequired",
      ts: "2026-12-22T00:00:00Z",
      call_id: "call_edit_1",
      tool_name: "edit_file",
      args: { path: "src/app.py", old_text: "x = 1", new_text: "x = 2" },
      reason: "Supervised mode requires approval for edit_file",
      risk_class: "write_local",
      preview: {
        path: "src/app.py",
        is_new: false,
        is_binary: false,
        too_large: false,
        original: "x = 1\n",
        proposed: "x = 2\n",
      },
    };

    await coordinator.promptForApproval(approval, {
      allowApiAutoApprove: false,
      onDecide: async (callId, decision) => {
        decided.push({ callId, decision });
      },
    });

    expect(executeCommandMock).toHaveBeenCalledTimes(1);
    const [cmd, origUri, propUri, title] = executeCommandMock.mock.calls[0]!;
    expect(cmd).toBe("vscode.diff");
    expect(title).toContain("src/app.py");
    expect(provider.provideTextDocumentContent(origUri)).toBe("x = 1\n");
    expect(provider.provideTextDocumentContent(propUri)).toBe("x = 2\n");
    expect(decided).toEqual([{ callId: "call_edit_1", decision: "allow" }]);

    coordinator.markResolved("call_edit_1");
    expect(provider.provideTextDocumentContent(origUri)).toBe("");
  });

  it("opens modal dialog showing risk class and provenance for run_bash", async () => {
    const provider = new MelDiffContentProvider();
    const coordinator = new ApprovalCoordinator(provider);
    const decided: Array<{ callId: string; decision: string }> = [];

    showWarnMock.mockResolvedValue("Allow file until changed");

    const approval: ApprovalRequiredEvent = {
      event_type: "ApprovalRequired",
      ts: "2026-12-22T00:00:00Z",
      call_id: "call_bash_1",
      tool_name: "run_bash",
      args: { command: "python3 helper.py" },
      reason: "Command runs an agent-written file",
      risk_class: "exec",
      policy_source: "provenance",
      once_only: true,
      provenance: [
        {
          path: "/repo/helper.py",
          display_path: "helper.py",
          in_workspace: true,
          origin: "write_file",
          created_at: "2026-12-22T00:00:00Z",
          size_bytes: 42,
          is_binary: false,
          preview_lines: ["print('hi')"],
          total_lines: 1,
          truncated: false,
          reason_note: "Written by write_file",
        },
      ],
    };

    const msg = formatToolApprovalMessage(approval);
    expect(msg.title).toContain("[exec]");
    expect(msg.detail).toContain("python3 helper.py");
    expect(msg.detail).toContain("helper.py");

    const choices = buildApprovalChoices(approval, true);
    expect(choices.map((c) => c.decision)).toEqual([
      "allow",
      "allow_until_changed",
      "deny",
    ]);

    await coordinator.promptForApproval(approval, {
      allowApiAutoApprove: true,
      onDecide: async (callId, decision) => {
        decided.push({ callId, decision });
      },
    });

    expect(executeCommandMock).not.toHaveBeenCalled();
    expect(showWarnMock).toHaveBeenCalledTimes(1);
    const [headline, opts] = showWarnMock.mock.calls[0]!;
    expect(headline).toContain("[exec]");
    expect(opts.modal).toBe(true);
    expect(decided).toEqual([
      { callId: "call_bash_1", decision: "allow_until_changed" },
    ]);
  });

  it("offers 'Allow Git viewing commands in this session' in VS Code modal dialog when eligible", async () => {
    const provider = new MelDiffContentProvider();
    const coordinator = new ApprovalCoordinator(provider);
    const decided: Array<{ callId: string; decision: string }> = [];

    showWarnMock.mockResolvedValue("Allow Git viewing commands in this session");

    const approval: ApprovalRequiredEvent = {
      event_type: "ApprovalRequired",
      ts: "2026-12-28T09:10:00Z",
      call_id: "call_git_vsc",
      tool_name: "run_bash",
      args: { command: "git status" },
      reason: "Supervised mode requires approval for run_bash",
      risk_class: "exec",
      git_viewing_session_eligible: true,
    };

    const choices = buildApprovalChoices(approval, false);
    expect(choices.map((c) => c.label)).toContain(
      "Allow Git viewing commands in this session",
    );

    await coordinator.promptForApproval(approval, {
      allowApiAutoApprove: false,
      onDecide: async (callId, decision) => {
        decided.push({ callId, decision });
      },
    });
    expect(decided).toEqual([
      { callId: "call_git_vsc", decision: "allow_git_viewing_session" },
    ]);

    const ineligible = buildApprovalChoices(
      { ...approval, git_viewing_session_eligible: false },
      false,
    );
    expect(ineligible.map((c) => c.decision)).not.toContain(
      "allow_git_viewing_session",
    );
  });
});
