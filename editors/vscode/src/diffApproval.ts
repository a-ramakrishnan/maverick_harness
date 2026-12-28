import * as vscode from "vscode";

import {
  ApprovalDecision,
  ApprovalRequiredEvent,
  FileEditPreview,
} from "./types";

export const MEL_DIFF_SCHEME = "mel-diff";

const BUILTIN_TOOL_NAMES = new Set([
  "read_file",
  "glob_files",
  "grep_search",
  "load_skill",
  "recall_output",
  "write_file",
  "edit_file",
  "run_bash",
  "delegate_task",
  "web_fetch",
  "web_search",
]);

export interface ApprovalChoice {
  label: string;
  decision: ApprovalDecision;
}

/**
 * Pure helper: determine whether a file edit preview can be rendered in `vscode.diff`,
 * or return a clear human-readable reason why it cannot.
 */
export function describePreviewIssue(preview: FileEditPreview | null | undefined): string | null {
  if (!preview) return "No file diff preview was provided by the server.";
  if (preview.error) return `Preview unavailable: ${preview.error}`;
  if (preview.is_binary) return `Binary file (${preview.path || "unknown"}) cannot be shown in a text diff.`;
  if (preview.too_large) return `File (${preview.path || "unknown"}) exceeds the diff preview size cap.`;
  if (preview.proposed === null) return "Proposed file content is unavailable.";
  return null;
}

/**
 * Pure helper: build the ordered approval action buttons for a tool approval prompt.
 */
export function buildApprovalChoices(
  approval: ApprovalRequiredEvent,
  allowApiAutoApprove: boolean,
): ApprovalChoice[] {
  const isProvenance =
    approval.policy_source === "provenance" || (approval.provenance?.length ?? 0) > 0;
  const isOnceOnly = Boolean(approval.once_only || approval.hard_floor || isProvenance);
  const isEditTool = approval.tool_name === "write_file" || approval.tool_name === "edit_file";
  const isPerToolAllow =
    approval.tool_name === "web_fetch" ||
    approval.tool_name === "web_search" ||
    !BUILTIN_TOOL_NAMES.has(approval.tool_name);

  const choices: ApprovalChoice[] = [
    { label: isOnceOnly ? "Allow once" : "Allow Once", decision: "allow" },
  ];

  const canAllowGitViewing =
    !isOnceOnly &&
    approval.tool_name === "run_bash" &&
    Boolean(approval.git_viewing_session_eligible);
  if (canAllowGitViewing) {
    choices.push({
      label: "Allow Git viewing commands in this session",
      decision: "allow_git_viewing_session",
    });
  }

  if (isProvenance) {
    const plural = (approval.provenance?.length ?? 0) > 1;
    choices.push({
      label: plural ? "Allow files until changed" : "Allow file until changed",
      decision: "allow_until_changed",
    });
  } else if (!isOnceOnly && allowApiAutoApprove) {
    const sessionLabel = isEditTool
      ? "Allow edits for session"
      : isPerToolAllow
        ? `Allow ${approval.tool_name} for session`
        : "Allow all for session";
    choices.push({ label: sessionLabel, decision: "allow_session" });
  }

  choices.push({ label: "Deny", decision: "deny" });
  return choices;
}

/**
 * Pure helper: format the headline & detail for a command or tool approval dialog.
 */
export function formatToolApprovalMessage(approval: ApprovalRequiredEvent): {
  title: string;
  detail: string;
} {
  const risk = approval.risk_class ? `[${approval.risk_class}] ` : "";
  const title = `Mel Approval Required — ${risk}${approval.tool_name}`;
  const detailLines: string[] = [];

  if (approval.reason) {
    detailLines.push(approval.reason);
  }
  if (approval.provenance && approval.provenance.length > 0) {
    for (const item of approval.provenance) {
      detailLines.push(`Agent-written file: ${item.display_path} (${item.reason_note})`);
    }
  }
  const cmd = approval.args["command"];
  const url = approval.args["url"];
  const targetPath = approval.args["path"];
  if (typeof cmd === "string" && cmd.trim()) {
    detailLines.push(`Command: ${cmd.trim().slice(0, 400)}`);
  } else if (typeof url === "string" && url.trim()) {
    detailLines.push(`URL: ${url.trim().slice(0, 400)}`);
  } else if (typeof targetPath === "string" && targetPath.trim()) {
    detailLines.push(`Path: ${targetPath.trim()}`);
  } else {
    const json = JSON.stringify(approval.args);
    if (json && json !== "{}") {
      detailLines.push(`Args: ${json.slice(0, 400)}`);
    }
  }

  return {
    title,
    detail: detailLines.join("\n"),
  };
}

/**
 * Virtual read-only content provider backing `mel-diff://` URIs for VS Code diff editors.
 */
export class MelDiffContentProvider implements vscode.TextDocumentContentProvider {
  private readonly contents = new Map<string, string>();
  private readonly emitter = new vscode.EventEmitter<vscode.Uri>();
  readonly onDidChange = this.emitter.event;

  setContent(uri: vscode.Uri, text: string): void {
    this.contents.set(uri.toString(), text);
    this.emitter.fire(uri);
  }

  clearPrefix(prefix: string): void {
    for (const key of Array.from(this.contents.keys())) {
      if (key.startsWith(prefix)) {
        this.contents.delete(key);
      }
    }
  }

  provideTextDocumentContent(uri: vscode.Uri): string {
    return this.contents.get(uri.toString()) ?? "";
  }

  dispose(): void {
    this.contents.clear();
    this.emitter.dispose();
  }
}

/**
 * Coordinates native VS Code diff previews and approval dialogs with the active Mel session.
 */
export class ApprovalCoordinator {
  private readonly diffProvider: MelDiffContentProvider;
  private readonly activeCalls = new Map<string, ApprovalRequiredEvent>();

  constructor(diffProvider: MelDiffContentProvider) {
    this.diffProvider = diffProvider;
  }

  getPendingApproval(callId: string): ApprovalRequiredEvent | undefined {
    return this.activeCalls.get(callId);
  }

  markResolved(callId: string): void {
    this.activeCalls.delete(callId);
    this.diffProvider.clearPrefix(`${MEL_DIFF_SCHEME}:/original/${callId}/`);
    this.diffProvider.clearPrefix(`${MEL_DIFF_SCHEME}:/proposed/${callId}/`);
  }

  async openDiffForApproval(approval: ApprovalRequiredEvent): Promise<string | null> {
    const issue = describePreviewIssue(approval.preview);
    if (issue) {
      return issue;
    }
    const preview = approval.preview!;
    const relPath = (preview.path || String(approval.args["path"] ?? "file")).replace(/^\/+/, "");
    const origUri = vscode.Uri.from({
      scheme: MEL_DIFF_SCHEME,
      path: `/original/${approval.call_id}/${relPath}`,
    });
    const propUri = vscode.Uri.from({
      scheme: MEL_DIFF_SCHEME,
      path: `/proposed/${approval.call_id}/${relPath}`,
    });

    this.diffProvider.setContent(origUri, preview.original ?? "");
    this.diffProvider.setContent(propUri, preview.proposed ?? "");

    const label = preview.is_new
      ? `Mel New File: ${relPath}`
      : `Mel Proposed Edit: ${relPath}`;
    await vscode.commands.executeCommand("vscode.diff", origUri, propUri, label, {
      preview: true,
    });
    return null;
  }

  /**
   * Present a native VS Code approval UI for `approval`.
   *
   * - For `write_file` / `edit_file`: opens VS Code's native diff editor and shows
   *   a non-modal notification with Allow / Deny buttons so the user can inspect the diff.
   * - For commands and other tools: opens a dialog displaying the risk class, reason,
   *   and provenance details. Dismissing the dialog leaves the approval pending in the panel.
   */
  async promptForApproval(
    approval: ApprovalRequiredEvent,
    options: {
      allowApiAutoApprove: boolean;
      onDecide: (callId: string, decision: ApprovalDecision) => Promise<void>;
    },
  ): Promise<void> {
    if (this.activeCalls.has(approval.call_id)) {
      return;
    }
    this.activeCalls.set(approval.call_id, approval);

    const isEditTool =
      approval.tool_name === "write_file" || approval.tool_name === "edit_file";
    const choices = buildApprovalChoices(approval, options.allowApiAutoApprove);
    const labels = choices.map((c) => c.label);

    if (isEditTool) {
      const previewIssue = await this.openDiffForApproval(approval);
      const targetPath =
        approval.preview?.path || String(approval.args["path"] ?? "file");
      const risk = approval.risk_class ? `[${approval.risk_class}] ` : "";
      const headline = previewIssue
        ? `Mel ${risk}${approval.tool_name} (${targetPath}) — ${previewIssue}`
        : `Mel ${risk}${approval.tool_name}: review diff for ${targetPath}`;

      const picked = await vscode.window.showInformationMessage(headline, ...labels);
      if (!picked || !this.activeCalls.has(approval.call_id)) {
        return;
      }
      const chosen = choices.find((c) => c.label === picked);
      if (chosen) {
        await options.onDecide(approval.call_id, chosen.decision);
      }
      return;
    }

    const { title, detail } = formatToolApprovalMessage(approval);
    const picked = await vscode.window.showWarningMessage(
      title,
      { modal: true, detail },
      ...labels,
    );
    if (!picked || !this.activeCalls.has(approval.call_id)) {
      return;
    }
    const chosen = choices.find((c) => c.label === picked);
    if (chosen) {
      await options.onDecide(approval.call_id, chosen.decision);
    }
  }
}
