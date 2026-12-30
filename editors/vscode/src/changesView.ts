import * as childProcess from "node:child_process";
import * as fs from "node:fs";
import * as path from "node:path";
import { promisify } from "node:util";
import * as vscode from "vscode";

import { MelApiClient } from "./apiClient";
import { MEL_DIFF_SCHEME, MelDiffContentProvider } from "./diffApproval";
import { CheckpointRecord, DiffScope, FileDiff, SessionDiff } from "./types";

const execFileAsync = promisify(childProcess.execFile);

export type ChangesTreeItem =
  | { kind: "section"; id: string; label: string; description?: string }
  | {
      kind: "file";
      file: FileDiff;
      baseObject: string;
      headObject: string;
      sessionId: string;
      repoRoot: string;
    }
  | { kind: "checkpoint"; checkpoint: CheckpointRecord; sessionId: string }
  | { kind: "empty"; message: string };

const STATUS_BADGE: Record<FileDiff["status"], string> = {
  added: "A",
  modified: "M",
  deleted: "D",
  renamed: "R",
};

/**
 * Pure helper: format a changed file entry's description (`M · +4 -2`).
 */
export function formatChangedFileDescription(file: FileDiff): string {
  const badge = STATUS_BADGE[file.status] ?? "?";
  if (file.binary) return `${badge} · binary`;
  if (file.secret) return `${badge} · secret`;
  return `${badge} · +${file.additions} -${file.deletions}`;
}

/**
 * Pure helper: read the base revision of a file from git (returns empty string if new/missing).
 */
export async function readGitFileAtRef(
  workspaceRoot: string,
  baseRef: string,
  relPath: string,
): Promise<string> {
  if (!baseRef || !relPath) return "";
  try {
    const { stdout } = await execFileAsync(
      "git",
      ["show", `${baseRef}:${relPath}`],
      { cwd: workspaceRoot, maxBuffer: 8 * 1024 * 1024 },
    );
    return stdout;
  } catch {
    return "";
  }
}

/**
 * TreeDataProvider for the `mel.changesView` sidebar view.
 *
 * Lists files changed in the active session (default scope: `turn`, switchable to
 * `uncommitted` or `branch`) alongside saved turn checkpoints for one-click revert.
 */
export class MelChangesTreeProvider implements vscode.TreeDataProvider<ChangesTreeItem> {
  private readonly emitter = new vscode.EventEmitter<ChangesTreeItem | undefined>();
  readonly onDidChangeTreeData = this.emitter.event;

  private readonly diffProvider: MelDiffContentProvider;
  private client: MelApiClient | null = null;
  private sessionId: string | null = null;
  private workspaceRoot: string | null = null;
  private scope: DiffScope = "turn";
  private diff: SessionDiff | null = null;
  private checkpoints: CheckpointRecord[] = [];
  private lastError: string | null = null;

  constructor(diffProvider: MelDiffContentProvider) {
    this.diffProvider = diffProvider;
  }

  getScope(): DiffScope {
    return this.scope;
  }

  getCheckpoints(): CheckpointRecord[] {
    return [...this.checkpoints];
  }

  getActiveSessionId(): string | null {
    return this.sessionId;
  }

  setScope(scope: DiffScope): void {
    this.scope = scope;
    void this.refresh();
  }

  setContext(
    client: MelApiClient | null,
    sessionId: string | null,
    workspaceRoot: string | null,
  ): void {
    this.client = client;
    this.sessionId = sessionId;
    this.workspaceRoot = workspaceRoot;
    void this.refresh();
  }

  async refresh(): Promise<void> {
    if (!this.client || !this.sessionId) {
      this.diff = null;
      this.checkpoints = [];
      this.lastError = null;
      this.emitter.fire(undefined);
      return;
    }

    const sid = this.sessionId;
    try {
      const [diffRes, cpRes] = await Promise.allSettled([
        this.client.getDiff(sid, this.scope),
        this.client.getCheckpoints(sid),
      ]);
      if (this.sessionId !== sid) return;

      if (diffRes.status === "fulfilled") {
        this.diff = diffRes.value;
        this.lastError = null;
      } else {
        this.diff = null;
        this.lastError =
          diffRes.reason instanceof Error
            ? diffRes.reason.message
            : String(diffRes.reason);
      }

      if (cpRes.status === "fulfilled") {
        this.checkpoints = [...cpRes.value].sort((a, b) => b.turn - a.turn);
      } else {
        this.checkpoints = [];
      }
    } finally {
      this.emitter.fire(undefined);
    }
  }

  getTreeItem(element: ChangesTreeItem): vscode.TreeItem {
    if (element.kind === "section") {
      const item = new vscode.TreeItem(
        element.label,
        vscode.TreeItemCollapsibleState.Expanded,
      );
      item.id = element.id;
      item.description = element.description;
      return item;
    }

    if (element.kind === "empty") {
      const item = new vscode.TreeItem(
        element.message,
        vscode.TreeItemCollapsibleState.None,
      );
      item.iconPath = new vscode.ThemeIcon("info");
      return item;
    }

    if (element.kind === "file") {
      const baseName = path.basename(element.file.path);
      const dirName = path.dirname(element.file.path);
      const item = new vscode.TreeItem(baseName, vscode.TreeItemCollapsibleState.None);
      item.description =
        dirName && dirName !== "."
          ? `${formatChangedFileDescription(element.file)} · ${dirName}`
          : formatChangedFileDescription(element.file);
      item.tooltip = `${element.file.path} (${element.file.status})`;
      item.resourceUri = vscode.Uri.file(
        path.join(element.repoRoot, element.file.path),
      );
      item.command = {
        command: "mel.openChangedFileDiff",
        title: "Open File Diff",
        arguments: [element],
      };
      return item;
    }

    const cp = element.checkpoint;
    const label = cp.turn === 0 ? "Turn 0 (session start)" : `Turn ${cp.turn}`;
    const item = new vscode.TreeItem(label, vscode.TreeItemCollapsibleState.None);
    item.description = cp.commit_sha ? cp.commit_sha.slice(0, 7) : "";
    item.tooltip = `Revert workspace and conversation to turn ${cp.turn} (${cp.created_at})`;
    item.contextValue = "melCheckpoint";
    item.iconPath = new vscode.ThemeIcon("history");
    return item;
  }

  getChildren(element?: ChangesTreeItem): ChangesTreeItem[] {
    if (!this.sessionId) {
      return [{ kind: "empty", message: "No active Mel session" }];
    }

    if (!element) {
      const scopeLabel =
        this.scope === "turn"
          ? "This turn"
          : this.scope === "uncommitted"
            ? "Uncommitted"
            : "Whole branch";
      const fileCount = this.diff?.files.length ?? 0;
      const sections: ChangesTreeItem[] = [
        {
          kind: "section",
          id: "mel-changed-files",
          label: `Changed Files (${fileCount})`,
          description: scopeLabel,
        },
      ];
      if (this.checkpoints.length > 0) {
        sections.push({
          kind: "section",
          id: "mel-checkpoints",
          label: `Checkpoints (${this.checkpoints.length})`,
          description: "Click revert to restore",
        });
      }
      return sections;
    }

    if (element.kind === "section" && element.id === "mel-changed-files") {
      if (this.lastError) {
        return [{ kind: "empty", message: this.lastError }];
      }
      if (!this.diff || this.diff.files.length === 0) {
        return [
          {
            kind: "empty",
            message:
              this.diff && !this.diff.is_git_repo
                ? "Not a git repository"
                : "No changed files in this scope",
          },
        ];
      }
      const effectiveRoot = this.diff.repo_root || this.workspaceRoot || "";
      const baseObject = this.diff.base_object || this.diff.base_ref || "HEAD";
      const headObject = this.diff.head_object || "";
      return this.diff.files.map((file) => ({
        kind: "file" as const,
        file,
        baseObject,
        headObject,
        sessionId: this.sessionId!,
        repoRoot: effectiveRoot,
      }));
    }

    if (element.kind === "section" && element.id === "mel-checkpoints") {
      return this.checkpoints.map((checkpoint) => ({
        kind: "checkpoint" as const,
        checkpoint,
        sessionId: this.sessionId!,
      }));
    }

    return [];
  }

  async openChangedFileDiff(
    item: Extract<ChangesTreeItem, { kind: "file" }>,
  ): Promise<void> {
    const absPath = path.join(item.repoRoot, item.file.path);
    const rightUri = vscode.Uri.file(absPath);

    if (item.file.binary || item.file.secret) {
      if (fs.existsSync(absPath)) {
        await vscode.commands.executeCommand("vscode.open", rightUri);
      } else {
        void vscode.window.showInformationMessage(
          `Cannot preview ${item.file.path} (${item.file.binary ? "binary" : "secret"} file).`,
        );
      }
      return;
    }

    const baseRel = item.file.old_path || item.file.path;
    const baseText =
      item.file.status === "added"
        ? ""
        : await readGitFileAtRef(item.repoRoot, item.baseObject, baseRel);
    const leftUri = vscode.Uri.from({
      scheme: MEL_DIFF_SCHEME,
      path: `/base/${item.sessionId}/${item.file.path}`,
    });
    this.diffProvider.setContent(leftUri, baseText);

    if (item.file.status === "deleted") {
      const emptyRight = vscode.Uri.from({
        scheme: MEL_DIFF_SCHEME,
        path: `/deleted/${item.sessionId}/${item.file.path}`,
      });
      this.diffProvider.setContent(emptyRight, "");
      await vscode.commands.executeCommand(
        "vscode.diff",
        leftUri,
        emptyRight,
        `${item.file.path} (deleted)`,
        { preview: true },
      );
      return;
    }

    if (item.headObject) {
      const headText = await readGitFileAtRef(
        item.repoRoot,
        item.headObject,
        item.file.path,
      );
      const headUri = vscode.Uri.from({
        scheme: MEL_DIFF_SCHEME,
        path: `/head/${item.sessionId}/${item.file.path}`,
      });
      this.diffProvider.setContent(headUri, headText);
      await vscode.commands.executeCommand(
        "vscode.diff",
        leftUri,
        headUri,
        `${item.file.path} (${this.scope})`,
        { preview: true },
      );
      return;
    }

    if (!fs.existsSync(absPath)) {
      const emptyRight = vscode.Uri.from({
        scheme: MEL_DIFF_SCHEME,
        path: `/deleted/${item.sessionId}/${item.file.path}`,
      });
      this.diffProvider.setContent(emptyRight, "");
      await vscode.commands.executeCommand(
        "vscode.diff",
        leftUri,
        emptyRight,
        `${item.file.path} (deleted)`,
        { preview: true },
      );
      return;
    }

    await vscode.commands.executeCommand(
      "vscode.diff",
      leftUri,
      rightUri,
      `${item.file.path} (${this.scope})`,
      { preview: true },
    );
  }
}
