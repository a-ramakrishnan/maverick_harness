import * as childProcess from "node:child_process";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import { beforeEach, describe, expect, it, vi } from "vitest";

const executeCommandMock = vi.fn();

vi.mock("vscode", () => {
  class FakeEventEmitter<T> {
    event = () => ({ dispose: () => {} });
    fire(_val: T) {}
    dispose() {}
  }
  class FakeTreeItem {
    label: string;
    collapsibleState: number;
    description?: string;
    tooltip?: string;
    contextValue?: string;
    id?: string;
    resourceUri?: unknown;
    iconPath?: unknown;
    command?: unknown;
    constructor(label: string, collapsibleState: number) {
      this.label = label;
      this.collapsibleState = collapsibleState;
    }
  }
  class FakeThemeIcon {
    id: string;
    constructor(id: string) {
      this.id = id;
    }
  }
  return {
    EventEmitter: FakeEventEmitter,
    TreeItem: FakeTreeItem,
    ThemeIcon: FakeThemeIcon,
    TreeItemCollapsibleState: { None: 0, Collapsed: 1, Expanded: 2 },
    Uri: {
      file: (p: string) => ({ scheme: "file", fsPath: p, path: p, toString: () => `file://${p}` }),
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
      showInformationMessage: vi.fn(),
    },
  };
});

import { MelApiClient } from "../src/apiClient";
import { formatChangedFileDescription, MelChangesTreeProvider } from "../src/changesView";
import { MelDiffContentProvider } from "../src/diffApproval";

describe("MelChangesTreeProvider", () => {
  beforeEach(() => {
    executeCommandMock.mockReset();
  });

  it("formats changed file status badges cleanly", () => {
    expect(
      formatChangedFileDescription({
        path: "a.py",
        old_path: "a.py",
        status: "modified",
        binary: false,
        additions: 5,
        deletions: 2,
        hunks: [],
      }),
    ).toBe("M · +5 -2");
    expect(
      formatChangedFileDescription({
        path: "img.png",
        old_path: "img.png",
        status: "added",
        binary: true,
        additions: 0,
        deletions: 0,
        hunks: [],
      }),
    ).toBe("A · binary");
  });

  it("populates changed files and checkpoints from the server API", async () => {
    const fetchImpl = async (url: string): Promise<Response> => {
      if (url.includes("/diff")) {
        return new Response(
          JSON.stringify({
            scope: "turn",
            is_git_repo: true,
            base_ref: "HEAD",
            truncated: false,
            raw_diff: "",
            files: [
              {
                path: "src/foo.py",
                old_path: "src/foo.py",
                status: "modified",
                binary: false,
                additions: 3,
                deletions: 1,
                hunks: [],
              },
            ],
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url.includes("/checkpoints")) {
        return new Response(
          JSON.stringify([
            { turn: 0, commit_sha: "aaaaaaa", event_count: 0, created_at: "2026-12-22T00:00:00Z" },
            { turn: 1, commit_sha: "bbbbbbb", event_count: 4, created_at: "2026-12-22T00:01:00Z" },
          ]),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      return new Response("{}", { status: 404 });
    };

    const client = new MelApiClient("http://127.0.0.1:8420", "tok", fetchImpl);
    const diffProvider = new MelDiffContentProvider();
    const tree = new MelChangesTreeProvider(diffProvider);

    tree.setContext(client, "sess-1", "/tmp/repo");
    await tree.refresh();

    const sections = tree.getChildren();
    expect(sections).toHaveLength(2);
    expect(sections[0]!.kind).toBe("section");
    expect(sections[1]!.kind).toBe("section");

    const files = tree.getChildren(sections[0]);
    expect(files).toHaveLength(1);
    expect(files[0]!.kind).toBe("file");

    const checkpoints = tree.getChildren(sections[1]);
    expect(checkpoints).toHaveLength(2);
    // Most recent turn first
    expect(checkpoints[0]!.kind === "checkpoint" && checkpoints[0]!.checkpoint.turn).toBe(1);
    const cpItem = tree.getTreeItem(checkpoints[0]!);
    expect(cpItem.contextValue).toBe("melCheckpoint");
  });

  it("opens real pre-turn diff using base_object and repo_root even when workspace is a subfolder", async () => {
    const repo = fs.mkdtempSync(path.join(os.tmpdir(), "mel-changes-sub-"));
    try {
      const git = (args: string[]) =>
        childProcess.execFileSync("git", args, {
          cwd: repo,
          encoding: "utf-8",
          env: {
            ...process.env,
            GIT_AUTHOR_NAME: "Test",
            GIT_AUTHOR_EMAIL: "test@example.com",
            GIT_COMMITTER_NAME: "Test",
            GIT_COMMITTER_EMAIL: "test@example.com",
          },
        }).trim();

      git(["init"]);
      const subDir = path.join(repo, "subpkg");
      fs.mkdirSync(subDir);
      const filePath = path.join(subDir, "hello.py");
      fs.writeFileSync(filePath, "print('before')\n", "utf-8");
      git(["add", "."]);
      git(["commit", "-m", "initial"]);
      const baseTreeSha = git(["rev-parse", "HEAD^{tree}"]);

      // Modify file in working tree
      fs.writeFileSync(filePath, "print('after')\n", "utf-8");

      const fetchImpl = async (url: string): Promise<Response> => {
        if (url.includes("/diff")) {
          return new Response(
            JSON.stringify({
              scope: "turn",
              is_git_repo: true,
              base_ref: "checkpoint:0",
              base_object: baseTreeSha,
              repo_root: repo,
              truncated: false,
              raw_diff: "",
              files: [
                {
                  path: "subpkg/hello.py",
                  old_path: "subpkg/hello.py",
                  status: "modified",
                  binary: false,
                  additions: 1,
                  deletions: 1,
                  hunks: [],
                },
              ],
            }),
            { status: 200, headers: { "Content-Type": "application/json" } },
          );
        }
        return new Response(JSON.stringify([]), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      };

      const client = new MelApiClient("http://127.0.0.1:8420", "tok", fetchImpl);
      const diffProvider = new MelDiffContentProvider();
      const tree = new MelChangesTreeProvider(diffProvider);

      // Workspace opened in subfolder `subDir`, NOT repo root!
      tree.setContext(client, "sess-sub", subDir);
      await tree.refresh();

      const sections = tree.getChildren();
      const files = tree.getChildren(sections[0]);
      expect(files).toHaveLength(1);
      const fileItem = files[0]!;
      expect(fileItem.kind).toBe("file");

      if (fileItem.kind === "file") {
        await tree.openChangedFileDiff(fileItem);
      }

      expect(executeCommandMock).toHaveBeenCalledTimes(1);
      const [cmd, leftUri, rightUri, title] = executeCommandMock.mock.calls[0]!;
      expect(cmd).toBe("vscode.diff");
      expect(title).not.toContain("deleted");
      // Left side loaded real content from tree SHA, NOT empty string!
      expect(diffProvider.provideTextDocumentContent(leftUri)).toBe("print('before')\n");
      // Right side resolved from repo_root, NOT subDir/subpkg/hello.py!
      expect(rightUri.fsPath).toBe(filePath);
    } finally {
      fs.rmSync(repo, { recursive: true, force: true });
    }
  });

  it("F231: shows head_object end-of-turn snapshot on the right side instead of later disk edits", async () => {
    const repo = fs.mkdtempSync(path.join(os.tmpdir(), "mel-changes-f231-"));
    try {
      const git = (args: string[]) =>
        childProcess.execFileSync("git", args, {
          cwd: repo,
          encoding: "utf-8",
          env: {
            ...process.env,
            GIT_AUTHOR_NAME: "Test",
            GIT_AUTHOR_EMAIL: "test@example.com",
            GIT_COMMITTER_NAME: "Test",
            GIT_COMMITTER_EMAIL: "test@example.com",
          },
        }).trim();

      git(["init"]);
      const filePath = path.join(repo, "app.py");
      fs.writeFileSync(filePath, "a = 1\nb = 1\n", "utf-8");
      git(["add", "."]);
      git(["commit", "-m", "start"]);
      const startTreeSha = git(["rev-parse", "HEAD^{tree}"]);

      // Mel's finished turn edit
      fs.writeFileSync(filePath, "a = 1\nb = 2  # mel\n", "utf-8");
      git(["add", "."]);
      git(["commit", "-m", "end of turn"]);
      const endTreeSha = git(["rev-parse", "HEAD^{tree}"]);

      // User edits the same file AFTER Mel's turn finished (must NOT show on right side!)
      fs.writeFileSync(filePath, "a = 1\nb = 2  # mel\nc = 3  # user later\n", "utf-8");

      const fetchImpl = async (url: string): Promise<Response> => {
        if (url.includes("/diff")) {
          return new Response(
            JSON.stringify({
              scope: "turn",
              is_git_repo: true,
              base_ref: "refs/mel/turn-starts/sess-f231/1",
              base_object: startTreeSha,
              head_object: endTreeSha,
              repo_root: repo,
              truncated: false,
              raw_diff: "",
              files: [
                {
                  path: "app.py",
                  old_path: "app.py",
                  status: "modified",
                  binary: false,
                  additions: 1,
                  deletions: 1,
                  hunks: [],
                },
              ],
            }),
            { status: 200, headers: { "Content-Type": "application/json" } },
          );
        }
        return new Response(JSON.stringify([]), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      };

      const client = new MelApiClient("http://127.0.0.1:8420", "tok", fetchImpl);
      const diffProvider = new MelDiffContentProvider();
      const tree = new MelChangesTreeProvider(diffProvider);

      tree.setContext(client, "sess-f231", repo);
      await tree.refresh();

      const sections = tree.getChildren();
      const files = tree.getChildren(sections[0]);
      expect(files).toHaveLength(1);
      const fileItem = files[0]!;
      expect(fileItem.kind).toBe("file");

      if (fileItem.kind === "file") {
        await tree.openChangedFileDiff(fileItem);
      }

      expect(executeCommandMock).toHaveBeenCalledTimes(1);
      const [cmd, leftUri, rightUri] = executeCommandMock.mock.calls[0]!;
      expect(cmd).toBe("vscode.diff");
      expect(diffProvider.provideTextDocumentContent(leftUri)).toBe("a = 1\nb = 1\n");
      // Right side uses the virtual end-of-turn snapshot, NOT the later disk file!
      expect(rightUri.scheme).toBe("mel-diff");
      expect(diffProvider.provideTextDocumentContent(rightUri)).toBe("a = 1\nb = 2  # mel\n");
    } finally {
      fs.rmSync(repo, { recursive: true, force: true });
    }
  });
});
