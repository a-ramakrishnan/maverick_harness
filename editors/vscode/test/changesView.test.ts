import { describe, expect, it, vi } from "vitest";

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
});
