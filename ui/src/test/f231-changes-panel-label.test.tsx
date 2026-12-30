import { render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import { getSessionDiff } from "@/api/client";
import { ChangesPanel } from "@/components/chat/ChangesPanel";

vi.mock("@/api/client", async () => {
  const actual = await vi.importActual<typeof import("@/api/client")>("@/api/client");
  return {
    ...actual,
    getSessionDiff: vi.fn(),
    getSessionGitStatus: vi.fn(async () => ({
      is_git_repo: true,
      branch: "main",
      base_branch: "main",
      has_changes: true,
      changed_files: ["src/app.py"],
      ahead_commits: 0,
      gh_available: false,
    })),
  };
});

describe("F231: ChangesPanel formats turn-start ref cleanly", () => {
  it("renders 'start of turn 5' instead of the raw ref name in ChangesPanel", async () => {
    vi.mocked(getSessionDiff).mockResolvedValueOnce({
      scope: "turn",
      is_git_repo: true,
      base_ref: "refs/mel/turn-starts/sess-1/5",
      base_object: "aaaa",
      head_object: "bbbb",
      repo_root: "/tmp/repo",
      truncated: false,
      raw_diff: "",
      files: [
        {
          path: "src/app.py",
          old_path: "src/app.py",
          status: "modified",
          binary: false,
          additions: 2,
          deletions: 1,
          hunks: [],
        },
      ],
    });

    render(<ChangesPanel sessionId="sess-1" refreshKey={1} onCommentLine={vi.fn()} />);

    expect(await screen.findByText(/base start of turn 5/i)).toBeTruthy();
    expect(screen.queryByText(/refs\/mel\/turn-starts/)).toBeNull();
  });

  it("preserves non-turn-start base_ref labels such as HEAD", async () => {
    vi.mocked(getSessionDiff).mockResolvedValueOnce({
      scope: "turn",
      is_git_repo: true,
      base_ref: "HEAD",
      base_object: "aaaa",
      head_object: "",
      repo_root: "/tmp/repo",
      truncated: false,
      raw_diff: "",
      files: [
        {
          path: "src/app.py",
          old_path: "src/app.py",
          status: "modified",
          binary: false,
          additions: 1,
          deletions: 0,
          hunks: [],
        },
      ],
    });

    render(<ChangesPanel sessionId="sess-1" refreshKey={2} onCommentLine={vi.fn()} />);

    expect(await screen.findByText(/base HEAD/)).toBeTruthy();
  });
});
