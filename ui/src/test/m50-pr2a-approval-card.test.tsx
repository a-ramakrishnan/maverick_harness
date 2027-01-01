import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import type { HarnessEvent } from "@/api/client";
import { ApprovalBanner } from "@/components/chat/ApprovalBanner";

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

type ApprovalRequiredEvent = Extract<HarnessEvent, { event_type: "ApprovalRequired" }>;

function makeApproval(overrides: Partial<ApprovalRequiredEvent> = {}): ApprovalRequiredEvent {
  return {
    event_type: "ApprovalRequired",
    ts: "2027-01-01T10:00:00Z",
    call_id: "call_1",
    tool_name: "run_bash",
    args: { command: "pytest -q" },
    reason: "Risk class 'exec': tool 'run_bash' requires approval in 'supervised' mode.",
    risk_class: "exec",
    policy_source: "mode",
    once_only: false,
    hard_floor: false,
    ...overrides,
  };
}

describe("M50 PR 2A Phase 2: ApprovalBanner", () => {
  it("renders plain titles with no internal jargon and shows command/URL/query once", () => {
    // 1. Command
    const { container, rerender } = render(
      <ApprovalBanner approval={makeApproval()} onDecide={vi.fn()} />,
    );
    expect(screen.getByRole("heading", { name: "Mel wants to run a command" })).toBeInTheDocument();
    expect(screen.getAllByText("pytest -q")).toHaveLength(1);
    expect(container.textContent).not.toMatch(/\brun_bash\b|\bexec\b|\bhard_floor\b|why: mode/i);

    // 2. Web fetch
    rerender(
      <ApprovalBanner
        approval={makeApproval({
          call_id: "call_2",
          tool_name: "web_fetch",
          args: { url: "https://docs.python.org/3/" },
          reason: "Risk class 'egress': requires approval.",
          risk_class: "egress",
        })}
        onDecide={vi.fn()}
      />,
    );
    expect(
      screen.getByRole("heading", { name: "Mel wants to open a web page" }),
    ).toBeInTheDocument();
    expect(screen.getAllByText("https://docs.python.org/3/")).toHaveLength(1);
    expect(container.textContent).not.toMatch(/\bweb_fetch\b|\begress\b/i);

    // 3. Web search
    rerender(
      <ApprovalBanner
        approval={makeApproval({
          call_id: "call_3",
          tool_name: "web_search",
          args: { query: "vitest modal testing" },
          reason: "Risk class 'egress': requires approval.",
          risk_class: "egress",
        })}
        onDecide={vi.fn()}
      />,
    );
    expect(
      screen.getByRole("heading", { name: "Mel wants to search the web" }),
    ).toBeInTheDocument();
    expect(screen.getAllByText("vitest modal testing")).toHaveLength(1);

    // 4. MCP tool shows its name and inputs as a clean definition list (no raw JSON blob)
    rerender(
      <ApprovalBanner
        approval={makeApproval({
          call_id: "call_4",
          tool_name: "github_create_issue",
          args: { repo: "mel/app", title: "Fix banner" },
          reason: "Risk class 'external': requires approval.",
          risk_class: "external",
        })}
        onDecide={vi.fn()}
      />,
    );
    expect(
      screen.getByRole("heading", { name: "Mel wants to use github_create_issue" }),
    ).toBeInTheDocument();
    expect(screen.getByText("repo")).toBeInTheDocument();
    expect(screen.getByText("mel/app")).toBeInTheDocument();
    expect(screen.getByText("title")).toBeInTheDocument();
    expect(screen.getByText("Fix banner")).toBeInTheDocument();
    expect(container.textContent).not.toContain('{"repo"');
  });

  it("renders real diff lines with line numbers, never raw JSON, and supports Open full diff in browser and VS Code", () => {
    const editApproval = makeApproval({
      call_id: "call_edit_1",
      tool_name: "edit_file",
      args: {
        path: "src/cart.py",
        old_text: "price = 10",
        new_text: "price = 12",
      },
      reason: "Risk class 'write_local': requires approval.",
      risk_class: "write_local",
      preview: {
        path: "src/cart.py",
        is_new: false,
        additions: 1,
        deletions: 1,
        diff_truncated: false,
        diff_lines: [
          { kind: "context", old_line: 1, new_line: 1, text: "def calc():" },
          { kind: "del", old_line: 2, new_line: null, text: "    price = 10" },
          { kind: "add", old_line: null, new_line: 2, text: "    price = 12" },
        ],
      },
    });

    // Browser / Mel.app: opens built-in full diff dialog
    const { container, rerender } = render(
      <ApprovalBanner approval={editApproval} onDecide={vi.fn()} />,
    );
    expect(screen.getByRole("heading", { name: "Mel wants to edit cart.py" })).toBeInTheDocument();
    expect(screen.getByText("src/cart.py")).toBeInTheDocument();
    expect(screen.getByText("price = 10", { exact: false })).toBeInTheDocument();
    expect(screen.getByText("price = 12", { exact: false })).toBeInTheDocument();
    expect(container.textContent).not.toContain('"old_text"');
    expect(container.textContent).not.toContain('"new_text"');

    fireEvent.click(screen.getByRole("button", { name: /Open full diff/i }));
    expect(
      screen.getByRole("dialog", { name: /Full diff for src\/cart\.py/i }),
    ).toBeInTheDocument();
    fireEvent.keyDown(document, { key: "Escape" });
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();

    // VS Code: calls onOpenPreviewDiff instead of opening modal
    const onOpenPreviewDiff = vi.fn();
    rerender(
      <ApprovalBanner
        approval={editApproval}
        onDecide={vi.fn()}
        onOpenPreviewDiff={onOpenPreviewDiff}
      />,
    );
    fireEvent.click(screen.getByRole("button", { name: /Open full diff/i }));
    expect(onOpenPreviewDiff).toHaveBeenCalledTimes(1);
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
  });

  it("explains clearly and names the file for new empty, binary, too large, error, and older-chat edits", () => {
    const cases: Array<{
      label: string;
      approval: ApprovalRequiredEvent;
      expectedText: RegExp;
    }> = [
      {
        label: "new empty file",
        approval: makeApproval({
          call_id: "c_empty",
          tool_name: "write_file",
          args: { path: "notes.txt", content: "" },
          preview: {
            path: "notes.txt",
            is_new: true,
            proposed: "",
            diff_lines: [],
            additions: 0,
            deletions: 0,
          },
        }),
        expectedText: /New empty file \(notes\.txt\)/i,
      },
      {
        label: "binary file",
        approval: makeApproval({
          call_id: "c_bin",
          tool_name: "write_file",
          args: { path: "logo.png", content: "x" },
          preview: { path: "logo.png", is_new: false, is_binary: true, original_bytes: 2048 },
        }),
        expectedText: /Binary file logo\.png.*diff preview unavailable/i,
      },
      {
        label: "too large",
        approval: makeApproval({
          call_id: "c_big",
          tool_name: "edit_file",
          args: { path: "bundle.js", old_text: "a", new_text: "b" },
          preview: {
            path: "bundle.js",
            is_new: false,
            too_large: true,
            reason: "File exceeds preview limit",
          },
        }),
        expectedText: /bundle\.js is too large to preview here/i,
      },
      {
        label: "preview error",
        approval: makeApproval({
          call_id: "c_err",
          tool_name: "edit_file",
          args: { path: "missing.py", old_text: "a", new_text: "b" },
          preview: { path: "missing.py", is_new: false, error: "File does not exist." },
        }),
        expectedText: /missing\.py: File does not exist\./i,
      },
      {
        label: "older chat without preview",
        approval: makeApproval({
          call_id: "c_old",
          tool_name: "edit_file",
          args: { path: "legacy.py", old_text: "a", new_text: "b" },
        }),
        expectedText: /Diff preview unavailable for legacy\.py \(older request\)/i,
      },
    ];

    for (const c of cases) {
      const { container } = render(<ApprovalBanner approval={c.approval} onDecide={vi.fn()} />);
      expect(screen.getByText(c.expectedText)).toBeInTheDocument();
      expect(container.textContent).not.toContain('"old_text"');
      expect(container.textContent).not.toContain('"content"');
      cleanup();
    }
  });

  it("exposes every wider choice of today inside Allow more only when allowed, and hides Allow more when none exist", () => {
    const onDecide = vi.fn();
    // 1. Eligible git viewing command: Git viewing + Always allow in project + Allow everything
    render(
      <ApprovalBanner
        approval={makeApproval({
          tool_name: "run_bash",
          args: { command: "git status" },
          always_allow_eligible: true,
          git_viewing_session_eligible: true,
          project_name: "mel",
          command_cwd: "subdir",
        })}
        allowSession={true}
        onDecide={onDecide}
      />,
    );
    fireEvent.click(screen.getByRole("button", { name: /Allow more/i }));
    expect(
      screen.getByRole("menuitem", { name: /Allow Git viewing commands in this session/i }),
    ).toBeInTheDocument();
    expect(
      screen.getByRole("menuitem", { name: /Always allow in this project/i }),
    ).toBeInTheDocument();
    expect(
      screen.getByRole("menuitem", { name: /Allow everything for this session/i }),
    ).toBeInTheDocument();
    expect(screen.getByText(/folder: subdir/)).toBeInTheDocument();
    cleanup();

    // 2. Plan mode once-only: no Allow more button at all
    render(
      <ApprovalBanner
        approval={makeApproval({
          policy_source: "plan_mode",
          once_only: true,
          always_allow_eligible: true,
        })}
        allowSession={true}
        onDecide={onDecide}
      />,
    );
    expect(screen.queryByRole("button", { name: /Allow more/i })).not.toBeInTheDocument();
    expect(screen.getByText("Mel asks every time while planning.")).toBeInTheDocument();
    expect(screen.getByLabelText("Approval required")).toHaveAttribute("data-risky", "true");
  });

  it("uses red card and truthful reasons for deletes and once-only requests without false 'asks every time' claims", () => {
    // 1. Non-once-only delete command: red card, says "This command can delete files.",
    // does NOT say "Mel asks every time", and keeps Allow more.
    const { rerender } = render(
      <ApprovalBanner
        approval={makeApproval({
          call_id: "call_del_1",
          tool_name: "run_bash",
          args: { command: "rm -rf data/exports" },
          command_deletes_files: true,
          once_only: false,
          hard_floor: false,
          always_allow_eligible: false,
        })}
        allowSession={true}
        onDecide={vi.fn()}
      />,
    );
    expect(screen.getByLabelText("Approval required")).toHaveAttribute("data-risky", "true");
    expect(screen.getByText("This command can delete files.")).toBeInTheDocument();
    expect(screen.queryByText(/Mel asks every time/i)).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Allow more/i })).toBeInTheDocument();

    // 2. Once-only delete command (e.g. hard floor): red card, BOTH delete warning and asks every time, no Allow more
    rerender(
      <ApprovalBanner
        approval={makeApproval({
          call_id: "call_del_2",
          tool_name: "run_bash",
          args: { command: "rm -rf .git" },
          command_deletes_files: true,
          policy_source: "hard_floor",
          once_only: true,
          hard_floor: true,
        })}
        allowSession={true}
        onDecide={vi.fn()}
      />,
    );
    expect(screen.getByLabelText("Approval required")).toHaveAttribute("data-risky", "true");
    expect(screen.getByText("This command can delete files.")).toBeInTheDocument();
    expect(screen.getByText("Mel asks every time for this.")).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /Allow more/i })).not.toBeInTheDocument();

    // 3. Ordinary command: non-risky card
    rerender(
      <ApprovalBanner
        approval={makeApproval({
          call_id: "call_ok",
          tool_name: "run_bash",
          args: { command: "pytest -q" },
          command_deletes_files: false,
          once_only: false,
          hard_floor: false,
        })}
        allowSession={true}
        onDecide={vi.fn()}
      />,
    );
    expect(screen.getByLabelText("Approval required")).toHaveAttribute("data-risky", "false");
    expect(screen.queryByText("This command can delete files.")).not.toBeInTheDocument();
  });

  it("renders a long command cleanly at 320px width in light and dark themes", () => {
    const longCmd =
      "python3 -m pytest tests/test_very_long_module_name_for_narrow_panel_checking.py -k test_long_command_wrapping_behavior --maxfail=1";
    for (const themeClass of ["", "dark"]) {
      render(
        <div className={themeClass} style={{ width: "320px" }}>
          <ApprovalBanner
            approval={makeApproval({
              args: { command: longCmd },
              always_allow_eligible: true,
              project_name: "mel",
            })}
            allowSession={false}
            onDecide={vi.fn()}
          />
        </div>,
      );
      expect(screen.getByText(longCmd)).toBeInTheDocument();
      expect(screen.getByRole("button", { name: "Allow once" })).toBeInTheDocument();
      expect(screen.getByRole("button", { name: /Allow more/i })).toBeInTheDocument();
      expect(screen.getByRole("button", { name: "Deny" })).toBeInTheDocument();
      cleanup();
    }
  });
});
