import { act, cleanup, fireEvent, render, screen } from "@testing-library/react";
import { useRef, useState } from "react";
import { afterEach, describe, expect, it, vi } from "vitest";

import type { ApprovalDecision, HarnessEvent, SessionInfo } from "@/api/client";
import {
  APPROVAL_GUARD_MS,
  ApprovalBanner,
  ApprovalQueue,
  CARD_DIFF_MAX_LINES,
} from "@/components/chat/ApprovalBanner";
import { Composer } from "@/components/chat/Composer";
import { buildChatTurns } from "@/lib/harness/turns";
import { VscodePanelApp } from "@/vscode/VscodePanelApp";
import type {
  ExtensionToWebviewMessage,
  PanelSnapshot,
  VsCodeApi,
  WebviewToExtensionMessage,
} from "@/vscode/protocol";

afterEach(() => {
  cleanup();
  vi.useRealTimers();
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

function makeVscodeSession(overrides: Partial<SessionInfo> = {}): SessionInfo {
  return {
    session_id: "sess-pr2a",
    title: "PR 2A test",
    agent_name: "build",
    model_spec: "openai:gpt-4o",
    sandbox: "local",
    workspace_root: "/tmp/proj",
    project_root: "/tmp/proj",
    permission_mode: "supervised",
    auto_approve: false,
    status: "running",
    turns: 1,
    input_tokens: 0,
    output_tokens: 0,
    cache_read_tokens: 0,
    requests: 0,
    context_tokens: 0,
    context_window: 128000,
    compactions: 0,
    ...overrides,
  };
}

function makeVscodeSnapshot(overrides: Partial<PanelSnapshot> = {}): PanelSnapshot {
  const sess = makeVscodeSession();
  return {
    serverState: "ready",
    serverError: null,
    serverVersion: "0.14.0",
    attachMode: false,
    workspaceRoot: "/tmp/proj",
    sessions: [sess],
    activeSessionId: sess.session_id,
    activeSession: sess,
    readOnly: false,
    readOnlyReason: null,
    events: [],
    streaming: true,
    models: ["openai:gpt-4o"],
    unavailableProviders: {},
    roles: [],
    workers: [],
    allowApiAutoApprove: true,
    serverCapabilities: {
      interaction: true,
      plan_mode: true,
      sleep: true,
      steer: true,
      interrupt: true,
    },
    pendingApproval: null,
    pendingApprovals: [],
    pendingQuestion: null,
    notice: null,
    ...overrides,
  };
}

describe("M50 PR 2A Phase 2 + Check 1 fixes: ApprovalBanner", () => {
  it("renders plain titles with no internal jargon and shows command/URL/query once", () => {
    const { container, rerender } = render(
      <ApprovalBanner approval={makeApproval()} onDecide={vi.fn()} />,
    );
    expect(screen.getByRole("heading", { name: "Mel wants to run a command" })).toBeInTheDocument();
    expect(screen.getAllByText("pytest -q")).toHaveLength(1);
    expect(container.textContent).not.toMatch(/\brun_bash\b|\bexec\b|\bhard_floor\b|why: mode/i);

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

  it("renders real diff lines with line numbers, never raw JSON, and Open full diff shows every line beyond 200", () => {
    const manyLines = Array.from({ length: 260 }, (_, idx) => ({
      kind: "add" as const,
      old_line: null,
      new_line: idx + 1,
      text: `row_${idx + 1} = ${idx + 1}`,
    }));
    const editApproval = makeApproval({
      call_id: "call_edit_1",
      tool_name: "write_file",
      args: { path: "src/cart.py", content: "secret" },
      reason: "Risk class 'write_local': requires approval.",
      risk_class: "write_local",
      preview: {
        path: "src/cart.py",
        is_new: true,
        additions: 260,
        deletions: 0,
        diff_truncated: false,
        diff_omitted_lines: 0,
        diff_lines: manyLines,
      },
    });

    const { container, rerender } = render(
      <ApprovalBanner approval={editApproval} onDecide={vi.fn()} />,
    );
    expect(
      screen.getByRole("heading", { name: "Mel wants to create cart.py" }),
    ).toBeInTheDocument();
    expect(screen.getByText("src/cart.py")).toBeInTheDocument();
    // Card itself stays capped at 200 lines and states how many are not shown here.
    expect(
      screen.getByText(`row_${CARD_DIFF_MAX_LINES} = ${CARD_DIFF_MAX_LINES}`),
    ).toBeInTheDocument();
    expect(screen.queryByText("row_260 = 260")).not.toBeInTheDocument();
    expect(screen.getByText("60 more lines not shown here.")).toBeInTheDocument();
    expect(container.textContent).not.toContain('"content"');

    // Open full diff modal shows ALL 260 lines!
    fireEvent.click(screen.getByRole("button", { name: /Open full diff/i }));
    const dialog = screen.getByRole("dialog", { name: /Full diff for src\/cart\.py/i });
    expect(dialog).toBeInTheDocument();
    expect(screen.getByText("row_260 = 260")).toBeInTheDocument();
    fireEvent.keyDown(document, { key: "Escape" });
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();

    // When server still had to cut lines at the 256 KB limit, modal says how many lines are missing.
    rerender(
      <ApprovalBanner
        approval={{
          ...editApproval,
          call_id: "call_edit_2",
          preview: {
            ...editApproval.preview!,
            diff_truncated: true,
            diff_omitted_lines: 42,
          },
        }}
        onDecide={vi.fn()}
      />,
    );
    expect(screen.getByText("102 more lines not shown here.")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: /Open full diff/i }));
    expect(
      screen.getByText(/Diff truncated at size limit \(42 more lines not shown\)\./i),
    ).toBeInTheDocument();
    fireEvent.keyDown(document, { key: "Escape" });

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

  it("explains hidden secrets, line endings, last newline, binary, too large, error, and older-chat edits", () => {
    const cases: Array<{
      approval: ApprovalRequiredEvent;
      expectedText: RegExp;
    }> = [
      {
        approval: makeApproval({
          call_id: "c_sec",
          tool_name: "write_file",
          args: { path: "config.env", content: "x" },
          preview: {
            path: "config.env",
            is_new: false,
            diff_lines: [],
            change_summary: "Only hidden secrets change",
          },
        }),
        expectedText: /Only hidden secrets change in config\.env\./i,
      },
      {
        approval: makeApproval({
          call_id: "c_eol",
          tool_name: "write_file",
          args: { path: "script.sh", content: "x" },
          preview: {
            path: "script.sh",
            is_new: false,
            diff_lines: [],
            change_summary: "Only line endings change",
          },
        }),
        expectedText: /Only line endings change in script\.sh\./i,
      },
      {
        approval: makeApproval({
          call_id: "c_nl",
          tool_name: "write_file",
          args: { path: "app.py", content: "x" },
          preview: {
            path: "app.py",
            is_new: false,
            diff_lines: [],
            change_summary: "Only the last newline changes",
          },
        }),
        expectedText: /Only the last newline changes in app\.py\./i,
      },
      {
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
        approval: makeApproval({
          call_id: "c_bin",
          tool_name: "write_file",
          args: { path: "logo.png", content: "x" },
          preview: { path: "logo.png", is_new: false, is_binary: true, original_bytes: 2048 },
        }),
        expectedText: /Binary file logo\.png.*diff preview unavailable/i,
      },
      {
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
        approval: makeApproval({
          call_id: "c_err",
          tool_name: "edit_file",
          args: { path: "missing.py", old_text: "a", new_text: "b" },
          preview: { path: "missing.py", is_new: false, error: "File does not exist." },
        }),
        expectedText: /missing\.py: File does not exist\./i,
      },
      {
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
      expect(container.textContent).not.toContain("No text changes");
      expect(container.textContent).not.toContain('"old_text"');
      expect(container.textContent).not.toContain('"content"');
      cleanup();
    }
  });

  it("shows Folder on once-only commands (including outside the project)", () => {
    render(
      <ApprovalBanner
        approval={makeApproval({
          tool_name: "run_bash",
          args: { command: "rm -rf /tmp/scratch", workdir: "/tmp" },
          command_cwd: "/tmp",
          command_deletes_files: true,
          once_only: true,
          hard_floor: true,
          policy_source: "hard_floor",
        })}
        onDecide={vi.fn()}
      />,
    );
    expect(screen.getByText("/tmp")).toBeInTheDocument();
    expect(screen.getByText(/Folder:/i)).toBeInTheDocument();
  });

  it("exposes every wider choice of today inside Allow more only when allowed, and hides Allow more when none exist", () => {
    vi.useFakeTimers();
    const onDecide = vi.fn();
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
    act(() => {
      vi.advanceTimersByTime(APPROVAL_GUARD_MS);
    });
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

  it("F254: wraps a 340-letter command without horizontal scroll and indicates vertical overflow, at 320px light and dark", () => {
    const longCmd = `echo ${"a".repeat(315)} && rm -rf danger_tail_marker`;
    expect(longCmd.length).toBeGreaterThanOrEqual(340);
    for (const themeClass of ["", "dark"]) {
      const { container } = render(
        <div className={themeClass} style={{ width: "320px" }}>
          <ApprovalBanner
            approval={makeApproval({
              args: { command: longCmd },
              command_deletes_files: true,
            })}
            allowSession={false}
            onDecide={vi.fn()}
          />
        </div>,
      );
      const pre = container.querySelector("pre")!;
      expect(pre).toBeTruthy();
      expect(pre.textContent).toContain("danger_tail_marker");
      expect(pre.className).toContain("whitespace-pre-wrap");
      expect(pre.className).toContain("overflow-x-hidden");
      expect(pre.className).toContain("[overflow-wrap:anywhere]");

      // Simulate vertical overflow to confirm "More below" indicator shows and hides at bottom
      Object.defineProperty(pre, "scrollHeight", { value: 300, configurable: true });
      Object.defineProperty(pre, "clientHeight", { value: 120, configurable: true });
      Object.defineProperty(pre, "scrollTop", { value: 0, writable: true, configurable: true });
      fireEvent.scroll(pre);
      expect(screen.getByText(/More below/i)).toBeInTheDocument();

      Object.defineProperty(pre, "scrollTop", { value: 180, writable: true, configurable: true });
      fireEvent.scroll(pre);
      expect(screen.queryByText(/More below/i)).not.toBeInTheDocument();
      cleanup();
    }
  });
});

describe("M50 PR 2A Phase 3 & 4: keyboard navigation, 500 ms guard, and stacked waiting approvals", () => {
  function HarnessShell({
    initialApprovals,
    onDecide,
    onStop,
  }: {
    initialApprovals: ApprovalRequiredEvent[];
    onDecide: (callId: string, decision: ApprovalDecision) => void;
    onStop?: () => void;
  }) {
    const [approvals, setApprovals] = useState(initialApprovals);
    const [draft, setDraft] = useState("");
    const [focusTick, setFocusTick] = useState(0);
    const focusRef = useRef<(() => boolean) | null>(null);
    return (
      <div>
        <ApprovalQueue
          approvals={approvals}
          allowSession={true}
          permissionMode="supervised"
          focusRequestRef={focusRef}
          onReturnFocusToComposer={() => setFocusTick((n) => n + 1)}
          onDecide={(cid, decision) => {
            onDecide(cid, decision);
            setApprovals((prev) => prev.filter((a) => a.call_id !== cid));
          }}
        />
        <Composer
          value={draft}
          onChange={setDraft}
          onSend={vi.fn()}
          onSteer={vi.fn()}
          onStop={onStop ?? vi.fn()}
          busy={true}
          model="openai:gpt-4o"
          focusTick={focusTick}
          onArrowUpFromEmpty={() => focusRef.current?.() ?? false}
        />
      </div>
    );
  }

  it("typing and pressing Enter or Cmd+Enter while a card appears approves nothing and never steals focus", () => {
    vi.useFakeTimers();
    const onDecide = vi.fn();
    render(<HarnessShell initialApprovals={[makeApproval()]} onDecide={onDecide} />);

    const box = screen.getByLabelText("Prompt") as HTMLTextAreaElement;
    box.focus();
    expect(document.activeElement).toBe(box);

    // Even after 500 ms, the card never takes focus and typing + Enter / Cmd+Enter approves nothing.
    act(() => {
      vi.advanceTimersByTime(APPROVAL_GUARD_MS);
    });
    expect(document.activeElement).toBe(box);
    fireEvent.change(box, { target: { value: "keep typing" } });
    fireEvent.keyDown(box, { key: "Enter" });
    fireEvent.keyDown(box, { key: "Enter", metaKey: true });
    // ArrowUp while box is NOT empty does NOT jump to the card.
    fireEvent.keyDown(box, { key: "ArrowUp" });
    expect(document.activeElement).toBe(box);
    expect(onDecide).not.toHaveBeenCalled();
  });

  it("ArrowUp from empty box focuses Allow once on normal card and Deny on red card; Left/Right/Enter/Esc work and Esc never denies or stops", () => {
    vi.useFakeTimers();
    const onDecide = vi.fn();
    const onStop = vi.fn();

    // 1. Red (risky) card starts on Deny; Esc goes back to box without denying or stopping.
    render(
      <HarnessShell
        initialApprovals={[
          makeApproval({
            call_id: "call_red",
            args: { command: "rm -rf data/exports" },
            command_deletes_files: true,
          }),
        ]}
        onDecide={onDecide}
        onStop={onStop}
      />,
    );
    const box = screen.getByLabelText("Prompt") as HTMLTextAreaElement;
    box.focus();
    fireEvent.keyDown(box, { key: "ArrowUp" });
    const denyBtn = screen.getByRole("button", { name: "Deny" });
    expect(document.activeElement).toBe(denyBtn);

    // Escape returns focus to message box, never denies, never stops
    fireEvent.keyDown(denyBtn, { key: "Escape" });
    expect(document.activeElement).toBe(box);
    expect(onDecide).not.toHaveBeenCalled();
    expect(onStop).not.toHaveBeenCalled();
    cleanup();

    // 2. Normal card starts on Allow once; ArrowRight -> Allow more -> Enter opens menu ->
    // ArrowDown chooses Always allow in this project -> Enter confirms -> focus returns to box.
    render(
      <HarnessShell
        initialApprovals={[
          makeApproval({
            call_id: "call_norm",
            args: { command: "git status" },
            always_allow_eligible: true,
            git_viewing_session_eligible: true,
            project_name: "mel",
          }),
        ]}
        onDecide={onDecide}
        onStop={onStop}
      />,
    );
    act(() => {
      vi.advanceTimersByTime(APPROVAL_GUARD_MS);
    });
    const box2 = screen.getByLabelText("Prompt") as HTMLTextAreaElement;
    box2.focus();
    fireEvent.keyDown(box2, { key: "ArrowUp" });
    const allowOnceBtn = screen.getByRole("button", { name: "Allow once" });
    const allowMoreBtn = screen.getByRole("button", { name: /Allow more/i });
    expect(document.activeElement).toBe(allowOnceBtn);

    fireEvent.keyDown(allowOnceBtn, { key: "ArrowRight" });
    expect(document.activeElement).toBe(allowMoreBtn);

    // Open menu via keyboard ArrowDown, move down to "Always allow in this project", Esc closes menu back to Allow more
    fireEvent.keyDown(allowMoreBtn, { key: "ArrowDown" });
    const gitItem = screen.getByRole("menuitem", {
      name: /Allow Git viewing commands in this session/i,
    });
    const projItem = screen.getByRole("menuitem", { name: /Always allow in this project/i });
    expect(document.activeElement).toBe(gitItem);
    fireEvent.keyDown(gitItem, { key: "ArrowDown" });
    expect(document.activeElement).toBe(projItem);
    fireEvent.keyDown(projItem, { key: "Escape" });
    expect(screen.queryByRole("menu")).not.toBeInTheDocument();
    expect(document.activeElement).toBe(allowMoreBtn);
    expect(onDecide).not.toHaveBeenCalled();

    // Re-open menu and activate "Always allow in this project"
    fireEvent.keyDown(allowMoreBtn, { key: "ArrowDown" });
    const gitItem2 = screen.getByRole("menuitem", {
      name: /Allow Git viewing commands in this session/i,
    });
    fireEvent.keyDown(gitItem2, { key: "ArrowDown" });
    fireEvent.click(document.activeElement as HTMLElement);
    expect(onDecide).toHaveBeenCalledWith("call_norm", "allow_project");
    expect(document.activeElement).toBe(box2);
  });

  it("500 ms guard: a fast double press answers only one of two requests", () => {
    vi.useFakeTimers();
    const onDecide = vi.fn();
    render(
      <HarnessShell
        initialApprovals={[
          makeApproval({ call_id: "call_first", args: { command: "echo 1" } }),
          makeApproval({ call_id: "call_second", args: { command: "echo 2" } }),
        ]}
        onDecide={onDecide}
      />,
    );

    // Immediate click at t=0 is ignored
    fireEvent.click(screen.getByRole("button", { name: "Allow once" }));
    expect(onDecide).not.toHaveBeenCalled();

    // After 500 ms, first click answers call_first
    act(() => {
      vi.advanceTimersByTime(APPROVAL_GUARD_MS);
    });
    fireEvent.click(screen.getByRole("button", { name: "Allow once" }));
    expect(onDecide).toHaveBeenCalledTimes(1);
    expect(onDecide).toHaveBeenCalledWith("call_first", "allow");

    // Fast second click 100 ms later on newly opened call_second is IGNORED!
    act(() => {
      vi.advanceTimersByTime(100);
    });
    fireEvent.click(screen.getByRole("button", { name: "Allow once" }));
    expect(onDecide).toHaveBeenCalledTimes(1);

    // After the full 500 ms for call_second, it can now be answered.
    act(() => {
      vi.advanceTimersByTime(400);
    });
    fireEvent.click(screen.getByRole("button", { name: "Allow once" }));
    expect(onDecide).toHaveBeenCalledTimes(2);
    expect(onDecide).toHaveBeenLastCalledWith("call_second", "allow");
  });

  it("Phase 4: three waiting approvals show first open and others one line each; opening and answering second answers only that one; no Allow all", () => {
    vi.useFakeTimers();
    const onDecide = vi.fn();
    render(
      <HarnessShell
        initialApprovals={[
          makeApproval({ call_id: "c1", args: { command: "echo first" } }),
          makeApproval({
            call_id: "c2",
            tool_name: "web_fetch",
            args: { url: "https://example.com/second" },
          }),
          makeApproval({
            call_id: "c3",
            tool_name: "run_bash",
            args: { command: "rm -rf third" },
            command_deletes_files: true,
          }),
        ]}
        onDecide={onDecide}
      />,
    );

    // Never an "Allow all" button
    expect(screen.queryByRole("button", { name: /Allow all/i })).not.toBeInTheDocument();

    // First is open, second and third are collapsed one-line rows
    expect(screen.getByText("1 of 3")).toBeInTheDocument();
    const row2 = screen.getByRole("button", {
      name: "Mel wants to open a web page — https://example.com/second 2 of 3",
    });
    const row3 = screen.getByRole("button", { name: /rm -rf third/i });
    expect(row2).toHaveAttribute("aria-expanded", "false");
    expect(row3).toHaveAttribute("aria-expanded", "false");
    expect(row3).toHaveAttribute("data-risky", "true");

    // Click row 2 to open it (row 1 collapses to one line)
    fireEvent.click(row2);
    expect(screen.getByText("2 of 3")).toBeInTheDocument();
    expect(
      screen.getByRole("heading", { name: "Mel wants to open a web page" }),
    ).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /echo first/i })).toHaveAttribute(
      "aria-expanded",
      "false",
    );

    // Answer #2 after 500 ms guard -> ONLY c2 is decided! c1 and c3 stay waiting.
    act(() => {
      vi.advanceTimersByTime(APPROVAL_GUARD_MS);
    });
    fireEvent.click(screen.getByRole("button", { name: "Allow once" }));
    expect(onDecide).toHaveBeenCalledTimes(1);
    expect(onDecide).toHaveBeenCalledWith("c2", "allow");
    expect(screen.getByText("1 of 2")).toBeInTheDocument();
    expect(screen.getByText("echo first")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /rm -rf third/i })).toBeInTheDocument();
  });
});

describe("M50 PR 2A Phase 5: F253 (no Thinking… after final answer) and F255 (Fetched only after success)", () => {
  it("F255: web_fetch step says 'Open …' before and after refusal, and 'Fetched …' only after success", () => {
    // 1. Running / waiting for permission
    const waitingTurns = buildChatTurns(
      [
        {
          event_type: "TurnStarted",
          ts: "2027-01-01T10:00:00Z",
          prompt: "Read docs",
          agent_name: "build",
        },
        {
          event_type: "ToolCallStarted",
          ts: "2027-01-01T10:00:01Z",
          tool_call_id: "tc_1",
          tool_name: "web_fetch",
          args: JSON.stringify({ url: "https://example.com/guide" }),
        },
      ],
      { busy: true },
    );
    expect(waitingTurns[0]?.stepRows[0]?.kind).toBe("single");
    expect(
      waitingTurns[0]?.stepRows[0]?.kind === "single" ? waitingTurns[0].stepRows[0].label : "",
    ).toBe("Open example.com/guide");

    // 2. After success
    const okTurns = buildChatTurns(
      [
        {
          event_type: "TurnStarted",
          ts: "2027-01-01T10:00:00Z",
          prompt: "Read docs",
          agent_name: "build",
        },
        {
          event_type: "ToolCallStarted",
          ts: "2027-01-01T10:00:01Z",
          tool_call_id: "tc_1",
          tool_name: "web_fetch",
          args: JSON.stringify({ url: "https://example.com/guide" }),
        },
        {
          event_type: "ToolCallFinished",
          ts: "2027-01-01T10:00:02Z",
          tool_call_id: "tc_1",
          tool_name: "web_fetch",
          output_preview: "URL: https://example.com/guide\nHello",
          input_tokens: 10,
          output_tokens: 5,
          cache_read_tokens: 0,
          requests: 1,
        },
      ],
      { busy: false },
    );
    expect(okTurns[0]?.stepRows[0]?.kind === "single" ? okTurns[0].stepRows[0].label : "").toBe(
      "Fetched example.com/guide",
    );

    // 3. After refusal / error
    const deniedTurns = buildChatTurns(
      [
        {
          event_type: "TurnStarted",
          ts: "2027-01-01T10:00:00Z",
          prompt: "Read docs",
          agent_name: "build",
        },
        {
          event_type: "ToolCallStarted",
          ts: "2027-01-01T10:00:01Z",
          tool_call_id: "tc_1",
          tool_name: "web_fetch",
          args: JSON.stringify({ url: "https://example.com/guide" }),
        },
        {
          event_type: "ToolCallFinished",
          ts: "2027-01-01T10:00:02Z",
          tool_call_id: "tc_1",
          tool_name: "web_fetch",
          output_preview: "Error: Permission denied by user for web_fetch",
          input_tokens: 10,
          output_tokens: 5,
          cache_read_tokens: 0,
          requests: 1,
        },
      ],
      { busy: false },
    );
    expect(
      deniedTurns[0]?.stepRows[0]?.kind === "single" ? deniedTurns[0].stepRows[0].label : "",
    ).toBe("Open example.com/guide");
  });

  it("F253: VS Code panel hides Thinking… as soon as AssistantReply arrives, while still showing status during verify", () => {
    const sent: WebviewToExtensionMessage[] = [];
    const api: VsCodeApi = {
      postMessage: (m) => sent.push(m),
      getState: () => undefined,
      setState: () => {},
    };

    const initial = makeVscodeSnapshot({
      streaming: true,
      events: [
        {
          event_type: "TurnStarted",
          ts: "2027-01-01T10:00:00Z",
          prompt: "check code",
          agent_name: "build",
        },
      ],
      liveTurnState: {
        stage: "writing",
        text: "Looks good",
        thinking: "",
        toolOutputs: {},
        stageSinceMs: Date.now(),
      },
    });

    render(<VscodePanelApp vscodeApi={api} initialSnapshot={initial} />);

    // 1. During verify (before final AssistantReply), status line STILL shows!
    const verifyMsg: ExtensionToWebviewMessage = {
      type: "event",
      sessionId: "sess-pr2a",
      event: {
        event_type: "VerifyStarted",
        ts: "2027-01-01T10:00:02Z",
        command: "pytest -q",
        attempt: 1,
      },
    };
    const verifyStageMsg: ExtensionToWebviewMessage = {
      type: "liveUpdate",
      sessionId: "sess-pr2a",
      update: { stage: "running_step", toolName: "verify" },
    };
    act(() => {
      window.dispatchEvent(new MessageEvent("message", { data: verifyMsg }));
      window.dispatchEvent(new MessageEvent("message", { data: verifyStageMsg }));
    });
    expect(screen.getByText(/Running verify/i)).toBeInTheDocument();

    // 2. Final AssistantReply arrives while snapshot.streaming is STILL true (0.1-0.2s gap)
    const replyMsg: ExtensionToWebviewMessage = {
      type: "event",
      sessionId: "sess-pr2a",
      event: {
        event_type: "AssistantReply",
        ts: "2027-01-01T10:00:04Z",
        text: "All checks passed.",
        model_spec: "openai:gpt-4o",
        input_tokens: 10,
        output_tokens: 5,
        cache_read_tokens: 0,
        requests: 1,
        duration_ms: 4000,
      },
    };
    act(() => {
      window.dispatchEvent(new MessageEvent("message", { data: replyMsg }));
    });

    expect(screen.getByText("All checks passed.")).toBeInTheDocument();
    // No "Thinking…" fallback flash!
    expect(screen.queryByText(/Thinking…/i)).not.toBeInTheDocument();
    expect(screen.queryByText(/Running verify/i)).not.toBeInTheDocument();
  });

  it("Check 2: at 320px width, Allow more menu stays inside the card (anchored to full-width action bar)", () => {
    vi.useFakeTimers();
    render(
      <div style={{ width: "320px" }}>
        <ApprovalBanner
          approval={makeApproval({
            tool_name: "run_bash",
            args: { command: "git status" },
            always_allow_eligible: true,
            git_viewing_session_eligible: true,
            project_name: "maverick_harness",
          })}
          allowSession={false}
          surface="browser"
          onDecide={vi.fn()}
        />
      </div>,
    );
    act(() => {
      vi.advanceTimersByTime(APPROVAL_GUARD_MS);
    });
    fireEvent.click(screen.getByRole("button", { name: /Allow more/i }));

    const card = screen.getByLabelText("Approval required");
    const menu = screen.getByRole("menu", { name: "More approval choices" });
    const allowOnce = screen.getByRole("button", { name: "Allow once" });
    const deny = screen.getByRole("button", { name: "Deny" });

    // Menu must share the full-width relative action-bar parent with Allow once & Deny
    // (NOT be anchored inside a narrow wrapper after Allow once), using left-0 + w-full + max-w-72.
    expect(menu.parentElement).toBe(allowOnce.parentElement);
    expect(menu.parentElement).toBe(deny.parentElement);
    expect(menu.parentElement?.parentElement).toBe(card);
    expect(menu.parentElement?.className).toContain("relative");
    const menuClasses = menu.className.split(/\s+/);
    expect(menuClasses).toContain("left-0");
    expect(menuClasses).toContain("w-full");
    expect(menuClasses).toContain("max-w-72");
    expect(menuClasses).not.toContain("w-72");
  });

  it("F257: shows 'Hidden secrets change too' under the diff when hidden_secrets_changed is true, and hides it otherwise", () => {
    const basePreview = {
      path: "app.env",
      is_new: false,
      additions: 1,
      deletions: 1,
      diff_lines: [
        { kind: "del" as const, old_line: 1, new_line: null, text: "MODE=dev" },
        { kind: "add" as const, old_line: null, new_line: 1, text: "MODE=prod" },
      ],
    };

    // 1. With hidden_secrets_changed: true -> note appears under card diff AND inside Open full diff modal
    const { rerender } = render(
      <ApprovalBanner
        approval={makeApproval({
          call_id: "c_f257_yes",
          tool_name: "write_file",
          args: { path: "app.env", content: "MODE=prod" },
          preview: { ...basePreview, hidden_secrets_changed: true },
        })}
        onDecide={vi.fn()}
      />,
    );
    expect(screen.getByText("Hidden secrets change too")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: /Open full diff/i }));
    expect(screen.getAllByText("Hidden secrets change too")).toHaveLength(2);
    fireEvent.keyDown(document, { key: "Escape" });

    // 2. Without hidden_secrets_changed -> note is NOT shown
    rerender(
      <ApprovalBanner
        approval={makeApproval({
          call_id: "c_f257_no",
          tool_name: "write_file",
          args: { path: "app.env", content: "MODE=prod" },
          preview: basePreview,
        })}
        onDecide={vi.fn()}
      />,
    );
    expect(screen.queryByText("Hidden secrets change too")).not.toBeInTheDocument();
  });

  it("F258: web_search step says 'Search web for …' before and after refusal, and 'Searched web for …' only after success", () => {
    // 1. Waiting / running
    const waitingTurns = buildChatTurns(
      [
        {
          event_type: "TurnStarted",
          ts: "2027-01-01T10:00:00Z",
          prompt: "Search docs",
          agent_name: "build",
        },
        {
          event_type: "ToolCallStarted",
          ts: "2027-01-01T10:00:01Z",
          tool_call_id: "ws_1",
          tool_name: "web_search",
          args: JSON.stringify({ query: "python docs" }),
        },
      ],
      { busy: true },
    );
    expect(
      waitingTurns[0]?.stepRows[0]?.kind === "single" ? waitingTurns[0].stepRows[0].label : "",
    ).toBe("Search web for python docs");

    // 2. After success
    const okTurns = buildChatTurns(
      [
        {
          event_type: "TurnStarted",
          ts: "2027-01-01T10:00:00Z",
          prompt: "Search docs",
          agent_name: "build",
        },
        {
          event_type: "ToolCallStarted",
          ts: "2027-01-01T10:00:01Z",
          tool_call_id: "ws_1",
          tool_name: "web_search",
          args: JSON.stringify({ query: "python docs" }),
        },
        {
          event_type: "ToolCallFinished",
          ts: "2027-01-01T10:00:02Z",
          tool_call_id: "ws_1",
          tool_name: "web_search",
          output_preview: "1. Python Documentation — https://docs.python.org/3/",
          input_tokens: 10,
          output_tokens: 5,
          cache_read_tokens: 0,
          requests: 1,
        },
      ],
      { busy: false },
    );
    expect(okTurns[0]?.stepRows[0]?.kind === "single" ? okTurns[0].stepRows[0].label : "").toBe(
      "Searched web for python docs",
    );

    // 3. After refusal
    const deniedTurns = buildChatTurns(
      [
        {
          event_type: "TurnStarted",
          ts: "2027-01-01T10:00:00Z",
          prompt: "Search docs",
          agent_name: "build",
        },
        {
          event_type: "ToolCallStarted",
          ts: "2027-01-01T10:00:01Z",
          tool_call_id: "ws_1",
          tool_name: "web_search",
          args: JSON.stringify({ query: "python docs" }),
        },
        {
          event_type: "ToolCallFinished",
          ts: "2027-01-01T10:00:02Z",
          tool_call_id: "ws_1",
          tool_name: "web_search",
          output_preview: "Error: Permission denied by user for web_search",
          input_tokens: 10,
          output_tokens: 5,
          cache_read_tokens: 0,
          requests: 1,
        },
      ],
      { busy: false },
    );
    expect(
      deniedTurns[0]?.stepRows[0]?.kind === "single" ? deniedTurns[0].stepRows[0].label : "",
    ).toBe("Search web for python docs");
  });
});
