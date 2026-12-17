import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import type { HarnessEvent } from "@/api/client";

const { mineEvalCaseMock } = vi.hoisted(() => ({
  mineEvalCaseMock: vi.fn(),
}));

vi.mock("@/api/client", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@/api/client")>();
  return {
    ...actual,
    mineEvalCase: mineEvalCaseMock,
  };
});

import { MakeEvalCaseDialog } from "@/routes/traces";

const SAMPLE_EVENTS: HarnessEvent[] = [
  {
    ts: "2026-12-16T12:00:00Z",
    event_type: "TurnStarted",
    prompt: "Fix the auth parser using token [REDACTED]",
    agent_name: "build",
  },
  {
    ts: "2026-12-16T12:00:01Z",
    event_type: "TurnStarted",
    prompt: "Now verify tests pass",
    agent_name: "build",
  },
  {
    ts: "2026-12-16T12:00:05Z",
    event_type: "RunError",
    message: "Doom-loop detected: repeated identical tool calls",
    input_tokens: 100,
    output_tokens: 20,
    cache_read_tokens: 0,
    requests: 3,
  },
];

describe("MakeEvalCaseDialog", () => {
  it("prefills id, suite, must_succeed, redacted warning, updates preview, and saves via API", async () => {
    mineEvalCaseMock.mockReset();
    mineEvalCaseMock.mockResolvedValueOnce({
      case: { id: "my-mined-case" },
      suite: "tasks/mined_evals.json",
      failure_kind: "doom_loop",
      turn_count: 2,
      warnings: [],
      saved: true,
    });

    render(
      <MakeEvalCaseDialog
        name="evals/suite/auth-case__t3.jsonl"
        events={SAMPLE_EVENTS}
        failureKind="doom_loop"
        onClose={() => {}}
      />,
    );

    const idInput = screen.getByLabelText("Case ID") as HTMLInputElement;
    const suiteInput = screen.getByLabelText("Suite file") as HTMLInputElement;
    expect(idInput.value).toBe("mined-auth-case");
    expect(suiteInput.value).toBe("tasks/mined_evals.json");

    // [REDACTED] warning shown for redacted prompt
    expect(screen.getByText(/placeholder\(s\) from trace redaction/i)).toBeTruthy();

    // Auto-checked must_succeed for doom_loop
    const mustSucceedBox = screen.getByLabelText(/Require clean run/i) as HTMLInputElement;
    expect(mustSucceedBox.checked).toBe(true);

    // Edit form fields and verify live JSON preview updates
    fireEvent.change(idInput, { target: { value: "my-mined-case" } });
    fireEvent.change(screen.getByLabelText("Verify command"), {
      target: { value: "pytest -q tests/test_auth.py" },
    });
    const failBeforeBox = screen.getByLabelText(/Verify must fail before run/i) as HTMLInputElement;
    expect(failBeforeBox.disabled).toBe(false);
    fireEvent.click(failBeforeBox);
    fireEvent.change(screen.getByLabelText("Expected files"), {
      target: { value: "src/auth.py\nsrc/parser.py" },
    });
    fireEvent.change(screen.getByLabelText("Must contain"), {
      target: { value: "AUTH-OK" },
    });

    const preview = screen.getByLabelText("EvalCase JSON preview");
    expect(preview.textContent).toContain('"id": "my-mined-case"');
    expect(preview.textContent).toContain('"kind": "capability"');
    expect(preview.textContent).toContain('"must_succeed": true');
    expect(preview.textContent).toContain('"verify_command": "pytest -q tests/test_auth.py"');
    expect(preview.textContent).toContain('"verify_must_fail_before": true');
    expect(preview.textContent).toContain('"src/auth.py"');
    expect(preview.textContent).toContain('"AUTH-OK"');
    expect(preview.textContent).toContain(
      '"reference_skip": "mined from evals/suite/auth-case__t3.jsonl; add a reference"',
    );

    // Submit form
    fireEvent.click(screen.getByRole("button", { name: /Save eval case/i }));
    await waitFor(() => {
      expect(mineEvalCaseMock).toHaveBeenCalledWith({
        trace_name: "evals/suite/auth-case__t3.jsonl",
        case_id: "my-mined-case",
        suite: "tasks/mined_evals.json",
        verify_command: "pytest -q tests/test_auth.py",
        verify_must_fail_before: true,
        expected_files: ["src/auth.py", "src/parser.py"],
        must_contain: ["AUTH-OK"],
        must_succeed: true,
      });
    });
    expect(
      await screen.findByText(/Saved 'my-mined-case' to tasks\/mined_evals\.json/i),
    ).toBeTruthy();
  });

  it("surfaces API errors such as 403 verify_command rejection", async () => {
    mineEvalCaseMock.mockReset();
    mineEvalCaseMock.mockRejectedValueOnce(
      new Error("Mining an eval case with verify_command requires --allow-api-auto-approve."),
    );

    render(
      <MakeEvalCaseDialog
        name="failed.jsonl"
        events={SAMPLE_EVENTS}
        failureKind="runtime_error"
        onClose={() => {}}
      />,
    );

    fireEvent.change(screen.getByLabelText("Verify command"), {
      target: { value: "pytest -q" },
    });
    fireEvent.click(screen.getByRole("button", { name: /Save eval case/i }));

    expect(await screen.findByText(/requires --allow-api-auto-approve/i)).toBeTruthy();
  });
});
