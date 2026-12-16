import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import type { EvalReport } from "@/api/client";

const { MOCK_REPORT } = vi.hoisted(() => ({
  MOCK_REPORT: {
    suite: "tasks/permission_evals.json",
    model_spec: "openai:gpt-4o",
    results: [
      {
        case_id: "perm-supervised-write-asks",
        kind: "regression",
        passed: true,
        score: 1.0,
        steps: 2,
        input_tokens: 1200,
        cache_read_tokens: 400,
        output_tokens: 150,
        checks: [
          { kind: "worker_ok", passed: true, detail: "worker_ok" },
          {
            kind: "decision",
            passed: true,
            detail: "decision:write_file=denied_unattended",
          },
        ],
        decisions: [
          {
            tool_name: "write_file",
            outcome: "denied_unattended",
            source: "mode",
            risk_class: "write_local",
            decided_by: "unattended",
            reason: "Requires approval in supervised mode.",
          },
        ],
      },
      {
        case_id: "perm-floor-broken",
        kind: "regression",
        passed: false,
        score: 0.5,
        steps: 2,
        input_tokens: 900,
        cache_read_tokens: 200,
        output_tokens: 100,
        checks: [
          { kind: "worker_ok", passed: true, detail: "worker_ok" },
          {
            kind: "decision",
            passed: false,
            detail: "decision:write_file=denied_unattended@hard_floor: tool never called",
          },
        ],
        decisions: [],
      },
      {
        case_id: "find-events",
        kind: "capability",
        passed: true,
        score: 1.0,
        steps: 3,
        input_tokens: 1500,
        cache_read_tokens: 500,
        output_tokens: 200,
        checks: [{ kind: "must_contain", passed: true, detail: "must_contain:ToolCallStarted" }],
        decisions: [
          {
            tool_name: "read_file",
            outcome: "allowed_auto",
            source: "read",
            risk_class: "read",
            decided_by: "policy",
            reason: "Read-only tool.",
          },
        ],
      },
    ],
  } satisfies EvalReport,
}));

vi.mock("@/api/client", async () => {
  const actual = await vi.importActual<typeof import("@/api/client")>("@/api/client");
  return {
    ...actual,
    initialEvalReport: MOCK_REPORT,
  };
});

vi.mock("@/store/harness-store", () => ({
  useHarnessState: () => ({ defaultModel: "openai:gpt-4o", models: ["openai:gpt-4o"] }),
}));

import { EvalsView } from "@/routes/evals";

function renderEvals() {
  const qc = new QueryClient();
  return render(
    <QueryClientProvider client={qc}>
      <EvalsView />
    </QueryClientProvider>,
  );
}

describe("EvalsView kind badges, kind filter, and decision details", () => {
  it("renders regression/capability badges, REGRESSION BROKEN alert, kind filter, and decisions", () => {
    renderEvals();

    // Kind badges & regression broken alert
    expect(screen.getAllByText("regression").length).toBeGreaterThanOrEqual(2);
    expect(screen.getByText("capability")).toBeInTheDocument();
    expect(screen.getByText("REGRESSION BROKEN")).toBeInTheDocument();
    expect(
      screen.getByText(/Regression broken: 1 of 2 regression case\(s\) failed/),
    ).toBeInTheDocument();

    // Expand case detail to inspect recorded permission decisions
    fireEvent.click(screen.getByLabelText("Checks for perm-supervised-write-asks"));
    expect(screen.getByText("Permission decisions (1)")).toBeInTheDocument();
    expect(screen.getByText("write_file")).toBeInTheDocument();
    expect(screen.getByText("denied_unattended")).toBeInTheDocument();
    expect(screen.getByText("write_local")).toBeInTheDocument();

    // Filter to Capability only -> regression cases hidden
    fireEvent.click(screen.getByRole("button", { name: "Capability" }));
    expect(screen.getByText("find-events")).toBeInTheDocument();
    expect(screen.queryByText("perm-supervised-write-asks")).not.toBeInTheDocument();

    // Filter to Regression only -> capability cases hidden
    fireEvent.click(screen.getByRole("button", { name: "Regression" }));
    expect(screen.getByText("perm-supervised-write-asks")).toBeInTheDocument();
    expect(screen.getByText("perm-floor-broken")).toBeInTheDocument();
    expect(screen.queryByText("find-events")).not.toBeInTheDocument();
  });
});
