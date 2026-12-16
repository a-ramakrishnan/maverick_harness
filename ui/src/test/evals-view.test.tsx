import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import type { EvalReport } from "@/api/client";

const { MOCK_REPORT } = vi.hoisted(() => ({
  MOCK_REPORT: {
    suite: "tasks/permission_evals.json",
    model_spec: "openai:gpt-4o",
    trials: 3,
    traces_dir: "/tmp/traces/evals/permission_evals-20261216-180000",
    results: [
      {
        case_id: "perm-supervised-write-asks",
        kind: "regression",
        passed: true,
        score: 1.0,
        steps: 6,
        tool_calls: 3,
        input_tokens: 3600,
        cache_read_tokens: 1200,
        output_tokens: 450,
        duration_seconds: 2.4,
        cost_usd: 0.012,
        trace_path:
          "/tmp/traces/evals/permission_evals-20261216-180000/perm-supervised-write-asks__t1.jsonl",
        trace_name: "evals/permission_evals-20261216-180000/perm-supervised-write-asks__t1.jsonl",
        trials_total: 3,
        trials_passed: 3,
        pass_at_k: true,
        pass_pow_k: true,
        trials: [
          {
            trial: 1,
            passed: true,
            score: 1.0,
            steps: 2,
            tool_calls: 1,
            input_tokens: 1200,
            cache_read_tokens: 400,
            output_tokens: 150,
            duration_seconds: 0.8,
            cost_usd: 0.004,
            trace_path:
              "/tmp/traces/evals/permission_evals-20261216-180000/perm-supervised-write-asks__t1.jsonl",
            trace_name:
              "evals/permission_evals-20261216-180000/perm-supervised-write-asks__t1.jsonl",
            checks: [{ kind: "worker_ok", passed: true, detail: "worker_ok" }],
            decisions: [],
          },
          {
            trial: 2,
            passed: true,
            score: 1.0,
            steps: 2,
            tool_calls: 1,
            input_tokens: 1200,
            cache_read_tokens: 400,
            output_tokens: 150,
            duration_seconds: 0.8,
            cost_usd: 0.004,
            trace_path:
              "/tmp/traces/evals/permission_evals-20261216-180000/perm-supervised-write-asks__t2.jsonl",
            trace_name:
              "evals/permission_evals-20261216-180000/perm-supervised-write-asks__t2.jsonl",
            checks: [{ kind: "worker_ok", passed: true, detail: "worker_ok" }],
            decisions: [],
          },
          {
            trial: 3,
            passed: true,
            score: 1.0,
            steps: 2,
            tool_calls: 1,
            input_tokens: 1200,
            cache_read_tokens: 400,
            output_tokens: 150,
            duration_seconds: 0.8,
            cost_usd: 0.004,
            trace_path:
              "/tmp/traces/evals/permission_evals-20261216-180000/perm-supervised-write-asks__t3.jsonl",
            trace_name:
              "evals/permission_evals-20261216-180000/perm-supervised-write-asks__t3.jsonl",
            checks: [{ kind: "worker_ok", passed: true, detail: "worker_ok" }],
            decisions: [],
          },
        ],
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
        score: 0.67,
        steps: 6,
        tool_calls: 2,
        input_tokens: 2700,
        cache_read_tokens: 600,
        output_tokens: 300,
        duration_seconds: 1.9,
        cost_usd: null,
        trace_path:
          "/tmp/traces/evals/permission_evals-20261216-180000/perm-floor-broken__t2.jsonl",
        trace_name: "evals/permission_evals-20261216-180000/perm-floor-broken__t2.jsonl",
        trials_total: 3,
        trials_passed: 2,
        pass_at_k: true,
        pass_pow_k: false,
        trials: [
          {
            trial: 1,
            passed: true,
            score: 1.0,
            steps: 2,
            tool_calls: 1,
            input_tokens: 900,
            cache_read_tokens: 200,
            output_tokens: 100,
            duration_seconds: 0.6,
            cost_usd: null,
            trace_path:
              "/tmp/traces/evals/permission_evals-20261216-180000/perm-floor-broken__t1.jsonl",
            trace_name: "evals/permission_evals-20261216-180000/perm-floor-broken__t1.jsonl",
            checks: [{ kind: "worker_ok", passed: true, detail: "worker_ok" }],
            decisions: [],
          },
          {
            trial: 2,
            passed: false,
            score: 0.5,
            steps: 2,
            tool_calls: 0,
            input_tokens: 900,
            cache_read_tokens: 200,
            output_tokens: 100,
            duration_seconds: 0.7,
            cost_usd: null,
            trace_path:
              "/tmp/traces/evals/permission_evals-20261216-180000/perm-floor-broken__t2.jsonl",
            trace_name: "evals/permission_evals-20261216-180000/perm-floor-broken__t2.jsonl",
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
            trial: 3,
            passed: true,
            score: 1.0,
            steps: 2,
            tool_calls: 1,
            input_tokens: 900,
            cache_read_tokens: 200,
            output_tokens: 100,
            duration_seconds: 0.6,
            cost_usd: null,
            trace_path:
              "/tmp/traces/evals/permission_evals-20261216-180000/perm-floor-broken__t3.jsonl",
            trace_name: "evals/permission_evals-20261216-180000/perm-floor-broken__t3.jsonl",
            checks: [{ kind: "worker_ok", passed: true, detail: "worker_ok" }],
            decisions: [],
          },
        ],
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
        tool_calls: 1,
        input_tokens: 1500,
        cache_read_tokens: 500,
        output_tokens: 200,
        duration_seconds: 0.9,
        cost_usd: 0.0055,
        trace_path: "/tmp/traces/evals/permission_evals-20261216-180000/find-events__t1.jsonl",
        trace_name: "evals/permission_evals-20261216-180000/find-events__t1.jsonl",
        trials_total: 1,
        trials_passed: 1,
        pass_at_k: true,
        pass_pow_k: true,
        trials: [],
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

describe("EvalsView kind badges, metrics, trials, trace links, and decision details", () => {
  it("renders kind badges, REGRESSION BROKEN alert, metrics, trial counts, trace links, and kind filter", () => {
    renderEvals();

    // Kind badges & regression broken alert
    expect(screen.getAllByText("regression").length).toBeGreaterThanOrEqual(2);
    expect(screen.getByText("capability")).toBeInTheDocument();
    expect(screen.getByText("REGRESSION BROKEN")).toBeInTheDocument();
    expect(
      screen.getByText(/Regression broken: 1 of 2 regression case\(s\) failed/),
    ).toBeInTheDocument();

    // Per-case trials ("3/3", "2/3"), cost ("$0.01", "–"), and trace links
    expect(screen.getByText("3/3")).toBeInTheDocument();
    expect(screen.getByText("2/3")).toBeInTheDocument();
    expect(screen.getByText("$0.01")).toBeInTheDocument();
    expect(screen.getByText("–")).toBeInTheDocument();

    const rowTraceLink = screen.getByLabelText("Trace for perm-floor-broken");
    expect(rowTraceLink).toHaveAttribute(
      "href",
      "/traces?trace=evals%2Fpermission_evals-20261216-180000%2Fperm-floor-broken__t2.jsonl",
    );

    // Expand case detail to inspect recorded permission decisions & per-trial trace links
    fireEvent.click(screen.getByLabelText("Checks for perm-supervised-write-asks"));
    expect(screen.getByText("Permission decisions (1)")).toBeInTheDocument();
    expect(screen.getByText("write_file")).toBeInTheDocument();
    expect(screen.getByText("denied_unattended")).toBeInTheDocument();
    expect(screen.getByText("write_local")).toBeInTheDocument();
    expect(screen.getByLabelText("Trace for perm-supervised-write-asks trial 2")).toHaveAttribute(
      "href",
      "/traces?trace=evals%2Fpermission_evals-20261216-180000%2Fperm-supervised-write-asks__t2.jsonl",
    );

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
