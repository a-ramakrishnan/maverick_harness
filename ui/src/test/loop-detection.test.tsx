import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import type { EvalReport, HarnessEvent } from "@/api/client";
import { TimelineCard } from "@/components/chat/Timeline";
import { buildTimeline } from "@/lib/harness/timeline";
import { analyzeTrace } from "@/lib/harness/trace";

const { LOOP_EVAL_REPORT } = vi.hoisted(() => ({
  LOOP_EVAL_REPORT: {
    suite: "tasks/loop_evals.json",
    model_spec: "openai:gpt-4o",
    trials: 1,
    traces_dir: null,
    results: [
      {
        case_id: "loop-interleaved-note-recover",
        kind: "regression",
        passed: true,
        score: 1.0,
        steps: 6,
        tool_calls: 5,
        repeated_calls: 1,
        input_tokens: 2000,
        cache_read_tokens: 600,
        output_tokens: 200,
        duration_seconds: 1.2,
        cost_usd: null,
        trace_path: null,
        trace_name: null,
        trials_total: 1,
        trials_passed: 1,
        pass_at_k: true,
        pass_pow_k: true,
        trials: [],
        checks: [{ kind: "worker_ok", passed: true, detail: "worker_ok" }],
        decisions: [],
      },
      {
        case_id: "loop-oom-unavailable",
        kind: "regression",
        passed: false,
        model_unavailable: true,
        score: 0.0,
        steps: 0,
        tool_calls: 0,
        repeated_calls: 0,
        input_tokens: 0,
        cache_read_tokens: 0,
        output_tokens: 0,
        duration_seconds: 0.1,
        cost_usd: null,
        trace_path: null,
        trace_name: null,
        trials_total: 1,
        trials_passed: 0,
        pass_at_k: false,
        pass_pow_k: false,
        trials: [],
        checks: [
          {
            kind: "model_unavailable",
            passed: false,
            detail: "model requires more system memory",
          },
        ],
        decisions: [],
      },
    ],
  } satisfies EvalReport,
}));

vi.mock("@/api/client", async () => {
  const actual = await vi.importActual<typeof import("@/api/client")>("@/api/client");
  return {
    ...actual,
    initialEvalReport: LOOP_EVAL_REPORT,
  };
});

vi.mock("@/store/harness-store", () => ({
  useHarnessState: () => ({
    defaultModel: "openai:gpt-4o",
    models: ["openai:gpt-4o"],
  }),
}));

import { EvalsView } from "@/routes/evals";

describe("M4 loop detection UI rendering", () => {
  it("renders RepeatedCall pills, doom-loop summary reply, and RunError in chat timeline", () => {
    const events: HarnessEvent[] = [
      {
        event_type: "TurnStarted",
        ts: "2026-12-17T10:00:00Z",
        prompt: "Read loop.txt",
        agent_name: "build",
      },
      {
        event_type: "RepeatedCall",
        ts: "2026-12-17T10:00:02Z",
        tool_name: "read_file",
        args_preview: '{"path":"loop.txt"}',
        count: 3,
        action: "noted",
        agent_name: "build",
      },
      {
        event_type: "RepeatedCall",
        ts: "2026-12-17T10:00:03Z",
        tool_name: "read_file",
        args_preview: '{"path":"loop.txt"}',
        count: 4,
        action: "stopped",
        agent_name: "build",
      },
      {
        event_type: "AssistantReply",
        ts: "2026-12-17T10:00:04Z",
        text: "Tried reading loop.txt 4 times; blocked; please clarify.",
        input_tokens: 400,
        output_tokens: 60,
        cache_read_tokens: 0,
        requests: 5,
      },
      {
        event_type: "RunError",
        ts: "2026-12-17T10:00:04Z",
        kind: "doom_loop",
        message: "Doom-loop detected: 'read_file' was called 4 times with identical arguments.",
        input_tokens: 0,
        output_tokens: 0,
        cache_read_tokens: 0,
        requests: 0,
      },
    ];

    const items = buildTimeline(events);
    expect(items.filter((i) => i.kind === "repeated_call")).toHaveLength(2);
    expect(items.some((i) => i.kind === "assistant")).toBe(true);
    expect(items.some((i) => i.kind === "error" && i.failure === "doom_loop")).toBe(true);

    render(
      <div>
        {items.map((item) => (
          <TimelineCard key={item.id} item={item} />
        ))}
      </div>,
    );

    expect(screen.getByText(/Repeated read_file ×3 \(noted\)/)).toBeInTheDocument();
    expect(screen.getByText(/Repeated read_file ×4 \(stopped\)/)).toBeInTheDocument();
    expect(
      screen.getByText(/Tried reading loop\.txt 4 times; blocked; please clarify\./),
    ).toBeInTheDocument();
    expect(screen.getByText(/Doom-loop detected/)).toBeInTheDocument();

    const analysis = analyzeTrace("loop.jsonl", events);
    expect(analysis.repeated_calls).toBe(2);
    expect(analysis.failure_kind).toBe("doom_loop");
  });

  it("renders the Repeats column and excludes model_unavailable cases from regression broken", () => {
    const qc = new QueryClient();
    render(
      <QueryClientProvider client={qc}>
        <EvalsView />
      </QueryClientProvider>,
    );

    expect(screen.getByRole("columnheader", { name: "Repeats" })).toBeInTheDocument();
    expect(screen.getByText("loop-interleaved-note-recover")).toBeInTheDocument();
    expect(screen.getByText("MODEL UNAVAILABLE")).toBeInTheDocument();
    expect(screen.queryByText(/Regression broken/i)).not.toBeInTheDocument();
    expect(screen.getByText("100%")).toBeInTheDocument();
  });
});
