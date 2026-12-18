import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import type { EvalCaseResult, HarnessEvent, SessionInfo } from "@/api/client";
import { ControlBar } from "@/components/chat/ControlBar";
import { TimelineCard } from "@/components/chat/Timeline";
import { applyEvent } from "@/lib/harness/session";
import { buildTimeline } from "@/lib/harness/timeline";
import { evalKpis } from "@/lib/harness/trace";
import { HarnessContext, HarnessStore } from "@/store/harness-store";

describe("M10 Budget UI rendering and state", () => {
  it("renders turn & session cost and a budget progress bar in ControlBar", () => {
    const store = new HarnessStore();
    const session: SessionInfo = {
      session_id: "sess-budget-1",
      title: "Budget test session",
      agent_name: "build",
      model_spec: "anthropic:claude-haiku-5-5",
      sandbox: "local",
      permission_mode: "supervised",
      auto_approve: false,
      status: "idle",
      turns: 2,
      input_tokens: 1500,
      output_tokens: 400,
      cache_read_tokens: 200,
      requests: 3,
      budget: {
        turn_cost_usd: 0.0012,
        session_cost_usd: 0.0042,
        turn_tokens: 900,
        session_tokens: 1700,
        limits: {
          max_turn_cost_usd: 0.005,
          max_session_cost_usd: 0.005,
          max_turn_tokens: null,
          max_session_tokens: null,
        },
        progress_ratio: 0.84,
        progress_kind: "session_cost",
        progress_label: "$0.0042 / $0.005",
      },
    };

    render(
      <HarnessContext.Provider value={store}>
        <ControlBar
          session={session}
          usage={{
            input_tokens: 1500,
            output_tokens: 400,
            cache_read_tokens: 200,
            requests: 3,
            tool_calls: [],
          }}
          hasEvents={true}
          inspectorOpen={false}
          onToggleInspector={() => {}}
        />
      </HarnessContext.Provider>,
    );

    expect(screen.getByText("$0.0012")).toBeInTheDocument();
    expect(screen.getByText("$0.0042")).toBeInTheDocument();
    const bar = screen.getByRole("progressbar", { name: "Budget progress" });
    expect(bar).toHaveAttribute("aria-valuenow", "84");
    expect(screen.getByText("$0.0042 / $0.005")).toBeInTheDocument();
  });

  it("renders BudgetWarning pills in Timeline and updates SessionInfo.budget via applyEvent", () => {
    const events: HarnessEvent[] = [
      {
        event_type: "TurnStarted",
        ts: "2026-12-18T10:00:00Z",
        prompt: "Do work",
        agent_name: "build",
        model_spec: "anthropic:claude-haiku-5-5",
      },
      {
        event_type: "BudgetWarning",
        ts: "2026-12-18T10:00:02Z",
        scope: "turn",
        dimension: "cost",
        spent: 0.0017,
        limit: 0.002,
        percent: 85,
        message: "Budget warning: 85% of turn cost limit used ($0.0017 / $0.002).",
        budget: {
          turn_cost_usd: 0.0017,
          session_cost_usd: 0.0017,
          turn_tokens: 1000,
          session_tokens: 1000,
          limits: {
            max_turn_cost_usd: 0.002,
            max_session_cost_usd: null,
            max_turn_tokens: null,
            max_session_tokens: null,
          },
          progress_ratio: 0.85,
          progress_kind: "turn_cost",
          progress_label: "$0.0017 / $0.002",
        },
      },
    ];

    const items = buildTimeline(events);
    render(
      <div>
        {items.map((item) => (
          <TimelineCard key={item.id} item={item} />
        ))}
      </div>,
    );
    expect(
      screen.getByText("Budget warning: 85% of turn cost limit used ($0.0017 / $0.002)."),
    ).toBeInTheDocument();

    const baseSession: SessionInfo = {
      session_id: "s1",
      title: "T",
      agent_name: "build",
      model_spec: "anthropic:claude-haiku-5-5",
      sandbox: "local",
      auto_approve: false,
      status: "running",
      turns: 1,
      input_tokens: 0,
      output_tokens: 0,
      cache_read_tokens: 0,
      requests: 0,
    };
    const updated = applyEvent(baseSession, events[1]!);
    expect(updated.budget?.progress_ratio).toBe(0.85);
    expect(updated.budget?.session_cost_usd).toBe(0.0017);
  });

  it("excludes skipped_budget eval cases from passRate KPI", () => {
    const cases: EvalCaseResult[] = [
      {
        case_id: "c1",
        kind: "regression",
        passed: true,
        score: 1,
        steps: 1,
        tool_calls: 0,
        input_tokens: 100,
        cache_read_tokens: 0,
        output_tokens: 50,
        duration_seconds: 0.5,
        cost_usd: 0.001,
        trials_total: 1,
        trials_passed: 1,
        pass_at_k: true,
        pass_pow_k: true,
        trials: [],
        checks: [],
        decisions: [],
      },
      {
        case_id: "c2",
        kind: "regression",
        passed: false,
        skipped_budget: true,
        score: 0,
        steps: 0,
        tool_calls: 0,
        input_tokens: 0,
        cache_read_tokens: 0,
        output_tokens: 0,
        duration_seconds: 0,
        cost_usd: null,
        trials_total: 1,
        trials_passed: 0,
        pass_at_k: false,
        pass_pow_k: false,
        trials: [],
        checks: [],
        decisions: [],
      },
    ];
    const kpis = evalKpis(cases);
    expect(kpis.passRate).toBe(100);
    expect(kpis.meanScore).toBe(1);
  });

  it("renders MelNote events and legacy [Mel note: TurnStarted prompts as dim notes instead of user messages", () => {
    const events: HarnessEvent[] = [
      {
        event_type: "TurnStarted",
        ts: "2026-12-18T10:00:00Z",
        prompt: "Real user request",
        agent_name: "build",
        model_spec: "anthropic:claude-haiku-5-5",
      },
      {
        event_type: "MelNote",
        ts: "2026-12-18T10:00:01Z",
        message: "[Mel note: 80% of the budget is used; finish this step and wrap up.]",
      },
      {
        event_type: "TurnStarted",
        ts: "2026-12-18T10:00:02Z",
        prompt: "[Mel note: legacy note stored as TurnStarted]",
        agent_name: "build",
        model_spec: "anthropic:claude-haiku-5-5",
      },
    ];

    const items = buildTimeline(events);
    expect(items.filter((i) => i.kind === "user")).toHaveLength(1);
    expect(items.filter((i) => i.kind === "mel_note")).toHaveLength(2);

    render(
      <div>
        {items.map((item) => (
          <TimelineCard key={item.id} item={item} />
        ))}
      </div>,
    );
    expect(screen.getByText("Real user request")).toBeInTheDocument();
    expect(
      screen.getByText("[Mel note: 80% of the budget is used; finish this step and wrap up.]"),
    ).toBeInTheDocument();
    expect(screen.getByText("[Mel note: legacy note stored as TurnStarted]")).toBeInTheDocument();
  });
});
