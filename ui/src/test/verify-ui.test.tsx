import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import type { HarnessEvent, SessionInfo } from "@/api/client";
import { ControlBar } from "@/components/chat/ControlBar";
import { TimelineCard } from "@/components/chat/Timeline";
import { buildTimeline } from "@/lib/harness/timeline";
import { analyzeTrace } from "@/lib/harness/trace";
import { HarnessContext, HarnessStore } from "@/store/harness-store";

describe("M5 Verify UI rendering and controls", () => {
  it("folds VerifyStarted and VerifyFinished into a collapsible VerifyCard and shows verify_status on AssistantCard", () => {
    const events: HarnessEvent[] = [
      {
        event_type: "TurnStarted",
        ts: "2026-12-17T10:00:00Z",
        prompt: "Fix add()",
        agent_name: "build",
        model_spec: "openai:gpt-4o",
      },
      {
        event_type: "VerifyStarted",
        ts: "2026-12-17T10:00:01Z",
        command: "pytest -q",
        attempt: 1,
      },
      {
        event_type: "VerifyFinished",
        ts: "2026-12-17T10:00:02Z",
        command: "pytest -q",
        status: "failed",
        exit_code: 1,
        duration_ms: 820,
        output_preview: "FAILED test_calc.py::test_add",
        attempt: 1,
      },
      {
        event_type: "VerifyStarted",
        ts: "2026-12-17T10:00:03Z",
        command: "pytest -q",
        attempt: 2,
      },
      {
        event_type: "VerifyFinished",
        ts: "2026-12-17T10:00:04Z",
        command: "pytest -q",
        status: "passed",
        exit_code: 0,
        duration_ms: 410,
        output_preview: "1 passed in 0.41s",
        attempt: 2,
      },
      {
        event_type: "AssistantReply",
        ts: "2026-12-17T10:00:05Z",
        text: "Fixed add().",
        model_spec: "openai:gpt-4o",
        input_tokens: 100,
        output_tokens: 40,
        cache_read_tokens: 0,
        requests: 2,
        verify_status: "passed",
      },
    ];

    const items = buildTimeline(events);
    const verifyItems = items.filter((i) => i.kind === "verify");
    expect(verifyItems).toHaveLength(2);

    const { container } = render(
      <div>
        {items.map((item) => (
          <TimelineCard key={item.id} item={item} />
        ))}
      </div>,
    );

    expect(screen.getByText("failed")).toBeInTheDocument();
    expect(screen.getByText("FAILED test_calc.py::test_add")).toBeInTheDocument();
    expect(screen.getByText("passed")).toBeInTheDocument();
    expect(screen.getByText("attempt 2")).toBeInTheDocument();
    expect(screen.getByText("verify: passed")).toBeInTheDocument();

    // Passed verify card starts collapsed; clicking expands its output preview
    expect(screen.queryByText("1 passed in 0.41s")).not.toBeInTheDocument();
    const buttons = container.querySelectorAll("button[aria-expanded]");
    expect(buttons.length).toBeGreaterThanOrEqual(2);
    fireEvent.click(buttons[1]!);
    expect(screen.getByText("1 passed in 0.41s")).toBeInTheDocument();

    // analyzeTrace counts verify_runs=2, verify_fixes=1, verify_status="passed"
    const analysis = analyzeTrace("verify.jsonl", events);
    expect(analysis.verify_runs).toBe(2);
    expect(analysis.verify_fixes).toBe(1);
    expect(analysis.verify_status).toBe("passed");
    expect(analysis.verify_command).toBe("pytest -q");
  });

  it("renders verify_failed badge on AssistantCard when verify exhausts fix attempts", () => {
    const events: HarnessEvent[] = [
      {
        event_type: "AssistantReply",
        ts: "2026-12-17T10:00:05Z",
        text: "Still failing.",
        model_spec: "openai:gpt-4o",
        input_tokens: 50,
        output_tokens: 20,
        cache_read_tokens: 0,
        requests: 1,
        verify_status: "verify_failed",
      },
    ];
    const items = buildTimeline(events);
    render(<TimelineCard item={items[0]!} />);
    expect(screen.getByText("verify: verify failed")).toBeInTheDocument();
  });

  it("wires the Verify button in ControlBar to store.verifyNow and disables it while running", () => {
    const store = new HarnessStore();
    const verifySpy = vi.spyOn(store, "verifyNow").mockResolvedValue(undefined);
    const session: SessionInfo = {
      session_id: "sess-1",
      title: "Demo",
      agent_name: "build",
      model_spec: "openai:gpt-4o",
      sandbox: "local",
      auto_approve: false,
      status: "idle",
      turns: 1,
      input_tokens: 100,
      output_tokens: 50,
      cache_read_tokens: 0,
      requests: 1,
      verify_enabled: true,
      verify_status: "on (approved): pytest -q",
    };

    const { rerender } = render(
      <HarnessContext.Provider value={store}>
        <ControlBar
          session={session}
          usage={{
            input_tokens: 100,
            output_tokens: 50,
            cache_read_tokens: 0,
            requests: 1,
            tool_calls: [],
          }}
          hasEvents
          inspectorOpen={false}
          onToggleInspector={() => undefined}
        />
      </HarnessContext.Provider>,
    );

    const btn = screen.getByRole("button", { name: "Verify" });
    expect(btn).not.toBeDisabled();
    fireEvent.click(btn);
    expect(verifySpy).toHaveBeenCalledWith("sess-1");

    rerender(
      <HarnessContext.Provider value={store}>
        <ControlBar
          session={{ ...session, status: "running" }}
          usage={{
            input_tokens: 100,
            output_tokens: 50,
            cache_read_tokens: 0,
            requests: 1,
            tool_calls: [],
          }}
          hasEvents
          inspectorOpen={false}
          onToggleInspector={() => undefined}
        />
      </HarnessContext.Provider>,
    );
    expect(screen.getByRole("button", { name: "Verify" })).toBeDisabled();
  });
});
