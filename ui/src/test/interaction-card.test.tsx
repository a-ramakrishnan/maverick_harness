import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import type { HarnessEvent, SessionInfo } from "@/api/client";
import { InteractionCard } from "@/components/chat/InteractionCard";
import { applyEvent } from "@/lib/harness/session";
import { buildTimeline, pendingQuestion } from "@/lib/harness/timeline";

describe("InteractionCard and question timeline state", () => {
  it("submits a suggested choice on click", () => {
    const onSubmit = vi.fn();
    render(
      <InteractionCard
        request={{
          event_type: "QuestionAsked",
          ts: "2026-12-23T00:00:00Z",
          request_id: "req-1",
          kind: "question",
          question: "Which database?",
          options: ["Postgres", "SQLite"],
        }}
        onSubmit={onSubmit}
      />,
    );

    fireEvent.click(screen.getByRole("button", { name: "2. SQLite" }));
    expect(onSubmit).toHaveBeenCalledWith({
      answer: "SQLite",
      selected_option: "SQLite",
    });
  });

  it("submits a typed custom answer via its own answer box", () => {
    const onSubmit = vi.fn();
    render(
      <InteractionCard
        request={{
          event_type: "QuestionAsked",
          ts: "2026-12-23T00:00:00Z",
          request_id: "req-2",
          kind: "question",
          question: "What port?",
          options: ["8080"],
        }}
        onSubmit={onSubmit}
      />,
    );

    const input = screen.getByLabelText("Answer Mel's question");
    fireEvent.change(input, { target: { value: "9090" } });
    fireEvent.click(screen.getByRole("button", { name: /Answer/i }));
    expect(onSubmit).toHaveBeenCalledWith({ answer: "9090" });
  });

  it("supports approve, approve_auto_edits, and reject with feedback on plan cards", () => {
    const onApprove = vi.fn();
    const planReq: Extract<HarnessEvent, { event_type: "QuestionAsked" }> = {
      event_type: "QuestionAsked",
      ts: "2026-12-23T00:00:00Z",
      request_id: "req-plan",
      kind: "plan_approval",
      question: "Refactor parser",
      options: [],
      plan: "1. Split lexer\n2. Add tests",
    };

    const { unmount } = render(<InteractionCard request={planReq} onSubmit={onApprove} />);
    fireEvent.click(screen.getByRole("button", { name: "Approve" }));
    expect(onApprove).toHaveBeenCalledWith({
      plan_decision: "approve",
      selected_option: "Approve",
    });
    unmount();

    const onAuto = vi.fn();
    const { unmount: unmount2 } = render(<InteractionCard request={planReq} onSubmit={onAuto} />);
    fireEvent.click(screen.getByRole("button", { name: /Approve & auto-accept edits/i }));
    expect(onAuto).toHaveBeenCalledWith({
      plan_decision: "approve_auto_edits",
      selected_option: "Approve & auto-accept edits",
    });
    unmount2();

    const onReject = vi.fn();
    render(<InteractionCard request={planReq} onSubmit={onReject} />);
    fireEvent.click(screen.getByRole("button", { name: /Reject with feedback/i }));
    const fb = screen.getByLabelText("Plan rejection feedback");
    fireEvent.change(fb, { target: { value: "Keep existing API" } });
    fireEvent.click(screen.getByRole("button", { name: /Send feedback/i }));
    expect(onReject).toHaveBeenCalledWith({
      plan_decision: "reject",
      answer: "Keep existing API",
      selected_option: "Reject with feedback",
    });
  });

  it("tracks awaiting_input, QuestionExpired on restart, and PlanModeChanged", () => {
    const base: SessionInfo = {
      session_id: "s1",
      title: "Test",
      agent_name: "build",
      model_spec: "anthropic:claude-sonnet-5-5",
      sandbox: "local",
      permission_mode: "supervised",
      auto_approve: false,
      status: "running",
      turns: 1,
      input_tokens: 0,
      output_tokens: 0,
      cache_read_tokens: 0,
      requests: 0,
    };

    const asked: HarnessEvent = {
      event_type: "QuestionAsked",
      ts: "2026-12-23T00:00:00Z",
      request_id: "req-exp",
      kind: "question",
      question: "Continue?",
      options: ["Yes"],
    };
    const sWait = applyEvent(base, asked);
    expect(sWait.status).toBe("awaiting_input");
    expect(pendingQuestion([asked], "awaiting_input")?.request_id).toBe("req-exp");

    const expired: HarnessEvent = {
      event_type: "QuestionExpired",
      ts: "2026-12-23T00:01:00Z",
      request_id: "req-exp",
      kind: "question",
      reason: "server_restarted",
    };
    const sIdle = applyEvent(sWait, expired);
    expect(sIdle.status).toBe("idle");
    expect(pendingQuestion([asked, expired], "running")).toBeNull();
    const timeline = buildTimeline([asked, expired]);
    expect(timeline.some((i) => i.kind === "question_expired")).toBe(true);

    const pmOn = applyEvent(sIdle, {
      event_type: "PlanModeChanged",
      ts: "2026-12-23T00:02:00Z",
      active: true,
      source: "user",
      permission_mode: "supervised",
    });
    expect(pmOn.plan_mode).toBe(true);
  });
});
