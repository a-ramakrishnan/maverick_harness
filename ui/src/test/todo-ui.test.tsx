import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import type { HarnessEvent, SessionInfo, TodoItem } from "@/api/client";
import { Inspector } from "@/components/chat/Inspector";
import { TimelineCard } from "@/components/chat/Timeline";
import { applyEvent } from "@/lib/harness/session";
import { buildTimeline } from "@/lib/harness/timeline";
import { analyzeTrace } from "@/lib/harness/trace";

describe("M6 Todo UI rendering and trace analytics", () => {
  it("renders Todo List in Inspector with status icons and wires Clear todos", () => {
    const todos: TodoItem[] = [
      { text: "Read config loader", status: "completed" },
      { text: "Add validation check", status: "in_progress" },
      { text: "Write unit tests", status: "pending" },
    ];
    const onClear = vi.fn();

    const { rerender } = render(
      <Inspector
        sessionId="sess-todo"
        refreshKey={0}
        pins={[]}
        todos={todos}
        onClearTodos={onClear}
        usage={{
          input_tokens: 100,
          output_tokens: 50,
          cache_read_tokens: 0,
          requests: 1,
          tool_calls: [],
        }}
        busy={false}
        onCommentLine={() => undefined}
      />,
    );

    expect(screen.getByText("Todo List")).toBeInTheDocument();
    expect(screen.getByText("Read config loader")).toBeInTheDocument();
    expect(screen.getByText("Add validation check")).toBeInTheDocument();
    expect(screen.getByText("Write unit tests")).toBeInTheDocument();
    expect(screen.getByLabelText("completed")).toBeInTheDocument();
    expect(screen.getByLabelText("in progress")).toBeInTheDocument();
    expect(screen.getByLabelText("pending")).toBeInTheDocument();

    const clearBtn = screen.getByRole("button", { name: /Clear todos/i });
    expect(clearBtn).not.toBeDisabled();
    fireEvent.click(clearBtn);
    expect(onClear).toHaveBeenCalledTimes(1);

    rerender(
      <Inspector
        sessionId="sess-todo"
        refreshKey={0}
        pins={[]}
        todos={todos}
        onClearTodos={onClear}
        usage={{
          input_tokens: 100,
          output_tokens: 50,
          cache_read_tokens: 0,
          requests: 1,
          tool_calls: [],
        }}
        busy={true}
        onCommentLine={() => undefined}
      />,
    );
    expect(screen.getByRole("button", { name: /Clear todos/i })).toBeDisabled();
  });

  it("renders TodoUpdated pills in TimelineCard and applies TodoUpdated to SessionInfo", () => {
    const events: HarnessEvent[] = [
      {
        event_type: "TodoUpdated",
        ts: "2026-12-17T10:00:00Z",
        items: [
          { text: "Inspect repo", status: "completed" },
          { text: "Patch bug", status: "in_progress" },
        ],
        source: "model",
        step: 2,
        tool_calls: 3,
        verify_status: "",
      },
      {
        event_type: "TodoUpdated",
        ts: "2026-12-17T10:00:05Z",
        items: [],
        source: "user",
        step: 2,
        tool_calls: 3,
        verify_status: "",
      },
    ];

    const baseSession: SessionInfo = {
      session_id: "sess-1",
      title: "Demo",
      agent_name: "build",
      model_spec: "openai:gpt-4o",
      sandbox: "local",
      auto_approve: false,
      status: "idle",
      turns: 0,
      input_tokens: 0,
      output_tokens: 0,
      cache_read_tokens: 0,
      requests: 0,
    };
    const afterAdd = applyEvent(baseSession, events[0]!);
    expect(afterAdd.todos).toEqual([
      { text: "Inspect repo", status: "completed" },
      { text: "Patch bug", status: "in_progress" },
    ]);
    const afterClear = applyEvent(afterAdd, events[1]!);
    expect(afterClear.todos).toEqual([]);

    const items = buildTimeline(events);
    expect(items).toHaveLength(2);
    render(
      <div>
        {items.map((item) => (
          <TimelineCard key={item.id} item={item} />
        ))}
      </div>,
    );

    expect(screen.getByText(/Todos 1\/2 · active: Patch bug/)).toBeInTheDocument();
    expect(screen.getByText(/Todo list cleared/)).toBeInTheDocument();
  });

  it("computes todo metrics, same-position renames (F44), real drops, and completed_but_verify_failed in analyzeTrace", () => {
    const events: HarnessEvent[] = [
      {
        event_type: "TurnStarted",
        ts: "2026-12-17T10:00:00Z",
        prompt: "Implement feature",
        agent_name: "build",
      },
      {
        event_type: "TodoUpdated",
        ts: "2026-12-17T10:00:01Z",
        items: [
          { text: "Step A", status: "in_progress" },
          { text: "Step B", status: "pending" },
          { text: "Run tets", status: "pending" },
        ],
        source: "model",
        step: 1,
        tool_calls: 1,
        verify_status: "",
      },
      {
        // F44: in-place rename "Run tets" -> "Run tests" is NOT a drop or rewrite
        event_type: "TodoUpdated",
        ts: "2026-12-17T10:00:02Z",
        items: [
          { text: "Step A", status: "completed" },
          { text: "Step B", status: "pending" },
          { text: "Run tests", status: "in_progress" },
        ],
        source: "model",
        step: 2,
        tool_calls: 2,
        verify_status: "",
      },
      {
        // Real drop: remove open "Step B" while keeping "Run tests"
        event_type: "TodoUpdated",
        ts: "2026-12-17T10:00:03Z",
        items: [
          { text: "Step A", status: "completed" },
          { text: "Run tests", status: "completed" },
        ],
        source: "model",
        step: 5,
        tool_calls: 6,
        verify_status: "",
      },
      {
        event_type: "VerifyFinished",
        ts: "2026-12-17T10:00:04Z",
        command: "pytest -q",
        status: "failed",
        exit_code: 1,
        duration_ms: 300,
        output_preview: "1 failed",
        attempt: 1,
      },
      {
        event_type: "AssistantReply",
        ts: "2026-12-17T10:00:05Z",
        text: "Done.",
        model_spec: "openai:gpt-4o",
        input_tokens: 100,
        output_tokens: 20,
        cache_read_tokens: 0,
        requests: 5,
        verify_status: "verify_failed",
      },
    ];

    const a = analyzeTrace("todo-trace.jsonl", events);
    expect(a.todos_created).toBe(3);
    expect(a.todos_completed).toBe(2);
    expect(a.todos_open_at_end).toBe(0);
    expect(a.todo_dropped).toBe(1);
    expect(a.todo_rewrites).toBe(1);
    expect(a.completed_but_verify_failed).toBe(true);
    expect(a.todo_timeline).toEqual([
      {
        text: "Step A",
        status: "completed",
        created_step: 1,
        started_step: 1,
        completed_step: 2,
        dropped: false,
      },
      {
        text: "Step B",
        status: "pending",
        created_step: 1,
        started_step: null,
        completed_step: null,
        dropped: true,
      },
      {
        text: "Run tests",
        status: "completed",
        created_step: 1,
        started_step: 2,
        completed_step: 5,
        dropped: false,
      },
    ]);

    // F46: same-slot replacement with an unrelated task counts as 1 dropped + 1 rewrite
    const replaced = analyzeTrace("f46.jsonl", [
      {
        event_type: "TodoUpdated",
        ts: "2026-12-17T10:00:01Z",
        items: [
          { text: "a", status: "completed" },
          { text: "b", status: "pending" },
        ],
        source: "model",
        step: 1,
        tool_calls: 1,
        verify_status: "",
      },
      {
        event_type: "TodoUpdated",
        ts: "2026-12-17T10:00:02Z",
        items: [
          { text: "a", status: "completed" },
          { text: "totally new", status: "in_progress" },
        ],
        source: "model",
        step: 2,
        tool_calls: 2,
        verify_status: "",
      },
    ]);
    expect(replaced.todos_created).toBe(3);
    expect(replaced.todo_dropped).toBe(1);
    expect(replaced.todo_rewrites).toBe(1);
    expect(replaced.todo_timeline).toEqual([
      {
        text: "a",
        status: "completed",
        created_step: 1,
        started_step: null,
        completed_step: 1,
        dropped: false,
      },
      {
        text: "b",
        status: "pending",
        created_step: 1,
        started_step: null,
        completed_step: null,
        dropped: true,
      },
      {
        text: "totally new",
        status: "in_progress",
        created_step: 2,
        started_step: 2,
        completed_step: null,
        dropped: false,
      },
    ]);
  });
});
