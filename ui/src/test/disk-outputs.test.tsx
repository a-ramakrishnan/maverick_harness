import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import type { HarnessEvent, OutputRef } from "@/api/client";
import { analyzeTrace } from "@/lib/harness/trace";

const { getOutputFileMock } = vi.hoisted(() => ({
  getOutputFileMock: vi.fn(),
}));

vi.mock("@/api/client", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@/api/client")>();
  return {
    ...actual,
    getOutputFile: getOutputFileMock,
  };
});

import { EventRow, FullOutputDialog } from "@/routes/traces";

describe("M7 Disk Outputs UI viewer and trace analytics", () => {
  it("shows Open full output button on ToolCallFinished with output_ref and loads content in FullOutputDialog", async () => {
    const ref: OutputRef = {
      path: "web/sess-1/call_bash_1.txt",
      size_bytes: 54321,
      line_count: 2000,
      sha256: "abcdef1234567890".repeat(4),
    };
    const ev: HarnessEvent = {
      event_type: "ToolCallFinished",
      ts: "2026-12-17T12:00:00Z",
      tool_name: "run_bash",
      output_preview: "exit_code: 0",
      output_ref: ref,
      input_tokens: 100,
      output_tokens: 20,
      cache_read_tokens: 0,
      requests: 1,
    };

    const onOpen = vi.fn();
    render(
      <ul>
        <EventRow ev={ev} onOpenOutput={onOpen} />
      </ul>,
    );

    const openBtn = screen.getByRole("button", { name: /Open full output/i });
    fireEvent.click(openBtn);
    expect(onOpen).toHaveBeenCalledWith(ref);

    getOutputFileMock.mockReset();
    getOutputFileMock.mockResolvedValueOnce({
      path: ref.path,
      content: "line 1000: MIDDLE_NEEDLE=MEL_OUTPUT_7741",
      size_bytes: ref.size_bytes,
      line_count: ref.line_count,
      sha256: ref.sha256,
      truncated: false,
    });

    render(<FullOutputDialog outputRef={ref} onClose={() => undefined} />);
    await waitFor(() => {
      expect(getOutputFileMock).toHaveBeenCalledWith("web/sess-1/call_bash_1.txt");
    });
    expect(await screen.findByText(/MIDDLE_NEEDLE=MEL_OUTPUT_7741/)).toBeInTheDocument();
  });

  it("displays an error alert when FullOutputDialog receives a 404/refused path error", async () => {
    const badRef: OutputRef = {
      path: "../outside.txt",
      size_bytes: 10,
      line_count: 1,
      sha256: "0".repeat(64),
    };
    getOutputFileMock.mockReset();
    getOutputFileMock.mockRejectedValueOnce(new Error("Output file not found."));

    render(<FullOutputDialog outputRef={badRef} onClose={() => undefined} />);
    expect(await screen.findByRole("alert")).toHaveTextContent("Output file not found.");
  });

  it("counts recall_calls, recall_misses, and outputs_bytes in analyzeTrace", () => {
    const events: HarnessEvent[] = [
      {
        event_type: "ToolCallStarted",
        ts: "2026-12-17T12:00:00Z",
        tool_name: "run_bash",
        args: '{"command":"seq 1 2000"}',
      },
      {
        event_type: "ToolCallFinished",
        ts: "2026-12-17T12:00:01Z",
        tool_name: "run_bash",
        output_preview: "exit_code: 0",
        output_ref: {
          path: "eval/run-1/c1.txt",
          size_bytes: 24000,
          line_count: 2000,
          sha256: "a".repeat(64),
        },
        input_tokens: 100,
        output_tokens: 20,
        cache_read_tokens: 0,
        requests: 1,
      },
      {
        event_type: "ToolCallStarted",
        ts: "2026-12-17T12:00:02Z",
        tool_name: "recall_output",
        args: '{"call_id":"c1"}',
      },
      {
        event_type: "ToolCallFinished",
        ts: "2026-12-17T12:00:03Z",
        tool_name: "recall_output",
        output_preview: "[c1 — lines 1..10 of 2000]",
        output_ref: {
          path: "eval/run-1/c2.txt",
          size_bytes: 500,
          line_count: 11,
          sha256: "b".repeat(64),
        },
        input_tokens: 120,
        output_tokens: 30,
        cache_read_tokens: 0,
        requests: 2,
      },
      {
        event_type: "ToolCallStarted",
        ts: "2026-12-17T12:00:04Z",
        tool_name: "recall_output",
        args: '{"call_id":"missing"}',
      },
      {
        event_type: "ToolCallFinished",
        ts: "2026-12-17T12:00:05Z",
        tool_name: "recall_output",
        output_preview: "Output for missing is no longer available.",
        input_tokens: 130,
        output_tokens: 35,
        cache_read_tokens: 0,
        requests: 3,
      },
    ];

    const a = analyzeTrace("out.jsonl", events);
    expect(a.recall_calls).toBe(2);
    expect(a.recall_misses).toBe(1);
    expect(a.outputs_bytes).toBe(24500);
  });
});
