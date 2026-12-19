import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { fireEvent, render, screen } from "@testing-library/react";
import type { ReactNode } from "react";
import { describe, expect, it, vi } from "vitest";

import * as api from "@/api/client";
import type { HarnessEvent } from "@/api/client";
import * as mock from "@/api/mock/engine";
import { TimelineCard } from "@/components/chat/Timeline";
import { buildTimeline } from "@/lib/harness/timeline";
import { formatCacheHitPct } from "@/lib/harness/usage";
import { TelemetryView } from "@/routes/telemetry";

vi.mock("@tanstack/react-router", async () => {
  const actual =
    await vi.importActual<typeof import("@tanstack/react-router")>("@tanstack/react-router");
  return {
    ...actual,
    Link: ({
      children,
      className,
      title,
    }: {
      children: ReactNode;
      className?: string;
      title?: string;
    }) => (
      <a className={className} title={title} href="#mock">
        {children}
      </a>
    ),
  };
});

describe("M18 cache UI", () => {
  it("formats cache hit % and returns n/a for non-caching providers", () => {
    expect(formatCacheHitPct(10_000, 9_200, { modelSpec: "anthropic:claude-haiku-5-5" })).toBe(
      "92%",
    );
    expect(
      formatCacheHitPct(10_000, 0, {
        cacheWriteTokens: 8_000,
        modelSpec: "anthropic:claude-haiku-5-5",
      }),
    ).toBe("0%");
    expect(formatCacheHitPct(10_000, 0, { modelSpec: "ollama:qwen3.5:9b" })).toBe("n/a");
  });

  it("renders CacheBreak pills and cache hit % on AssistantReply in Timeline", () => {
    const events: HarnessEvent[] = [
      {
        event_type: "TurnStarted",
        ts: "2026-12-19T12:00:00Z",
        prompt: "hi",
        agent_name: "build",
        model_spec: "anthropic:claude-haiku-5-5",
      },
      {
        event_type: "CacheBreak",
        ts: "2026-12-19T12:00:01Z",
        reason: "unknown",
        request_index: 2,
        model_spec: "anthropic:claude-haiku-5-5",
        agent_name: "build",
        cache_ttl: "1h",
        prev_prefix_hash: "aaa",
        prefix_hash: "aaa",
        prev_cache_read_tokens: 4000,
        cache_read_tokens: 0,
        cache_write_tokens: 4200,
        input_tokens: 4500,
        detail: "Cache read dropped unexpectedly",
      },
      {
        event_type: "AssistantReply",
        ts: "2026-12-19T12:00:02Z",
        text: "All set.",
        model_spec: "anthropic:claude-haiku-5-5",
        input_tokens: 5000,
        output_tokens: 100,
        cache_read_tokens: 4500,
        cache_write_tokens: 200,
        requests: 2,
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
    expect(screen.getByText(/Cache break \(unknown\)/i)).toBeTruthy();
    expect(screen.getByText(/cache:\s*90%/i)).toBeTruthy();
  });

  it("renders the Cache tab in TelemetryView", async () => {
    vi.spyOn(api, "getTelemetryReport").mockImplementation((name, filters) =>
      mock.getTelemetryReport(name, filters),
    );
    const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    render(
      <QueryClientProvider client={qc}>
        <TelemetryView />
      </QueryClientProvider>,
    );
    const cacheTab = screen.getByRole("tab", { name: "Cache" });
    fireEvent.click(cacheTab);
    expect(await screen.findByText("Cache Hit Rate by Model")).toBeTruthy();
    expect(screen.getByText("Cache Breaks by Reason")).toBeTruthy();
    expect(screen.getAllByText("compaction").length).toBeGreaterThanOrEqual(1);
  });
});
