import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import * as api from "@/api/client";
import type { HarnessEvent, SessionPolicySummary } from "@/api/client";
import { ApprovalBanner } from "@/components/chat/ApprovalBanner";
import { Inspector } from "@/components/chat/Inspector";
import { TimelineCard } from "@/components/chat/Timeline";
import { buildTimeline } from "@/lib/harness/timeline";

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

describe("M49 PR 2 UI: read-only command label, failed web_search badge (F163), and local model cache reread note (F166)", () => {
  it("renders 'read-only command' badge in chat timeline and on/off status in Inspector Permissions", async () => {
    const events: HarnessEvent[] = [
      {
        event_type: "PermissionDecision",
        ts: "2026-12-28T09:00:00Z",
        tool_name: "run_bash",
        tool_call_id: "tc_ro",
        args: { command: "ls -la" },
        risk_class: "exec",
        outcome: "allowed_auto",
        source: "read_only_command",
        reason: "Read-only command",
        decided_by: "policy",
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
    expect(screen.getAllByText(/read-only command/i).length).toBeGreaterThanOrEqual(1);

    cleanup();
    const policySummary: SessionPolicySummary = {
      mode: "supervised",
      class_actions: {
        read: "allow",
        write_local: "ask",
        exec: "ask",
        egress: "ask",
        external: "ask",
      },
      allowed_tools: [],
      always_ask: [],
      tools: [],
      evaluators: [],
      warnings: [],
      auto_allow_read_only_commands: true,
    };
    vi.spyOn(api, "getSessionPolicy").mockResolvedValue(policySummary);
    render(
      <Inspector
        sessionId="sess_ro"
        refreshKey={1}
        pins={[]}
        todos={[]}
        usage={{
          input_tokens: 0,
          output_tokens: 0,
          cache_read_tokens: 0,
          requests: 0,
          tool_calls: [],
        }}
        mcpServers={[]}
        sandbox="local"
        permissionMode="supervised"
        activeTab="details"
        onTabChange={vi.fn()}
        onCommentLine={vi.fn()}
      />,
    );
    await waitFor(() => {
      expect(screen.getByText("Read-only commands")).toBeTruthy();
      expect(screen.getByText("on")).toBeTruthy();
    });
  });

  it("F163: shows 'failed' badge on failed web_search tool call in timeline", () => {
    const events: HarnessEvent[] = [
      {
        event_type: "ToolCallStarted",
        ts: "2026-12-28T09:00:00Z",
        tool_name: "web_search",
        args: JSON.stringify({ query: "weather" }),
      },
      {
        event_type: "ToolCallFinished",
        ts: "2026-12-28T09:00:05Z",
        tool_name: "web_search",
        output_preview:
          "Error: web search timed out for query 'weather' (duckduckgo). Try web_fetch on a known URL or add TAVILY_API_KEY.",
        input_tokens: 0,
        output_tokens: 0,
        cache_read_tokens: 0,
        requests: 1,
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
    expect(screen.getByText("web_search")).toBeTruthy();
    expect(screen.getByText("failed")).toBeTruthy();
    expect(screen.getByLabelText("Failed")).toBeTruthy();
  });

  it("F166: renders quiet neutral note for Ollama unknown cache reread and warning for Claude", () => {
    const events: HarnessEvent[] = [
      {
        event_type: "CacheBreak",
        ts: "2026-12-28T09:01:00Z",
        reason: "unknown",
        request_index: 2,
        model_spec: "ollama:qwen3.5:9b",
        agent_name: "build",
        cache_ttl: "1h",
        prev_prefix_hash: "a",
        prefix_hash: "a",
        prev_cache_read_tokens: 5500,
        cache_read_tokens: 0,
        cache_write_tokens: 0,
        input_tokens: 6000,
        elapsed_seconds: 30,
        detail:
          "qwen3.5:9b had to reread this chat (after 30s pause). Ollama had freed its memory.",
      },
      {
        event_type: "CacheBreak",
        ts: "2026-12-28T09:02:00Z",
        reason: "unknown",
        request_index: 3,
        model_spec: "anthropic:claude-sonnet-5-5",
        agent_name: "build",
        cache_ttl: "1h",
        prev_prefix_hash: "b",
        prefix_hash: "b",
        prev_cache_read_tokens: 5500,
        cache_read_tokens: 0,
        cache_write_tokens: 0,
        input_tokens: 6000,
        elapsed_seconds: 30,
        detail: "Cache read dropped (5,500 -> 0 tokens)",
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
    // Local Ollama renders the quiet reread note WITHOUT "Cache break (unknown):"
    const localNote = screen.getByText(/Ollama had freed its memory/);
    expect(localNote.textContent).not.toContain("Cache break (unknown)");
    // Cloud Claude still renders the Cache break (unknown) warning!
    expect(screen.getByText(/Cache break \(unknown\): Cache read dropped/)).toBeTruthy();
  });

  it("offers 'Allow Git viewing commands in this session' on Web UI, Mac desktop, and VS Code surfaces", () => {
    const approval: Extract<HarnessEvent, { event_type: "ApprovalRequired" }> = {
      event_type: "ApprovalRequired",
      ts: "2026-12-28T09:10:00Z",
      call_id: "call_git_1",
      tool_name: "run_bash",
      args: { command: "git status --short" },
      reason: "Risk class 'exec': tool 'run_bash' requires approval in 'supervised' mode.",
      risk_class: "exec",
      always_allow_eligible: true,
      git_viewing_session_eligible: true,
    };

    vi.useFakeTimers();
    try {
      for (const surface of ["browser", "desktop", "vscode"] as const) {
        const onDecide = vi.fn();
        render(
          <ApprovalBanner
            approval={approval}
            surface={surface}
            permissionMode="supervised"
            onDecide={onDecide}
          />,
        );
        act(() => {
          vi.advanceTimersByTime(500);
        });
        fireEvent.click(screen.getByRole("button", { name: /Allow more/i }));
        const btn = screen.getByRole("menuitem", {
          name: /Allow Git viewing commands in this session/i,
        });
        fireEvent.click(btn);
        expect(onDecide).toHaveBeenCalledWith("allow_git_viewing_session");
        cleanup();
      }

      // Hidden when once_only or not eligible
      render(
        <ApprovalBanner
          approval={{ ...approval, git_viewing_session_eligible: false }}
          onDecide={vi.fn()}
        />,
      );
      act(() => {
        vi.advanceTimersByTime(500);
      });
      fireEvent.click(screen.getByRole("button", { name: /Allow more/i }));
      expect(
        screen.queryByRole("menuitem", {
          name: /Allow Git viewing commands in this session/i,
        }),
      ).toBeNull();
    } finally {
      vi.useRealTimers();
    }
  });
});
