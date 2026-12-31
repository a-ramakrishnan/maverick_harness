import { describe, expect, it } from "vitest";

import { MelApiClient, MelApiError } from "../src/apiClient";
import { HarnessEvent } from "../src/types";

describe("MelApiClient", () => {
  it("sends Bearer token and workspace_root query parameter", async () => {
    const calls: Array<{ url: string; headers: Record<string, string> }> = [];
    const client = new MelApiClient("http://127.0.0.1:8420", "secret-tok-123", async (url, init) => {
      calls.push({ url, headers: (init?.headers as Record<string, string>) ?? {} });
      return new Response(JSON.stringify([]), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
    });

    const sessions = await client.listSessions("/private/tmp/my repo");
    expect(sessions).toEqual([]);
    expect(calls).toHaveLength(1);
    expect(calls[0]!.url).toBe(
      "http://127.0.0.1:8420/api/sessions?workspace_root=%2Fprivate%2Ftmp%2Fmy%20repo",
    );
    expect(calls[0]!.headers["Authorization"]).toBe("Bearer secret-tok-123");
  });

  it("throws MelApiError with HTTP 409 detail when a session is locked by another window", async () => {
    const client = new MelApiClient("http://127.0.0.1:8420", "tok", async () => {
      return new Response(
        JSON.stringify({ detail: "Session 's1' is currently open in another Mel window." }),
        { status: 409, headers: { "Content-Type": "application/json" } },
      );
    });

    await expect(client.getSession("s1")).rejects.toSatisfy((err: unknown) => {
      return (
        err instanceof MelApiError &&
        err.status === 409 &&
        err.detail.includes("another Mel window")
      );
    });
  });

  it("parses chunked SSE frames across arbitrary chunk boundaries", async () => {
    const encoder = new TextEncoder();
    const fullSse =
      'data: {"event_type":"TurnStarted","ts":"2026-12-22T00:00:00Z","prompt":"hi"}\n\n' +
      'data: {"event_type":"ApprovalRequired","ts":"2026-12-22T00:00:01Z","call_id":"c1","tool_name":"edit_file","args":{"path":"a.py"},"reason":"edit","preview":{"path":"a.py","is_new":false,"is_binary":false,"too_large":false,"original":"x=1\\n","proposed":"x=2\\n"}}\n\n' +
      'data: {"event_type":"AssistantReply","ts":"2026-12-22T00:00:02Z","text":"done"}\n\n';

    // Split mid-JSON to verify line/frame buffering.
    const chunks = [
      fullSse.slice(0, 45),
      fullSse.slice(45, 190),
      fullSse.slice(190),
    ];

    const stream = new ReadableStream<Uint8Array>({
      start(controller) {
        for (const chunk of chunks) {
          controller.enqueue(encoder.encode(chunk));
        }
        controller.close();
      },
    });

    const client = new MelApiClient("http://127.0.0.1:8420", "tok", async () => {
      return new Response(stream, {
        status: 200,
        headers: { "Content-Type": "text/event-stream" },
      });
    });

    const received: HarnessEvent[] = [];
    await client.streamTurn("s1", "hi", (ev) => received.push(ev));

    expect(received.map((e) => e.event_type)).toEqual([
      "TurnStarted",
      "ApprovalRequired",
      "AssistantReply",
    ]);
    const approval = received[1] as Extract<HarnessEvent, { event_type: "ApprovalRequired" }>;
    expect(approval.preview?.proposed).toBe("x=2\n");
  });

  it("F237: requests live events in streamTurn and streamSessionEvents and degrades cleanly on older servers without /thinking", async () => {
    const requests: Array<{ url: string; method: string; body?: string }> = [];
    const client = new MelApiClient("http://127.0.0.1:8420", "tok", async (url, init) => {
      requests.push({
        url,
        method: init?.method ?? "GET",
        body: typeof init?.body === "string" ? init.body : undefined,
      });
      if (url.endsWith("/thinking")) {
        return new Response(JSON.stringify({ detail: "Not Found" }), {
          status: 404,
          headers: { "Content-Type": "application/json" },
        });
      }
      return new Response("", {
        status: 200,
        headers: { "Content-Type": "text/event-stream" },
      });
    });

    await client.streamTurn("s1", "hello", () => {});
    await client.streamSessionEvents("s1", 12, () => {});
    const thinking = await client.getSessionThinking("s1");

    expect(thinking).toEqual([]);
    expect(requests).toHaveLength(3);
    expect(requests[0]!.url).toBe("http://127.0.0.1:8420/api/sessions/s1/turns");
    expect(JSON.parse(requests[0]!.body ?? "{}")).toEqual({
      prompt: "hello",
      include_live: true,
    });
    expect(requests[1]!.url).toBe(
      "http://127.0.0.1:8420/api/sessions/s1/stream?after_seq=12&live=true",
    );
  });
});
