import { afterEach, describe, expect, it, vi } from "vitest";

import * as api from "@/api/client";
import type { SessionInfo } from "@/api/client";
import { buildChatTurns } from "@/lib/harness/turns";
import { HarnessStore } from "@/store/harness-store";

vi.mock("@/api/client", async () => {
  const actual = await vi.importActual<typeof import("@/api/client")>("@/api/client");
  return { ...actual, USE_MOCK_DATA: false };
});

describe("F259: Own copy disabled-filters plain note", () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("seeds a plain MelNote line when createSession returns worktree_note, without starting a Working turn", async () => {
    const note =
      "Project Git filters were switched off when making this copy, so some files may look different in the copy.";
    vi.spyOn(api, "createSession").mockResolvedValue({
      session_id: "sess-wt-note",
      title: "New session",
      agent_name: "build",
      model_spec: "openai:gpt-5.4",
      sandbox: "local",
      has_workspace: true,
      workspace_root: "/tmp/wt/sess-wt-note",
      project_root: "/tmp/repo",
      use_worktree: true,
      worktree_branch: "mel/sess-wt-note",
      worktree_note: note,
      auto_approve: false,
      permission_mode: "supervised",
      status: "idle",
      turns: 0,
      input_tokens: 0,
      output_tokens: 0,
      cache_read_tokens: 0,
      requests: 0,
      created_at: "2027-01-02T00:00:00Z",
    } as SessionInfo);
    vi.spyOn(api, "getRecentWorkspaces").mockResolvedValue({
      current: null,
      recent: [],
      picker_supported: false,
    });

    const store = new HarnessStore({ syncPollIntervalMs: 0 });
    const created = await store.createSession({
      workspace_root: "/tmp/repo",
      use_worktree: true,
    });
    expect(created?.session_id).toBe("sess-wt-note");

    const evs = store.getState().events["sess-wt-note"] ?? [];
    expect(evs).toHaveLength(1);
    expect(evs[0]?.event_type).toBe("MelNote");

    const turns = buildChatTurns(evs, { busy: false });
    expect(turns).toHaveLength(1);
    expect(turns[0]?.inProgress).toBe(false);
    expect(turns[0]?.chatNotices).toHaveLength(1);
    expect(turns[0]?.chatNotices[0]).toMatchObject({ kind: "mel_note", message: note });
    store.dispose();
  });
});
