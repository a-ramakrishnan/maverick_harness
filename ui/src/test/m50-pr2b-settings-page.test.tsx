import { createMemoryHistory, RouterProvider } from "@tanstack/react-router";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import * as api from "@/api/client";
import type { SessionInfo, SettingsSnapshot } from "@/api/client";
import { getRouter } from "@/router";
import { HarnessStore } from "@/store/harness-store";

vi.mock("@/api/client", async () => {
  const actual = await vi.importActual<typeof import("@/api/client")>("@/api/client");
  return { ...actual, USE_MOCK_DATA: false };
});

function makeSnapshot(overrides: Partial<SettingsSnapshot> = {}): SettingsSnapshot {
  return {
    settings: {
      appearance: "system",
      text_size: "default",
      send_key: "enter",
      default_model: "",
      default_permission_mode: "supervised",
      default_use_worktree: false,
      default_sandbox: "local",
      trace_summaries: false,
    },
    existed: true,
    warnings: [],
    settings_path: "/Users/test/.maverick/settings.json",
    config_path: "/Users/test/.maverick/config.toml",
    env_path: "/Users/test/.maverick/.env",
    workspace_root: "/tmp/proj-a",
    allow_api_auto_approve: false,
    providers: {
      openai: { configured: true, status: "saved", source: "dotenv", env_override: false },
      anthropic: { configured: false, status: "not_set", source: "none", env_override: false },
      openrouter: { configured: true, status: "saved", source: "env", env_override: true },
      ollama: {
        configured: true,
        base_url: "http://localhost:11434/v1",
        source: "default",
        env_override: false,
        detected_models: ["ollama:qwen3.5:9b"],
      },
      lmstudio: {
        configured: false,
        base_url: "http://localhost:1234/v1",
        source: "default",
        env_override: false,
        detected_models: [],
      },
    },
    models: ["openai:gpt-5.4-mini", "ollama:qwen3.5:9b", "anthropic:claude-sonnet-4-6"],
    models_by_provider: {},
    unavailable_providers: {},
    role_models: [
      {
        role: "main",
        user_value: ["openai:gpt-5.4-mini"],
        project_value: [],
        effective_model: "openai:gpt-5.4-mini",
        source: "user",
        project_override: false,
      },
      {
        role: "plan",
        user_value: [],
        project_value: ["anthropic:claude-sonnet-4-6"],
        effective_model: "anthropic:claude-sonnet-4-6",
        source: "repo",
        project_override: true,
      },
      {
        role: "reviewer",
        user_value: [],
        project_value: [],
        effective_model: "openai:gpt-5.4-mini",
        source: "main",
        project_override: false,
      },
      {
        role: "explore",
        user_value: [],
        project_value: [],
        effective_model: "ollama:qwen3.5:9b",
        source: "pool",
        project_override: false,
      },
      {
        role: "summarizer",
        user_value: [],
        project_value: [],
        effective_model: "openai:gpt-5.4-mini",
        source: "main",
        project_override: false,
      },
    ],
    fallback: {
      user_value: [],
      project_value: [],
      effective_models: [],
      project_override: false,
    },
    config_error: null,
    routing_warnings: [],
    budget_limits: {
      max_turn_cost_usd: 0.5,
      max_session_cost_usd: 5.0,
      max_turn_tokens: 50000,
      max_session_tokens: null,
      summary: "turn $0.50, session $5.00",
      warnings: [],
    },
    mcp_servers: [
      { name: "github", status: "ready", transport: "stdio", source: "user", reason: "" },
    ],
    mcp_errors: [],
    ...overrides,
  };
}

function makeHealth(allowAuto = false): Awaited<ReturnType<typeof api.getHealth>> {
  return {
    status: "ok",
    version: "0.14.0",
    api_version: 1,
    workspace_root: "/tmp/proj-a",
    workspace_is_git: true,
    agents: ["build", "explore", "plan", "reviewer"],
    providers: ["openai", "anthropic", "openrouter", "ollama", "lmstudio"],
    default_model: "openai:gpt-5.4-mini",
    models: ["openai:gpt-5.4-mini", "ollama:qwen3.5:9b", "anthropic:claude-sonnet-4-6"],
    allow_api_auto_approve: allowAuto,
    capabilities: {
      interaction: true,
      plan_mode: true,
      sleep: true,
      steer: true,
      interrupt: true,
      workspaces: true,
      workspace_picker: false,
      detached_turns: false,
      settings: true,
    },
  };
}

function makeSession(): SessionInfo {
  return {
    session_id: "sess-a",
    title: "Chat Alpha",
    agent_name: "build",
    model_spec: "openai:gpt-5.4-mini",
    sandbox: "local",
    auto_approve: false,
    permission_mode: "supervised",
    status: "idle",
    turns: 1,
    input_tokens: 100,
    output_tokens: 50,
    cache_read_tokens: 0,
    requests: 1,
    workspace_root: "/tmp/proj-a",
    project_root: "/tmp/proj-a",
    has_workspace: true,
  };
}

function mockBaseApi(snap: SettingsSnapshot, sessions: SessionInfo[] = [makeSession()]) {
  vi.spyOn(api, "getHealth").mockResolvedValue(makeHealth(snap.allow_api_auto_approve));
  vi.spyOn(api, "listSessions").mockResolvedValue(sessions);
  vi.spyOn(api, "listTerminalSessions").mockResolvedValue([]);
  vi.spyOn(api, "getRecentWorkspaces").mockResolvedValue({
    current: {
      path: "/tmp/proj-a",
      name: "proj-a",
      is_git_repo: true,
      is_current: true,
      session_count: sessions.length,
    },
    recent: [],
    picker_supported: false,
  });
  vi.spyOn(api, "getSessionEvents").mockResolvedValue([]);
  vi.spyOn(api, "getSessionThinking").mockResolvedValue([]);
  vi.spyOn(api, "getSessionDiff").mockResolvedValue({
    is_git_repo: true,
    scope: "turn",
    base_ref: "",
    files: [],
    truncated: false,
    raw_diff: "",
  });
  vi.spyOn(api, "getWorkspaceContext").mockResolvedValue({
    workspace: "/tmp/proj-a",
    has_workspace: true,
    exists: true,
    is_git_repo: true,
    instruction_files: [],
    skills: [],
  });
  vi.spyOn(api, "getSessionPolicy").mockResolvedValue({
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
  });
}

describe("M50 PR 2B Phase 6: Settings page, plain sidebar, and Back with draft preserved", () => {
  beforeEach(() => {
    window.localStorage.clear();
    document.documentElement.classList.remove("dark");
    delete document.documentElement.dataset["textSize"];
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("opens Settings with Cmd+comma, replaces the left panel with 6 plain sections, and Back returns to the exact chat with typed text kept", async () => {
    let currentSnap = makeSnapshot();
    mockBaseApi(currentSnap);
    vi.spyOn(api, "getUserSettings").mockImplementation(async () => currentSnap);
    vi.spyOn(api, "patchUserSettings").mockImplementation(async (patch) => {
      currentSnap = makeSnapshot({
        settings: { ...currentSnap.settings, ...patch },
      });
      return currentSnap;
    });

    const history = createMemoryHistory({ initialEntries: ["/?session=sess-a"] });
    const router = getRouter(history);

    render(<RouterProvider router={router} />);

    const textarea = await screen.findByLabelText("Prompt");
    fireEvent.change(textarea, { target: { value: "keep this unsent draft text" } });
    expect((textarea as HTMLTextAreaElement).value).toBe("keep this unsent draft text");

    // Open Settings via Cmd+,
    fireEvent.keyDown(window, { key: ",", metaKey: true });

    await waitFor(() => {
      expect(screen.getByRole("navigation", { name: "Settings sections" })).toBeInTheDocument();
    });
    // Left panel IS the Settings menu — never a second sidebar alongside chat list
    expect(screen.queryByRole("button", { name: /New Session/i })).not.toBeInTheDocument();
    expect(screen.getByRole("heading", { name: "General" })).toBeInTheDocument();

    // Change Appearance to Dark and Text size to Large -> applies immediately
    fireEvent.click(screen.getByRole("button", { name: "Dark" }));
    fireEvent.click(screen.getByRole("button", { name: "Large" }));
    await waitFor(() => {
      expect(document.documentElement.classList.contains("dark")).toBe(true);
      expect(document.documentElement.dataset["textSize"]).toBe("large");
    });

    // Click Back -> returns straight to Chat Alpha with typed text intact!
    fireEvent.click(screen.getByTestId("settings-back-button"));
    const returnedTextarea = await screen.findByLabelText("Prompt");
    expect((returnedTextarea as HTMLTextAreaElement).value).toBe("keep this unsent draft text");
  });

  it("exposes every old setting in its new section, refuses Full access as default, hides keys, and shows project/env overrides", async () => {
    const fakeSecret = ["test", "key", "not", "real", "999888"].join("-");
    const snap = makeSnapshot({ allow_api_auto_approve: true });
    mockBaseApi(snap);
    vi.spyOn(api, "getUserSettings").mockResolvedValue(snap);
    const saveKeysSpy = vi.spyOn(api, "saveSettingsKeys").mockResolvedValue(
      makeSnapshot({
        allow_api_auto_approve: true,
        providers: {
          ...snap.providers,
          anthropic: { configured: true, status: "saved", source: "session", env_override: false },
        },
      }),
    );
    const listCmdSpy = vi.spyOn(api, "listAllowedCommands").mockResolvedValue({
      project_root: null,
      entries: [
        {
          id: "cmd-1",
          project_root: "/tmp/proj-a",
          command: "pytest -q",
          cwd_rel: ".",
          sandbox_type: "local",
          created_at: "2027-01-01T00:00:00Z",
          session_id: "sess-a",
        },
      ],
      warning: null,
    });
    const removeCmdSpy = vi.spyOn(api, "removeAllowedCommand").mockResolvedValue({
      removed: true,
      id: "cmd-1",
    });

    const history = createMemoryHistory({ initialEntries: ["/settings?section=new-chats"] });
    const router = getRouter(history);

    render(<RouterProvider router={router} />);

    // 1. New chats: NO Full access option even when allow_api_auto_approve=true
    await screen.findByRole("heading", { name: "New chats" });
    expect(screen.getAllByText(/Applies to new chats/i).length).toBeGreaterThanOrEqual(1);
    expect(screen.getByRole("button", { name: "Ask before edits & commands" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Auto-accept edits" })).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /Full access/i })).not.toBeInTheDocument();
    expect(screen.getByLabelText("Default model")).toBeInTheDocument();
    expect(screen.getByRole("group", { name: "Project folder or own copy" })).toBeInTheDocument();
    expect(screen.getByRole("group", { name: "Where commands run" })).toBeInTheDocument();

    // 2. Models: keys show ONLY Saved/Not set, env override & project override disabled, explicit Save + "Only until Mel closes"
    fireEvent.click(screen.getByRole("link", { name: "Models" }));
    await screen.findByRole("heading", { name: "Models" });

    expect(screen.getByLabelText("OpenRouter API key")).toBeDisabled();
    expect(screen.getByText("Set by environment")).toBeInTheDocument();
    expect(screen.getByLabelText("Model for plan role")).toBeDisabled();
    expect(screen.getByText("Set by project")).toBeInTheDocument();

    // Enter an Anthropic key, check "Only until Mel closes", and click Save
    fireEvent.change(screen.getByLabelText("Anthropic API key"), {
      target: { value: fakeSecret },
    });
    expect(saveKeysSpy).not.toHaveBeenCalled(); // Must NOT auto-save before clicking Save!
    fireEvent.click(screen.getByLabelText("Only until Mel closes"));
    fireEvent.click(screen.getByRole("button", { name: "Save" }));

    await waitFor(() => {
      expect(saveKeysSpy).toHaveBeenCalledWith(
        expect.objectContaining({
          anthropic_api_key: fakeSecret,
          save_to_env: false,
        }),
      );
    });
    // Input is cleared and the key NEVER appears anywhere in the page text!
    expect((screen.getByLabelText("Anthropic API key") as HTMLInputElement).value).toBe("");
    expect(document.body.textContent).not.toContain(fakeSecret);
    expect(document.body.textContent).not.toContain("999888");

    // 3. Permissions: allowed commands with Remove, MCP servers, Full access read-only (no toggle!)
    fireEvent.click(screen.getByRole("link", { name: "Permissions" }));
    await screen.findByRole("heading", { name: "Permissions" });
    await waitFor(() => expect(listCmdSpy).toHaveBeenCalled());
    expect(await screen.findByText("pytest -q")).toBeInTheDocument();
    expect(screen.getByText("github")).toBeInTheDocument();
    expect(screen.getByText(/mel --serve --allow-api-auto-approve/i)).toBeInTheDocument();
    expect(screen.queryByRole("switch", { name: /Full access/i })).not.toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /Remove allowed command pytest -q/i }));
    await waitFor(() => expect(removeCmdSpy).toHaveBeenCalledWith("cmd-1"));
    expect(screen.queryByText("pytest -q")).not.toBeInTheDocument();

    // 4. Advanced: cost/token limits, trace summaries, engine status, settings file paths
    fireEvent.click(screen.getByRole("link", { name: "Advanced" }));
    await screen.findByRole("heading", { name: "Advanced" });
    expect(screen.getByText("$0.50")).toBeInTheDocument();
    expect(screen.getByText("$5.00")).toBeInTheDocument();
    expect(screen.getByRole("switch", { name: "Trace summaries" })).toBeInTheDocument();
    expect(screen.getByText(/Engine ready/i)).toBeInTheDocument();
    expect(screen.getByText("/Users/test/.maverick/settings.json")).toBeInTheDocument();

    // 5. Developer: Swarm, Evals, Traces, Telemetry links
    fireEvent.click(screen.getByRole("link", { name: "Developer" }));
    await screen.findByRole("heading", { name: "Developer" });
    expect(screen.getByRole("link", { name: /Swarm/i })).toBeInTheDocument();
    expect(screen.getByRole("link", { name: /Evals/i })).toBeInTheDocument();
    expect(screen.getByRole("link", { name: /Traces/i })).toBeInTheDocument();
    expect(screen.getByRole("link", { name: /Telemetry/i })).toBeInTheDocument();
  });

  it("shows Notifications and Check for updates ONLY inside Mel.app (Electron UA), never in a browser", async () => {
    const snap = makeSnapshot();
    mockBaseApi(snap);
    vi.spyOn(api, "getUserSettings").mockResolvedValue(snap);
    const uaSpy = vi
      .spyOn(window.navigator, "userAgent", "get")
      .mockReturnValue("Mozilla/5.0 Chrome/130.0.0.0 Safari/537.36");

    const history1 = createMemoryHistory({ initialEntries: ["/settings?section=general"] });
    const { unmount } = render(<RouterProvider router={getRouter(history1)} />);

    await screen.findByRole("heading", { name: "General" });
    expect(screen.queryByRole("switch", { name: "Enable notifications" })).not.toBeInTheDocument();
    expect(screen.queryByRole("link", { name: /Check for updates/i })).not.toBeInTheDocument();
    unmount();

    // Inside Mel.app (Electron): BOTH Notifications and Check for updates appear
    uaSpy.mockReturnValue("Mozilla/5.0 Electron/45.8.2 Chrome/130.0.0.0");
    const history2 = createMemoryHistory({ initialEntries: ["/settings?section=general"] });
    render(<RouterProvider router={getRouter(history2)} />);

    await screen.findByRole("heading", { name: "General" });
    expect(screen.getByRole("switch", { name: "Enable notifications" })).toBeInTheDocument();
    const updateLink = screen.getByRole("link", { name: /Check for updates/i });
    expect(updateLink).toHaveAttribute("href", "mel-action://check-for-updates");
  });

  it("syncs settings across two windows via storage event", async () => {
    const snapLight = makeSnapshot({
      settings: { ...makeSnapshot().settings, appearance: "light", text_size: "small" },
    });
    const snapDark = makeSnapshot({
      settings: { ...makeSnapshot().settings, appearance: "dark", text_size: "large" },
    });

    mockBaseApi(snapLight);
    const getSpy = vi
      .spyOn(api, "getUserSettings")
      .mockResolvedValueOnce(snapLight)
      .mockResolvedValueOnce(snapLight)
      .mockResolvedValueOnce(snapDark);

    const store = new HarnessStore({ syncPollIntervalMs: 0 });
    store.start();
    await store.refreshSettings();
    expect(store.getState().userSettings?.appearance).toBe("light");
    expect(document.documentElement.dataset["textSize"]).toBe("small");

    // Simulate another browser window saving settings -> storage event fires
    window.dispatchEvent(
      new StorageEvent("storage", {
        key: "mel.settingsUpdatedAt",
        newValue: String(Date.now()),
      }),
    );

    await waitFor(() => {
      expect(getSpy.mock.calls.length).toBeGreaterThanOrEqual(3);
      expect(store.getState().userSettings?.appearance).toBe("dark");
      expect(document.documentElement.dataset["textSize"]).toBe("large");
    });
    store.dispose();
  });
});
