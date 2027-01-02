import { createMemoryHistory, RouterProvider } from "@tanstack/react-router";
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import * as api from "@/api/client";
import type { SessionInfo, SettingsSnapshot } from "@/api/client";
import { FirstScreen } from "@/components/chat/FirstScreen";
import { THEME_STORAGE_KEY } from "@/components/shell/ThemeToggle";
import { getRouter } from "@/router";
import { HarnessContext, HarnessStore } from "@/store/harness-store";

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
    effective_default_model: "openai:gpt-5.4",
    effective_default_model_source: "auto",
    providers: {
      openai: { configured: true, status: "saved", source: "dotenv", env_override: false },
      anthropic: { configured: true, status: "saved", source: "dotenv", env_override: false },
      openrouter: { configured: false, status: "not_set", source: "none", env_override: false },
      ollama: {
        configured: true,
        base_url: "http://localhost:11434/v1",
        has_password: false,
        source: "default",
        env_override: false,
        detected_models: [],
      },
      lmstudio: {
        configured: false,
        base_url: "http://localhost:1234/v1",
        has_password: false,
        source: "default",
        env_override: false,
        detected_models: [],
      },
    },
    models: ["openai:gpt-5.4", "openai:gpt-5.4-mini", "anthropic:claude-sonnet-4-6"],
    models_by_provider: {},
    unavailable_providers: {},
    role_models: [
      {
        role: "main",
        user_value: [],
        project_value: [],
        effective_model: "openai:gpt-5.4",
        source: "pool",
        project_override: false,
      },
      {
        role: "plan",
        user_value: [],
        project_value: [],
        effective_model: "openai:gpt-5.4",
        source: "pool",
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
      max_turn_cost_usd: null,
      max_session_cost_usd: null,
      max_turn_tokens: null,
      max_session_tokens: null,
      summary: "off",
      warnings: [],
    },
    mcp_servers: [],
    mcp_errors: [],
    ...overrides,
  };
}

function mockBaseApi(snap: SettingsSnapshot) {
  vi.spyOn(api, "getHealth").mockResolvedValue({
    status: "ok",
    version: "0.14.0",
    api_version: 1,
    workspace_root: "/tmp/proj-a",
    workspace_is_git: true,
    agents: ["build", "explore", "plan", "reviewer"],
    providers: ["openai", "anthropic"],
    default_model: snap.effective_default_model ?? "openai:gpt-5.4",
    models: snap.models,
    allow_api_auto_approve: false,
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
  });
  vi.spyOn(api, "listSessions").mockResolvedValue([]);
  vi.spyOn(api, "listTerminalSessions").mockResolvedValue([]);
  vi.spyOn(api, "getRecentWorkspaces").mockResolvedValue({
    current: {
      path: "/tmp/proj-a",
      name: "proj-a",
      is_git_repo: true,
      is_current: true,
      session_count: 0,
    },
    recent: [
      {
        path: "/tmp/proj-b",
        name: "proj-b",
        is_git_repo: true,
        is_current: false,
        session_count: 0,
      },
    ],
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

describe("M50 PR 2B Check 3 UI fixes (Model precedence, F266, F269, F270, F272)", () => {
  beforeEach(() => {
    window.localStorage.clear();
    document.documentElement.classList.remove("dark");
    delete document.documentElement.dataset["textSize"];
  });

  afterEach(() => {
    cleanup();
    vi.restoreAllMocks();
  });

  it("FirstScreen shows the real model across Settings default, Auto, config main, and folder change without reload, and omits model_spec unless picked", async () => {
    let settingsDefault = "";
    let userMain = "";
    const projBMain = "openai:gpt-5.4-mini";
    const autoModel = "openai:gpt-5.4";

    const resolveEffective = (wsRoot?: string) => {
      if (wsRoot === "/tmp/proj-b")
        return { model_spec: projBMain, source: "project", project_override: true };
      if (settingsDefault)
        return { model_spec: settingsDefault, source: "settings", project_override: false };
      if (userMain) return { model_spec: userMain, source: "user_config", project_override: false };
      return { model_spec: autoModel, source: "auto", project_override: false };
    };

    const currentSnap = () =>
      makeSnapshot({
        settings: {
          ...makeSnapshot().settings,
          default_model: settingsDefault,
        },
        effective_default_model: resolveEffective("/tmp/proj-a").model_spec,
        role_models: [
          {
            role: "main",
            user_value: userMain ? [userMain] : [],
            project_value: [],
            effective_model: userMain || autoModel,
            source: userMain ? "user" : "pool",
            project_override: false,
          },
        ],
      });

    mockBaseApi(currentSnap());
    vi.spyOn(api, "getUserSettings").mockImplementation(async () => currentSnap());
    vi.spyOn(api, "patchUserSettings").mockImplementation(async (patch) => {
      if (patch.default_model !== undefined) settingsDefault = patch.default_model;
      return currentSnap();
    });
    vi.spyOn(api, "patchUserRoleModels").mockImplementation(async (roles) => {
      const m = roles["main"];
      userMain = typeof m === "string" ? m : "";
      return currentSnap();
    });
    vi.spyOn(api, "getNewChatDefaultModel").mockImplementation(async (opts) =>
      resolveEffective(opts?.noWorkspace ? undefined : (opts?.workspaceRoot ?? "/tmp/proj-a")),
    );
    const createSpy = vi.spyOn(api, "createSession").mockImplementation(async (req) => {
      const eff = req.model_spec || resolveEffective(req.workspace_root).model_spec;
      return {
        session_id: "sess-new",
        title: "New session",
        agent_name: "build",
        model_spec: eff,
        sandbox: "local",
        auto_approve: false,
        permission_mode: "supervised",
        status: "idle",
        turns: 0,
        input_tokens: 0,
        output_tokens: 0,
        cache_read_tokens: 0,
        requests: 0,
        workspace_root: req.workspace_root ?? "/tmp/proj-a",
        project_root: req.workspace_root ?? "/tmp/proj-a",
        has_workspace: !req.no_workspace,
      } as SessionInfo;
    });
    vi.spyOn(api, "streamTurn").mockImplementation(async function* () {
      yield {
        event_type: "AssistantReply",
        ts: "2027-01-01T00:00:00Z",
        text: "done",
        steps: 1,
        requests: 1,
        input_tokens: 1,
        output_tokens: 1,
        cache_read_tokens: 0,
      };
    });

    const history = createMemoryHistory({ initialEntries: ["/?new=true"] });
    const router = getRouter(history);
    const { unmount } = render(<RouterProvider router={router} />);

    // 1. Initially shows automatic choice: gpt-5.4
    await waitFor(() => {
      expect(screen.getByLabelText("Model")).toHaveTextContent("gpt-5.4");
    });

    // 2. Go to Settings -> New chats, set default model to gpt-5.4-mini, go Back -> updates without reload
    fireEvent.click(screen.getByTestId("sidebar-settings-link"));
    fireEvent.click(await screen.findByRole("link", { name: "New chats" }));
    const defaultSelect = await screen.findByLabelText("Default model");
    fireEvent.change(defaultSelect, { target: { value: "openai:gpt-5.4-mini" } });
    fireEvent.click(screen.getByTestId("settings-back-button"));
    await waitFor(() => {
      expect(screen.getByLabelText("Model")).toHaveTextContent("gpt-5.4-mini");
    });

    // 3. Switch Settings default back to Auto ("") -> reverts to gpt-5.4
    fireEvent.click(screen.getByTestId("sidebar-settings-link"));
    fireEvent.click(await screen.findByRole("link", { name: "New chats" }));
    fireEvent.change(await screen.findByLabelText("Default model"), { target: { value: "" } });
    fireEvent.click(screen.getByTestId("settings-back-button"));
    await waitFor(() => {
      expect(screen.getByLabelText("Model")).toHaveTextContent("gpt-5.4");
    });

    // 4. Change main role in Settings -> Models to claude-sonnet-4-6 -> FirstScreen updates without reload
    fireEvent.click(screen.getByTestId("sidebar-settings-link"));
    fireEvent.click(await screen.findByRole("link", { name: "Models" }));
    fireEvent.change(await screen.findByLabelText("Model for main role"), {
      target: { value: "anthropic:claude-sonnet-4-6" },
    });
    fireEvent.click(screen.getByTestId("settings-back-button"));
    await waitFor(() => {
      expect(screen.getByLabelText("Model")).toHaveTextContent("claude-sonnet-4-6");
    });

    // 5. Sending without touching the model picker omits model_spec so the server resolves it fresh
    const prompt = screen.getByLabelText("Prompt");
    fireEvent.change(prompt, { target: { value: "hello" } });
    fireEvent.keyDown(prompt, { key: "Enter" });

    await waitFor(() => {
      expect(createSpy).toHaveBeenCalledTimes(1);
    });
    const sentReq = createSpy.mock.calls[0]?.[0];
    expect(sentReq?.model_spec).toBeUndefined();
    expect(sentReq?.workspace_root).toBe("/tmp/proj-a");
    unmount();
  });

  it("F266: window focus reads saved settings with probeLocal=false; opening Models probes local servers", async () => {
    const snap = makeSnapshot();
    mockBaseApi(snap);
    const getSpy = vi.spyOn(api, "getUserSettings").mockResolvedValue(snap);

    const store = new HarnessStore({ syncPollIntervalMs: 0 });
    store.start();
    await waitFor(() => expect(getSpy).toHaveBeenCalled());
    getSpy.mockClear();

    window.dispatchEvent(new Event("focus"));
    await waitFor(() => {
      expect(getSpy).toHaveBeenCalledWith({ probeLocal: false });
    });
    store.dispose();

    // Opening Settings -> Models probes local models (probeLocal: true)
    getSpy.mockClear();
    const history = createMemoryHistory({ initialEntries: ["/settings?section=models"] });
    render(<RouterProvider router={getRouter(history)} />);
    await screen.findByRole("heading", { name: "Models" });
    await waitFor(() => {
      expect(getSpy).toHaveBeenCalledWith({ probeLocal: true });
    });
  });

  it("F269: preserves existing browser Dark mode when no settings.json exists on first setting change", async () => {
    window.localStorage.setItem(THEME_STORAGE_KEY, "dark");
    document.documentElement.classList.add("dark");

    const initialSnap = makeSnapshot({
      existed: false,
      settings: { ...makeSnapshot().settings, appearance: "system", text_size: "default" },
    });
    mockBaseApi(initialSnap);
    vi.spyOn(api, "getUserSettings").mockResolvedValue(initialSnap);
    const patchSpy = vi.spyOn(api, "patchUserSettings").mockImplementation(async (patch) =>
      makeSnapshot({
        existed: true,
        settings: { ...initialSnap.settings, ...patch },
      }),
    );

    const history = createMemoryHistory({ initialEntries: ["/settings?section=general"] });
    render(<RouterProvider router={getRouter(history)} />);

    await screen.findByRole("heading", { name: "General" });
    await waitFor(() => {
      expect(screen.getByRole("button", { name: "Dark" })).toHaveAttribute("aria-pressed", "true");
    });

    // Change Text size to Large -> must carry over appearance: "dark" and stay dark!
    fireEvent.click(screen.getByRole("button", { name: "Large" }));
    await waitFor(() => {
      expect(patchSpy).toHaveBeenCalledWith({ appearance: "dark", text_size: "large" });
    });
    expect(document.documentElement.classList.contains("dark")).toBe(true);
    expect(screen.getByRole("button", { name: "Dark" })).toHaveAttribute("aria-pressed", "true");
  });

  it("F270: fallback with two models shows all of them and asks before replacing or updating first entry", async () => {
    const snap = makeSnapshot({
      fallback: {
        user_value: ["openai:gpt-5.4", "anthropic:claude-sonnet-4-6"],
        project_value: [],
        effective_models: ["openai:gpt-5.4", "anthropic:claude-sonnet-4-6"],
        project_override: false,
      },
    });
    mockBaseApi(snap);
    vi.spyOn(api, "getUserSettings").mockResolvedValue(snap);
    const patchRolesSpy = vi.spyOn(api, "patchUserRoleModels").mockResolvedValue(snap);

    const history = createMemoryHistory({ initialEntries: ["/settings?section=models"] });
    render(<RouterProvider router={getRouter(history)} />);

    await screen.findByRole("heading", { name: "Models" });
    // Both models in the list are visible
    expect(
      screen.getByText(/List: openai:gpt-5\.4, anthropic:claude-sonnet-4-6/),
    ).toBeInTheDocument();

    // Selecting a new model asks before replacing (no immediate overwrite!)
    const fbSelect = screen.getByLabelText("Model for fallback role");
    fireEvent.change(fbSelect, { target: { value: "openai:gpt-5.4-mini" } });
    expect(patchRolesSpy).not.toHaveBeenCalled();
    expect(
      screen.getByRole("alertdialog", { name: /Confirm updating fallback model list/i }),
    ).toBeInTheDocument();

    // Cancel keeps the list untouched
    fireEvent.click(screen.getByRole("button", { name: "Cancel" }));
    expect(patchRolesSpy).not.toHaveBeenCalled();

    // Choosing "Update first only" preserves the second model in the list
    fireEvent.change(fbSelect, { target: { value: "openai:gpt-5.4-mini" } });
    fireEvent.click(screen.getByRole("button", { name: "Update first only" }));
    await waitFor(() => {
      expect(patchRolesSpy).toHaveBeenCalledWith({
        fallback: ["openai:gpt-5.4-mini", "anthropic:claude-sonnet-4-6"],
      });
    });

    // Choosing "Replace list" replaces the whole list
    patchRolesSpy.mockClear();
    fireEvent.change(fbSelect, { target: { value: "openai:gpt-5.4-mini" } });
    fireEvent.click(screen.getByRole("button", { name: "Replace list" }));
    await waitFor(() => {
      expect(patchRolesSpy).toHaveBeenCalledWith({
        fallback: "openai:gpt-5.4-mini",
      });
    });
  });

  it("F272: shows Password saved badge without exposing password and wraps cleanly at 320px with large text", async () => {
    Object.defineProperty(window, "innerWidth", { value: 320, configurable: true });
    document.documentElement.dataset["textSize"] = "large";

    const snap = makeSnapshot({
      settings: { ...makeSnapshot().settings, text_size: "large" },
      providers: {
        ...makeSnapshot().providers,
        ollama: {
          configured: true,
          base_url: "http://alice@127.0.0.1:11434/v1",
          has_password: true,
          source: "dotenv",
          env_override: false,
          detected_models: ["ollama:qwen3.5:9b"],
        },
      },
    });
    mockBaseApi(snap);
    vi.spyOn(api, "getUserSettings").mockResolvedValue(snap);

    const history = createMemoryHistory({ initialEntries: ["/settings?section=models"] });
    render(<RouterProvider router={getRouter(history)} />);

    await screen.findByRole("heading", { name: "Models" });
    expect(screen.getByText("Password saved")).toBeInTheDocument();
    const ollamaInput = screen.getByLabelText("Ollama address") as HTMLInputElement;
    expect(ollamaInput.value).toBe("http://alice@127.0.0.1:11434/v1");
    expect(ollamaInput.className).toContain("min-w-0");
    expect(ollamaInput.className).toContain("w-full");
    // Label/badge header row wraps cleanly at 320px with large text
    const headerRow = screen.getByText("Ollama address").parentElement;
    expect(headerRow?.className).toContain("flex-wrap");
  });

  it("FirstScreen updates displayed model when switching to a folder with its own main and omits model_spec unless picked", async () => {
    const snap = makeSnapshot({ effective_default_model: "openai:gpt-5.4" });
    mockBaseApi(snap);
    vi.spyOn(api, "getUserSettings").mockResolvedValue(snap);
    vi.spyOn(api, "getNewChatDefaultModel").mockImplementation(async (opts) => {
      if (opts?.workspaceRoot === "/tmp/proj-b") {
        return {
          model_spec: "anthropic:claude-sonnet-4-6",
          source: "project",
          project_override: true,
        };
      }
      return {
        model_spec: "openai:gpt-5.4",
        source: "auto",
        project_override: false,
      };
    });
    const createSpy = vi.spyOn(api, "createSession").mockResolvedValue({
      session_id: "sess-proj-b",
      title: "New session",
      agent_name: "build",
      model_spec: "anthropic:claude-sonnet-4-6",
      sandbox: "local",
      auto_approve: false,
      permission_mode: "supervised",
      status: "idle",
      turns: 0,
      input_tokens: 0,
      output_tokens: 0,
      cache_read_tokens: 0,
      requests: 0,
      workspace_root: "/tmp/proj-b",
      project_root: "/tmp/proj-b",
      has_workspace: true,
    } as SessionInfo);

    const store = new HarnessStore({ syncPollIntervalMs: 0 });
    await store.refresh();
    const sendSpy = vi.spyOn(store, "sendPrompt").mockResolvedValue(undefined);

    render(
      <HarnessContext.Provider value={store}>
        <FirstScreen onCreatedAndSent={vi.fn()} />
      </HarnessContext.Provider>,
    );

    await waitFor(() => {
      expect(screen.getByLabelText("Model")).toHaveTextContent("gpt-5.4");
    });

    // Switch folder to proj-b (which has its own main = claude-sonnet-4-6)
    fireEvent.click(screen.getByRole("button", { name: "Project folder" }));
    fireEvent.click(await screen.findByRole("button", { name: /proj-b/i }));
    await waitFor(() => {
      expect(screen.getByLabelText("Model")).toHaveTextContent("claude-sonnet-4-6");
    });

    // Sending without touching the model picker omits model_spec so the server uses proj-b's main
    const prompt = screen.getByLabelText("Prompt");
    fireEvent.change(prompt, { target: { value: "hello proj-b" } });
    fireEvent.keyDown(prompt, { key: "Enter" });

    await waitFor(() => {
      expect(createSpy).toHaveBeenCalledTimes(1);
      expect(sendSpy).toHaveBeenCalledWith("sess-proj-b", "hello proj-b");
    });
    expect(createSpy.mock.calls[0]?.[0]?.model_spec).toBeUndefined();
    expect(createSpy.mock.calls[0]?.[0]?.workspace_root).toBe("/tmp/proj-b");
    store.dispose();
  });

  it("Check 4: FirstScreen sends agent_name and updates displayed model when switching between Build and Plan", async () => {
    const snap = makeSnapshot({ effective_default_model: "openai:gpt-5.4" });
    mockBaseApi(snap);
    vi.spyOn(api, "getUserSettings").mockResolvedValue(snap);
    const defaultModelSpy = vi
      .spyOn(api, "getNewChatDefaultModel")
      .mockImplementation(async (opts) => {
        if (opts?.agentName === "plan") {
          return {
            model_spec: "anthropic:claude-sonnet-4-6",
            source: "user_role",
            project_override: false,
          };
        }
        return {
          model_spec: "openai:gpt-5.4",
          source: "settings",
          project_override: false,
        };
      });
    const createSpy = vi.spyOn(api, "createSession").mockResolvedValue({
      session_id: "sess-plan",
      title: "New session",
      agent_name: "plan",
      model_spec: "anthropic:claude-sonnet-4-6",
      sandbox: "local",
      auto_approve: false,
      permission_mode: "supervised",
      status: "idle",
      turns: 0,
      input_tokens: 0,
      output_tokens: 0,
      cache_read_tokens: 0,
      requests: 0,
      workspace_root: "/tmp/proj-a",
      project_root: "/tmp/proj-a",
      has_workspace: true,
    } as SessionInfo);

    const store = new HarnessStore({ syncPollIntervalMs: 0 });
    await store.refresh();
    const sendSpy = vi.spyOn(store, "sendPrompt").mockResolvedValue(undefined);

    render(
      <HarnessContext.Provider value={store}>
        <FirstScreen onCreatedAndSent={vi.fn()} />
      </HarnessContext.Provider>,
    );

    // Initially Build shows openai:gpt-5.4
    await waitFor(() => {
      expect(screen.getByLabelText("Model")).toHaveTextContent("gpt-5.4");
    });
    expect(defaultModelSpy).toHaveBeenCalledWith(
      expect.objectContaining({ workspaceRoot: "/tmp/proj-a", agentName: "build" }),
    );

    // Switch Agent to Plan via the '+' menu -> asks server again with agentName="plan" and shows claude-sonnet-4-6
    fireEvent.click(screen.getByRole("button", { name: "More actions" }));
    fireEvent.click(await screen.findByRole("menuitemradio", { name: /^plan/i }));
    await waitFor(() => {
      expect(screen.getByLabelText("Model")).toHaveTextContent("claude-sonnet-4-6");
    });
    expect(defaultModelSpy).toHaveBeenCalledWith(
      expect.objectContaining({ workspaceRoot: "/tmp/proj-a", agentName: "plan" }),
    );

    // Sending omits model_spec and passes agent_name="plan"
    const prompt = screen.getByLabelText("Prompt");
    fireEvent.change(prompt, { target: { value: "make a plan" } });
    fireEvent.keyDown(prompt, { key: "Enter" });
    await waitFor(() => {
      expect(createSpy).toHaveBeenCalledTimes(1);
      expect(sendSpy).toHaveBeenCalledWith("sess-plan", "make a plan");
    });
    expect(createSpy.mock.calls[0]?.[0]?.agent_name).toBe("plan");
    expect(createSpy.mock.calls[0]?.[0]?.model_spec).toBeUndefined();
    store.dispose();
  });
});
