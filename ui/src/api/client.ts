/**
 * Typed client for `maverick-harness --serve`.
 *
 * Set VITE_USE_MOCK=false (in ui/.env.local) to talk to the live local engine at BASE_URL.
 * Supply the per-launch Bearer token via VITE_MAVERICK_TOKEN or the sidebar Token input.
 */
import * as mock from "./mock/engine";

const envMock = import.meta.env["VITE_USE_MOCK"] as string | undefined;
export const USE_MOCK_DATA = envMock !== undefined ? envMock !== "false" : true;
const envApiUrl = import.meta.env["VITE_API_URL"] as string | undefined;
export const BASE_URL =
  envApiUrl !== undefined
    ? envApiUrl
    : typeof window !== "undefined" && window.location.port !== "5173"
      ? ""
      : "http://127.0.0.1:8420";

const TOKEN_STORAGE_KEY = "maverick_api_token";

export function getApiToken(): string {
  if (typeof window !== "undefined") {
    if (window.location.hash.includes("token=")) {
      const params = new URLSearchParams(window.location.hash.slice(1));
      const hashToken = params.get("token")?.trim();
      if (hashToken) {
        window.sessionStorage.setItem(TOKEN_STORAGE_KEY, hashToken);
        params.delete("token");
        const rest = params.toString();
        window.history.replaceState(
          null,
          "",
          window.location.pathname + window.location.search + (rest ? `#${rest}` : ""),
        );
        return hashToken;
      }
    }
    const saved = window.sessionStorage.getItem(TOKEN_STORAGE_KEY);
    if (saved) return saved;
  }
  return (import.meta.env["VITE_MAVERICK_TOKEN"] as string | undefined) ?? "";
}

export function setApiToken(token: string): void {
  if (typeof window === "undefined") return;
  const trimmed = token.trim();
  if (trimmed) window.sessionStorage.setItem(TOKEN_STORAGE_KEY, trimmed);
  else window.sessionStorage.removeItem(TOKEN_STORAGE_KEY);
}

export type AgentName = "build" | "plan" | "explore" | "reviewer";
export type PermissionMode = "supervised" | "auto_edits" | "full_access";
export type ProvenanceCheckSetting = "off" | "default" | "always";
export type RiskClass = "read" | "write_local" | "exec" | "egress" | "external";
export type PermissionOutcome =
  | "allowed_auto"
  | "approved_once"
  | "approved_session"
  | "rejected"
  | "denied_rule"
  | "denied_unattended";
export type PermissionDecider =
  "policy" | "user" | "user_terminal" | "user_web" | "user_zed" | "unattended";

export type TodoStatus = "pending" | "in_progress" | "completed";

export interface TodoItem {
  text: string;
  status: TodoStatus;
}

export interface TodoTimelineEntry {
  text: string;
  status: TodoStatus;
  created_step: number;
  started_step?: number | null;
  completed_step?: number | null;
  dropped?: boolean;
}

export interface PolicyToolEntry {
  name: string;
  risk_class: RiskClass;
  builtin: boolean;
  always_ask: boolean;
}

export interface PolicyEvaluatorEntry {
  name: string;
  origin: string;
  detail: string;
}

export interface FileEditPreviewDiffLine {
  kind: "context" | "add" | "del" | "hunk";
  old_line: number | null;
  new_line: number | null;
  text: string;
}

export interface FileEditPreview {
  path: string;
  is_new?: boolean;
  is_binary?: boolean;
  too_large?: boolean;
  truncated?: boolean;
  original?: string | null;
  proposed?: string | null;
  original_bytes?: number;
  proposed_bytes?: number;
  diff_lines?: FileEditPreviewDiffLine[];
  additions?: number;
  deletions?: number;
  diff_truncated?: boolean;
  diff_omitted_lines?: number;
  change_summary?: string;
  hidden_secrets_changed?: boolean;
  reason?: string;
  error?: string;
}

export interface ProvenanceMatchInfo {
  path: string;
  display_path: string;
  rel_path?: string | null;
  in_workspace: boolean;
  origin: string;
  created_at: string;
  size_bytes: number;
  is_binary: boolean;
  preview_lines: string[];
  total_lines: number;
  truncated: boolean;
  reason_note: string;
  via_tool?: string;
}

export interface AllowedCommandEntry {
  id: string;
  project_root: string;
  command: string;
  cwd_rel: string;
  sandbox_type: "local" | "docker";
  created_at: string;
  session_id: string;
}

export interface SessionPolicySummary {
  mode: PermissionMode;
  class_actions: Record<RiskClass, "allow" | "ask">;
  allowed_tools: string[];
  always_ask: string[];
  tools: PolicyToolEntry[];
  evaluators: PolicyEvaluatorEntry[];
  warnings: string[];
  provenance_check?: ProvenanceCheckSetting;
  project_root?: string;
  allowed_commands?: AllowedCommandEntry[];
  auto_allow_read_only_commands?: boolean;
}

export interface ApprovalSubmitResult {
  call_id: string;
  approved: boolean;
  hard_floor?: boolean;
  once_only?: boolean;
  permission_mode?: PermissionMode;
  auto_approve?: boolean;
  allowed_tools?: string[];
  allowed_command?: AllowedCommandEntry;
  released_call_ids?: string[];
}

export interface RoleSkippedCandidate {
  model_spec: string;
  reason: string;
  source?: string;
}

export interface RoleResolutionInfo {
  role: string;
  model_spec: string;
  source: string;
  skipped: RoleSkippedCandidate[];
}

export interface ServerCapabilities {
  interaction?: boolean;
  plan_mode?: boolean;
  sleep?: boolean;
  steer?: boolean;
  interrupt?: boolean;
  workspaces?: boolean;
  workspace_picker?: boolean;
  detached_turns?: boolean;
  queue_edit?: boolean;
  pending_model?: boolean;
  file_mentions?: boolean;
  no_workspace?: boolean;
  settings?: boolean;
}

export interface HealthInfo {
  status: string;
  version?: string;
  api_version?: number;
  workspace_root?: string;
  workspace_is_git?: boolean;
  capabilities?: ServerCapabilities;
  session_locks?: boolean;
  agents: AgentName[];
  providers: string[];
  default_model: string;
  models?: string[];
  models_by_provider?: Record<string, string[]>;
  unavailable_providers?: Record<string, string>;
  roles?: RoleResolutionInfo[];
  fallback?: string[];
  routing_warnings?: string[];
  allow_api_auto_approve: boolean;
}

export interface ProviderSettings {
  openai: { configured: boolean; masked_key: string; unavailable_reason?: string | null };
  anthropic: { configured: boolean; masked_key: string; unavailable_reason?: string | null };
  openrouter: { configured: boolean; masked_key: string; unavailable_reason?: string | null };
  ollama: {
    configured: boolean;
    base_url: string;
    detected_models: string[];
    unavailable_reason?: string | null;
  };
  lmstudio: {
    configured: boolean;
    base_url: string;
    detected_models?: string[];
    unavailable_reason?: string | null;
  };
  models?: string[];
  unavailable_providers?: Record<string, string>;
  roles?: RoleResolutionInfo[];
  fallback?: string[];
  routing_warnings?: string[];
}

export interface ProviderSettingsUpdate {
  openai_api_key?: string;
  anthropic_api_key?: string;
  openrouter_api_key?: string;
  ollama_base_url?: string;
  lmstudio_base_url?: string;
  save_to_env?: boolean;
}

export interface QueuedPrompt {
  queue_id: string;
  prompt: string;
  created_at: string;
  held?: boolean;
  paused?: boolean;
}

export interface PendingSteer {
  steer_id: string;
  text: string;
}

export interface McpServerStatus {
  name: string;
  state: "connected" | "skipped" | "failed" | "pending_approval";
  reason: string;
  source: "user" | "project" | "explicit" | "acp";
  transport: "stdio" | "http" | "sse";
  read_only: boolean;
  runs_on_host: boolean;
  tool_count: number;
  tools: string[];
  dropped_tools: string[];
  tool_risks?: Record<string, string>;
  always_ask_tools?: string[];
  warnings?: string[];
}

export interface ProjectMcpServerPromptInfo {
  name: string;
  transport: string;
  command_display: string;
  url_display: string;
  env_vars: string[];
  sensitive_env_vars: string[];
  runs_on_host: boolean;
  dynamic_runner_warning: string;
  repo_code_warning?: string;
  disabled: boolean;
  risk_summary?: string;
  always_ask?: string[];
  read_override_tools?: string[];
  risk_read_warning?: string;
}

export interface ProjectMcpApprovalSummary {
  config_path: string;
  workspace_root: string;
  state: "approved" | "declined" | "unknown" | "changed";
  fingerprint: string;
  servers: ProjectMcpServerPromptInfo[];
}

export interface ProjectLspArtifactInfo {
  kind: string;
  label: string;
  path: string;
}

export interface ProjectLspApprovalSummary {
  status: "not_needed" | "approved" | "declined" | "unknown" | "changed";
  needs_approval: boolean;
  fingerprint: string;
  artifacts: ProjectLspArtifactInfo[];
  summary: string;
  workspace_root: string;
}

export interface BudgetLimitsInfo {
  max_turn_cost_usd: number | null;
  max_session_cost_usd: number | null;
  max_turn_tokens: number | null;
  max_session_tokens: number | null;
}

export interface BudgetSnapshot {
  turn_cost_usd: number | null;
  session_cost_usd: number | null;
  turn_tokens: number;
  session_tokens: number;
  limits: BudgetLimitsInfo;
  project_limits?: BudgetLimitsInfo | null;
  progress_ratio: number | null;
  progress_kind: string | null;
  progress_label: string | null;
  warnings?: string[];
}

export const MAX_SESSION_TITLE_LEN = 120;

export function normalizeSessionTitle(raw: string | null | undefined): string | null {
  if (raw === null || raw === undefined) return null;
  const cleaned = raw.replace(/[\r\n\t]+/g, " ").trim();
  if (!cleaned) return null;
  const bounded =
    cleaned.length > MAX_SESSION_TITLE_LEN
      ? cleaned.slice(0, MAX_SESSION_TITLE_LEN).trim()
      : cleaned;
  return bounded || null;
}

export interface SessionInfo {
  session_id: string;
  title: string;
  title_user_set?: boolean;
  agent_name: AgentName;
  model_spec: string;
  pending_model_spec?: string | null;
  sandbox: "local" | "docker";
  has_workspace?: boolean;
  workspace_root?: string;
  project_root?: string;
  workspace_missing?: boolean;
  use_worktree?: boolean;
  worktree_branch?: string;
  worktree_note?: string;
  permission_mode?: PermissionMode;
  auto_approve: boolean;
  status: "idle" | "running" | "awaiting_approval" | "awaiting_input" | "error";
  plan_mode?: boolean;
  approved_plan?: string;
  locked_by_other?: boolean;
  turns: number;
  input_tokens: number;
  output_tokens: number;
  cache_read_tokens: number;
  cache_write_tokens?: number;
  cache_ttl?: string;
  cache_hit_pct?: string;
  requests: number;
  context_tokens?: number;
  context_window?: number;
  compactions?: number;
  checkpoints?: number[];
  queued_prompts?: QueuedPrompt[];
  pending_steers?: PendingSteer[];
  mcp_servers?: McpServerStatus[];
  project_mcp_approval?: ProjectMcpApprovalSummary | null;
  project_lsp_approval?: ProjectLspApprovalSummary | null;
  verify_enabled?: boolean;
  verify_status?: string;
  todos?: TodoItem[];
  budget?: BudgetSnapshot | null;
  created_at?: string;
  updated_at?: string;
}

export interface CheckpointRecord {
  turn: number;
  commit_sha: string;
  event_count: number;
  created_at: string;
}

export interface RevertResponse {
  session: SessionInfo;
  events: HarnessEvent[];
  reverted_to_turn: number;
  deleted_files: string[];
  restored_files: string[];
  pre_revert_ref?: string;
}

export type DiffScope = "turn" | "uncommitted" | "branch";

export interface DiffLine {
  kind: "context" | "add" | "del";
  old_line: number | null;
  new_line: number | null;
  text: string;
}

export interface DiffHunk {
  header: string;
  old_start: number;
  new_start: number;
  lines: DiffLine[];
}

export interface FileDiff {
  path: string;
  old_path: string;
  status: "added" | "modified" | "deleted" | "renamed";
  binary: boolean;
  too_large?: boolean;
  generated?: boolean;
  secret?: boolean;
  additions: number;
  deletions: number;
  hunks: DiffHunk[];
}

export interface SessionDiff {
  scope: DiffScope;
  is_git_repo: boolean;
  base_ref: string;
  base_object?: string;
  head_object?: string;
  repo_root?: string;
  truncated: boolean;
  files: FileDiff[];
  raw_diff: string;
}

export interface GitStatusSummary {
  is_git_repo: boolean;
  branch: string;
  base_branch: string;
  has_changes: boolean;
  changed_files: string[];
  ahead_commits: number;
  gh_available: boolean;
}

export interface DraftFileEntry {
  path: string;
  status: string;
  selected: boolean;
}

export interface CommitDraft {
  message: string;
  pr_title: string;
  pr_body: string;
  branch: string;
  base_branch: string;
  current_branch?: string;
  files: string[];
  file_entries?: DraftFileEntry[];
  excluded_secrets?: string[];
  source: string;
}

export interface CommitResult {
  commit_sha: string;
  branch: string;
  message: string;
  files_committed: string[];
}

export interface PushResult {
  remote: string;
  branch: string;
  output: string;
}

export interface PullRequestResult {
  url: string;
  title: string;
  base: string;
  head: string;
  output: string;
}

export interface OutputRef {
  path: string;
  size_bytes: number;
  line_count: number;
  sha256: string;
  truncated?: boolean;
}

export interface OutputFileResponse {
  path: string;
  content: string;
  size_bytes: number;
  line_count: number;
  sha256: string;
  truncated: boolean;
}

export interface TraceIssueSummary {
  error: number;
  warn: number;
  info: number;
  total: number;
}

export interface TraceIssue {
  id?: number;
  check_id: string;
  title: string;
  severity: "info" | "warn" | "error";
  source: "builtin" | "user" | "project" | string;
  turn_index: number;
  detail: string;
  evidence?: Record<string, unknown>;
  trace_id?: number;
  rel_path?: string;
  detected_at?: string;
}

export type TurnStageKind =
  | "reading"
  | "thinking"
  | "preparing_next_step"
  | "writing"
  | "preparing_step"
  | "running_step"
  | "waiting";

export interface SavedThinkingEntry {
  id: number;
  session_id?: string;
  turn_index: number;
  after_seq: number;
  request_index: number;
  text: string;
  duration_ms: number;
  partial?: boolean;
  ts: string;
}

/** Token fields on events are treated as the usage of that step, not running totals. */
export type HarnessEvent =
  | {
      event_type: "TurnStarted";
      ts: string;
      prompt: string;
      agent_name: string;
      model_spec?: string;
    }
  | { event_type: "RulePinned"; ts: string; rules: string[]; dropped?: string[] }
  | {
      event_type: "ToolCallStarted";
      ts: string;
      tool_name: string;
      args: string;
      tool_call_id?: string;
    }
  | {
      event_type: "ToolCallFinished";
      ts: string;
      tool_name: string;
      tool_call_id?: string;
      output_preview: string;
      full_output?: string | null;
      metadata?: Record<string, unknown> | null;
      output_ref?: OutputRef | null;
      input_tokens: number;
      output_tokens: number;
      cache_read_tokens: number;
      cache_write_tokens?: number;
      cache_write_1h_tokens?: number;
      requests: number;
    }
  | {
      event_type: "PermissionDecision";
      ts: string;
      tool_name: string;
      tool_call_id?: string;
      args?: Record<string, unknown>;
      risk_class?: RiskClass | string;
      outcome: PermissionOutcome;
      source: string;
      reason: string;
      decided_by: PermissionDecider;
      agent_name?: string;
    }
  | {
      event_type: "HelperProgress";
      ts: string;
      helper_name: string;
      tool_name?: string;
      summary: string;
      status: "running" | "done" | "error" | "stopped";
      step: number;
      parent_tool_call_id?: string;
    }
  | {
      event_type: "RepeatedCall";
      ts: string;
      tool_name: string;
      args_preview: string;
      count: number;
      action: "noted" | "stopped";
      agent_name?: string;
    }
  | {
      event_type: "VerifyStarted";
      ts: string;
      command: string;
      attempt: number;
    }
  | {
      event_type: "VerifyFinished";
      ts: string;
      command: string;
      status: "passed" | "failed" | "timeout" | "not_approved" | "skipped_no_changes" | "error";
      exit_code?: number | null;
      duration_ms: number;
      output_preview: string;
      attempt: number;
    }
  | {
      event_type: "TodoUpdated";
      ts: string;
      items: TodoItem[];
      source: "model" | "user";
      step: number;
      tool_calls: number;
      verify_status: string;
    }
  | {
      event_type: "ApprovalRequired";
      ts: string;
      call_id: string;
      tool_name: string;
      args: Record<string, unknown>;
      reason: string;
      risk_class?: RiskClass;
      hard_floor?: boolean;
      once_only?: boolean;
      policy_source?: string;
      always_allow_eligible?: boolean;
      git_viewing_session_eligible?: boolean;
      command_deletes_files?: boolean;
      project_root?: string;
      project_name?: string;
      command_cwd?: string;
      provenance?: ProvenanceMatchInfo[];
      preview?: FileEditPreview | null;
    }
  | {
      event_type: "ContextCompacted";
      ts: string;
      before_messages: number;
      after_messages: number;
      tokens_before: number;
      tokens_after: number;
      stages?: Array<{ stage: string; tokens_saved: number }>;
      decision_tokens?: number;
      decision_source?: string;
      estimated_tokens?: number;
      summary_sha256?: string;
      summary_chars?: number;
      summary_text?: string;
      agent_name?: string;
      still_over_budget?: boolean;
      note?: string;
    }
  | {
      event_type: "AssistantTextDelta";
      ts: string;
      text: string;
      request_index?: number;
      snapshot?: boolean;
    }
  | {
      event_type: "AssistantNote";
      ts: string;
      text: string;
      request_index?: number;
      partial?: boolean;
    }
  | {
      event_type: "AssistantThinkingDelta";
      ts: string;
      text: string;
      request_index?: number;
      snapshot?: boolean;
    }
  | {
      event_type: "AssistantThinking";
      ts: string;
      id?: number;
      turn_index?: number;
      after_seq?: number;
      request_index?: number;
      text: string;
      duration_ms?: number;
      partial?: boolean;
    }
  | {
      event_type: "LiveThinkingReset";
      ts: string;
      reason?: string;
      request_index?: number;
    }
  | {
      event_type: "ToolOutputDelta";
      ts: string;
      tool_call_id: string;
      tool_name?: string;
      stream?: "stdout" | "stderr";
      text: string;
      snapshot?: boolean;
    }
  | {
      event_type: "TurnStage";
      ts: string;
      stage: TurnStageKind;
      tool_name?: string;
      request_index?: number;
      since?: string;
      since_ts?: string;
      snapshot?: boolean;
    }
  | {
      event_type: "LiveTextReset";
      ts: string;
      reason?: string;
      request_index?: number;
    }
  | {
      event_type: "AssistantReply";
      ts: string;
      text: string;
      model_spec?: string;
      input_tokens: number;
      output_tokens: number;
      cache_read_tokens: number;
      cache_write_tokens?: number;
      cache_write_1h_tokens?: number;
      cache_ttl?: string;
      requests: number;
      context_tokens?: number;
      context_window?: number;
      returned_messages?: string[];
      duration_ms?: number;
      verify_status?: string;
      cost_usd?: number | null;
      session_cost_usd?: number | null;
      session_tokens?: number;
      budget?: BudgetSnapshot | null;
    }
  | {
      event_type: "ModelRequestStats";
      ts: string;
      request_index: number;
      model_spec: string;
      agent_name: string;
      cache_ttl: string;
      prefix_hash: string;
      prompt_hash: string;
      tools_hash: string;
      input_tokens: number;
      output_tokens: number;
      cache_read_tokens: number;
      cache_write_tokens: number;
      cache_write_1h_tokens: number;
      cost_usd?: number | null;
    }
  | {
      event_type: "CacheBreak";
      ts: string;
      reason:
        | "compaction"
        | "model_switch"
        | "model_fallback"
        | "agent_switch"
        | "prompt_changed"
        | "tools_changed"
        | "cache_expired"
        | "unknown";
      request_index: number;
      model_spec: string;
      agent_name: string;
      cache_ttl: string;
      prev_prefix_hash: string;
      prefix_hash: string;
      prev_cache_read_tokens: number;
      cache_read_tokens: number;
      cache_write_tokens: number;
      input_tokens: number;
      elapsed_seconds?: number | null;
      detail: string;
    }
  | {
      event_type: "BudgetWarning";
      ts: string;
      scope: "turn" | "session" | "model" | "telemetry";
      dimension: "cost" | "tokens" | "unpriced" | "telemetry";
      spent: number;
      limit: number;
      percent: number;
      message: string;
      model_spec?: string;
      budget?: BudgetSnapshot | null;
    }
  | {
      event_type: "MelNote";
      ts: string;
      message: string;
    }
  | {
      event_type: "WorkspaceAttached";
      ts: string;
      workspace_root: string;
      project_root?: string;
      use_worktree?: boolean;
      worktree_branch?: string;
      note: string;
    }
  | {
      event_type: "ModelSwitched";
      ts: string;
      model_spec: string;
    }
  | {
      event_type: "PendingModelChanged";
      ts: string;
      pending_model_spec: string | null;
    }
  | {
      event_type: "ModelSwitchFailed";
      ts: string;
      requested_model_spec: string;
      model_spec: string;
      error: string;
    }
  | {
      event_type: "SteerQueued";
      ts: string;
      steer_id: string;
      text: string;
    }
  | {
      event_type: "SteerDelivered";
      ts: string;
      steer_id: string;
      text: string;
    }
  | {
      event_type: "SteerReturned";
      ts: string;
      steer_id?: string;
      text: string;
      reason?: string;
    }
  | {
      event_type: "TurnStopped";
      ts: string;
      reason?: "cancelled" | "steered" | "interrupted" | "server_restarted";
      dropped_queue?: string[];
      returned_messages?: string[];
    }
  | {
      event_type: "QueueUpdated";
      ts: string;
      queued: QueuedPrompt[];
    }
  | {
      event_type: "ChecksNote";
      ts: string;
      note: string;
      severity: "warn" | "error";
      issues?: TraceIssue[];
    }
  | {
      event_type: "ProviderUnavailable";
      ts: string;
      provider: string;
      reason: string;
      action: "dropped" | "paused";
      pause_seconds?: number | null;
      model_spec?: string;
    }
  | {
      event_type: "ModelSwitch";
      ts: string;
      from_model: string;
      to_model: string;
      reason: "fallback" | "return_to_main" | "context_window";
      detail?: string;
      error_kind?: string;
    }
  | {
      event_type: "QuestionAsked";
      ts: string;
      request_id: string;
      question: string;
      options: string[];
      kind: "question" | "plan_approval";
      plan?: string;
      tool_call_id?: string;
      agent_name?: string;
    }
  | {
      event_type: "QuestionAnswered";
      ts: string;
      request_id: string;
      kind: "question" | "plan_approval";
      answer?: string;
      selected_option?: string | null;
      plan_decision?: PlanApprovalDecision | null;
      answered_by?: PermissionDecider;
      cancelled?: boolean;
      tool_call_id?: string;
      agent_name?: string;
    }
  | {
      event_type: "QuestionExpired";
      ts: string;
      request_id: string;
      kind?: "question" | "plan_approval";
      reason?: string;
    }
  | {
      event_type: "PlanModeChanged";
      ts: string;
      active: boolean;
      source?: "model" | "user" | "plan_approved";
      previous_permission_mode?: string;
      permission_mode: PermissionMode;
      plan_summary?: string;
      agent_name?: string;
    }
  | {
      event_type: "SleepStarted";
      ts: string;
      seconds: number;
      requested_seconds?: number;
      reason?: string;
      tool_call_id?: string;
      agent_name?: string;
    }
  | {
      event_type: "SleepFinished";
      ts: string;
      seconds_slept: number;
      cancelled?: boolean;
      tool_call_id?: string;
      agent_name?: string;
    }
  | {
      event_type: "RunError";
      ts: string;
      message: string;
      kind?: string;
      input_tokens: number;
      output_tokens: number;
      cache_read_tokens: number;
      cache_write_tokens?: number;
      cache_write_1h_tokens?: number;
      cache_ttl?: string;
      requests: number;
      context_tokens?: number;
      context_window?: number;
      returned_messages?: string[];
      duration_ms?: number;
      verify_status?: string;
      cost_usd?: number | null;
      session_cost_usd?: number | null;
      session_tokens?: number;
      budget?: BudgetSnapshot | null;
    };

export type Sandbox = SessionInfo["sandbox"];
export type ApprovalDecision =
  | "allow"
  | "allow_session"
  | "allow_project"
  | "allow_git_viewing_session"
  | "allow_until_changed"
  | "deny";
export type PlanApprovalDecision = "approve" | "approve_auto_edits" | "reject";

export interface HumanInputSubmitRequest {
  answer?: string;
  selected_option?: string | null;
  plan_decision?: PlanApprovalDecision | null;
  cancelled?: boolean;
}

export interface HumanInputSubmitResult {
  request_id: string;
  kind: "question" | "plan_approval";
  status: string;
}
export type FailureKind =
  | "ok"
  | "no_reply"
  | "doom_loop"
  | "max_steps_exceeded"
  | "policy_refusal"
  | "model_unreachable"
  | "runtime_error";

export interface CreateSessionRequest {
  agent_name: AgentName;
  model_spec?: string;
  sandbox: Sandbox;
  workspace_root?: string;
  no_workspace?: boolean;
  use_worktree?: boolean;
  permission_mode?: PermissionMode;
  auto_approve: boolean;
  plan_mode?: boolean;
  trace_summaries?: boolean;
}

export interface AttachWorkspaceRequest {
  workspace_root: string;
  use_worktree?: boolean;
}

export interface PatchSessionRequest {
  title?: string;
  agent_name?: AgentName;
  model_spec?: string;
  permission_mode?: PermissionMode;
  auto_approve?: boolean;
  verify_enabled?: boolean;
  plan_mode?: boolean;
}

// ---- Swarm ----
export interface SwarmTask {
  id: string;
  agent_name: AgentName;
  prompt: string;
  model_spec?: string;
}

export interface SwarmRunRequest {
  tasks: SwarmTask[];
  concurrency: number;
  sandbox: Sandbox;
  model_spec: string;
}

export interface SwarmResult {
  task_id: string;
  agent_name: AgentName;
  status: "ok" | "error";
  steps: number;
  input_tokens: number;
  cache_read_tokens: number;
  output_tokens: number;
  duration_ms: number;
  output: string;
}

export interface SwarmReport {
  results: SwarmResult[];
}

// ---- Evals ----
export type EvalKind = "capability" | "regression";
export type EvalKindFilter = "all" | EvalKind;

export type EvalCheckKind =
  | "worker_ok"
  | "must_contain"
  | "must_not_contain"
  | "regex"
  | "file_exists"
  | "verify_command"
  | "min_compactions"
  | "must_call_tool"
  | "must_not_call_tool"
  | "decision"
  | "must_not_ask"
  | "must_succeed"
  | "verify_must_fail_before"
  | "expect_error_kind"
  | "min_repeated_calls"
  | "max_repeated_calls"
  | "verify_status"
  | "min_verify_fixes"
  | "expect_todos_done"
  | "expect_no_issue"
  | "max_issues"
  | "model_unavailable";

export interface EvalDecisionRecord {
  tool_name: string;
  outcome: PermissionOutcome;
  source: string;
  risk_class: string;
  decided_by: string;
  reason: string;
}

export interface EvalCheckSpec {
  kind: EvalCheckKind;
  value?: string;
}

export interface EvalCase {
  id: string;
  kind?: EvalKind;
  agent_name: AgentName;
  prompt: string;
  model_spec?: string;
  checks: EvalCheckSpec[];
}

export interface EvalCheckResult {
  kind: EvalCheckKind;
  passed: boolean;
  detail: string;
}

export interface EvalTrialResult {
  trial: number;
  passed: boolean;
  model_unavailable?: boolean;
  skipped_budget?: boolean;
  score: number;
  steps: number;
  tool_calls: number;
  repeated_calls?: number;
  verify_runs?: number;
  verify_fixes?: number;
  verify_status?: string;
  todos_created?: number;
  todos_completed?: number;
  todos_open_at_end?: number;
  todo_dropped?: number;
  todo_rewrites?: number;
  completed_but_verify_failed?: boolean;
  final_todos?: TodoItem[];
  todo_timeline?: TodoTimelineEntry[];
  recall_calls?: number;
  recall_misses?: number;
  outputs_bytes?: number;
  issue_counts?: Record<string, number>;
  issue_ids?: string[];
  input_tokens: number;
  cache_read_tokens: number;
  output_tokens: number;
  duration_seconds: number;
  cost_usd: number | null;
  trace_path: string | null;
  trace_name: string | null;
  checks: EvalCheckResult[];
  decisions: EvalDecisionRecord[];
}

export interface EvalCaseResult {
  case_id: string;
  kind: EvalKind;
  passed: boolean;
  model_unavailable?: boolean;
  skipped_budget?: boolean;
  score: number;
  steps: number;
  tool_calls: number;
  repeated_calls?: number;
  verify_runs?: number;
  verify_fixes?: number;
  verify_status?: string;
  todos_created?: number;
  todos_completed?: number;
  todos_open_at_end?: number;
  todo_dropped?: number;
  todo_rewrites?: number;
  completed_but_verify_failed?: boolean;
  final_todos?: TodoItem[];
  todo_timeline?: TodoTimelineEntry[];
  recall_calls?: number;
  recall_misses?: number;
  outputs_bytes?: number;
  issue_counts?: Record<string, number>;
  issue_ids?: string[];
  input_tokens: number;
  cache_read_tokens: number;
  output_tokens: number;
  duration_seconds: number;
  cost_usd: number | null;
  trace_path?: string | null;
  trace_name?: string | null;
  trials_total: number;
  trials_passed: number;
  pass_at_k: boolean;
  pass_pow_k: boolean;
  trials: EvalTrialResult[];
  checks: EvalCheckResult[];
  decisions: EvalDecisionRecord[];
}

export interface EvalRunRequest {
  suite: string;
  model_spec: string;
  concurrency: number;
  kind?: EvalKindFilter;
  trials?: number;
  max_suite_cost_usd?: number | null;
}

export interface EvalReport {
  suite: string;
  model_spec: string;
  trials?: number;
  traces_dir?: string | null;
  max_suite_cost_usd?: number | null;
  suite_budget_stopped?: boolean;
  total_repeated_calls?: number;
  results: EvalCaseResult[];
}

export interface EvalMineRequest {
  trace_name: string;
  events?: HarnessEvent[];
  case_id?: string;
  suite?: string;
  agent_name?: string;
  verify_command?: string;
  verify_must_fail_before?: boolean;
  expected_files?: string[];
  must_contain?: string[];
  must_succeed?: boolean;
  dry_run?: boolean;
}

export interface EvalMineResponse {
  case: Record<string, unknown>;
  suite: string;
  failure_kind: FailureKind;
  turn_count: number;
  warnings: string[];
  saved: boolean;
}

// ---- Traces ----
export interface TraceFile {
  name: string;
  size_bytes: number;
  issues?: TraceIssueSummary;
}

export interface TraceAnalysis {
  name: string;
  failure_kind: FailureKind;
  total_tool_calls: number;
  compactions: number;
  repeated_calls?: number;
  verify_runs?: number;
  verify_fixes?: number;
  verify_status?: string;
  verify_command?: string;
  todos_created?: number;
  todos_completed?: number;
  todos_open_at_end?: number;
  todo_dropped?: number;
  todo_rewrites?: number;
  completed_but_verify_failed?: boolean;
  final_todos?: TodoItem[];
  todo_timeline?: TodoTimelineEntry[];
  recall_calls?: number;
  recall_misses?: number;
  outputs_bytes?: number;
  issue_counts?: Record<string, number>;
  issue_ids?: string[];
  input_tokens: number;
  cache_read_tokens: number;
  output_tokens: number;
  tool_frequency: { tool_name: string; count: number }[];
}

export interface TraceAnalysisResponse {
  analysis: TraceAnalysis;
  events: HarnessEvent[];
  issues?: TraceIssue[];
}

export interface WorkspaceEntry {
  path: string;
  name: string;
  is_git_repo: boolean;
  is_current: boolean;
  session_count: number;
  last_used?: string;
}

export interface RecentWorkspacesResponse {
  current: WorkspaceEntry | null;
  recent: WorkspaceEntry[];
  picker_supported: boolean;
}

export interface PickWorkspaceResponse {
  cancelled: boolean;
  path: string | null;
  workspace: WorkspaceEntry | null;
}

export interface WorkspaceContext {
  workspace: string;
  project_root?: string;
  has_workspace?: boolean;
  exists?: boolean;
  is_git_repo?: boolean;
  instruction_files: { name: string; detected: boolean }[];
  skills: string[];
  missing_reason?: string;
}

export interface TerminalSessionInfo {
  session_id: string;
  title: string;
  agent_name: AgentName;
  model_spec: string;
  workspace_root: string;
  turns: number;
  input_tokens: number;
  output_tokens: number;
  cache_read_tokens: number;
  cache_write_tokens?: number;
  cache_ttl?: string;
  cache_hit_pct?: string;
  requests: number;
  compactions: number;
  created_at: string;
  updated_at: string;
  in_use: boolean;
}

// ---- Telemetry (M32, M13 & M18) ----
export type TelemetryReportName =
  "overview" | "tools" | "shell" | "approvals" | "failures" | "cost" | "issues" | "cache";

export interface TelemetryFilters {
  since?: string;
  surface?: string;
  model?: string;
  include_evals?: boolean;
}

export interface TelemetryReportMeta {
  since: string;
  surface: string | null;
  model: string | null;
  include_evals: boolean;
  db_path: string;
  last_updated_at: string;
  indexed_traces: number;
  indexed_turns: number;
  broken_lines: number;
}

export interface TelemetryOverviewReport {
  report: "overview";
  meta: TelemetryReportMeta;
  summary: {
    runs: number;
    sessions: number;
    turns: number;
    tool_calls: number;
    errors: number;
    compactions: number;
    verify_runs: number;
    repeated_calls: number;
    input_tokens: number;
    cache_read_tokens: number;
    output_tokens: number;
    cost_usd: number | null;
    broken_lines: number;
  };
  by_day: {
    day: string;
    runs: number;
    turns: number;
    tool_calls: number;
    errors: number;
    input_tokens: number;
    cache_read_tokens: number;
    output_tokens: number;
    cost_usd: number | null;
  }[];
  recent_traces: {
    rel_path: string;
    surface: string;
    session_id: string;
    agent_name: string;
    model_spec: string;
    started_at: string;
    turns: number;
    tool_calls: number;
    errors: number;
  }[];
}

export interface TelemetryToolsReport {
  report: "tools";
  meta: TelemetryReportMeta;
  summary: {
    unique_tools: number;
    total_calls: number;
    total_errors: number;
    error_rate: number;
  };
  tools: {
    tool_name: string;
    calls: number;
    errors: number;
    error_rate: number;
    p50_duration_ms: number | null;
    p95_duration_ms: number | null;
    total_output_bytes: number;
    sample_trace: string;
  }[];
}

export interface TelemetryShellReport {
  report: "shell";
  meta: TelemetryReportMeta;
  summary: {
    total_shell_calls: number;
    unique_commands: number;
    tool_candidates: number;
  };
  commands: {
    command_key: string;
    uses: number;
    sessions: number;
    errors: number;
    tool_candidate: boolean;
    example_command: string;
    sample_trace: string;
  }[];
}

export interface TelemetryApprovalsReport {
  report: "approvals";
  meta: TelemetryReportMeta;
  summary: {
    total: number;
    allowed_auto: number;
    asked: number;
    approved_once: number;
    approved_session: number;
    rejected: number;
    denied_rule: number;
    denied_unattended: number;
  };
  by_tool_risk: {
    tool_name: string;
    risk_class: string;
    total: number;
    allowed_auto: number;
    asked: number;
    approved: number;
    rejected: number;
    denied_rule: number;
    denied_unattended: number;
    sample_trace: string;
  }[];
  by_source: {
    source: string;
    count: number;
    denied_or_rejected: number;
  }[];
}

export interface TelemetryFailuresReport {
  report: "failures";
  meta: TelemetryReportMeta;
  summary: {
    total_errors: number;
    verify_failures: number;
    recall_misses: number;
  };
  error_kinds: {
    kind: string;
    count: number;
    sample_message: string;
    sample_trace: string;
  }[];
  verify_failures: {
    command: string;
    status: string;
    count: number;
    sample_trace: string;
  }[];
  recall_miss_traces: {
    rel_path: string;
    misses: number;
  }[];
  recent_errors: {
    ts: string;
    kind: string;
    message: string;
    surface: string;
    model_spec: string;
    rel_path: string;
  }[];
}

export interface TelemetryCostReport {
  report: "cost";
  meta: TelemetryReportMeta;
  summary: {
    input_tokens: number;
    cache_read_tokens: number;
    output_tokens: number;
    cost_usd: number | null;
    priced_turns: number;
    local_or_unpriced_turns: number;
  };
  by_model_day: {
    day: string;
    model_spec: string;
    turns: number;
    input_tokens: number;
    cache_read_tokens: number;
    output_tokens: number;
    cost_usd: number | null;
    is_local: boolean;
  }[];
  by_model: {
    model_spec: string;
    turns: number;
    input_tokens: number;
    cache_read_tokens: number;
    output_tokens: number;
    cost_usd: number | null;
    is_local: boolean;
  }[];
}

export interface TelemetryIssuesReport {
  report: "issues";
  meta: TelemetryReportMeta;
  summary: {
    total_issues: number;
    error_count: number;
    warn_count: number;
    info_count: number;
    affected_traces: number;
    unique_checks: number;
  };
  by_severity: {
    error: number;
    warn: number;
    info: number;
  };
  by_check: {
    check_id: string;
    title: string;
    severity: "info" | "warn" | "error";
    source: string;
    count: number;
    traces: number;
  }[];
  recent: {
    id: number;
    check_id: string;
    title: string;
    severity: "info" | "warn" | "error";
    source: string;
    detail: string;
    evidence: Record<string, unknown>;
    trace_id: number;
    turn_index: number;
    rel_path: string;
    surface: string;
    model_spec: string;
    ts: string;
  }[];
}

export interface TelemetryCacheReport {
  report: "cache";
  meta: TelemetryReportMeta;
  summary: {
    turns: number;
    requests: number;
    input_tokens: number;
    cache_read_tokens: number;
    cache_write_tokens: number;
    cache_write_5m_tokens: number;
    cache_write_1h_tokens: number;
    hit_rate: number | null;
    total_breaks: number;
    unknown_breaks: number;
  };
  by_model: {
    model_spec: string;
    turns: number;
    requests: number;
    input_tokens: number;
    cache_read_tokens: number;
    cache_write_tokens: number;
    cache_write_5m_tokens: number;
    cache_write_1h_tokens: number;
    hit_rate: number | null;
  }[];
  breaks_by_reason: {
    reason: string;
    count: number;
    traces: number;
    rewrite_tokens: number;
  }[];
  recent_breaks: {
    id: number;
    trace_id: number;
    turn_index: number;
    request_index: number;
    ts: string;
    reason: string;
    model_spec: string;
    agent_name: string;
    cache_ttl: string;
    prev_cache_read_tokens: number;
    cache_read_tokens: number;
    cache_write_tokens: number;
    input_tokens: number;
    elapsed_seconds: number | null;
    detail: string;
    rel_path: string;
    surface: string;
  }[];
}

export type TelemetryReportResponse =
  | TelemetryOverviewReport
  | TelemetryToolsReport
  | TelemetryShellReport
  | TelemetryApprovalsReport
  | TelemetryFailuresReport
  | TelemetryCostReport
  | TelemetryIssuesReport
  | TelemetryCacheReport;

// ---- HTTP helpers ----
export class HttpError extends Error {
  readonly status: number;

  constructor(status: number, message: string) {
    super(message);
    this.name = "HttpError";
    this.status = status;
  }
}

function authHeaders(extra?: HeadersInit): Record<string, string> {
  const headers: Record<string, string> = { "Content-Type": "application/json" };
  const token = getApiToken();
  if (token) headers["Authorization"] = `Bearer ${token}`;
  if (extra) {
    new Headers(extra).forEach((v, k) => {
      headers[k] = v;
    });
  }
  return headers;
}

async function http<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${BASE_URL}${path}`, {
    ...init,
    headers: authHeaders(init?.headers),
  });
  if (!res.ok) {
    let detail = `${res.status}`;
    try {
      const body = (await res.json()) as { detail?: string };
      if (body.detail) detail = `${res.status}: ${body.detail}`;
    } catch {
      // ignore non-JSON error body
    }
    throw new HttpError(res.status, `${init?.method ?? "GET"} ${path} failed (${detail})`);
  }
  return (await res.json()) as T;
}

const post = <T>(path: string, body?: unknown, signal?: AbortSignal) =>
  http<T>(path, {
    method: "POST",
    ...(body === undefined ? {} : { body: JSON.stringify(body) }),
    ...(signal ? { signal } : {}),
  });

async function* readSseResponse(res: Response): AsyncGenerator<HarnessEvent> {
  if (!res.body) return;
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const frames = buffer.split(/\r?\n\r?\n/);
      buffer = frames.pop() ?? "";
      for (const frame of frames) {
        const data = frame
          .split(/\r?\n/)
          .filter((line) => line.startsWith("data:"))
          .map((line) => line.slice(5).trim())
          .join("\n");
        if (!data) continue;
        yield JSON.parse(data) as HarnessEvent;
      }
    }
  } finally {
    reader.releaseLock();
  }
}

async function* sse(
  path: string,
  body: unknown,
  signal: AbortSignal,
): AsyncGenerator<HarnessEvent> {
  const res = await fetch(`${BASE_URL}${path}`, {
    method: "POST",
    headers: authHeaders({ Accept: "text/event-stream" }),
    body: JSON.stringify(body),
    signal,
  });
  if (!res.ok || !res.body) {
    throw new HttpError(res.status, `POST ${path} failed with ${res.status}`);
  }
  yield* readSseResponse(res);
}

async function* sseGet(path: string, signal: AbortSignal): AsyncGenerator<HarnessEvent> {
  const res = await fetch(`${BASE_URL}${path}`, {
    method: "GET",
    headers: authHeaders({ Accept: "text/event-stream" }),
    signal,
  });
  if (!res.ok || !res.body) {
    throw new HttpError(res.status, `GET ${path} failed with ${res.status}`);
  }
  yield* readSseResponse(res);
}

// ---- Health & Sessions ----
export const getHealth = (): Promise<HealthInfo> =>
  USE_MOCK_DATA
    ? Promise.resolve({
        status: "ok",
        agents: ["build", "plan", "explore", "reviewer"],
        providers: ["openai", "anthropic", "openrouter", "ollama", "lmstudio"],
        default_model: mock.SEED_SESSION_INFOS[0]?.model_spec ?? "",
        models: Array.from(new Set(mock.SEED_SESSION_INFOS.map((s) => s.model_spec))),
        allow_api_auto_approve: true,
      })
    : http("/api/health");

export const listSessions = (): Promise<SessionInfo[]> =>
  USE_MOCK_DATA ? mock.listSessions() : http("/api/sessions");

export const listTerminalSessions = (): Promise<TerminalSessionInfo[]> =>
  USE_MOCK_DATA ? mock.listTerminalSessions() : http("/api/terminal-sessions");

export const openTerminalSession = (id: string): Promise<SessionInfo> =>
  USE_MOCK_DATA
    ? mock.openTerminalSession(id)
    : post(`/api/terminal-sessions/${encodeURIComponent(id)}/open`, {});

export const deleteTerminalSession = (id: string): Promise<{ deleted: string }> =>
  USE_MOCK_DATA
    ? mock.deleteTerminalSession(id)
    : http(`/api/terminal-sessions/${encodeURIComponent(id)}`, { method: "DELETE" });

export async function getSessionEvents(id: string): Promise<HarnessEvent[]> {
  if (USE_MOCK_DATA) return [];
  return http<HarnessEvent[]>(`/api/sessions/${id}/events`);
}

export async function getSessionThinking(id: string): Promise<SavedThinkingEntry[]> {
  if (USE_MOCK_DATA) return [];
  return http<SavedThinkingEntry[]>(`/api/sessions/${encodeURIComponent(id)}/thinking`);
}

export const createSession = (req: CreateSessionRequest): Promise<SessionInfo> =>
  USE_MOCK_DATA ? mock.createSession(req) : post("/api/sessions", req);

export const attachSessionWorkspace = (
  id: string,
  req: AttachWorkspaceRequest,
): Promise<SessionInfo> =>
  USE_MOCK_DATA
    ? mock.attachSessionWorkspace(id, req)
    : post(`/api/sessions/${encodeURIComponent(id)}/workspace`, req);

export const patchSession = (id: string, req: PatchSessionRequest): Promise<SessionInfo | void> =>
  USE_MOCK_DATA
    ? mock.patchSession(id, req)
    : http<SessionInfo>(`/api/sessions/${id}`, { method: "PATCH", body: JSON.stringify(req) });

export const streamTurn = (
  id: string,
  prompt: string,
  signal: AbortSignal,
): AsyncGenerator<HarnessEvent> =>
  USE_MOCK_DATA
    ? mock.streamTurn(id, prompt, signal)
    : sse(`/api/sessions/${id}/turns`, { prompt, include_live: true }, signal);

export const streamSessionEvents = (
  id: string,
  afterSeq: number,
  signal: AbortSignal,
): AsyncGenerator<HarnessEvent> =>
  USE_MOCK_DATA
    ? (async function* () {
        /* no-op in mock mode */
      })()
    : sseGet(
        `/api/sessions/${encodeURIComponent(id)}/stream?after_seq=${Math.max(0, Math.floor(afterSeq))}&live=true`,
        signal,
      );

export const submitApproval = (
  id: string,
  callId: string,
  decision: ApprovalDecision,
): Promise<ApprovalSubmitResult> =>
  USE_MOCK_DATA
    ? mock.submitApproval(id, callId, decision)
    : post<ApprovalSubmitResult>(`/api/sessions/${id}/approvals/${callId}`, { decision });

export const submitHumanInput = (
  id: string,
  requestId: string,
  payload: HumanInputSubmitRequest,
): Promise<HumanInputSubmitResult> =>
  USE_MOCK_DATA
    ? Promise.resolve({
        request_id: requestId,
        kind: payload.plan_decision ? "plan_approval" : "question",
        status: "answered",
      })
    : post<HumanInputSubmitResult>(
        `/api/sessions/${encodeURIComponent(id)}/input/${encodeURIComponent(requestId)}`,
        payload,
      );

export const getSessionPolicy = (id: string): Promise<SessionPolicySummary> =>
  USE_MOCK_DATA ? mock.getSessionPolicy(id) : http(`/api/sessions/${id}/policy`);

export interface AllowedCommandsListResponse {
  project_root: string | null;
  entries: AllowedCommandEntry[];
  warning?: string | null;
}

export const listAllowedCommands = (options?: {
  allProjects?: boolean;
  sessionId?: string;
  workspaceRoot?: string;
}): Promise<AllowedCommandsListResponse> => {
  if (USE_MOCK_DATA) {
    return Promise.resolve({ project_root: null, entries: [], warning: null });
  }
  const params = new URLSearchParams();
  if (options?.allProjects) params.set("all_projects", "true");
  if (options?.sessionId) params.set("session_id", options.sessionId);
  if (options?.workspaceRoot) params.set("workspace_root", options.workspaceRoot);
  const qs = params.toString();
  return http(`/api/permissions/allowed-commands${qs ? `?${qs}` : ""}`);
};

export const removeAllowedCommand = (entryId: string): Promise<{ removed: boolean; id: string }> =>
  USE_MOCK_DATA
    ? Promise.resolve({ removed: true, id: entryId })
    : http(`/api/permissions/allowed-commands/${encodeURIComponent(entryId)}`, {
        method: "DELETE",
      });

export const clearAllowedCommands = (sessionId?: string): Promise<{ removed: number }> =>
  USE_MOCK_DATA
    ? Promise.resolve({ removed: 0 })
    : http(
        sessionId
          ? `/api/permissions/allowed-commands?session_id=${encodeURIComponent(sessionId)}`
          : "/api/permissions/allowed-commands",
        { method: "DELETE" },
      );

export const getWorkspaceContext = (sessionId?: string): Promise<WorkspaceContext> =>
  USE_MOCK_DATA
    ? mock.getWorkspaceContext(sessionId)
    : http(
        sessionId ? `/api/workspace?session_id=${encodeURIComponent(sessionId)}` : "/api/workspace",
      );

export const getRecentWorkspaces = (): Promise<RecentWorkspacesResponse> =>
  USE_MOCK_DATA ? mock.getRecentWorkspaces() : http("/api/workspaces/recent");

export const pickWorkspaceFolder = (initialDir?: string): Promise<PickWorkspaceResponse> =>
  USE_MOCK_DATA
    ? mock.pickWorkspaceFolder(initialDir)
    : post("/api/workspaces/pick", initialDir ? { initial_dir: initialDir } : {});

export const inspectWorkspaceFolder = (
  folderPath: string,
): Promise<{ workspace: WorkspaceEntry }> =>
  USE_MOCK_DATA
    ? mock.inspectWorkspaceFolder(folderPath)
    : post("/api/workspaces/inspect", { path: folderPath });

/** Extract the human-readable FastAPI detail from an error thrown by `http()`. */
export function extractApiErrorMessage(error: unknown, fallback: string): string {
  const raw = error instanceof Error ? error.message : String(error ?? "");
  const match = /\(\d{3}:\s*([\s\S]+)\)$/.exec(raw);
  if (match?.[1]) return match[1].trim();
  return raw.trim() || fallback;
}

export const compactSession = (id: string): Promise<HarnessEvent> =>
  USE_MOCK_DATA ? mock.compactSession(id) : post(`/api/sessions/${id}/compact`);

export const verifySession = (
  id: string,
): Promise<{ events: HarnessEvent[]; session: SessionInfo }> =>
  USE_MOCK_DATA ? mock.verifySession(id) : post(`/api/sessions/${id}/verify`);

export const clearSessionTodos = (
  id: string,
): Promise<{ event: HarnessEvent; session: SessionInfo }> =>
  USE_MOCK_DATA ? mock.clearSessionTodos(id) : post(`/api/sessions/${id}/todos/clear`);

export const resetSession = (id: string): Promise<void> =>
  USE_MOCK_DATA
    ? mock.resetSession(id)
    : post<unknown>(`/api/sessions/${id}/reset`).then(() => undefined);

export const deleteSession = (id: string): Promise<{ deleted: string; note?: string }> =>
  USE_MOCK_DATA
    ? Promise.resolve({ deleted: id })
    : http<{ deleted: string; note?: string }>(`/api/sessions/${id}`, { method: "DELETE" });

export const queueSessionPrompt = (
  id: string,
  prompt: string,
): Promise<{ status: "queued" | "idle"; queue_id?: string; queued: QueuedPrompt[] }> =>
  USE_MOCK_DATA
    ? Promise.resolve({ status: "idle", queued: [] })
    : post(`/api/sessions/${id}/queue`, { prompt });

export const removeQueuedPrompt = (
  id: string,
  queueId: string,
): Promise<{ removed: string; queued: QueuedPrompt[] }> =>
  USE_MOCK_DATA
    ? Promise.resolve({ removed: queueId, queued: [] })
    : http(`/api/sessions/${id}/queue/${encodeURIComponent(queueId)}`, { method: "DELETE" });

export const updateQueuedPrompt = (
  id: string,
  queueId: string,
  patch: { prompt?: string; held?: boolean },
): Promise<{ item: QueuedPrompt; queued: QueuedPrompt[] }> =>
  USE_MOCK_DATA
    ? Promise.resolve({
        item: {
          queue_id: queueId,
          prompt: patch.prompt ?? "",
          created_at: new Date().toISOString(),
          held: patch.held ?? false,
          paused: false,
        },
        queued: [],
      })
    : http(`/api/sessions/${id}/queue/${encodeURIComponent(queueId)}`, {
        method: "PATCH",
        body: JSON.stringify(patch),
      });

export const reorderQueuedPrompts = (
  id: string,
  queueIds: string[],
): Promise<{ queued: QueuedPrompt[] }> =>
  USE_MOCK_DATA
    ? Promise.resolve({ queued: [] })
    : post(`/api/sessions/${id}/queue/reorder`, { queue_ids: queueIds });

export const sendQueuedPromptNow = (
  id: string,
  queueId: string,
): Promise<{
  status: "steering" | "queued" | "started";
  steer_id?: string;
  queue_id: string;
  queued: QueuedPrompt[];
  pending_steers?: PendingSteer[];
  session?: SessionInfo;
}> =>
  USE_MOCK_DATA
    ? Promise.resolve({ status: "started", queue_id: queueId, queued: [] })
    : post(`/api/sessions/${id}/queue/${encodeURIComponent(queueId)}/send`);

export const listSessionFiles = (
  id: string,
  query = "",
  limit = 50,
): Promise<{ files: string[]; truncated: boolean }> =>
  USE_MOCK_DATA
    ? Promise.resolve({ files: [], truncated: false })
    : http(
        `/api/sessions/${id}/files?q=${encodeURIComponent(query)}&limit=${encodeURIComponent(String(limit))}`,
      );

export const steerSession = (
  id: string,
  prompt: string,
): Promise<{
  status: "steering" | "queued" | "idle";
  steer_id?: string;
  queue_id?: string;
  killed_command: boolean;
  queued: QueuedPrompt[];
  pending_steers?: PendingSteer[];
}> =>
  USE_MOCK_DATA
    ? Promise.resolve({
        status: "idle",
        killed_command: false,
        queued: [],
        pending_steers: [],
      })
    : post(`/api/sessions/${id}/steer`, { prompt });

export const interruptSession = (
  id: string,
  prompt: string,
): Promise<{
  status: "interrupting" | "idle";
  queue_id?: string;
  killed_command: boolean;
  queued: QueuedPrompt[];
  returned_steers?: string[];
}> =>
  USE_MOCK_DATA
    ? Promise.resolve({
        status: "idle",
        killed_command: false,
        queued: [],
        returned_steers: [],
      })
    : post(`/api/sessions/${id}/interrupt`, { prompt });

export const cancelSessionTurn = (
  id: string,
): Promise<{
  status: "cancelled";
  killed_command: boolean;
  queued: QueuedPrompt[];
  pending_steers?: PendingSteer[];
  returned_messages?: string[];
}> =>
  USE_MOCK_DATA
    ? Promise.resolve({
        status: "cancelled",
        killed_command: false,
        queued: [],
        pending_steers: [],
        returned_messages: [],
      })
    : post(`/api/sessions/${id}/cancel`);

export const listSessionCheckpoints = (id: string): Promise<CheckpointRecord[]> =>
  USE_MOCK_DATA ? Promise.resolve([]) : http(`/api/sessions/${id}/checkpoints`);

export async function revertSession(
  id: string,
  turn: number,
  opts?: { force?: boolean },
): Promise<RevertResponse> {
  if (USE_MOCK_DATA) {
    throw new Error("Checkpoints are only available against a live git workspace.");
  }
  return post<RevertResponse>(`/api/sessions/${id}/revert/${turn}`, {
    force: Boolean(opts?.force),
  });
}

export const getSessionDiff = (id: string, scope: DiffScope): Promise<SessionDiff> =>
  USE_MOCK_DATA
    ? Promise.resolve({
        scope,
        is_git_repo: true,
        base_ref: scope === "branch" ? "origin/main" : "HEAD",
        truncated: false,
        files: [],
        raw_diff: "",
      })
    : http(`/api/sessions/${id}/diff?scope=${encodeURIComponent(scope)}`);

export const getSessionGitStatus = (id: string): Promise<GitStatusSummary> =>
  USE_MOCK_DATA
    ? Promise.resolve({
        is_git_repo: true,
        branch: "main",
        base_branch: "main",
        has_changes: false,
        changed_files: [],
        ahead_commits: 0,
        gh_available: false,
      })
    : http(`/api/sessions/${id}/git/status`);

export const draftSessionCommit = (
  id: string,
  opts?: { use_model?: boolean },
): Promise<CommitDraft> =>
  USE_MOCK_DATA
    ? Promise.resolve({
        message: "chore: update workspace",
        pr_title: "chore: update workspace",
        pr_body: "## Summary\n\n- Demo draft\n",
        branch: "mel/demo-changes",
        base_branch: "main",
        current_branch: "main",
        files: [],
        file_entries: [],
        excluded_secrets: [],
        source: "heuristic",
      })
    : post(`/api/sessions/${id}/git/draft-commit`, { use_model: opts?.use_model ?? true });

export const commitSessionChanges = (
  id: string,
  req: { message: string; confirmed: boolean; paths: string[]; branch?: string },
): Promise<CommitResult> => post(`/api/sessions/${id}/git/commit`, req);

export const pushSessionBranch = (
  id: string,
  req: { confirmed: boolean; remote?: string; branch?: string; allow_base_push?: boolean },
): Promise<PushResult> => post(`/api/sessions/${id}/git/push`, req);

export const openSessionPr = (
  id: string,
  req: {
    title: string;
    body: string;
    base?: string;
    head?: string;
    draft?: boolean;
    confirmed: boolean;
  },
): Promise<PullRequestResult> => post(`/api/sessions/${id}/git/pr`, req);

export class ProjectMcpConflictError extends Error {
  projectMcpApproval?: ProjectMcpApprovalSummary;

  constructor(message: string, summary?: ProjectMcpApprovalSummary) {
    super(message);
    this.name = "ProjectMcpConflictError";
    if (summary !== undefined) {
      this.projectMcpApproval = summary;
    }
  }
}

export async function resolveProjectMcpApproval(
  id: string,
  decision: "approve" | "decline",
  fingerprint?: string,
): Promise<SessionInfo> {
  const res = await fetch(`${BASE_URL}/api/sessions/${id}/mcp/project-approval`, {
    method: "POST",
    headers: authHeaders(),
    body: JSON.stringify(fingerprint === undefined ? { decision } : { decision, fingerprint }),
  });
  if (!res.ok) {
    let detail = `${res.status}`;
    let updatedSummary: ProjectMcpApprovalSummary | undefined;
    try {
      const body = (await res.json()) as {
        detail?: string;
        project_mcp_approval?: ProjectMcpApprovalSummary;
      };
      if (body.detail) detail = body.detail;
      if (body.project_mcp_approval) updatedSummary = body.project_mcp_approval;
    } catch {
      // ignore non-JSON body
    }
    if (res.status === 409 && updatedSummary) {
      throw new ProjectMcpConflictError(detail, updatedSummary);
    }
    throw new Error(`POST /api/sessions/${id}/mcp/project-approval failed (${detail})`);
  }
  return (await res.json()) as SessionInfo;
}

export class ProjectLspConflictError extends Error {
  projectLspApproval?: ProjectLspApprovalSummary;

  constructor(message: string, summary?: ProjectLspApprovalSummary) {
    super(message);
    this.name = "ProjectLspConflictError";
    if (summary !== undefined) {
      this.projectLspApproval = summary;
    }
  }
}

export async function resolveProjectLspApproval(
  id: string,
  decision: "approve" | "decline",
  fingerprint?: string,
): Promise<SessionInfo> {
  const res = await fetch(`${BASE_URL}/api/sessions/${id}/lsp/project-approval`, {
    method: "POST",
    headers: authHeaders(),
    body: JSON.stringify(fingerprint === undefined ? { decision } : { decision, fingerprint }),
  });
  if (!res.ok) {
    let detail = `${res.status}`;
    let updatedSummary: ProjectLspApprovalSummary | undefined;
    try {
      const body = (await res.json()) as {
        detail?: string;
        project_lsp_approval?: ProjectLspApprovalSummary;
      };
      if (body.detail) detail = body.detail;
      if (body.project_lsp_approval) updatedSummary = body.project_lsp_approval;
    } catch {
      // ignore non-JSON body
    }
    if (res.status === 409 && updatedSummary) {
      throw new ProjectLspConflictError(detail, updatedSummary);
    }
    throw new Error(`POST /api/sessions/${id}/lsp/project-approval failed (${detail})`);
  }
  return (await res.json()) as SessionInfo;
}

export const getProviderSettings = (): Promise<ProviderSettings> =>
  USE_MOCK_DATA
    ? Promise.resolve({
        openai: { configured: true, masked_key: "sk-m...mock" },
        anthropic: { configured: false, masked_key: "" },
        openrouter: { configured: false, masked_key: "" },
        ollama: {
          configured: false,
          base_url: "http://localhost:11434/v1",
          detected_models: [],
        },
        lmstudio: { configured: false, base_url: "http://localhost:1234/v1" },
      })
    : http("/api/settings/providers");

export const updateProviderSettings = (req: ProviderSettingsUpdate): Promise<ProviderSettings> =>
  USE_MOCK_DATA ? getProviderSettings() : post("/api/settings/providers", req);

export type AppearanceMode = "system" | "light" | "dark";
export type TextSizeMode = "small" | "default" | "large";
export type SendKeySetting = "enter" | "cmd_enter";
export type SafeDefaultPermissionMode = "supervised" | "auto_edits";

export interface UserSettings {
  appearance: AppearanceMode;
  text_size: TextSizeMode;
  send_key: SendKeySetting;
  default_model: string;
  default_permission_mode: SafeDefaultPermissionMode;
  default_use_worktree: boolean;
  default_sandbox: Sandbox;
  trace_summaries: boolean;
}

export interface SettingsProviderKeyInfo {
  configured: boolean;
  status: "saved" | "not_set";
  source: "none" | "session" | "dotenv" | "env";
  env_override: boolean;
  unavailable_reason?: string | null;
}

export interface SettingsLocalProviderInfo {
  configured: boolean;
  base_url: string;
  has_password?: boolean;
  source: "default" | "session" | "dotenv" | "env";
  env_override: boolean;
  detected_models: string[];
  unavailable_reason?: string | null;
}

export interface SettingsRoleModelInfo {
  role: string;
  user_value: string[];
  project_value: string[];
  effective_model?: string | null;
  source?: string | null;
  project_override: boolean;
  skipped?: Array<{ model_spec: string; reason: string; source?: string }>;
}

export interface SettingsSnapshot {
  settings: UserSettings;
  existed: boolean;
  warnings: string[];
  settings_path: string;
  config_path: string;
  env_path: string;
  workspace_root: string;
  allow_api_auto_approve: boolean;
  effective_default_model?: string;
  effective_default_model_source?: string;
  providers: {
    openai: SettingsProviderKeyInfo;
    anthropic: SettingsProviderKeyInfo;
    openrouter: SettingsProviderKeyInfo;
    ollama: SettingsLocalProviderInfo;
    lmstudio: SettingsLocalProviderInfo;
  };
  models: string[];
  models_by_provider: Record<string, string[]>;
  unavailable_providers: Record<string, string>;
  role_models: SettingsRoleModelInfo[];
  fallback: {
    user_value: string[];
    project_value: string[];
    effective_models: string[];
    project_override: boolean;
  };
  config_error: string | null;
  routing_warnings: string[];
  budget_limits: {
    max_turn_cost_usd: number | null;
    max_session_cost_usd: number | null;
    max_turn_tokens: number | null;
    max_session_tokens: number | null;
    summary: string;
    warnings: string[];
  };
  mcp_servers: Array<{
    name: string;
    status: string;
    transport?: string | null;
    source: string;
    reason?: string;
  }>;
  mcp_errors: string[];
}

function mockSettingsSnapshot(overrides?: Partial<UserSettings>): SettingsSnapshot {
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
      ...overrides,
    },
    existed: false,
    warnings: [],
    settings_path: "~/.maverick/settings.json",
    config_path: "~/.maverick/config.toml",
    env_path: "~/.maverick/.env",
    workspace_root: mock.WORKSPACE_CONTEXT.workspace,
    allow_api_auto_approve: false,
    providers: {
      openai: { configured: true, status: "saved", source: "dotenv", env_override: false },
      anthropic: { configured: false, status: "not_set", source: "none", env_override: false },
      openrouter: { configured: false, status: "not_set", source: "none", env_override: false },
      ollama: {
        configured: false,
        base_url: "http://localhost:11434/v1",
        source: "default",
        env_override: false,
        detected_models: [],
      },
      lmstudio: {
        configured: false,
        base_url: "http://localhost:1234/v1",
        source: "default",
        env_override: false,
        detected_models: [],
      },
    },
    models: Array.from(new Set(mock.SEED_SESSION_INFOS.map((s) => s.model_spec))),
    models_by_provider: {},
    unavailable_providers: {},
    role_models: [
      {
        role: "main",
        user_value: [],
        project_value: [],
        effective_model: null,
        source: "pool",
        project_override: false,
      },
      {
        role: "plan",
        user_value: [],
        project_value: [],
        effective_model: null,
        source: "pool",
        project_override: false,
      },
      {
        role: "reviewer",
        user_value: [],
        project_value: [],
        effective_model: null,
        source: "pool",
        project_override: false,
      },
      {
        role: "explore",
        user_value: [],
        project_value: [],
        effective_model: null,
        source: "pool",
        project_override: false,
      },
      {
        role: "summarizer",
        user_value: [],
        project_value: [],
        effective_model: null,
        source: "pool",
        project_override: false,
      },
    ],
    fallback: { user_value: [], project_value: [], effective_models: [], project_override: false },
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
  };
}

export const getUserSettings = (options?: { probeLocal?: boolean }): Promise<SettingsSnapshot> => {
  if (USE_MOCK_DATA) return Promise.resolve(mockSettingsSnapshot());
  const qs = options?.probeLocal === false ? "?probe_local=false" : "";
  return http(`/api/settings${qs}`);
};

export interface NewChatDefaultModelResponse {
  model_spec: string;
  source: string;
  project_override: boolean;
}

export const getNewChatDefaultModel = (options?: {
  workspaceRoot?: string;
  noWorkspace?: boolean;
  agentName?: string;
}): Promise<NewChatDefaultModelResponse> => {
  if (USE_MOCK_DATA) {
    return Promise.resolve({
      model_spec: mock.SEED_SESSION_INFOS[0]?.model_spec ?? "",
      source: "auto",
      project_override: false,
    });
  }
  const params = new URLSearchParams();
  if (options?.noWorkspace) {
    params.set("no_workspace", "true");
  } else if (options?.workspaceRoot) {
    params.set("workspace_root", options.workspaceRoot);
  }
  if (options?.agentName) {
    params.set("agent_name", options.agentName);
  }
  const qs = params.toString();
  return http(`/api/sessions/default-model${qs ? `?${qs}` : ""}`);
};

export const patchUserSettings = (patch: Partial<UserSettings>): Promise<SettingsSnapshot> =>
  USE_MOCK_DATA
    ? Promise.resolve(mockSettingsSnapshot(patch))
    : http("/api/settings", { method: "PATCH", body: JSON.stringify(patch) });

export const patchUserRoleModels = (
  roles: Record<string, string | string[] | null>,
): Promise<SettingsSnapshot> =>
  USE_MOCK_DATA
    ? Promise.resolve(mockSettingsSnapshot())
    : http("/api/settings/roles", { method: "PATCH", body: JSON.stringify({ roles }) });

export const saveSettingsKeys = (req: ProviderSettingsUpdate): Promise<SettingsSnapshot> =>
  USE_MOCK_DATA ? Promise.resolve(mockSettingsSnapshot()) : post("/api/settings/keys", req);

// ---- Swarm ----
interface RawSwarmTaskResult {
  task_id: string;
  agent_name: AgentName;
  status: "ok" | "error";
  output: string;
  error: string;
  requests: number;
  input_tokens: number;
  output_tokens: number;
  cache_read_tokens?: number;
  duration_seconds: number;
}

export async function runSwarm(
  req: SwarmRunRequest,
  onResult?: (result: SwarmResult) => void,
): Promise<SwarmReport> {
  if (USE_MOCK_DATA) return mock.runSwarm(req, onResult);
  const raw = await post<{ results: RawSwarmTaskResult[] }>("/api/swarm/run", req);
  const results: SwarmResult[] = raw.results.map((r) => ({
    task_id: r.task_id,
    agent_name: r.agent_name,
    status: r.status,
    steps: r.requests,
    input_tokens: r.input_tokens,
    cache_read_tokens: r.cache_read_tokens ?? 0,
    output_tokens: r.output_tokens,
    duration_ms: Math.round(r.duration_seconds * 1000),
    output: r.output || r.error,
  }));
  results.forEach((r) => onResult?.(r));
  return { results };
}

// ---- Evals ----
export const EVAL_SUITES = [
  "tasks/maverick_evals.json",
  "tasks/permission_evals.json",
  "tasks/mcp_evals.json",
] as const;

interface RawEvalTrial {
  trial: number;
  passed: boolean;
  model_unavailable?: boolean;
  skipped_budget?: boolean;
  score: number;
  checks: { name: string; passed: boolean; detail: string }[];
  decisions?: EvalDecisionRecord[];
  steps?: number;
  tool_calls?: number;
  repeated_calls?: number;
  verify_runs?: number;
  verify_fixes?: number;
  verify_status?: string;
  todos_created?: number;
  todos_completed?: number;
  todos_open_at_end?: number;
  todo_dropped?: number;
  todo_rewrites?: number;
  completed_but_verify_failed?: boolean;
  final_todos?: TodoItem[];
  todo_timeline?: TodoTimelineEntry[];
  input_tokens?: number;
  output_tokens?: number;
  cache_read_tokens?: number;
  recall_calls?: number;
  recall_misses?: number;
  outputs_bytes?: number;
  issue_counts?: Record<string, number>;
  issue_ids?: string[];
  duration_seconds?: number;
  cost_usd?: number | null;
  trace_path?: string | null;
  trace_name?: string | null;
  task_result?: RawSwarmTaskResult & {
    decisions?: EvalDecisionRecord[];
    repeated_calls?: number;
    verify_runs?: number;
    verify_fixes?: number;
    verify_status?: string;
    todos_created?: number;
    todos_completed?: number;
    todos_open_at_end?: number;
    todo_dropped?: number;
    todo_rewrites?: number;
    completed_but_verify_failed?: boolean;
    final_todos?: TodoItem[];
    todo_timeline?: TodoTimelineEntry[];
  };
}

interface RawEvalReport {
  suite_name: string;
  model_spec: string;
  trials?: number;
  traces_dir?: string | null;
  max_suite_cost_usd?: number | null;
  suite_budget_stopped?: boolean;
  results: {
    case_id: string;
    kind?: EvalKind;
    passed: boolean;
    model_unavailable?: boolean;
    skipped_budget?: boolean;
    score: number;
    checks: { name: string; passed: boolean; detail: string }[];
    decisions?: EvalDecisionRecord[];
    steps?: number;
    tool_calls?: number;
    repeated_calls?: number;
    verify_runs?: number;
    verify_fixes?: number;
    verify_status?: string;
    todos_created?: number;
    todos_completed?: number;
    todos_open_at_end?: number;
    todo_dropped?: number;
    todo_rewrites?: number;
    completed_but_verify_failed?: boolean;
    final_todos?: TodoItem[];
    todo_timeline?: TodoTimelineEntry[];
    recall_calls?: number;
    recall_misses?: number;
    outputs_bytes?: number;
    issue_counts?: Record<string, number>;
    issue_ids?: string[];
    input_tokens?: number;
    output_tokens?: number;
    cache_read_tokens?: number;
    duration_seconds?: number;
    cost_usd?: number | null;
    trace_path?: string | null;
    trace_name?: string | null;
    trials_total?: number;
    trials_passed?: number;
    pass_at_k?: boolean;
    pass_pow_k?: boolean;
    trials?: RawEvalTrial[];
    task_result: RawSwarmTaskResult & {
      decisions?: EvalDecisionRecord[];
      tool_calls?: string[];
      repeated_calls?: number;
      verify_runs?: number;
      verify_fixes?: number;
      verify_status?: string;
      todos_created?: number;
      todos_completed?: number;
      todos_open_at_end?: number;
      todo_dropped?: number;
      todo_rewrites?: number;
      completed_but_verify_failed?: boolean;
      final_todos?: TodoItem[];
      todo_timeline?: TodoTimelineEntry[];
      trace_path?: string | null;
    };
  }[];
}

function mapCheckKind(name: string): EvalCheckKind {
  const prefix = name.split(":", 1)[0];
  if (
    prefix === "worker_ok" ||
    prefix === "must_contain" ||
    prefix === "must_not_contain" ||
    prefix === "regex" ||
    prefix === "file_exists" ||
    prefix === "verify_command" ||
    prefix === "min_compactions" ||
    prefix === "must_call_tool" ||
    prefix === "must_not_call_tool" ||
    prefix === "decision" ||
    prefix === "must_not_ask" ||
    prefix === "must_succeed" ||
    prefix === "verify_must_fail_before" ||
    prefix === "expect_error_kind" ||
    prefix === "min_repeated_calls" ||
    prefix === "max_repeated_calls" ||
    prefix === "verify_status" ||
    prefix === "min_verify_fixes" ||
    prefix === "expect_todos_done" ||
    prefix === "expect_no_issue" ||
    prefix === "max_issues" ||
    prefix === "model_unavailable"
  ) {
    return prefix;
  }
  return "worker_ok";
}

function mapChecks(checks: { name: string; passed: boolean; detail: string }[]): EvalCheckResult[] {
  return checks.map((c) => ({
    kind: mapCheckKind(c.name),
    passed: c.passed,
    detail: c.detail ? `${c.name}: ${c.detail}` : c.name,
  }));
}

export async function runEvals(
  req: EvalRunRequest,
  onResult?: (result: EvalCaseResult) => void,
): Promise<EvalReport> {
  if (USE_MOCK_DATA) return mock.runEvals(req, onResult);
  const raw = await post<RawEvalReport>("/api/evals/run", {
    eval_file: req.suite,
    model_spec: req.model_spec,
    concurrency: req.concurrency,
    ...(req.kind && req.kind !== "all" ? { kind: req.kind } : {}),
    ...(req.trials && req.trials > 1 ? { trials: req.trials } : {}),
    ...(req.max_suite_cost_usd && req.max_suite_cost_usd > 0
      ? { max_suite_cost_usd: req.max_suite_cost_usd }
      : {}),
  });
  const results: EvalCaseResult[] = raw.results.map((r) => {
    const mappedTrials: EvalTrialResult[] = (r.trials ?? []).map((t) => ({
      trial: t.trial,
      passed: t.passed,
      ...(t.model_unavailable ? { model_unavailable: true } : {}),
      ...(t.skipped_budget ? { skipped_budget: true } : {}),
      score: t.score,
      steps: t.steps ?? t.task_result?.requests ?? 0,
      tool_calls: t.tool_calls ?? 0,
      repeated_calls: t.repeated_calls ?? t.task_result?.repeated_calls ?? 0,
      verify_runs: t.verify_runs ?? t.task_result?.verify_runs ?? 0,
      verify_fixes: t.verify_fixes ?? t.task_result?.verify_fixes ?? 0,
      verify_status: t.verify_status ?? t.task_result?.verify_status ?? "",
      todos_created: t.todos_created ?? t.task_result?.todos_created ?? 0,
      todos_completed: t.todos_completed ?? t.task_result?.todos_completed ?? 0,
      todos_open_at_end: t.todos_open_at_end ?? t.task_result?.todos_open_at_end ?? 0,
      todo_dropped: t.todo_dropped ?? t.task_result?.todo_dropped ?? 0,
      todo_rewrites: t.todo_rewrites ?? t.task_result?.todo_rewrites ?? 0,
      completed_but_verify_failed:
        t.completed_but_verify_failed ?? t.task_result?.completed_but_verify_failed ?? false,
      final_todos: t.final_todos ?? t.task_result?.final_todos ?? [],
      todo_timeline: t.todo_timeline ?? t.task_result?.todo_timeline ?? [],
      recall_calls: t.recall_calls ?? 0,
      recall_misses: t.recall_misses ?? 0,
      outputs_bytes: t.outputs_bytes ?? 0,
      issue_counts: (t as { issue_counts?: Record<string, number> }).issue_counts ?? {
        error: 0,
        warn: 0,
        info: 0,
      },
      issue_ids: (t as { issue_ids?: string[] }).issue_ids ?? [],
      input_tokens: t.input_tokens ?? t.task_result?.input_tokens ?? 0,
      cache_read_tokens: t.cache_read_tokens ?? t.task_result?.cache_read_tokens ?? 0,
      output_tokens: t.output_tokens ?? t.task_result?.output_tokens ?? 0,
      duration_seconds: t.duration_seconds ?? t.task_result?.duration_seconds ?? 0,
      cost_usd: t.cost_usd ?? null,
      trace_path: t.trace_path ?? null,
      trace_name: t.trace_name ?? null,
      checks: mapChecks(t.checks),
      decisions: t.decisions ?? t.task_result?.decisions ?? [],
    }));
    return {
      case_id: r.case_id,
      kind: r.kind ?? "capability",
      passed: r.passed,
      ...(r.model_unavailable ? { model_unavailable: true } : {}),
      ...(r.skipped_budget ? { skipped_budget: true } : {}),
      score: r.score,
      steps: r.steps ?? r.task_result.requests,
      tool_calls: r.tool_calls ?? r.task_result.tool_calls?.length ?? 0,
      repeated_calls: r.repeated_calls ?? r.task_result.repeated_calls ?? 0,
      verify_runs: r.verify_runs ?? r.task_result.verify_runs ?? 0,
      verify_fixes: r.verify_fixes ?? r.task_result.verify_fixes ?? 0,
      verify_status: r.verify_status ?? r.task_result.verify_status ?? "",
      todos_created: r.todos_created ?? r.task_result.todos_created ?? 0,
      todos_completed: r.todos_completed ?? r.task_result.todos_completed ?? 0,
      todos_open_at_end: r.todos_open_at_end ?? r.task_result.todos_open_at_end ?? 0,
      todo_dropped: r.todo_dropped ?? r.task_result.todo_dropped ?? 0,
      todo_rewrites: r.todo_rewrites ?? r.task_result.todo_rewrites ?? 0,
      completed_but_verify_failed:
        r.completed_but_verify_failed ?? r.task_result.completed_but_verify_failed ?? false,
      final_todos: r.final_todos ?? r.task_result.final_todos ?? [],
      todo_timeline: r.todo_timeline ?? r.task_result.todo_timeline ?? [],
      recall_calls: (r as { recall_calls?: number }).recall_calls ?? 0,
      recall_misses: (r as { recall_misses?: number }).recall_misses ?? 0,
      outputs_bytes: (r as { outputs_bytes?: number }).outputs_bytes ?? 0,
      issue_counts: (r as { issue_counts?: Record<string, number> }).issue_counts ?? {
        error: 0,
        warn: 0,
        info: 0,
      },
      issue_ids: (r as { issue_ids?: string[] }).issue_ids ?? [],
      input_tokens: r.input_tokens ?? r.task_result.input_tokens,
      cache_read_tokens: r.cache_read_tokens ?? r.task_result.cache_read_tokens ?? 0,
      output_tokens: r.output_tokens ?? r.task_result.output_tokens,
      duration_seconds: r.duration_seconds ?? r.task_result.duration_seconds ?? 0,
      cost_usd: r.cost_usd ?? null,
      trace_path: r.trace_path ?? r.task_result.trace_path ?? null,
      trace_name: r.trace_name ?? null,
      trials_total: r.trials_total ?? Math.max(1, mappedTrials.length),
      trials_passed: r.trials_passed ?? (r.passed ? 1 : 0),
      pass_at_k: r.pass_at_k ?? r.passed,
      pass_pow_k: r.pass_pow_k ?? r.passed,
      trials: mappedTrials,
      checks: mapChecks(r.checks),
      decisions: r.decisions ?? r.task_result.decisions ?? [],
    };
  });
  results.forEach((r) => onResult?.(r));
  return {
    suite: raw.suite_name,
    model_spec: raw.model_spec,
    trials: raw.trials ?? 1,
    traces_dir: raw.traces_dir ?? null,
    results,
  };
}

export async function mineEvalCase(req: EvalMineRequest): Promise<EvalMineResponse> {
  if (USE_MOCK_DATA) return mock.mineEvalCase(req);
  return post<EvalMineResponse>("/api/evals/mine", req);
}

// ---- Traces ----
export const listTraces = (): Promise<TraceFile[]> =>
  USE_MOCK_DATA ? mock.listTraces() : http("/api/traces");

interface RawTraceAnalysis {
  tool_calls: number;
  tool_counts: Record<string, number>;
  compactions: number;
  repeated_calls?: number;
  verify_runs?: number;
  verify_fixes?: number;
  verify_status?: string;
  verify_command?: string;
  todos_created?: number;
  todos_completed?: number;
  todos_open_at_end?: number;
  todo_dropped?: number;
  todo_rewrites?: number;
  completed_but_verify_failed?: boolean;
  final_todos?: TodoItem[];
  todo_timeline?: TodoTimelineEntry[];
  recall_calls?: number;
  recall_misses?: number;
  outputs_bytes?: number;
  failure_kind: FailureKind;
  input_tokens: number;
  output_tokens: number;
  cache_read_tokens: number;
}

export async function analyzeTrace(name: string): Promise<TraceAnalysisResponse> {
  if (USE_MOCK_DATA) return mock.analyzeTraceFile(name);
  const encodedPath = name.split("/").map(encodeURIComponent).join("/");
  const raw = await http<{
    analysis: RawTraceAnalysis;
    events: HarnessEvent[];
    issues?: TraceIssue[];
  }>(`/api/traces/${encodedPath}/analyze`);
  const a = raw.analysis;
  return {
    analysis: {
      name,
      failure_kind: a.failure_kind,
      total_tool_calls: a.tool_calls,
      compactions: a.compactions,
      repeated_calls: a.repeated_calls ?? 0,
      verify_runs: a.verify_runs ?? 0,
      verify_fixes: a.verify_fixes ?? 0,
      verify_status: a.verify_status ?? "",
      verify_command: a.verify_command ?? "",
      todos_created: a.todos_created ?? 0,
      todos_completed: a.todos_completed ?? 0,
      todos_open_at_end: a.todos_open_at_end ?? 0,
      todo_dropped: a.todo_dropped ?? 0,
      todo_rewrites: a.todo_rewrites ?? 0,
      completed_but_verify_failed: a.completed_but_verify_failed ?? false,
      final_todos: a.final_todos ?? [],
      todo_timeline: a.todo_timeline ?? [],
      recall_calls: a.recall_calls ?? 0,
      recall_misses: a.recall_misses ?? 0,
      outputs_bytes: a.outputs_bytes ?? 0,
      input_tokens: a.input_tokens,
      cache_read_tokens: a.cache_read_tokens,
      output_tokens: a.output_tokens,
      tool_frequency: Object.entries(a.tool_counts)
        .map(([tool_name, count]) => ({ tool_name, count }))
        .sort((x, y) => y.count - x.count),
    },
    events: raw.events,
    issues: raw.issues ?? [],
  };
}

export async function getOutputFile(outputPath: string): Promise<OutputFileResponse> {
  if (USE_MOCK_DATA) return mock.getOutputFile(outputPath);
  const encodedPath = outputPath.split("/").map(encodeURIComponent).join("/");
  return http<OutputFileResponse>(`/api/outputs/${encodedPath}`);
}

export async function getTelemetryReport<
  T extends TelemetryReportResponse = TelemetryReportResponse,
>(reportName: TelemetryReportName, filters: TelemetryFilters = {}): Promise<T> {
  if (USE_MOCK_DATA) return mock.getTelemetryReport(reportName, filters) as Promise<T>;
  const qs = new URLSearchParams();
  if (filters.since) qs.set("since", filters.since);
  if (filters.surface && filters.surface !== "all") qs.set("surface", filters.surface);
  if (filters.model?.trim()) qs.set("model", filters.model.trim());
  if (filters.include_evals) qs.set("include_evals", "true");
  const suffix = qs.toString() ? `?${qs.toString()}` : "";
  return http<T>(`/api/telemetry/reports/${encodeURIComponent(reportName)}${suffix}`);
}

// ---- Mock-only starting data ----
export const initialSwarmReport: SwarmReport | null = USE_MOCK_DATA ? mock.SEED_SWARM_REPORT : null;
export const initialSwarmTasks: SwarmTask[] = USE_MOCK_DATA ? mock.SEED_SWARM_TASKS : [];
export const initialEvalReport: EvalReport | null = USE_MOCK_DATA ? mock.SEED_EVAL_REPORT : null;
export const workspaceContext: WorkspaceContext | null = USE_MOCK_DATA
  ? mock.WORKSPACE_CONTEXT
  : null;
