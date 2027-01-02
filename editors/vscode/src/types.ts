export const SUPPORTED_API_VERSION = 1;

export type PermissionMode = "supervised" | "auto_edits" | "full_access";
export type ApprovalDecision =
  | "allow"
  | "allow_session"
  | "allow_project"
  | "allow_git_viewing_session"
  | "allow_until_changed"
  | "deny";
export type PlanApprovalDecision = "approve" | "approve_auto_edits" | "reject";
export type RiskClass = "read" | "write_local" | "exec" | "egress" | "external";
export type DiffScope = "turn" | "uncommitted" | "branch";

export const TURN_STAGE_KINDS = [
  "reading",
  "thinking",
  "preparing_next_step",
  "writing",
  "preparing_step",
  "running_step",
  "waiting",
] as const;

export type TurnStageKind = (typeof TURN_STAGE_KINDS)[number];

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

export interface LiveTurnState {
  stage: TurnStageKind;
  toolName?: string;
  stageSinceMs: number;
  requestIndex?: number;
  text: string;
  thinking?: string;
  toolOutputs?: Record<string, string>;
}

export interface LiveTurnUpdate {
  stage?: TurnStageKind;
  toolName?: string;
  clearToolName?: boolean;
  stageSinceMs?: number;
  requestIndex?: number;
  textDelta?: string;
  textSnapshot?: string;
  textReset?: boolean;
  thinkingDelta?: string;
  thinkingSnapshot?: string;
  thinkingReset?: boolean;
  toolOutputs?: Record<string, { text: string; snapshot?: boolean }>;
}

export interface ServerCapabilities {
  interaction?: boolean;
  plan_mode?: boolean;
  sleep?: boolean;
  steer?: boolean;
  interrupt?: boolean;
  detached_turns?: boolean;
  queue_edit?: boolean;
  pending_model?: boolean;
  file_mentions?: boolean;
}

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

export interface ReadyPayload {
  event: "ready";
  host: string;
  port: number;
  pid: number;
  version: string;
  api_version: number;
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

export interface WorkerInfo {
  name: string;
  description: string;
  source: string;
  read_only: boolean;
  max_steps: number;
  can_delegate: boolean;
  model_override?: string | null;
  tools?: string[] | null;
  permission_mode?: PermissionMode | null;
}

export interface HealthInfo {
  status: string;
  version?: string;
  api_version?: number;
  capabilities?: ServerCapabilities;
  session_locks?: boolean;
  agents: string[];
  providers: string[];
  default_model: string;
  models: string[];
  models_by_provider?: Record<string, string[]>;
  unavailable_providers?: Record<string, string>;
  roles?: RoleResolutionInfo[];
  fallback?: string[];
  routing_warnings?: string[];
  allow_api_auto_approve: boolean;
}

export interface ModelsResponse {
  default_model: string;
  models: string[];
  models_by_provider?: Record<string, string[]>;
  unavailable_providers?: Record<string, string>;
  roles?: RoleResolutionInfo[];
  fallback?: string[];
  routing_warnings?: string[];
}

export interface WorkersResponse {
  workers: WorkerInfo[];
  warnings?: string[];
  tool_warnings?: string[];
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

export interface TodoItem {
  text: string;
  status: "pending" | "in_progress" | "completed";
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

export interface SessionInfo {
  session_id: string;
  title: string;
  agent_name: string;
  model_spec: string;
  pending_model_spec?: string | null;
  sandbox: "local" | "docker";
  workspace_root?: string;
  use_worktree?: boolean;
  worktree_branch?: string;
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
  project_lsp_approval?: ProjectLspApprovalSummary | null;
  verify_enabled?: boolean;
  verify_status?: string;
  todos?: TodoItem[];
  budget?: BudgetSnapshot | null;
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

export interface ApprovalRequiredEvent {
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

export interface QuestionAskedEvent {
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

export type HarnessEvent =
  | ApprovalRequiredEvent
  | QuestionAskedEvent
  | {
      event_type: string;
      ts: string;
      seq?: number;
      [key: string]: unknown;
    };

export interface ApprovalSubmitResult {
  call_id: string;
  approved: boolean;
  hard_floor?: boolean;
  once_only?: boolean;
  permission_mode?: PermissionMode;
  auto_approve?: boolean;
  allowed_tools?: string[];
  released_call_ids?: string[];
}

export interface CheckpointRecord {
  turn: number;
  commit_sha: string;
  event_count: number;
  created_at: string;
}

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

export interface RevertResponse {
  session: SessionInfo;
  events: HarnessEvent[];
  reverted_to_turn: number;
  deleted_files: string[];
  restored_files: string[];
  pre_revert_ref?: string;
}

export type ServerStateKind = "starting" | "ready" | "restarting" | "error" | "stopped";

export interface PanelSnapshot {
  serverState: ServerStateKind;
  serverError: string | null;
  serverVersion: string | null;
  attachMode: boolean;
  workspaceRoot: string | null;
  sessions: SessionInfo[];
  activeSessionId: string | null;
  activeSession: SessionInfo | null;
  readOnly: boolean;
  readOnlyReason: string | null;
  events: HarnessEvent[];
  thinking?: SavedThinkingEntry[];
  liveTurnState?: LiveTurnState | null;
  streaming: boolean;
  reconnecting?: boolean;
  reconnectingHasActiveTask?: boolean;
  models: string[];
  unavailableProviders: Record<string, string>;
  roles: RoleResolutionInfo[];
  workers: WorkerInfo[];
  allowApiAutoApprove: boolean;
  serverCapabilities: ServerCapabilities;
  pendingApproval: ApprovalRequiredEvent | null;
  pendingApprovals?: ApprovalRequiredEvent[];
  pendingQuestion: QuestionAskedEvent | null;
  notice: string | null;
}

/** Messages sent from the Webview UI to the VS Code Extension Host (never contains tokens). */
export type WebviewToExtensionMessage =
  | { type: "ready" }
  | { type: "refresh" }
  | { type: "restartServer" }
  | { type: "showLogs" }
  | { type: "createSession"; agent_name?: string; model_spec?: string }
  | { type: "selectSession"; sessionId: string }
  | { type: "sendPrompt"; prompt: string }
  | { type: "queuePrompt"; prompt: string }
  | { type: "removeQueuedPrompt"; queueId: string }
  | {
      type: "editQueuedPrompt";
      requestId?: number;
      queueId: string;
      prompt?: string;
      held?: boolean;
    }
  | { type: "reorderQueuedPrompts"; queueIds: string[] }
  | { type: "sendQueuedPrompt"; queueId: string }
  | { type: "listFiles"; requestId: number; query: string }
  | { type: "steerPrompt"; prompt: string }
  | { type: "interruptPrompt"; prompt: string }
  | { type: "cancelTurn" }
  | { type: "setModel"; model_spec: string }
  | { type: "setAgent"; agent_name: string }
  | { type: "setPermissionMode"; permission_mode: PermissionMode }
  | { type: "setPlanMode"; plan_mode: boolean }
  | { type: "resolveApproval"; callId: string; decision: ApprovalDecision }
  | { type: "resolveProjectLsp"; decision: "approve" | "decline"; fingerprint: string }
  | { type: "submitInput"; requestId: string; payload: HumanInputSubmitRequest }
  | { type: "openApprovalDiff"; callId: string }
  | { type: "verifyNow" }
  | { type: "compact" }
  | { type: "clearTodos" }
  | { type: "clearTimeline" }
  | { type: "revertTurn"; turn: number };

/** Messages sent from the VS Code Extension Host to the Webview UI (never contains tokens). */
export type ExtensionToWebviewMessage =
  | { type: "state"; snapshot: PanelSnapshot }
  | { type: "event"; sessionId: string; event: HarnessEvent }
  | { type: "liveUpdate"; sessionId: string; update: LiveTurnUpdate }
  | { type: "liveState"; sessionId: string | null; live: LiveTurnState | null }
  | { type: "thinking"; sessionId: string; entry: SavedThinkingEntry }
  | { type: "restoreInput"; sessionId: string; messages: string[]; token: string }
  | { type: "fileList"; requestId: number; files: string[]; truncated: boolean }
  | { type: "queueEditResult"; requestId: number; ok: boolean }
  | { type: "error"; message: string };
