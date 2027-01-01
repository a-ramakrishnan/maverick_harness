import type {
  ApprovalDecision,
  HarnessEvent,
  HumanInputSubmitRequest,
  PermissionMode,
  RoleResolutionInfo,
  SavedThinkingEntry,
  ServerCapabilities,
  SessionInfo,
  TurnStageKind,
} from "@/api/client";
import type { TimelineEntry } from "@/lib/harness/timeline";
import type { LiveTurnState } from "@/store/harness-store";

export type { LiveTurnState, SavedThinkingEntry, TurnStageKind };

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

export type ServerStateKind = "starting" | "ready" | "restarting" | "error" | "stopped";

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

export type ApprovalEvent = Extract<HarnessEvent, { event_type: "ApprovalRequired" }>;
export type QuestionEvent = Extract<HarnessEvent, { event_type: "QuestionAsked" }>;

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
  events: TimelineEntry[];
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
  serverCapabilities?: ServerCapabilities;
  pendingApproval: ApprovalEvent | null;
  pendingApprovals?: ApprovalEvent[] | undefined;
  pendingQuestion?: QuestionEvent | null;
  notice: string | null;
}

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

export type ExtensionToWebviewMessage =
  | { type: "state"; snapshot: PanelSnapshot }
  | { type: "event"; sessionId: string; event: TimelineEntry }
  | { type: "liveUpdate"; sessionId: string; update: LiveTurnUpdate }
  | { type: "liveState"; sessionId: string | null; live: LiveTurnState | null }
  | { type: "thinking"; sessionId: string; entry: SavedThinkingEntry }
  | { type: "restoreInput"; sessionId: string; messages: string[]; token: string }
  | { type: "fileList"; requestId: number; files: string[]; truncated: boolean }
  | { type: "queueEditResult"; requestId: number; ok: boolean }
  | { type: "error"; message: string };

export interface VsCodeApi {
  postMessage(message: WebviewToExtensionMessage): void;
  getState(): unknown;
  setState(state: unknown): void;
}

declare global {
  interface Window {
    acquireVsCodeApi?: () => VsCodeApi;
  }
}

let cachedApi: VsCodeApi | null = null;

export function getVsCodeApi(): VsCodeApi {
  if (cachedApi) return cachedApi;
  if (typeof window !== "undefined" && typeof window.acquireVsCodeApi === "function") {
    cachedApi = window.acquireVsCodeApi();
    return cachedApi;
  }
  return {
    postMessage: () => {},
    getState: () => undefined,
    setState: () => {},
  };
}
