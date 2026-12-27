export const SUPPORTED_API_VERSION = 1;

export type ServerStateKind = "starting" | "ready" | "restarting" | "error" | "stopped";

export type LauncherErrorKind =
  | "missing_mel"
  | "outdated_mel"
  | "newer_db_schema"
  | "db_locked"
  | "incompatible_api"
  | "invalid_url"
  | "health_failed"
  | "timeout"
  | "exited";

export interface ReadyPayload {
  event: "ready";
  host: string;
  port: number;
  pid: number;
  version: string;
  api_version: number;
}

export interface HealthCheckResponse {
  status: string;
  version?: string;
  api_version?: number;
  session_locks?: boolean;
  active_turns?: number;
  active_swarm_runs?: number;
  active_eval_runs?: number;
  workspace_root?: string;
  allow_api_auto_approve?: boolean;
  default_model?: string;
  models?: string[];
  unavailable_providers?: Record<string, string>;
}

export interface ServerLogger {
  info(message: string): void;
  error(message: string): void;
}

export interface ServerManagerConfig {
  executablePath: string;
  attachUrl: string;
  attachToken: string;
  extraArgs: string[];
  allowApiAutoApprove: boolean;
  workspaceRoot: string | null;
  /** Optional preferred loopback port to reuse across restarts (falls back to 0 if busy). */
  preferredPort?: number | null;
  /** Optional environment overrides for the spawned `mel` process (e.g. isolated HOME or PATH). */
  extraEnv?: NodeJS.ProcessEnv;
}

export interface ServerStateSnapshot {
  state: ServerStateKind;
  error: string | null;
  errorKind?: LauncherErrorKind | null;
  version: string | null;
  apiVersion: number | null;
  attachMode: boolean;
  baseUrl: string | null;
  pid: number | null;
}

export type FetchLike = (input: string, init?: RequestInit) => Promise<Response>;
