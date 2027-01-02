import {
  ApprovalDecision,
  ApprovalSubmitResult,
  CheckpointRecord,
  DiffScope,
  HarnessEvent,
  HealthInfo,
  HumanInputSubmitRequest,
  HumanInputSubmitResult,
  ModelsResponse,
  PendingSteer,
  PermissionMode,
  QueuedPrompt,
  RevertResponse,
  SavedThinkingEntry,
  SessionDiff,
  SessionInfo,
  WorkersResponse,
} from "./types";

export class MelApiError extends Error {
  readonly status: number;
  readonly detail: string;

  constructor(status: number, detail: string) {
    super(detail || `HTTP ${status}`);
    this.name = "MelApiError";
    this.status = status;
    this.detail = detail;
  }
}

export interface FetchLike {
  (input: string, init?: RequestInit): Promise<Response>;
}

/**
 * Extension-host-only HTTP + SSE client for `mel --serve`.
 *
 * The Bearer token lives exclusively inside this client in the VS Code
 * extension host and is NEVER forwarded to the webview.
 */
export class MelApiClient {
  private readonly baseUrl: string;
  private readonly token: string;
  private readonly fetchImpl: FetchLike;

  constructor(baseUrl: string, token: string, fetchImpl?: FetchLike) {
    this.baseUrl = baseUrl.replace(/\/+$/, "");
    this.token = token;
    this.fetchImpl = fetchImpl ?? ((input, init) => fetch(input, init));
  }

  private headers(extra?: Record<string, string>): Record<string, string> {
    const out: Record<string, string> = { ...(extra ?? {}) };
    if (this.token) {
      out["Authorization"] = `Bearer ${this.token}`;
    }
    return out;
  }

  private async requestJson<T>(
    path: string,
    init?: RequestInit & { timeoutMs?: number },
  ): Promise<T> {
    const controller = new AbortController();
    const timeoutMs = init?.timeoutMs ?? 15_000;
    const timer =
      timeoutMs > 0 ? setTimeout(() => controller.abort(), timeoutMs) : undefined;
    const externalSignal = init?.signal;
    const onExternalAbort = () => controller.abort();
    if (externalSignal) {
      if (externalSignal.aborted) {
        controller.abort();
      } else {
        externalSignal.addEventListener("abort", onExternalAbort, { once: true });
      }
    }

    try {
      const hasBody = init?.body !== undefined;
      const resp = await this.fetchImpl(`${this.baseUrl}${path}`, {
        ...init,
        signal: controller.signal,
        headers: this.headers({
          ...(hasBody ? { "Content-Type": "application/json" } : {}),
          ...((init?.headers as Record<string, string> | undefined) ?? {}),
        }),
      });
      if (!resp.ok) {
        let detail = resp.statusText || `HTTP ${resp.status}`;
        try {
          const parsed = (await resp.json()) as { detail?: unknown; message?: unknown };
          if (typeof parsed.detail === "string" && parsed.detail) {
            detail = parsed.detail;
          } else if (typeof parsed.message === "string" && parsed.message) {
            detail = parsed.message;
          }
        } catch {
          try {
            const text = await resp.text();
            if (text.trim()) detail = text.trim();
          } catch {
            // keep statusText
          }
        }
        throw new MelApiError(resp.status, detail);
      }
      return (await resp.json()) as T;
    } finally {
      if (timer !== undefined) clearTimeout(timer);
      if (externalSignal) {
        externalSignal.removeEventListener("abort", onExternalAbort);
      }
    }
  }

  getHealth(timeoutMs = 10_000): Promise<HealthInfo> {
    return this.requestJson<HealthInfo>("/api/health", { timeoutMs });
  }

  getModels(): Promise<ModelsResponse> {
    return this.requestJson<ModelsResponse>("/api/models");
  }

  getWorkers(): Promise<WorkersResponse> {
    return this.requestJson<WorkersResponse>("/api/workers");
  }

  listSessions(workspaceRoot?: string | null): Promise<SessionInfo[]> {
    const qs =
      workspaceRoot && workspaceRoot.trim()
        ? `?workspace_root=${encodeURIComponent(workspaceRoot.trim())}`
        : "";
    return this.requestJson<SessionInfo[]>(`/api/sessions${qs}`);
  }

  getSession(sessionId: string): Promise<SessionInfo> {
    return this.requestJson<SessionInfo>(
      `/api/sessions/${encodeURIComponent(sessionId)}`,
    );
  }

  getSessionEvents(sessionId: string): Promise<HarnessEvent[]> {
    return this.requestJson<HarnessEvent[]>(
      `/api/sessions/${encodeURIComponent(sessionId)}/events`,
    );
  }

  async getSessionThinking(sessionId: string): Promise<SavedThinkingEntry[]> {
    try {
      const data = await this.requestJson<SavedThinkingEntry[]>(
        `/api/sessions/${encodeURIComponent(sessionId)}/thinking`,
      );
      return Array.isArray(data) ? data : [];
    } catch (err) {
      // Older Mel servers do not have `/thinking`; fall back cleanly to [].
      if (err instanceof MelApiError && (err.status === 404 || err.status === 405)) {
        return [];
      }
      throw err;
    }
  }

  createSession(body: {
    workspace_root?: string;
    agent_name?: string;
    model_spec?: string;
    permission_mode?: PermissionMode;
    title?: string;
  }): Promise<SessionInfo> {
    return this.requestJson<SessionInfo>("/api/sessions", {
      method: "POST",
      body: JSON.stringify(body),
    });
  }

  patchSession(
    sessionId: string,
    patch: {
      model_spec?: string;
      agent_name?: string;
      permission_mode?: PermissionMode;
      plan_mode?: boolean;
      title?: string;
    },
  ): Promise<SessionInfo> {
    return this.requestJson<SessionInfo>(
      `/api/sessions/${encodeURIComponent(sessionId)}`,
      {
        method: "PATCH",
        body: JSON.stringify(patch),
      },
    );
  }

  releaseSession(
    sessionId: string,
  ): Promise<{ released: string | boolean; session_id?: string }> {
    return this.requestJson<{ released: string | boolean; session_id?: string }>(
      `/api/sessions/${encodeURIComponent(sessionId)}/release`,
      { method: "POST" },
    );
  }

  getCheckpoints(sessionId: string): Promise<CheckpointRecord[]> {
    return this.requestJson<CheckpointRecord[]>(
      `/api/sessions/${encodeURIComponent(sessionId)}/checkpoints`,
    );
  }

  getDiff(sessionId: string, scope: DiffScope = "turn"): Promise<SessionDiff> {
    return this.requestJson<SessionDiff>(
      `/api/sessions/${encodeURIComponent(sessionId)}/diff?scope=${encodeURIComponent(scope)}`,
    );
  }

  revertTurn(sessionId: string, turn: number, force = false): Promise<RevertResponse> {
    return this.requestJson<RevertResponse>(
      `/api/sessions/${encodeURIComponent(sessionId)}/revert/${turn}`,
      {
        method: "POST",
        body: JSON.stringify({ force }),
        timeoutMs: 30_000,
      },
    );
  }

  compactSession(sessionId: string): Promise<{ session: SessionInfo; events?: HarnessEvent[] }> {
    return this.requestJson<{ session: SessionInfo; events?: HarnessEvent[] }>(
      `/api/sessions/${encodeURIComponent(sessionId)}/compact`,
      { method: "POST", timeoutMs: 60_000 },
    );
  }

  resetSession(sessionId: string): Promise<SessionInfo> {
    return this.requestJson<SessionInfo>(
      `/api/sessions/${encodeURIComponent(sessionId)}/reset`,
      { method: "POST" },
    );
  }

  verifySession(
    sessionId: string,
  ): Promise<{ events: HarnessEvent[]; session: SessionInfo }> {
    return this.requestJson<{ events: HarnessEvent[]; session: SessionInfo }>(
      `/api/sessions/${encodeURIComponent(sessionId)}/verify`,
      { method: "POST", body: JSON.stringify({}), timeoutMs: 300_000 },
    );
  }

  clearTodos(sessionId: string): Promise<{ session: SessionInfo; event?: HarnessEvent }> {
    return this.requestJson<{ session: SessionInfo; event?: HarnessEvent }>(
      `/api/sessions/${encodeURIComponent(sessionId)}/todos/clear`,
      { method: "POST" },
    );
  }

  resolveApproval(
    sessionId: string,
    callId: string,
    decision: ApprovalDecision,
  ): Promise<ApprovalSubmitResult> {
    return this.requestJson<ApprovalSubmitResult>(
      `/api/sessions/${encodeURIComponent(sessionId)}/approvals/${encodeURIComponent(callId)}`,
      {
        method: "POST",
        body: JSON.stringify({ decision }),
      },
    );
  }

  resolveProjectLspApproval(
    sessionId: string,
    decision: "approve" | "decline",
    fingerprint?: string,
  ): Promise<SessionInfo> {
    return this.requestJson<SessionInfo>(
      `/api/sessions/${encodeURIComponent(sessionId)}/lsp/project-approval`,
      {
        method: "POST",
        body: JSON.stringify(fingerprint === undefined ? { decision } : { decision, fingerprint }),
      },
    );
  }

  submitHumanInput(
    sessionId: string,
    requestId: string,
    payload: HumanInputSubmitRequest,
  ): Promise<HumanInputSubmitResult> {
    return this.requestJson<HumanInputSubmitResult>(
      `/api/sessions/${encodeURIComponent(sessionId)}/input/${encodeURIComponent(requestId)}`,
      {
        method: "POST",
        body: JSON.stringify(payload),
      },
    );
  }

  queuePrompt(
    sessionId: string,
    prompt: string,
  ): Promise<{ status?: "queued" | "idle"; queue_id?: string; queued: QueuedPrompt[] }> {
    return this.requestJson<{
      status?: "queued" | "idle";
      queue_id?: string;
      queued: QueuedPrompt[];
    }>(`/api/sessions/${encodeURIComponent(sessionId)}/queue`, {
      method: "POST",
      body: JSON.stringify({ prompt }),
    });
  }

  removeQueuedPrompt(
    sessionId: string,
    queueId: string,
  ): Promise<{ queued: QueuedPrompt[] }> {
    return this.requestJson<{ queued: QueuedPrompt[] }>(
      `/api/sessions/${encodeURIComponent(sessionId)}/queue/${encodeURIComponent(queueId)}`,
      { method: "DELETE" },
    );
  }

  updateQueuedPrompt(
    sessionId: string,
    queueId: string,
    patch: { prompt?: string; held?: boolean },
  ): Promise<{ item: QueuedPrompt; queued: QueuedPrompt[] }> {
    return this.requestJson<{ item: QueuedPrompt; queued: QueuedPrompt[] }>(
      `/api/sessions/${encodeURIComponent(sessionId)}/queue/${encodeURIComponent(queueId)}`,
      {
        method: "PATCH",
        body: JSON.stringify(patch),
      },
    );
  }

  reorderQueuedPrompts(
    sessionId: string,
    queueIds: string[],
  ): Promise<{ queued: QueuedPrompt[] }> {
    return this.requestJson<{ queued: QueuedPrompt[] }>(
      `/api/sessions/${encodeURIComponent(sessionId)}/queue/reorder`,
      {
        method: "POST",
        body: JSON.stringify({ queue_ids: queueIds }),
      },
    );
  }

  sendQueuedPromptNow(
    sessionId: string,
    queueId: string,
  ): Promise<{
    status: "steering" | "queued" | "started" | string;
    steer_id?: string;
    queue_id: string;
    queued: QueuedPrompt[];
    pending_steers?: PendingSteer[];
    session?: SessionInfo;
  }> {
    return this.requestJson<{
      status: "steering" | "queued" | "started" | string;
      steer_id?: string;
      queue_id: string;
      queued: QueuedPrompt[];
      pending_steers?: PendingSteer[];
      session?: SessionInfo;
    }>(
      `/api/sessions/${encodeURIComponent(sessionId)}/queue/${encodeURIComponent(queueId)}/send`,
      { method: "POST" },
    );
  }

  listSessionFiles(
    sessionId: string,
    query = "",
    limit = 50,
  ): Promise<{ files: string[]; truncated: boolean }> {
    return this.requestJson<{ files: string[]; truncated: boolean }>(
      `/api/sessions/${encodeURIComponent(sessionId)}/files?q=${encodeURIComponent(query)}&limit=${encodeURIComponent(String(limit))}`,
    );
  }

  steerSession(
    sessionId: string,
    prompt: string,
  ): Promise<{
    status: "steering" | "queued" | "idle" | string;
    steer_id?: string;
    queue_id?: string;
    killed_command?: boolean;
    queued?: QueuedPrompt[];
    pending_steers?: PendingSteer[];
  }> {
    return this.requestJson<{
      status: "steering" | "queued" | "idle" | string;
      steer_id?: string;
      queue_id?: string;
      killed_command?: boolean;
      queued?: QueuedPrompt[];
      pending_steers?: PendingSteer[];
    }>(`/api/sessions/${encodeURIComponent(sessionId)}/steer`, {
      method: "POST",
      body: JSON.stringify({ prompt }),
    });
  }

  interruptSession(
    sessionId: string,
    prompt: string,
  ): Promise<{
    status: "interrupting" | "idle" | string;
    queue_id?: string;
    killed_command?: boolean;
    queued?: QueuedPrompt[];
    returned_steers?: string[];
  }> {
    return this.requestJson<{
      status: "interrupting" | "idle" | string;
      queue_id?: string;
      killed_command?: boolean;
      queued?: QueuedPrompt[];
      returned_steers?: string[];
    }>(`/api/sessions/${encodeURIComponent(sessionId)}/interrupt`, {
      method: "POST",
      body: JSON.stringify({ prompt }),
    });
  }

  cancelSession(sessionId: string): Promise<{
    status: string;
    killed_command?: boolean;
    queued?: QueuedPrompt[];
    pending_steers?: PendingSteer[];
    returned_messages?: string[];
  }> {
    return this.requestJson<{
      status: string;
      killed_command?: boolean;
      queued?: QueuedPrompt[];
      pending_steers?: PendingSteer[];
      returned_messages?: string[];
    }>(`/api/sessions/${encodeURIComponent(sessionId)}/cancel`, { method: "POST" });
  }

  /**
   * Stream a turn over Server-Sent Events (`POST /api/sessions/{id}/turns`).
   * Requests live events (`include_live: true`, F237); older Mel servers ignore the field.
   */
  async streamTurn(
    sessionId: string,
    prompt: string,
    onEvent: (event: HarnessEvent) => void,
    signal?: AbortSignal,
  ): Promise<void> {
    const resp = await this.fetchImpl(
      `${this.baseUrl}/api/sessions/${encodeURIComponent(sessionId)}/turns`,
      {
        method: "POST",
        headers: this.headers({
          "Content-Type": "application/json",
          Accept: "text/event-stream",
        }),
        body: JSON.stringify({ prompt, include_live: true }),
        signal,
      },
    );
    await this.consumeSseResponse(resp, onEvent);
  }

  /**
   * Follow live events for an active server-owned turn starting after ``afterSeq``
   * (`GET /api/sessions/{id}/stream?after_seq=...&live=true`) (F146, F237).
   * Older Mel servers ignore the `live` query parameter.
   */
  async streamSessionEvents(
    sessionId: string,
    afterSeq: number,
    onEvent: (event: HarnessEvent) => void,
    signal?: AbortSignal,
  ): Promise<void> {
    const safeSeq = Math.max(0, Math.floor(afterSeq));
    const resp = await this.fetchImpl(
      `${this.baseUrl}/api/sessions/${encodeURIComponent(sessionId)}/stream?after_seq=${safeSeq}&live=true`,
      {
        method: "GET",
        headers: this.headers({
          Accept: "text/event-stream",
        }),
        signal,
      },
    );
    await this.consumeSseResponse(resp, onEvent);
  }

  private async consumeSseResponse(
    resp: Response,
    onEvent: (event: HarnessEvent) => void,
  ): Promise<void> {
    if (!resp.ok) {
      let detail = resp.statusText || `HTTP ${resp.status}`;
      try {
        const parsed = (await resp.json()) as { detail?: unknown };
        if (typeof parsed.detail === "string" && parsed.detail) {
          detail = parsed.detail;
        }
      } catch {
        // ignore
      }
      throw new MelApiError(resp.status, detail);
    }
    if (!resp.body) {
      return;
    }

    const reader = resp.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buffer = "";

    const flushFrame = (frame: string) => {
      const dataLines: string[] = [];
      for (const rawLine of frame.split(/\r?\n/)) {
        if (rawLine.startsWith("data:")) {
          dataLines.push(rawLine.slice(5).trimStart());
        }
      }
      if (dataLines.length === 0) return;
      const payload = dataLines.join("\n").trim();
      if (!payload) return;
      try {
        const parsed = JSON.parse(payload) as HarnessEvent;
        if (parsed && typeof parsed.event_type === "string") {
          onEvent(parsed);
        }
      } catch {
        // Skip malformed SSE frame
      }
    };

    try {
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        let boundary = buffer.indexOf("\n\n");
        while (boundary !== -1) {
          const frame = buffer.slice(0, boundary);
          buffer = buffer.slice(boundary + 2);
          flushFrame(frame);
          boundary = buffer.indexOf("\n\n");
        }
      }
      buffer += decoder.decode();
      if (buffer.trim()) {
        flushFrame(buffer);
      }
    } finally {
      reader.releaseLock();
    }
  }
}
