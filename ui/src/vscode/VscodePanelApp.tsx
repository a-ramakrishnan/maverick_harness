import {
  AlertTriangle,
  CheckCircle2,
  ClipboardList,
  Eraser,
  ListTodo,
  Loader2,
  Lock,
  Package,
  Plus,
  RefreshCw,
  ScrollText,
} from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";

import type { PermissionMode } from "@/api/client";
import { ApprovalQueue } from "@/components/chat/ApprovalBanner";
import { Composer, type QueueEditDraft } from "@/components/chat/Composer";
import { InteractionCard } from "@/components/chat/InteractionCard";
import {
  LiveAnswerCard,
  LiveThinkingBox,
  RunningTurnTimer,
  TurnGroupView,
} from "@/components/chat/Timeline";
import { MonoSelect, type MonoOption } from "@/components/common/MonoSelect";
import { StatusDot, Tag } from "@/components/common/Tag";
import { Button } from "@/components/ui/button";
import { PERMISSION_MODE_META, resolvePermissionMode } from "@/lib/harness/approval";
import { formatTokens } from "@/lib/harness/format";
import { appendLiveOutputRaw } from "@/lib/harness/liveOutput";
import { AGENTS } from "@/lib/harness/models";
import {
  activeTurnMetrics,
  pendingApprovals as findPendingApprovals,
  pendingQuestion as findPendingQuestion,
  pendingSteersFromEvents,
  prependReturnedMessages,
} from "@/lib/harness/timeline";
import { buildChatTurns, readKeepStepsOpen, writeKeepStepsOpen } from "@/lib/harness/turns";
import { formatCacheHitPct, sumUsage } from "@/lib/harness/usage";
import { useTimelineAutoScroll } from "@/lib/harness/useTimelineAutoScroll";
import {
  getVsCodeApi,
  type ExtensionToWebviewMessage,
  type LiveTurnState,
  type LiveTurnUpdate,
  type PanelSnapshot,
  type VsCodeApi,
} from "@/vscode/protocol";

function applyLiveTurnUpdate(
  prev: LiveTurnState | null,
  update: LiveTurnUpdate,
): LiveTurnState | null {
  if (
    !prev &&
    update.textReset &&
    !update.stage &&
    !update.textDelta &&
    update.textSnapshot === undefined &&
    !update.thinkingDelta &&
    update.thinkingSnapshot === undefined &&
    !update.toolOutputs
  ) {
    return null;
  }
  if (
    !prev &&
    update.thinkingReset &&
    !update.stage &&
    !update.textDelta &&
    update.textSnapshot === undefined &&
    !update.thinkingDelta &&
    update.thinkingSnapshot === undefined &&
    !update.toolOutputs
  ) {
    return null;
  }
  const defaultStage =
    update.stage ??
    prev?.stage ??
    (update.toolOutputs
      ? "running_step"
      : update.thinkingDelta || update.thinkingSnapshot !== undefined
        ? "thinking"
        : "writing");

  let nextToolName = prev?.toolName;
  if (update.clearToolName) {
    nextToolName = undefined;
  } else if (update.toolName !== undefined) {
    nextToolName = update.toolName;
  } else if (!nextToolName && update.toolOutputs) {
    nextToolName = "run_bash";
  }

  let nextText = update.textReset ? "" : (prev?.text ?? "");
  if (update.textSnapshot !== undefined) {
    nextText = update.textSnapshot;
  } else if (update.textDelta) {
    nextText = `${nextText}${update.textDelta}`;
  }

  let nextThinking = update.thinkingReset ? "" : (prev?.thinking ?? "");
  if (update.thinkingSnapshot !== undefined) {
    nextThinking = update.thinkingSnapshot;
  } else if (update.thinkingDelta) {
    nextThinking = `${nextThinking}${update.thinkingDelta}`;
  }

  let nextToolOutputs = prev?.toolOutputs ?? {};
  if (update.toolOutputs) {
    const outputMap = new Map<string, string>(Object.entries(nextToolOutputs));
    for (const [callId, entry] of Object.entries(update.toolOutputs)) {
      if (callId === "__proto__" || callId === "constructor" || callId === "prototype") {
        continue;
      }
      outputMap.set(
        callId,
        appendLiveOutputRaw(outputMap.get(callId), entry.text, Boolean(entry.snapshot)),
      );
    }
    nextToolOutputs = Object.fromEntries(outputMap);
  }

  const nextRequestIndex =
    update.requestIndex !== undefined ? update.requestIndex : prev?.requestIndex;

  return {
    stage: defaultStage,
    ...(nextToolName ? { toolName: nextToolName } : {}),
    stageSinceMs: update.stageSinceMs ?? prev?.stageSinceMs ?? Date.now(),
    ...(nextRequestIndex !== undefined ? { requestIndex: nextRequestIndex } : {}),
    text: nextText,
    thinking: nextThinking,
    toolOutputs: nextToolOutputs,
  };
}

const INITIAL_SNAPSHOT: PanelSnapshot = {
  serverState: "starting",
  serverError: null,
  serverVersion: null,
  attachMode: false,
  workspaceRoot: null,
  sessions: [],
  activeSessionId: null,
  activeSession: null,
  readOnly: false,
  readOnlyReason: null,
  events: [],
  thinking: [],
  liveTurnState: null,
  streaming: false,
  reconnecting: false,
  reconnectingHasActiveTask: false,
  models: [],
  unavailableProviders: {},
  roles: [],
  workers: [],
  allowApiAutoApprove: false,
  serverCapabilities: {
    interaction: false,
    plan_mode: false,
    sleep: false,
    steer: false,
    interrupt: false,
  },
  pendingApproval: null,
  pendingApprovals: [],
  pendingQuestion: null,
  notice: null,
};

function formatUsd(val: number | null | undefined): string {
  if (val === null || val === undefined) return "–";
  if (val === 0) return "$0.00";
  if (val < 0.01) return `$${val.toFixed(4)}`;
  return `$${val.toFixed(2)}`;
}

export function VscodePanelApp({
  vscodeApi,
  initialSnapshot,
}: {
  vscodeApi?: VsCodeApi | undefined;
  initialSnapshot?: PanelSnapshot | undefined;
} = {}) {
  const api = useMemo(() => vscodeApi ?? getVsCodeApi(), [vscodeApi]);
  const [snapshot, setSnapshot] = useState<PanelSnapshot>(initialSnapshot ?? INITIAL_SNAPSHOT);
  const [liveState, setLiveState] = useState<LiveTurnState | null>(
    (initialSnapshot ?? INITIAL_SNAPSHOT).liveTurnState ?? null,
  );
  const [drafts, setDrafts] = useState<Map<string, string>>(() => new Map());
  const [queueEdits, setQueueEdits] = useState<Map<string, QueueEditDraft | null>>(() => new Map());
  const [focusTick, setFocusTick] = useState(0);
  const [bannerError, setBannerError] = useState<string | null>(null);
  const [awaitingStreamCloseAfterReply, setAwaitingStreamCloseAfterReply] = useState(false);
  const approvalFocusRef = useRef<(() => boolean) | null>(null);
  const [keepStepsOpen, setKeepStepsOpen] = useState<boolean>(() => readKeepStepsOpen());
  const toggleKeepStepsOpen = () => {
    setKeepStepsOpen((prev) => {
      const next = !prev;
      writeKeepStepsOpen(next);
      return next;
    });
  };
  const consumedRestoreTokensRef = useRef<Set<string>>(new Set());
  const pendingRestoresRef = useRef<Map<string, string[]>>(new Map());
  const fileListReqIdRef = useRef(0);
  const pendingFileRequestsRef = useRef<
    Map<number, (res: { files: string[]; truncated: boolean }) => void>
  >(new Map());
  const queueEditReqIdRef = useRef(0);
  const pendingQueueEditRequestsRef = useRef<Map<number, (ok: boolean) => void>>(new Map());
  const activeSessionIdRef = useRef<string | null>(
    (initialSnapshot ?? INITIAL_SNAPSHOT).activeSessionId,
  );
  activeSessionIdRef.current = snapshot.activeSessionId;

  useEffect(() => {
    const sid = snapshot.activeSessionId;
    if (!sid) return;
    const stashed = pendingRestoresRef.current.get(sid);
    if (!stashed || stashed.length === 0) return;
    pendingRestoresRef.current.delete(sid);
    setDrafts((prev) => {
      const next = new Map(prev);
      next.set(sid, prependReturnedMessages(stashed, prev.get(sid) ?? ""));
      return next;
    });
    setFocusTick((t) => t + 1);
  }, [snapshot.activeSessionId]);

  useEffect(() => {
    const onMessage = (event: MessageEvent<ExtensionToWebviewMessage>) => {
      const msg = event.data;
      if (!msg || typeof msg !== "object") return;
      if (msg.type === "state") {
        const sessionChanged = msg.snapshot.activeSessionId !== activeSessionIdRef.current;
        setSnapshot(msg.snapshot);
        setLiveState(msg.snapshot.liveTurnState ?? null);
        if (!msg.snapshot.streaming || sessionChanged || msg.snapshot.liveTurnState) {
          setAwaitingStreamCloseAfterReply(false);
        }
        setBannerError(null);
      } else if (msg.type === "liveState") {
        if (msg.sessionId !== activeSessionIdRef.current) return;
        setLiveState(msg.live);
        if (msg.live) {
          setAwaitingStreamCloseAfterReply(false);
        }
      } else if (msg.type === "liveUpdate") {
        if (msg.sessionId !== activeSessionIdRef.current) return;
        setLiveState((prev) => applyLiveTurnUpdate(prev, msg.update));
        setAwaitingStreamCloseAfterReply(false);
      } else if (msg.type === "thinking") {
        if (msg.sessionId !== activeSessionIdRef.current) return;
        setLiveState((prev) => (prev ? { ...prev, thinking: "" } : null));
        setSnapshot((prev) => {
          if (prev.activeSessionId !== msg.sessionId) return prev;
          const existing = prev.thinking ?? [];
          if (existing.some((item) => item.id === msg.entry.id)) return prev;
          return { ...prev, thinking: [...existing, msg.entry] };
        });
      } else if (msg.type === "restoreInput") {
        if (consumedRestoreTokensRef.current.has(msg.token)) return;
        consumedRestoreTokensRef.current.add(msg.token);
        if (msg.sessionId !== activeSessionIdRef.current) {
          const prev = pendingRestoresRef.current.get(msg.sessionId) ?? [];
          pendingRestoresRef.current.set(msg.sessionId, [...prev, ...msg.messages]);
          return;
        }
        setDrafts((prev) => {
          const next = new Map(prev);
          next.set(
            msg.sessionId,
            prependReturnedMessages(msg.messages, prev.get(msg.sessionId) ?? ""),
          );
          return next;
        });
        setFocusTick((t) => t + 1);
      } else if (msg.type === "event") {
        if (msg.sessionId !== activeSessionIdRef.current) return;
        if (
          msg.event.event_type === "AssistantReply" ||
          msg.event.event_type === "RunError" ||
          msg.event.event_type === "TurnStopped"
        ) {
          setLiveState(null);
          const continueTurn =
            msg.event.event_type === "TurnStopped" &&
            (msg.event.reason === "steered" || msg.event.reason === "interrupted");
          if (!continueTurn) {
            setAwaitingStreamCloseAfterReply(true);
          }
        } else if (
          msg.event.event_type === "TurnStarted" ||
          msg.event.event_type === "VerifyStarted" ||
          msg.event.event_type === "ToolCallStarted" ||
          msg.event.event_type === "ApprovalRequired" ||
          msg.event.event_type === "QuestionAsked"
        ) {
          setAwaitingStreamCloseAfterReply(false);
        } else if (msg.event.event_type === "AssistantNote") {
          setLiveState((prev) => (prev && prev.text ? { ...prev, text: "" } : prev));
        } else if (msg.event.event_type === "ToolCallFinished" && msg.event.tool_call_id) {
          const cid = msg.event.tool_call_id;
          setLiveState((prev) => {
            if (!prev?.toolOutputs) return prev;
            const outputMap = new Map<string, string>(Object.entries(prev.toolOutputs));
            if (!outputMap.delete(cid)) return prev;
            return { ...prev, toolOutputs: Object.fromEntries(outputMap) };
          });
        }
        setSnapshot((prev) => {
          if (prev.activeSessionId !== msg.sessionId) return prev;
          const nextEvents = [...prev.events, msg.event];
          const prevQueue =
            prev.pendingApprovals !== undefined
              ? prev.pendingApprovals
              : prev.pendingApproval
                ? [prev.pendingApproval]
                : findPendingApprovals(
                    prev.events,
                    prev.streaming ? "running" : prev.activeSession?.status,
                  );
          let nextPendingApprovals = prevQueue;
          if (msg.event.event_type === "ApprovalRequired") {
            const reqEv = msg.event;
            if (!prevQueue.some((a) => a.call_id === reqEv.call_id)) {
              nextPendingApprovals = [...prevQueue, reqEv];
            }
          } else if (msg.event.event_type === "ApprovalResolved") {
            const resolvedId = msg.event.call_id;
            nextPendingApprovals = prevQueue.filter((a) => a.call_id !== resolvedId);
          } else if (
            msg.event.event_type === "TurnStopped" ||
            msg.event.event_type === "RunError" ||
            msg.event.event_type === "AssistantReply"
          ) {
            nextPendingApprovals = [];
          }
          let nextSession = prev.activeSession;
          if (nextSession) {
            if (msg.event.event_type === "ApprovalRequired") {
              nextSession = { ...nextSession, status: "awaiting_approval" };
            } else if (msg.event.event_type === "ApprovalResolved") {
              nextSession = {
                ...nextSession,
                status: nextPendingApprovals.length > 0 ? "awaiting_approval" : "running",
              };
            } else if (msg.event.event_type === "QuestionAsked") {
              nextSession = { ...nextSession, status: "awaiting_input" };
            } else if (msg.event.event_type === "QuestionAnswered") {
              nextSession = { ...nextSession, status: "running" };
            } else if (msg.event.event_type === "QuestionExpired") {
              nextSession = { ...nextSession, status: "idle" };
            } else if (msg.event.event_type === "PlanModeChanged") {
              nextSession = {
                ...nextSession,
                plan_mode: msg.event.active,
                permission_mode: msg.event.permission_mode ?? nextSession.permission_mode,
              };
            } else if (msg.event.event_type === "SteerQueued") {
              const steerEv = msg.event;
              const existing = nextSession.pending_steers ?? [];
              if (!existing.some((s) => s.steer_id === steerEv.steer_id)) {
                nextSession = {
                  ...nextSession,
                  pending_steers: [...existing, { steer_id: steerEv.steer_id, text: steerEv.text }],
                };
              }
            } else if (msg.event.event_type === "SteerDelivered") {
              const steerEv = msg.event;
              nextSession = {
                ...nextSession,
                pending_steers: (nextSession.pending_steers ?? []).filter(
                  (s) => s.steer_id !== steerEv.steer_id,
                ),
              };
            } else if (msg.event.event_type === "TurnStopped") {
              nextSession = {
                ...nextSession,
                status:
                  msg.event.reason === "steered" || msg.event.reason === "interrupted"
                    ? "running"
                    : "idle",
                pending_steers: [],
              };
            } else if (msg.event.event_type === "VerifyStarted") {
              nextSession = { ...nextSession, status: "running" };
            } else if (
              msg.event.event_type === "AssistantReply" ||
              msg.event.event_type === "RunError"
            ) {
              const hasQueued = (nextSession.queued_prompts?.length ?? 0) > 0;
              nextSession = {
                ...nextSession,
                status:
                  msg.event.event_type === "RunError"
                    ? "error"
                    : hasQueued
                      ? nextSession.status
                      : "idle",
                pending_steers: [],
              };
            }
          }
          return {
            ...prev,
            activeSession: nextSession,
            events: nextEvents,
            pendingApprovals: nextPendingApprovals,
            pendingApproval: nextPendingApprovals[0] ?? null,
            pendingQuestion:
              msg.event.event_type === "QuestionAsked"
                ? msg.event
                : msg.event.event_type === "QuestionAnswered" ||
                    msg.event.event_type === "QuestionExpired"
                  ? null
                  : (prev.pendingQuestion ?? null),
          };
        });
      } else if (msg.type === "fileList") {
        if (
          typeof msg.requestId === "number" &&
          pendingFileRequestsRef.current.has(msg.requestId)
        ) {
          const resolver = pendingFileRequestsRef.current.get(msg.requestId);
          pendingFileRequestsRef.current.delete(msg.requestId);
          if (typeof resolver === "function") {
            const safeFiles = Array.isArray(msg.files)
              ? msg.files.filter((f): f is string => typeof f === "string")
              : [];
            resolver({ files: safeFiles, truncated: Boolean(msg.truncated) });
          }
        }
      } else if (msg.type === "queueEditResult") {
        if (
          typeof msg.requestId === "number" &&
          pendingQueueEditRequestsRef.current.has(msg.requestId)
        ) {
          const resolver = pendingQueueEditRequestsRef.current.get(msg.requestId);
          pendingQueueEditRequestsRef.current.delete(msg.requestId);
          if (typeof resolver === "function") {
            resolver(Boolean(msg.ok));
          }
        }
      } else if (msg.type === "error") {
        setBannerError(msg.message);
      }
    };
    window.addEventListener("message", onMessage);
    api.postMessage({ type: "ready" });
    return () => window.removeEventListener("message", onMessage);
  }, [api]);

  const session = snapshot.activeSession;
  const events = snapshot.events;
  const thinking = useMemo(() => snapshot.thinking ?? [], [snapshot.thinking]);
  const busy =
    snapshot.streaming ||
    Boolean(snapshot.reconnecting) ||
    session?.status === "running" ||
    session?.status === "awaiting_approval" ||
    session?.status === "awaiting_input";

  const turns = useMemo(() => buildChatTurns(events, { busy, thinking }), [events, busy, thinking]);
  const hasActiveTurnInList = useMemo(() => turns.some((t) => t.inProgress), [turns]);
  const hasAnySteps = useMemo(() => turns.some((t) => t.stepRows.length > 0), [turns]);
  const handleRevert = useCallback(
    (turn: number) => api.postMessage({ type: "revertTurn", turn }),
    [api],
  );
  const usage = useMemo(() => sumUsage(events), [events]);
  const liveTurn = useMemo(() => activeTurnMetrics(events), [events]);
  const hasPendingVerify = useMemo(() => {
    for (let i = events.length - 1; i >= 0; i--) {
      const ev = events[i];
      if (!ev) continue;
      if (ev.event_type === "VerifyStarted") return true;
      if (
        ev.event_type === "VerifyFinished" ||
        ev.event_type === "AssistantReply" ||
        ev.event_type === "TurnStopped" ||
        ev.event_type === "RunError"
      ) {
        return false;
      }
    }
    return false;
  }, [events]);
  const hasQueuedFollowup = (session?.queued_prompts?.length ?? 0) > 0;
  const lastTurnEndedWithReply = useMemo(() => {
    for (let i = events.length - 1; i >= 0; i--) {
      const ev = events[i];
      if (!ev) continue;
      if (ev.event_type === "AssistantReply" || ev.event_type === "RunError") return true;
      if (ev.event_type === "TurnStopped") {
        return ev.reason !== "steered" && ev.reason !== "interrupted";
      }
      if (ev.event_type === "TurnStarted" || ev.event_type === "VerifyStarted") return false;
    }
    return false;
  }, [events]);
  // F253: hide the status line once the final answer of the turn has arrived,
  // unless the turn continues (verify running, live update active, or queued message).
  const suppressStatusAfterReply =
    awaitingStreamCloseAfterReply || (lastTurnEndedWithReply && session?.status === "idle");
  const showRunningTimer =
    busy &&
    (!suppressStatusAfterReply || Boolean(liveState) || hasQueuedFollowup || hasPendingVerify);
  const approvals = useMemo(() => {
    const fromEvents = session
      ? findPendingApprovals(
          events,
          snapshot.streaming || snapshot.reconnecting ? "running" : session.status,
        )
      : [];
    if (snapshot.pendingApprovals !== undefined) {
      return snapshot.pendingApprovals.length > 0 ? snapshot.pendingApprovals : fromEvents;
    }
    if (fromEvents.length > 0) return fromEvents;
    return snapshot.pendingApproval ? [snapshot.pendingApproval] : [];
  }, [
    snapshot.pendingApprovals,
    snapshot.pendingApproval,
    events,
    session,
    snapshot.streaming,
    snapshot.reconnecting,
  ]);
  const approval = approvals[0] ?? null;
  const openQuestion = useMemo(
    () =>
      snapshot.pendingQuestion ?? (session ? findPendingQuestion(events, session.status) : null),
    [snapshot.pendingQuestion, events, session],
  );
  const waitingSteers = useMemo(
    () =>
      session
        ? pendingSteersFromEvents(
            events,
            snapshot.streaming ? "running" : session.status,
            session.pending_steers,
          )
        : [],
    [events, session, snapshot.streaming],
  );
  const todos = useMemo(() => {
    for (let i = events.length - 1; i >= 0; i--) {
      const ev = events[i];
      if (ev && ev.event_type === "TodoUpdated") return ev.items;
    }
    return session?.todos ?? [];
  }, [events, session?.todos]);

  const eventsLoaded = Boolean(session && (events.length > 0 || session.turns === 0));
  const lastEvent = events[events.length - 1];
  const lastEventKey = lastEvent
    ? `${lastEvent.event_type}:${"seq" in lastEvent ? String(lastEvent.seq ?? "") : ""}:${lastEvent.ts ?? ""}`
    : "";
  const liveToolOutputLen = useMemo(
    () => Object.values(liveState?.toolOutputs ?? {}).reduce((sum, text) => sum + text.length, 0),
    [liveState?.toolOutputs],
  );
  const {
    containerRef: timelineRef,
    handleScroll: handleTimelineScroll,
    jumpToBottom,
  } = useTimelineAutoScroll<HTMLElement>({
    sessionId: session?.session_id,
    eventsLoaded,
    contentKey: `${events.length}:${thinking.length}:${turns.length}:${lastEventKey}`,
    extraFollowKey: `${approval?.call_id ?? ""}:${openQuestion?.request_id ?? ""}:${snapshot.streaming ? "1" : "0"}:${session?.status ?? ""}:${liveState?.stage ?? ""}:${liveState?.text?.length ?? 0}:${liveState?.thinking?.length ?? 0}:${liveToolOutputLen}`,
  });

  const sessionOptions: MonoOption[] = useMemo(() => {
    return snapshot.sessions.map((s) => ({
      value: s.session_id,
      label: s.locked_by_other ? `🔒 ${s.title}` : s.title,
      description: `${s.agent_name} · ${s.turns}t`,
      title: s.locked_by_other
        ? `${s.title} (open in another window — read-only)`
        : `${s.title} (${s.model_spec})`,
    }));
  }, [snapshot.sessions]);

  const agentOptions: MonoOption[] = useMemo(() => {
    if (snapshot.workers.length > 0) {
      return snapshot.workers.map((w) => ({
        value: w.name,
        label: w.name,
        description: w.description || w.source,
      }));
    }
    return AGENTS.map((a) => ({ value: a.name, description: a.description }));
  }, [snapshot.workers]);

  const modelOptions: MonoOption[] = useMemo(() => {
    const base =
      session?.model_spec && !snapshot.models.includes(session.model_spec)
        ? [session.model_spec, ...snapshot.models]
        : snapshot.models;
    const opts: MonoOption[] = base.map((value) => ({ value }));
    for (const [provider, reason] of Object.entries(snapshot.unavailableProviders)) {
      opts.push({
        value: `__unavailable__${provider}`,
        label: `${provider} (unavailable)`,
        description: reason,
        title: `${provider}: ${reason}`,
        disabled: true,
      });
    }
    return opts;
  }, [session?.model_spec, snapshot.models, snapshot.unavailableProviders]);

  const permissionOptions: MonoOption[] = useMemo(
    () =>
      (
        ["supervised", "auto_edits", "full_access"] as const satisfies readonly PermissionMode[]
      ).map((mode) => ({
        value: mode,
        label: PERMISSION_MODE_META[mode].label,
        description:
          mode === "full_access" && !snapshot.allowApiAutoApprove
            ? "Enable mel.allowApiAutoApprove"
            : PERMISSION_MODE_META[mode].description,
        disabled: mode === "full_access" && !snapshot.allowApiAutoApprove,
      })),
    [snapshot.allowApiAutoApprove],
  );

  const draftKey = snapshot.activeSessionId ?? "__none__";
  const draft = drafts.get(draftKey) ?? "";
  const setDraft = (value: string) =>
    setDrafts((prev) => {
      const next = new Map(prev);
      next.set(draftKey, value);
      return next;
    });
  const currentPermMode = session ? resolvePermissionMode(session) : "supervised";
  const planModeSupported = Boolean(snapshot.serverCapabilities?.plan_mode);
  const interactionSupported = snapshot.serverCapabilities?.interaction !== false;
  const supportsSteer = Boolean(snapshot.serverCapabilities?.steer);
  const supportsInterrupt = Boolean(snapshot.serverCapabilities?.interrupt);

  const send = () => {
    const trimmed = draft.trim();
    if (!trimmed || snapshot.readOnly || snapshot.serverState !== "ready") return;
    setAwaitingStreamCloseAfterReply(false);
    jumpToBottom();
    api.postMessage({ type: "sendPrompt", prompt: trimmed });
    setDraft("");
  };

  const queue = () => {
    const trimmed = draft.trim();
    if (!trimmed || snapshot.readOnly) return;
    jumpToBottom();
    api.postMessage({ type: "queuePrompt", prompt: trimmed });
    setDraft("");
  };

  const steer = () => {
    const trimmed = draft.trim();
    if (!trimmed || snapshot.readOnly) return;
    setAwaitingStreamCloseAfterReply(false);
    jumpToBottom();
    api.postMessage({ type: "steerPrompt", prompt: trimmed });
    setDraft("");
  };

  const interrupt = () => {
    const trimmed = draft.trim();
    if (!trimmed || snapshot.readOnly) return;
    setAwaitingStreamCloseAfterReply(false);
    jumpToBottom();
    api.postMessage({ type: "interruptPrompt", prompt: trimmed });
    setDraft("");
  };

  const listFiles = useCallback(
    (query: string): Promise<{ files: string[]; truncated: boolean }> => {
      const requestId = ++fileListReqIdRef.current;
      return new Promise((resolve) => {
        pendingFileRequestsRef.current.set(requestId, resolve);
        api.postMessage({ type: "listFiles", requestId, query });
      });
    },
    [api],
  );

  const checkpoints = new Set(session?.checkpoints ?? []);

  return (
    <div className="flex h-full flex-col bg-background text-foreground">
      {/* Top session bar */}
      <header className="shrink-0 space-y-2 border-b border-border/80 bg-card px-3 py-2.5">
        <div className="flex items-center gap-1.5">
          <div className="min-w-0 flex-1">
            {sessionOptions.length > 0 && session ? (
              <MonoSelect
                label="Session"
                value={session.session_id}
                options={sessionOptions}
                onChange={(sid) => api.postMessage({ type: "selectSession", sessionId: sid })}
                className="h-8 w-full"
              />
            ) : (
              <span className="text-xs font-medium text-muted-foreground">
                {snapshot.serverState === "ready" ? "No sessions for this folder" : "Mel Harness"}
              </span>
            )}
          </div>
          <Button
            type="button"
            variant="outline"
            size="icon"
            className="size-8 shrink-0"
            title="New session"
            aria-label="New session"
            disabled={snapshot.serverState !== "ready"}
            onClick={() => api.postMessage({ type: "createSession" })}
          >
            <Plus className="size-3.5" />
          </Button>
          <Button
            type="button"
            variant="ghost"
            size="icon"
            className="size-8 shrink-0 text-muted-foreground"
            title="Refresh"
            aria-label="Refresh"
            onClick={() => api.postMessage({ type: "refresh" })}
          >
            <RefreshCw className="size-3.5" />
          </Button>
        </div>

        {/* Pickers when a session is open */}
        {session && (
          <div className="space-y-1.5">
            <div className="grid grid-cols-2 gap-1.5">
              <div className={snapshot.readOnly ? "pointer-events-none opacity-60" : ""}>
                <MonoSelect
                  label="Agent"
                  value={session.agent_name}
                  options={agentOptions}
                  onChange={(v) => api.postMessage({ type: "setAgent", agent_name: v })}
                  className="h-7 w-full text-xs"
                />
              </div>
              <div className={snapshot.readOnly ? "pointer-events-none opacity-60" : ""}>
                <MonoSelect
                  label="Permission mode"
                  value={currentPermMode}
                  options={permissionOptions}
                  onChange={(v) =>
                    api.postMessage({
                      type: "setPermissionMode",
                      permission_mode: v as PermissionMode,
                    })
                  }
                  className="h-7 w-full text-xs"
                />
              </div>
            </div>
            <div className={snapshot.readOnly ? "pointer-events-none opacity-60" : ""}>
              <MonoSelect
                label="Model"
                value={session.pending_model_spec || session.model_spec}
                options={modelOptions}
                onChange={(v) => api.postMessage({ type: "setModel", model_spec: v })}
                className="h-7 w-full text-xs"
              />
              {session.pending_model_spec && (
                <p className="mt-0.5 text-xs text-info">
                  Using {session.pending_model_spec} from the next message
                </p>
              )}
            </div>

            {/* Compact usage, budget & context strip */}
            <div className="flex flex-wrap items-center gap-1.5 pt-0.5 font-mono text-xs text-muted-foreground">
              <StatusDot status={session.status} />
              {session.plan_mode && <Tag tone="pinned">planning</Tag>}
              <span>{session.turns}t</span>
              <span>·</span>
              <span className="text-foreground">{formatTokens(usage.input_tokens)}</span>in
              <span>·</span>
              <span className="text-success">
                {formatCacheHitPct(usage.input_tokens, usage.cache_read_tokens, {
                  cacheWriteTokens: usage.cache_write_tokens,
                  modelSpec: session.model_spec,
                })}
              </span>
              {session.context_tokens !== undefined && session.context_window ? (
                <>
                  <span>·</span>
                  <span title="Context usage">
                    ctx {Math.round((session.context_tokens / session.context_window) * 100)}%
                  </span>
                </>
              ) : null}
              {session.budget && (
                <>
                  <span>·</span>
                  <span aria-label="Budget summary" className="inline-flex items-center gap-1">
                    {session.budget.session_cost_usd !== null ||
                    session.budget.turn_cost_usd !== null ? (
                      <span className="text-foreground">
                        {formatUsd(session.budget.turn_cost_usd)} /{" "}
                        {formatUsd(session.budget.session_cost_usd)}
                      </span>
                    ) : (
                      <span className="text-foreground">
                        {formatTokens(session.budget.session_tokens)} tok
                      </span>
                    )}
                    {session.budget.progress_ratio !== null && (
                      <span
                        role="progressbar"
                        aria-label="Budget progress"
                        aria-valuemin={0}
                        aria-valuemax={100}
                        aria-valuenow={Math.min(
                          100,
                          Math.round(session.budget.progress_ratio * 100),
                        )}
                        title={session.budget.progress_label ?? "Budget usage"}
                        className="inline-block h-1.5 w-12 overflow-hidden rounded-full bg-muted"
                      >
                        <span
                          className={`block h-full ${
                            session.budget.progress_ratio >= 1
                              ? "bg-destructive"
                              : session.budget.progress_ratio >= 0.8
                                ? "bg-warning"
                                : "bg-primary"
                          }`}
                          style={{
                            width: `${Math.min(100, Math.max(4, Math.round(session.budget.progress_ratio * 100)))}%`,
                          }}
                        />
                      </span>
                    )}
                  </span>
                </>
              )}
              <div className="ml-auto flex items-center gap-0.5">
                {planModeSupported && (
                  <Button
                    type="button"
                    variant={session.plan_mode ? "secondary" : "ghost"}
                    size="icon"
                    className={
                      session.plan_mode ? "size-6 text-pinned" : "size-6 text-muted-foreground"
                    }
                    title={session.plan_mode ? "Turn off plan mode" : "Turn on plan mode"}
                    aria-label="Plan mode"
                    aria-pressed={Boolean(session.plan_mode)}
                    disabled={busy || snapshot.readOnly}
                    onClick={() =>
                      api.postMessage({ type: "setPlanMode", plan_mode: !session.plan_mode })
                    }
                  >
                    <ClipboardList className="size-3" />
                  </Button>
                )}
                <Button
                  type="button"
                  variant="ghost"
                  size="icon"
                  className="size-6 text-muted-foreground"
                  title="Run verify now"
                  aria-label="Verify"
                  disabled={busy || snapshot.readOnly}
                  onClick={() => api.postMessage({ type: "verifyNow" })}
                >
                  <CheckCircle2 className="size-3" />
                </Button>
                <Button
                  type="button"
                  variant="ghost"
                  size="icon"
                  className="size-6 text-muted-foreground"
                  title="Compact context"
                  aria-label="Compact"
                  disabled={busy || snapshot.readOnly || events.length === 0}
                  onClick={() => api.postMessage({ type: "compact" })}
                >
                  <Package className="size-3" />
                </Button>
                <Button
                  type="button"
                  variant="ghost"
                  size="icon"
                  className="size-6 text-muted-foreground"
                  title="Clear conversation"
                  aria-label="Clear"
                  disabled={busy || snapshot.readOnly || events.length === 0}
                  onClick={() => api.postMessage({ type: "clearTimeline" })}
                >
                  <Eraser className="size-3" />
                </Button>
              </div>
            </div>
          </div>
        )}
      </header>

      {/* Server status / read-only / error banners */}
      {snapshot.serverState !== "ready" && (
        <div
          role="status"
          className="shrink-0 border-b border-border bg-muted/60 px-3 py-2 text-xs"
        >
          <div className="flex items-center gap-2">
            {snapshot.serverState === "starting" || snapshot.serverState === "restarting" ? (
              <Loader2 className="size-3.5 shrink-0 animate-spin text-info" />
            ) : (
              <AlertTriangle className="size-3.5 shrink-0 text-warning" />
            )}
            <span className="min-w-0 flex-1">
              {snapshot.serverError ??
                (snapshot.serverState === "starting"
                  ? "Starting Mel server…"
                  : snapshot.serverState === "restarting"
                    ? "Reconnecting to Mel server…"
                    : "Mel server is stopped.")}
            </span>
          </div>
          <div className="mt-1.5 flex items-center gap-1.5">
            <Button
              type="button"
              size="sm"
              variant="outline"
              className="h-6 px-2 text-xs"
              onClick={() => api.postMessage({ type: "restartServer" })}
            >
              Restart server
            </Button>
            <Button
              type="button"
              size="sm"
              variant="ghost"
              className="h-6 gap-1 px-2 text-xs"
              onClick={() => api.postMessage({ type: "showLogs" })}
            >
              <ScrollText className="size-3" /> Logs
            </Button>
          </div>
        </div>
      )}

      {snapshot.readOnly && (
        <div
          role="status"
          aria-label="Read-only session"
          className="flex shrink-0 items-center gap-2 border-b border-warning/30 bg-warning/10 px-3 py-2 text-xs text-warning"
        >
          <Lock className="size-3.5 shrink-0" />
          <span>
            {snapshot.readOnlyReason ??
              "This session is open in another window and is read-only here."}
          </span>
        </div>
      )}

      {snapshot.reconnecting && (
        <div
          role="status"
          aria-live="polite"
          className="flex shrink-0 items-center gap-2 border-b border-warning/30 bg-warning/10 px-3 py-1.5 text-xs text-foreground"
        >
          <Loader2 className="size-3.5 shrink-0 animate-spin text-warning" />
          <span className="font-medium">Reconnecting…</span>
          {snapshot.reconnectingHasActiveTask && (
            <span className="text-muted-foreground">
              Your running task and pending approvals are still active.
            </span>
          )}
        </div>
      )}

      {(bannerError || snapshot.notice) && (
        <div className="shrink-0 border-b border-destructive/30 bg-destructive/10 px-3 py-1.5 text-xs text-destructive">
          {bannerError ?? snapshot.notice}
        </div>
      )}

      {/* Active todos strip */}
      {todos.length > 0 && (
        <div className="shrink-0 border-b border-border/60 bg-card/70 px-3 py-1.5 text-xs">
          <div className="flex items-center justify-between gap-2">
            <span className="inline-flex items-center gap-1.5 font-medium text-muted-foreground">
              <ListTodo className="size-3" />
              Todos ({todos.filter((t) => t.status === "completed").length}/{todos.length})
            </span>
            {!snapshot.readOnly && (
              <button
                type="button"
                className="text-xs text-muted-foreground hover:text-foreground"
                onClick={() => api.postMessage({ type: "clearTodos" })}
              >
                Clear
              </button>
            )}
          </div>
          <ul className="mt-1 max-h-24 space-y-0.5 overflow-y-auto">
            {todos.map((item, idx) => (
              <li key={idx} className="flex items-start gap-1.5">
                <Tag
                  tone={
                    item.status === "completed"
                      ? "success"
                      : item.status === "in_progress"
                        ? "info"
                        : "neutral"
                  }
                  className="mt-0.5 px-1 py-0 text-xs"
                >
                  {item.status === "completed"
                    ? "done"
                    : item.status === "in_progress"
                      ? "now"
                      : "todo"}
                </Tag>
                <span
                  className={
                    item.status === "completed"
                      ? "text-muted-foreground line-through"
                      : "text-foreground"
                  }
                >
                  {item.text}
                </span>
              </li>
            ))}
          </ul>
        </div>
      )}

      {/* Main timeline */}
      <main
        ref={timelineRef}
        onScroll={handleTimelineScroll}
        className="min-h-0 flex-1 overflow-y-auto px-3 py-3"
      >
        {!session ? (
          <div className="flex h-full flex-col items-center justify-center gap-2 text-center">
            <p className="text-xs font-medium text-foreground">
              {snapshot.serverState === "ready"
                ? "Start a Mel session for this folder"
                : "Connecting to Mel…"}
            </p>
            {snapshot.serverState === "ready" && (
              <Button
                type="button"
                size="sm"
                className="h-8 gap-1.5 text-xs"
                onClick={() => api.postMessage({ type: "createSession" })}
              >
                <Plus className="size-3.5" /> New session
              </Button>
            )}
          </div>
        ) : turns.length === 0 &&
          !(busy && (liveState?.text || liveState?.thinking || liveState?.stage)) ? (
          <div className="flex h-full flex-col items-center justify-center gap-1.5 text-center text-xs text-muted-foreground">
            <p className="font-medium text-foreground">{session.title}</p>
            <p>Ask Mel to inspect, edit, or test files in this workspace.</p>
          </div>
        ) : (
          <div className="space-y-3">
            {hasAnySteps && (
              <div className="flex items-center justify-end">
                <button
                  type="button"
                  role="switch"
                  aria-checked={keepStepsOpen}
                  onClick={toggleKeepStepsOpen}
                  className="inline-flex items-center gap-2 rounded-md border border-border/80 bg-card px-2 py-1 text-xs text-muted-foreground transition-colors hover:bg-accent/50 hover:text-foreground"
                >
                  <span
                    aria-hidden
                    className={
                      keepStepsOpen
                        ? "inline-flex h-3.5 w-6 items-center justify-end rounded-full bg-primary px-0.5 transition-colors"
                        : "inline-flex h-3.5 w-6 items-center justify-start rounded-full bg-muted-foreground/30 px-0.5 transition-colors"
                    }
                  >
                    <span className="size-2.5 rounded-full bg-card shadow-xs" />
                  </span>
                  <span>Keep steps open</span>
                </button>
              </div>
            )}
            {turns.map((turn) => {
              const checkpointTurn =
                turn.assistantTurnIndex !== undefined && checkpoints.has(turn.assistantTurnIndex)
                  ? turn.assistantTurnIndex
                  : undefined;
              return (
                <TurnGroupView
                  key={turn.id}
                  turn={turn}
                  keepStepsOpen={keepStepsOpen}
                  checkpointTurn={checkpointTurn}
                  onRevert={
                    !snapshot.readOnly && checkpointTurn !== undefined ? handleRevert : undefined
                  }
                  liveText={turn.inProgress ? liveState?.text : undefined}
                  liveThinking={turn.inProgress ? liveState?.thinking : undefined}
                  liveToolOutputs={turn.inProgress ? liveState?.toolOutputs : undefined}
                />
              );
            })}
            {busy && !hasActiveTurnInList && liveState?.thinking ? (
              <LiveThinkingBox text={liveState.thinking} />
            ) : null}
            {busy && !hasActiveTurnInList && liveState?.text ? (
              <LiveAnswerCard text={liveState.text} />
            ) : null}
            {showRunningTimer && (
              <RunningTurnTimer
                status={
                  session.status === "awaiting_approval"
                    ? "awaiting_approval"
                    : session.status === "awaiting_input"
                      ? "awaiting_input"
                      : "running"
                }
                startedAtMs={liveTurn?.startedAtMs}
                inputTokens={liveTurn?.inputTokens ?? 0}
                outputTokens={liveTurn?.outputTokens ?? 0}
                sleepSeconds={liveTurn?.activeSleepSeconds}
                sleepReason={liveTurn?.activeSleepReason}
                liveStage={liveState?.stage}
                liveToolName={liveState?.toolName}
                stageSinceMs={liveState?.stageSinceMs}
              />
            )}
          </div>
        )}
      </main>

      {/* Pending question or plan approval card */}
      {openQuestion && interactionSupported && !snapshot.readOnly && (
        <div className="shrink-0 border-t border-border bg-card px-3 py-2">
          <InteractionCard
            key={openQuestion.request_id}
            request={openQuestion}
            onSubmit={(payload) =>
              api.postMessage({
                type: "submitInput",
                requestId: openQuestion.request_id,
                payload,
              })
            }
          />
        </div>
      )}

      {/* Project LSP approval card */}
      {session?.project_lsp_approval?.needs_approval && !snapshot.readOnly && (
        <div className="shrink-0 border-t border-amber-500/40 bg-amber-500/10 px-3 py-2 text-xs">
          <div className="flex items-center justify-between gap-2">
            <span className="font-medium text-foreground">
              {session.project_lsp_approval.status === "changed"
                ? "Project LSP changed since approval"
                : "Project LSP awaiting approval"}
            </span>
            <Tag tone="warning">{session.project_lsp_approval.status}</Tag>
          </div>
          <p className="mt-1 text-xs text-muted-foreground">
            {session.project_lsp_approval.artifacts.map((a) => `${a.label}: ${a.path}`).join(" · ")}
          </p>
          <div className="mt-2 flex items-center gap-1.5">
            <Button
              size="sm"
              type="button"
              disabled={busy}
              className="h-7 flex-1 text-xs"
              onClick={() =>
                api.postMessage({
                  type: "resolveProjectLsp",
                  decision: "approve",
                  fingerprint: session.project_lsp_approval!.fingerprint,
                })
              }
            >
              Approve LSP
            </Button>
            <Button
              size="sm"
              variant="outline"
              type="button"
              disabled={busy}
              className="h-7 flex-1 text-xs"
              onClick={() =>
                api.postMessage({
                  type: "resolveProjectLsp",
                  decision: "decline",
                  fingerprint: session.project_lsp_approval!.fingerprint,
                })
              }
            >
              Decline
            </Button>
          </div>
        </div>
      )}

      {/* Pending approval banner(s) (complements native VS Code diff / modal dialog) */}
      {approvals.length > 0 && !snapshot.readOnly && (
        <div className="shrink-0 border-t border-border bg-card px-3 py-2">
          <ApprovalQueue
            approvals={approvals}
            allowSession={snapshot.allowApiAutoApprove}
            permissionMode={currentPermMode}
            surface="vscode"
            focusRequestRef={approvalFocusRef}
            onReturnFocusToComposer={() => setFocusTick((n) => n + 1)}
            onDecide={(callId, decision) =>
              api.postMessage({ type: "resolveApproval", callId, decision })
            }
            onOpenPreviewDiff={(callId) => api.postMessage({ type: "openApprovalDiff", callId })}
          />
        </div>
      )}

      {/* Composer */}
      {session && !snapshot.readOnly && (
        <footer className="shrink-0 border-t border-border/80 bg-card px-3 py-2">
          <Composer
            value={draft}
            onChange={setDraft}
            onSend={send}
            onQueue={queue}
            onSteer={steer}
            onInterrupt={interrupt}
            onStop={() => api.postMessage({ type: "cancelTurn" })}
            pendingSteers={waitingSteers}
            queuedPrompts={session.queued_prompts}
            onRemoveQueued={(queueId) => api.postMessage({ type: "removeQueuedPrompt", queueId })}
            onEditQueued={(queueId, patch) =>
              new Promise<boolean>((resolve) => {
                const requestId = ++queueEditReqIdRef.current;
                pendingQueueEditRequestsRef.current.set(requestId, resolve);
                api.postMessage({ type: "editQueuedPrompt", requestId, queueId, ...patch });
                window.setTimeout(() => {
                  const stale = pendingQueueEditRequestsRef.current.get(requestId);
                  if (stale) {
                    pendingQueueEditRequestsRef.current.delete(requestId);
                    stale(false);
                  }
                }, 10_000);
              })
            }
            onReorderQueued={(queueIds) =>
              api.postMessage({ type: "reorderQueuedPrompts", queueIds })
            }
            onSendQueued={(queueId) => api.postMessage({ type: "sendQueuedPrompt", queueId })}
            editingQueue={queueEdits.get(draftKey) ?? null}
            onEditingQueueChange={(next) =>
              setQueueEdits((prev) => {
                const copy = new Map(prev);
                copy.set(draftKey, next);
                return copy;
              })
            }
            supportsSteer={supportsSteer}
            supportsInterrupt={supportsInterrupt}
            busy={busy}
            model={session.model_spec}
            pendingModel={session.pending_model_spec ?? null}
            focusTick={focusTick}
            onArrowUpFromEmpty={() => approvalFocusRef.current?.() ?? false}
            hasOpenCard={approvals.length > 0 || Boolean(openQuestion)}
            onListFiles={listFiles}
          />
        </footer>
      )}
    </div>
  );
}
