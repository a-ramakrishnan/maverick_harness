import { createFileRoute, useNavigate } from "@tanstack/react-router";
import { AlertTriangle, ArrowDown, FileDiff, Loader2, Terminal } from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";

import {
  getSessionDiff,
  listSessionFiles,
  type AgentName,
  type DiffScope,
  type PermissionMode,
} from "@/api/client";
import { ApprovalQueue } from "@/components/chat/ApprovalBanner";
import { AttachFolderPopover } from "@/components/chat/AttachFolderPopover";
import { Composer, type QueueEditDraft } from "@/components/chat/Composer";
import { ControlBar } from "@/components/chat/ControlBar";
import { FirstScreen } from "@/components/chat/FirstScreen";
import { Inspector } from "@/components/chat/Inspector";
import { InteractionCard } from "@/components/chat/InteractionCard";
import {
  LiveAnswerCard,
  LiveThinkingBox,
  RunningTurnTimer,
  TurnGroupView,
} from "@/components/chat/Timeline";
import type { MonoOption } from "@/components/common/MonoSelect";
import { resolvePermissionMode } from "@/lib/harness/approval";
import { formatDuration } from "@/lib/harness/format";
import { AGENTS } from "@/lib/harness/models";
import { collectPins } from "@/lib/harness/pins";
import {
  activeTurnMetrics,
  pendingApprovals,
  pendingQuestion,
  pendingSteersFromEvents,
  prependReturnedMessages,
} from "@/lib/harness/timeline";
import {
  buildChatTurns,
  formatTurnStageLabel,
  readKeepStepsOpen,
  replySuggestsChoosingFolder,
  writeKeepStepsOpen,
} from "@/lib/harness/turns";
import { sumUsage } from "@/lib/harness/usage";
import { isNearBottom, useTimelineAutoScroll } from "@/lib/harness/useTimelineAutoScroll";
import { useHarnessState, useHarnessStore } from "@/store/harness-store";

export const Route = createFileRoute("/")({
  validateSearch: (search: Record<string, unknown>): { session?: string; new?: boolean } => {
    const out: { session?: string; new?: boolean } = {};
    const session = search["session"];
    if (typeof session === "string" && session) out.session = session;
    const isNew = search["new"];
    if (isNew === true || isNew === "1" || isNew === "true" || isNew === 1) {
      out.new = true;
    }
    return out;
  },
  head: () => ({
    meta: [
      { title: "Chat · Mel Harness" },
      {
        name: "description",
        content: "Run the Mel coding agent: tool calls, subagents, approvals and compaction.",
      },
      { property: "og:title", content: "Chat · Mel Harness" },
      {
        property: "og:description",
        content: "Run the Mel coding agent: tool calls, subagents, approvals and compaction.",
      },
      { property: "og:type", content: "website" },
      { name: "twitter:card", content: "summary_large_image" },
    ],
  }),
  component: ChatView,
});

const NO_EVENTS: never[] = [];
const NO_THINKING: never[] = [];
const MUTATING_TOOLS = new Set(["write_file", "edit_file", "delete_file", "run_bash"]);

interface TurnDiffSummary {
  files: number;
  additions: number;
  deletions: number;
}

function SlimProgressBar({
  label,
  stageSinceMs,
  diffSummary,
  onJumpToStep,
}: {
  label: string;
  stageSinceMs: number | null;
  diffSummary: TurnDiffSummary | null;
  onJumpToStep: () => void;
}) {
  const [fallbackStartMs] = useState(() => Date.now());
  const [nowMs, setNowMs] = useState(() => Date.now());
  const anchorMs = stageSinceMs ?? fallbackStartMs;

  useEffect(() => {
    const id = window.setInterval(() => setNowMs(Date.now()), 100);
    return () => window.clearInterval(id);
  }, []);

  const elapsedMs = Math.max(0, nowMs - anchorMs);
  const elapsedLabel = formatDuration(elapsedMs);

  return (
    <button
      type="button"
      onClick={onJumpToStep}
      aria-label="Jump to current step"
      className="flex w-full items-center gap-2 rounded-lg border border-info/35 bg-info/10 px-3.5 py-2 text-left font-mono text-xs text-foreground shadow-xs transition-colors hover:bg-info/15"
    >
      <Loader2 className="size-3.5 shrink-0 animate-spin text-info" />
      <span className="min-w-0 flex-1 truncate">
        {label} · {elapsedLabel}
        {diffSummary && diffSummary.files > 0 && (
          <>
            {" · "}
            {diffSummary.files} {diffSummary.files === 1 ? "file" : "files"}{" "}
            <span className="text-success">+{diffSummary.additions}</span>{" "}
            <span className="text-destructive">−{diffSummary.deletions}</span>
          </>
        )}
      </span>
      <span className="inline-flex shrink-0 items-center gap-1 text-xs text-muted-foreground">
        Current step
        <ArrowDown className="size-3.5" />
      </span>
    </button>
  );
}

function ChatView() {
  const store = useHarnessStore();
  const state = useHarnessState();
  const navigate = useNavigate();
  const { session: sessionId, new: isNewChat } = Route.useSearch();
  const [missingSessionChecked, setMissingSessionChecked] = useState<string | null>(null);
  const requestedMissing = Boolean(
    !isNewChat &&
    sessionId &&
    !state.sessions.some((s) => s.session_id === sessionId) &&
    missingSessionChecked !== sessionId,
  );
  useEffect(() => {
    if (!requestedMissing || !sessionId) return;
    let cancelled = false;
    const sync =
      typeof store.syncRunningSessions === "function"
        ? store.syncRunningSessions()
        : Promise.resolve();
    void sync.finally(() => {
      if (!cancelled) setMissingSessionChecked(sessionId);
    });
    return () => {
      cancelled = true;
    };
  }, [requestedMissing, sessionId, store]);

  const session = isNewChat
    ? undefined
    : requestedMissing
      ? undefined
      : (state.sessions.find((s) => s.session_id === sessionId) ?? state.sessions[0]);
  const events = (session && state.events[session.session_id]) ?? NO_EVENTS;
  const savedThinking = (session && state.thinking?.[session.session_id]) ?? NO_THINKING;
  const activeId = session?.session_id;
  const liveState = activeId ? state.liveTurnState?.[activeId] : undefined;

  const [localDrafts, setLocalDrafts] = useState<Record<string, string>>({});
  const hasStoreDrafts = typeof store.setSessionDraft === "function";
  const drafts = hasStoreDrafts ? (state.drafts ?? {}) : localDrafts;
  const updateDraftForSession = useCallback(
    (sid: string, updater: string | ((prev: string) => string)) => {
      if (hasStoreDrafts) {
        const cur = (state.drafts ?? {})[sid] ?? "";
        const nextVal = typeof updater === "function" ? updater(cur) : updater;
        store.setSessionDraft(sid, nextVal);
      } else {
        setLocalDrafts((prev) => {
          const cur = prev[sid] ?? "";
          const nextVal = typeof updater === "function" ? updater(cur) : updater;
          return { ...prev, [sid]: nextVal };
        });
      }
    },
    [hasStoreDrafts, state.drafts, store],
  );
  const [queueEdits, setQueueEdits] = useState<Record<string, QueueEditDraft | null>>({});
  const [focusTick, setFocusTick] = useState(0);
  const approvalFocusRef = useRef<(() => boolean) | null>(null);
  const [inspectorOpen, setInspectorOpen] = useState(true);
  const [inspectorTab, setInspectorTab] = useState<"details" | "changes">("details");
  const [focusDiffFile, setFocusDiffFile] = useState<string | null>(null);
  const [requestedDiffScope, setRequestedDiffScope] = useState<{
    scope: DiffScope;
    seq: number;
  } | null>(null);
  const [keepStepsOpen, setKeepStepsOpen] = useState<boolean>(() => readKeepStepsOpen());
  const [statusOutOfView, setStatusOutOfView] = useState(false);
  const [turnDiffSummary, setTurnDiffSummary] = useState<TurnDiffSummary | null>(null);
  const statusLineRef = useRef<HTMLDivElement | null>(null);

  const toggleKeepStepsOpen = () => {
    setKeepStepsOpen((prev) => {
      const next = !prev;
      writeKeepStepsOpen(next);
      return next;
    });
  };

  const reconnecting = Boolean(activeId && state.reconnectingSessions?.[activeId]);
  const reconnectingHasActiveTask = Boolean(
    activeId && state.reconnectingHasActiveTask?.[activeId],
  );
  const busy = Boolean(
    session &&
    (reconnecting ||
      session.status === "running" ||
      session.status === "awaiting_approval" ||
      session.status === "awaiting_input"),
  );

  const turns = useMemo(
    () => buildChatTurns(events, { busy, thinking: savedThinking }),
    [events, busy, savedThinking],
  );
  const hasAnySteps = useMemo(() => turns.some((t) => t.stepRows.length > 0), [turns]);
  const handleRevert = useCallback(
    (turn: number) => {
      if (activeId) void store.revert(activeId, turn);
    },
    [store, activeId],
  );
  const approvals = useMemo(
    () => (session ? pendingApprovals(events, session.status) : []),
    [events, session],
  );
  const approval = approvals[0] ?? null;
  const openQuestion = useMemo(
    () => (session ? pendingQuestion(events, session.status) : null),
    [events, session],
  );
  const waitingSteers = useMemo(
    () => (session ? pendingSteersFromEvents(events, session.status, session.pending_steers) : []),
    [events, session],
  );
  const consumedRestoreTokensRef = useRef<Set<string>>(new Set());
  const activeRestore = activeId ? state.pendingRestore?.[activeId] : undefined;

  useEffect(() => {
    if (activeId && state.events[activeId] === undefined) {
      void store.ensureSessionEventsLoaded(activeId);
    }
  }, [activeId, state.events, store]);

  useEffect(() => {
    if (!activeId || !activeRestore) return;
    if (consumedRestoreTokensRef.current.has(activeRestore.token)) return;
    consumedRestoreTokensRef.current.add(activeRestore.token);
    updateDraftForSession(activeId, (cur) => prependReturnedMessages(activeRestore.messages, cur));
    setFocusTick((t) => t + 1);
    store.consumeRestore(activeId, activeRestore.token);
  }, [activeId, activeRestore, store, updateDraftForSession]);

  const pins = useMemo(() => collectPins(events), [events]);
  const todos = useMemo(() => {
    for (let i = events.length - 1; i >= 0; i--) {
      const ev = events[i];
      if (ev && ev.event_type === "TodoUpdated") return ev.items;
    }
    return session?.todos ?? [];
  }, [events, session?.todos]);
  const usage = useMemo(() => sumUsage(events), [events]);
  const liveTurn = useMemo(() => activeTurnMetrics(events), [events]);

  // Reload diffs ONLY when a step finishes or a turn finishes (never per live text piece).
  const changesRefreshKey = useMemo(() => {
    let stepOrTurnEndCount = 0;
    for (const ev of events) {
      if (
        ev.event_type === "ToolCallFinished" ||
        ev.event_type === "VerifyFinished" ||
        ev.event_type === "AssistantReply" ||
        ev.event_type === "RunError" ||
        ev.event_type === "TurnStopped"
      ) {
        stepOrTurnEndCount += 1;
      }
    }
    return (
      (session?.turns ?? 0) * 10000 + (session?.checkpoints?.length ?? 0) * 100 + stepOrTurnEndCount
    );
  }, [events, session?.turns, session?.checkpoints?.length]);

  // Track whether Mel has completed a potentially file-modifying step in the latest turn.
  const hasTurnEditSignal = useMemo(() => {
    for (let i = events.length - 1; i >= 0; i--) {
      const ev = events[i];
      if (!ev) continue;
      if (ev.event_type === "ToolCallFinished" && MUTATING_TOOLS.has(ev.tool_name)) {
        return true;
      }
      if (ev.event_type === "VerifyFinished") {
        return true;
      }
      if (ev.event_type === "TurnStarted") {
        break;
      }
    }
    return false;
  }, [events]);

  useEffect(() => {
    if (
      !activeId ||
      !hasTurnEditSignal ||
      session?.workspace_missing ||
      session?.has_workspace === false
    ) {
      setTurnDiffSummary(null);
      return;
    }
    let active = true;
    void getSessionDiff(activeId, "turn")
      .then((diff) => {
        if (!active) return;
        if (!diff || !diff.is_git_repo || diff.files.length === 0) {
          setTurnDiffSummary(null);
          return;
        }
        const additions = diff.files.reduce((acc, f) => acc + f.additions, 0);
        const deletions = diff.files.reduce((acc, f) => acc + f.deletions, 0);
        setTurnDiffSummary({ files: diff.files.length, additions, deletions });
      })
      .catch(() => {
        if (active) setTurnDiffSummary(null);
      });
    return () => {
      active = false;
    };
  }, [
    activeId,
    changesRefreshKey,
    hasTurnEditSignal,
    session?.workspace_missing,
    session?.has_workspace,
  ]);

  useEffect(() => {
    if (window.innerWidth < 1100) setInspectorOpen(false);
  }, []);

  const eventsLoaded = Boolean(activeId && state.events[activeId] !== undefined);
  const lastEvent = events[events.length - 1];
  const lastEventKey = lastEvent
    ? `${lastEvent.event_type}:${"seq" in lastEvent ? String(lastEvent.seq ?? "") : ""}:${lastEvent.ts ?? ""}`
    : "";
  const liveToolOutputChars = useMemo(() => {
    const map = liveState?.toolOutputs;
    if (!map) return 0;
    let total = 0;
    for (const key of Object.keys(map)) {
      total += map[key]?.length ?? 0;
    }
    return total;
  }, [liveState?.toolOutputs]);
  const {
    containerRef: timelineRef,
    handleScroll: handleAutoScroll,
    jumpToBottom,
  } = useTimelineAutoScroll<HTMLDivElement>({
    sessionId: activeId,
    eventsLoaded,
    contentKey: `${events.length}:${savedThinking.length}:${turns.length}:${lastEventKey}:${liveState?.text.length ?? 0}:${liveState?.thinking?.length ?? 0}:${liveToolOutputChars}:${liveState?.stage ?? ""}`,
    extraFollowKey: `${approval?.call_id ?? ""}:${openQuestion?.request_id ?? ""}:${session?.status ?? ""}`,
  });

  const handleTimelineScroll = useCallback(() => {
    handleAutoScroll();
    const el = timelineRef.current;
    if (!el || !busy) {
      setStatusOutOfView(false);
      return;
    }
    setStatusOutOfView(!isNearBottom(el));
  }, [handleAutoScroll, timelineRef, busy]);

  useEffect(() => {
    if (!busy) {
      setStatusOutOfView(false);
      return;
    }
    const rootEl = timelineRef.current;
    const targetEl = statusLineRef.current;
    if (rootEl) {
      setStatusOutOfView(!isNearBottom(rootEl));
    }
    if (!rootEl || !targetEl || typeof IntersectionObserver !== "function") return;
    const observer = new IntersectionObserver(
      (entries) => {
        const entry = entries[0];
        if (!entry) return;
        setStatusOutOfView(!entry.isIntersecting && !isNearBottom(rootEl));
      },
      { root: rootEl, threshold: 0.1 },
    );
    observer.observe(targetEl);
    return () => observer.disconnect();
  }, [busy, activeId, timelineRef]);

  const modelOptions: MonoOption[] = useMemo(() => {
    const base =
      session?.model_spec && !state.models.includes(session.model_spec)
        ? [session.model_spec, ...state.models]
        : state.models;
    const withPending =
      session?.pending_model_spec && !base.includes(session.pending_model_spec)
        ? [session.pending_model_spec, ...base]
        : base;
    const opts: MonoOption[] = withPending.map((value) => ({ value }));
    for (const [provider, reason] of Object.entries(state.unavailableProviders ?? {})) {
      opts.push({
        value: `__unavailable__${provider}`,
        label: `${provider} (unavailable)`,
        description: reason,
        title: `${provider}: ${reason}`,
        disabled: true,
      });
    }
    return opts;
  }, [session?.model_spec, session?.pending_model_spec, state.models, state.unavailableProviders]);

  const agentOptions: MonoOption[] = useMemo(
    () => AGENTS.map((a) => ({ value: a.name, description: a.description })),
    [],
  );

  const handleListFiles = useCallback(
    (query: string) => {
      if (!activeId) return Promise.resolve({ files: [], truncated: false });
      return listSessionFiles(activeId, query, 50);
    },
    [activeId],
  );

  // Wait for the initial store refresh (or a newly requested session ID arriving from sync)
  // before showing the First Screen so typed text isn't wiped when chats arrive.
  const waitingForInitialLoad =
    (state.loaded === false || requestedMissing) && !state.connectionError;

  if (!session) {
    if (waitingForInitialLoad) {
      return (
        <div
          data-testid="chat-loading"
          role="status"
          aria-live="polite"
          className="flex flex-1 items-center justify-center p-8 text-center"
        >
          <div className="flex items-center gap-2 text-xs text-muted-foreground">
            <Loader2 className="size-4 animate-spin text-primary" />
            <span>Loading chats…</span>
          </div>
        </div>
      );
    }
    if (state.connectionError) {
      return (
        <div className="flex flex-1 items-center justify-center p-8 text-center">
          <div>
            <p className="text-sm font-medium">Unable to connect to Mel engine</p>
            <p className="mt-1 text-xs text-muted-foreground">{state.connectionError}</p>
          </div>
        </div>
      );
    }
    return (
      <FirstScreen
        onCreatedAndSent={(newSessionId) => {
          void navigate({ to: "/", search: { session: newSessionId } });
        }}
      />
    );
  }

  const id = session.session_id;
  const hasWorkspace = session.has_workspace !== false;
  const draft = drafts[id] ?? "";
  const setDraft = (value: string) => updateDraftForSession(id, value);
  const supportsSteer = Boolean(state.serverCapabilities?.steer);
  const supportsInterrupt = Boolean(state.serverCapabilities?.interrupt);
  const checkpoints = new Set(session.checkpoints ?? []);
  const hasActiveTurnInList = turns.some((t) => t.inProgress);

  const send = () => {
    if (draft.trim()) jumpToBottom();
    store.sendPrompt(id, draft);
    setDraft("");
  };

  const queue = () => {
    if (!draft.trim()) return;
    const text = draft;
    setDraft("");
    jumpToBottom();
    void store.queuePrompt(id, text);
  };

  const steer = () => {
    if (!draft.trim()) return;
    const text = draft;
    setDraft("");
    jumpToBottom();
    void store.steerPrompt(id, text);
  };

  const interrupt = () => {
    if (!draft.trim()) return;
    const text = draft;
    setDraft("");
    jumpToBottom();
    void store.interruptPrompt(id, text);
  };

  const commentOnLine = (filePath: string, lineNumber: number) => {
    updateDraftForSession(id, (cur) => {
      const prefix = cur && !cur.endsWith("\n") ? `${cur}\n` : cur;
      return `${prefix}${filePath}:${lineNumber} — `;
    });
    setFocusTick((t) => t + 1);
  };

  const openTurnChanges = () => {
    setInspectorOpen(true);
    setInspectorTab("changes");
    setRequestedDiffScope((prev) => ({ scope: "turn", seq: (prev?.seq ?? 0) + 1 }));
  };

  const jumpToCurrentStep = () => {
    jumpToBottom();
    setStatusOutOfView(false);
    if (statusLineRef.current && typeof statusLineRef.current.scrollIntoView === "function") {
      statusLineRef.current.scrollIntoView({ block: "nearest" });
    }
  };

  const activeStatusKind: "running" | "awaiting_approval" | "awaiting_input" =
    session.status === "awaiting_approval"
      ? "awaiting_approval"
      : session.status === "awaiting_input"
        ? "awaiting_input"
        : "running";
  const slimStageLabel = formatTurnStageLabel(
    activeStatusKind,
    liveState?.stage,
    liveState?.toolName,
    liveTurn.activeSleepSeconds,
    liveTurn.activeSleepReason,
  );

  return (
    <div className="flex min-h-0 flex-1 flex-col">
      <ControlBar
        session={session}
        hasEvents={events.length > 0}
        inspectorOpen={inspectorOpen}
        onToggleInspector={() => setInspectorOpen((o) => !o)}
      />
      <div className="flex min-h-0 flex-1">
        <div className="flex min-w-0 flex-1 flex-col">
          <div
            ref={timelineRef}
            onScroll={handleTimelineScroll}
            className="workspace-timeline min-h-0 flex-1 overflow-y-auto"
            aria-label="Turn timeline"
            role="log"
          >
            <div className="mx-auto flex max-w-4xl flex-col gap-4 px-4 py-5 sm:px-7 sm:py-6">
              {hasAnySteps && (
                <div className="flex items-center justify-end">
                  <button
                    type="button"
                    role="switch"
                    aria-checked={keepStepsOpen}
                    onClick={toggleKeepStepsOpen}
                    className="inline-flex items-center gap-2 rounded-md border border-border/80 bg-card px-2.5 py-1 text-xs text-muted-foreground transition-colors hover:bg-accent/50 hover:text-foreground"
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
              {turns.length === 0 ? (
                <div className="py-16 text-center">
                  <Terminal className="mx-auto size-8 text-muted-foreground" />
                  <p className="mt-3 text-sm font-medium">Start a turn</p>
                  <p className="mt-1 text-xs text-muted-foreground">
                    {hasWorkspace ? (
                      <>
                        Ask the <span className="font-mono">{session.agent_name}</span> agent to
                        inspect, edit or test the workspace.
                      </>
                    ) : (
                      "Ask anything, or choose a folder above when you want Mel to work on files."
                    )}
                  </p>
                </div>
              ) : (
                turns.map((turn) => {
                  const checkpointTurn =
                    hasWorkspace &&
                    !busy &&
                    turn.assistantTurnIndex !== undefined &&
                    checkpoints.has(turn.assistantTurnIndex)
                      ? turn.assistantTurnIndex
                      : undefined;
                  const showChooseFolderInChat =
                    !hasWorkspace &&
                    Boolean(turn.reply && replySuggestsChoosingFolder(turn.reply.text));
                  return (
                    <TurnGroupView
                      key={`${id}-${turn.id}`}
                      turn={turn}
                      keepStepsOpen={keepStepsOpen}
                      checkpointTurn={checkpointTurn}
                      onRevert={handleRevert}
                      liveText={turn.inProgress ? liveState?.text : undefined}
                      liveThinking={turn.inProgress ? liveState?.thinking : undefined}
                      liveToolOutputs={turn.inProgress ? liveState?.toolOutputs : undefined}
                      chooseFolderAction={
                        showChooseFolderInChat ? (
                          <div className="flex items-center gap-2 pl-1">
                            <AttachFolderPopover
                              sessionId={id}
                              sandbox={session.sandbox}
                              disabled={busy}
                              buttonLabel="Choose folder"
                              buttonVariant="default"
                            />
                          </div>
                        ) : undefined
                      }
                    />
                  );
                })
              )}
              {busy && !hasActiveTurnInList && liveState?.thinking ? (
                <LiveThinkingBox text={liveState.thinking} />
              ) : null}
              {busy && !hasActiveTurnInList && liveState?.text ? (
                <LiveAnswerCard text={liveState.text} />
              ) : null}
              {busy && (
                <RunningTurnTimer
                  key={`${id}-${liveTurn.startedAtMs ?? "active"}`}
                  containerRef={statusLineRef}
                  status={activeStatusKind}
                  startedAtMs={liveTurn.startedAtMs}
                  inputTokens={liveTurn.inputTokens}
                  outputTokens={liveTurn.outputTokens}
                  sleepSeconds={liveTurn.activeSleepSeconds}
                  sleepReason={liveTurn.activeSleepReason}
                  liveStage={liveState?.stage}
                  liveToolName={liveState?.toolName}
                  stageSinceMs={liveState?.stageSinceMs}
                />
              )}
            </div>
          </div>
          <div className="bg-card">
            <div className="mx-auto max-w-4xl space-y-2.5 px-4 pt-3 pb-4 sm:px-7 sm:pb-5">
              {busy && statusOutOfView && (
                <SlimProgressBar
                  label={slimStageLabel}
                  stageSinceMs={liveState?.stageSinceMs ?? liveTurn.startedAtMs}
                  diffSummary={turnDiffSummary}
                  onJumpToStep={jumpToCurrentStep}
                />
              )}
              {turnDiffSummary && turnDiffSummary.files > 0 && (
                <button
                  type="button"
                  onClick={openTurnChanges}
                  aria-label="Open changes for this turn"
                  className="flex w-full items-center gap-2 rounded-lg border border-border bg-muted/40 px-3.5 py-2 text-left font-mono text-xs text-foreground transition-colors hover:bg-accent/60"
                >
                  <FileDiff className="size-3.5 shrink-0 text-primary" />
                  <span className="min-w-0 flex-1 truncate">
                    {turnDiffSummary.files} {turnDiffSummary.files === 1 ? "file" : "files"} changed{" "}
                    <span className="text-success">+{turnDiffSummary.additions}</span>{" "}
                    <span className="text-destructive">−{turnDiffSummary.deletions}</span>
                  </span>
                  <span className="shrink-0 text-xs text-muted-foreground">View changes</span>
                </button>
              )}
              {reconnecting && (
                <div
                  role="status"
                  aria-live="polite"
                  className="flex items-center gap-2 rounded-lg border border-warning/35 bg-warning/10 px-3.5 py-2 text-xs text-foreground"
                >
                  <Loader2 className="size-3.5 shrink-0 animate-spin text-warning" />
                  <span className="font-medium">Reconnecting…</span>
                  {reconnectingHasActiveTask && (
                    <span className="text-muted-foreground">
                      Your running task and pending approvals are still active.
                    </span>
                  )}
                </div>
              )}
              {openQuestion && (
                <InteractionCard
                  key={openQuestion.request_id}
                  request={openQuestion}
                  onSubmit={(payload) =>
                    void store.submitInput(id, openQuestion.request_id, payload)
                  }
                />
              )}
              {approvals.length > 0 && (
                <ApprovalQueue
                  approvals={approvals}
                  allowSession={state.allowApiAutoApprove}
                  permissionMode={session.permission_mode}
                  focusRequestRef={approvalFocusRef}
                  onReturnFocusToComposer={() => setFocusTick((n) => n + 1)}
                  onViewDiff={(filePath) => {
                    setInspectorOpen(true);
                    setInspectorTab("changes");
                    setFocusDiffFile(filePath);
                  }}
                  onDecide={(callId, d) => void store.decide(id, d, callId)}
                />
              )}
              {session.workspace_missing && (
                <div
                  role="alert"
                  className="flex items-start gap-2.5 rounded-lg border border-destructive/35 bg-destructive/10 px-3.5 py-2.5 text-xs text-foreground"
                >
                  <AlertTriangle className="mt-0.5 size-4 shrink-0 text-destructive" />
                  <div className="min-w-0 space-y-0.5">
                    <p className="font-medium text-destructive">
                      This chat&apos;s folder was deleted
                    </p>
                    <p className="text-muted-foreground">
                      <span className="break-all font-mono text-xs text-foreground/80">
                        {session.workspace_root}
                      </span>{" "}
                      no longer exists on disk. You can still read this conversation, or start a new
                      session in an existing folder.
                    </p>
                  </div>
                </div>
              )}
              <Composer
                value={draft}
                onChange={setDraft}
                onSend={send}
                onQueue={queue}
                onSteer={steer}
                onInterrupt={interrupt}
                onStop={() => store.stop(id)}
                pendingSteers={waitingSteers}
                queuedPrompts={session.queued_prompts}
                onRemoveQueued={(qid) => void store.removeQueued(id, qid)}
                onEditQueued={(qid, patch) => store.editQueued(id, qid, patch)}
                onReorderQueued={(qids) => store.reorderQueued(id, qids)}
                onSendQueued={(qid) => store.sendQueuedNow(id, qid)}
                editingQueue={queueEdits[id] ?? null}
                onEditingQueueChange={(next) => setQueueEdits((prev) => ({ ...prev, [id]: next }))}
                supportsSteer={supportsSteer}
                supportsInterrupt={supportsInterrupt}
                busy={busy}
                disabled={Boolean(session.workspace_missing)}
                disabledReason="This chat's folder was deleted. Start a new session in an existing folder."
                model={session.model_spec}
                pendingModel={session.pending_model_spec ?? null}
                focusTick={focusTick}
                onArrowUpFromEmpty={() => approvalFocusRef.current?.() ?? false}
                hasOpenCard={approvals.length > 0 || Boolean(openQuestion)}
                onListFiles={
                  !hasWorkspace || session.workspace_missing ? undefined : handleListFiles
                }
                agentName={session.agent_name}
                agentOptions={agentOptions}
                onChangeAgent={(agent: AgentName) => void store.setAgent(id, agent)}
                modelOptions={modelOptions}
                onChangeModel={(modelSpec: string) => void store.setModel(id, modelSpec)}
                permissionMode={resolvePermissionMode(session)}
                allowApiAutoApprove={state.allowApiAutoApprove}
                onChangePermissionMode={(mode: PermissionMode) =>
                  void store.setSessionPermissionMode(id, mode)
                }
                planMode={Boolean(session.plan_mode)}
                planModeSupported={state.serverCapabilities?.plan_mode !== false}
                onTogglePlanMode={(active: boolean) => void store.setPlanMode(id, active)}
                onVerifyNow={hasWorkspace ? () => void store.verifyNow(id) : undefined}
                verifyStatus={session.verify_status}
                onCompact={() => void store.compact(id)}
                hasEvents={events.length > 0}
                usage={usage}
                contextTokens={session.context_tokens}
                contextWindow={session.context_window}
                turns={session.turns}
                budget={session.budget}
              />
            </div>
          </div>
        </div>
        {inspectorOpen && (
          <Inspector
            sessionId={id}
            refreshKey={changesRefreshKey}
            pins={pins}
            todos={todos}
            onClearTodos={() => void store.clearTodos(id)}
            usage={usage}
            mcpServers={session.mcp_servers ?? []}
            projectMcpApproval={session.project_mcp_approval ?? null}
            projectLspApproval={session.project_lsp_approval ?? null}
            busy={busy}
            onResolveProjectMcp={(decision, fingerprint) =>
              void store.resolveProjectMcpApproval(id, decision, fingerprint)
            }
            onResolveProjectLsp={(decision, fingerprint) =>
              void store.resolveProjectLspApproval(id, decision, fingerprint)
            }
            sandbox={session.sandbox}
            permissionMode={session.permission_mode}
            hasWorkspace={hasWorkspace}
            workspaceMissing={Boolean(session.workspace_missing)}
            activeTab={inspectorTab}
            onTabChange={setInspectorTab}
            focusDiffFile={focusDiffFile}
            requestedDiffScope={requestedDiffScope}
            onCommentLine={commentOnLine}
          />
        )}
      </div>
    </div>
  );
}
