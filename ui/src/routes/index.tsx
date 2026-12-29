import { createFileRoute } from "@tanstack/react-router";
import { AlertTriangle, Loader2, Terminal } from "lucide-react";
import { Button } from "@/components/ui/button";
import { useEffect, useMemo, useRef, useState } from "react";

import { ApprovalBanner } from "@/components/chat/ApprovalBanner";
import { Composer } from "@/components/chat/Composer";
import { ControlBar } from "@/components/chat/ControlBar";
import { Inspector } from "@/components/chat/Inspector";
import { InteractionCard } from "@/components/chat/InteractionCard";
import { RunningTurnTimer, TimelineCard } from "@/components/chat/Timeline";
import { collectPins } from "@/lib/harness/pins";
import {
  activeTurnMetrics,
  buildTimeline,
  pendingApprovals,
  pendingQuestion,
  pendingSteersFromEvents,
  prependReturnedMessages,
} from "@/lib/harness/timeline";
import { sumUsage } from "@/lib/harness/usage";
import { useTimelineAutoScroll } from "@/lib/harness/useTimelineAutoScroll";
import { useHarnessState, useHarnessStore } from "@/store/harness-store";

export const Route = createFileRoute("/")({
  validateSearch: (search: Record<string, unknown>): { session?: string } => {
    const session = search["session"];
    return typeof session === "string" ? { session } : {};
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

const SUGGESTIONS = [
  "Add request metrics to the batch worker and run its tests",
  "Explain how the pipeline package is structured",
  "Search for leftover TODOs in a loop until none remain",
];

const NO_EVENTS: never[] = [];

function ChatView() {
  const store = useHarnessStore();
  const state = useHarnessState();
  const { session: sessionId } = Route.useSearch();
  const session = state.sessions.find((s) => s.session_id === sessionId) ?? state.sessions[0];
  const events = (session && state.events[session.session_id]) ?? NO_EVENTS;
  const activeId = session?.session_id;

  const [drafts, setDrafts] = useState<Record<string, string>>({});
  const [focusTick, setFocusTick] = useState(0);
  const [inspectorOpen, setInspectorOpen] = useState(true);
  const [inspectorTab, setInspectorTab] = useState<"details" | "changes">("details");
  const [focusDiffFile, setFocusDiffFile] = useState<string | null>(null);
  const [decisionFilter, setDecisionFilter] = useState<"all" | "only" | "hide">("all");

  const items = useMemo(() => buildTimeline(events), [events]);
  const decisionCount = useMemo(
    () => items.filter((item) => item.kind === "decision").length,
    [items],
  );
  const visibleItems = useMemo(() => {
    if (decisionFilter === "only") return items.filter((item) => item.kind === "decision");
    if (decisionFilter === "hide") return items.filter((item) => item.kind !== "decision");
    return items;
  }, [items, decisionFilter]);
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
    setDrafts((prev) => ({
      ...prev,
      [activeId]: prependReturnedMessages(activeRestore.messages, prev[activeId] ?? ""),
    }));
    setFocusTick((t) => t + 1);
    store.consumeRestore(activeId, activeRestore.token);
  }, [activeId, activeRestore, store]);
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

  useEffect(() => {
    if (window.innerWidth < 1100) setInspectorOpen(false);
  }, []);

  const eventsLoaded = Boolean(activeId && state.events[activeId] !== undefined);
  const lastEvent = events[events.length - 1];
  const lastEventKey = lastEvent
    ? `${lastEvent.event_type}:${"seq" in lastEvent ? String(lastEvent.seq ?? "") : ""}:${lastEvent.ts ?? ""}`
    : "";
  const {
    containerRef: timelineRef,
    handleScroll: handleTimelineScroll,
    jumpToBottom,
  } = useTimelineAutoScroll<HTMLDivElement>({
    sessionId: activeId,
    eventsLoaded,
    contentKey: `${events.length}:${visibleItems.length}:${lastEventKey}`,
    extraFollowKey: `${approval?.call_id ?? ""}:${openQuestion?.request_id ?? ""}:${session?.status ?? ""}`,
  });

  if (!session) {
    return (
      <div className="flex flex-1 items-center justify-center p-8 text-center">
        <div>
          <p className="text-sm font-medium">
            {state.connectionError ? "Unable to connect to Mel engine" : "No sessions yet"}
          </p>
          <p className="mt-1 text-xs text-muted-foreground">
            {state.connectionError
              ? state.connectionError
              : "Create one with New Session in the sidebar."}
          </p>
        </div>
      </div>
    );
  }

  const id = session.session_id;
  const draft = drafts[id] ?? "";
  const setDraft = (value: string) => setDrafts((d) => ({ ...d, [id]: value }));
  const reconnecting = Boolean(state.reconnectingSessions?.[id]);
  const reconnectingHasActiveTask = Boolean(state.reconnectingHasActiveTask?.[id]);
  const busy =
    reconnecting ||
    session.status === "running" ||
    session.status === "awaiting_approval" ||
    session.status === "awaiting_input";
  const supportsSteer = Boolean(state.serverCapabilities?.steer);
  const supportsInterrupt = Boolean(state.serverCapabilities?.interrupt);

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
    setDrafts((prev) => {
      const cur = prev[id] ?? "";
      const prefix = cur && !cur.endsWith("\n") ? `${cur}\n` : cur;
      return { ...prev, [id]: `${prefix}${filePath}:${lineNumber} — ` };
    });
    setFocusTick((t) => t + 1);
  };

  return (
    <div className="flex min-h-0 flex-1 flex-col">
      <ControlBar
        session={session}
        usage={usage}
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
            <div className="mx-auto flex max-w-4xl flex-col gap-3 px-4 py-5 sm:px-7 sm:py-6">
              {decisionCount > 0 && (
                <div
                  aria-label="Timeline filter"
                  className="flex flex-wrap items-center gap-1.5 text-[11px]"
                >
                  <span className="mr-1 font-mono text-[10px] tracking-wider text-muted-foreground uppercase">
                    Audit ({decisionCount})
                  </span>
                  {(
                    [
                      ["all", "All"],
                      ["only", "Decisions only"],
                      ["hide", "Hide decisions"],
                    ] as const
                  ).map(([mode, label]) => (
                    <Button
                      key={mode}
                      type="button"
                      size="sm"
                      variant={decisionFilter === mode ? "secondary" : "ghost"}
                      className="h-6 px-2 text-[11px]"
                      aria-pressed={decisionFilter === mode}
                      onClick={() => setDecisionFilter(mode)}
                    >
                      {label}
                    </Button>
                  ))}
                </div>
              )}
              {visibleItems.length === 0 && items.length === 0 ? (
                <div className="py-16 text-center">
                  <Terminal className="mx-auto size-8 text-muted-foreground" />
                  <p className="mt-3 text-sm font-medium">Start a turn</p>
                  <p className="mt-1 text-xs text-muted-foreground">
                    Ask the <span className="font-mono">{session.agent_name}</span> agent to
                    inspect, edit or test the workspace.
                  </p>
                  <div className="mt-5 flex flex-col items-center gap-2">
                    {SUGGESTIONS.map((s) => (
                      <Button
                        variant="outline"
                        key={s}
                        type="button"
                        onClick={() => setDraft(s)}
                        className="h-auto rounded-lg border border-border bg-card px-4 py-2.5 whitespace-normal text-xs text-muted-foreground shadow-xs transition-all hover:border-primary/40 hover:text-foreground hover:shadow-panel"
                      >
                        {s}
                      </Button>
                    ))}
                  </div>
                </div>
              ) : (
                (() => {
                  let assistantTurn = 0;
                  const checkpoints = new Set(session.checkpoints ?? []);
                  return visibleItems.map((item) => {
                    let checkpointTurn: number | undefined;
                    if (item.kind === "assistant") {
                      assistantTurn += 1;
                      if (!busy && checkpoints.has(assistantTurn)) {
                        checkpointTurn = assistantTurn;
                      }
                    }
                    return (
                      <TimelineCard
                        key={`${id}-${item.id}`}
                        item={item}
                        checkpointTurn={checkpointTurn}
                        onRevert={(t) => void store.revert(id, t)}
                      />
                    );
                  });
                })()
              )}
              {busy && (
                <RunningTurnTimer
                  key={`${id}-${liveTurn.startedAtMs ?? "active"}`}
                  status={
                    session.status === "awaiting_approval"
                      ? "awaiting_approval"
                      : session.status === "awaiting_input"
                        ? "awaiting_input"
                        : "running"
                  }
                  startedAtMs={liveTurn.startedAtMs}
                  inputTokens={liveTurn.inputTokens}
                  outputTokens={liveTurn.outputTokens}
                  sleepSeconds={liveTurn.activeSleepSeconds}
                  sleepReason={liveTurn.activeSleepReason}
                />
              )}
            </div>
          </div>
          <div className="bg-card">
            <div className="mx-auto max-w-4xl space-y-3 px-4 pt-3 pb-4 sm:px-7 sm:pb-5">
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
              {approval && (
                <ApprovalBanner
                  key={approval.call_id}
                  approval={approval}
                  pendingCount={approvals.length}
                  allowSession={state.allowApiAutoApprove}
                  permissionMode={session.permission_mode}
                  onViewDiff={(filePath) => {
                    setInspectorOpen(true);
                    setInspectorTab("changes");
                    setFocusDiffFile(filePath);
                  }}
                  onDecide={(d) => void store.decide(id, d, approval.call_id)}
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
                      <span className="break-all font-mono text-[11px] text-foreground/80">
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
                supportsSteer={supportsSteer}
                supportsInterrupt={supportsInterrupt}
                busy={busy}
                disabled={Boolean(session.workspace_missing)}
                disabledReason="This chat's folder was deleted. Start a new session in an existing folder."
                model={session.model_spec}
                focusTick={focusTick}
              />
            </div>
          </div>
        </div>
        {inspectorOpen && (
          <Inspector
            sessionId={id}
            refreshKey={session.turns * 1000 + events.length}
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
            workspaceMissing={Boolean(session.workspace_missing)}
            activeTab={inspectorTab}
            onTabChange={setInspectorTab}
            focusDiffFile={focusDiffFile}
            onCommentLine={commentOnLine}
          />
        )}
      </div>
    </div>
  );
}
