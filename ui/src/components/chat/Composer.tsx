import {
  ArrowDown,
  ArrowUp,
  Check,
  CheckCircle2,
  ChevronDown,
  ClipboardList,
  CornerDownRight,
  FileCode2,
  ListPlus,
  Package,
  Pencil,
  Pin,
  Plus,
  Send,
  Shield,
  Square,
  X,
  Zap,
} from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";

import type {
  AgentName,
  BudgetSnapshot,
  PendingSteer,
  PermissionMode,
  QueuedPrompt,
} from "@/api/client";
import type { MonoOption } from "@/components/common/MonoSelect";
import { Tag } from "@/components/common/Tag";
import { Button } from "@/components/ui/button";
import { PERMISSION_MODE_META } from "@/lib/harness/approval";
import {
  readSendKeyMode,
  subscribeSendKeyMode,
  type SendKeyMode,
} from "@/lib/harness/composerPrefs";
import { formatTokens } from "@/lib/harness/format";
import { focusFirstMenuItem, handleMenuKeyDown } from "@/lib/harness/menuNav";
import { AGENTS, shortModel } from "@/lib/harness/models";
import { formatCacheHitPct, type Usage } from "@/lib/harness/usage";
import { cn } from "@/lib/utils";

function formatUsd(val: number | null | undefined): string {
  if (val === null || val === undefined) return "–";
  if (val === 0) return "$0.00";
  if (val < 0.01) return `$${val.toFixed(4)}`;
  return `$${val.toFixed(2)}`;
}

interface MentionMatch {
  start: number;
  end: number;
  query: string;
}

function findActiveMention(text: string, cursor: number): MentionMatch | null {
  if (cursor < 1 || cursor > text.length) return null;
  let i = cursor - 1;
  while (i >= 0) {
    const ch = text[i];
    if (ch === "@") {
      if (i === 0 || /\s/.test(text[i - 1] ?? "")) {
        return { start: i, end: cursor, query: text.slice(i + 1, cursor) };
      }
      return null;
    }
    if (ch !== undefined && /\s/.test(ch)) return null;
    i -= 1;
  }
  return null;
}

function ContextRing({ ratio }: { ratio: number | null }) {
  const clamped = ratio === null ? 0 : Math.max(0, Math.min(1, ratio));
  const r = 6;
  const circumference = 2 * Math.PI * r;
  const dashOffset = circumference * (1 - clamped);
  const strokeClass =
    ratio === null
      ? "stroke-muted-foreground/40"
      : clamped >= 0.85
        ? "stroke-destructive"
        : clamped >= 0.65
          ? "stroke-warning"
          : "stroke-primary";
  return (
    <svg width="16" height="16" viewBox="0 0 16 16" aria-hidden className="shrink-0 -rotate-90">
      <circle
        cx="8"
        cy="8"
        r={r}
        fill="none"
        strokeWidth="2"
        className="stroke-muted-foreground/25"
      />
      <circle
        cx="8"
        cy="8"
        r={r}
        fill="none"
        strokeWidth="2"
        strokeDasharray={circumference}
        strokeDashoffset={dashOffset}
        strokeLinecap="round"
        className={strokeClass}
      />
    </svg>
  );
}

type OpenMenuKind = "plus" | "model" | "permission" | "usage" | "send" | null;

export interface QueueEditDraft {
  queueId: string;
  draft: string;
}

export function Composer({
  value,
  onChange,
  onSend,
  onQueue,
  onSteer,
  onInterrupt,
  onStop,
  pendingSteers,
  queuedPrompts,
  onRemoveQueued,
  onEditQueued,
  onReorderQueued,
  onSendQueued,
  editingQueue: editingQueueProp,
  onEditingQueueChange,
  supportsSteer = true,
  supportsInterrupt = true,
  busy,
  disabled = false,
  disabledReason,
  model,
  pendingModel,
  focusTick,
  onArrowUpFromEmpty,
  hasOpenCard = false,
  sendKeyMode: sendKeyModeProp,
  onListFiles,
  // Rich box-toolbar props (Web UI & Mel.app)
  agentName,
  agentOptions,
  onChangeAgent,
  modelOptions,
  onChangeModel,
  permissionMode,
  allowApiAutoApprove = false,
  onChangePermissionMode,
  planMode = false,
  planModeSupported = false,
  onTogglePlanMode,
  onVerifyNow,
  verifyStatus,
  onCompact,
  hasEvents = false,
  usage,
  contextTokens,
  contextWindow,
  turns,
  budget,
}: {
  value: string;
  onChange: (value: string) => void;
  onSend: () => void;
  onQueue?: (() => void) | undefined;
  onSteer?: (() => void) | undefined;
  onInterrupt?: (() => void) | undefined;
  onStop: () => void;
  pendingSteers?: PendingSteer[] | undefined;
  queuedPrompts?: QueuedPrompt[] | undefined;
  onRemoveQueued?: ((queueId: string) => void) | undefined;
  onEditQueued?:
    | ((queueId: string, patch: { prompt?: string; held?: boolean }) => Promise<boolean> | void)
    | undefined;
  onReorderQueued?: ((queueIds: string[]) => Promise<boolean> | void) | undefined;
  onSendQueued?: ((queueId: string) => Promise<boolean> | void) | undefined;
  editingQueue?: QueueEditDraft | null | undefined;
  onEditingQueueChange?: ((next: QueueEditDraft | null) => void) | undefined;
  supportsSteer?: boolean | undefined;
  supportsInterrupt?: boolean | undefined;
  busy: boolean;
  disabled?: boolean | undefined;
  disabledReason?: string | undefined;
  model: string;
  pendingModel?: string | null | undefined;
  focusTick?: number | undefined;
  onArrowUpFromEmpty?: (() => boolean) | undefined;
  hasOpenCard?: boolean | undefined;
  sendKeyMode?: SendKeyMode | undefined;
  onListFiles?: ((query: string) => Promise<{ files: string[]; truncated: boolean }>) | undefined;
  agentName?: AgentName | undefined;
  agentOptions?: readonly MonoOption[] | undefined;
  onChangeAgent?: ((agent: AgentName) => void) | undefined;
  modelOptions?: readonly MonoOption[] | undefined;
  onChangeModel?: ((modelSpec: string) => void) | undefined;
  permissionMode?: PermissionMode | undefined;
  allowApiAutoApprove?: boolean | undefined;
  onChangePermissionMode?: ((mode: PermissionMode) => void) | undefined;
  planMode?: boolean | undefined;
  planModeSupported?: boolean | undefined;
  onTogglePlanMode?: ((active: boolean) => void) | undefined;
  onVerifyNow?: (() => void) | undefined;
  verifyStatus?: string | undefined;
  onCompact?: (() => void) | undefined;
  hasEvents?: boolean | undefined;
  usage?: Usage | undefined;
  contextTokens?: number | undefined;
  contextWindow?: number | undefined;
  turns?: number | undefined;
  budget?: BudgetSnapshot | null | undefined;
}) {
  const containerRef = useRef<HTMLDivElement>(null);
  const textareaRef = useRef<HTMLTextAreaElement>(null);
  const composingRef = useRef(false);
  const lastSendRef = useRef<{ kind: string; value: string; at: number } | null>(null);
  const holdTimerRef = useRef<number | null>(null);
  const holdTriggeredRef = useRef(false);

  const [storedSendKeyMode, setStoredSendKeyMode] = useState<SendKeyMode>(() => readSendKeyMode());
  useEffect(() => subscribeSendKeyMode(setStoredSendKeyMode), []);
  const sendKeyMode: SendKeyMode = sendKeyModeProp ?? storedSendKeyMode;

  const [openMenu, setOpenMenu] = useState<OpenMenuKind>(null);
  const activeMenuRef = useRef<HTMLDivElement | null>(null);
  const [internalEditingQueue, setInternalEditingQueue] = useState<QueueEditDraft | null>(null);
  const isControlledQueueEdit = onEditingQueueChange !== undefined;
  const activeQueueEdit = isControlledQueueEdit ? (editingQueueProp ?? null) : internalEditingQueue;
  const setActiveQueueEdit = useCallback(
    (next: QueueEditDraft | null) => {
      if (onEditingQueueChange) {
        onEditingQueueChange(next);
      } else {
        setInternalEditingQueue(next);
      }
    },
    [onEditingQueueChange],
  );
  const editingQueueId = activeQueueEdit?.queueId ?? null;
  const editQueueDraft = activeQueueEdit?.draft ?? "";
  const [savingQueueEdit, setSavingQueueEdit] = useState(false);
  const editInputRef = useRef<HTMLTextAreaElement>(null);

  // @ file mention state
  const [mentionMatch, setMentionMatch] = useState<MentionMatch | null>(null);
  const [mentionFiles, setMentionFiles] = useState<string[]>([]);
  const [mentionResultsQuery, setMentionResultsQuery] = useState<string | null>(null);
  const [mentionLoading, setMentionLoading] = useState(false);
  const [mentionIndex, setMentionIndex] = useState(0);
  const mentionReqIdRef = useRef(0);

  // Reset double-Enter guard whenever value updates from React
  useEffect(() => {
    if (lastSendRef.current !== null && value !== lastSendRef.current.value) {
      lastSendRef.current = null;
    }
  }, [value]);

  useEffect(() => {
    if (focusTick && focusTick > 0) textareaRef.current?.focus();
  }, [focusTick]);

  // Grow textarea with content up to a cap, and re-measure when width changes (F263)
  useEffect(() => {
    const el = textareaRef.current;
    if (!el) return;
    const measure = () => {
      el.style.height = "auto";
      if (!el.value) {
        el.style.height = "";
        return;
      }
      el.style.height = `${Math.min(el.scrollHeight, 220)}px`;
    };
    measure();
    if (typeof ResizeObserver === "undefined") return;
    let lastWidth = el.clientWidth;
    const observer = new ResizeObserver(() => {
      if (el.clientWidth !== lastWidth) {
        lastWidth = el.clientWidth;
        measure();
      }
    });
    observer.observe(el);
    return () => observer.disconnect();
  }, [value]);

  // If the queued message being edited disappears (e.g. removed elsewhere), close inline editor
  useEffect(() => {
    if (!editingQueueId) return;
    if (queuedPrompts && !queuedPrompts.some((q) => q.queue_id === editingQueueId)) {
      setActiveQueueEdit(null);
    }
  }, [editingQueueId, queuedPrompts, setActiveQueueEdit]);

  useEffect(() => {
    if (editingQueueId) {
      editInputRef.current?.focus();
    }
  }, [editingQueueId]);

  const closeMenuAndFocusBox = useCallback(() => {
    setOpenMenu(null);
    textareaRef.current?.focus();
  }, []);

  // Focus first item when a role="menu" popover opens
  useEffect(() => {
    if (openMenu && openMenu !== "usage") {
      window.requestAnimationFrame(() => focusFirstMenuItem(activeMenuRef.current));
    }
  }, [openMenu]);

  // Close menus on outside pointerdown
  useEffect(() => {
    if (!openMenu) return;
    const onPointerDown = (ev: MouseEvent) => {
      if (containerRef.current && !containerRef.current.contains(ev.target as Node)) {
        setOpenMenu(null);
      }
    };
    document.addEventListener("mousedown", onPointerDown);
    return () => document.removeEventListener("mousedown", onPointerDown);
  }, [openMenu]);

  // Fetch @ file mention candidates when mentionMatch changes
  useEffect(() => {
    if (!mentionMatch || !onListFiles || disabled) {
      setMentionFiles([]);
      setMentionResultsQuery(null);
      setMentionLoading(false);
      return;
    }
    const query = mentionMatch.query;
    const reqId = ++mentionReqIdRef.current;
    setMentionLoading(true);
    const timer = window.setTimeout(() => {
      void onListFiles(query)
        .then((res) => {
          if (mentionReqIdRef.current !== reqId) return;
          setMentionFiles(res.files);
          setMentionResultsQuery(query);
          setMentionIndex(0);
          setMentionLoading(false);
        })
        .catch(() => {
          if (mentionReqIdRef.current !== reqId) return;
          setMentionFiles([]);
          setMentionResultsQuery(query);
          setMentionLoading(false);
        });
    }, 40);
    return () => window.clearTimeout(timer);
  }, [mentionMatch, onListFiles, disabled]);

  const mentionOpen = Boolean(mentionMatch && onListFiles && !disabled);
  const mentionResultsCurrent = Boolean(
    mentionOpen &&
    !mentionLoading &&
    mentionMatch !== null &&
    mentionResultsQuery === mentionMatch.query,
  );

  // F261: Esc stops Mel from anywhere on the chat page when no menu, dialog, input, or card uses it.
  useEffect(() => {
    if (!busy || disabled) return;
    const onWindowKeyDown = (e: KeyboardEvent) => {
      if (e.key !== "Escape" || e.defaultPrevented) return;
      if (mentionOpen) {
        e.preventDefault();
        setMentionMatch(null);
        textareaRef.current?.focus();
        return;
      }
      if (openMenu) {
        e.preventDefault();
        closeMenuAndFocusBox();
        return;
      }
      if (editingQueueId || hasOpenCard) return;
      if (document.querySelector('[role="alertdialog"], [role="dialog"][aria-modal="true"]')) {
        return;
      }
      const activeEl = document.activeElement as HTMLElement | null;
      if (activeEl && activeEl !== textareaRef.current) {
        const tag = activeEl.tagName;
        if (
          tag === "INPUT" ||
          tag === "TEXTAREA" ||
          tag === "SELECT" ||
          activeEl.isContentEditable
        ) {
          return;
        }
        if (
          activeEl.closest('[role="menu"], [role="listbox"], [role="dialog"], [role="alertdialog"]')
        ) {
          return;
        }
      }
      e.preventDefault();
      onStop();
    };
    window.addEventListener("keydown", onWindowKeyDown);
    return () => window.removeEventListener("keydown", onWindowKeyDown);
  }, [
    busy,
    disabled,
    mentionOpen,
    openMenu,
    editingQueueId,
    hasOpenCard,
    onStop,
    closeMenuAndFocusBox,
  ]);

  const insertPin = useCallback(() => {
    const prefix = value && !value.endsWith("\n") ? `${value}\n` : value;
    onChange(`${prefix}!PIN -> `);
    setOpenMenu(null);
    textareaRef.current?.focus();
  }, [value, onChange]);

  const insertMentionFile = useCallback(
    (filePath: string) => {
      if (!mentionMatch) return;
      const before = value.slice(0, mentionMatch.start);
      const after = value.slice(mentionMatch.end);
      const suffix = after.startsWith(" ") ? "" : " ";
      const next = `${before}${filePath}${suffix}${after}`;
      const caretPos = before.length + filePath.length + suffix.length;
      onChange(next);
      setMentionMatch(null);
      setMentionFiles([]);
      window.requestAnimationFrame(() => {
        const el = textareaRef.current;
        if (el) {
          el.focus();
          el.setSelectionRange(caretPos, caretPos);
        }
      });
    },
    [mentionMatch, value, onChange],
  );

  const triggerAction = useCallback(
    (kind: "send" | "steer" | "queue" | "interrupt") => {
      const trimmed = value.trim();
      if (!trimmed || disabled) return;
      const nowMs = Date.now();
      const prev = lastSendRef.current;
      if (prev && prev.kind === kind && prev.value === value && nowMs - prev.at < 120) {
        return;
      }
      lastSendRef.current = { kind, value, at: nowMs };
      setOpenMenu(null);
      setMentionMatch(null);
      if (kind === "send") {
        onSend();
      } else if (kind === "steer") {
        if (supportsSteer && onSteer) onSteer();
        else if (onQueue) onQueue();
        else onSend();
      } else if (kind === "queue") {
        if (onQueue) onQueue();
        else onSend();
      } else if (kind === "interrupt") {
        if (supportsInterrupt && onInterrupt) onInterrupt();
      }
    },
    [value, disabled, onSend, onSteer, onQueue, onInterrupt, supportsSteer, supportsInterrupt],
  );

  const handleTextareaChange = (nextVal: string, selectionStart: number) => {
    lastSendRef.current = null;
    onChange(nextVal);
    if (onListFiles && !disabled) {
      setMentionMatch(findActiveMention(nextVal, selectionStart));
    }
  };

  const handleTextareaKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (disabled) return;

    // Never send on IME word confirmation (Japanese / Chinese / Korean)
    if (composingRef.current || e.nativeEvent.isComposing || e.keyCode === 229) {
      return;
    }

    // Handle @ file mention keyboard navigation first
    if (mentionOpen) {
      if (e.key === "Escape") {
        e.preventDefault();
        e.stopPropagation();
        setMentionMatch(null);
        return;
      }
      if (e.key === "ArrowDown" && mentionResultsCurrent && mentionFiles.length > 0) {
        e.preventDefault();
        setMentionIndex((idx) => (idx + 1) % mentionFiles.length);
        return;
      }
      if (e.key === "ArrowUp" && mentionResultsCurrent && mentionFiles.length > 0) {
        e.preventDefault();
        setMentionIndex((idx) => (idx - 1 + mentionFiles.length) % mentionFiles.length);
        return;
      }
      if (e.key === "Enter" || e.key === "Tab") {
        // While results are loading or belong to an older query, Enter/Tab must
        // neither send the message nor pick a stale result.
        if (!mentionResultsCurrent) {
          e.preventDefault();
          return;
        }
        if (mentionFiles.length > 0) {
          e.preventDefault();
          const chosen = mentionFiles[mentionIndex] ?? mentionFiles[0];
          if (chosen) insertMentionFile(chosen);
          return;
        }
      }
    }

    // Escape closes open menus first; only stops Mel when no menu or card is open
    if (e.key === "Escape") {
      if (openMenu) {
        e.preventDefault();
        e.stopPropagation();
        closeMenuAndFocusBox();
        return;
      }
      if (hasOpenCard) {
        return;
      }
      if (busy) {
        e.preventDefault();
        e.stopPropagation();
        onStop();
        return;
      }
      return;
    }

    // ArrowUp from empty box moves focus to open approval card
    if (e.key === "ArrowUp" && value === "" && !openMenu && onArrowUpFromEmpty) {
      if (onArrowUpFromEmpty()) {
        e.preventDefault();
      }
      return;
    }

    if (e.key !== "Enter") return;

    const hasMod = e.metaKey || e.ctrlKey;
    if (sendKeyMode === "enter") {
      // Shift+Enter always adds a newline
      if (e.shiftKey) return;
      if (hasMod) {
        e.preventDefault();
        if (!busy) {
          triggerAction("send");
        } else if (value.trim()) {
          triggerAction("queue");
        }
        return;
      }
      if (e.altKey) return;
      e.preventDefault();
      if (!busy) {
        triggerAction("send");
      } else if (value.trim()) {
        triggerAction("steer");
      }
    } else {
      // "Cmd+Enter sends" mode:
      // Enter adds a line; Cmd+Enter sends/corrects; Cmd+Shift+Enter queues.
      if (!hasMod) return;
      e.preventDefault();
      if (e.shiftKey) {
        if (busy) {
          if (value.trim()) triggerAction("queue");
        } else {
          triggerAction("send");
        }
        return;
      }
      if (!busy) {
        triggerAction("send");
      } else if (value.trim()) {
        triggerAction("steer");
      }
    }
  };

  // Waiting-message edit helpers
  const startEditQueued = (q: QueuedPrompt) => {
    setActiveQueueEdit({ queueId: q.queue_id, draft: q.prompt });
    void onEditQueued?.(q.queue_id, { held: true });
  };

  const cancelEditQueued = (q: QueuedPrompt) => {
    setActiveQueueEdit(null);
    void onEditQueued?.(q.queue_id, { held: false });
  };

  const saveEditQueued = async (q: QueuedPrompt, alsoSend = false) => {
    const trimmed = editQueueDraft.trim();
    if (!trimmed || savingQueueEdit) return;
    setSavingQueueEdit(true);
    try {
      const ok = await onEditQueued?.(q.queue_id, { prompt: trimmed, held: false });
      if (ok === false) {
        // Keep the editor and unsaved draft intact when Save fails.
        return;
      }
      setActiveQueueEdit(null);
      if (alsoSend) {
        await onSendQueued?.(q.queue_id);
      }
    } finally {
      setSavingQueueEdit(false);
    }
  };

  const moveQueued = (idx: number, delta: -1 | 1) => {
    if (!queuedPrompts || !onReorderQueued) return;
    const nextIdx = idx + delta;
    if (nextIdx < 0 || nextIdx >= queuedPrompts.length) return;
    const ids = queuedPrompts.map((q) => q.queue_id);
    const a = ids[idx];
    const b = ids[nextIdx];
    if (!a || !b) return;
    ids[idx] = b;
    ids[nextIdx] = a;
    void onReorderQueued(ids);
  };

  const clearHoldTimer = () => {
    if (holdTimerRef.current !== null) {
      window.clearTimeout(holdTimerRef.current);
      holdTimerRef.current = null;
    }
  };

  const handleSendButtonPointerDown = () => {
    if (!busy) return;
    holdTriggeredRef.current = false;
    clearHoldTimer();
    holdTimerRef.current = window.setTimeout(() => {
      holdTriggeredRef.current = true;
      setOpenMenu("send");
    }, 380);
  };

  const handleSendButtonClick = () => {
    if (holdTriggeredRef.current) {
      holdTriggeredRef.current = false;
      return;
    }
    if (!busy) {
      triggerAction("send");
    } else {
      triggerAction("steer");
    }
  };

  const showInterrupt = Boolean(supportsInterrupt && onInterrupt);
  const hasPlusMenuControls = Boolean(
    onTogglePlanMode || onChangeAgent || onVerifyNow || onCompact,
  );
  const resolvedAgentOptions = useMemo<readonly MonoOption[]>(
    () =>
      agentOptions && agentOptions.length > 0
        ? agentOptions
        : AGENTS.map((a) => ({ value: a.name, description: a.description })),
    [agentOptions],
  );
  const resolvedModelOptions = useMemo<readonly MonoOption[]>(() => {
    if (!modelOptions) return [];
    return modelOptions;
  }, [modelOptions]);

  const effectivePermissionMode: PermissionMode = permissionMode ?? "supervised";
  const permMeta = PERMISSION_MODE_META[effectivePermissionMode];
  const isFullAccess = effectivePermissionMode === "full_access";

  const hasContext = Boolean(
    contextWindow && contextWindow > 0 && ((contextTokens ?? 0) > 0 || (turns ?? 0) > 0),
  );
  const contextRatio =
    hasContext && contextWindow ? Math.min(1, (contextTokens ?? 0) / contextWindow) : null;
  const contextPctLabel = contextRatio !== null ? `${Math.round(contextRatio * 100)}%` : "–";

  const hasPausedQueued = Boolean(!busy && queuedPrompts?.some((q) => q.paused || q.held));

  const displayedModelSpec = pendingModel || model;
  const displayedModelName = shortModel(displayedModelSpec);

  const sendButtonLabel = busy
    ? supportsSteer
      ? "Correct Mel now"
      : "Queue message"
    : "Send prompt";

  const shortcutHint =
    sendKeyMode === "enter"
      ? busy
        ? supportsSteer
          ? "Enter corrects · ⌘Enter queues · Esc stops"
          : "Enter queues · Esc stops"
        : "Enter sends · Shift+Enter new line"
      : busy
        ? supportsSteer
          ? "⌘Enter corrects · ⌘⇧Enter queues · Esc stops"
          : "⌘Enter queues · Esc stops"
        : "⌘Enter sends · Enter new line";

  return (
    <div
      ref={containerRef}
      onKeyDown={(e) => {
        if (e.key === "Escape" && openMenu) {
          e.preventDefault();
          e.stopPropagation();
          setOpenMenu(null);
          textareaRef.current?.focus();
        }
      }}
      className="relative rounded-lg border border-input/80 bg-card shadow-panel transition-all focus-within:border-primary/50 focus-within:ring-2 focus-within:ring-primary/5"
    >
      {/* Waiting steers */}
      {pendingSteers && pendingSteers.length > 0 && (
        <div
          className="space-y-1 border-b border-border/50 bg-primary/5 px-3.5 py-2"
          aria-label="Waiting steers"
        >
          <p className="text-xs font-medium tracking-wide text-primary uppercase">
            Waiting for the next step ({pendingSteers.length})
          </p>
          {pendingSteers.map((s) => (
            <div
              key={s.steer_id}
              className="flex items-center gap-2 rounded bg-background/80 px-2.5 py-1 text-xs"
            >
              <CornerDownRight className="size-3 shrink-0 text-primary" />
              <span className="min-w-0 break-words [overflow-wrap:anywhere] text-foreground/90">
                {s.text}
              </span>
            </div>
          ))}
        </div>
      )}

      {/* Waiting / Paused queued messages */}
      {queuedPrompts && queuedPrompts.length > 0 && (
        <div
          className={cn(
            "space-y-1.5 border-b border-border/50 px-3.5 py-2",
            hasPausedQueued ? "bg-warning/10" : "bg-muted/30",
          )}
          aria-label="Queued messages"
        >
          <div className="flex items-center justify-between gap-2">
            <p className="text-xs font-medium tracking-wide text-muted-foreground uppercase">
              {hasPausedQueued
                ? `Paused (${queuedPrompts.length})`
                : `Waiting (${queuedPrompts.length})`}
            </p>
            {hasPausedQueued && (
              <span className="text-xs text-muted-foreground">
                Paused while editing — click Send to start
              </span>
            )}
          </div>
          {queuedPrompts.map((q, idx) => {
            const isEditing = editingQueueId === q.queue_id;
            const isPausedRow = !busy && Boolean(q.paused || q.held);
            return (
              <div
                key={q.queue_id}
                className="rounded border border-border/60 bg-background/90 px-2.5 py-1.5 text-xs"
              >
                {isEditing ? (
                  <div className="space-y-1.5">
                    <textarea
                      ref={editInputRef}
                      rows={Math.min(6, Math.max(2, editQueueDraft.split("\n").length))}
                      aria-label={`Edit text for waiting message ${idx + 1}`}
                      value={editQueueDraft}
                      onChange={(e) =>
                        setActiveQueueEdit({ queueId: q.queue_id, draft: e.target.value })
                      }
                      onKeyDown={(e) => {
                        if (e.nativeEvent.isComposing || e.keyCode === 229) return;
                        if (e.key === "Escape") {
                          e.preventDefault();
                          e.stopPropagation();
                          cancelEditQueued(q);
                        } else if (e.key === "Enter" && !e.shiftKey) {
                          e.preventDefault();
                          e.stopPropagation();
                          void saveEditQueued(q, false);
                        }
                      }}
                      className="w-full resize-y rounded border border-primary/50 bg-background px-2 py-1 text-xs leading-relaxed text-foreground outline-none"
                    />
                    <div className="flex flex-wrap items-center gap-1.5">
                      <Button
                        type="button"
                        size="sm"
                        className="h-6 px-2 text-xs"
                        disabled={!editQueueDraft.trim() || savingQueueEdit}
                        onClick={() => void saveEditQueued(q, false)}
                      >
                        Save
                      </Button>
                      {!busy && onSendQueued && (
                        <Button
                          type="button"
                          size="sm"
                          variant="secondary"
                          className="h-6 px-2 text-xs"
                          disabled={!editQueueDraft.trim() || savingQueueEdit}
                          onClick={() => void saveEditQueued(q, true)}
                        >
                          Save &amp; Send
                        </Button>
                      )}
                      <Button
                        type="button"
                        size="sm"
                        variant="ghost"
                        className="h-6 px-2 text-xs"
                        disabled={savingQueueEdit}
                        onClick={() => cancelEditQueued(q)}
                      >
                        Cancel
                      </Button>
                    </div>
                  </div>
                ) : (
                  <div className="flex flex-col gap-1.5" data-testid="waiting-message-row">
                    <div className="w-full min-w-0 break-words whitespace-pre-wrap [overflow-wrap:anywhere] text-foreground/90">
                      <span className="mr-1.5 font-mono text-xs text-muted-foreground">
                        #{idx + 1}
                      </span>
                      {q.prompt}
                    </div>
                    <div className="flex flex-wrap items-center gap-1">
                      {isPausedRow && <Tag tone="warning">Paused</Tag>}
                      {busy && q.held && <Tag tone="info">Held</Tag>}
                      <div className="ml-auto flex shrink-0 items-center gap-0.5">
                        {onSendQueued && (
                          <button
                            type="button"
                            onClick={() => void onSendQueued(q.queue_id)}
                            aria-label={`Send waiting message ${idx + 1}`}
                            title={busy ? "Send now as a correction" : "Start this message now"}
                            className="inline-flex h-6 items-center gap-1 rounded px-1.5 text-xs font-medium text-primary hover:bg-primary/10"
                          >
                            <Send className="size-3" />
                            <span>{busy ? "Send now" : "Send"}</span>
                          </button>
                        )}
                        {onEditQueued && (
                          <button
                            type="button"
                            onClick={() => startEditQueued(q)}
                            aria-label={`Edit waiting message ${idx + 1}`}
                            title="Edit waiting message (holds it until saved)"
                            className="inline-flex size-6 items-center justify-center rounded text-muted-foreground hover:bg-accent hover:text-foreground"
                          >
                            <Pencil className="size-3" />
                          </button>
                        )}
                        {onReorderQueued && queuedPrompts.length > 1 && (
                          <>
                            <button
                              type="button"
                              disabled={idx === 0}
                              onClick={() => moveQueued(idx, -1)}
                              aria-label={`Move waiting message ${idx + 1} up`}
                              title="Move up"
                              className="inline-flex size-6 items-center justify-center rounded text-muted-foreground hover:bg-accent hover:text-foreground disabled:opacity-35"
                            >
                              <ArrowUp className="size-3" />
                            </button>
                            <button
                              type="button"
                              disabled={idx === queuedPrompts.length - 1}
                              onClick={() => moveQueued(idx, 1)}
                              aria-label={`Move waiting message ${idx + 1} down`}
                              title="Move down"
                              className="inline-flex size-6 items-center justify-center rounded text-muted-foreground hover:bg-accent hover:text-foreground disabled:opacity-35"
                            >
                              <ArrowDown className="size-3" />
                            </button>
                          </>
                        )}
                        {onRemoveQueued && (
                          <button
                            type="button"
                            onClick={() => onRemoveQueued(q.queue_id)}
                            aria-label={`Remove queued message ${idx + 1}`}
                            title="Remove"
                            className="inline-flex size-6 items-center justify-center rounded text-muted-foreground hover:bg-accent hover:text-foreground"
                          >
                            <X className="size-3" />
                          </button>
                        )}
                      </div>
                    </div>
                  </div>
                )}
              </div>
            );
          })}
        </div>
      )}

      {/* @ file mention popover */}
      {mentionOpen && (
        <div
          role="listbox"
          aria-label="Project files"
          className="absolute right-2 bottom-full left-2 z-30 mb-1.5 max-h-56 overflow-y-auto rounded-lg border border-border bg-popover p-1 shadow-lg"
        >
          {!mentionResultsCurrent ? (
            <div className="px-2.5 py-2 text-xs text-muted-foreground">Searching files…</div>
          ) : mentionFiles.length === 0 ? (
            <div className="px-2.5 py-2 text-xs text-muted-foreground">
              No matching project files
            </div>
          ) : (
            mentionFiles.map((filePath, idx) => (
              <button
                key={filePath}
                type="button"
                role="option"
                aria-selected={idx === mentionIndex}
                onMouseDown={(e) => {
                  e.preventDefault();
                  insertMentionFile(filePath);
                }}
                onMouseEnter={() => setMentionIndex(idx)}
                className={cn(
                  "flex w-full items-center gap-2 rounded-md px-2.5 py-1.5 text-left font-mono text-xs transition-colors",
                  idx === mentionIndex
                    ? "bg-accent text-accent-foreground"
                    : "text-foreground hover:bg-accent/60",
                )}
              >
                <FileCode2 className="size-3.5 shrink-0 text-muted-foreground" />
                <span className="min-w-0 truncate">{filePath}</span>
              </button>
            ))
          )}
        </div>
      )}

      {/* Prompt textarea */}
      <textarea
        ref={textareaRef}
        rows={2}
        value={value}
        disabled={disabled}
        onCompositionStart={() => {
          composingRef.current = true;
        }}
        onCompositionEnd={() => {
          composingRef.current = false;
        }}
        onChange={(e) =>
          handleTextareaChange(e.target.value, e.target.selectionStart ?? e.target.value.length)
        }
        onClick={(e) => {
          if (onListFiles && !disabled) {
            const el = e.currentTarget;
            setMentionMatch(findActiveMention(el.value, el.selectionStart ?? el.value.length));
          }
        }}
        onKeyDown={handleTextareaKeyDown}
        aria-label="Prompt"
        placeholder={
          disabled && disabledReason
            ? disabledReason
            : busy
              ? supportsSteer
                ? onListFiles
                  ? "Type a correction or message… (@ for a file)"
                  : "Type a correction or message…"
                : onListFiles
                  ? "Type a message to queue next… (@ for a file)"
                  : "Type a message to queue next…"
              : onListFiles
                ? "Ask Mel… (@ for a file)"
                : "Ask Mel…"
        }
        className="block min-h-16 w-full resize-none bg-transparent px-4 pt-3.5 pb-2 text-sm leading-relaxed outline-hidden placeholder:text-muted-foreground/80 disabled:cursor-not-allowed disabled:opacity-60"
      />

      {/* Bottom toolbar inside the message box */}
      <div className="relative flex flex-wrap items-center gap-1.5 border-t border-border/50 px-2.5 py-2">
        {/* + menu (or fallback Pin button in compact VS Code mode) */}
        {hasPlusMenuControls ? (
          <div className="relative">
            <Button
              variant="ghost"
              size="icon"
              type="button"
              disabled={disabled}
              aria-label="More actions"
              aria-haspopup="menu"
              aria-expanded={openMenu === "plus"}
              title="Plan, agent, checks, shorten chat, pin rule"
              onClick={() => setOpenMenu((m) => (m === "plus" ? null : "plus"))}
              className="size-8 text-muted-foreground hover:text-foreground"
            >
              <Plus className="size-4" />
            </Button>
            {openMenu === "plus" && (
              <div
                ref={activeMenuRef}
                role="menu"
                aria-label="More actions menu"
                onKeyDown={(e) => handleMenuKeyDown(e, closeMenuAndFocusBox)}
                className="absolute bottom-full left-0 z-30 mb-1.5 w-64 max-w-[calc(100vw-2rem)] rounded-lg border border-border bg-popover p-1.5 shadow-lg"
              >
                {planModeSupported && onTogglePlanMode && (
                  <button
                    type="button"
                    role="menuitemcheckbox"
                    aria-checked={planMode}
                    disabled={busy}
                    title={busy ? "Cannot change plan mode while Mel is working" : undefined}
                    onClick={() => {
                      onTogglePlanMode(!planMode);
                      setOpenMenu(null);
                    }}
                    className="flex w-full items-center gap-2 rounded-md px-2.5 py-1.5 text-left text-xs text-foreground transition-colors hover:bg-accent disabled:cursor-not-allowed disabled:opacity-50"
                  >
                    <ClipboardList className="size-3.5 shrink-0 text-pinned" />
                    <span className="min-w-0 flex-1">
                      <span className="block font-medium">Plan first</span>
                      <span className="block text-xs text-muted-foreground">
                        {busy
                          ? "Unavailable while Mel is working"
                          : planMode
                            ? "On — click to turn off"
                            : "Write a plan before editing"}
                      </span>
                    </span>
                    {planMode && <Check className="size-3.5 shrink-0 text-pinned" />}
                  </button>
                )}
                {onVerifyNow && (
                  <button
                    type="button"
                    role="menuitem"
                    disabled={busy}
                    title={verifyStatus || "Run project checks now"}
                    onClick={() => {
                      onVerifyNow();
                      setOpenMenu(null);
                    }}
                    className="flex w-full items-center gap-2 rounded-md px-2.5 py-1.5 text-left text-xs text-foreground transition-colors hover:bg-accent disabled:cursor-not-allowed disabled:opacity-50"
                  >
                    <CheckCircle2 className="size-3.5 shrink-0 text-muted-foreground" />
                    <span className="min-w-0 flex-1">
                      <span className="block font-medium">Run project checks</span>
                      {verifyStatus && (
                        <span className="block truncate text-xs text-muted-foreground">
                          {verifyStatus}
                        </span>
                      )}
                    </span>
                  </button>
                )}
                {onCompact && (
                  <button
                    type="button"
                    role="menuitem"
                    disabled={busy || !hasEvents}
                    onClick={() => {
                      onCompact();
                      setOpenMenu(null);
                    }}
                    className="flex w-full items-center gap-2 rounded-md px-2.5 py-1.5 text-left text-xs text-foreground transition-colors hover:bg-accent disabled:cursor-not-allowed disabled:opacity-50"
                  >
                    <Package className="size-3.5 shrink-0 text-muted-foreground" />
                    <span className="font-medium">Shorten this chat</span>
                  </button>
                )}
                <button
                  type="button"
                  role="menuitem"
                  onClick={insertPin}
                  className="flex w-full items-center gap-2 rounded-md px-2.5 py-1.5 text-left text-xs text-foreground transition-colors hover:bg-accent"
                >
                  <Pin className="size-3.5 shrink-0 text-pinned" />
                  <span className="font-medium">Pin rule (!PIN)</span>
                </button>
                {onChangeAgent && (
                  <div className="mt-1 border-t border-border/60 pt-1">
                    <p className="px-2.5 py-1 text-xs font-medium text-muted-foreground">
                      Agent {busy ? "(available when idle)" : ""}
                    </p>
                    {resolvedAgentOptions.map((opt) => {
                      const active = agentName === opt.value;
                      return (
                        <button
                          key={opt.value}
                          type="button"
                          role="menuitemradio"
                          aria-checked={active}
                          disabled={busy || opt.disabled}
                          onClick={() => {
                            onChangeAgent(opt.value as AgentName);
                            setOpenMenu(null);
                          }}
                          className="flex w-full items-center gap-2 rounded-md px-2.5 py-1 text-left text-xs text-foreground transition-colors hover:bg-accent disabled:cursor-not-allowed disabled:opacity-50"
                        >
                          <span className="font-mono font-medium">{opt.label ?? opt.value}</span>
                          {opt.description && (
                            <span className="min-w-0 flex-1 truncate text-xs text-muted-foreground">
                              {opt.description}
                            </span>
                          )}
                          {active && <Check className="size-3.5 shrink-0 text-primary" />}
                        </button>
                      );
                    })}
                  </div>
                )}
              </div>
            )}
          </div>
        ) : (
          <Button
            variant="ghost"
            size="icon"
            type="button"
            disabled={disabled}
            onClick={insertPin}
            aria-label="Pin Rule (!PIN ->)"
            title="Pin rule"
            className="size-8 text-pinned hover:bg-pinned/10 hover:text-pinned"
          >
            <Pin className="size-3.5" />
          </Button>
        )}

        {/* Plan mode badge when active */}
        {planMode && (
          <button
            type="button"
            disabled={busy || !onTogglePlanMode}
            onClick={() => onTogglePlanMode?.(false)}
            title={
              busy ? "Plan mode is active for this turn" : "Plan mode is on — click to turn off"
            }
            className="inline-flex h-7 items-center gap-1 rounded-md border border-pinned/40 bg-pinned/10 px-2 text-xs font-medium text-pinned transition-colors hover:bg-pinned/20 disabled:opacity-80"
          >
            <ClipboardList className="size-3" />
            <span>Plan</span>
          </button>
        )}

        {/* Model selector (Web UI) or full model tag (VS Code) */}
        {onChangeModel ? (
          <div className="relative min-w-0">
            <button
              type="button"
              aria-label="Model"
              aria-haspopup="menu"
              aria-expanded={openMenu === "model"}
              title={
                pendingModel
                  ? `Switching to ${pendingModel} from the next message (currently ${model})`
                  : model
              }
              onClick={() => setOpenMenu((m) => (m === "model" ? null : "model"))}
              className="inline-flex h-8 max-w-full items-center gap-1.5 rounded-md px-2 font-mono text-xs text-foreground transition-colors hover:bg-accent"
            >
              <span className="max-w-[16rem] truncate">{displayedModelName}</span>
              {pendingModel && (
                <span className="shrink-0 rounded bg-info/15 px-1.5 py-0.5 font-sans text-xs font-medium text-info">
                  from the next message
                </span>
              )}
              <ChevronDown className="size-3 shrink-0 text-muted-foreground" />
            </button>
            {openMenu === "model" && (
              <div
                ref={activeMenuRef}
                role="menu"
                aria-label="Select model"
                onKeyDown={(e) => handleMenuKeyDown(e, closeMenuAndFocusBox)}
                className="absolute bottom-full left-0 z-30 mb-1.5 max-h-64 w-72 max-w-[calc(100vw-2rem)] overflow-y-auto rounded-lg border border-border bg-popover p-1 shadow-lg"
              >
                {busy && (
                  <p className="border-b border-border/60 px-2.5 py-1.5 text-xs text-muted-foreground">
                    Model changes take effect from the next message.
                  </p>
                )}
                {resolvedModelOptions.map((opt) => {
                  const isActive = opt.value === displayedModelSpec;
                  return (
                    <button
                      key={opt.value}
                      type="button"
                      role="menuitemradio"
                      aria-checked={isActive}
                      disabled={opt.disabled}
                      title={opt.title ?? opt.value}
                      onClick={() => {
                        onChangeModel(opt.value);
                        setOpenMenu(null);
                      }}
                      className="flex w-full items-center gap-2 rounded-md px-2.5 py-1.5 text-left font-mono text-xs text-foreground transition-colors hover:bg-accent disabled:cursor-not-allowed disabled:opacity-50"
                    >
                      <span className="min-w-0 flex-1 truncate">
                        {opt.label ?? shortModel(opt.value)}
                      </span>
                      {opt.description && (
                        <span className="shrink-0 font-sans text-xs text-muted-foreground">
                          {opt.description}
                        </span>
                      )}
                      {isActive && <Check className="size-3.5 shrink-0 text-primary" />}
                    </button>
                  );
                })}
              </div>
            )}
          </div>
        ) : (
          <span className="hidden sm:inline-flex" title={model}>
            <Tag>{displayedModelName}</Tag>
          </span>
        )}

        {/* Permission mode selector */}
        {onChangePermissionMode && (
          <div className="relative">
            <button
              type="button"
              aria-label="Permission mode"
              aria-haspopup="menu"
              aria-expanded={openMenu === "permission"}
              title={permMeta.description}
              onClick={() => setOpenMenu((m) => (m === "permission" ? null : "permission"))}
              className={cn(
                "inline-flex h-8 items-center gap-1 rounded-md px-2 text-xs font-medium transition-colors",
                isFullAccess
                  ? "border border-warning/45 bg-warning/15 text-warning hover:bg-warning/20"
                  : "text-muted-foreground hover:bg-accent hover:text-foreground",
              )}
            >
              <Shield className="size-3 shrink-0" />
              <span>{permMeta.label}</span>
              <ChevronDown className="size-3 shrink-0 opacity-70" />
            </button>
            {openMenu === "permission" && (
              <div
                ref={activeMenuRef}
                role="menu"
                aria-label="Select permission level"
                onKeyDown={(e) => handleMenuKeyDown(e, closeMenuAndFocusBox)}
                className="absolute bottom-full left-0 z-30 mb-1.5 w-64 max-w-[calc(100vw-2rem)] rounded-lg border border-border bg-popover p-1 shadow-lg"
              >
                {(
                  [
                    "supervised",
                    "auto_edits",
                    "full_access",
                  ] as const satisfies readonly PermissionMode[]
                ).map((mode) => {
                  const meta = PERMISSION_MODE_META[mode];
                  const isDisabled = mode === "full_access" && !allowApiAutoApprove;
                  const active = effectivePermissionMode === mode;
                  return (
                    <button
                      key={mode}
                      type="button"
                      role="menuitemradio"
                      aria-checked={active}
                      disabled={isDisabled}
                      onClick={() => {
                        onChangePermissionMode(mode);
                        setOpenMenu(null);
                      }}
                      className="flex w-full items-start gap-2 rounded-md px-2.5 py-1.5 text-left text-xs transition-colors hover:bg-accent disabled:cursor-not-allowed disabled:opacity-50"
                    >
                      <span className="min-w-0 flex-1">
                        <span
                          className={cn(
                            "block font-medium",
                            mode === "full_access" ? "text-warning" : "text-foreground",
                          )}
                        >
                          {meta.label}
                        </span>
                        <span className="block text-xs text-muted-foreground">
                          {isDisabled ? "Requires --allow-api-auto-approve" : meta.description}
                        </span>
                      </span>
                      {active && <Check className="mt-0.5 size-3.5 shrink-0 text-primary" />}
                    </button>
                  );
                })}
              </div>
            )}
          </div>
        )}

        {/* Context fullness & usage popover trigger */}
        {usage && (
          <div className="relative">
            <button
              type="button"
              aria-label="Context and usage"
              aria-haspopup="dialog"
              aria-expanded={openMenu === "usage"}
              title="Tokens, context, and cost"
              onClick={() => setOpenMenu((m) => (m === "usage" ? null : "usage"))}
              className="inline-flex h-8 items-center gap-1.5 rounded-md px-2 font-mono text-xs text-muted-foreground transition-colors hover:bg-accent hover:text-foreground"
            >
              <ContextRing ratio={contextRatio} />
              <span>{contextPctLabel}</span>
            </button>
            {openMenu === "usage" && (
              <div
                role="dialog"
                aria-label="Live usage"
                className="absolute right-0 bottom-full z-30 mb-1.5 w-72 max-w-[calc(100vw-2rem)] space-y-2 rounded-lg border border-border bg-popover p-3 text-xs shadow-lg sm:right-auto sm:left-0"
              >
                <div className="flex items-center justify-between">
                  <span className="font-medium text-foreground">Chat usage</span>
                  <Tag>
                    {usage.requests} {usage.requests === 1 ? "request" : "requests"}
                  </Tag>
                </div>
                <div className="space-y-1 font-mono text-xs text-muted-foreground">
                  <div className="flex justify-between gap-2">
                    <span>Input / Output</span>
                    <span className="text-foreground">
                      {formatTokens(usage.input_tokens)} in · {formatTokens(usage.output_tokens)}{" "}
                      out
                    </span>
                  </div>
                  <div className="flex justify-between gap-2">
                    <span>Cache hit</span>
                    <span className="text-success">
                      {formatCacheHitPct(usage.input_tokens, usage.cache_read_tokens, {
                        cacheWriteTokens: usage.cache_write_tokens,
                        modelSpec: model,
                      })}
                    </span>
                  </div>
                  {contextWindow && contextWindow > 0 ? (
                    <div className="flex justify-between gap-2">
                      <span>Context</span>
                      <span className="text-foreground">
                        {hasContext
                          ? `${formatTokens(contextTokens ?? 0)} / ${formatTokens(contextWindow)} (${contextPctLabel})`
                          : `0 / ${formatTokens(contextWindow)}`}
                      </span>
                    </div>
                  ) : null}
                </div>
                {budget && (
                  <div
                    aria-label="Session cost and budget"
                    className="space-y-1.5 border-t border-border/60 pt-2 font-mono text-xs text-muted-foreground"
                  >
                    {budget.session_cost_usd !== null || budget.turn_cost_usd !== null ? (
                      <div className="flex justify-between gap-2">
                        <span>Cost (turn / chat)</span>
                        <span className="text-foreground">
                          {formatUsd(budget.turn_cost_usd)} / {formatUsd(budget.session_cost_usd)}
                        </span>
                      </div>
                    ) : (
                      <div className="flex justify-between gap-2">
                        <span>Chat tokens</span>
                        <span className="text-foreground">
                          {formatTokens(budget.session_tokens)} tok
                        </span>
                      </div>
                    )}
                    {budget.progress_ratio !== null && (
                      <div
                        className="flex items-center gap-2"
                        title={budget.progress_label ?? "Budget usage"}
                      >
                        <span
                          role="progressbar"
                          aria-label="Budget progress"
                          aria-valuemin={0}
                          aria-valuemax={100}
                          aria-valuenow={Math.min(100, Math.round(budget.progress_ratio * 100))}
                          className="inline-block h-1.5 flex-1 overflow-hidden rounded-full bg-muted"
                        >
                          <span
                            className={`block h-full transition-all ${
                              budget.progress_ratio >= 1
                                ? "bg-destructive"
                                : budget.progress_ratio >= 0.8
                                  ? "bg-warning"
                                  : "bg-primary"
                            }`}
                            style={{
                              width: `${Math.min(100, Math.max(2, Math.round(budget.progress_ratio * 100)))}%`,
                            }}
                          />
                        </span>
                        <span className="shrink-0 text-xs">
                          {budget.progress_label ?? `${Math.round(budget.progress_ratio * 100)}%`}
                        </span>
                      </div>
                    )}
                  </div>
                )}
              </div>
            )}
          </div>
        )}

        {/* Subtle shortcut hint on wide screens */}
        {!hasPlusMenuControls && (
          <span className="ml-1 hidden text-xs text-muted-foreground lg:inline">
            {shortcutHint}
          </span>
        )}

        {/* Right side: Stop (always visible while busy) + single Send button (with menu while busy) */}
        <div className="ml-auto flex items-center gap-1.5">
          {busy && (
            <Button
              size="sm"
              variant="outline"
              type="button"
              className="h-8 gap-1.5 px-2.5 text-xs"
              aria-label="Stop"
              title="Stop Mel (Esc)"
              onClick={onStop}
            >
              <Square className="size-3 fill-current" /> Stop
            </Button>
          )}
          <div className="relative inline-flex items-center">
            <Button
              size="sm"
              type="button"
              className={cn(
                "h-8 gap-1.5 px-3 text-xs",
                busy ? "rounded-r-none" : "rounded-lg px-3.5",
              )}
              disabled={disabled || !value.trim()}
              aria-label={sendButtonLabel}
              title={
                busy
                  ? `${shortcutHint} · Right-click, hold, or press ↓ for more options`
                  : shortcutHint
              }
              onClick={handleSendButtonClick}
              onContextMenu={(e) => {
                if (!busy) return;
                e.preventDefault();
                setOpenMenu((m) => (m === "send" ? null : "send"));
              }}
              onPointerDown={handleSendButtonPointerDown}
              onPointerUp={clearHoldTimer}
              onPointerLeave={clearHoldTimer}
              onPointerCancel={clearHoldTimer}
              onKeyDown={(e) => {
                if (busy && e.key === "ArrowDown") {
                  e.preventDefault();
                  setOpenMenu("send");
                }
              }}
            >
              {busy ? (
                <>
                  <CornerDownRight className="size-3.5" />
                  <span>{supportsSteer ? "Send" : "Queue"}</span>
                </>
              ) : (
                <>
                  <span>Send</span>
                  <ArrowUp className="size-3.5" />
                </>
              )}
            </Button>
            {busy && (
              <Button
                size="sm"
                type="button"
                className="h-8 rounded-l-none border-l border-primary-foreground/20 px-1.5 text-xs"
                disabled={disabled || !value.trim()}
                aria-label="More send options"
                aria-haspopup="menu"
                aria-expanded={openMenu === "send"}
                title="Correct now, queue for later, or interrupt"
                onClick={() => setOpenMenu((m) => (m === "send" ? null : "send"))}
                onKeyDown={(e) => {
                  if (e.key === "ArrowDown") {
                    e.preventDefault();
                    setOpenMenu("send");
                  }
                }}
              >
                <ChevronDown className="size-3.5" />
              </Button>
            )}
            {busy && openMenu === "send" && (
              <div
                ref={activeMenuRef}
                role="menu"
                aria-label="Send options"
                onKeyDown={(e) => handleMenuKeyDown(e, closeMenuAndFocusBox)}
                className="absolute right-0 bottom-full z-30 mb-1.5 w-60 max-w-[calc(100vw-2rem)] rounded-lg border border-border bg-popover p-1 shadow-lg"
              >
                {onSteer && supportsSteer && (
                  <button
                    type="button"
                    role="menuitem"
                    disabled={!value.trim()}
                    onClick={() => triggerAction("steer")}
                    className="flex w-full items-start gap-2 rounded-md px-2.5 py-1.5 text-left text-xs text-foreground transition-colors hover:bg-accent disabled:opacity-50"
                  >
                    <CornerDownRight className="mt-0.5 size-3.5 shrink-0 text-primary" />
                    <span>
                      <span className="block font-medium">Correct now</span>
                      <span className="block text-xs text-muted-foreground">
                        Send at Mel&apos;s next step
                      </span>
                    </span>
                  </button>
                )}
                {onQueue && (
                  <button
                    type="button"
                    role="menuitem"
                    disabled={!value.trim()}
                    onClick={() => triggerAction("queue")}
                    className="flex w-full items-start gap-2 rounded-md px-2.5 py-1.5 text-left text-xs text-foreground transition-colors hover:bg-accent disabled:opacity-50"
                  >
                    <ListPlus className="mt-0.5 size-3.5 shrink-0 text-muted-foreground" />
                    <span>
                      <span className="block font-medium">Wait until done</span>
                      <span className="block text-xs text-muted-foreground">
                        Run as the next turn
                      </span>
                    </span>
                  </button>
                )}
                {showInterrupt && (
                  <button
                    type="button"
                    role="menuitem"
                    disabled={!value.trim()}
                    onClick={() => triggerAction("interrupt")}
                    className="flex w-full items-start gap-2 rounded-md px-2.5 py-1.5 text-left text-xs text-foreground transition-colors hover:bg-accent disabled:opacity-50"
                  >
                    <Zap className="mt-0.5 size-3.5 shrink-0 text-warning" />
                    <span>
                      <span className="block font-medium">Stop and do this instead</span>
                      <span className="block text-xs text-muted-foreground">
                        Cancels the current step and runs now
                      </span>
                    </span>
                  </button>
                )}
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
