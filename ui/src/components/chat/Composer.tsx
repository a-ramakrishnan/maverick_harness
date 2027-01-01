import { ArrowUp, CornerDownRight, ListPlus, Pin, Square, X, Zap } from "lucide-react";
import { useEffect, useRef } from "react";

import type { PendingSteer, QueuedPrompt } from "@/api/client";
import { Tag } from "@/components/common/Tag";
import { Button } from "@/components/ui/button";
import { shortModel } from "@/lib/harness/models";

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
  supportsSteer = true,
  supportsInterrupt = true,
  busy,
  disabled = false,
  disabledReason,
  model,
  focusTick,
  onArrowUpFromEmpty,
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
  supportsSteer?: boolean | undefined;
  supportsInterrupt?: boolean | undefined;
  busy: boolean;
  disabled?: boolean | undefined;
  disabledReason?: string | undefined;
  model: string;
  focusTick?: number | undefined;
  onArrowUpFromEmpty?: (() => boolean) | undefined;
}) {
  const ref = useRef<HTMLTextAreaElement>(null);

  useEffect(() => {
    if (focusTick && focusTick > 0) ref.current?.focus();
  }, [focusTick]);

  // Grow with the text, up to a cap.
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 220)}px`;
  }, [value]);

  const insertPin = () => {
    const prefix = value && !value.endsWith("\n") ? `${value}\n` : value;
    onChange(`${prefix}!PIN -> `);
    ref.current?.focus();
  };

  const showInterrupt = Boolean(supportsInterrupt && onInterrupt);
  const steerTitle = supportsSteer
    ? "Send at Mel's next step without stopping the current work (⌘Enter)"
    : "Stop the current turn and run this message";

  return (
    <div className="rounded-lg border border-input/80 bg-card shadow-panel transition-all focus-within:border-primary/50 focus-within:ring-2 focus-within:ring-primary/5">
      {pendingSteers && pendingSteers.length > 0 && (
        <div
          className="space-y-1 border-b border-border/50 bg-primary/5 px-4 py-2"
          aria-label="Waiting steers"
        >
          <p className="text-xs font-medium uppercase tracking-wide text-primary">
            Waiting for the next step ({pendingSteers.length})
          </p>
          {pendingSteers.map((s) => (
            <div
              key={s.steer_id}
              className="flex items-center gap-2 rounded bg-background/80 px-2.5 py-1 text-xs"
            >
              <CornerDownRight className="size-3 shrink-0 text-primary" />
              <span className="truncate text-foreground/90">{s.text}</span>
            </div>
          ))}
        </div>
      )}
      {queuedPrompts && queuedPrompts.length > 0 && (
        <div
          className="space-y-1 border-b border-border/50 bg-muted/30 px-4 py-2"
          aria-label="Queued messages"
        >
          <p className="text-xs font-medium uppercase tracking-wide text-muted-foreground">
            Queued ({queuedPrompts.length})
          </p>
          {queuedPrompts.map((q, idx) => (
            <div
              key={q.queue_id}
              className="flex items-center justify-between gap-2 rounded bg-background/80 px-2.5 py-1 text-xs"
            >
              <span className="truncate text-foreground/90">
                <span className="mr-1.5 font-mono text-xs text-muted-foreground">#{idx + 1}</span>
                {q.prompt}
              </span>
              {onRemoveQueued && (
                <button
                  type="button"
                  onClick={() => onRemoveQueued(q.queue_id)}
                  aria-label={`Remove queued message ${idx + 1}`}
                  className="shrink-0 text-muted-foreground hover:text-foreground"
                >
                  <X className="size-3" />
                </button>
              )}
            </div>
          ))}
        </div>
      )}
      <textarea
        ref={ref}
        rows={2}
        value={value}
        disabled={disabled}
        onChange={(e) => onChange(e.target.value)}
        onKeyDown={(e) => {
          if (disabled) return;
          if (e.key === "ArrowUp" && value === "" && onArrowUpFromEmpty) {
            if (onArrowUpFromEmpty()) {
              e.preventDefault();
            }
            return;
          }
          if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) {
            e.preventDefault();
            if (!busy) {
              onSend();
            } else if (value.trim()) {
              if (supportsSteer && onSteer) {
                onSteer();
              } else if (onQueue) {
                onQueue();
              }
            }
          }
        }}
        aria-label="Prompt"
        placeholder={
          disabled && disabledReason
            ? disabledReason
            : busy
              ? supportsSteer
                ? "Type to steer at the next step, queue for later, or interrupt..."
                : "Type to queue next or steer the running turn..."
              : "Ask Mel to inspect, edit, or test..."
        }
        className="block min-h-16 w-full resize-none bg-transparent px-5 pt-4 pb-2 text-sm leading-relaxed outline-hidden placeholder:text-muted-foreground/80 disabled:cursor-not-allowed disabled:opacity-60"
      />
      <div className="flex flex-wrap items-center gap-2 border-t border-border/50 px-3 py-2.5">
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
        <Tag className="hidden sm:inline-flex">{shortModel(model)}</Tag>
        <span className="ml-1 hidden text-xs text-muted-foreground md:inline">
          {busy ? (supportsSteer ? "⌘ Enter to steer" : "⌘ Enter to queue") : "⌘ Enter to send"}
        </span>
        {busy ? (
          <div className="ml-auto flex flex-wrap items-center gap-1.5">
            {onSteer && (
              <Button
                size="sm"
                type="button"
                className="h-9 gap-1.5 px-3 text-xs"
                disabled={!value.trim()}
                onClick={onSteer}
                aria-label="Steer turn"
                title={steerTitle}
              >
                <CornerDownRight className="size-3.5" /> Steer
              </Button>
            )}
            {onQueue && (
              <Button
                size="sm"
                variant="outline"
                type="button"
                className="h-9 gap-1.5 px-3 text-xs"
                disabled={!value.trim()}
                onClick={onQueue}
                aria-label="Queue message"
                title="Run as a separate turn after Mel finishes"
              >
                <ListPlus className="size-3.5" /> Queue
              </Button>
            )}
            {showInterrupt && (
              <Button
                size="sm"
                variant="outline"
                type="button"
                className="h-9 gap-1.5 px-3 text-xs"
                disabled={!value.trim()}
                onClick={onInterrupt}
                aria-label="Interrupt turn"
                title="Stops the running command and runs your message now"
              >
                <Zap className="size-3.5" /> Interrupt
              </Button>
            )}
            <Button
              size="sm"
              variant="outline"
              type="button"
              className="h-9 gap-1.5 px-3 text-xs"
              onClick={onStop}
            >
              <Square className="size-3 fill-current" /> Stop
            </Button>
          </div>
        ) : (
          <Button
            size="sm"
            className="ml-auto h-9 gap-2 rounded-lg px-4 text-xs"
            disabled={disabled || !value.trim()}
            onClick={onSend}
            aria-label="Send prompt"
          >
            Send <ArrowUp className="size-3.5" />
          </Button>
        )}
      </div>
    </div>
  );
}
