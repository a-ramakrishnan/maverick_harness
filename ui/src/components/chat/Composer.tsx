import { ArrowUp, Pin, Square } from "lucide-react";
import { useEffect, useRef } from "react";

import { Tag } from "@/components/common/Tag";
import { Button } from "@/components/ui/button";
import { shortModel } from "@/lib/harness/models";

export function Composer({
  value,
  onChange,
  onSend,
  onStop,
  busy,
  model,
  focusTick,
}: {
  value: string;
  onChange: (value: string) => void;
  onSend: () => void;
  onStop: () => void;
  busy: boolean;
  model: string;
  focusTick?: number | undefined;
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

  return (
    <div className="rounded-lg border border-input/80 bg-card shadow-panel transition-all focus-within:border-primary/50 focus-within:ring-2 focus-within:ring-primary/5">
      <textarea
        ref={ref}
        rows={2}
        value={value}
        onChange={(e) => onChange(e.target.value)}
        onKeyDown={(e) => {
          if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) {
            e.preventDefault();
            if (!busy) onSend();
          }
        }}
        aria-label="Prompt"
        placeholder="Ask Mel to inspect, edit, or test..."
        className="block min-h-16 w-full resize-none bg-transparent px-5 pt-4 pb-2 text-sm leading-relaxed outline-hidden placeholder:text-muted-foreground/80"
      />
      <div className="flex items-center gap-2 border-t border-border/50 px-3 py-2.5">
        <Button
          variant="ghost"
          size="icon"
          type="button"
          onClick={insertPin}
          aria-label="Pin Rule (!PIN ->)"
          title="Pin rule"
          className="size-8 text-pinned hover:bg-pinned/10 hover:text-pinned"
        >
          <Pin className="size-3.5" />
        </Button>
        <Tag className="hidden sm:inline-flex">{shortModel(model)}</Tag>
        <span className="ml-1 hidden text-[10px] text-muted-foreground md:inline">
          ⌘ Enter to send
        </span>
        {busy ? (
          <Button
            size="sm"
            variant="outline"
            className="ml-auto h-9 gap-1.5 px-4 text-xs"
            onClick={onStop}
          >
            <Square className="size-3 fill-current" /> Stop
          </Button>
        ) : (
          <Button
            size="sm"
            className="ml-auto h-9 gap-2 rounded-lg px-4 text-xs"
            disabled={!value.trim()}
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
