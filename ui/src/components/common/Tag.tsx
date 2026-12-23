import type { ReactNode } from "react";

import type { AgentName, FailureKind, SessionInfo } from "@/api/client";
import { cn } from "@/lib/utils";

export type Tone =
  "neutral" | "success" | "warning" | "info" | "pinned" | "delegate" | "compact" | "danger";

const TONES: Record<Tone, string> = {
  neutral: "border-border bg-muted text-muted-foreground",
  success: "border-success/30 bg-success/10 text-success",
  warning: "border-warning/30 bg-warning/10 text-warning",
  info: "border-info/30 bg-info/10 text-info",
  pinned: "border-pinned/30 bg-pinned/10 text-pinned",
  delegate: "border-delegate/30 bg-delegate/10 text-delegate",
  compact: "border-compact/30 bg-compact/10 text-compact",
  danger: "border-destructive/30 bg-destructive/10 text-destructive",
};

/** Small monospace badge. */
export function Tag({
  tone = "neutral",
  className,
  children,
}: {
  tone?: Tone;
  className?: string;
  children: ReactNode;
}) {
  return (
    <span
      className={cn(
        "inline-flex shrink-0 items-center gap-1 rounded border px-1.5 py-0.5 font-mono text-[10px] leading-3.5 font-medium whitespace-nowrap",
        TONES[tone],
        className,
      )}
    >
      {children}
    </span>
  );
}

const AGENT_TONES: Record<string, Tone> = {
  build: "success",
  plan: "pinned",
  explore: "info",
  reviewer: "warning",
};

export function AgentTag({ agent }: { agent: AgentName | string }) {
  return <Tag tone={AGENT_TONES[agent] ?? "neutral"}>{agent}</Tag>;
}

export function FailureTag({ kind }: { kind: FailureKind }) {
  return <Tag tone={kind === "ok" ? "success" : "danger"}>{kind}</Tag>;
}

const STATUS: Record<SessionInfo["status"], { label: string; dot: string }> = {
  running: { label: "running", dot: "bg-info animate-pulse" },
  awaiting_approval: { label: "awaiting approval", dot: "bg-warning" },
  awaiting_input: { label: "waiting for your answer", dot: "bg-primary animate-pulse" },
  idle: { label: "idle", dot: "bg-muted-foreground/50" },
  error: { label: "error", dot: "bg-destructive" },
};

export function StatusDot({ status }: { status: SessionInfo["status"] }) {
  const s = STATUS[status];
  return (
    <span
      role="img"
      aria-label={s.label}
      title={s.label}
      className={cn("inline-block size-2 shrink-0 rounded-full", s.dot)}
    />
  );
}
