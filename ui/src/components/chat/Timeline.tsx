import {
  AlertOctagon,
  Ban,
  Bot,
  Brain,
  Check,
  CheckCircle2,
  ChevronRight,
  CircleSlash,
  Clock,
  CornerDownRight,
  Folder,
  ListTodo,
  Loader2,
  MessageSquareText,
  Package,
  Pin,
  Repeat,
  ShieldCheck,
  Undo2,
  Workflow,
  X,
} from "lucide-react";
import { memo, useEffect, useRef, useState, type ReactNode, type Ref } from "react";

import type { TurnStageKind } from "@/api/client";
import { Markdown } from "@/components/common/Markdown";
import { AgentTag, FailureTag, Tag } from "@/components/common/Tag";
import { Button } from "@/components/ui/button";
import {
  formatDateTimeTooltip,
  formatDuration,
  formatTime,
  formatTokens,
  prettyJson,
  summarizeArgs,
} from "@/lib/harness/format";
import { renderLiveCommandOutput } from "@/lib/harness/liveOutput";
import { shortModel } from "@/lib/harness/models";
import { pinRule } from "@/lib/harness/pins";
import type { StepPermissionInfo, TimelineItem, ToolStatus } from "@/lib/harness/timeline";
import {
  formatTurnStageLabel,
  formatTurnStepSummary,
  type ChatTurn,
  type ReadGroupStepRow,
  type SingleStepRow,
  type StepRow,
} from "@/lib/harness/turns";
import { formatCacheHitPct } from "@/lib/harness/usage";
import { isNearBottom } from "@/lib/harness/useTimelineAutoScroll";
import { cn } from "@/lib/utils";

function StatusIcon({ status }: { status: ToolStatus }) {
  if (status === "running") {
    return <Loader2 className="size-3.5 shrink-0 animate-spin text-info" aria-label="Running" />;
  }
  if (status === "ok")
    return <Check className="size-3.5 shrink-0 text-success" aria-label="Succeeded" />;
  if (status === "refused")
    return <Ban className="size-3.5 shrink-0 text-destructive" aria-label="Refused" />;
  if (status === "error")
    return <X className="size-3.5 shrink-0 text-destructive" aria-label="Failed" />;
  return <CircleSlash className="size-3.5 shrink-0 text-muted-foreground" aria-label="Stopped" />;
}

const DIAGNOSTICS = "⚠️ Diagnostics:";

/** Monospace tool output; anything from a diagnostics marker on is shown as a warning. */
export function ToolOutput({ output }: { output: string }) {
  const at = output.indexOf(DIAGNOSTICS);
  const body = at === -1 ? output : output.slice(0, at).trimEnd();
  return (
    <div className="overflow-hidden rounded-md border border-border bg-background font-mono text-xs leading-relaxed">
      {body && <pre className="overflow-x-auto px-3 py-2 whitespace-pre-wrap">{body}</pre>}
      {at !== -1 && (
        <pre className="overflow-x-auto border-t border-warning/30 bg-warning/10 px-3 py-2 whitespace-pre-wrap text-warning">
          {output.slice(at)}
        </pre>
      )}
    </div>
  );
}

function Section({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div>
      <p className="mb-1 text-xs font-medium tracking-wide text-muted-foreground uppercase">
        {label}
      </p>
      {children}
    </div>
  );
}

function StepPermissionDetail({ decision }: { decision: StepPermissionInfo }) {
  const { label, tone } = formatOutcomeLabel(decision.outcome, decision.source);
  const who = formatDeciderLabel(decision.decided_by);
  const why =
    decision.source === "project_allowlist"
      ? "allowed for this project"
      : decision.source === "read_only_command"
        ? "read-only command"
        : decision.source === "git_viewing_session"
          ? "Git viewing (session)"
          : decision.reason || decision.source;
  return (
    <Section label="Permission">
      <div className="flex flex-wrap items-center gap-1.5 rounded-md border border-border/70 bg-muted/40 px-2.5 py-1.5 font-mono text-xs text-muted-foreground">
        <ShieldCheck className="size-3.5 shrink-0 text-muted-foreground" />
        <Tag tone={tone}>{label}</Tag>
        {decision.risk_class && <Tag>{decision.risk_class}</Tag>}
        <span>by {who}</span>
        {why && (
          <span className="min-w-0 break-words" title={decision.reason || decision.source}>
            · {why}
          </span>
        )}
      </div>
    </Section>
  );
}

function Collapsible({
  header,
  children,
  className,
  defaultOpen = false,
}: {
  header: ReactNode;
  children: ReactNode;
  className?: string;
  defaultOpen?: boolean;
}) {
  const [open, setOpen] = useState(defaultOpen);
  return (
    <div className={cn("overflow-hidden rounded-lg border bg-card shadow-xs", className)}>
      <Button
        variant="ghost"
        type="button"
        aria-expanded={open}
        onClick={() => setOpen((o) => !o)}
        className="h-auto min-h-10 w-full justify-start gap-2 rounded-none px-3 py-2 text-left font-normal whitespace-normal hover:bg-accent/50"
      >
        {header}
        <ChevronRight
          className={cn(
            "ml-auto size-3.5 shrink-0 text-muted-foreground transition-transform",
            open && "rotate-90",
          )}
        />
      </Button>
      {open && <div className="space-y-3 border-t border-inherit px-3 py-3">{children}</div>}
    </div>
  );
}

function UserCard({ item }: { item: Extract<TimelineItem, { kind: "user" }> }) {
  return (
    <div className="ml-auto w-[96%] min-w-0 max-w-full overflow-hidden rounded-lg border border-border bg-muted/60 px-4 py-3">
      <div className="mb-1.5 flex items-center gap-2 text-xs text-muted-foreground">
        <span className="font-medium text-foreground">You</span>
        <span aria-hidden>→</span>
        <AgentTag agent={item.agent_name} />
        <span className="ml-auto font-mono" title={formatDateTimeTooltip(item.ts)}>
          {formatTime(item.ts)}
        </span>
      </div>
      <div className="min-w-0 space-y-1 text-sm leading-relaxed">
        {item.prompt.split("\n").map((line, i) => {
          const rule = pinRule(line);
          return rule ? (
            <p
              key={i}
              className="flex min-w-0 items-start gap-2 rounded-md border border-pinned/30 bg-pinned/10 px-2 py-1"
            >
              <Tag tone="pinned" className="mt-0.5 shrink-0">
                PINNED
              </Tag>
              <span className="min-w-0 break-words [overflow-wrap:anywhere] font-mono text-xs text-pinned">
                {rule}
              </span>
            </p>
          ) : (
            <p key={i} className="break-words [overflow-wrap:anywhere] whitespace-pre-wrap">
              {line}
            </p>
          );
        })}
      </div>
    </div>
  );
}

function ToolCard({ item }: { item: Extract<TimelineItem, { kind: "tool" }> }) {
  const hasDiagnostics = item.output?.includes(DIAGNOSTICS) ?? false;
  return (
    <Collapsible
      className={item.status === "refused" ? "border-destructive/35" : "border-border"}
      header={
        <>
          <StatusIcon status={item.status} />
          <span className="shrink-0 font-mono text-xs font-medium">{item.tool_name}</span>
          <span className="min-w-0 truncate font-mono text-xs text-muted-foreground">
            {summarizeArgs(item.args)}
          </span>
          {item.status === "refused" && <Tag tone="danger">refused</Tag>}
          {item.status === "error" && (
            <Tag tone="danger">
              {item.exitCode !== undefined && item.exitCode !== 0
                ? `exit ${item.exitCode}`
                : "failed"}
            </Tag>
          )}
          {hasDiagnostics && <Tag tone="warning">diagnostics</Tag>}
          {item.durationMs !== undefined && item.durationMs > 2000 && (
            <span className="ml-auto shrink-0 font-mono text-xs text-muted-foreground tabular-nums">
              {formatDuration(item.durationMs)}
            </span>
          )}
        </>
      }
    >
      {item.decision && <StepPermissionDetail decision={item.decision} />}
      <Section label="Arguments">
        <pre className="overflow-x-auto rounded-md border border-border bg-background px-3 py-2 font-mono text-xs leading-relaxed">
          {prettyJson(item.args)}
        </pre>
      </Section>
      <Section label="Output">
        {item.output === null ? (
          <p className="font-mono text-xs text-muted-foreground">
            {item.status === "running" ? "Running…" : "No output: the call was stopped."}
          </p>
        ) : (
          <ToolOutput output={item.output} />
        )}
      </Section>
    </Collapsible>
  );
}

function DelegationCard({ item }: { item: Extract<TimelineItem, { kind: "delegation" }> }) {
  return (
    <Collapsible
      defaultOpen
      className={
        item.status === "refused" ? "border-destructive/35 bg-card" : "border-delegate/25 bg-card"
      }
      header={
        <>
          <Workflow className="size-3.5 shrink-0 text-delegate" />
          <span className="shrink-0 font-mono text-xs font-medium text-delegate">
            delegate_task
          </span>
          <span aria-hidden className="text-muted-foreground">
            →
          </span>
          <AgentTag agent={item.agent} />
          <span className="min-w-0 truncate text-xs text-muted-foreground">{item.task}</span>
          {item.status === "refused" && <Tag tone="danger">refused</Tag>}
          <StatusIcon status={item.status} />
        </>
      }
    >
      {item.decision && <StepPermissionDetail decision={item.decision} />}
      <Section label="Delegated task">
        <p className="text-[13px] leading-relaxed">{item.task}</p>
      </Section>
      <Section label="Returned summary">
        {item.summary === null ? (
          <p className="text-xs text-muted-foreground">
            {item.status === "running"
              ? "Subagent is working…"
              : "Stopped before the subagent returned."}
          </p>
        ) : (
          <Markdown>{item.summary}</Markdown>
        )}
      </Section>
    </Collapsible>
  );
}

function AssistantNoteCard({ item }: { item: Extract<TimelineItem, { kind: "assistant_note" }> }) {
  return (
    <div
      className={cn(
        "rounded-md border px-3 py-2 text-xs",
        item.partial
          ? "border-warning/35 bg-warning/5 text-foreground"
          : "border-border/70 bg-muted/30 text-foreground",
      )}
    >
      <div className="mb-1 flex items-center gap-1.5 text-xs text-muted-foreground">
        <MessageSquareText className="size-3.5 shrink-0" />
        <span className="font-medium text-foreground">
          {item.partial ? "Partial answer (before stop)" : "Note"}
        </span>
        <span className="ml-auto font-mono" title={formatDateTimeTooltip(item.ts)}>
          {formatTime(item.ts)}
        </span>
      </div>
      <Markdown>{item.text}</Markdown>
    </div>
  );
}

/**
 * Live streaming model thinking during an active turn (M50 PR 1B).
 * Shows the last 3–4 lines in muted grey; click expands to show all.
 * Follows new lines only while the user is at the bottom of the box.
 */
export const LiveThinkingBox = memo(function LiveThinkingBox({ text }: { text: string }) {
  const [expanded, setExpanded] = useState(false);
  const scrollRef = useRef<HTMLDivElement | null>(null);
  const followRef = useRef(true);

  useEffect(() => {
    const el = scrollRef.current;
    if (!el || !followRef.current) return;
    el.scrollTop = el.scrollHeight;
  }, [text, expanded]);

  if (!text) return null;

  return (
    <div
      data-testid="live-thinking-box"
      className="rounded-lg border border-border/60 bg-muted/25 px-3 py-2 text-xs text-muted-foreground"
    >
      <button
        type="button"
        aria-expanded={expanded}
        onClick={() => setExpanded((e) => !e)}
        className="flex w-full items-center gap-1.5 text-left text-xs font-medium text-muted-foreground transition-colors hover:text-foreground"
      >
        <Brain className="size-3.5 shrink-0" />
        <span>Thinking</span>
        <span className="ml-auto text-xs font-normal">{expanded ? "Show less" : "Show all"}</span>
      </button>
      <div
        ref={scrollRef}
        data-testid="live-thinking-scroll"
        onScroll={(e) => {
          followRef.current = isNearBottom(e.currentTarget, 24);
        }}
        className={cn(
          "mt-1.5 overflow-y-auto font-sans text-xs leading-relaxed whitespace-pre-wrap text-muted-foreground",
          expanded ? "max-h-[26rem]" : "max-h-[5.25rem]",
        )}
      >
        {text}
      </div>
    </div>
  );
});

/**
 * Live streaming output box for an active `run_bash` step (M50 PR 1B).
 * Updates `\r` progress bars in place on one line, shows "No output yet" until the
 * command prints, follows new lines only when at the bottom, and expands on click.
 */
export const LiveCommandOutputBox = memo(function LiveCommandOutputBox({
  rawOutput,
}: {
  rawOutput?: string | undefined;
}) {
  const [expanded, setExpanded] = useState(false);
  const scrollRef = useRef<HTMLPreElement | null>(null);
  const followRef = useRef(true);
  const rendered = rawOutput ? renderLiveCommandOutput(rawOutput) : "";

  useEffect(() => {
    const el = scrollRef.current;
    if (!el || !followRef.current) return;
    el.scrollTop = el.scrollHeight;
  }, [rendered, expanded]);

  return (
    <div
      data-testid="live-command-output"
      className="border-t border-border/60 bg-background/80 px-3 py-2"
    >
      <div className="mb-1 flex items-center justify-between text-xs text-muted-foreground">
        <span className="font-mono uppercase tracking-wide">Live output</span>
        {rendered && (
          <button
            type="button"
            aria-expanded={expanded}
            onClick={() => setExpanded((e) => !e)}
            className="text-xs text-muted-foreground hover:text-foreground"
          >
            {expanded ? "Show less" : "Show more"}
          </button>
        )}
      </div>
      {rendered ? (
        <pre
          ref={scrollRef}
          data-testid="live-command-output-scroll"
          onScroll={(e) => {
            followRef.current = isNearBottom(e.currentTarget, 24);
          }}
          onClick={() => {
            if (!expanded) setExpanded(true);
          }}
          className={cn(
            "overflow-auto rounded border border-border/70 bg-background px-2.5 py-1.5 font-mono text-xs leading-relaxed whitespace-pre-wrap text-foreground/90",
            expanded ? "max-h-[26rem]" : "max-h-[7.5rem] cursor-pointer",
          )}
        >
          {rendered}
        </pre>
      ) : (
        <p className="font-mono text-xs text-muted-foreground">No output yet</p>
      )}
    </div>
  );
});

/**
 * Live streaming answer text during an active turn.
 * Deliberately omits aria-live so screen readers do not read out chunks piece by piece.
 */
export function LiveAnswerCard({ text }: { text: string }) {
  if (!text) return null;
  return (
    <div data-testid="live-answer-card" className="border-l-2 border-primary/25 pl-4 py-2">
      <div className="flex items-center gap-2 pb-1 text-xs text-muted-foreground">
        <Bot className="size-3.5 text-primary" />
        <span className="font-medium text-foreground">Mel</span>
        <span className="text-xs text-muted-foreground">writing…</span>
      </div>
      <div className="py-2">
        <Markdown>{text}</Markdown>
      </div>
    </div>
  );
}

function Pill({ className, children }: { className: string; children: ReactNode }) {
  return (
    <div className="flex items-center gap-3">
      <span className="h-px flex-1 bg-border" />
      <span
        className={cn(
          "inline-flex items-center gap-1.5 rounded-full border px-3 py-1.5 font-mono text-xs shadow-xs",
          className,
        )}
      >
        {children}
      </span>
      <span className="h-px flex-1 bg-border" />
    </div>
  );
}

function AssistantCard({
  item,
  checkpointTurn,
  onRevert,
}: {
  item: Extract<TimelineItem, { kind: "assistant" }>;
  checkpointTurn?: number | undefined;
  onRevert?: ((turn: number) => void) | undefined;
}) {
  return (
    <div className="border-l-2 border-primary/20 pl-4 py-2">
      <div className="flex items-center gap-2 pb-1 text-xs text-muted-foreground">
        <Bot className="size-3.5 text-primary" />
        <span className="font-medium text-foreground">Mel</span>
        {item.verify_status && (
          <Tag
            tone={
              item.verify_status === "passed"
                ? "success"
                : item.verify_status === "verify_failed" || item.verify_status === "timeout"
                  ? "danger"
                  : item.verify_status === "not_approved"
                    ? "warning"
                    : "neutral"
            }
          >
            verify: {item.verify_status.replaceAll("_", " ")}
          </Tag>
        )}
        <span className="ml-auto font-mono" title={formatDateTimeTooltip(item.ts)}>
          {formatTime(item.ts)}
        </span>
      </div>
      <div className="py-3">
        <Markdown>{item.text}</Markdown>
      </div>
      <div className="flex flex-wrap items-center gap-x-2 border-t border-border/60 pt-2 font-mono text-xs text-muted-foreground">
        {item.model_spec && (
          <>
            <span>{shortModel(item.model_spec)}</span>
            <span aria-hidden>·</span>
          </>
        )}
        {item.duration_ms !== undefined && (
          <>
            <span
              className="inline-flex items-center gap-1 tabular-nums"
              title="Elapsed turn duration"
            >
              <Clock className="size-3" />
              {formatDuration(item.duration_ms)}
            </span>
            <span aria-hidden>·</span>
          </>
        )}
        <span>
          {item.steps} request{item.steps === 1 ? "" : "s"}
        </span>
        <span aria-hidden>·</span>
        <span>
          {formatTokens(item.input_tokens)} in
          {item.cache_read_tokens && item.cache_read_tokens > 0
            ? ` (${formatTokens(item.cache_read_tokens)} cached)`
            : ""}{" "}
          / {formatTokens(item.output_tokens)} out
        </span>
        <span aria-hidden>·</span>
        <span>
          cache:{" "}
          {formatCacheHitPct(item.input_tokens, item.cache_read_tokens ?? 0, {
            cacheWriteTokens: item.cache_write_tokens,
            modelSpec: item.model_spec,
          })}
        </span>
        {checkpointTurn !== undefined && onRevert && (
          <Button
            variant="ghost"
            size="sm"
            type="button"
            aria-label={`Revert to turn ${checkpointTurn}`}
            title={`Restore files and conversation to turn ${checkpointTurn}`}
            onClick={() => onRevert(checkpointTurn)}
            className="ml-auto h-6 gap-1 px-2 font-mono text-xs text-muted-foreground hover:text-foreground"
          >
            <Undo2 className="size-3" />
            Revert to turn {checkpointTurn}
          </Button>
        )}
      </div>
    </div>
  );
}

function ErrorCard({ item }: { item: Extract<TimelineItem, { kind: "error" }> }) {
  const hasStats =
    item.duration_ms !== undefined || (item.input_tokens ?? 0) > 0 || (item.output_tokens ?? 0) > 0;
  return (
    <div
      role="alert"
      className="rounded-lg border border-destructive/30 bg-destructive/5 px-4 py-3.5 shadow-xs"
    >
      <div className="flex items-center gap-2">
        <AlertOctagon className="size-4 text-destructive" />
        <span className="text-sm font-medium text-destructive">Run failed</span>
        <FailureTag kind={item.failure} />
        <span
          className="ml-auto font-mono text-xs text-muted-foreground"
          title={formatDateTimeTooltip(item.ts)}
        >
          {formatTime(item.ts)}
        </span>
      </div>
      <p className="mt-1.5 font-mono text-xs leading-relaxed text-foreground/90">{item.message}</p>
      {hasStats && (
        <div className="mt-2.5 flex flex-wrap items-center gap-x-2 border-t border-destructive/20 pt-2 font-mono text-xs text-muted-foreground">
          {item.duration_ms !== undefined && (
            <span className="inline-flex items-center gap-1 tabular-nums">
              <Clock className="size-3" />
              {formatDuration(item.duration_ms)}
            </span>
          )}
          {item.duration_ms !== undefined &&
            ((item.input_tokens ?? 0) > 0 || (item.output_tokens ?? 0) > 0) && (
              <span aria-hidden>·</span>
            )}
          {((item.input_tokens ?? 0) > 0 || (item.output_tokens ?? 0) > 0) && (
            <>
              <span>
                {formatTokens(item.input_tokens ?? 0)} in
                {item.cache_read_tokens && item.cache_read_tokens > 0
                  ? ` (${formatTokens(item.cache_read_tokens)} cached)`
                  : ""}{" "}
                / {formatTokens(item.output_tokens ?? 0)} out
              </span>
              <span aria-hidden>·</span>
              <span>
                cache:{" "}
                {formatCacheHitPct(item.input_tokens ?? 0, item.cache_read_tokens ?? 0, {
                  cacheWriteTokens: item.cache_write_tokens,
                  modelSpec: item.model_spec,
                })}
              </span>
            </>
          )}
        </div>
      )}
    </div>
  );
}

export function RunningTurnTimer({
  status,
  startedAtMs,
  inputTokens,
  outputTokens,
  sleepSeconds,
  sleepReason,
  liveStage,
  liveToolName,
  stageSinceMs,
  containerRef,
}: {
  status: "running" | "awaiting_approval" | "awaiting_input";
  startedAtMs: number | null;
  inputTokens: number;
  outputTokens: number;
  sleepSeconds?: number | null | undefined;
  sleepReason?: string | undefined;
  liveStage?: TurnStageKind | undefined;
  liveToolName?: string | undefined;
  stageSinceMs?: number | undefined;
  containerRef?: Ref<HTMLDivElement> | undefined;
}) {
  const [fallbackStartMs] = useState(() => Date.now());
  const [nowMs, setNowMs] = useState(() => Date.now());
  const anchorMs = startedAtMs ?? fallbackStartMs;

  useEffect(() => {
    const id = window.setInterval(() => setNowMs(Date.now()), 100);
    return () => window.clearInterval(id);
  }, []);

  const elapsedMs = Math.max(0, nowMs - anchorMs);
  const stageElapsedMs = stageSinceMs !== undefined ? Math.max(0, nowMs - stageSinceMs) : undefined;
  const showSeparateStageTime =
    stageElapsedMs !== undefined && Math.abs(elapsedMs - stageElapsedMs) >= 1000;
  const label = formatTurnStageLabel(status, liveStage, liveToolName, sleepSeconds, sleepReason);

  return (
    <div
      ref={containerRef}
      role="status"
      aria-live="off"
      aria-label="Turn elapsed timer"
      className="flex flex-wrap items-center gap-2 rounded-lg border border-border/70 bg-card/80 px-3.5 py-2 font-mono text-xs text-muted-foreground shadow-xs"
    >
      <Loader2 className="size-3.5 shrink-0 animate-spin text-info" />
      <span className="text-foreground">{label}</span>
      <span aria-hidden>·</span>
      {showSeparateStageTime ? (
        <>
          <span className="tabular-nums text-foreground" title="Current stage time">
            {formatDuration(stageElapsedMs)}
          </span>
          <span aria-hidden>·</span>
          <span
            className="inline-flex items-center gap-1 tabular-nums text-muted-foreground"
            title="Total turn duration"
          >
            <Clock className="size-3" />
            {formatDuration(elapsedMs)} total
          </span>
        </>
      ) : (
        <span className="inline-flex items-center gap-1 tabular-nums text-foreground">
          <Clock className="size-3 text-muted-foreground" />
          {formatDuration(elapsedMs)}
        </span>
      )}
      {(inputTokens > 0 || outputTokens > 0) && (
        <>
          <span aria-hidden>·</span>
          <span>
            {formatTokens(inputTokens)} in / {formatTokens(outputTokens)} out
          </span>
        </>
      )}
    </div>
  );
}

function formatOutcomeLabel(
  outcome: string,
  source?: string,
): {
  label: string;
  tone: "success" | "info" | "warning" | "danger" | "neutral";
} {
  if (source === "project_allowlist") {
    return outcome === "allowed_auto"
      ? { label: "allowed for this project", tone: "success" }
      : { label: "approved (project)", tone: "info" };
  }
  if (source === "read_only_command") {
    return { label: "read-only command", tone: "success" };
  }
  if (source === "git_viewing_session") {
    return outcome === "allowed_auto"
      ? { label: "Git viewing (session)", tone: "success" }
      : { label: "approved (Git viewing)", tone: "info" };
  }
  switch (outcome) {
    case "allowed_auto":
      return { label: "allowed", tone: "success" };
    case "approved_once":
      return { label: "approved once", tone: "info" };
    case "approved_session":
      return { label: "approved (session)", tone: "info" };
    case "rejected":
      return { label: "rejected", tone: "danger" };
    case "denied_rule":
      return { label: "denied (rule)", tone: "danger" };
    case "denied_unattended":
      return { label: "denied (unattended)", tone: "warning" };
    default:
      return { label: outcome, tone: "neutral" };
  }
}

function formatDeciderLabel(who: string): string {
  switch (who) {
    case "policy":
      return "policy";
    case "user_terminal":
      return "you (terminal)";
    case "user_web":
      return "you (Web UI)";
    case "user_zed":
      return "you (Zed)";
    case "user":
      return "you";
    case "unattended":
      return "unattended";
    default:
      return who;
  }
}

function DecisionLine({ item }: { item: Extract<TimelineItem, { kind: "decision" }> }) {
  const { label, tone } = formatOutcomeLabel(item.outcome, item.source);
  const who = formatDeciderLabel(item.decided_by);
  const why =
    item.source === "project_allowlist"
      ? "allowed for this project"
      : item.source === "read_only_command"
        ? "read-only command"
        : item.source === "git_viewing_session"
          ? "Git viewing (session)"
          : item.source || item.reason;
  return (
    <div
      aria-label={`Permission decision for ${item.tool_name}`}
      className="flex flex-wrap items-center gap-1.5 rounded-md border border-border/60 bg-muted/35 px-3 py-1.5 font-mono text-xs text-muted-foreground"
    >
      <ShieldCheck className="size-3.5 shrink-0 text-muted-foreground" />
      <span className="font-medium text-foreground">{item.tool_name}</span>
      {item.agent_name && <span className="text-xs">[{item.agent_name}]</span>}
      <Tag tone={tone}>{label}</Tag>
      {item.risk_class && <Tag>{item.risk_class}</Tag>}
      <span>by {who}</span>
      {why && (
        <span className="min-w-0 truncate" title={item.reason || item.source}>
          · {why}
        </span>
      )}
    </div>
  );
}

function VerifyCard({ item }: { item: Extract<TimelineItem, { kind: "verify" }> }) {
  const tone: "success" | "info" | "warning" | "danger" | "neutral" =
    item.status === "passed"
      ? "success"
      : item.status === "running"
        ? "info"
        : item.status === "not_approved"
          ? "warning"
          : item.status === "skipped_no_changes"
            ? "neutral"
            : "danger";
  const label =
    item.status === "running"
      ? "running"
      : item.status === "skipped_no_changes"
        ? "skipped"
        : item.status.replaceAll("_", " ");
  const hasOutput = Boolean(item.output_preview && item.output_preview.trim().length > 0);
  return (
    <Collapsible
      defaultOpen={item.status === "failed" || item.status === "timeout" || item.status === "error"}
      className={
        item.status === "failed" || item.status === "timeout" || item.status === "error"
          ? "border-destructive/35"
          : item.status === "passed"
            ? "border-success/35"
            : "border-border"
      }
      header={
        <>
          {item.status === "running" ? (
            <Loader2
              className="size-3.5 shrink-0 animate-spin text-info"
              aria-label="Running verify"
            />
          ) : (
            <CheckCircle2
              className={cn(
                "size-3.5 shrink-0",
                item.status === "passed"
                  ? "text-success"
                  : item.status === "not_approved"
                    ? "text-warning"
                    : item.status === "skipped_no_changes"
                      ? "text-muted-foreground"
                      : "text-destructive",
              )}
            />
          )}
          <span className="shrink-0 font-mono text-xs font-medium">verify</span>
          <Tag tone={tone}>{label}</Tag>
          {item.attempt > 1 && <Tag>attempt {item.attempt}</Tag>}
          {item.command && (
            <span className="min-w-0 truncate font-mono text-xs text-muted-foreground">
              {item.command}
            </span>
          )}
          {item.duration_ms !== undefined &&
            item.status !== "running" &&
            item.duration_ms > 2000 && (
              <span className="ml-auto shrink-0 font-mono text-xs text-muted-foreground tabular-nums">
                {formatDuration(item.duration_ms)}
              </span>
            )}
        </>
      }
    >
      {item.command && (
        <Section label="Command">
          <pre className="overflow-x-auto rounded-md border border-border bg-background px-3 py-2 font-mono text-xs">
            {item.command}
          </pre>
        </Section>
      )}
      <Section label="Output">
        {hasOutput ? (
          <ToolOutput output={item.output_preview} />
        ) : (
          <p className="font-mono text-xs text-muted-foreground">
            {item.status === "running" ? "Running verify command…" : "(no output)"}
          </p>
        )}
      </Section>
    </Collapsible>
  );
}

export function TimelineCard({
  item,
  checkpointTurn,
  onRevert,
}: {
  item: TimelineItem;
  checkpointTurn?: number | undefined;
  onRevert?: ((turn: number) => void) | undefined;
}) {
  switch (item.kind) {
    case "user":
      return <UserCard item={item} />;
    case "tool":
      return <ToolCard item={item} />;
    case "delegation":
      return <DelegationCard item={item} />;
    case "assistant_note":
      return <AssistantNoteCard item={item} />;
    case "thinking":
      return (
        <Collapsible
          className="border-border/70"
          header={
            <>
              <Brain className="size-3.5 shrink-0 text-muted-foreground" />
              <span className="text-xs text-muted-foreground">
                {item.durationMs >= 1000
                  ? `Thought for ${Math.round(item.durationMs / 1000)}s`
                  : item.durationMs > 0
                    ? "Thought for <1s"
                    : "Thought"}
                {item.partial ? " (stopped)" : ""}
              </span>
            </>
          }
        >
          <p className="whitespace-pre-wrap text-xs leading-relaxed text-muted-foreground">
            {item.text}
          </p>
        </Collapsible>
      );
    case "assistant":
      return <AssistantCard item={item} checkpointTurn={checkpointTurn} onRevert={onRevert} />;
    case "error":
      return <ErrorCard item={item} />;
    case "compaction": {
      const stageSummary =
        item.stages && item.stages.length > 0
          ? ` · ${item.stages.map((s) => `${s.stage} (-${formatTokens(s.tokens_saved)})`).join(", ")}`
          : "";
      const who = item.agent_name ? `[${item.agent_name}] ` : "";
      return (
        <Pill className="border-compact/40 bg-compact/10 text-compact">
          <Package className="size-3" />
          {who}Context compacted{item.decision_source ? ` (${item.decision_source})` : ""}:{" "}
          {item.before_messages} → {item.after_messages} msgs (~{formatTokens(item.tokens_before)} →
          ~{formatTokens(item.tokens_after)} tokens){stageSummary} · Pinned rules preserved
          {item.note ? ` · ${item.note}` : ""}
        </Pill>
      );
    }
    case "pin":
      return (
        <Pill className="border-warning/40 bg-warning/10 text-warning">
          <Pin className="size-3" />
          Pinned: {item.rules.join(" · ")}
          {item.dropped && item.dropped.length > 0 && (
            <span className="text-muted-foreground">
              {" "}
              (limit reached; dropped: {item.dropped.join(", ")})
            </span>
          )}
        </Pill>
      );
    case "decision":
      return <DecisionLine item={item} />;
    case "verify":
      return <VerifyCard item={item} />;
    case "todo": {
      if (item.items.length === 0) {
        return (
          <Pill className="border-border bg-card text-muted-foreground">
            <ListTodo className="size-3 shrink-0" />
            <span>Todo list cleared ({item.source})</span>
          </Pill>
        );
      }
      const done = item.items.filter((t) => t.status === "completed").length;
      const active = item.items.find((t) => t.status === "in_progress");
      return (
        <Pill className="border-border bg-card text-muted-foreground">
          <ListTodo className="size-3 shrink-0 text-info" />
          <span>
            Todos {done}/{item.items.length}
            {active ? ` · active: ${active.text}` : ""}
          </span>
        </Pill>
      );
    }
    case "repeated_call": {
      const who = item.agent_name ? `[${item.agent_name}] ` : "";
      const isStop = item.action === "stopped";
      return (
        <Pill
          className={
            isStop
              ? "border-destructive/40 bg-destructive/10 text-destructive"
              : "border-warning/40 bg-warning/10 text-warning"
          }
        >
          <Repeat className="size-3 shrink-0" />
          <span>
            {who}Repeated {item.tool_name} ×{item.count} ({item.action})
            {item.args_preview ? ` · ${item.args_preview}` : ""}
          </span>
        </Pill>
      );
    }
    case "checks_note":
      return (
        <Pill
          className={
            item.severity === "error"
              ? "border-destructive/40 bg-destructive/10 text-destructive"
              : "border-warning/40 bg-warning/10 text-warning"
          }
        >
          <AlertOctagon className="size-3 shrink-0" />
          <span>{item.note}</span>
        </Pill>
      );
    case "budget_warning":
      return (
        <Pill className="border-warning/40 bg-warning/10 text-warning">
          <AlertOctagon className="size-3 shrink-0" />
          <span>{item.message}</span>
        </Pill>
      );
    case "cache_break": {
      const isLocalModel =
        typeof item.model_spec === "string" &&
        /^(?:ollama|lmstudio):/i.test(item.model_spec.trim());
      if (item.reason === "unknown" && isLocalModel) {
        return (
          <Pill className="border-border bg-card text-muted-foreground">
            <span>{item.detail}</span>
          </Pill>
        );
      }
      return (
        <Pill
          className={
            item.reason === "unknown"
              ? "border-warning/40 bg-warning/10 text-warning"
              : "border-border bg-card text-muted-foreground"
          }
        >
          <span>
            Cache break ({item.reason}): {item.detail}
          </span>
        </Pill>
      );
    }
    case "mel_note":
      return (
        <Pill className="border-border bg-card text-muted-foreground">
          <span>{item.message}</span>
        </Pill>
      );
    case "workspace_attached":
      return (
        <Pill className="border-primary/30 bg-primary/5 text-foreground">
          <Folder className="size-3 shrink-0 text-primary" />
          <span>{item.note}</span>
        </Pill>
      );
    case "question_answered": {
      const prefix =
        item.question_kind === "plan_approval"
          ? item.plan_decision === "approve"
            ? "Plan approved"
            : item.plan_decision === "approve_auto_edits"
              ? "Plan approved (auto-accept edits)"
              : "Plan rejected"
          : "Answered";
      const detail = item.answer ? `: ${item.answer}` : "";
      return (
        <Pill className="border-primary/30 bg-primary/5 text-foreground">
          <span>
            {prefix}
            {detail}
          </span>
        </Pill>
      );
    }
    case "question_expired":
      return (
        <Pill className="border-warning/40 bg-warning/10 text-warning">
          <span>
            {item.question_kind === "plan_approval"
              ? "Plan approval expired after server restart"
              : "Question expired after server restart"}
          </span>
        </Pill>
      );
    case "plan_mode_changed":
      return (
        <Pill
          className={
            item.active
              ? "border-pinned/40 bg-pinned/10 text-pinned"
              : "border-border bg-card text-muted-foreground"
          }
        >
          <span>
            {item.active
              ? "Plan mode ON (writes disabled until plan approved)"
              : `Plan mode OFF (mode: ${item.permission_mode})`}
          </span>
        </Pill>
      );
    case "steer_queued":
      return (
        <Pill className="border-primary/30 bg-primary/5 text-foreground">
          <CornerDownRight className="size-3 shrink-0 text-primary" />
          <span>Steer queued (waiting for next step): {item.text}</span>
        </Pill>
      );
    case "steer_delivered":
      return (
        <Pill className="border-success/35 bg-success/10 text-success">
          <CornerDownRight className="size-3 shrink-0" />
          <span>Steer delivered: {item.text}</span>
        </Pill>
      );
    case "helper_progress":
      return (
        <div
          aria-label={`Helper progress from ${item.helper_name}`}
          className={cn(
            "flex flex-wrap items-center gap-1.5 rounded-md border px-3 py-1.5 font-mono text-xs",
            item.status === "stopped"
              ? "border-warning/35 bg-warning/10 text-warning"
              : item.status === "error"
                ? "border-destructive/35 bg-destructive/5 text-destructive"
                : "border-border/60 bg-muted/30 text-muted-foreground",
          )}
        >
          <Workflow className="size-3.5 shrink-0 text-primary" />
          <span className="font-semibold text-foreground">{item.helper_name}</span>
          {item.step > 0 && item.status !== "stopped" && (
            <span className="text-xs opacity-75">#{item.step}</span>
          )}
          <span className="min-w-0 flex-1 break-words">{item.summary}</span>
          {item.status === "stopped" && <Tag tone="warning">stopped</Tag>}
          {item.status === "error" && <Tag tone="danger">failed</Tag>}
          <span
            className="ml-auto shrink-0 text-xs tabular-nums opacity-75"
            title={formatDateTimeTooltip(item.ts)}
          >
            {formatTime(item.ts)}
          </span>
        </div>
      );
    case "model_switch":
      return (
        <Pill className="border-border bg-card text-muted-foreground">
          Model switched → <span className="text-foreground">{item.model_spec}</span>
        </Pill>
      );
    case "stopped": {
      const label =
        item.reason === "server_restarted"
          ? "Stopped by server restart"
          : item.reason === "interrupted"
            ? "Interrupted"
            : item.reason === "steered"
              ? "Steered to new message"
              : "Stopped by you";
      const dropped = item.dropped_queue ?? [];
      if (dropped.length === 0) {
        return <Pill className="border-border bg-card text-muted-foreground">{label}</Pill>;
      }
      const noun = dropped.length === 1 ? "queued message was" : "queued messages were";
      return (
        <div className="rounded-lg border border-warning/40 bg-warning/10 px-3.5 py-2.5 text-xs text-warning">
          <p className="font-medium">
            {label} · {dropped.length} {noun} dropped by the restart
          </p>
          <ul className="mt-1.5 list-disc space-y-0.5 pl-4 font-mono text-xs text-foreground/90">
            {dropped.map((prompt, idx) => (
              <li key={idx} className="break-words">
                {prompt}
              </li>
            ))}
          </ul>
        </div>
      );
    }
  }
}

function StepDetailBody({ item }: { item: TimelineItem }) {
  if (item.kind === "tool") {
    return (
      <div className="space-y-3 border-t border-border/70 px-3 py-2.5">
        {item.decision && <StepPermissionDetail decision={item.decision} />}
        <Section label="Arguments">
          <pre className="overflow-x-auto rounded-md border border-border bg-background px-3 py-2 font-mono text-xs leading-relaxed">
            {prettyJson(item.args)}
          </pre>
        </Section>
        <Section label="Output">
          {item.output === null ? (
            <p className="font-mono text-xs text-muted-foreground">
              {item.status === "running" ? "Running…" : "No output: the call was stopped."}
            </p>
          ) : (
            <ToolOutput output={item.output} />
          )}
        </Section>
      </div>
    );
  }
  if (item.kind === "delegation") {
    return (
      <div className="space-y-3 border-t border-border/70 px-3 py-2.5">
        {item.decision && <StepPermissionDetail decision={item.decision} />}
        <Section label="Delegated task">
          <p className="text-xs leading-relaxed">{item.task}</p>
        </Section>
        <Section label="Returned summary">
          {item.summary === null ? (
            <p className="text-xs text-muted-foreground">
              {item.status === "running"
                ? "Subagent is working…"
                : "Stopped before the subagent returned."}
            </p>
          ) : (
            <Markdown>{item.summary}</Markdown>
          )}
        </Section>
      </div>
    );
  }
  if (item.kind === "verify") {
    const hasOutput = Boolean(item.output_preview && item.output_preview.trim().length > 0);
    return (
      <div className="space-y-3 border-t border-border/70 px-3 py-2.5">
        {item.command && (
          <Section label="Command">
            <pre className="overflow-x-auto rounded-md border border-border bg-background px-3 py-2 font-mono text-xs">
              {item.command}
            </pre>
          </Section>
        )}
        <Section label="Output">
          {hasOutput ? (
            <ToolOutput output={item.output_preview} />
          ) : (
            <p className="font-mono text-xs text-muted-foreground">
              {item.status === "running" ? "Running verify command…" : "(no output)"}
            </p>
          )}
        </Section>
      </div>
    );
  }
  if (item.kind === "assistant_note") {
    return (
      <div className="border-t border-border/70 px-3 py-2.5">
        <Markdown>{item.text}</Markdown>
      </div>
    );
  }
  if (item.kind === "thinking") {
    return (
      <div
        data-testid="saved-thinking-body"
        className="border-t border-border/70 bg-muted/20 px-3 py-2.5 text-xs leading-relaxed whitespace-pre-wrap text-muted-foreground"
      >
        {item.text}
      </div>
    );
  }
  return (
    <div className="border-t border-border/70 px-3 py-2">
      <TimelineCard item={item} />
    </div>
  );
}

function SingleStepRowView({
  row,
  liveToolOutputs,
}: {
  row: SingleStepRow;
  liveToolOutputs?: Record<string, string> | undefined;
}) {
  const isPartialNote = row.item.kind === "assistant_note" && Boolean(row.item.partial);
  const isThinkingRow = row.item.kind === "thinking";
  const isRunningBash =
    row.item.kind === "tool" && row.item.tool_name === "run_bash" && row.status === "running";
  const liveBashRaw =
    isRunningBash && row.item.kind === "tool" && row.item.tool_call_id
      ? liveToolOutputs?.[row.item.tool_call_id]
      : undefined;
  const [open, setOpen] = useState(isPartialNote);
  const hasDiagnostics =
    row.item.kind === "tool" && Boolean(row.item.output?.includes(DIAGNOSTICS));
  const showDuration = !isThinkingRow && row.durationMs !== undefined && row.durationMs > 2000;

  return (
    <div
      className={cn(
        "overflow-hidden rounded-md border bg-card",
        row.status === "refused" || row.status === "error"
          ? "border-destructive/35"
          : isThinkingRow
            ? "border-border/60 bg-muted/20"
            : "border-border/80",
      )}
    >
      <button
        type="button"
        aria-expanded={open}
        onClick={() => setOpen((o) => !o)}
        className="flex w-full items-center gap-2 px-3 py-2 text-left text-xs transition-colors hover:bg-accent/50"
      >
        {isThinkingRow ? (
          <Brain className="size-3.5 shrink-0 text-muted-foreground" aria-hidden />
        ) : (
          <StatusIcon status={row.status} />
        )}
        <span
          className={cn(
            "min-w-0 flex-1 truncate font-medium",
            isThinkingRow ? "text-muted-foreground" : "text-foreground",
          )}
        >
          {row.label}
        </span>
        {row.detail && (
          <span className="hidden min-w-0 max-w-[40%] truncate font-mono text-xs text-muted-foreground sm:inline">
            {row.detail}
          </span>
        )}
        {row.status === "refused" && <Tag tone="danger">refused</Tag>}
        {row.status === "error" && (
          <Tag tone="danger">
            {row.exitCode !== undefined && row.exitCode !== 0 ? `exit ${row.exitCode}` : "failed"}
          </Tag>
        )}
        {row.status === "stopped" && !isThinkingRow && <Tag tone="warning">stopped</Tag>}
        {hasDiagnostics && <Tag tone="warning">diagnostics</Tag>}
        {showDuration && (
          <span className="shrink-0 font-mono text-xs text-muted-foreground tabular-nums">
            {formatDuration(row.durationMs!)}
          </span>
        )}
        <ChevronRight
          className={cn(
            "size-3.5 shrink-0 text-muted-foreground transition-transform",
            open && "rotate-90",
          )}
        />
      </button>
      {isRunningBash && <LiveCommandOutputBox rawOutput={liveBashRaw} />}
      {open && <StepDetailBody item={row.item} />}
    </div>
  );
}

function ReadGroupRowView({ row }: { row: ReadGroupStepRow }) {
  const [open, setOpen] = useState(false);
  const showDuration = row.durationMs !== undefined && row.durationMs > 2000;
  return (
    <div className="overflow-hidden rounded-md border border-border/80 bg-card">
      <button
        type="button"
        aria-expanded={open}
        onClick={() => setOpen((o) => !o)}
        className="flex w-full items-center gap-2 px-3 py-2 text-left text-xs transition-colors hover:bg-accent/50"
      >
        <StatusIcon status={row.status} />
        <span className="min-w-0 flex-1 truncate font-medium text-foreground">{row.label}</span>
        {showDuration && (
          <span className="shrink-0 font-mono text-xs text-muted-foreground tabular-nums">
            {formatDuration(row.durationMs!)}
          </span>
        )}
        <ChevronRight
          className={cn(
            "size-3.5 shrink-0 text-muted-foreground transition-transform",
            open && "rotate-90",
          )}
        />
      </button>
      {open && (
        <div className="space-y-1.5 border-t border-border/70 bg-muted/20 p-2">
          {row.entries.map((entry) => (
            <SingleStepRowView key={entry.id} row={entry} />
          ))}
        </div>
      )}
    </div>
  );
}

function StepRowView({
  row,
  liveToolOutputs,
}: {
  row: StepRow;
  liveToolOutputs?: Record<string, string> | undefined;
}) {
  return row.kind === "read_group" ? (
    <ReadGroupRowView row={row} />
  ) : (
    <SingleStepRowView row={row} liveToolOutputs={liveToolOutputs} />
  );
}

export const TurnStepsGroup = memo(function TurnStepsGroup({
  turn,
  keepStepsOpen,
  liveToolOutputs,
}: {
  turn: ChatTurn;
  keepStepsOpen: boolean;
  liveToolOutputs?: Record<string, string> | undefined;
}) {
  const forceOpenDefault =
    turn.inProgress || Boolean(turn.error) || Boolean(turn.stopped) || keepStepsOpen;
  const [userExpanded, setUserExpanded] = useState<boolean | null>(null);

  useEffect(() => {
    setUserExpanded(null);
  }, [keepStepsOpen, turn.inProgress]);

  if (turn.stepRows.length === 0) return null;

  const open = userExpanded !== null ? userExpanded : forceOpenDefault;
  const summary = formatTurnStepSummary(turn);
  const hasAttention = turn.refusedCount > 0 || turn.failedCount > 0 || turn.stoppedCount > 0;
  // F247: if thinking is the only step in the turn, the first click shows its text directly.
  const singleThinkingRow =
    turn.stepRows.length === 1 &&
    turn.stepRows[0]?.kind === "single" &&
    turn.stepRows[0].item.kind === "thinking"
      ? turn.stepRows[0]
      : null;

  return (
    <div
      data-testid="turn-steps-group"
      className={cn(
        "rounded-lg border bg-card/60",
        hasAttention ? "border-warning/40" : "border-border/80",
      )}
    >
      <button
        type="button"
        aria-expanded={open}
        onClick={() => setUserExpanded(!open)}
        className="flex w-full items-center gap-2 rounded-lg px-3 py-2 text-left text-xs text-muted-foreground transition-colors hover:bg-accent/50 hover:text-foreground"
      >
        <ChevronRight
          className={cn(
            "size-3.5 shrink-0 text-muted-foreground transition-transform",
            open && "rotate-90",
          )}
        />
        {singleThinkingRow && (
          <Brain className="size-3.5 shrink-0 text-muted-foreground" aria-hidden />
        )}
        <span
          className={cn("font-medium", hasAttention ? "text-foreground" : "text-muted-foreground")}
        >
          {turn.inProgress && turn.userItem
            ? `Working · ${turn.stepCount} ${turn.stepCount === 1 ? "step" : "steps"}`
            : summary}
        </span>
      </button>
      {open &&
        (singleThinkingRow ? (
          <StepDetailBody item={singleThinkingRow.item} />
        ) : (
          <div className="space-y-1.5 border-t border-border/60 px-2.5 py-2">
            {turn.stepRows.map((row) => (
              <StepRowView key={row.id} row={row} liveToolOutputs={liveToolOutputs} />
            ))}
          </div>
        ))}
    </div>
  );
});

export const TurnGroupView = memo(function TurnGroupView({
  turn,
  keepStepsOpen,
  checkpointTurn,
  onRevert,
  liveText,
  liveThinking,
  liveToolOutputs,
  chooseFolderAction,
}: {
  turn: ChatTurn;
  keepStepsOpen: boolean;
  checkpointTurn?: number | undefined;
  onRevert?: ((turn: number) => void) | undefined;
  liveText?: string | undefined;
  liveThinking?: string | undefined;
  liveToolOutputs?: Record<string, string> | undefined;
  chooseFolderAction?: ReactNode | undefined;
}) {
  return (
    <div className="flex flex-col gap-2.5" data-turn-id={turn.id}>
      {turn.userItem && <UserCard item={turn.userItem} />}
      {turn.stepRows.length > 0 && (
        <TurnStepsGroup
          turn={turn}
          keepStepsOpen={keepStepsOpen}
          liveToolOutputs={turn.inProgress ? liveToolOutputs : undefined}
        />
      )}
      {turn.chatNotices.map((notice) => (
        <TimelineCard key={notice.id} item={notice} />
      ))}
      {turn.inProgress && liveThinking ? <LiveThinkingBox text={liveThinking} /> : null}
      {turn.inProgress && liveText ? <LiveAnswerCard text={liveText} /> : null}
      {turn.reply && (
        <AssistantCard item={turn.reply} checkpointTurn={checkpointTurn} onRevert={onRevert} />
      )}
      {chooseFolderAction}
      {turn.error && <ErrorCard item={turn.error} />}
      {turn.stopped && <TimelineCard item={turn.stopped} />}
    </div>
  );
});
