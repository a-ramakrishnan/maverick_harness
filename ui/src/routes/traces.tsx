import { useQuery } from "@tanstack/react-query";
import { createFileRoute } from "@tanstack/react-router";
import {
  AlertTriangle,
  CheckCircle2,
  ChevronRight,
  ClipboardCheck,
  Copy,
  FlaskConical,
  Loader2,
  Save,
  Upload,
} from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { toast } from "sonner";

import * as api from "@/api/client";
import type { FailureKind, HarnessEvent } from "@/api/client";
import { BarList } from "@/components/common/BarList";
import { MonoSelect } from "@/components/common/MonoSelect";
import { PageHeader, StatCard } from "@/components/common/PageHeader";
import { FailureTag, Tag, type Tone } from "@/components/common/Tag";
import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import {
  formatDateTimeTooltip,
  formatTime,
  formatTokens,
  summarizeArgs,
} from "@/lib/harness/format";
import { isToolError } from "@/lib/harness/timeline";
import {
  AUTO_MUST_SUCCEED_FAILURES,
  analyzeTrace,
  buildMinedEvalDraft,
  parseJsonl,
  suggestMinedCaseId,
} from "@/lib/harness/trace";
import { cachedPct } from "@/lib/harness/usage";
import { cn } from "@/lib/utils";

const TITLE = "Traces · Mel Harness";
const DESCRIPTION = "Inspect saved JSONL traces: failures, tool usage, compactions and tokens.";

const FILTERS = ["all", "tools", "decisions", "errors", "compactions"] as const;
type Filter = (typeof FILTERS)[number];

export const Route = createFileRoute("/traces")({
  validateSearch: (search: Record<string, unknown>): { trace?: string; filter?: Filter } => {
    const trace = search["trace"];
    const filter = FILTERS.find((f) => f === search["filter"]);
    return {
      ...(typeof trace === "string" ? { trace } : {}),
      ...(filter && filter !== "all" ? { filter } : {}),
    };
  },
  head: () => ({
    meta: [
      { title: TITLE },
      { name: "description", content: DESCRIPTION },
      { property: "og:title", content: TITLE },
      { property: "og:description", content: DESCRIPTION },
      { property: "og:type", content: "website" },
      { name: "twitter:card", content: "summary_large_image" },
    ],
  }),
  component: TracesView,
});

const isError = (ev: HarnessEvent) =>
  ev.event_type === "RunError" ||
  (ev.event_type === "RepeatedCall" && ev.action === "stopped") ||
  (ev.event_type === "VerifyFinished" &&
    (ev.status === "failed" || ev.status === "timeout" || ev.status === "error")) ||
  (ev.event_type === "ToolCallFinished" && isToolError(ev.full_output ?? ev.output_preview));

const MATCHES: Record<Filter, (ev: HarnessEvent) => boolean> = {
  all: () => true,
  tools: (ev) => ev.event_type === "ToolCallStarted" || ev.event_type === "ToolCallFinished",
  decisions: (ev) => ev.event_type === "PermissionDecision",
  errors: isError,
  compactions: (ev) => ev.event_type === "ContextCompacted",
};

const EVENT_TONES: Record<HarnessEvent["event_type"], Tone> = {
  TurnStarted: "neutral",
  RulePinned: "warning",
  ToolCallStarted: "info",
  ToolCallFinished: "success",
  HelperProgress: "info",
  ApprovalRequired: "warning",
  PermissionDecision: "info",
  RepeatedCall: "warning",
  VerifyStarted: "info",
  VerifyFinished: "success",
  TodoUpdated: "info",
  ContextCompacted: "compact",
  AssistantTextDelta: "neutral",
  AssistantNote: "neutral",
  AssistantThinkingDelta: "neutral",
  AssistantThinking: "neutral",
  LiveThinkingReset: "warning",
  ToolOutputDelta: "neutral",
  TurnStage: "info",
  LiveTextReset: "warning",
  AssistantReply: "pinned",
  SteerQueued: "info",
  SteerDelivered: "success",
  SteerReturned: "warning",
  TurnStopped: "warning",
  QueueUpdated: "neutral",
  ChecksNote: "warning",
  BudgetWarning: "warning",
  ModelRequestStats: "neutral",
  CacheBreak: "warning",
  MelNote: "neutral",
  WorkspaceAttached: "info",
  ModelSwitch: "warning",
  ModelSwitched: "info",
  PendingModelChanged: "info",
  ModelSwitchFailed: "warning",
  ProviderUnavailable: "warning",
  QuestionAsked: "info",
  QuestionAnswered: "success",
  QuestionExpired: "warning",
  PlanModeChanged: "pinned",
  SleepStarted: "neutral",
  SleepFinished: "neutral",
  RunError: "danger",
};

function summarize(ev: HarnessEvent): string {
  switch (ev.event_type) {
    case "TurnStarted":
      return ev.prompt.split("\n")[0] ?? "";
    case "RulePinned":
      return `Pinned: ${ev.rules.join(" · ")}${ev.dropped?.length ? ` (dropped: ${ev.dropped.join(", ")})` : ""}`;
    case "ToolCallStarted":
      return `${ev.tool_name}  ${summarizeArgs(ev.args)}`;
    case "ToolCallFinished":
      return `${ev.tool_name}  ${ev.output_preview.split("\n")[0] ?? ""}`;
    case "HelperProgress":
      return `[${ev.helper_name}] ${ev.summary}`;
    case "ApprovalRequired":
      return `${ev.tool_name}  ${ev.reason}`;
    case "PermissionDecision": {
      const agentTag = ev.agent_name && ev.agent_name !== "build" ? `[${ev.agent_name}] ` : "";
      return `${agentTag}${ev.tool_name} (${ev.risk_class}) → ${ev.outcome} by ${ev.decided_by} · ${ev.source}${ev.reason ? `: ${ev.reason}` : ""}`;
    }
    case "RepeatedCall": {
      const agentTag = ev.agent_name ? `[${ev.agent_name}] ` : "";
      return `${agentTag}${ev.tool_name} ×${ev.count} (${ev.action})${ev.args_preview ? `  ${ev.args_preview}` : ""}`;
    }
    case "VerifyStarted":
      return `attempt ${ev.attempt}: ${ev.command}`;
    case "VerifyFinished":
      return `${ev.status} (attempt ${ev.attempt}, exit=${ev.exit_code ?? "n/a"}, ${ev.duration_ms}ms)  ${ev.command}`;
    case "TodoUpdated": {
      if (ev.items.length === 0) return `cleared (${ev.source}, step ${ev.step})`;
      const done = ev.items.filter((i) => i.status === "completed").length;
      return `${done}/${ev.items.length} completed (${ev.source}, step ${ev.step})`;
    }
    case "ContextCompacted": {
      const who = ev.agent_name ? `[${ev.agent_name}] ` : "";
      const stages =
        ev.stages && ev.stages.length > 0
          ? ` [${ev.stages.map((s) => `${s.stage}: -${formatTokens(s.tokens_saved)}`).join(", ")}]`
          : "";
      return `${who}${ev.before_messages} → ${ev.after_messages} msgs (~${formatTokens(ev.tokens_before)} → ~${formatTokens(ev.tokens_after)} tokens)${stages}`;
    }
    case "AssistantTextDelta":
      return ev.text.split("\n")[0] ?? "";
    case "AssistantNote":
      return `${ev.partial ? "[partial] " : ""}${ev.text.replace(/[#*`]+/g, "").split("\n")[0] ?? ""}`;
    case "AssistantThinkingDelta":
      return ev.text.split("\n")[0] ?? "";
    case "AssistantThinking":
      return `${ev.partial ? "[partial] " : ""}${ev.text.split("\n")[0] ?? ""}`;
    case "LiveThinkingReset":
      return `live thinking reset${ev.reason ? ` (${ev.reason})` : ""}`;
    case "ToolOutputDelta":
      return `${ev.tool_name ?? "run_bash"} [${ev.stream ?? "stdout"}] ${ev.text.split("\n")[0] ?? ""}`;
    case "TurnStage":
      return `${ev.stage}${ev.tool_name ? ` (${ev.tool_name})` : ""}`;
    case "LiveTextReset":
      return `live text reset${ev.reason ? ` (${ev.reason})` : ""}`;
    case "AssistantReply":
      return ev.text.replace(/[#*`]+/g, "").split("\n")[0] ?? "";
    case "SteerQueued":
      return `Steer queued: ${ev.text}`;
    case "SteerDelivered":
      return `Steer delivered: ${ev.text}`;
    case "SteerReturned":
      return `Steer returned${ev.reason ? ` (${ev.reason})` : ""}: ${ev.text}`;
    case "TurnStopped":
      return ev.reason === "interrupted"
        ? "Turn interrupted by user"
        : ev.reason === "steered"
          ? "Turn steered by user"
          : ev.reason === "server_restarted"
            ? "Turn stopped by server restart"
            : "Turn stopped";
    case "QueueUpdated":
      return `${ev.queued.length} queued message(s)`;
    case "ChecksNote":
      return ev.note;
    case "BudgetWarning":
      return ev.message;
    case "ModelRequestStats":
      return `req #${ev.request_index} (${ev.model_spec}, ttl=${ev.cache_ttl}) in=${formatTokens(ev.input_tokens)} cached=${formatTokens(ev.cache_read_tokens)} write=${formatTokens(ev.cache_write_tokens)} prefix=${ev.prefix_hash}`;
    case "CacheBreak":
      return `[${ev.reason}] ${ev.detail}`;
    case "MelNote":
      return ev.message;
    case "WorkspaceAttached":
      return ev.note;
    case "ModelSwitched":
      return `Switched model to ${ev.model_spec}`;
    case "PendingModelChanged":
      return ev.pending_model_spec
        ? `Model ${ev.pending_model_spec} scheduled for next turn`
        : "Pending model change cleared";
    case "ModelSwitchFailed":
      return ev.error;
    case "ModelSwitch":
      return `${ev.from_model} → ${ev.to_model} (${ev.reason})${ev.detail ? `: ${ev.detail}` : ""}`;
    case "ProviderUnavailable":
      return `${ev.provider} ${ev.action}: ${ev.reason}`;
    case "QuestionAsked":
      return `[${ev.kind}] ${ev.question}`;
    case "QuestionAnswered":
      return `[${ev.kind}] ${ev.plan_decision ?? ev.answer ?? ev.selected_option ?? ""}${ev.answered_by ? ` (by ${ev.answered_by})` : ""}`;
    case "QuestionExpired":
      return `[${ev.kind ?? "question"}] expired (${ev.reason ?? "restarted"})`;
    case "PlanModeChanged":
      return `${ev.active ? "ON" : "OFF"} (${ev.source ?? "user"}, mode=${ev.permission_mode})`;
    case "SleepStarted":
      return `waiting ${ev.seconds}s${ev.reason ? ` — ${ev.reason}` : ""}`;
    case "SleepFinished":
      return `waited ${ev.seconds_slept}s${ev.cancelled ? " (cancelled)" : ""}`;
    case "RunError":
      return ev.message;
  }
}

export function EventRow({
  ev,
  onOpenOutput,
}: {
  ev: HarnessEvent;
  onOpenOutput?: (ref: api.OutputRef) => void;
}) {
  const [open, setOpen] = useState(false);
  const outputRef = ev.event_type === "ToolCallFinished" ? (ev.output_ref ?? null) : null;
  return (
    <li className="border-b border-border last:border-b-0">
      <div className="flex w-full items-center gap-2 pr-2">
        <button
          type="button"
          aria-expanded={open}
          onClick={() => setOpen((o) => !o)}
          className="flex min-w-0 flex-1 items-center gap-2.5 px-3 py-1.5 text-left transition-colors hover:bg-accent/50"
        >
          <span
            className="shrink-0 font-mono text-xs text-muted-foreground tabular-nums"
            title={formatDateTimeTooltip(ev.ts)}
          >
            {formatTime(ev.ts)}
          </span>
          <Tag tone={isError(ev) ? "danger" : EVENT_TONES[ev.event_type]}>{ev.event_type}</Tag>
          <span className="min-w-0 flex-1 truncate font-mono text-xs">{summarize(ev)}</span>
          <ChevronRight
            className={cn(
              "size-3.5 shrink-0 text-muted-foreground transition-transform",
              open && "rotate-90",
            )}
          />
        </button>
        {outputRef && onOpenOutput && (
          <Button
            type="button"
            variant="outline"
            size="sm"
            onClick={() => onOpenOutput(outputRef)}
            className="h-6 shrink-0 px-2 font-mono text-xs"
          >
            Open full output
          </Button>
        )}
      </div>
      {open && (
        <pre className="overflow-x-auto border-t border-border bg-background px-3 py-2 font-mono text-xs leading-relaxed whitespace-pre-wrap">
          {JSON.stringify(ev, null, 2)}
        </pre>
      )}
    </li>
  );
}

export function FullOutputDialog({
  outputRef,
  onClose,
}: {
  outputRef: api.OutputRef;
  onClose: () => void;
}) {
  const [loading, setLoading] = useState(true);
  const [data, setData] = useState<api.OutputFileResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    setLoading(true);
    setError(null);
    void api
      .getOutputFile(outputRef.path)
      .then((res) => {
        if (active) setData(res);
      })
      .catch((err: unknown) => {
        if (active) {
          setError(err instanceof Error ? err.message : "Could not load full output.");
        }
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, [outputRef.path]);

  return (
    <Dialog open onOpenChange={(open) => !open && onClose()}>
      <DialogContent className="max-h-[90vh] max-w-4xl overflow-y-auto">
        <DialogHeader>
          <DialogTitle className="font-mono text-sm">Full tool output</DialogTitle>
          <DialogDescription className="font-mono text-xs">
            {outputRef.path} · {outputRef.size_bytes.toLocaleString()} bytes ·{" "}
            {outputRef.line_count.toLocaleString()} line(s) · sha256 {outputRef.sha256.slice(0, 12)}
          </DialogDescription>
        </DialogHeader>
        {loading ? (
          <div className="flex items-center gap-2 py-8 text-xs text-muted-foreground">
            <Loader2 className="size-4 animate-spin" />
            Loading saved output…
          </div>
        ) : error ? (
          <p
            role="alert"
            className="rounded border border-destructive/40 bg-destructive/10 p-3 text-xs text-destructive"
          >
            {error}
          </p>
        ) : (
          <pre
            aria-label="Full output content"
            className="max-h-[65vh] overflow-auto rounded-md border border-border bg-background p-3 font-mono text-xs leading-relaxed whitespace-pre-wrap"
          >
            {data?.content ?? ""}
          </pre>
        )}
      </DialogContent>
    </Dialog>
  );
}

function parseLines(raw: string): string[] {
  return raw
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter(Boolean);
}

export function MakeEvalCaseDialog({
  name,
  events,
  failureKind,
  isUploaded,
  onClose,
}: {
  name: string;
  events: HarnessEvent[];
  failureKind: FailureKind;
  isUploaded?: boolean;
  onClose: () => void;
}) {
  const [caseId, setCaseId] = useState(() => suggestMinedCaseId(name));
  const [suite, setSuite] = useState("tasks/mined_evals.json");
  const [verifyCommand, setVerifyCommand] = useState("");
  const [verifyMustFailBefore, setVerifyMustFailBefore] = useState(false);
  const [expectedFilesText, setExpectedFilesText] = useState("");
  const [mustContainText, setMustContainText] = useState("");
  const [mustSucceed, setMustSucceed] = useState(() =>
    AUTO_MUST_SUCCEED_FAILURES.includes(failureKind),
  );
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [savedNotice, setSavedNotice] = useState<string | null>(null);
  const [copied, setCopied] = useState(false);

  const expectedFiles = useMemo(() => parseLines(expectedFilesText), [expectedFilesText]);
  const mustContain = useMemo(() => parseLines(mustContainText), [mustContainText]);

  const { draft, hasRedactedPrompt, turnCount } = useMemo(
    () =>
      buildMinedEvalDraft({
        traceName: name,
        events,
        failureKind,
        caseId,
        verifyCommand,
        verifyMustFailBefore,
        expectedFiles,
        mustContain,
        mustSucceed,
      }),
    [
      name,
      events,
      failureKind,
      caseId,
      verifyCommand,
      verifyMustFailBefore,
      expectedFiles,
      mustContain,
      mustSucceed,
    ],
  );

  const previewJson = useMemo(() => JSON.stringify(draft, null, 2), [draft]);

  const handleSave = async (e: React.FormEvent) => {
    e.preventDefault();
    setSaving(true);
    setError(null);
    setSavedNotice(null);
    try {
      const trimmedId = caseId.trim();
      const trimmedVerify = verifyCommand.trim();
      const res = await api.mineEvalCase({
        trace_name: name,
        ...(isUploaded ? { events } : {}),
        ...(trimmedId ? { case_id: trimmedId } : {}),
        suite: suite.trim() || "tasks/mined_evals.json",
        ...(trimmedVerify ? { verify_command: trimmedVerify } : {}),
        verify_must_fail_before: Boolean(trimmedVerify && verifyMustFailBefore),
        expected_files: expectedFiles,
        must_contain: mustContain,
        must_succeed: mustSucceed,
      });
      const savedId = typeof res.case["id"] === "string" ? res.case["id"] : caseId;
      setSavedNotice(`Saved '${savedId}' to ${res.suite}.`);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not save eval case.");
    } finally {
      setSaving(false);
    }
  };

  return (
    <Dialog open onOpenChange={(open) => !open && onClose()}>
      <DialogContent className="max-h-[90vh] max-w-3xl overflow-y-auto">
        <DialogHeader>
          <DialogTitle className="text-sm">Make eval case</DialogTitle>
          <DialogDescription>
            Mine <span className="font-mono">{name}</span> ({turnCount} turn
            {turnCount === 1 ? "" : "s"}, failure: <span className="font-mono">{failureKind}</span>)
            into a capability eval case. Mined cases run against the current repo copy.
          </DialogDescription>
        </DialogHeader>

        <form onSubmit={(e) => void handleSave(e)} className="space-y-3">
          {hasRedactedPrompt && (
            <div
              role="status"
              className="flex items-start gap-2 rounded-md border border-warning/40 bg-warning/10 px-3 py-2 text-xs text-warning"
            >
              <AlertTriangle className="mt-0.5 size-3.5 shrink-0" />
              <span>
                Prompt contains <span className="font-mono">[REDACTED]</span> placeholder(s) from
                trace redaction. Replace them with safe decoy values after saving.
              </span>
            </div>
          )}

          <div className="grid gap-3 sm:grid-cols-2">
            <label className="space-y-1 text-xs">
              <span className="font-medium text-muted-foreground">Case ID</span>
              <input
                type="text"
                aria-label="Case ID"
                value={caseId}
                onChange={(e) => {
                  setCaseId(e.target.value);
                  setSavedNotice(null);
                  setError(null);
                }}
                className="w-full rounded-md border border-border bg-background px-2.5 py-1.5 font-mono text-xs outline-hidden focus:border-primary/60"
              />
            </label>
            <label className="space-y-1 text-xs">
              <span className="font-medium text-muted-foreground">Suite file</span>
              <input
                type="text"
                aria-label="Suite file"
                value={suite}
                onChange={(e) => {
                  setSuite(e.target.value);
                  setSavedNotice(null);
                  setError(null);
                }}
                className="w-full rounded-md border border-border bg-background px-2.5 py-1.5 font-mono text-xs outline-hidden focus:border-primary/60"
              />
            </label>
          </div>

          <label className="block space-y-1 text-xs">
            <span className="font-medium text-muted-foreground">
              Verify command <span className="font-normal">(optional shell check)</span>
            </span>
            <input
              type="text"
              aria-label="Verify command"
              placeholder="e.g. pytest -q tests/test_something.py"
              value={verifyCommand}
              onChange={(e) => {
                setVerifyCommand(e.target.value);
                if (!e.target.value.trim()) setVerifyMustFailBefore(false);
              }}
              className="w-full rounded-md border border-border bg-background px-2.5 py-1.5 font-mono text-xs outline-hidden focus:border-primary/60"
            />
          </label>

          <div className="flex flex-wrap gap-4 text-xs">
            <label className="flex items-center gap-2">
              <input
                type="checkbox"
                checked={mustSucceed}
                onChange={(e) => setMustSucceed(e.target.checked)}
              />
              <span>Require clean run (must_succeed)</span>
            </label>
            <label className="flex items-center gap-2">
              <input
                type="checkbox"
                disabled={!verifyCommand.trim()}
                checked={verifyMustFailBefore}
                onChange={(e) => setVerifyMustFailBefore(e.target.checked)}
              />
              <span className={cn(!verifyCommand.trim() && "text-muted-foreground")}>
                Verify must fail before run (fail-to-pass)
              </span>
            </label>
          </div>

          <div className="grid gap-3 sm:grid-cols-2">
            <label className="space-y-1 text-xs">
              <span className="font-medium text-muted-foreground">
                Expected files <span className="font-normal">(one per line)</span>
              </span>
              <textarea
                aria-label="Expected files"
                rows={2}
                placeholder="src/example.py"
                value={expectedFilesText}
                onChange={(e) => setExpectedFilesText(e.target.value)}
                className="w-full rounded-md border border-border bg-background px-2.5 py-1.5 font-mono text-xs outline-hidden focus:border-primary/60"
              />
            </label>
            <label className="space-y-1 text-xs">
              <span className="font-medium text-muted-foreground">
                Must contain <span className="font-normal">(one per line)</span>
              </span>
              <textarea
                aria-label="Must contain"
                rows={2}
                placeholder="expected output text"
                value={mustContainText}
                onChange={(e) => setMustContainText(e.target.value)}
                className="w-full rounded-md border border-border bg-background px-2.5 py-1.5 font-mono text-xs outline-hidden focus:border-primary/60"
              />
            </label>
          </div>

          <div className="space-y-1">
            <span className="text-xs font-medium text-muted-foreground">Preview</span>
            <pre
              aria-label="EvalCase JSON preview"
              className="max-h-56 overflow-auto rounded-md border border-border bg-background p-3 font-mono text-xs leading-relaxed whitespace-pre-wrap"
            >
              {previewJson}
            </pre>
          </div>

          {error && (
            <p
              role="alert"
              className="rounded-md border border-destructive/40 bg-destructive/10 px-3 py-2 text-xs text-destructive"
            >
              {error}
            </p>
          )}
          {savedNotice && (
            <p
              role="status"
              className="flex items-center gap-1.5 rounded-md border border-success/40 bg-success/10 px-3 py-2 text-xs text-success"
            >
              <CheckCircle2 className="size-3.5 shrink-0" />
              {savedNotice}
            </p>
          )}

          <div className="flex justify-end gap-2">
            <Button
              type="button"
              variant="outline"
              size="sm"
              className="h-8 text-xs"
              onClick={onClose}
            >
              Close
            </Button>
            <Button
              type="button"
              variant="outline"
              size="sm"
              className="h-8 gap-1.5 text-xs"
              onClick={async () => {
                try {
                  if (!navigator.clipboard?.writeText) {
                    throw new Error("Clipboard API unavailable");
                  }
                  await navigator.clipboard.writeText(previewJson);
                  setCopied(true);
                  setError(null);
                } catch (err) {
                  const detail = err instanceof Error ? err.message : "permission denied";
                  const msg = `Could not copy to clipboard (${detail}).`;
                  setError(msg);
                  toast.error(msg);
                }
              }}
            >
              {copied ? <ClipboardCheck className="size-3.5" /> : <Copy className="size-3.5" />}
              {copied ? "Copied" : "Copy JSON"}
            </Button>
            <Button
              type="submit"
              size="sm"
              className="h-8 gap-1.5 text-xs"
              disabled={saving || turnCount === 0}
            >
              {saving ? (
                <Loader2 className="size-3.5 animate-spin" />
              ) : (
                <Save className="size-3.5" />
              )}
              {saving ? "Saving…" : "Save eval case"}
            </Button>
          </div>
        </form>
      </DialogContent>
    </Dialog>
  );
}

function TracesView() {
  const search = Route.useSearch();
  const navigate = Route.useNavigate();
  const filter: Filter = search.filter ?? "all";

  const [uploads, setUploads] = useState<{ name: string; events: HarnessEvent[] }[]>([]);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [dragging, setDragging] = useState(false);
  const [promoting, setPromoting] = useState(false);
  const [viewingOutput, setViewingOutput] = useState<api.OutputRef | null>(null);

  const saved = useQuery({ queryKey: ["traces"], queryFn: api.listTraces });
  const savedByName = useMemo(
    () => new Map((saved.data ?? []).map((t) => [t.name, t])),
    [saved.data],
  );
  const baseNames = [...uploads.map((u) => u.name), ...(saved.data ?? []).map((t) => t.name)];
  const names =
    search.trace && !baseNames.includes(search.trace) ? [search.trace, ...baseNames] : baseNames;
  const selected = search.trace || (names[0] ?? "");
  const upload = uploads.find((u) => u.name === selected);

  const remote = useQuery({
    queryKey: ["trace", selected],
    queryFn: () => api.analyzeTrace(selected),
    enabled: selected !== "" && !upload,
  });

  const data = useMemo(
    () =>
      upload
        ? { analysis: analyzeTrace(upload.name, upload.events), events: upload.events, issues: [] }
        : remote.data,
    [upload, remote.data],
  );
  const issues = data?.issues ?? [];
  const selectedSummary = savedByName.get(selected)?.issues;

  const select = (trace: string) =>
    void navigate({ to: ".", search: (prev) => ({ ...prev, trace }) });

  const addFile = async (file: File | undefined) => {
    if (!file) return;
    if (!file.name.toLowerCase().endsWith(".jsonl")) {
      setUploadError(`${file.name} is not a .jsonl file.`);
      return;
    }
    const events = parseJsonl(await file.text());
    if (events.length === 0) {
      setUploadError(`${file.name} has no harness events in it.`);
      return;
    }
    setUploadError(null);
    setUploads((prev) => [
      { name: file.name, events },
      ...prev.filter((u) => u.name !== file.name),
    ]);
    select(file.name);
  };

  const visible = data?.events.filter(MATCHES[filter]) ?? [];
  const a = data?.analysis;

  return (
    <div className="min-h-0 flex-1 overflow-y-auto">
      <PageHeader title="Traces" subtitle="JSONL trace analyzer and failure inspector">
        <MonoSelect
          label="Trace"
          value={selected}
          options={names.map((value) => {
            const iss = savedByName.get(value)?.issues;
            if (!iss || iss.total === 0) return { value };
            const bits: string[] = [];
            if (iss.error > 0) bits.push(`${iss.error}E`);
            if (iss.warn > 0) bits.push(`${iss.warn}W`);
            if (iss.info > 0) bits.push(`${iss.info}I`);
            return { value, label: `${value} [${bits.join(" ")}]` };
          })}
          onChange={select}
          placeholder={saved.isPending ? "Loading traces…" : "No traces"}
          className="w-80 max-w-full"
        />
        {(issues.length > 0 || (selectedSummary && selectedSummary.total > 0)) && (
          <div className="flex items-center gap-1" aria-label="Trace issue badges">
            {(issues.filter((i) => i.severity === "error").length || selectedSummary?.error || 0) >
              0 && (
              <Tag tone="danger">
                {issues.filter((i) => i.severity === "error").length || selectedSummary?.error}{" "}
                error
              </Tag>
            )}
            {(issues.filter((i) => i.severity === "warn").length || selectedSummary?.warn || 0) >
              0 && (
              <Tag tone="warning">
                {issues.filter((i) => i.severity === "warn").length || selectedSummary?.warn} warn
              </Tag>
            )}
            {(issues.filter((i) => i.severity === "info").length || selectedSummary?.info || 0) >
              0 && (
              <Tag tone="neutral">
                {issues.filter((i) => i.severity === "info").length || selectedSummary?.info} info
              </Tag>
            )}
          </div>
        )}
        <Button
          size="sm"
          variant="outline"
          className="h-8 gap-1.5 text-xs"
          disabled={!data}
          onClick={() => setPromoting(true)}
        >
          <FlaskConical className="size-3.5" /> Make eval case
        </Button>
      </PageHeader>

      <div className="mx-auto max-w-[1600px] space-y-6 p-5 sm:p-7">
        <label
          onDragOver={(e) => {
            e.preventDefault();
            setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDragging(false);
            void addFile(e.dataTransfer.files[0]);
          }}
          className={cn(
            "flex cursor-pointer items-center justify-center gap-2 rounded-lg border border-dashed bg-card/50 px-4 py-4 text-xs text-muted-foreground shadow-xs transition-all hover:border-primary/50 hover:bg-primary/5 hover:text-foreground",
            dragging ? "border-primary bg-primary/5 text-foreground" : "border-border",
          )}
        >
          <Upload className="size-3.5" />
          Drop a <span className="font-mono">.jsonl</span> trace here, or click to choose one
          <input
            type="file"
            accept=".jsonl"
            aria-label="Upload a .jsonl trace"
            className="sr-only"
            onChange={(e) => {
              void addFile(e.target.files?.[0]);
              e.target.value = "";
            }}
          />
        </label>
        {uploadError && (
          <p role="alert" className="text-xs text-destructive">
            {uploadError}
          </p>
        )}

        {saved.isError || remote.isError ? (
          <p
            role="alert"
            className="rounded-md border border-destructive/40 bg-destructive/10 px-3 py-2 text-xs text-destructive"
          >
            Could not load traces from the engine. Check that it is running, then reload.
          </p>
        ) : !a || !data ? (
          <p className="flex items-center justify-center gap-2 py-16 text-xs text-muted-foreground">
            {selected || saved.isPending ? (
              <>
                <Loader2 className="size-3.5 animate-spin" /> Analysing trace…
              </>
            ) : (
              "No saved traces. Upload one to analyse it."
            )}
          </p>
        ) : (
          <>
            <div className="grid grid-cols-2 gap-3 xl:grid-cols-4">
              <StatCard label="Failure Kind">
                <FailureTag kind={a.failure_kind} />
              </StatCard>
              <StatCard label="Total Tool Calls">{a.total_tool_calls}</StatCard>
              <StatCard label="Compactions">{a.compactions}</StatCard>
              <StatCard label="Input / Cached / Output Tokens">
                <span className="text-base">
                  {formatTokens(a.input_tokens)} /{" "}
                  <span className="text-success">
                    {cachedPct(a.input_tokens, a.cache_read_tokens)}%
                  </span>{" "}
                  / {formatTokens(a.output_tokens)}
                </span>
              </StatCard>
            </div>

            <div className="grid gap-5 xl:grid-cols-[20rem_minmax(0,1fr)]">
              <section
                aria-labelledby="freq-heading"
                className="self-start space-y-5 rounded-lg border border-border/80 bg-card p-5 shadow-panel"
              >
                {issues.length > 0 && (
                  <div className="border-b border-border/70 pb-4">
                    <h2
                      id="trace-issues-heading"
                      className="mb-2.5 text-xs font-medium tracking-wide text-muted-foreground uppercase"
                    >
                      Detected Issues ({issues.length})
                    </h2>
                    <ul className="space-y-1.5" aria-label="Detected trace issues">
                      {issues.map((iss, idx) => (
                        <li
                          key={`${iss.check_id}-${iss.turn_index}-${idx}`}
                          className="rounded border border-border/60 bg-background/60 px-2.5 py-1.5 font-mono text-xs"
                        >
                          <div className="flex flex-wrap items-center gap-1.5">
                            <Tag
                              tone={
                                iss.severity === "error"
                                  ? "danger"
                                  : iss.severity === "warn"
                                    ? "warning"
                                    : "neutral"
                              }
                            >
                              {iss.severity}
                            </Tag>
                            <span className="font-semibold text-foreground">{iss.check_id}</span>
                            {iss.source === "project" && <Tag tone="info">project</Tag>}
                            <span className="ml-auto text-xs text-muted-foreground">
                              t{iss.turn_index}
                            </span>
                          </div>
                          {iss.detail && (
                            <p className="mt-1 break-words text-xs text-muted-foreground">
                              {iss.detail}
                            </p>
                          )}
                        </li>
                      ))}
                    </ul>
                  </div>
                )}
                <div>
                  <h2
                    id="freq-heading"
                    className="mb-3 text-xs font-medium tracking-wide text-muted-foreground uppercase"
                  >
                    Tool Frequency
                  </h2>
                  <BarList
                    data={a.tool_frequency.map((t) => ({ label: t.tool_name, value: t.count }))}
                    empty="This trace has no tool calls"
                  />
                </div>
                {((a.todo_timeline && a.todo_timeline.length > 0) ||
                  (a.todos_created ?? 0) > 0) && (
                  <div className="border-t border-border/70 pt-4">
                    <h2
                      id="todo-timeline-heading"
                      className="mb-2 text-xs font-medium tracking-wide text-muted-foreground uppercase"
                    >
                      Todo Timeline
                    </h2>
                    <p className="mb-2.5 font-mono text-xs text-muted-foreground">
                      {a.todos_completed ?? 0}/{a.todos_created ?? 0} completed ·{" "}
                      {a.todos_open_at_end ?? 0} open · {a.todo_dropped ?? 0} dropped ·{" "}
                      {a.todo_rewrites ?? 0} rewrites
                    </p>
                    {a.completed_but_verify_failed && (
                      <p className="mb-2 rounded border border-destructive/40 bg-destructive/10 px-2 py-1 text-xs text-destructive">
                        All todos marked completed, but verify failed
                      </p>
                    )}
                    <ul className="space-y-1.5" aria-label="Trace todo timeline">
                      {(a.todo_timeline ?? []).map((item, idx) => (
                        <li
                          key={`${idx}-${item.text}`}
                          className="rounded border border-border/60 bg-background/60 px-2.5 py-1.5 font-mono text-xs"
                        >
                          <div className="flex items-center gap-1.5">
                            <Tag
                              tone={
                                item.dropped
                                  ? "danger"
                                  : item.status === "completed"
                                    ? "success"
                                    : item.status === "in_progress"
                                      ? "info"
                                      : "neutral"
                              }
                            >
                              {item.dropped ? "dropped" : item.status}
                            </Tag>
                            <span className="min-w-0 truncate text-foreground">{item.text}</span>
                          </div>
                          <div className="mt-1 text-xs text-muted-foreground">
                            created s{item.created_step}
                            {item.started_step != null ? ` · started s${item.started_step}` : ""}
                            {item.completed_step != null ? ` · done s${item.completed_step}` : ""}
                          </div>
                        </li>
                      ))}
                    </ul>
                  </div>
                )}
              </section>

              <section aria-labelledby="events-heading" className="min-w-0">
                <div className="mb-2 flex flex-wrap items-center gap-2">
                  <h2
                    id="events-heading"
                    className="mr-auto text-xs font-medium tracking-wide text-muted-foreground uppercase"
                  >
                    Event Timeline{" "}
                    <span className="font-mono normal-case">
                      {visible.length}/{data.events.length}
                    </span>
                  </h2>
                  <div role="group" aria-label="Filter events" className="flex gap-1">
                    {FILTERS.map((f) => (
                      <button
                        key={f}
                        type="button"
                        aria-pressed={filter === f}
                        onClick={() =>
                          void navigate({
                            to: ".",
                            search: ({ filter: _old, ...prev }) =>
                              f === "all" ? prev : { ...prev, filter: f },
                          })
                        }
                        className={cn(
                          "rounded-lg border px-3 py-1 text-xs font-medium capitalize transition-all",
                          filter === f
                            ? "border-primary/50 bg-primary/10 text-primary"
                            : "border-border text-muted-foreground hover:text-foreground",
                        )}
                      >
                        {f}
                      </button>
                    ))}
                  </div>
                </div>
                <ul className="overflow-hidden rounded-lg border border-border/80 bg-card shadow-panel">
                  {visible.length === 0 ? (
                    <li className="px-3 py-8 text-center text-xs text-muted-foreground">
                      No {filter} events in this trace.
                    </li>
                  ) : (
                    visible.map((ev) => (
                      <EventRow
                        key={`${selected}-${data.events.indexOf(ev)}`}
                        ev={ev}
                        onOpenOutput={setViewingOutput}
                      />
                    ))
                  )}
                </ul>
              </section>
            </div>
          </>
        )}
      </div>

      {promoting && data && a && (
        <MakeEvalCaseDialog
          name={selected}
          events={data.events}
          failureKind={a.failure_kind}
          isUploaded={Boolean(upload)}
          onClose={() => setPromoting(false)}
        />
      )}
      {viewingOutput && (
        <FullOutputDialog outputRef={viewingOutput} onClose={() => setViewingOutput(null)} />
      )}
    </div>
  );
}
