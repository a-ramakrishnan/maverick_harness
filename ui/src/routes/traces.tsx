import { useQuery } from "@tanstack/react-query";
import { createFileRoute } from "@tanstack/react-router";
import { ChevronRight, ClipboardCheck, Copy, FlaskConical, Loader2, Upload } from "lucide-react";
import { useMemo, useState } from "react";

import * as api from "@/api/client";
import type { HarnessEvent } from "@/api/client";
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
import { formatTime, formatTokens, summarizeArgs } from "@/lib/harness/format";
import { isToolError } from "@/lib/harness/timeline";
import { analyzeTrace, evalCaseFromTrace, parseJsonl } from "@/lib/harness/trace";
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
  ApprovalRequired: "warning",
  PermissionDecision: "info",
  ContextCompacted: "compact",
  AssistantReply: "pinned",
  TurnStopped: "warning",
  QueueUpdated: "neutral",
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
    case "ApprovalRequired":
      return `${ev.tool_name}  ${ev.reason}`;
    case "PermissionDecision": {
      const agentTag = ev.agent_name && ev.agent_name !== "build" ? `[${ev.agent_name}] ` : "";
      return `${agentTag}${ev.tool_name} (${ev.risk_class}) → ${ev.outcome} by ${ev.decided_by} · ${ev.source}${ev.reason ? `: ${ev.reason}` : ""}`;
    }
    case "ContextCompacted": {
      const who = ev.agent_name ? `[${ev.agent_name}] ` : "";
      const stages =
        ev.stages && ev.stages.length > 0
          ? ` [${ev.stages.map((s) => `${s.stage}: -${formatTokens(s.tokens_saved)}`).join(", ")}]`
          : "";
      return `${who}${ev.before_messages} → ${ev.after_messages} msgs (~${formatTokens(ev.tokens_before)} → ~${formatTokens(ev.tokens_after)} tokens)${stages}`;
    }
    case "AssistantReply":
      return ev.text.replace(/[#*`]+/g, "").split("\n")[0] ?? "";
    case "TurnStopped":
      return ev.reason === "steered"
        ? "Turn steered by user"
        : ev.reason === "server_restarted"
          ? "Turn stopped by server restart"
          : "Turn stopped";
    case "QueueUpdated":
      return `${ev.queued.length} queued message(s)`;
    case "RunError":
      return ev.message;
  }
}

function EventRow({ ev }: { ev: HarnessEvent }) {
  const [open, setOpen] = useState(false);
  return (
    <li className="border-b border-border last:border-b-0">
      <button
        type="button"
        aria-expanded={open}
        onClick={() => setOpen((o) => !o)}
        className="flex w-full items-center gap-2.5 px-3 py-1.5 text-left transition-colors hover:bg-accent/50"
      >
        <span className="shrink-0 font-mono text-[11px] text-muted-foreground tabular-nums">
          {formatTime(ev.ts)}
        </span>
        <Tag tone={isError(ev) ? "danger" : EVENT_TONES[ev.event_type]}>{ev.event_type}</Tag>
        <span className="min-w-0 flex-1 truncate font-mono text-[11.5px]">{summarize(ev)}</span>
        <ChevronRight
          className={cn(
            "size-3.5 shrink-0 text-muted-foreground transition-transform",
            open && "rotate-90",
          )}
        />
      </button>
      {open && (
        <pre className="overflow-x-auto border-t border-border bg-background px-3 py-2 font-mono text-[11.5px] leading-relaxed whitespace-pre-wrap">
          {JSON.stringify(ev, null, 2)}
        </pre>
      )}
    </li>
  );
}

function PromoteDialog({
  name,
  events,
  onClose,
}: {
  name: string;
  events: HarnessEvent[];
  onClose: () => void;
}) {
  const [json, setJson] = useState(() => JSON.stringify(evalCaseFromTrace(name, events), null, 2));
  const [copied, setCopied] = useState(false);
  return (
    <Dialog open onOpenChange={(open) => !open && onClose()}>
      <DialogContent className="max-w-2xl">
        <DialogHeader>
          <DialogTitle className="text-sm">Promote to Eval Case</DialogTitle>
          <DialogDescription>
            An EvalCase drafted from <span className="font-mono">{name}</span>. Edit it, then add it
            to your suite file.
          </DialogDescription>
        </DialogHeader>
        <textarea
          aria-label="EvalCase JSON"
          value={json}
          onChange={(e) => {
            setJson(e.target.value);
            setCopied(false);
          }}
          spellCheck={false}
          className="h-80 w-full resize-none rounded-md border border-border bg-background p-3 font-mono text-[11.5px] leading-relaxed outline-hidden focus:border-primary/60"
        />
        <div className="flex justify-end gap-2">
          <Button variant="outline" size="sm" className="h-8 text-xs" onClick={onClose}>
            Close
          </Button>
          <Button
            size="sm"
            className="h-8 gap-1.5 text-xs"
            onClick={async () => {
              await navigator.clipboard.writeText(json);
              setCopied(true);
            }}
          >
            {copied ? <ClipboardCheck className="size-3.5" /> : <Copy className="size-3.5" />}
            {copied ? "Copied" : "Copy JSON"}
          </Button>
        </div>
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

  const saved = useQuery({ queryKey: ["traces"], queryFn: api.listTraces });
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
        ? { analysis: analyzeTrace(upload.name, upload.events), events: upload.events }
        : remote.data,
    [upload, remote.data],
  );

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
          options={names.map((value) => ({ value }))}
          onChange={select}
          placeholder={saved.isPending ? "Loading traces…" : "No traces"}
          className="w-80 max-w-full"
        />
        <Button
          size="sm"
          variant="outline"
          className="h-8 gap-1.5 text-xs"
          disabled={!data}
          onClick={() => setPromoting(true)}
        >
          <FlaskConical className="size-3.5" /> Promote to Eval Case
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
                className="self-start rounded-lg border border-border/80 bg-card p-5 shadow-panel"
              >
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
                          "rounded-lg border px-3 py-1 text-[11px] font-medium capitalize transition-all",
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
                      <EventRow key={`${selected}-${data.events.indexOf(ev)}`} ev={ev} />
                    ))
                  )}
                </ul>
              </section>
            </div>
          </>
        )}
      </div>

      {promoting && data && (
        <PromoteDialog name={selected} events={data.events} onClose={() => setPromoting(false)} />
      )}
    </div>
  );
}
