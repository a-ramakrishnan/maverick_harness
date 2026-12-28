import { useQuery } from "@tanstack/react-query";
import { createFileRoute, Link } from "@tanstack/react-router";
import { ExternalLink, Loader2, RefreshCw } from "lucide-react";
import { useState } from "react";

import * as api from "@/api/client";
import type {
  TelemetryApprovalsReport,
  TelemetryCacheReport,
  TelemetryCostReport,
  TelemetryFailuresReport,
  TelemetryIssuesReport,
  TelemetryOverviewReport,
  TelemetryReportName,
  TelemetryShellReport,
  TelemetryToolsReport,
} from "@/api/client";
import { MonoSelect } from "@/components/common/MonoSelect";
import { PageHeader, StatCard } from "@/components/common/PageHeader";
import { Tag } from "@/components/common/Tag";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Switch } from "@/components/ui/switch";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import { formatDateTime, formatDateTimeTooltip, formatTokens } from "@/lib/harness/format";
import { cn } from "@/lib/utils";

const TITLE = "Telemetry · Mel Harness";
const DESCRIPTION =
  "Query local trace telemetry across TUI, CLI, Web UI, and Zed: tool usage, shell tool candidates, approvals, failures, and cost.";

export const Route = createFileRoute("/telemetry")({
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
  component: TelemetryView,
});

const REPORT_TABS: { id: TelemetryReportName; label: string }[] = [
  { id: "overview", label: "Overview" },
  { id: "tools", label: "Tools" },
  { id: "shell", label: "Shell" },
  { id: "approvals", label: "Approvals" },
  { id: "failures", label: "Failures" },
  { id: "cost", label: "Cost" },
  { id: "cache", label: "Cache" },
  { id: "issues", label: "Issues" },
];

const SINCE_OPTIONS = [
  { value: "24h", label: "Last 24h" },
  { value: "7d", label: "Last 7d" },
  { value: "30d", label: "Last 30d" },
  { value: "90d", label: "Last 90d" },
  { value: "all", label: "All time" },
];

const SURFACE_OPTIONS = [
  { value: "all", label: "All surfaces" },
  { value: "tui", label: "TUI" },
  { value: "cli", label: "CLI" },
  { value: "web", label: "Web UI" },
  { value: "zed", label: "Zed" },
  { value: "eval", label: "Eval" },
];

function formatCost(costUsd: number | null | undefined): string {
  if (costUsd == null) return "–";
  if (costUsd === 0) return "$0.00";
  if (costUsd < 0.01) return `$${costUsd.toFixed(4)}`;
  return `$${costUsd.toFixed(2)}`;
}

function formatMs(ms: number | null | undefined): string {
  if (ms == null) return "–";
  if (ms >= 1000) return `${(ms / 1000).toFixed(2)}s`;
  return `${ms}ms`;
}

function formatBytes(n: number): string {
  if (n < 1024) return `${n} B`;
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`;
  return `${(n / (1024 * 1024)).toFixed(1)} MB`;
}

function TraceLink({ relPath }: { relPath: string }) {
  if (!relPath) return <span className="text-muted-foreground">–</span>;
  const short = relPath.split("/").slice(-1)[0] ?? relPath;
  return (
    <Link
      to="/traces"
      search={{ trace: relPath }}
      className="inline-flex items-center gap-1 font-mono text-[11px] text-primary hover:underline"
      title={relPath}
    >
      <span className="max-w-44 truncate">{short}</span>
      <ExternalLink className="size-3 shrink-0" />
    </Link>
  );
}

export function TelemetryView() {
  const [activeTab, setActiveTab] = useState<TelemetryReportName>("overview");
  const [since, setSince] = useState("30d");
  const [surface, setSurface] = useState("all");
  const [model, setModel] = useState("");
  const [includeEvals, setIncludeEvals] = useState(false);

  const trimmedModel = model.trim();
  const query = useQuery({
    queryKey: ["telemetry", activeTab, since, surface, trimmedModel, includeEvals],
    queryFn: () =>
      api.getTelemetryReport(activeTab, {
        since,
        surface,
        ...(trimmedModel ? { model: trimmedModel } : {}),
        include_evals: includeEvals,
      }),
  });

  const data = query.data;

  return (
    <div className="flex min-h-0 flex-1 flex-col overflow-hidden">
      <PageHeader
        title="Telemetry"
        subtitle="Local trace index across TUI, CLI, Web UI, and Zed — reports refresh automatically on read."
      >
        <Button
          type="button"
          variant="outline"
          size="sm"
          onClick={() => void query.refetch()}
          disabled={query.isFetching}
          className="gap-1.5"
        >
          {query.isFetching ? (
            <Loader2 className="size-3.5 animate-spin" />
          ) : (
            <RefreshCw className="size-3.5" />
          )}
          Refresh
        </Button>
      </PageHeader>

      <div className="flex flex-wrap items-center gap-2 border-b border-border bg-card/60 px-6 py-2.5">
        <div role="tablist" aria-label="Telemetry reports" className="flex flex-wrap gap-1">
          {REPORT_TABS.map((tab) => (
            <button
              key={tab.id}
              role="tab"
              type="button"
              aria-selected={activeTab === tab.id}
              onClick={() => setActiveTab(tab.id)}
              className={cn(
                "rounded-md px-2.5 py-1 text-xs font-medium transition-colors",
                activeTab === tab.id
                  ? "bg-primary text-primary-foreground"
                  : "text-muted-foreground hover:bg-accent hover:text-foreground",
              )}
            >
              {tab.label}
            </button>
          ))}
        </div>

        <div className="ml-auto flex flex-wrap items-center gap-2">
          <MonoSelect
            label="Time range"
            value={since}
            onChange={setSince}
            options={SINCE_OPTIONS}
            className="h-7 w-28 text-xs"
          />
          <MonoSelect
            label="Surface filter"
            value={surface}
            onChange={setSurface}
            options={SURFACE_OPTIONS}
            className="h-7 w-32 text-xs"
          />
          <Input
            aria-label="Model filter"
            placeholder="Filter model…"
            value={model}
            onChange={(e) => setModel(e.target.value)}
            className="h-7 w-36 font-mono text-xs"
          />
          <label className="flex cursor-pointer items-center gap-1.5 text-xs text-muted-foreground">
            <Switch
              aria-label="Include eval traces"
              checked={includeEvals}
              onCheckedChange={setIncludeEvals}
            />
            <span>Include evals</span>
          </label>
        </div>
      </div>

      <div className="min-h-0 flex-1 overflow-y-auto px-6 py-5">
        {query.isLoading ? (
          <div className="flex items-center gap-2 py-12 text-xs text-muted-foreground">
            <Loader2 className="size-4 animate-spin" />
            Loading telemetry report…
          </div>
        ) : query.isError ? (
          <p
            role="alert"
            className="rounded-md border border-destructive/40 bg-destructive/10 p-3 text-xs text-destructive"
          >
            {query.error instanceof Error ? query.error.message : "Failed to load telemetry."}
          </p>
        ) : !data ? null : (
          <div className="space-y-5">
            {data.report === "overview" && <OverviewPanel data={data} />}
            {data.report === "tools" && <ToolsPanel data={data} />}
            {data.report === "shell" && <ShellPanel data={data} />}
            {data.report === "approvals" && <ApprovalsPanel data={data} />}
            {data.report === "failures" && <FailuresPanel data={data} />}
            {data.report === "cost" && <CostPanel data={data} />}
            {data.report === "cache" && <CachePanel data={data} />}
            {data.report === "issues" && <IssuesPanel data={data} />}

            <p className="font-mono text-[11px] text-muted-foreground">
              Index: {data.meta.indexed_traces} trace(s) · {data.meta.indexed_turns} turn(s)
              {data.meta.broken_lines > 0 ? ` · ${data.meta.broken_lines} broken line(s)` : ""}
              {data.meta.last_updated_at ? (
                <span title={formatDateTimeTooltip(data.meta.last_updated_at)}>
                  {" "}
                  · updated {formatDateTime(data.meta.last_updated_at)}
                </span>
              ) : (
                ""
              )}
            </p>
          </div>
        )}
      </div>
    </div>
  );
}

function OverviewPanel({ data }: { data: TelemetryOverviewReport }) {
  const s = data.summary;
  return (
    <>
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-6">
        <StatCard label="Runs" hint={`${s.sessions} sessions`}>
          {s.runs}
        </StatCard>
        <StatCard label="Turns" hint={`${s.compactions} compactions`}>
          {s.turns}
        </StatCard>
        <StatCard label="Tool calls" hint={`${s.repeated_calls} repeats`}>
          {s.tool_calls}
        </StatCard>
        <StatCard label="Errors">
          <span className={s.errors > 0 ? "text-destructive" : "text-success"}>{s.errors}</span>
        </StatCard>
        <StatCard label="Tokens" hint={`${formatTokens(s.cache_read_tokens)} cached`}>
          {formatTokens(s.input_tokens + s.output_tokens)}
        </StatCard>
        <StatCard label="Est. Cost">{formatCost(s.cost_usd)}</StatCard>
      </div>

      <section className="space-y-2">
        <h2 className="text-xs font-semibold tracking-wide text-muted-foreground uppercase">
          Activity by day
        </h2>
        <div className="rounded-lg border border-border">
          <Table>
            <TableHeader>
              <TableRow>
                <TableHead>Day</TableHead>
                <TableHead className="text-right">Runs</TableHead>
                <TableHead className="text-right">Turns</TableHead>
                <TableHead className="text-right">Tools</TableHead>
                <TableHead className="text-right">Errors</TableHead>
                <TableHead className="text-right">Tokens (in / out)</TableHead>
                <TableHead className="text-right">Cost</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {data.by_day.length === 0 ? (
                <TableRow>
                  <TableCell colSpan={7} className="text-center text-xs text-muted-foreground">
                    No traces in this window.
                  </TableCell>
                </TableRow>
              ) : (
                data.by_day.map((row) => (
                  <TableRow key={row.day}>
                    <TableCell className="font-mono text-xs font-medium">{row.day}</TableCell>
                    <TableCell className="text-right font-mono text-xs">{row.runs}</TableCell>
                    <TableCell className="text-right font-mono text-xs">{row.turns}</TableCell>
                    <TableCell className="text-right font-mono text-xs">{row.tool_calls}</TableCell>
                    <TableCell className="text-right font-mono text-xs">{row.errors}</TableCell>
                    <TableCell className="text-right font-mono text-xs">
                      {formatTokens(row.input_tokens)} / {formatTokens(row.output_tokens)}
                    </TableCell>
                    <TableCell className="text-right font-mono text-xs">
                      {formatCost(row.cost_usd)}
                    </TableCell>
                  </TableRow>
                ))
              )}
            </TableBody>
          </Table>
        </div>
      </section>

      {data.recent_traces.length > 0 && (
        <section className="space-y-2">
          <h2 className="text-xs font-semibold tracking-wide text-muted-foreground uppercase">
            Recent traces
          </h2>
          <div className="rounded-lg border border-border">
            <Table>
              <TableHeader>
                <TableRow>
                  <TableHead>Trace</TableHead>
                  <TableHead>Surface</TableHead>
                  <TableHead>Model</TableHead>
                  <TableHead className="text-right">Turns</TableHead>
                  <TableHead className="text-right">Tools</TableHead>
                  <TableHead className="text-right">Errors</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {data.recent_traces.map((tr) => (
                  <TableRow key={tr.rel_path}>
                    <TableCell>
                      <TraceLink relPath={tr.rel_path} />
                    </TableCell>
                    <TableCell>
                      <Tag tone="neutral">{tr.surface}</Tag>
                    </TableCell>
                    <TableCell className="font-mono text-xs text-muted-foreground">
                      {tr.model_spec || "–"}
                    </TableCell>
                    <TableCell className="text-right font-mono text-xs">{tr.turns}</TableCell>
                    <TableCell className="text-right font-mono text-xs">{tr.tool_calls}</TableCell>
                    <TableCell className="text-right font-mono text-xs">{tr.errors}</TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          </div>
        </section>
      )}
    </>
  );
}

function ToolsPanel({ data }: { data: TelemetryToolsReport }) {
  return (
    <>
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
        <StatCard label="Tools used">{data.summary.unique_tools}</StatCard>
        <StatCard label="Total calls">{data.summary.total_calls}</StatCard>
        <StatCard label="Tool errors">
          <span className={data.summary.total_errors > 0 ? "text-destructive" : "text-success"}>
            {data.summary.total_errors}
          </span>
        </StatCard>
        <StatCard label="Error rate">{`${(data.summary.error_rate * 100).toFixed(1)}%`}</StatCard>
      </div>
      <div className="rounded-lg border border-border">
        <Table>
          <TableHeader>
            <TableRow>
              <TableHead>Tool</TableHead>
              <TableHead className="text-right">Calls</TableHead>
              <TableHead className="text-right">Errors</TableHead>
              <TableHead className="text-right">Error %</TableHead>
              <TableHead className="text-right">p50</TableHead>
              <TableHead className="text-right">p95</TableHead>
              <TableHead className="text-right">Outputs</TableHead>
              <TableHead>Trace</TableHead>
            </TableRow>
          </TableHeader>
          <TableBody>
            {data.tools.length === 0 ? (
              <TableRow>
                <TableCell colSpan={8} className="text-center text-xs text-muted-foreground">
                  No tool calls recorded in this window.
                </TableCell>
              </TableRow>
            ) : (
              data.tools.map((row) => (
                <TableRow key={row.tool_name}>
                  <TableCell className="font-mono text-xs font-medium">{row.tool_name}</TableCell>
                  <TableCell className="text-right font-mono text-xs">{row.calls}</TableCell>
                  <TableCell className="text-right font-mono text-xs">{row.errors}</TableCell>
                  <TableCell className="text-right font-mono text-xs">
                    {(row.error_rate * 100).toFixed(1)}%
                  </TableCell>
                  <TableCell className="text-right font-mono text-xs">
                    {formatMs(row.p50_duration_ms)}
                  </TableCell>
                  <TableCell className="text-right font-mono text-xs">
                    {formatMs(row.p95_duration_ms)}
                  </TableCell>
                  <TableCell className="text-right font-mono text-xs">
                    {formatBytes(row.total_output_bytes)}
                  </TableCell>
                  <TableCell>
                    <TraceLink relPath={row.sample_trace} />
                  </TableCell>
                </TableRow>
              ))
            )}
          </TableBody>
        </Table>
      </div>
    </>
  );
}

function ShellPanel({ data }: { data: TelemetryShellReport }) {
  return (
    <>
      <div className="grid grid-cols-3 gap-3">
        <StatCard label="Shell calls">{data.summary.total_shell_calls}</StatCard>
        <StatCard label="Unique commands">{data.summary.unique_commands}</StatCard>
        <StatCard label="Tool candidates" hint="3+ uses across 2+ sessions">
          <span className={data.summary.tool_candidates > 0 ? "text-warning" : ""}>
            {data.summary.tool_candidates}
          </span>
        </StatCard>
      </div>
      <div className="rounded-lg border border-border">
        <Table>
          <TableHeader>
            <TableRow>
              <TableHead>Command</TableHead>
              <TableHead className="text-right">Uses</TableHead>
              <TableHead className="text-right">Sessions</TableHead>
              <TableHead className="text-right">Errors</TableHead>
              <TableHead>Signal</TableHead>
              <TableHead>Example</TableHead>
              <TableHead>Trace</TableHead>
            </TableRow>
          </TableHeader>
          <TableBody>
            {data.commands.length === 0 ? (
              <TableRow>
                <TableCell colSpan={7} className="text-center text-xs text-muted-foreground">
                  No run_bash commands in this window.
                </TableCell>
              </TableRow>
            ) : (
              data.commands.map((row) => (
                <TableRow key={row.command_key}>
                  <TableCell className="font-mono text-xs font-medium">{row.command_key}</TableCell>
                  <TableCell className="text-right font-mono text-xs">{row.uses}</TableCell>
                  <TableCell className="text-right font-mono text-xs">{row.sessions}</TableCell>
                  <TableCell className="text-right font-mono text-xs">{row.errors}</TableCell>
                  <TableCell>
                    {row.tool_candidate ? (
                      <Tag tone="warning">Tool candidate</Tag>
                    ) : (
                      <span className="text-xs text-muted-foreground">–</span>
                    )}
                  </TableCell>
                  <TableCell className="max-w-72 truncate font-mono text-xs text-muted-foreground">
                    {row.example_command}
                  </TableCell>
                  <TableCell>
                    <TraceLink relPath={row.sample_trace} />
                  </TableCell>
                </TableRow>
              ))
            )}
          </TableBody>
        </Table>
      </div>
    </>
  );
}

function ApprovalsPanel({ data }: { data: TelemetryApprovalsReport }) {
  const s = data.summary;
  const totalDenied = s.denied_rule + s.denied_unattended;
  return (
    <>
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-5">
        <StatCard label="Decisions">{s.total}</StatCard>
        <StatCard label="Auto-allowed">
          <span className="text-success">{s.allowed_auto}</span>
        </StatCard>
        <StatCard label="Asked">{s.asked}</StatCard>
        <StatCard label="Rejected">
          <span className={s.rejected > 0 ? "text-warning" : ""}>{s.rejected}</span>
        </StatCard>
        <StatCard label="Denied">
          <span className={totalDenied > 0 ? "text-destructive" : ""}>{totalDenied}</span>
        </StatCard>
      </div>
      <div className="rounded-lg border border-border">
        <Table>
          <TableHeader>
            <TableRow>
              <TableHead>Tool</TableHead>
              <TableHead>Risk class</TableHead>
              <TableHead className="text-right">Total</TableHead>
              <TableHead className="text-right">Auto</TableHead>
              <TableHead className="text-right">Asked</TableHead>
              <TableHead className="text-right">Approved</TableHead>
              <TableHead className="text-right">Rejected</TableHead>
              <TableHead className="text-right">Denied</TableHead>
              <TableHead>Trace</TableHead>
            </TableRow>
          </TableHeader>
          <TableBody>
            {data.by_tool_risk.length === 0 ? (
              <TableRow>
                <TableCell colSpan={9} className="text-center text-xs text-muted-foreground">
                  No permission decisions in this window.
                </TableCell>
              </TableRow>
            ) : (
              data.by_tool_risk.map((row) => (
                <TableRow key={`${row.tool_name}:${row.risk_class}`}>
                  <TableCell className="font-mono text-xs font-medium">{row.tool_name}</TableCell>
                  <TableCell>
                    <Tag tone="info">{row.risk_class}</Tag>
                  </TableCell>
                  <TableCell className="text-right font-mono text-xs">{row.total}</TableCell>
                  <TableCell className="text-right font-mono text-xs">{row.allowed_auto}</TableCell>
                  <TableCell className="text-right font-mono text-xs">{row.asked}</TableCell>
                  <TableCell className="text-right font-mono text-xs">{row.approved}</TableCell>
                  <TableCell className="text-right font-mono text-xs">{row.rejected}</TableCell>
                  <TableCell className="text-right font-mono text-xs">
                    {row.denied_rule + row.denied_unattended}
                  </TableCell>
                  <TableCell>
                    <TraceLink relPath={row.sample_trace} />
                  </TableCell>
                </TableRow>
              ))
            )}
          </TableBody>
        </Table>
      </div>
    </>
  );
}

function FailuresPanel({ data }: { data: TelemetryFailuresReport }) {
  const s = data.summary;
  return (
    <>
      <div className="grid grid-cols-3 gap-3">
        <StatCard label="Run errors">
          <span className={s.total_errors > 0 ? "text-destructive" : "text-success"}>
            {s.total_errors}
          </span>
        </StatCard>
        <StatCard label="Verify failures">
          <span className={s.verify_failures > 0 ? "text-warning" : "text-success"}>
            {s.verify_failures}
          </span>
        </StatCard>
        <StatCard label="Recall misses">
          <span className={s.recall_misses > 0 ? "text-warning" : "text-success"}>
            {s.recall_misses}
          </span>
        </StatCard>
      </div>

      <section className="space-y-2">
        <h2 className="text-xs font-semibold tracking-wide text-muted-foreground uppercase">
          RunError kinds
        </h2>
        <div className="rounded-lg border border-border">
          <Table>
            <TableHeader>
              <TableRow>
                <TableHead>Kind</TableHead>
                <TableHead className="text-right">Count</TableHead>
                <TableHead>Sample message</TableHead>
                <TableHead>Trace</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {data.error_kinds.length === 0 ? (
                <TableRow>
                  <TableCell colSpan={4} className="text-center text-xs text-muted-foreground">
                    No run errors in this window.
                  </TableCell>
                </TableRow>
              ) : (
                data.error_kinds.map((row) => (
                  <TableRow key={row.kind}>
                    <TableCell>
                      <Tag tone="danger">{row.kind}</Tag>
                    </TableCell>
                    <TableCell className="text-right font-mono text-xs">{row.count}</TableCell>
                    <TableCell className="max-w-96 truncate font-mono text-xs text-muted-foreground">
                      {row.sample_message}
                    </TableCell>
                    <TableCell>
                      <TraceLink relPath={row.sample_trace} />
                    </TableCell>
                  </TableRow>
                ))
              )}
            </TableBody>
          </Table>
        </div>
      </section>

      {data.verify_failures.length > 0 && (
        <section className="space-y-2">
          <h2 className="text-xs font-semibold tracking-wide text-muted-foreground uppercase">
            Verify failures
          </h2>
          <div className="rounded-lg border border-border">
            <Table>
              <TableHeader>
                <TableRow>
                  <TableHead>Command</TableHead>
                  <TableHead>Status</TableHead>
                  <TableHead className="text-right">Count</TableHead>
                  <TableHead>Trace</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {data.verify_failures.map((row) => (
                  <TableRow key={`${row.command}:${row.status}`}>
                    <TableCell className="font-mono text-xs">{row.command}</TableCell>
                    <TableCell>
                      <Tag tone="warning">{row.status}</Tag>
                    </TableCell>
                    <TableCell className="text-right font-mono text-xs">{row.count}</TableCell>
                    <TableCell>
                      <TraceLink relPath={row.sample_trace} />
                    </TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          </div>
        </section>
      )}

      {data.recall_miss_traces.length > 0 && (
        <section className="space-y-2">
          <h2 className="text-xs font-semibold tracking-wide text-muted-foreground uppercase">
            Recall misses
          </h2>
          <div className="rounded-lg border border-border">
            <Table>
              <TableHeader>
                <TableRow>
                  <TableHead>Trace</TableHead>
                  <TableHead className="text-right">Misses</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {data.recall_miss_traces.map((row) => (
                  <TableRow key={row.rel_path}>
                    <TableCell>
                      <TraceLink relPath={row.rel_path} />
                    </TableCell>
                    <TableCell className="text-right font-mono text-xs">{row.misses}</TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          </div>
        </section>
      )}
    </>
  );
}

function CostPanel({ data }: { data: TelemetryCostReport }) {
  const s = data.summary;
  return (
    <>
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
        <StatCard label="Input tokens">{formatTokens(s.input_tokens)}</StatCard>
        <StatCard label="Cached tokens">{formatTokens(s.cache_read_tokens)}</StatCard>
        <StatCard label="Output tokens">{formatTokens(s.output_tokens)}</StatCard>
        <StatCard
          label="Est. Cost"
          hint={`${s.priced_turns} priced · ${s.local_or_unpriced_turns} local`}
        >
          {formatCost(s.cost_usd)}
        </StatCard>
      </div>
      <div className="rounded-lg border border-border">
        <Table>
          <TableHeader>
            <TableRow>
              <TableHead>Day</TableHead>
              <TableHead>Model</TableHead>
              <TableHead className="text-right">Turns</TableHead>
              <TableHead className="text-right">Input</TableHead>
              <TableHead className="text-right">Cached</TableHead>
              <TableHead className="text-right">Output</TableHead>
              <TableHead className="text-right">Cost</TableHead>
            </TableRow>
          </TableHeader>
          <TableBody>
            {data.by_model_day.length === 0 ? (
              <TableRow>
                <TableCell colSpan={7} className="text-center text-xs text-muted-foreground">
                  No token usage recorded in this window.
                </TableCell>
              </TableRow>
            ) : (
              data.by_model_day.map((row) => (
                <TableRow key={`${row.day}:${row.model_spec}`}>
                  <TableCell className="font-mono text-xs font-medium">{row.day}</TableCell>
                  <TableCell className="font-mono text-xs">
                    {row.model_spec} {row.is_local && <Tag tone="neutral">local</Tag>}
                  </TableCell>
                  <TableCell className="text-right font-mono text-xs">{row.turns}</TableCell>
                  <TableCell className="text-right font-mono text-xs">
                    {formatTokens(row.input_tokens)}
                  </TableCell>
                  <TableCell className="text-right font-mono text-xs">
                    {formatTokens(row.cache_read_tokens)}
                  </TableCell>
                  <TableCell className="text-right font-mono text-xs">
                    {formatTokens(row.output_tokens)}
                  </TableCell>
                  <TableCell className="text-right font-mono text-xs">
                    {formatCost(row.cost_usd)}
                  </TableCell>
                </TableRow>
              ))
            )}
          </TableBody>
        </Table>
      </div>
    </>
  );
}

function issueTone(severity: string): "danger" | "warning" | "neutral" {
  if (severity === "error") return "danger";
  if (severity === "warn") return "warning";
  return "neutral";
}

function IssuesPanel({ data }: { data: TelemetryIssuesReport }) {
  const s = data.summary;
  return (
    <>
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-5">
        <StatCard label="Total Issues">{s.total_issues}</StatCard>
        <StatCard label="Errors">
          <span className={s.error_count > 0 ? "text-destructive" : "text-success"}>
            {s.error_count}
          </span>
        </StatCard>
        <StatCard label="Warnings">
          <span className={s.warn_count > 0 ? "text-warning" : "text-muted-foreground"}>
            {s.warn_count}
          </span>
        </StatCard>
        <StatCard label="Info">{s.info_count}</StatCard>
        <StatCard label="Affected Traces" hint={`${s.unique_checks} check(s)`}>
          {s.affected_traces}
        </StatCard>
      </div>

      <section className="space-y-2">
        <h2 className="text-xs font-semibold tracking-wide text-muted-foreground uppercase">
          Issues by Check
        </h2>
        <div className="rounded-lg border border-border">
          <Table>
            <TableHeader>
              <TableRow>
                <TableHead>Check ID</TableHead>
                <TableHead>Severity</TableHead>
                <TableHead>Source</TableHead>
                <TableHead className="text-right">Count</TableHead>
                <TableHead className="text-right">Traces</TableHead>
                <TableHead>Title</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {data.by_check.length === 0 ? (
                <TableRow>
                  <TableCell colSpan={6} className="text-center text-xs text-muted-foreground">
                    No trace issues detected in this window.
                  </TableCell>
                </TableRow>
              ) : (
                data.by_check.map((row) => (
                  <TableRow key={`${row.check_id}:${row.severity}`}>
                    <TableCell className="font-mono text-xs font-medium">{row.check_id}</TableCell>
                    <TableCell>
                      <Tag tone={issueTone(row.severity)}>{row.severity}</Tag>
                    </TableCell>
                    <TableCell>
                      <Tag tone={row.source === "project" ? "info" : "neutral"}>{row.source}</Tag>
                    </TableCell>
                    <TableCell className="text-right font-mono text-xs">{row.count}</TableCell>
                    <TableCell className="text-right font-mono text-xs">{row.traces}</TableCell>
                    <TableCell className="text-xs text-muted-foreground">{row.title}</TableCell>
                  </TableRow>
                ))
              )}
            </TableBody>
          </Table>
        </div>
      </section>

      {data.recent.length > 0 && (
        <section className="space-y-2">
          <h2 className="text-xs font-semibold tracking-wide text-muted-foreground uppercase">
            Recent Issues
          </h2>
          <div className="rounded-lg border border-border">
            <Table>
              <TableHeader>
                <TableRow>
                  <TableHead>Severity</TableHead>
                  <TableHead>Check</TableHead>
                  <TableHead>Turn</TableHead>
                  <TableHead>Trace</TableHead>
                  <TableHead>Detail</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {data.recent.map((row) => (
                  <TableRow key={row.id}>
                    <TableCell>
                      <Tag tone={issueTone(row.severity)}>{row.severity}</Tag>
                    </TableCell>
                    <TableCell className="font-mono text-xs">
                      {row.check_id} {row.source === "project" && <Tag tone="info">project</Tag>}
                    </TableCell>
                    <TableCell className="font-mono text-xs">#{row.turn_index}</TableCell>
                    <TableCell>
                      <TraceLink relPath={row.rel_path} />
                    </TableCell>
                    <TableCell className="max-w-md truncate font-mono text-[11px] text-muted-foreground">
                      {row.detail}
                    </TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          </div>
        </section>
      )}
    </>
  );
}

function CachePanel({ data }: { data: TelemetryCacheReport }) {
  const s = data.summary;
  const hitLabel = s.hit_rate !== null ? `${(s.hit_rate * 100).toFixed(1)}%` : "n/a";
  return (
    <>
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-6">
        <StatCard label="Hit Rate" hint={`${s.requests} req(s)`}>
          <span className={s.hit_rate !== null && s.hit_rate >= 0.8 ? "text-success" : ""}>
            {hitLabel}
          </span>
        </StatCard>
        <StatCard label="Cache Read" hint={`of ${formatTokens(s.input_tokens)} in`}>
          {formatTokens(s.cache_read_tokens)}
        </StatCard>
        <StatCard label="Write (5m)">{formatTokens(s.cache_write_5m_tokens)}</StatCard>
        <StatCard label="Write (1h)">{formatTokens(s.cache_write_1h_tokens)}</StatCard>
        <StatCard label="Cache Breaks">{s.total_breaks}</StatCard>
        <StatCard label="Unknown Breaks">
          <span className={s.unknown_breaks > 0 ? "text-warning" : "text-success"}>
            {s.unknown_breaks}
          </span>
        </StatCard>
      </div>

      <section className="space-y-2">
        <h2 className="text-xs font-semibold tracking-wide text-muted-foreground uppercase">
          Cache Hit Rate by Model
        </h2>
        <div className="rounded-lg border border-border">
          <Table>
            <TableHeader>
              <TableRow>
                <TableHead>Model</TableHead>
                <TableHead className="text-right">Reqs</TableHead>
                <TableHead className="text-right">Hit %</TableHead>
                <TableHead className="text-right">Input</TableHead>
                <TableHead className="text-right">Cache Read</TableHead>
                <TableHead className="text-right">Write 5m</TableHead>
                <TableHead className="text-right">Write 1h</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {data.by_model.length === 0 ? (
                <TableRow>
                  <TableCell colSpan={7} className="text-center text-xs text-muted-foreground">
                    No requests recorded in this window.
                  </TableCell>
                </TableRow>
              ) : (
                data.by_model.map((row) => (
                  <TableRow key={row.model_spec}>
                    <TableCell className="font-mono text-xs font-medium">
                      {row.model_spec}
                    </TableCell>
                    <TableCell className="text-right font-mono text-xs">{row.requests}</TableCell>
                    <TableCell className="text-right font-mono text-xs">
                      {row.hit_rate !== null ? `${(row.hit_rate * 100).toFixed(1)}%` : "n/a"}
                    </TableCell>
                    <TableCell className="text-right font-mono text-xs">
                      {formatTokens(row.input_tokens)}
                    </TableCell>
                    <TableCell className="text-right font-mono text-xs text-success">
                      {formatTokens(row.cache_read_tokens)}
                    </TableCell>
                    <TableCell className="text-right font-mono text-xs">
                      {formatTokens(row.cache_write_5m_tokens)}
                    </TableCell>
                    <TableCell className="text-right font-mono text-xs">
                      {formatTokens(row.cache_write_1h_tokens)}
                    </TableCell>
                  </TableRow>
                ))
              )}
            </TableBody>
          </Table>
        </div>
      </section>

      {data.breaks_by_reason.length > 0 && (
        <section className="space-y-2">
          <h2 className="text-xs font-semibold tracking-wide text-muted-foreground uppercase">
            Cache Breaks by Reason
          </h2>
          <div className="rounded-lg border border-border">
            <Table>
              <TableHeader>
                <TableRow>
                  <TableHead>Reason</TableHead>
                  <TableHead className="text-right">Count</TableHead>
                  <TableHead className="text-right">Traces</TableHead>
                  <TableHead className="text-right">Rewrite Tokens</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {data.breaks_by_reason.map((row) => (
                  <TableRow key={row.reason}>
                    <TableCell>
                      <Tag tone={row.reason === "unknown" ? "warning" : "neutral"}>
                        {row.reason}
                      </Tag>
                    </TableCell>
                    <TableCell className="text-right font-mono text-xs">{row.count}</TableCell>
                    <TableCell className="text-right font-mono text-xs">{row.traces}</TableCell>
                    <TableCell className="text-right font-mono text-xs">
                      {formatTokens(row.rewrite_tokens)}
                    </TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          </div>
        </section>
      )}

      {data.recent_breaks.length > 0 && (
        <section className="space-y-2">
          <h2 className="text-xs font-semibold tracking-wide text-muted-foreground uppercase">
            Recent Cache Breaks
          </h2>
          <div className="rounded-lg border border-border">
            <Table>
              <TableHeader>
                <TableRow>
                  <TableHead>Reason</TableHead>
                  <TableHead>Model</TableHead>
                  <TableHead>Turn</TableHead>
                  <TableHead>Trace</TableHead>
                  <TableHead>Detail</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {data.recent_breaks.map((row) => (
                  <TableRow key={row.id}>
                    <TableCell>
                      <Tag tone={row.reason === "unknown" ? "warning" : "neutral"}>
                        {row.reason}
                      </Tag>
                    </TableCell>
                    <TableCell className="font-mono text-xs">{row.model_spec}</TableCell>
                    <TableCell className="font-mono text-xs">#{row.turn_index}</TableCell>
                    <TableCell>
                      <TraceLink relPath={row.rel_path} />
                    </TableCell>
                    <TableCell className="max-w-md truncate font-mono text-[11px] text-muted-foreground">
                      {row.detail}
                    </TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          </div>
        </section>
      )}
    </>
  );
}
