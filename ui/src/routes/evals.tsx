import { useMutation } from "@tanstack/react-query";
import { createFileRoute } from "@tanstack/react-router";
import { Check, ChevronRight, ExternalLink, Loader2, Play, X } from "lucide-react";
import { Fragment, useState } from "react";

import * as api from "@/api/client";
import type { EvalCaseResult, EvalKindFilter } from "@/api/client";
import { ModelSelect, MonoSelect } from "@/components/common/MonoSelect";
import { PageHeader, StatCard } from "@/components/common/PageHeader";
import { Tag } from "@/components/common/Tag";
import { Button } from "@/components/ui/button";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import { formatTokens } from "@/lib/harness/format";
import { useHarnessState } from "@/store/harness-store";
import { evalKpis } from "@/lib/harness/trace";
import { cn } from "@/lib/utils";

const TITLE = "Evals · Mel Harness";
const DESCRIPTION = "Run graded eval suites against the Mel agent and read the scorecard.";

export const Route = createFileRoute("/evals")({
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
  component: EvalsView,
});

const SUITE_OPTIONS = api.EVAL_SUITES.map((value) => ({ value }));
const CONCURRENCY_OPTIONS = [1, 2, 3, 4, 5, 6, 7, 8].map((n) => ({ value: String(n) }));
const TRIAL_OPTIONS = [1, 2, 3, 5, 10, 20].map((n) => ({ value: String(n) }));
const KIND_OPTIONS: { value: EvalKindFilter; label: string }[] = [
  { value: "all", label: "All kinds" },
  { value: "regression", label: "Regression" },
  { value: "capability", label: "Capability" },
];

function formatEvalCost(costUsd: number | null | undefined): string {
  if (costUsd == null) return "–";
  if (costUsd === 0) return "$0.00";
  if (costUsd < 0.01) return `$${costUsd.toFixed(4)}`;
  return `$${costUsd.toFixed(2)}`;
}

function formatEvalDuration(seconds: number | undefined): string {
  const s = seconds ?? 0;
  if (s < 60) return `${s.toFixed(1)}s`;
  const mins = Math.floor(Math.round(s) / 60);
  const rem = Math.round(s) % 60;
  return `${mins}m ${String(rem).padStart(2, "0")}s`;
}

function traceHref(traceName: string): string {
  return `/traces?trace=${encodeURIComponent(traceName)}`;
}

function decisionTone(outcome: string): "success" | "warning" | "danger" | "info" | "neutral" {
  if (outcome === "allowed_auto" || outcome === "approved_once" || outcome === "approved_session") {
    return "success";
  }
  if (outcome === "denied_rule" || outcome === "rejected") return "danger";
  if (outcome === "denied_unattended") return "warning";
  return "neutral";
}

function formatBytesCompact(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

export function EvalsView() {
  const harness = useHarnessState();
  const seed = api.initialEvalReport;
  const [suite, setSuite] = useState<string>(seed?.suite ?? api.EVAL_SUITES[0]);
  const [modelOverride, setModel] = useState<string | null>(seed?.model_spec ?? null);
  const model = modelOverride ?? harness.defaultModel;
  const [concurrency, setConcurrency] = useState("4");
  const [trials, setTrials] = useState(String(seed?.trials ?? 1));
  const [kindFilter, setKindFilter] = useState<EvalKindFilter>("all");
  const [results, setResults] = useState<EvalCaseResult[]>(seed?.results ?? []);
  const [reportOf, setReportOf] = useState(seed ? `${seed.suite} · ${seed.model_spec}` : "");
  const [tracesDir, setTracesDir] = useState<string | null>(seed?.traces_dir ?? null);
  const [expanded, setExpanded] = useState<Set<string>>(new Set());

  const run = useMutation({
    mutationFn: (req: api.EvalRunRequest) =>
      api.runEvals(req, (result) => setResults((prev) => [...prev, result])),
    onMutate: (req) => {
      setResults([]);
      setExpanded(new Set());
      setTracesDir(null);
      setReportOf(`${req.suite} · ${req.model_spec}`);
    },
    onSuccess: (report) => {
      setResults(report.results);
      setTracesDir(report.traces_dir ?? null);
    },
  });

  const visibleResults =
    kindFilter === "all" ? results : results.filter((r) => r.kind === kindFilter);
  const kpis = evalKpis(visibleResults);
  const showTrials = visibleResults.some((r) => (r.trials_total ?? 1) > 1);
  const totalTools = visibleResults.reduce((sum, r) => sum + (r.tool_calls ?? 0), 0);
  const totalDuration = visibleResults.reduce((sum, r) => sum + (r.duration_seconds ?? 0), 0);
  const knownCosts = visibleResults
    .map((r) => r.cost_usd)
    .filter((c): c is number => typeof c === "number");
  const totalCost = knownCosts.length > 0 ? knownCosts.reduce((a, b) => a + b, 0) : null;
  const evaluatedVisible = visibleResults.filter((r) => !r.model_unavailable && !r.skipped_budget);
  const unavailableCount = visibleResults.filter((r) => r.model_unavailable).length;
  const skippedBudgetCount = visibleResults.filter((r) => r.skipped_budget).length;
  const passAtKCount = evaluatedVisible.filter((r) => r.pass_at_k ?? r.passed).length;
  const passAtKRate =
    evaluatedVisible.length > 0 ? Math.round((passAtKCount / evaluatedVisible.length) * 100) : 0;
  const regCases = results.filter(
    (r) => r.kind === "regression" && !r.model_unavailable && !r.skipped_budget,
  );
  const regFailed = regCases.filter((r) => !r.passed);
  const capCases = results.filter(
    (r) => r.kind === "capability" && !r.model_unavailable && !r.skipped_budget,
  );
  const splitHintParts: string[] = [];
  if (showTrials) {
    splitHintParts.push(`pass@k ${passAtKRate}% (${passAtKCount}/${evaluatedVisible.length})`);
  }
  if (regCases.length > 0) {
    splitHintParts.push(`Reg ${regCases.length - regFailed.length}/${regCases.length}`);
  }
  if (capCases.length > 0) {
    splitHintParts.push(`Cap ${capCases.filter((r) => r.passed).length}/${capCases.length}`);
  }
  if (unavailableCount > 0) {
    splitHintParts.push(`Unavailable ${unavailableCount}`);
  }
  if (skippedBudgetCount > 0) {
    splitHintParts.push(`Not run (budget) ${skippedBudgetCount}`);
  }
  const splitHint =
    splitHintParts.length > 0
      ? splitHintParts.join(" · ")
      : `${evaluatedVisible.filter((r) => r.passed).length} of ${evaluatedVisible.length} cases`;
  const toggle = (id: string) =>
    setExpanded((prev) => {
      const next = new Set(prev);
      if (!next.delete(id)) next.add(id);
      return next;
    });
  const colSpanTotal = showTrials ? 17 : 16;

  return (
    <div className="min-h-0 flex-1 overflow-y-auto">
      <PageHeader title="Evals" subtitle="Graded eval scorecard">
        <MonoSelect
          label="Suite"
          value={suite}
          options={SUITE_OPTIONS}
          onChange={setSuite}
          className="w-60"
        />
        <MonoSelect
          label="Kind"
          value={kindFilter}
          options={KIND_OPTIONS}
          onChange={(v) => setKindFilter(v as EvalKindFilter)}
          className="w-32"
        />
        <ModelSelect value={model} onChange={setModel} className="w-56" />
        <MonoSelect
          label="Trials"
          value={trials}
          options={TRIAL_OPTIONS}
          onChange={setTrials}
          className="w-16"
        />
        <MonoSelect
          label="Concurrency"
          value={concurrency}
          options={CONCURRENCY_OPTIONS}
          onChange={setConcurrency}
          className="w-16"
        />
        <Button
          size="sm"
          className="h-8 gap-1.5 text-xs"
          disabled={run.isPending}
          onClick={() =>
            run.mutate({
              suite,
              model_spec: model,
              concurrency: Number(concurrency),
              kind: kindFilter,
              trials: Number(trials),
            })
          }
        >
          {run.isPending ? (
            <Loader2 className="size-3.5 animate-spin" />
          ) : (
            <Play className="size-3.5" />
          )}
          Run Eval Suite
        </Button>
      </PageHeader>

      <div className="mx-auto max-w-[1600px] space-y-6 p-5 sm:p-7">
        <div className="grid grid-cols-2 gap-3 xl:grid-cols-5">
          <StatCard label={showTrials ? "pass^k Rate" : "Pass Rate"} hint={splitHint}>
            <span
              className={
                regFailed.length > 0
                  ? "text-destructive"
                  : kpis.passRate === 100
                    ? "text-success"
                    : kpis.passRate >= 60
                      ? "text-warning"
                      : "text-destructive"
              }
            >
              {kpis.passRate}%
            </span>
          </StatCard>
          <StatCard label="Mean Score" hint="Passed checks ÷ all checks, averaged">
            {kpis.meanScore.toFixed(2)}
          </StatCard>
          <StatCard label="Steps / Tools" hint={`${totalTools} tool calls across visible cases`}>
            {kpis.totalSteps}
          </StatCard>
          <StatCard label="Time / Cost" hint={`Est. cost: ${formatEvalCost(totalCost)}`}>
            {formatEvalDuration(totalDuration)}
          </StatCard>
          <StatCard label="Prompt Cache Hit" hint="Cached share of input tokens">
            <span className="text-success">{kpis.cacheHit}%</span>
          </StatCard>
        </div>

        <section aria-labelledby="scorecard-heading">
          <div className="mb-2 flex flex-wrap items-center gap-3">
            <h2
              id="scorecard-heading"
              className="text-xs font-medium tracking-wide text-muted-foreground uppercase"
            >
              Scorecard
            </h2>
            <span className="truncate font-mono text-[11px] text-muted-foreground">{reportOf}</span>
            {tracesDir && (
              <span className="truncate font-mono text-[11px] text-muted-foreground">
                · traces: {tracesDir}
              </span>
            )}
            <div
              className="ml-auto flex items-center gap-1"
              role="group"
              aria-label="Filter by eval kind"
            >
              {KIND_OPTIONS.map((opt) => (
                <button
                  key={opt.value}
                  type="button"
                  aria-pressed={kindFilter === opt.value}
                  onClick={() => setKindFilter(opt.value)}
                  className={cn(
                    "rounded px-2 py-0.5 font-mono text-[11px] transition-colors",
                    kindFilter === opt.value
                      ? "bg-primary text-primary-foreground"
                      : "bg-muted/60 text-muted-foreground hover:text-foreground",
                  )}
                >
                  {opt.label}
                </button>
              ))}
            </div>
            {run.isPending && (
              <span className="flex items-center gap-1.5 font-mono text-[11px] text-info">
                <Loader2 className="size-3 animate-spin" /> {results.length} cases finished
              </span>
            )}
          </div>
          {regFailed.length > 0 && (
            <p
              role="alert"
              className="mb-2 rounded-md border border-destructive/40 bg-destructive/10 px-3 py-2 text-xs font-medium text-destructive"
            >
              Regression broken: {regFailed.length} of {regCases.length} regression case(s) failed.
            </p>
          )}
          {run.isError && (
            <p
              role="alert"
              className="mb-2 rounded-md border border-destructive/40 bg-destructive/10 px-3 py-2 text-xs text-destructive"
            >
              The eval run failed: {run.error.message}
            </p>
          )}
          <div className="overflow-hidden rounded-lg border border-border/80 bg-card shadow-panel">
            <Table>
              <TableHeader>
                <TableRow className="hover:bg-transparent">
                  <TableHead className="w-8" />
                  <TableHead>Case ID</TableHead>
                  <TableHead>Kind</TableHead>
                  <TableHead>Result</TableHead>
                  {showTrials && <TableHead className="text-right">Trials</TableHead>}
                  <TableHead className="text-right">Score</TableHead>
                  <TableHead className="text-right">Steps</TableHead>
                  <TableHead className="text-right">Tools</TableHead>
                  <TableHead className="text-right">Repeats</TableHead>
                  <TableHead>Verify</TableHead>
                  <TableHead className="text-right">Todos</TableHead>
                  <TableHead className="text-right">Recall</TableHead>
                  <TableHead className="text-right">Outputs</TableHead>
                  <TableHead className="text-right">Issues</TableHead>
                  <TableHead className="text-right">Tokens</TableHead>
                  <TableHead className="text-right">Time</TableHead>
                  <TableHead className="text-right">Cost</TableHead>
                  <TableHead className="text-right">Trace</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {visibleResults.length === 0 && (
                  <TableRow>
                    <TableCell
                      colSpan={colSpanTotal + 1}
                      className="py-8 text-center text-xs text-muted-foreground"
                    >
                      {run.isPending
                        ? "Waiting for the first case to finish…"
                        : results.length > 0
                          ? `No ${kindFilter} cases in this report.`
                          : "No results yet. Press Run Eval Suite."}
                    </TableCell>
                  </TableRow>
                )}
                {visibleResults.map((r) => {
                  const open = expanded.has(r.case_id);
                  const regBroken =
                    r.kind === "regression" &&
                    !r.passed &&
                    !r.model_unavailable &&
                    !r.skipped_budget;
                  const caseTraceName = r.trace_name ?? r.trials?.[0]?.trace_name ?? null;
                  return (
                    <Fragment key={r.case_id}>
                      <TableRow
                        className="cursor-pointer font-mono text-xs"
                        onClick={() => toggle(r.case_id)}
                      >
                        <TableCell>
                          <button
                            type="button"
                            aria-expanded={open}
                            aria-label={`Checks for ${r.case_id}`}
                            onClick={(e) => {
                              e.stopPropagation();
                              toggle(r.case_id);
                            }}
                            className="rounded p-0.5 text-muted-foreground hover:text-foreground"
                          >
                            <ChevronRight
                              className={cn("size-3.5 transition-transform", open && "rotate-90")}
                            />
                          </button>
                        </TableCell>
                        <TableCell>{r.case_id}</TableCell>
                        <TableCell>
                          <Tag tone={r.kind === "regression" ? "info" : "neutral"}>{r.kind}</Tag>
                        </TableCell>
                        <TableCell>
                          <Tag
                            tone={
                              r.skipped_budget || r.model_unavailable
                                ? "warning"
                                : r.passed
                                  ? "success"
                                  : "danger"
                            }
                          >
                            {r.skipped_budget
                              ? "not run (budget)"
                              : r.model_unavailable
                                ? "MODEL UNAVAILABLE"
                                : r.passed
                                  ? "PASS"
                                  : regBroken
                                    ? "REGRESSION BROKEN"
                                    : "FAIL"}
                          </Tag>
                        </TableCell>
                        {showTrials && (
                          <TableCell className="text-right tabular-nums">
                            {r.trials_passed}/{r.trials_total}
                          </TableCell>
                        )}
                        <TableCell className="text-right tabular-nums">
                          {r.score.toFixed(2)}
                        </TableCell>
                        <TableCell className="text-right tabular-nums">{r.steps}</TableCell>
                        <TableCell className="text-right tabular-nums">
                          {r.tool_calls ?? 0}
                        </TableCell>
                        <TableCell className="text-right tabular-nums">
                          {r.repeated_calls ?? 0}
                        </TableCell>
                        <TableCell>
                          {r.verify_status ? (
                            <Tag
                              tone={
                                r.verify_status === "passed"
                                  ? "success"
                                  : r.verify_status === "verify_failed" ||
                                      r.verify_status === "failed" ||
                                      r.verify_status === "timeout" ||
                                      r.verify_status === "error"
                                    ? "danger"
                                    : "neutral"
                              }
                            >
                              {r.verify_status}
                              {(r.verify_fixes ?? 0) > 0 ? ` (+${r.verify_fixes} fix)` : ""}
                            </Tag>
                          ) : (
                            <span className="text-muted-foreground">-</span>
                          )}
                        </TableCell>
                        <TableCell className="text-right tabular-nums">
                          {(r.todos_created ?? 0) > 0 ? (
                            <Tag
                              tone={
                                r.completed_but_verify_failed
                                  ? "danger"
                                  : (r.todos_open_at_end ?? 0) === 0
                                    ? "success"
                                    : "warning"
                              }
                            >
                              {r.todos_completed ?? 0}/{r.todos_created ?? 0}
                              {r.completed_but_verify_failed
                                ? " !verify"
                                : (r.todos_open_at_end ?? 0) > 0
                                  ? ` (${r.todos_open_at_end} open)`
                                  : ""}
                            </Tag>
                          ) : (
                            <span className="text-muted-foreground">-</span>
                          )}
                        </TableCell>
                        <TableCell className="text-right tabular-nums">
                          {(r.recall_calls ?? 0) > 0 ? (
                            <Tag tone={(r.recall_misses ?? 0) > 0 ? "danger" : "success"}>
                              {r.recall_calls}
                              {(r.recall_misses ?? 0) > 0 ? ` (${r.recall_misses} miss)` : ""}
                            </Tag>
                          ) : (
                            <span className="text-muted-foreground">-</span>
                          )}
                        </TableCell>
                        <TableCell className="text-right tabular-nums">
                          {(r.outputs_bytes ?? 0) > 0 ? (
                            formatBytesCompact(r.outputs_bytes ?? 0)
                          ) : (
                            <span className="text-muted-foreground">-</span>
                          )}
                        </TableCell>
                        <TableCell className="text-right tabular-nums">
                          {(() => {
                            const errs = r.issue_counts?.["error"] ?? 0;
                            const warns = r.issue_counts?.["warn"] ?? 0;
                            const infos = r.issue_counts?.["info"] ?? 0;
                            if (errs + warns + infos === 0) {
                              return <span className="text-muted-foreground">-</span>;
                            }
                            return (
                              <span className="inline-flex items-center justify-end gap-1">
                                {errs > 0 && <Tag tone="danger">{errs}E</Tag>}
                                {warns > 0 && <Tag tone="warning">{warns}W</Tag>}
                                {infos > 0 && <Tag tone="neutral">{infos}I</Tag>}
                              </span>
                            );
                          })()}
                        </TableCell>
                        <TableCell className="text-right tabular-nums">
                          {formatTokens(r.input_tokens + r.output_tokens)}
                        </TableCell>
                        <TableCell className="text-right tabular-nums">
                          {formatEvalDuration(r.duration_seconds)}
                        </TableCell>
                        <TableCell className="text-right tabular-nums">
                          {formatEvalCost(r.cost_usd)}
                        </TableCell>
                        <TableCell className="text-right">
                          {caseTraceName ? (
                            <a
                              href={traceHref(caseTraceName)}
                              onClick={(e) => e.stopPropagation()}
                              aria-label={`Trace for ${r.case_id}`}
                              className="inline-flex items-center gap-1 text-info underline-offset-2 hover:underline"
                            >
                              trace
                              <ExternalLink className="size-3" />
                            </a>
                          ) : (
                            <span className="text-muted-foreground">-</span>
                          )}
                        </TableCell>
                      </TableRow>
                      {open && (
                        <TableRow className="bg-background hover:bg-background">
                          <TableCell />
                          <TableCell colSpan={colSpanTotal} className="space-y-3 py-3">
                            {r.issue_ids && r.issue_ids.length > 0 && (
                              <div className="flex flex-wrap items-center gap-1.5 border-b border-border/60 pb-2 font-mono text-[11px]">
                                <span className="font-medium text-muted-foreground uppercase">
                                  Issues:
                                </span>
                                {r.issue_ids.map((cid) => (
                                  <Tag key={cid} tone="warning">
                                    {cid}
                                  </Tag>
                                ))}
                              </div>
                            )}
                            {r.trials && r.trials.length > 1 && (
                              <div className="border-b border-border/60 pb-2">
                                <p className="mb-1.5 font-mono text-[11px] font-medium text-muted-foreground uppercase">
                                  Trials ({r.trials_passed}/{r.trials_total} passed · pass@k:{" "}
                                  {r.pass_at_k ? "yes" : "no"} · pass^k:{" "}
                                  {r.pass_pow_k ? "yes" : "no"})
                                </p>
                                <ul className="space-y-1">
                                  {r.trials.map((t) => (
                                    <li
                                      key={t.trial}
                                      className="flex flex-wrap items-center gap-2 font-mono text-[11px]"
                                    >
                                      <span className="text-muted-foreground">#{t.trial}</span>
                                      <Tag
                                        tone={
                                          t.model_unavailable
                                            ? "warning"
                                            : t.passed
                                              ? "success"
                                              : "danger"
                                        }
                                      >
                                        {t.model_unavailable
                                          ? "MODEL UNAVAILABLE"
                                          : t.passed
                                            ? "PASS"
                                            : "FAIL"}
                                      </Tag>
                                      <span className="tabular-nums">
                                        score {t.score.toFixed(2)}
                                      </span>
                                      <span className="text-muted-foreground tabular-nums">
                                        {t.steps} steps · {t.tool_calls} tools ·{" "}
                                        {t.repeated_calls ?? 0} repeats ·{" "}
                                        {formatEvalDuration(t.duration_seconds)} ·{" "}
                                        {formatEvalCost(t.cost_usd)}
                                      </span>
                                      {t.trace_name && (
                                        <a
                                          href={traceHref(t.trace_name)}
                                          aria-label={`Trace for ${r.case_id} trial ${t.trial}`}
                                          className="inline-flex items-center gap-1 text-info underline-offset-2 hover:underline"
                                        >
                                          trace
                                          <ExternalLink className="size-3" />
                                        </a>
                                      )}
                                    </li>
                                  ))}
                                </ul>
                              </div>
                            )}
                            <ul className="space-y-1.5">
                              {r.checks.map((c, i) => (
                                <li key={i} className="flex items-start gap-2 text-xs">
                                  {c.passed ? (
                                    <Check
                                      className="mt-0.5 size-3.5 shrink-0 text-success"
                                      aria-label="Passed"
                                    />
                                  ) : (
                                    <X
                                      className="mt-0.5 size-3.5 shrink-0 text-destructive"
                                      aria-label="Failed"
                                    />
                                  )}
                                  <Tag tone={c.passed ? "neutral" : "danger"}>{c.kind}</Tag>
                                  <span className="min-w-0 font-mono text-[11.5px] text-muted-foreground">
                                    {c.detail}
                                  </span>
                                </li>
                              ))}
                            </ul>
                            {r.decisions && r.decisions.length > 0 && (
                              <div className="border-t border-border/60 pt-2">
                                <p className="mb-1.5 font-mono text-[11px] font-medium text-muted-foreground uppercase">
                                  Permission decisions ({r.decisions.length})
                                </p>
                                <ul className="space-y-1">
                                  {r.decisions.map((d, i) => (
                                    <li
                                      key={i}
                                      className="flex flex-wrap items-center gap-1.5 font-mono text-[11px]"
                                    >
                                      <span className="font-semibold text-foreground">
                                        {d.tool_name}
                                      </span>
                                      {d.risk_class && <Tag tone="neutral">{d.risk_class}</Tag>}
                                      <Tag tone={decisionTone(d.outcome)}>{d.outcome}</Tag>
                                      <span className="text-muted-foreground">{d.source}</span>
                                    </li>
                                  ))}
                                </ul>
                              </div>
                            )}
                          </TableCell>
                        </TableRow>
                      )}
                    </Fragment>
                  );
                })}
              </TableBody>
            </Table>
          </div>
        </section>
      </div>
    </div>
  );
}
