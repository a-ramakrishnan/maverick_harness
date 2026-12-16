import { useMutation } from "@tanstack/react-query";
import { createFileRoute } from "@tanstack/react-router";
import { Check, ChevronRight, Loader2, Play, X } from "lucide-react";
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
const KIND_OPTIONS: { value: EvalKindFilter; label: string }[] = [
  { value: "all", label: "All kinds" },
  { value: "regression", label: "Regression" },
  { value: "capability", label: "Capability" },
];

function decisionTone(outcome: string): "success" | "warning" | "danger" | "info" | "neutral" {
  if (outcome === "allowed_auto" || outcome === "approved_once" || outcome === "approved_session") {
    return "success";
  }
  if (outcome === "denied_rule" || outcome === "rejected") return "danger";
  if (outcome === "denied_unattended") return "warning";
  return "neutral";
}

export function EvalsView() {
  const harness = useHarnessState();
  const seed = api.initialEvalReport;
  const [suite, setSuite] = useState<string>(seed?.suite ?? api.EVAL_SUITES[0]);
  const [modelOverride, setModel] = useState<string | null>(seed?.model_spec ?? null);
  const model = modelOverride ?? harness.defaultModel;
  const [concurrency, setConcurrency] = useState("4");
  const [kindFilter, setKindFilter] = useState<EvalKindFilter>("all");
  const [results, setResults] = useState<EvalCaseResult[]>(seed?.results ?? []);
  const [reportOf, setReportOf] = useState(seed ? `${seed.suite} · ${seed.model_spec}` : "");
  const [expanded, setExpanded] = useState<Set<string>>(new Set());

  const run = useMutation({
    mutationFn: (req: api.EvalRunRequest) =>
      api.runEvals(req, (result) => setResults((prev) => [...prev, result])),
    onMutate: (req) => {
      setResults([]);
      setExpanded(new Set());
      setReportOf(`${req.suite} · ${req.model_spec}`);
    },
    onSuccess: (report) => setResults(report.results),
  });

  const visibleResults =
    kindFilter === "all" ? results : results.filter((r) => r.kind === kindFilter);
  const kpis = evalKpis(visibleResults);
  const regCases = results.filter((r) => r.kind === "regression");
  const regFailed = regCases.filter((r) => !r.passed);
  const capCases = results.filter((r) => r.kind === "capability");
  const splitHint =
    regCases.length > 0 || capCases.length > 0
      ? [
          regCases.length > 0
            ? `Reg ${regCases.length - regFailed.length}/${regCases.length}`
            : null,
          capCases.length > 0
            ? `Cap ${capCases.filter((r) => r.passed).length}/${capCases.length}`
            : null,
        ]
          .filter(Boolean)
          .join(" · ")
      : `${visibleResults.filter((r) => r.passed).length} of ${visibleResults.length} cases`;
  const toggle = (id: string) =>
    setExpanded((prev) => {
      const next = new Set(prev);
      if (!next.delete(id)) next.add(id);
      return next;
    });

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
        <div className="grid grid-cols-2 gap-3 xl:grid-cols-4">
          <StatCard label="Pass Rate" hint={splitHint}>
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
          <StatCard label="Total Steps" hint="Model requests across all cases">
            {kpis.totalSteps}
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
                  <TableHead className="text-right">Score</TableHead>
                  <TableHead className="text-right">Steps</TableHead>
                  <TableHead className="text-right">Tokens</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {visibleResults.length === 0 && (
                  <TableRow>
                    <TableCell
                      colSpan={7}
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
                  const regBroken = r.kind === "regression" && !r.passed;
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
                          <Tag tone={r.passed ? "success" : "danger"}>
                            {r.passed ? "PASS" : regBroken ? "REGRESSION BROKEN" : "FAIL"}
                          </Tag>
                        </TableCell>
                        <TableCell className="text-right tabular-nums">
                          {r.score.toFixed(2)}
                        </TableCell>
                        <TableCell className="text-right tabular-nums">{r.steps}</TableCell>
                        <TableCell className="text-right tabular-nums">
                          {formatTokens(r.input_tokens + r.output_tokens)}
                        </TableCell>
                      </TableRow>
                      {open && (
                        <TableRow className="bg-background hover:bg-background">
                          <TableCell />
                          <TableCell colSpan={6} className="space-y-3 py-3">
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
