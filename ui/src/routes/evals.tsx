import { useMutation } from "@tanstack/react-query";
import { createFileRoute } from "@tanstack/react-router";
import { Check, ChevronRight, Loader2, Play, X } from "lucide-react";
import { Fragment, useState } from "react";

import * as api from "@/api/client";
import type { EvalCaseResult } from "@/api/client";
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

function EvalsView() {
  const harness = useHarnessState();
  const seed = api.initialEvalReport;
  const [suite, setSuite] = useState<string>(seed?.suite ?? api.EVAL_SUITES[0]);
  const [modelOverride, setModel] = useState<string | null>(seed?.model_spec ?? null);
  const model = modelOverride ?? harness.defaultModel;
  const [concurrency, setConcurrency] = useState("4");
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

  const kpis = evalKpis(results);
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
          onClick={() => run.mutate({ suite, model_spec: model, concurrency: Number(concurrency) })}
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
          <StatCard
            label="Pass Rate"
            hint={`${results.filter((r) => r.passed).length} of ${results.length} cases`}
          >
            <span
              className={
                kpis.passRate === 100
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
          <div className="mb-2 flex items-baseline gap-3">
            <h2
              id="scorecard-heading"
              className="text-xs font-medium tracking-wide text-muted-foreground uppercase"
            >
              Scorecard
            </h2>
            <span className="truncate font-mono text-[11px] text-muted-foreground">{reportOf}</span>
            {run.isPending && (
              <span className="ml-auto flex items-center gap-1.5 font-mono text-[11px] text-info">
                <Loader2 className="size-3 animate-spin" /> {results.length} cases finished
              </span>
            )}
          </div>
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
                  <TableHead>Result</TableHead>
                  <TableHead className="text-right">Score</TableHead>
                  <TableHead className="text-right">Steps</TableHead>
                  <TableHead className="text-right">Tokens</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {results.length === 0 && (
                  <TableRow>
                    <TableCell
                      colSpan={6}
                      className="py-8 text-center text-xs text-muted-foreground"
                    >
                      {run.isPending
                        ? "Waiting for the first case to finish…"
                        : "No results yet. Press Run Eval Suite."}
                    </TableCell>
                  </TableRow>
                )}
                {results.map((r) => {
                  const open = expanded.has(r.case_id);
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
                          <Tag tone={r.passed ? "success" : "danger"}>
                            {r.passed ? "PASS" : "FAIL"}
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
                          <TableCell colSpan={5} className="py-3">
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
