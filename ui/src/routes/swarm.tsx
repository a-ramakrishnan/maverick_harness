import { useMutation } from "@tanstack/react-query";
import { createFileRoute } from "@tanstack/react-router";
import { Loader2, Play, Plus, Trash2 } from "lucide-react";
import { useState } from "react";

import * as api from "@/api/client";
import type { AgentName, Sandbox, SwarmResult, SwarmTask } from "@/api/client";
import { Markdown } from "@/components/common/Markdown";
import { ModelSelect, MonoSelect } from "@/components/common/MonoSelect";
import { PageHeader } from "@/components/common/PageHeader";
import { AgentTag, Tag } from "@/components/common/Tag";
import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { Slider } from "@/components/ui/slider";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import { formatDuration, formatTokens } from "@/lib/harness/format";
import { AGENTS, MODELS } from "@/lib/harness/models";
import { cachedPct } from "@/lib/harness/usage";
import { useHarnessState } from "@/store/harness-store";

const TITLE = "Swarm · Mel Harness";
const DESCRIPTION = "Run several Mel agents in parallel and compare their results.";

export const Route = createFileRoute("/swarm")({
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
  component: SwarmView,
});

const AGENT_OPTIONS = AGENTS.map((a) => ({ value: a.name }));
const SANDBOX_OPTIONS = [{ value: "local" }, { value: "docker" }];
const INHERIT = "swarm default";
const TASK_MODEL_OPTIONS = [{ value: INHERIT }, ...MODELS.map((value) => ({ value }))];

const inputClass =
  "h-9 w-full min-w-0 rounded-lg border border-border bg-card px-3 text-xs shadow-xs outline-hidden transition-all placeholder:text-muted-foreground focus:border-primary/50 focus:ring-2 focus:ring-ring";

function SwarmView() {
  const harness = useHarnessState();
  const [tasks, setTasks] = useState<SwarmTask[]>(api.initialSwarmTasks);
  const [concurrency, setConcurrency] = useState(3);
  const [sandbox, setSandbox] = useState<Sandbox>(harness.sandbox);
  const [modelOverride, setModel] = useState<string | null>(null);
  const model = modelOverride ?? harness.defaultModel;
  const [results, setResults] = useState<SwarmResult[]>(api.initialSwarmReport?.results ?? []);
  const [runTasks, setRunTasks] = useState<SwarmTask[] | null>(null);
  const [preview, setPreview] = useState<SwarmResult | null>(null);

  const run = useMutation({
    mutationFn: (req: api.SwarmRunRequest) =>
      api.runSwarm(req, (result) => setResults((prev) => [...prev, result])),
    onMutate: (req) => {
      setResults([]);
      setRunTasks(req.tasks);
    },
    onSuccess: (report) => setResults(report.results),
  });

  const ids = tasks.map((t) => t.id.trim());
  const problem =
    tasks.length === 0
      ? "Add at least one task."
      : tasks.some((t) => !t.id.trim() || !t.prompt.trim())
        ? "Every task needs an id and a prompt."
        : new Set(ids).size !== ids.length
          ? "Task ids must be unique."
          : null;

  const update = (index: number, change: (task: SwarmTask) => SwarmTask) =>
    setTasks((prev) => prev.map((t, i) => (i === index ? change(t) : t)));

  const addTask = () =>
    setTasks((prev) => {
      let n = prev.length + 1;
      while (prev.some((t) => t.id === `task-${n}`)) n += 1;
      return [...prev, { id: `task-${n}`, agent_name: "build", prompt: "" }];
    });

  const rows = runTasks
    ? runTasks.map((task) => ({ task, result: results.find((r) => r.task_id === task.id) }))
    : results.map((result) => ({ task: null, result }));

  const ok = results.filter((r) => r.status === "ok").length;
  const steps = results.reduce((sum, r) => sum + r.steps, 0);
  const input = results.reduce((sum, r) => sum + r.input_tokens, 0);
  const cached = results.reduce((sum, r) => sum + r.cache_read_tokens, 0);
  const output = results.reduce((sum, r) => sum + r.output_tokens, 0);
  const total = runTasks?.length ?? results.length;

  return (
    <div className="min-h-0 flex-1 overflow-y-auto">
      <PageHeader title="Swarm" subtitle="Parallel multi-agent runner">
        <label className="flex items-center gap-2.5 text-xs text-muted-foreground">
          Concurrency
          <Slider
            aria-label="Concurrency"
            min={1}
            max={8}
            step={1}
            value={[concurrency]}
            onValueChange={(v) => setConcurrency(v[0] ?? 1)}
            className="w-28"
          />
          <span className="w-3 font-mono text-foreground tabular-nums">{concurrency}</span>
        </label>
        <MonoSelect
          label="Sandbox"
          value={sandbox}
          options={SANDBOX_OPTIONS}
          onChange={(v) => setSandbox(v as Sandbox)}
          className="w-24"
        />
        <ModelSelect value={model} onChange={setModel} className="w-56" />
        <Button variant="outline" size="sm" className="h-8 gap-1.5 text-xs" onClick={addTask}>
          <Plus className="size-3.5" /> Add Task
        </Button>
        <Button
          size="sm"
          className="h-8 gap-1.5 text-xs"
          disabled={run.isPending || problem !== null}
          onClick={() =>
            run.mutate({
              tasks: tasks.map((t) => ({ ...t, id: t.id.trim() })),
              concurrency,
              sandbox,
              model_spec: model,
            })
          }
        >
          {run.isPending ? (
            <Loader2 className="size-3.5 animate-spin" />
          ) : (
            <Play className="size-3.5" />
          )}
          Run Swarm
        </Button>
      </PageHeader>

      <div className="mx-auto max-w-[1600px] space-y-6 p-5 sm:p-7">
        <section aria-labelledby="queue-heading">
          <div className="mb-2 flex items-baseline gap-3">
            <h2
              id="queue-heading"
              className="text-xs font-medium tracking-wide text-muted-foreground uppercase"
            >
              Task Queue
            </h2>
            <span className="font-mono text-[11px] text-muted-foreground">
              {tasks.length} tasks
            </span>
            {problem && <span className="text-xs text-warning">{problem}</span>}
          </div>
          <ul className="space-y-2">
            {tasks.map((task, i) => (
              <li
                key={i}
                className="grid grid-cols-1 gap-3 rounded-lg border border-border/80 bg-card p-3 shadow-xs md:grid-cols-[9rem_7rem_minmax(0,1fr)_13rem_auto]"
              >
                <input
                  aria-label={`Task ${i + 1} id`}
                  value={task.id}
                  onChange={(e) => update(i, (t) => ({ ...t, id: e.target.value }))}
                  placeholder="task-id"
                  className={`${inputClass} font-mono`}
                />
                <MonoSelect
                  label={`Task ${i + 1} agent`}
                  value={task.agent_name}
                  options={AGENT_OPTIONS}
                  onChange={(v) => update(i, (t) => ({ ...t, agent_name: v as AgentName }))}
                />
                <input
                  aria-label={`Task ${i + 1} prompt`}
                  value={task.prompt}
                  onChange={(e) => update(i, (t) => ({ ...t, prompt: e.target.value }))}
                  placeholder="What should this agent do?"
                  className={inputClass}
                />
                <MonoSelect
                  label={`Task ${i + 1} model`}
                  value={task.model_spec ?? INHERIT}
                  options={TASK_MODEL_OPTIONS}
                  onChange={(v) =>
                    update(i, ({ model_spec: _old, ...rest }) =>
                      v === INHERIT ? rest : { ...rest, model_spec: v },
                    )
                  }
                />
                <button
                  type="button"
                  aria-label={`Remove task ${i + 1}`}
                  onClick={() => setTasks((prev) => prev.filter((_, j) => j !== i))}
                  className="justify-self-end rounded p-2 text-muted-foreground transition-colors hover:bg-destructive/10 hover:text-destructive"
                >
                  <Trash2 className="size-3.5" />
                </button>
              </li>
            ))}
          </ul>
        </section>

        <section aria-labelledby="report-heading">
          <h2
            id="report-heading"
            className="mb-2 text-xs font-medium tracking-wide text-muted-foreground uppercase"
          >
            Swarm Report
          </h2>
          {run.isError && (
            <p
              role="alert"
              className="mb-2 rounded-md border border-destructive/40 bg-destructive/10 px-3 py-2 text-xs text-destructive"
            >
              The swarm run failed: {run.error.message}
            </p>
          )}
          <div className="overflow-hidden rounded-lg border border-border/80 bg-card shadow-panel">
            <Table>
              <TableHeader>
                <TableRow className="hover:bg-transparent">
                  <TableHead>Task ID</TableHead>
                  <TableHead>Agent</TableHead>
                  <TableHead>Status</TableHead>
                  <TableHead className="text-right">Steps</TableHead>
                  <TableHead className="text-right">Tokens (in / cached / out)</TableHead>
                  <TableHead className="text-right">Duration</TableHead>
                  <TableHead>Output Preview</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {rows.length === 0 && (
                  <TableRow>
                    <TableCell
                      colSpan={7}
                      className="py-8 text-center text-xs text-muted-foreground"
                    >
                      No runs yet. Press Run Swarm to start the queue.
                    </TableCell>
                  </TableRow>
                )}
                {rows.map(({ task, result }) => (
                  <TableRow key={result?.task_id ?? task?.id} className="font-mono text-xs">
                    <TableCell>{result?.task_id ?? task?.id}</TableCell>
                    <TableCell>
                      <AgentTag agent={result?.agent_name ?? task?.agent_name ?? "build"} />
                    </TableCell>
                    <TableCell>
                      {result ? (
                        <Tag tone={result.status === "ok" ? "success" : "danger"}>
                          {result.status}
                        </Tag>
                      ) : (
                        <Tag tone="info">
                          <Loader2 className="size-3 animate-spin" /> running
                        </Tag>
                      )}
                    </TableCell>
                    <TableCell className="text-right tabular-nums">
                      {result?.steps ?? "—"}
                    </TableCell>
                    <TableCell className="text-right tabular-nums">
                      {result
                        ? `${formatTokens(result.input_tokens)} / ${formatTokens(result.cache_read_tokens)} / ${formatTokens(result.output_tokens)}`
                        : "—"}
                    </TableCell>
                    <TableCell className="text-right tabular-nums">
                      {result ? formatDuration(result.duration_ms) : "—"}
                    </TableCell>
                    <TableCell className="max-w-64">
                      {result ? (
                        <button
                          type="button"
                          onClick={() => setPreview(result)}
                          aria-label={`Open output of ${result.task_id}`}
                          className="block w-full truncate text-left text-muted-foreground underline decoration-border underline-offset-4 transition-colors hover:text-foreground"
                        >
                          {result.output
                            .replace(/[#*`\n]+/g, " ")
                            .trim()
                            .slice(0, 80)}
                        </button>
                      ) : (
                        "—"
                      )}
                    </TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          </div>
          {total > 0 && (
            <p
              aria-label="Swarm summary"
              className="mt-3 rounded-lg border border-border/80 bg-card px-4 py-3 font-mono text-xs text-muted-foreground shadow-xs"
            >
              <span className={ok === total ? "text-success" : "text-warning"}>
                {ok}/{total} succeeded
              </span>{" "}
              · <span className="text-foreground">{steps}</span> total steps ·{" "}
              <span className="text-foreground">{formatTokens(input + output)}</span> total tokens (
              <span className="text-success">{cachedPct(input, cached)}% cached</span>)
            </p>
          )}
        </section>
      </div>

      <Dialog open={preview !== null} onOpenChange={(open) => !open && setPreview(null)}>
        <DialogContent className="max-w-2xl">
          <DialogHeader>
            <DialogTitle className="flex items-center gap-2 font-mono text-sm">
              {preview?.task_id}
              {preview && <AgentTag agent={preview.agent_name} />}
            </DialogTitle>
            <DialogDescription>Full output returned by this task's agent.</DialogDescription>
          </DialogHeader>
          <div className="max-h-[60vh] overflow-y-auto rounded-md border border-border bg-background p-4">
            {preview && <Markdown>{preview.output}</Markdown>}
          </div>
        </DialogContent>
      </Dialog>
    </div>
  );
}
