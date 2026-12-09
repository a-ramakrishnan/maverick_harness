import { Check, FolderGit2, Minus, Pin, SlidersHorizontal } from "lucide-react";
import type { ReactNode } from "react";

import { workspaceContext } from "@/api/client";
import { BarList } from "@/components/common/BarList";
import { Tag } from "@/components/common/Tag";
import { formatTokens } from "@/lib/harness/format";
import { cachedPct, type Usage } from "@/lib/harness/usage";

function Panel({ title, count, children }: { title: string; count?: number; children: ReactNode }) {
  return (
    <section className="border-b border-border/70 px-4 py-5">
      <h2 className="mb-3 flex items-center gap-2 text-xs font-semibold text-foreground">
        {title}
        {count !== undefined && (
          <span className="ml-auto rounded border border-border bg-card px-1.5 py-0.5 font-mono text-[10px] font-normal text-muted-foreground">
            {count.toString().padStart(2, "0")}
          </span>
        )}
      </h2>
      {children}
    </section>
  );
}

function Row({ label, value }: { label: string; value: ReactNode }) {
  return (
    <div className="flex items-baseline justify-between gap-3 text-xs">
      <dt className="text-muted-foreground">{label}</dt>
      <dd className="font-mono tabular-nums">{value}</dd>
    </div>
  );
}

export function Inspector({ pins, usage }: { pins: string[]; usage: Usage }) {
  const pct = cachedPct(usage.input_tokens, usage.cache_read_tokens);
  return (
    <aside
      aria-label="Inspector"
      className="hidden w-64 shrink-0 overflow-y-auto border-l border-border/80 bg-background lg:block xl:w-72"
    >
      <div className="flex items-center gap-2 border-b border-border px-4 py-3 text-xs font-medium text-muted-foreground">
        <SlidersHorizontal className="size-3.5" /> Session details
      </div>
      <Panel title="Pinned Rules" count={pins.length}>
        {pins.length === 0 ? (
          <p className="text-xs text-muted-foreground">
            No pinned rules. Add a <span className="font-mono text-pinned">!PIN -&gt;</span> line to
            a prompt to keep it through compaction.
          </p>
        ) : (
          <ul className="space-y-2.5">
            {pins.map((rule) => (
              <li
                key={rule}
                className="flex items-start gap-2 rounded-lg border border-pinned/20 bg-pinned/5 px-2.5 py-2"
              >
                <Pin className="mt-0.5 size-3 shrink-0 text-pinned" />
                <span className="min-w-0 break-words text-xs leading-relaxed text-foreground">
                  {rule}
                </span>
              </li>
            ))}
          </ul>
        )}
      </Panel>

      <Panel title="Loaded Context">
        {workspaceContext ? (
          <div className="space-y-3">
            <p className="flex items-center gap-2 border-b border-border/50 py-1.5 font-mono text-[11px] last:border-0">
              <FolderGit2 className="size-3.5 shrink-0 text-muted-foreground" />
              <span className="truncate">{workspaceContext.workspace}</span>
            </p>
            <ul className="space-y-1">
              {workspaceContext.instruction_files.map((f) => (
                <li
                  key={f.name}
                  className="flex items-center gap-2 border-b border-border/50 py-1.5 font-mono text-[11px] last:border-0"
                >
                  {f.detected ? (
                    <Check className="size-3.5 text-success" />
                  ) : (
                    <Minus className="size-3.5 text-muted-foreground" />
                  )}
                  {f.name}
                  <span className="ml-auto font-sans text-[10px] text-muted-foreground">
                    {f.detected ? "detected" : "not found"}
                  </span>
                </li>
              ))}
            </ul>
            <div>
              <p className="mb-1.5 font-mono text-[11px] text-muted-foreground">
                .maverick/skills/
              </p>
              <div className="flex flex-wrap gap-1">
                {workspaceContext.skills.map((skill) => (
                  <Tag key={skill} tone="info">
                    {skill}
                  </Tag>
                ))}
              </div>
            </div>
          </div>
        ) : (
          <p className="text-xs text-muted-foreground">The engine did not report a workspace.</p>
        )}
      </Panel>

      <Panel title="Session Usage">
        <dl className="space-y-2.5">
          <Row label="Input tokens" value={formatTokens(usage.input_tokens)} />
          <div>
            <Row
              label="Cached tokens"
              value={
                <>
                  {formatTokens(usage.cache_read_tokens)}{" "}
                  <span className="text-success">{pct}%</span>
                </>
              }
            />
            <div
              role="progressbar"
              aria-label="Cached tokens"
              aria-valuenow={pct}
              aria-valuemin={0}
              aria-valuemax={100}
              className="mt-1.5 h-1.5 overflow-hidden rounded-full bg-muted"
            >
              <div className="h-full rounded-full bg-success" style={{ width: `${pct}%` }} />
            </div>
          </div>
          <Row label="Output tokens" value={formatTokens(usage.output_tokens)} />
          <Row label="Total steps" value={usage.requests} />
        </dl>
        <h3 className="mt-4 mb-2 text-xs text-muted-foreground">Tool calls</h3>
        <BarList
          data={usage.tool_calls.map((t) => ({ label: t.tool_name, value: t.count }))}
          empty="No tool calls yet"
        />
      </Panel>
    </aside>
  );
}
