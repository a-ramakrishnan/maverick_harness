import type { ReactNode } from "react";

/** Sticky top bar shared by the Swarm, Evals and Traces views. */
export function PageHeader({
  title,
  subtitle,
  children,
}: {
  title: string;
  subtitle: string;
  children?: ReactNode;
}) {
  return (
    <header className="sticky top-0 z-10 flex flex-wrap items-center gap-x-3 gap-y-4 border-b border-border/80 bg-card px-5 py-5 sm:px-7">
      <div className="mr-auto min-w-0 basis-full">
        <p className="mb-2 text-[11px] font-medium text-muted-foreground">
          Workspace <span className="text-muted-foreground">/ {title}</span>
        </p>
        <h1 className="text-xl font-semibold sm:text-2xl">{title}</h1>
        <p className="mt-1 text-xs text-muted-foreground">{subtitle}</p>
      </div>
      <div className="flex flex-wrap items-center gap-2">{children}</div>
    </header>
  );
}

export function StatCard({
  label,
  children,
  hint,
}: {
  label: string;
  children: ReactNode;
  hint?: string;
}) {
  return (
    <div className="rounded-lg border border-border/80 bg-card px-5 py-4 shadow-panel">
      <p className="text-xs font-medium text-muted-foreground">{label}</p>
      <div className="mt-3 text-3xl font-semibold tabular-nums">{children}</div>
      {hint ? <p className="mt-2 truncate text-[11px] text-muted-foreground">{hint}</p> : null}
    </div>
  );
}
