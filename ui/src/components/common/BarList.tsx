/** Horizontal bar chart for small "name: count" breakdowns. */
export function BarList({
  data,
  empty = "No data yet",
}: {
  data: { label: string; value: number }[];
  empty?: string;
}) {
  const max = Math.max(1, ...data.map((d) => d.value));
  if (data.length === 0) return <p className="text-xs text-muted-foreground">{empty}</p>;
  return (
    <ul className="space-y-1.5">
      {data.map((d) => (
        <li
          key={d.label}
          className="grid grid-cols-[minmax(0,7.5rem)_minmax(0,1fr)_2rem] items-center gap-2"
        >
          <span className="truncate font-mono text-[11px] text-muted-foreground">{d.label}</span>
          <span className="h-2 overflow-hidden rounded-full bg-muted">
            <span
              className="block h-full rounded-full bg-primary/70"
              style={{ width: `${(d.value / max) * 100}%` }}
            />
          </span>
          <span className="text-right font-mono text-[11px] tabular-nums">{d.value}</span>
        </li>
      ))}
    </ul>
  );
}
