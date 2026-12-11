import { Select, SelectContent, SelectItem, SelectTrigger } from "@/components/ui/select";
import { cn } from "@/lib/utils";
import { useHarnessState } from "@/store/harness-store";

export interface MonoOption {
  value: string;
  description?: string;
}

/** Compact monospace dropdown used for agents, models, suites and traces. */
export function MonoSelect({
  label,
  value,
  options,
  onChange,
  className,
  placeholder = "Select…",
}: {
  label: string;
  value: string;
  options: readonly MonoOption[];
  onChange: (value: string) => void;
  className?: string;
  placeholder?: string;
}) {
  return (
    <Select value={value} onValueChange={onChange}>
      <SelectTrigger
        aria-label={label}
        className={cn("h-9 gap-2 bg-card font-mono text-[11px] [&>span]:truncate", className)}
      >
        <span className={value ? "" : "text-muted-foreground"}>{value || placeholder}</span>
      </SelectTrigger>
      <SelectContent>
        {options.map((o) => (
          <SelectItem key={o.value} value={o.value} className="font-mono text-xs">
            <span>{o.value}</span>
            {o.description ? (
              <span className="ml-2 font-sans text-muted-foreground">{o.description}</span>
            ) : null}
          </SelectItem>
        ))}
      </SelectContent>
    </Select>
  );
}

export function ModelSelect(props: {
  value: string;
  onChange: (value: string) => void;
  className?: string;
  label?: string;
}) {
  const { models } = useHarnessState();
  const list = props.value && !models.includes(props.value) ? [props.value, ...models] : models;
  const options = list.map((value) => ({ value }));
  return <MonoSelect label={props.label ?? "Model"} options={options} {...props} />;
}
