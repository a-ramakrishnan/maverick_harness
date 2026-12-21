import { Select, SelectContent, SelectItem, SelectTrigger } from "@/components/ui/select";
import { cn } from "@/lib/utils";
import { useHarnessState } from "@/store/harness-store";

export interface MonoOption {
  value: string;
  label?: string;
  description?: string;
  title?: string;
  disabled?: boolean;
}

/** Compact monospace dropdown used for agents, models, permission modes, suites and traces. */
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
  const selected = options.find((o) => o.value === value);
  const display = selected?.label ?? value;
  return (
    <Select value={value} onValueChange={onChange}>
      <SelectTrigger
        aria-label={label}
        className={cn("h-9 gap-2 bg-card font-mono text-[11px] [&>span]:truncate", className)}
      >
        <span className={display ? "" : "text-muted-foreground"}>{display || placeholder}</span>
      </SelectTrigger>
      <SelectContent>
        {options.map((o) => (
          <SelectItem
            key={o.value}
            value={o.value}
            disabled={o.disabled}
            title={o.title ?? o.description}
            className="font-mono text-xs"
          >
            <span>{o.label ?? o.value}</span>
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
  const { models, unavailableProviders } = useHarnessState();
  const list = props.value && !models.includes(props.value) ? [props.value, ...models] : models;
  const options: MonoOption[] = list.map((value) => ({ value }));
  for (const [provider, reason] of Object.entries(unavailableProviders ?? {})) {
    options.push({
      value: `__unavailable__${provider}`,
      label: `${provider} (unavailable)`,
      description: reason,
      title: `${provider}: ${reason}`,
      disabled: true,
    });
  }
  return <MonoSelect label={props.label ?? "Model"} options={options} {...props} />;
}
