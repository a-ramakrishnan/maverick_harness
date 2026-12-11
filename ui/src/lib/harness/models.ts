import type { AgentName } from "@/api/client";

export const AGENTS: { name: AgentName; description: string }[] = [
  { name: "build", description: "Full read/write/bash + delegation" },
  { name: "plan", description: "Read-only architect" },
  { name: "explore", description: "Fast read-only researcher" },
  { name: "reviewer", description: "Read-only code reviewer" },
];

/** "provider:org/model" -> "model" */
export function shortModel(spec: string): string {
  return spec.split(/[:/]/).at(-1) ?? spec;
}
