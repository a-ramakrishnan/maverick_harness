import type { AgentName } from "@/api/client";

export const MODELS = [
  "openai:gpt-6.2-sol",
  "openai:gpt-6.2-astra",
  "openai:gpt-6.1-terra",
  "openrouter:anthropic/claude-sonnet-4.5",
  "openrouter:anthropic/claude-opus-4.5",
  "ollama:qwen3-coder",
  "lmstudio:local-model",
] as const;

export const DEFAULT_MODEL: string = MODELS[0];

export const AGENTS: { name: AgentName; description: string }[] = [
  { name: "build", description: "Full read/write/bash + delegation" },
  { name: "plan", description: "Read-only architect" },
  { name: "explore", description: "Fast read-only researcher" },
  { name: "reviewer", description: "Read-only code reviewer" },
];

/** "openrouter:anthropic/claude-sonnet-4.5" -> "claude-sonnet-4.5" */
export function shortModel(spec: string): string {
  return spec.split(/[:/]/).at(-1) ?? spec;
}
