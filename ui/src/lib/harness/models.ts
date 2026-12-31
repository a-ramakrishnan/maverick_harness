import type { AgentName } from "@/api/client";

export const AGENTS: { name: AgentName; description: string }[] = [
  { name: "build", description: "Full read/write/bash + delegation" },
  { name: "plan", description: "Read-only architect" },
  { name: "explore", description: "Fast read-only researcher" },
  { name: "reviewer", description: "Read-only code reviewer" },
];

const KNOWN_PROVIDERS = new Set([
  "openai",
  "anthropic",
  "openrouter",
  "ollama",
  "lmstudio",
  "google",
  "gemini",
  "litellm",
]);

/**
 * Strip only the leading provider prefix (and OpenRouter org prefix), keeping
 * full model names and tags intact (e.g. "ollama:qwen3.5:9b" -> "qwen3.5:9b").
 */
export function shortModel(spec: string): string {
  const trimmed = spec.trim();
  if (!trimmed) return spec;
  const colonIdx = trimmed.indexOf(":");
  if (colonIdx > 0) {
    const provider = trimmed.slice(0, colonIdx).toLowerCase();
    const rest = trimmed.slice(colonIdx + 1);
    if (
      rest &&
      (KNOWN_PROVIDERS.has(provider) || (/^[a-z][a-z0-9_-]*$/.test(provider) && rest.includes("/")))
    ) {
      if (provider === "openrouter" && rest.includes("/")) {
        return rest.slice(rest.lastIndexOf("/") + 1) || rest;
      }
      return rest;
    }
  }
  return trimmed;
}
