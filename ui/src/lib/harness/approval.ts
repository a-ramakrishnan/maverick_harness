/** Tools that change the workspace and so need the user's approval. */
export const MUTATING_TOOLS = ["run_bash", "write_file", "edit_file"] as const;

export function isMutatingTool(toolName: string): boolean {
  return (MUTATING_TOOLS as readonly string[]).includes(toolName);
}

export function needsApproval(
  toolName: string,
  opts: { autoApprove: boolean; sessionAllowed: Iterable<string> },
): boolean {
  if (!isMutatingTool(toolName)) return false;
  if (opts.autoApprove) return false;
  for (const allowed of opts.sessionAllowed) if (allowed === toolName) return false;
  return true;
}
