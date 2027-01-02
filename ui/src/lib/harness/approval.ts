import type { PermissionMode, SessionInfo } from "@/api/client";

/** Tools that change the workspace and so need the user's approval. */
export const MUTATING_TOOLS = ["run_bash", "write_file", "edit_file"] as const;
export const EDIT_TOOLS = ["write_file", "edit_file"] as const;

export const PERMISSION_MODE_META: Record<
  PermissionMode,
  { label: string; shortLabel: string; description: string }
> = {
  supervised: {
    label: "Ask first",
    shortLabel: "ask first",
    description: "Ask before edits and commands",
  },
  auto_edits: {
    label: "Auto edits",
    shortLabel: "auto edits",
    description: "Auto-approve file edits; ask before commands",
  },
  full_access: {
    label: "Full access",
    shortLabel: "full access",
    description: "Auto-approve edits and commands (hard denies remain active)",
  },
};

export function resolvePermissionMode(
  session: Pick<SessionInfo, "permission_mode" | "auto_approve">,
): PermissionMode {
  if (session.permission_mode) return session.permission_mode;
  return session.auto_approve ? "full_access" : "supervised";
}

export function isMutatingTool(toolName: string): boolean {
  return (MUTATING_TOOLS as readonly string[]).includes(toolName);
}

export function isEditTool(toolName: string): boolean {
  return (EDIT_TOOLS as readonly string[]).includes(toolName);
}

export function needsApproval(
  toolName: string,
  opts: {
    autoApprove: boolean;
    permissionMode?: PermissionMode;
    sessionAllowed: Iterable<string>;
  },
): boolean {
  if (!isMutatingTool(toolName)) return false;
  const mode: PermissionMode =
    opts.permissionMode ?? (opts.autoApprove ? "full_access" : "supervised");
  if (mode === "full_access") return false;
  if (mode === "auto_edits" && isEditTool(toolName)) return false;
  for (const allowed of opts.sessionAllowed) if (allowed === toolName) return false;
  return true;
}
