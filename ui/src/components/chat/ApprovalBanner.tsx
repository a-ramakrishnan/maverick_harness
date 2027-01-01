import { ChevronDown, ChevronRight, FileDiff, ShieldAlert, X } from "lucide-react";
import { useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";

import type {
  ApprovalDecision,
  FileEditPreview,
  FileEditPreviewDiffLine,
  HarnessEvent,
  PermissionMode,
} from "@/api/client";
import { Tag } from "@/components/common/Tag";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";

export const APPROVAL_GUARD_MS = 500;
export const CARD_DIFF_MAX_LINES = 200;

type ApprovalRequiredEvent = Extract<HarnessEvent, { event_type: "ApprovalRequired" }>;

function formatFileSize(bytes: number): string {
  const safe = Math.max(0, bytes);
  if (safe < 1024) return `${safe} B`;
  if (safe < 1024 * 1024) return `${(safe / 1024).toFixed(1)} KB`;
  return `${(safe / (1024 * 1024)).toFixed(1)} MB`;
}

const BUILTIN_TOOL_NAMES = new Set([
  "read_file",
  "glob_files",
  "grep_search",
  "load_skill",
  "recall_output",
  "write_file",
  "edit_file",
  "run_bash",
  "delegate_task",
  "web_fetch",
  "web_search",
  "lsp",
]);

function displayFileLabel(rawPath: string): string {
  const cleaned = rawPath.replace(/\\/g, "/").replace(/\/+$/, "");
  if (!cleaned) return "a file";
  const idx = cleaned.lastIndexOf("/");
  return idx >= 0 ? cleaned.slice(idx + 1) || cleaned : cleaned;
}

function getFileTargetPath(
  args: Record<string, unknown>,
  preview?: FileEditPreview | null,
): string {
  if (preview?.path && preview.path.trim()) return preview.path.trim();
  const raw = args["path"];
  return typeof raw === "string" && raw.trim() ? raw.trim() : "";
}

function formatPlainTitle(
  toolName: string,
  args: Record<string, unknown>,
  preview?: FileEditPreview | null,
): { prefix: string; subject?: string } {
  const targetPath = getFileTargetPath(args, preview);
  const shortFile = displayFileLabel(targetPath);
  switch (toolName) {
    case "run_bash":
      return { prefix: "Mel wants to run a command" };
    case "edit_file":
      return { prefix: "Mel wants to edit", subject: shortFile };
    case "write_file":
      return {
        prefix: preview?.is_new ? "Mel wants to create" : "Mel wants to write",
        subject: shortFile,
      };
    case "web_fetch":
      return { prefix: "Mel wants to open a web page" };
    case "web_search":
      return { prefix: "Mel wants to search the web" };
    case "delegate_task":
      return { prefix: "Mel wants to run a helper" };
    case "read_file":
      return { prefix: "Mel wants to read", subject: shortFile };
    case "glob_files":
    case "grep_search":
      return { prefix: "Mel wants to search files" };
    case "lsp":
      return { prefix: "Mel wants to inspect code" };
    default:
      return { prefix: "Mel wants to use", subject: toolName };
  }
}

function summarizeApprovalOneLine(approval: ApprovalRequiredEvent): string {
  const title = formatPlainTitle(approval.tool_name, approval.args, approval.preview);
  const base = title.subject ? `${title.prefix} ${title.subject}` : title.prefix;
  if (approval.tool_name === "run_bash" && typeof approval.args["command"] === "string") {
    const cmd = approval.args["command"].replace(/\s+/g, " ").trim();
    return cmd ? `${base} — ${cmd}` : base;
  }
  if (approval.tool_name === "web_fetch" && typeof approval.args["url"] === "string") {
    return `${base} — ${approval.args["url"]}`;
  }
  if (approval.tool_name === "web_search" && typeof approval.args["query"] === "string") {
    return `${base} — ${approval.args["query"]}`;
  }
  return base;
}

function isApprovalRisky(approval: ApprovalRequiredEvent): boolean {
  const provenanceFiles = approval.provenance ?? [];
  const isProvenance = approval.policy_source === "provenance" || provenanceFiles.length > 0;
  const isOnceOnly = Boolean(approval.once_only || approval.hard_floor || isProvenance);
  const isDeleteCommand =
    approval.tool_name === "run_bash" && Boolean(approval.command_deletes_files);
  return isOnceOnly || isDeleteCommand;
}

function formatInputValue(value: unknown): string {
  if (value === null) return "null";
  if (value === undefined) return "";
  if (typeof value === "string") return value;
  if (typeof value === "number" || typeof value === "boolean") return String(value);
  if (Array.isArray(value)) {
    const simple = value.every(
      (item) =>
        item === null ||
        typeof item === "string" ||
        typeof item === "number" ||
        typeof item === "boolean",
    );
    if (simple) return value.map((item) => String(item)).join(", ");
  }
  try {
    return JSON.stringify(value);
  } catch {
    return String(value);
  }
}

function isBoilerplateReason(reason: string): boolean {
  const trimmed = reason.trim();
  if (!trimmed) return true;
  if (/^Risk class '[^']+':/i.test(trimmed)) return true;
  if (/^Tool '[^']+' requires user approval\.?$/i.test(trimmed)) return true;
  return false;
}

function buildReasonSummary(opts: {
  policySource?: string | undefined;
  reason: string;
  isOnceOnly: boolean;
  isProvenance: boolean;
  isDeleteCommand: boolean;
}): { primary?: string; detail?: string } {
  const { policySource, reason, isOnceOnly, isProvenance, isDeleteCommand } = opts;
  const cleanDetail = !isBoilerplateReason(reason) ? reason.trim() : undefined;

  if (policySource === "plan_mode") {
    return { primary: "Mel asks every time while planning." };
  }
  if (policySource === "hard_floor" || policySource === "hard_deny") {
    return {
      primary: "Mel asks every time for this.",
      ...(cleanDetail ? { detail: cleanDetail } : {}),
    };
  }
  if (policySource?.startsWith("evaluator:")) {
    return {
      primary: isOnceOnly ? "Mel asks every time (policy rule)." : "Policy rule requires approval.",
      ...(cleanDetail ? { detail: cleanDetail } : {}),
    };
  }
  if (isProvenance) {
    // Provenance cards already display each file's reason_note.
    return {};
  }
  if (isDeleteCommand) {
    return {
      primary: "This command can delete files.",
      ...(cleanDetail ? { detail: cleanDetail } : {}),
    };
  }
  if (cleanDetail) {
    return { detail: cleanDetail };
  }
  return {};
}

function renderUnavailableDiffMessage(filePath: string, preview?: FileEditPreview | null): string {
  const named = filePath || "this file";
  if (!preview) {
    return `Diff preview unavailable for ${named} (older request).`;
  }
  if (preview.is_binary) {
    const sizeText =
      typeof preview.original_bytes === "number"
        ? ` (${formatFileSize(preview.original_bytes)})`
        : "";
    return `Binary file ${named}${sizeText} — diff preview unavailable.`;
  }
  if (preview.too_large) {
    return preview.reason
      ? `${named} is too large to preview here (${preview.reason})`
      : `${named} is too large to preview here.`;
  }
  if (preview.error) {
    return `${named}: ${preview.error}`;
  }
  if (preview.change_summary) {
    return `${preview.change_summary} in ${named}.`;
  }
  if (preview.is_new && preview.proposed === "") {
    return `New empty file (${named}).`;
  }
  if (preview.diff_lines && preview.diff_lines.length === 0) {
    return `No text changes in ${named}.`;
  }
  if (preview.diff_lines === undefined) {
    return `Diff preview unavailable for ${named} (older request).`;
  }
  return `Diff preview unavailable for ${named}.`;
}

function DiffLinesView({
  lines,
  footerNote,
  maxHeightClass = "max-h-52",
}: {
  lines: readonly FileEditPreviewDiffLine[];
  footerNote?: string | undefined;
  maxHeightClass?: string;
}) {
  return (
    <div
      className={cn(
        "overflow-auto rounded-md border border-border bg-background font-mono text-xs leading-5",
        maxHeightClass,
      )}
    >
      <table className="w-full border-collapse">
        <tbody>
          {lines.map((line, idx) => {
            if (line.kind === "hunk") {
              return (
                <tr key={idx} className="bg-muted/50 text-muted-foreground">
                  <td colSpan={4} className="px-2 py-0.5 select-none">
                    {line.text}
                  </td>
                </tr>
              );
            }
            const rowTone =
              line.kind === "add"
                ? "bg-success/10 text-foreground"
                : line.kind === "del"
                  ? "bg-destructive/10 text-foreground"
                  : "text-muted-foreground";
            const gutterTone =
              line.kind === "add"
                ? "text-success"
                : line.kind === "del"
                  ? "text-destructive"
                  : "text-muted-foreground/70";
            const sign = line.kind === "add" ? "+" : line.kind === "del" ? "−" : " ";
            return (
              <tr key={idx} className={rowTone}>
                <td className="w-9 border-r border-border/40 px-1.5 text-right text-muted-foreground/70 select-none">
                  {line.old_line ?? ""}
                </td>
                <td className="w-9 border-r border-border/40 px-1.5 text-right text-muted-foreground/70 select-none">
                  {line.new_line ?? ""}
                </td>
                <td className={cn("w-4 px-1 text-center select-none", gutterTone)}>{sign}</td>
                <td className="px-1.5 whitespace-pre">{line.text}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
      {footerNote && (
        <div className="border-t border-border/60 bg-muted/40 px-2.5 py-1 text-xs text-muted-foreground">
          {footerNote}
        </div>
      )}
    </div>
  );
}

export type ApprovalBannerSurface = "browser" | "desktop" | "vscode";

function detectApprovalSurface(): ApprovalBannerSurface {
  if (typeof navigator !== "undefined" && /\bElectron\b/i.test(navigator.userAgent)) {
    return "desktop";
  }
  return "browser";
}

interface WiderChoice {
  id: string;
  decision: ApprovalDecision;
  label: string;
  description?: string;
  disabled?: boolean;
  disabledNote?: React.ReactNode;
}

export function ApprovalBanner({
  approval,
  pendingCount,
  pendingPosition = 1,
  onDecide,
  onViewDiff,
  onOpenPreviewDiff,
  onReturnFocusToComposer,
  focusRequestRef,
  allowSession = true,
  permissionMode: _permissionMode,
  surface,
}: {
  approval: ApprovalRequiredEvent;
  pendingCount?: number | undefined;
  pendingPosition?: number | undefined;
  onDecide: (decision: ApprovalDecision) => void;
  onViewDiff?: ((filePath: string) => void) | undefined;
  onOpenPreviewDiff?: (() => void) | undefined;
  onReturnFocusToComposer?: (() => void) | undefined;
  focusRequestRef?: React.MutableRefObject<(() => boolean) | null> | undefined;
  allowSession?: boolean;
  permissionMode?: PermissionMode | undefined;
  surface?: ApprovalBannerSurface | undefined;
}) {
  const [menuOpen, setMenuOpen] = useState(false);
  const [fullDiffOpen, setFullDiffOpen] = useState(false);
  const [isGuarded, setIsGuarded] = useState(true);
  const [cmdHasMoreBelow, setCmdHasMoreBelow] = useState(false);

  const armedAtRef = useRef<number>(Date.now() + APPROVAL_GUARD_MS);
  const menuContainerRef = useRef<HTMLDivElement | null>(null);
  const cmdPreRef = useRef<HTMLPreElement | null>(null);
  const allowOnceRef = useRef<HTMLButtonElement | null>(null);
  const allowMoreRef = useRef<HTMLButtonElement | null>(null);
  const denyRef = useRef<HTMLButtonElement | null>(null);
  const menuItemRefs = useRef<Array<HTMLButtonElement | null>>([]);

  // Reset guard, menu, and modal whenever a new approval call_id becomes active.
  useEffect(() => {
    setMenuOpen(false);
    setFullDiffOpen(false);
    armedAtRef.current = Date.now() + APPROVAL_GUARD_MS;
    setIsGuarded(true);
    const timer = window.setTimeout(() => {
      setIsGuarded(false);
    }, APPROVAL_GUARD_MS);
    return () => {
      window.clearTimeout(timer);
    };
  }, [approval.call_id]);

  const isInteractionBlocked = useCallback(() => {
    return Date.now() < armedAtRef.current;
  }, []);

  const effectiveSurface = surface ?? detectApprovalSurface();
  const provenanceFiles = approval.provenance ?? [];
  const isProvenance = approval.policy_source === "provenance" || provenanceFiles.length > 0;
  const isOnceOnly = Boolean(approval.once_only || approval.hard_floor || isProvenance);
  const isEditTool = approval.tool_name === "write_file" || approval.tool_name === "edit_file";
  const isWebTool = approval.tool_name === "web_fetch" || approval.tool_name === "web_search";
  const isDeleteCommand =
    approval.tool_name === "run_bash" && Boolean(approval.command_deletes_files);
  const isRisky = isOnceOnly || isDeleteCommand;
  const isKnownTool = BUILTIN_TOOL_NAMES.has(approval.tool_name);
  const isPerToolAllow = isWebTool || !isKnownTool;
  const canAllowSessionWithoutFlag = isEditTool || isWebTool;
  const allowSessionDisabled = !allowSession && !canAllowSessionWithoutFlag;
  const canAlwaysAllowProject =
    !isOnceOnly && approval.tool_name === "run_bash" && Boolean(approval.always_allow_eligible);
  const canAllowGitViewingSession =
    !isOnceOnly &&
    approval.tool_name === "run_bash" &&
    Boolean(approval.git_viewing_session_eligible);

  // Register Up-arrow focus entry point (never steals focus automatically).
  useEffect(() => {
    if (!focusRequestRef) return;
    focusRequestRef.current = () => {
      const target = isRisky ? denyRef.current : allowOnceRef.current;
      if (!target) return false;
      target.focus();
      return true;
    };
    return () => {
      if (focusRequestRef.current) {
        focusRequestRef.current = null;
      }
    };
  }, [focusRequestRef, isRisky, approval.call_id]);

  useEffect(() => {
    if (!menuOpen) return;
    const onPointerDown = (e: MouseEvent) => {
      if (menuContainerRef.current && !menuContainerRef.current.contains(e.target as Node)) {
        setMenuOpen(false);
      }
    };
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        e.stopPropagation();
        setMenuOpen(false);
        allowMoreRef.current?.focus();
      }
    };
    document.addEventListener("mousedown", onPointerDown);
    document.addEventListener("keydown", onKeyDown);
    return () => {
      document.removeEventListener("mousedown", onPointerDown);
      document.removeEventListener("keydown", onKeyDown);
    };
  }, [menuOpen]);

  useEffect(() => {
    if (!fullDiffOpen) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        e.stopPropagation();
        setFullDiffOpen(false);
      }
    };
    document.addEventListener("keydown", onKeyDown);
    return () => {
      document.removeEventListener("keydown", onKeyDown);
    };
  }, [fullDiffOpen]);

  const commandText =
    approval.tool_name === "run_bash" && typeof approval.args["command"] === "string"
      ? approval.args["command"]
      : "";

  const updateCmdOverflow = useCallback(() => {
    const el = cmdPreRef.current;
    if (!el) {
      setCmdHasMoreBelow(false);
      return;
    }
    const more =
      el.scrollHeight > el.clientHeight + 2 && el.scrollTop + el.clientHeight < el.scrollHeight - 2;
    setCmdHasMoreBelow(more);
  }, []);

  useLayoutEffect(() => {
    updateCmdOverflow();
  }, [commandText, updateCmdOverflow]);

  const filePath = getFileTargetPath(approval.args, approval.preview);
  const title = formatPlainTitle(approval.tool_name, approval.args, approval.preview);
  const reasonSummary = buildReasonSummary({
    policySource: approval.policy_source,
    reason: approval.reason,
    isOnceOnly,
    isProvenance,
    isDeleteCommand,
  });

  const allowSessionLabel = isEditTool
    ? "Allow edits for this session"
    : isWebTool
      ? "Allow web access for this session"
      : isPerToolAllow
        ? `Allow ${approval.tool_name} for this session`
        : "Allow everything for this session";

  const allowSessionDisabledNote = allowSessionDisabled ? (
    effectiveSurface === "vscode" ? (
      <>
        Enable{" "}
        <code className="rounded bg-muted px-1 py-0.5 font-mono text-xs text-foreground">
          mel.allowApiAutoApprove
        </code>{" "}
        in VS Code settings to enable this choice.
      </>
    ) : effectiveSurface === "desktop" ? (
      <>
        Off in Mel Desktop — enable{" "}
        <code className="rounded bg-muted px-1 py-0.5 font-mono text-xs text-foreground">
          allowApiAutoApprove
        </code>{" "}
        in{" "}
        <code className="rounded bg-muted px-1 py-0.5 font-mono text-xs text-foreground">
          settings.json
        </code>
        .
      </>
    ) : (
      <>
        Restart with{" "}
        <code className="rounded bg-muted px-1 py-0.5 font-mono text-xs text-foreground">
          mel --serve --allow-api-auto-approve
        </code>{" "}
        to enable this choice.
      </>
    )
  ) : undefined;

  // Build "Allow more" menu choices — every wider choice that exists today, each ONLY when allowed today.
  const widerChoices: WiderChoice[] = [];
  if (isProvenance) {
    widerChoices.push({
      id: "allow_until_changed",
      decision: "allow_until_changed",
      label:
        provenanceFiles.length > 1
          ? "Allow these files until they change"
          : "Allow this file until it changes",
    });
  }
  if (canAllowGitViewingSession) {
    widerChoices.push({
      id: "allow_git_viewing_session",
      decision: "allow_git_viewing_session",
      label: "Allow Git viewing commands in this session",
      description: "Covers git status, diff, log, and show in this chat only.",
    });
  }
  if (canAlwaysAllowProject) {
    const projName = approval.project_name || approval.project_root || "this project";
    const folderNote =
      approval.command_cwd && approval.command_cwd !== "."
        ? ` (folder: ${approval.command_cwd})`
        : "";
    widerChoices.push({
      id: "allow_project",
      decision: "allow_project",
      label: "Always allow in this project",
      description: `Exact command in ${projName}${folderNote}.`,
    });
  }
  if (!isOnceOnly) {
    widerChoices.push({
      id: "allow_session",
      decision: "allow_session",
      label: allowSessionLabel,
      ...(isWebTool ? { description: "Covers web search and opening pages in this chat." } : {}),
      disabled: allowSessionDisabled,
      disabledNote: allowSessionDisabledNote,
    });
  }

  // Focus first enabled item when menu opens.
  useEffect(() => {
    if (!menuOpen) return;
    const firstEnabledIdx = widerChoices.findIndex((c) => !c.disabled);
    const targetIdx = firstEnabledIdx >= 0 ? firstEnabledIdx : 0;
    menuItemRefs.current[targetIdx]?.focus();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [menuOpen]);

  const handleDecide = (decision: ApprovalDecision) => {
    if (isInteractionBlocked()) return;
    setMenuOpen(false);
    onDecide(decision);
    onReturnFocusToComposer?.();
  };

  const handleToggleMenu = () => {
    if (isInteractionBlocked()) return;
    setMenuOpen((prev) => !prev);
  };

  const getActionButtons = (): HTMLButtonElement[] => {
    return [allowOnceRef.current, allowMoreRef.current, denyRef.current].filter(
      (btn): btn is HTMLButtonElement => btn !== null,
    );
  };

  const handleActionBarKeyDown = (e: React.KeyboardEvent<HTMLDivElement>) => {
    if (menuOpen) return;
    if (e.key === "Escape") {
      e.preventDefault();
      e.stopPropagation();
      onReturnFocusToComposer?.();
      return;
    }
    if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
      const buttons = getActionButtons();
      if (buttons.length === 0) return;
      const activeIdx = buttons.indexOf(document.activeElement as HTMLButtonElement);
      const delta = e.key === "ArrowRight" ? 1 : -1;
      const nextIdx = activeIdx === -1 ? 0 : (activeIdx + delta + buttons.length) % buttons.length;
      e.preventDefault();
      buttons[nextIdx]?.focus();
      return;
    }
    if (
      (e.key === "ArrowDown" || e.key === "ArrowUp") &&
      document.activeElement === allowMoreRef.current &&
      widerChoices.length > 0
    ) {
      e.preventDefault();
      if (!isInteractionBlocked()) {
        setMenuOpen(true);
      }
      return;
    }
    if ((e.key === "Enter" || e.key === " ") && isInteractionBlocked()) {
      e.preventDefault();
    }
  };

  const handleMenuKeyDown = (e: React.KeyboardEvent<HTMLDivElement>) => {
    if (e.key === "Escape") {
      e.preventDefault();
      e.stopPropagation();
      setMenuOpen(false);
      allowMoreRef.current?.focus();
      return;
    }
    if (e.key === "ArrowDown" || e.key === "ArrowUp") {
      e.preventDefault();
      const items = menuItemRefs.current.filter((el): el is HTMLButtonElement => el !== null);
      if (items.length === 0) return;
      const enabled = items.filter((el) => !el.disabled);
      const pool = enabled.length > 0 ? enabled : items;
      const curIdx = pool.indexOf(document.activeElement as HTMLButtonElement);
      const delta = e.key === "ArrowDown" ? 1 : -1;
      const nextIdx = curIdx === -1 ? 0 : (curIdx + delta + pool.length) % pool.length;
      pool[nextIdx]?.focus();
      return;
    }
    if ((e.key === "Enter" || e.key === " ") && isInteractionBlocked()) {
      e.preventDefault();
    }
  };

  const preview = approval.preview ?? null;
  const allDiffLines = preview?.diff_lines ?? [];
  const hasDiffLines = allDiffLines.length > 0;
  const cardDiffLines = allDiffLines.slice(0, CARD_DIFF_MAX_LINES);
  const serverOmitted = preview?.diff_omitted_lines ?? 0;
  const cardHiddenCount = Math.max(0, allDiffLines.length - cardDiffLines.length) + serverOmitted;
  const cardFooterNote =
    cardHiddenCount > 0
      ? `${cardHiddenCount} more ${cardHiddenCount === 1 ? "line" : "lines"} not shown here.`
      : preview?.diff_truncated
        ? "Diff preview truncated to fit size limit."
        : undefined;
  const modalFooterNote =
    preview?.diff_truncated || serverOmitted > 0
      ? serverOmitted > 0
        ? `Diff truncated at size limit (${serverOmitted} more ${serverOmitted === 1 ? "line" : "lines"} not shown).`
        : "Diff truncated at size limit."
      : undefined;
  const canOpenFullDiff = isEditTool && Boolean(onOpenPreviewDiff || hasDiffLines);

  const handleOpenFullDiff = () => {
    if (onOpenPreviewDiff) {
      onOpenPreviewDiff();
      return;
    }
    if (hasDiffLines) {
      setFullDiffOpen(true);
    }
  };

  const webTarget =
    approval.tool_name === "web_fetch" && typeof approval.args["url"] === "string"
      ? approval.args["url"]
      : approval.tool_name === "web_search" && typeof approval.args["query"] === "string"
        ? approval.args["query"]
        : null;

  const argEntries = Object.entries(approval.args ?? {}).filter(
    ([, val]) => val !== undefined && val !== "",
  );

  return (
    <section
      aria-label="Approval required"
      data-risky={isRisky ? "true" : "false"}
      data-guarded={isGuarded ? "true" : "false"}
      className={cn(
        "min-w-0 rounded-xl border p-3.5 shadow-panel",
        isRisky ? "border-destructive/45 bg-destructive/5" : "border-warning/35 bg-warning/5",
      )}
    >
      {/* Plain title row */}
      <div className="flex flex-wrap items-center gap-2">
        <ShieldAlert
          className={cn("size-4 shrink-0", isRisky ? "text-destructive" : "text-warning")}
        />
        <h2 className="min-w-0 text-sm font-medium text-foreground">
          {title.prefix}
          {title.subject ? (
            <>
              {" "}
              <span
                className={cn(
                  "break-all font-mono",
                  isRisky ? "text-destructive" : "text-foreground",
                )}
              >
                {title.subject}
              </span>
            </>
          ) : null}
        </h2>
        {pendingCount !== undefined && pendingCount > 1 && (
          <Tag tone="warning">
            {pendingPosition} of {pendingCount}
          </Tag>
        )}
      </div>

      {/* Delete warning + truthful reason */}
      {(isDeleteCommand && isOnceOnly) || reasonSummary.primary || reasonSummary.detail ? (
        <div className="mt-1.5 space-y-0.5 text-xs">
          {isDeleteCommand && isOnceOnly && (
            <p className="font-medium text-destructive">This command can delete files.</p>
          )}
          {reasonSummary.primary && (
            <p className={cn(isRisky ? "font-medium text-destructive" : "text-muted-foreground")}>
              {reasonSummary.primary}
            </p>
          )}
          {reasonSummary.detail && <p className="text-muted-foreground">{reasonSummary.detail}</p>}
        </div>
      ) : null}

      {/* Provenance cards (files Mel wrote or downloaded) */}
      {provenanceFiles.length > 0 && (
        <div className="mt-2.5 space-y-2" aria-label="Agent-written files">
          {provenanceFiles.map((item) => (
            <div
              key={item.path}
              className="rounded-md border border-destructive/30 bg-background/90 p-2.5 text-xs"
            >
              <div className="flex flex-wrap items-center justify-between gap-2">
                <p className="font-medium text-foreground">{item.reason_note}</p>
                <div className="flex items-center gap-2">
                  <span className="font-mono text-xs text-muted-foreground">
                    {formatFileSize(item.size_bytes)}
                    {item.is_binary ? " · binary" : ""}
                  </span>
                  {item.in_workspace && onViewDiff && (
                    <Button
                      type="button"
                      size="sm"
                      variant="ghost"
                      className="h-6 gap-1 px-1.5 text-xs text-primary"
                      onClick={() => onViewDiff(item.rel_path ?? item.display_path)}
                    >
                      <FileDiff className="size-3" /> View diff
                    </Button>
                  )}
                </div>
              </div>
              {item.is_binary ? (
                <p className="mt-1.5 font-mono text-xs text-muted-foreground">
                  Binary file ({formatFileSize(item.size_bytes)}) — no preview
                </p>
              ) : (
                <pre className="mt-1.5 max-h-48 overflow-auto rounded border border-border/70 bg-muted/30 px-2.5 py-2 font-mono text-xs leading-relaxed">
                  {item.preview_lines.length > 0 ? item.preview_lines.join("\n") : "(empty file)"}
                  {item.truncated
                    ? `\n… (${Math.max(0, item.total_lines - item.preview_lines.length)} more lines)`
                    : ""}
                </pre>
              )}
            </div>
          ))}
        </div>
      )}

      {/* Body: shown ONCE per tool type, no raw JSON for known tools */}
      {approval.tool_name === "run_bash" && commandText && (
        <div className="mt-2.5 space-y-1">
          <div className="overflow-hidden rounded-md border border-border bg-background">
            <pre
              ref={cmdPreRef}
              onScroll={updateCmdOverflow}
              className="max-h-36 overflow-y-auto overflow-x-hidden whitespace-pre-wrap break-words [overflow-wrap:anywhere] px-3 py-2 font-mono text-xs leading-relaxed text-foreground"
            >
              {commandText}
            </pre>
            {cmdHasMoreBelow && (
              <div className="border-t border-border/60 bg-muted/40 px-3 py-1 text-xs text-muted-foreground">
                More below — scroll to see the rest
              </div>
            )}
          </div>
          {approval.command_cwd && approval.command_cwd !== "." && (
            <p className="text-xs text-muted-foreground">
              Folder:{" "}
              <span className="break-all font-mono text-foreground">{approval.command_cwd}</span>
            </p>
          )}
        </div>
      )}

      {webTarget && (
        <div className="mt-2.5 rounded-md border border-border bg-background px-3 py-2 font-mono text-xs break-all text-foreground">
          {webTarget}
        </div>
      )}

      {isEditTool && (
        <div className="mt-2.5 space-y-1.5">
          {(Boolean(filePath && filePath !== title.subject) ||
            preview?.is_new ||
            (typeof preview?.additions === "number" && typeof preview?.deletions === "number") ||
            canOpenFullDiff) && (
            <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
              <div className="flex min-w-0 items-center gap-2">
                {filePath && filePath !== title.subject && (
                  <span className="truncate font-mono text-muted-foreground" title={filePath}>
                    {filePath}
                  </span>
                )}
                {preview?.is_new && <Tag tone="info">new file</Tag>}
                {typeof preview?.additions === "number" &&
                  typeof preview?.deletions === "number" && (
                    <span className="shrink-0 font-mono text-xs">
                      <span className="text-success">+{preview.additions}</span>{" "}
                      <span className="text-destructive">−{preview.deletions}</span>
                    </span>
                  )}
              </div>
              {canOpenFullDiff && (
                <Button
                  type="button"
                  size="sm"
                  variant="ghost"
                  className="h-6 gap-1 px-2 text-xs text-primary"
                  onClick={handleOpenFullDiff}
                >
                  <FileDiff className="size-3.5" /> Open full diff
                </Button>
              )}
            </div>
          )}
          {hasDiffLines ? (
            <>
              <DiffLinesView
                lines={cardDiffLines}
                footerNote={cardFooterNote}
                maxHeightClass="max-h-52"
              />
              {preview?.hidden_secrets_changed && (
                <p className="text-xs text-muted-foreground">Hidden secrets change too</p>
              )}
            </>
          ) : (
            <p className="rounded-md border border-border bg-background px-3 py-2 text-xs text-muted-foreground">
              {renderUnavailableDiffMessage(filePath, preview)}
            </p>
          )}
        </div>
      )}

      {!isEditTool && approval.tool_name !== "run_bash" && !webTarget && argEntries.length > 0 && (
        <dl className="mt-2.5 space-y-1 rounded-md border border-border bg-background px-3 py-2 text-xs">
          {argEntries.map(([key, val]) => (
            <div key={key} className="flex flex-wrap items-baseline gap-x-2 gap-y-0.5">
              <dt className="shrink-0 font-medium text-muted-foreground">{key}</dt>
              <dd className="min-w-0 flex-1 break-all font-mono text-foreground">
                {formatInputValue(val)}
              </dd>
            </div>
          ))}
        </dl>
      )}

      {/* Three action buttons: Allow once, Allow more (when wider choices exist), Deny */}
      <div
        ref={menuContainerRef}
        className="relative mt-3 flex flex-wrap items-center gap-2"
        onKeyDown={handleActionBarKeyDown}
      >
        <Button
          ref={allowOnceRef}
          type="button"
          size="sm"
          aria-disabled={isGuarded || undefined}
          className={cn("h-8 text-xs", isGuarded && "opacity-75")}
          onClick={() => handleDecide("allow")}
        >
          Allow once
        </Button>

        {widerChoices.length > 0 && (
          <Button
            ref={allowMoreRef}
            type="button"
            size="sm"
            variant="outline"
            aria-haspopup="menu"
            aria-expanded={menuOpen}
            aria-disabled={isGuarded || undefined}
            className={cn("h-8 gap-1 text-xs", isGuarded && "opacity-75")}
            onClick={handleToggleMenu}
          >
            Allow more
            <ChevronDown
              className={cn("size-3.5 transition-transform", menuOpen && "rotate-180")}
            />
          </Button>
        )}

        <Button
          ref={denyRef}
          type="button"
          size="sm"
          variant="outline"
          aria-disabled={isGuarded || undefined}
          className={cn(
            "h-8 border-destructive/40 text-xs text-destructive hover:bg-destructive/10 hover:text-destructive",
            isGuarded && "opacity-75",
          )}
          onClick={() => handleDecide("deny")}
        >
          Deny
        </Button>

        {widerChoices.length > 0 && menuOpen && (
          <div
            role="menu"
            aria-label="More approval choices"
            onKeyDown={handleMenuKeyDown}
            className="absolute bottom-full left-0 z-30 mb-1.5 w-full max-w-72 rounded-lg border border-border bg-card p-1 shadow-lg"
          >
            {widerChoices.map((choice, idx) => (
              <div key={choice.id} className="rounded-md">
                <button
                  ref={(el) => {
                    menuItemRefs.current[idx] = el;
                  }}
                  type="button"
                  role="menuitem"
                  disabled={choice.disabled}
                  className={cn(
                    "flex w-full flex-col items-start rounded-md px-2.5 py-2 text-left text-xs transition-colors focus-visible:outline-hidden focus-visible:ring-2 focus-visible:ring-ring",
                    choice.disabled
                      ? "cursor-not-allowed opacity-60"
                      : "hover:bg-accent hover:text-accent-foreground",
                  )}
                  onClick={() => {
                    if (choice.disabled) return;
                    handleDecide(choice.decision);
                  }}
                >
                  <span className="font-medium text-foreground">{choice.label}</span>
                  {choice.description && (
                    <span className="mt-0.5 text-xs text-muted-foreground">
                      {choice.description}
                    </span>
                  )}
                </button>
                {choice.disabled && choice.disabledNote && (
                  <p className="px-2.5 pb-2 text-xs text-muted-foreground">{choice.disabledNote}</p>
                )}
              </div>
            ))}
          </div>
        )}
      </div>

      {/* Built-in full diff modal for Browser / Mel.app when onOpenPreviewDiff is not supplied */}
      {fullDiffOpen && hasDiffLines && (
        <div
          role="dialog"
          aria-modal="true"
          aria-label={`Full diff for ${filePath || "file"}`}
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/50 p-4"
          onClick={() => setFullDiffOpen(false)}
        >
          <div
            className="flex max-h-[85vh] w-full max-w-3xl flex-col rounded-xl border border-border bg-card p-4 shadow-xl"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="mb-3 flex items-center justify-between gap-2">
              <div className="flex min-w-0 items-center gap-2">
                <FileDiff className="size-4 shrink-0 text-primary" />
                <h3 className="truncate font-mono text-sm font-medium text-foreground">
                  {filePath || "file"}
                </h3>
              </div>
              <Button
                type="button"
                size="icon"
                variant="ghost"
                aria-label="Close full diff"
                className="size-7"
                onClick={() => setFullDiffOpen(false)}
              >
                <X className="size-4" />
              </Button>
            </div>
            <DiffLinesView
              lines={allDiffLines}
              footerNote={modalFooterNote}
              maxHeightClass="max-h-[70vh]"
            />
            {preview?.hidden_secrets_changed && (
              <p className="mt-2 text-xs text-muted-foreground">Hidden secrets change too</p>
            )}
          </div>
        </div>
      )}
    </section>
  );
}

/**
 * Phase 4: Renders one or more waiting approval requests.
 * The first request is open by default; any others are compact one-line rows
 * that can be clicked to open and answer individually. Never offers "Allow all".
 */
export function ApprovalQueue({
  approvals,
  onDecide,
  onViewDiff,
  onOpenPreviewDiff,
  onReturnFocusToComposer,
  focusRequestRef,
  allowSession = true,
  permissionMode,
  surface,
}: {
  approvals: readonly ApprovalRequiredEvent[];
  onDecide: (callId: string, decision: ApprovalDecision) => void;
  onViewDiff?: ((filePath: string) => void) | undefined;
  onOpenPreviewDiff?: ((callId: string) => void) | undefined;
  onReturnFocusToComposer?: (() => void) | undefined;
  focusRequestRef?: React.MutableRefObject<(() => boolean) | null> | undefined;
  allowSession?: boolean;
  permissionMode?: PermissionMode | undefined;
  surface?: ApprovalBannerSurface | undefined;
}) {
  const [expandedCallId, setExpandedCallId] = useState<string | null>(
    () => approvals[0]?.call_id ?? null,
  );

  // If the currently expanded approval is no longer pending, fall back to the first waiting one.
  const activeCallId =
    expandedCallId && approvals.some((a) => a.call_id === expandedCallId)
      ? expandedCallId
      : (approvals[0]?.call_id ?? null);

  useEffect(() => {
    if (activeCallId !== expandedCallId) {
      setExpandedCallId(activeCallId);
    }
  }, [activeCallId, expandedCallId]);

  if (approvals.length === 0) return null;

  return (
    <div className="min-w-0 space-y-1.5" aria-label="Pending approvals">
      {approvals.map((item, idx) => {
        const isOpen = item.call_id === activeCallId;
        if (isOpen) {
          const isEdit = item.tool_name === "write_file" || item.tool_name === "edit_file";
          return (
            <ApprovalBanner
              key={item.call_id}
              approval={item}
              pendingCount={approvals.length}
              pendingPosition={idx + 1}
              allowSession={allowSession}
              permissionMode={permissionMode}
              surface={surface}
              onViewDiff={onViewDiff}
              onReturnFocusToComposer={onReturnFocusToComposer}
              focusRequestRef={focusRequestRef}
              onOpenPreviewDiff={
                isEdit && onOpenPreviewDiff ? () => onOpenPreviewDiff(item.call_id) : undefined
              }
              onDecide={(decision) => onDecide(item.call_id, decision)}
            />
          );
        }
        const risky = isApprovalRisky(item);
        const summary = summarizeApprovalOneLine(item);
        return (
          <button
            key={item.call_id}
            type="button"
            aria-expanded="false"
            data-risky={risky ? "true" : "false"}
            onClick={() => setExpandedCallId(item.call_id)}
            className={cn(
              "flex w-full min-w-0 items-center gap-2 rounded-lg border px-3 py-2 text-left text-xs transition-colors hover:bg-accent/50 focus-visible:outline-hidden focus-visible:ring-2 focus-visible:ring-ring",
              risky
                ? "border-destructive/35 bg-destructive/5 text-foreground"
                : "border-warning/30 bg-warning/5 text-foreground",
            )}
          >
            <ShieldAlert
              className={cn("size-3.5 shrink-0", risky ? "text-destructive" : "text-warning")}
            />
            <span className="min-w-0 flex-1 truncate font-medium">{summary}</span>
            <span className="shrink-0 font-mono text-xs text-muted-foreground">
              {idx + 1} of {approvals.length}
            </span>
            <ChevronRight className="size-3.5 shrink-0 text-muted-foreground" />
          </button>
        );
      })}
    </div>
  );
}
