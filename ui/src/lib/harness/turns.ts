import type { SavedThinkingEntry, TurnStageKind } from "@/api/client";
import { argString, formatDuration, summarizeArgs } from "./format";
import {
  buildTimeline,
  isRefusedOutcome,
  mergeEventsWithThinking,
  type TimelineEntry,
  type TimelineItem,
  type ToolStatus,
} from "./timeline";

export const KEEP_STEPS_OPEN_STORAGE_KEY = "mel.keepStepsOpen";

export function readKeepStepsOpen(): boolean {
  try {
    if (typeof window === "undefined" || !window.localStorage) return false;
    return window.localStorage.getItem(KEEP_STEPS_OPEN_STORAGE_KEY) === "1";
  } catch {
    return false;
  }
}

export function writeKeepStepsOpen(open: boolean): void {
  try {
    if (typeof window === "undefined" || !window.localStorage) return;
    window.localStorage.setItem(KEEP_STEPS_OPEN_STORAGE_KEY, open ? "1" : "0");
  } catch {
    // Ignore storage errors (private mode / restricted environments).
  }
}

export type StepRowStatus = ToolStatus;

export interface SingleStepRow {
  kind: "single";
  id: string;
  label: string;
  detail?: string;
  status: StepRowStatus;
  exitCode?: number;
  durationMs?: number;
  collapsibleGroupKind?: "read_file" | "grep_search" | "glob_files";
  item: TimelineItem;
}

export interface ReadGroupStepRow {
  kind: "read_group";
  id: string;
  groupKind: "read_file" | "grep_search" | "glob_files";
  label: string;
  status: StepRowStatus;
  durationMs?: number;
  entries: SingleStepRow[];
}

export type StepRow = SingleStepRow | ReadGroupStepRow;

export interface ChatTurn {
  id: string;
  assistantTurnIndex?: number;
  userItem?: Extract<TimelineItem, { kind: "user" }>;
  /** Main chat items that stay outside the folded steps (questions, warnings, pins). */
  chatNotices: TimelineItem[];
  /** Raw step items in chronological order (shared by chat steps & PR 3B Activity tab). */
  rawStepItems: TimelineItem[];
  /** Display rows with consecutive identical read-only steps collapsed. */
  stepRows: StepRow[];
  /** Number of logical steps counted for the folded summary line. */
  stepCount: number;
  refusedCount: number;
  failedCount: number;
  stoppedCount: number;
  durationMs?: number;
  reply?: Extract<TimelineItem, { kind: "assistant" }>;
  error?: Extract<TimelineItem, { kind: "error" }>;
  stopped?: Extract<TimelineItem, { kind: "stopped" }>;
  inProgress: boolean;
}

function basename(path: string): string {
  const cleaned = path.replace(/\\/g, "/").replace(/\/+$/, "");
  const idx = cleaned.lastIndexOf("/");
  return idx >= 0 ? cleaned.slice(idx + 1) || cleaned : cleaned;
}

function truncateText(text: string, maxLen: number): string {
  const singleLine = text.replace(/\s+/g, " ").trim();
  if (singleLine.length <= maxLen) return singleLine;
  return `${singleLine.slice(0, Math.max(1, maxLen - 1))}…`;
}

function shortHostOrUrl(rawUrl: string): string {
  try {
    const parsed = new URL(rawUrl);
    return parsed.hostname + (parsed.pathname && parsed.pathname !== "/" ? parsed.pathname : "");
  } catch {
    return rawUrl;
  }
}

export function humanToolShortName(toolName: string): string {
  switch (toolName) {
    case "read_file":
      return "file read";
    case "edit_file":
      return "file edit";
    case "write_file":
      return "file write";
    case "delete_file":
      return "file delete";
    case "run_bash":
      return "command";
    case "grep_search":
      return "search";
    case "glob_files":
    case "list_dir":
      return "file listing";
    case "web_search":
      return "web search";
    case "web_fetch":
      return "web page";
    case "delegate_task":
      return "helper";
    case "verify":
      return "verify";
    case "todo_write":
      return "to-do update";
    case "sleep":
      return "wait";
    default:
      if (toolName.startsWith("lsp_")) return "code check";
      return toolName;
  }
}

export function formatTurnStageLabel(
  status: "running" | "awaiting_approval" | "awaiting_input",
  stage?: TurnStageKind,
  toolName?: string,
  sleepSeconds?: number | null,
  sleepReason?: string,
): string {
  if (status === "awaiting_approval") return "Waiting for you";
  if (status === "awaiting_input") return "Waiting for you";
  if (sleepSeconds != null && sleepSeconds > 0) {
    return `Waiting ${Math.round(sleepSeconds)}s${sleepReason ? ` — ${sleepReason}` : ""}`;
  }
  switch (stage) {
    case "reading":
      return "Reading the chat";
    case "thinking":
      return "Thinking…";
    case "preparing_next_step":
      return "Preparing the next step";
    case "writing":
      return "Writing";
    case "preparing_step":
      return toolName ? `Preparing ${humanToolShortName(toolName)}` : "Preparing a step";
    case "running_step":
      return toolName ? `Running ${humanToolShortName(toolName)}` : "Running a step";
    case "waiting":
      return "Waiting for you";
    default:
      return "Thinking…";
  }
}

export function formatToolStepLabel(
  toolName: string,
  args: string,
  status: ToolStatus,
): {
  label: string;
  detail?: string;
  collapsibleGroupKind?: "read_file" | "grep_search" | "glob_files";
} {
  const path = argString(args, "path") ?? argString(args, "file_path");
  const file = path ? basename(path) : null;
  const past = status === "ok";

  switch (toolName) {
    case "read_file":
      return {
        label: file ? `Read ${file}` : "Read file",
        ...(path && path !== file ? { detail: path } : {}),
        collapsibleGroupKind: "read_file",
      };
    case "edit_file":
      return {
        label: file ? `${past ? "Edited" : "Edit"} ${file}` : past ? "Edited file" : "Edit file",
        ...(path && path !== file ? { detail: path } : {}),
      };
    case "write_file":
      return {
        label: file ? `${past ? "Wrote" : "Write"} ${file}` : past ? "Wrote file" : "Write file",
        ...(path && path !== file ? { detail: path } : {}),
      };
    case "delete_file":
      return {
        label: file
          ? `${past ? "Deleted" : "Delete"} ${file}`
          : past
            ? "Deleted file"
            : "Delete file",
        ...(path && path !== file ? { detail: path } : {}),
      };
    case "run_bash": {
      const cmd = argString(args, "command");
      const shortCmd = cmd ? truncateText(cmd, 56) : "command";
      const ran = status === "ok" || status === "error";
      return {
        label: `${ran ? "Ran" : "Run"} ${shortCmd}`,
      };
    }
    case "grep_search": {
      const pattern = argString(args, "pattern") ?? argString(args, "query");
      return {
        label: pattern ? `Searched ${truncateText(pattern, 44)}` : "Searched files",
        collapsibleGroupKind: "grep_search",
      };
    }
    case "glob_files":
    case "list_dir": {
      const pattern = argString(args, "pattern") ?? path;
      return {
        label: pattern ? `Listed ${truncateText(pattern, 44)}` : "Listed files",
        collapsibleGroupKind: "glob_files",
      };
    }
    case "web_search": {
      const query = argString(args, "query");
      const target = query ? truncateText(query, 44) : "";
      if (status === "ok") {
        return {
          label: target ? `Searched web for ${target}` : "Searched web",
        };
      }
      return {
        label: target ? `Search web for ${target}` : "Search web",
      };
    }
    case "web_fetch": {
      const url = argString(args, "url");
      const target = url ? truncateText(shortHostOrUrl(url), 48) : "web page";
      return {
        label: status === "ok" ? `Fetched ${target}` : `Open ${target}`,
      };
    }
    case "todo_write":
      return { label: "Updated to-do list" };
    case "load_skill": {
      const name = argString(args, "name") ?? argString(args, "skill");
      return { label: name ? `Loaded skill ${name}` : "Loaded skill" };
    }
    case "recall_output":
      return { label: "Recalled saved output" };
    case "sleep": {
      const secs = argString(args, "seconds");
      return { label: secs ? `Waited ${secs}s` : "Waited" };
    }
    case "enter_plan_mode":
      return { label: "Entered plan mode" };
    case "exit_plan_mode":
      return { label: "Submitted plan" };
    case "ask_user":
      return { label: "Asked a question" };
    default: {
      if (toolName.startsWith("lsp_")) {
        return {
          label: file ? `Checked ${file}` : `Ran ${toolName}`,
          ...(path && path !== file ? { detail: path } : {}),
        };
      }
      const summary = summarizeArgs(args);
      return {
        label: toolName,
        ...(summary ? { detail: truncateText(summary, 56) } : {}),
      };
    }
  }
}

function itemToSingleStepRow(item: TimelineItem): SingleStepRow | null {
  switch (item.kind) {
    case "tool": {
      const info = formatToolStepLabel(item.tool_name, item.args, item.status);
      return {
        kind: "single",
        id: item.id,
        label: info.label,
        ...(info.detail ? { detail: info.detail } : {}),
        status: item.status,
        ...(item.exitCode !== undefined && item.exitCode !== 0 ? { exitCode: item.exitCode } : {}),
        ...(item.durationMs !== undefined ? { durationMs: item.durationMs } : {}),
        ...(info.collapsibleGroupKind ? { collapsibleGroupKind: info.collapsibleGroupKind } : {}),
        item,
      };
    }
    case "delegation":
      return {
        kind: "single",
        id: item.id,
        label: `Asked ${item.agent} helper`,
        ...(item.task ? { detail: truncateText(item.task, 64) } : {}),
        status: item.status,
        ...(item.durationMs !== undefined ? { durationMs: item.durationMs } : {}),
        item,
      };
    case "verify": {
      const status: StepRowStatus =
        item.status === "running"
          ? "running"
          : item.status === "passed" || item.status === "skipped_no_changes"
            ? "ok"
            : item.status === "not_approved"
              ? "refused"
              : "error";
      return {
        kind: "single",
        id: item.id,
        label: item.command ? `Ran verify: ${truncateText(item.command, 44)}` : "Ran verify",
        status,
        ...(item.duration_ms !== undefined ? { durationMs: item.duration_ms } : {}),
        item,
      };
    }
    case "assistant_note":
      return {
        kind: "single",
        id: item.id,
        label: item.partial ? "Partial answer" : truncateText(item.text, 72) || "Note",
        status: item.partial ? "stopped" : "ok",
        item,
      };
    case "thinking":
      return {
        kind: "single",
        id: item.id,
        label: formatThinkingRowLabel(item.durationMs, item.partial),
        status: item.partial ? "stopped" : "ok",
        item,
      };
    case "helper_progress": {
      const status: StepRowStatus =
        item.status === "running"
          ? "running"
          : item.status === "error"
            ? "error"
            : item.status === "stopped"
              ? "stopped"
              : "ok";
      return {
        kind: "single",
        id: item.id,
        label: `${item.helper_name}: ${truncateText(item.summary, 68)}`,
        status,
        item,
      };
    }
    case "decision": {
      const refused = isRefusedOutcome(item.outcome);
      return {
        kind: "single",
        id: item.id,
        label: `${item.tool_name} (${item.outcome.replaceAll("_", " ")})`,
        ...(item.reason ? { detail: truncateText(item.reason, 56) } : {}),
        status: refused ? "refused" : "ok",
        item,
      };
    }
    case "todo": {
      if (item.items.length === 0) {
        return { kind: "single", id: item.id, label: "Cleared to-do list", status: "ok", item };
      }
      const done = item.items.filter((t) => t.status === "completed").length;
      return {
        kind: "single",
        id: item.id,
        label: `Updated to-dos (${done}/${item.items.length})`,
        status: "ok",
        item,
      };
    }
    case "steer_queued":
      return {
        kind: "single",
        id: item.id,
        label: `Correction queued: ${truncateText(item.text, 56)}`,
        status: "ok",
        item,
      };
    case "steer_delivered":
      return {
        kind: "single",
        id: item.id,
        label: `Correction delivered: ${truncateText(item.text, 56)}`,
        status: "ok",
        item,
      };
    case "compaction":
      return {
        kind: "single",
        id: item.id,
        label: `Compacted context (${item.before_messages} → ${item.after_messages} msgs)`,
        status: "ok",
        item,
      };
    case "cache_break":
      return {
        kind: "single",
        id: item.id,
        label: `Cache note (${item.reason.replaceAll("_", " ")})`,
        ...(item.detail ? { detail: truncateText(item.detail, 56) } : {}),
        status: "ok",
        item,
      };
    case "mel_note":
      return {
        kind: "single",
        id: item.id,
        label: truncateText(item.message, 72),
        status: "ok",
        item,
      };
    case "repeated_call":
      return {
        kind: "single",
        id: item.id,
        label: `Repeated ${item.tool_name} ×${item.count} (${item.action})`,
        status: item.action === "stopped" ? "stopped" : "ok",
        item,
      };
    case "plan_mode_changed":
      return {
        kind: "single",
        id: item.id,
        label: item.active ? "Plan mode ON" : `Plan mode OFF (${item.permission_mode})`,
        status: "ok",
        item,
      };
    case "model_switch":
      return {
        kind: "single",
        id: item.id,
        label: `Switched model to ${item.model_spec}`,
        status: "ok",
        item,
      };
    default:
      return null;
  }
}

function collapseReadRows(rows: readonly SingleStepRow[]): StepRow[] {
  const out: StepRow[] = [];
  let i = 0;
  while (i < rows.length) {
    const cur = rows[i]!;
    // Collapse only consecutive successful read-only tool calls (never hide refused/failed/running/stopped).
    if (cur.collapsibleGroupKind && cur.status === "ok") {
      const kind = cur.collapsibleGroupKind;
      const run: SingleStepRow[] = [cur];
      let j = i + 1;
      while (j < rows.length) {
        const next = rows[j]!;
        if (next.collapsibleGroupKind === kind && next.status === "ok") {
          run.push(next);
          j += 1;
        } else {
          break;
        }
      }
      if (run.length >= 2) {
        const totalDuration = run.reduce((acc, r) => acc + (r.durationMs ?? 0), 0);
        const label =
          kind === "read_file"
            ? `Read ${run.length} files`
            : kind === "grep_search"
              ? `Searched ${run.length} times`
              : `Listed ${run.length} folders`;
        out.push({
          kind: "read_group",
          id: `grp-${run[0]!.id}-${run[run.length - 1]!.id}`,
          groupKind: kind,
          label,
          status: "ok",
          ...(totalDuration > 0 ? { durationMs: totalDuration } : {}),
          entries: run,
        });
        i = j;
        continue;
      }
    }
    out.push(cur);
    i += 1;
  }
  return out;
}

const MAIN_CHAT_NOTICE_KINDS = new Set<TimelineItem["kind"]>([
  "question_answered",
  "question_expired",
  "budget_warning",
  "checks_note",
  "pin",
  "workspace_attached",
]);

/**
 * Detect when an assistant reply in a folderless chat explains that a project
 * folder is needed so we can offer an inline "Choose folder" action in chat.
 */
export function replySuggestsChoosingFolder(text: string): boolean {
  if (!text) return false;
  return /\b(?:no\s+(?:project\s+)?folder(?:\s+is)?\s+attached|without\s+a\s+(?:project\s+)?folder|(?:choose|select|pick|attach)\s+a?\s*(?:project\s+)?folder|need(?:s)?\s+a\s+(?:project\s+)?folder)\b/i.test(
    text,
  );
}

function finalizeTurn(
  turn: {
    id: string;
    userItem?: Extract<TimelineItem, { kind: "user" }>;
    chatNotices: TimelineItem[];
    rawStepItems: TimelineItem[];
    attachedDecisionCallIds: Set<string>;
    attachedToolNames: Set<string>;
    reply?: Extract<TimelineItem, { kind: "assistant" }>;
    error?: Extract<TimelineItem, { kind: "error" }>;
    stopped?: Extract<TimelineItem, { kind: "stopped" }>;
    assistantTurnIndex?: number;
  },
  isLastTurn: boolean,
  sessionBusy: boolean,
): ChatTurn {
  // Filter out PermissionDecision items that are already attached to a step in this turn,
  // and hide orphan automatic allows; orphan refusals are ALWAYS kept.
  const filteredRawSteps = turn.rawStepItems.filter((item) => {
    if (item.kind !== "decision") return true;
    if (item.tool_call_id && turn.attachedDecisionCallIds.has(item.tool_call_id)) {
      return false;
    }
    if (!item.tool_call_id && turn.attachedToolNames.has(item.tool_name)) {
      return false;
    }
    return isRefusedOutcome(item.outcome);
  });

  const singleRows: SingleStepRow[] = [];
  let refusedCount = 0;
  let failedCount = 0;
  let stoppedCount = 0;
  let countedSteps = 0;

  for (const item of filteredRawSteps) {
    const row = itemToSingleStepRow(item);
    if (!row) continue;
    singleRows.push(row);
    // Count primary work steps + orphan refusals for the "N steps" label.
    if (
      item.kind === "tool" ||
      item.kind === "delegation" ||
      item.kind === "verify" ||
      item.kind === "decision"
    ) {
      countedSteps += 1;
    }
    if (row.status === "refused") refusedCount += 1;
    else if (row.status === "error") failedCount += 1;
    else if (
      row.status === "stopped" &&
      item.kind !== "assistant_note" &&
      item.kind !== "thinking"
    ) {
      stoppedCount += 1;
    }
  }

  // If a turn only has notes/compactions/todos/helpers and no tool calls, still report the count of rows.
  const stepCount = countedSteps > 0 ? countedSteps : singleRows.length;
  const stepRows = collapseReadRows(singleRows);

  let durationMs = turn.reply?.duration_ms ?? turn.error?.duration_ms;
  if (durationMs === undefined && turn.userItem) {
    const startMs = Date.parse(turn.userItem.ts);
    const endTs =
      turn.reply?.ts ??
      turn.error?.ts ??
      turn.stopped?.ts ??
      filteredRawSteps[filteredRawSteps.length - 1]?.ts;
    const endMs = endTs ? Date.parse(endTs) : Number.NaN;
    if (Number.isFinite(startMs) && Number.isFinite(endMs) && endMs >= startMs) {
      durationMs = endMs - startMs;
    }
  }

  const ended = Boolean(turn.reply || turn.error || turn.stopped);
  return {
    id: turn.id,
    ...(turn.assistantTurnIndex !== undefined
      ? { assistantTurnIndex: turn.assistantTurnIndex }
      : {}),
    ...(turn.userItem ? { userItem: turn.userItem } : {}),
    chatNotices: turn.chatNotices,
    rawStepItems: filteredRawSteps,
    stepRows,
    stepCount,
    refusedCount,
    failedCount,
    stoppedCount,
    ...(durationMs !== undefined ? { durationMs } : {}),
    ...(turn.reply ? { reply: turn.reply } : {}),
    ...(turn.error ? { error: turn.error } : {}),
    ...(turn.stopped ? { stopped: turn.stopped } : {}),
    // Only count a turn as in-progress when the session is busy AND the turn has a user message.
    inProgress: !ended && isLastTurn && sessionBusy && Boolean(turn.userItem),
  };
}

export interface BuildChatTurnsOptions {
  /** Whether the session is currently busy (running / awaiting approval / awaiting input). */
  busy?: boolean;
  /** Optional saved per-request thinking blocks loaded from GET /api/sessions/{id}/thinking. */
  thinking?: readonly SavedThinkingEntry[];
}

/**
 * Group a session's timeline into structured turns with one shared step list per turn.
 * Used by both the Web UI chat, VS Code panel, and PR 3B's Activity tab.
 */
export function buildChatTurns(
  events: readonly TimelineEntry[],
  options?: BuildChatTurnsOptions,
): ChatTurn[] {
  const merged = mergeEventsWithThinking(events, options?.thinking);
  return buildChatTurnsFromItems(buildTimeline(merged), options);
}

export function buildChatTurnsFromItems(
  items: readonly TimelineItem[],
  options?: BuildChatTurnsOptions,
): ChatTurn[] {
  const sessionBusy = options?.busy ?? true;
  type DraftTurn = {
    id: string;
    userItem?: Extract<TimelineItem, { kind: "user" }>;
    chatNotices: TimelineItem[];
    rawStepItems: TimelineItem[];
    attachedDecisionCallIds: Set<string>;
    attachedToolNames: Set<string>;
    reply?: Extract<TimelineItem, { kind: "assistant" }>;
    error?: Extract<TimelineItem, { kind: "error" }>;
    stopped?: Extract<TimelineItem, { kind: "stopped" }>;
    assistantTurnIndex?: number;
  };

  const drafts: DraftTurn[] = [];
  let current: DraftTurn | null = null;
  let assistantTurnCounter = 0;

  for (const item of items) {
    if (item.kind === "user") {
      current = {
        id: `turn-${item.id}`,
        userItem: item,
        chatNotices: [],
        rawStepItems: [],
        attachedDecisionCallIds: new Set(),
        attachedToolNames: new Set(),
      };
      drafts.push(current);
      continue;
    }

    // Events that arrive outside a user turn (e.g. Compact, ModelSwitched, PlanModeChanged,
    // ChecksNote after a finished answer) render as plain standalone lines — never as an
    // in-progress "Working" turn.
    if (!current) {
      drafts.push({
        id: `standalone-${item.id}`,
        chatNotices: [item],
        rawStepItems: [],
        attachedDecisionCallIds: new Set(),
        attachedToolNames: new Set(),
      });
      continue;
    }

    const turn = current;

    if (item.kind === "assistant") {
      assistantTurnCounter += 1;
      turn.reply = item;
      turn.assistantTurnIndex = assistantTurnCounter;
      current = null;
      continue;
    }
    if (item.kind === "error") {
      turn.error = item;
      current = null;
      continue;
    }
    if (item.kind === "stopped") {
      turn.stopped = item;
      current = null;
      continue;
    }
    if (MAIN_CHAT_NOTICE_KINDS.has(item.kind)) {
      turn.chatNotices.push(item);
      continue;
    }

    if (item.kind === "tool" || item.kind === "delegation") {
      if (item.decision) {
        if (item.tool_call_id) turn.attachedDecisionCallIds.add(item.tool_call_id);
        turn.attachedToolNames.add(item.kind === "delegation" ? "delegate_task" : item.tool_name);
      }
    }
    turn.rawStepItems.push(item);
  }

  return drafts.map((d, idx) => finalizeTurn(d, idx === drafts.length - 1, sessionBusy));
}

function formatWorkedDuration(ms: number): string {
  const safe = Math.max(0, ms);
  if (safe >= 60_000) {
    let mins = Math.floor(safe / 60_000);
    let secs = Math.round((safe % 60_000) / 1000);
    if (secs === 60) {
      mins += 1;
      secs = 0;
    }
    return secs === 0 ? `${mins}m` : `${mins}m ${secs}s`;
  }
  return formatDuration(safe);
}

function formatThinkingRowLabel(durationMs: number, partial?: boolean): string {
  const suffix = partial ? " (stopped)" : "";
  if (durationMs >= 60_000) {
    return `Thought for ${formatWorkedDuration(durationMs)}${suffix}`;
  }
  if (durationMs >= 1000) {
    return `Thought for ${Math.round(durationMs / 1000)}s${suffix}`;
  }
  if (durationMs > 0) {
    return `Thought for <1s${suffix}`;
  }
  return `Thought${suffix}`;
}

export function formatTurnStepSummary(turn: ChatTurn): string {
  const allThinking =
    turn.stepRows.length > 0 &&
    turn.stepRows.every((r) => r.kind === "single" && r.item.kind === "thinking");
  if (allThinking) {
    const totalThinkMs = turn.stepRows.reduce(
      (acc, r) =>
        r.kind === "single" && r.item.kind === "thinking" ? acc + r.item.durationMs : acc,
      0,
    );
    const anyPartial = turn.stepRows.some(
      (r) => r.kind === "single" && r.item.kind === "thinking" && Boolean(r.item.partial),
    );
    return formatThinkingRowLabel(totalThinkMs, anyPartial);
  }
  const parts: string[] = [];
  if (turn.durationMs !== undefined && turn.durationMs > 0) {
    parts.push(`Worked for ${formatWorkedDuration(turn.durationMs)}`);
  }
  parts.push(`${turn.stepCount} ${turn.stepCount === 1 ? "step" : "steps"}`);
  if (turn.refusedCount > 0) {
    parts.push(`${turn.refusedCount} refused`);
  }
  if (turn.failedCount > 0) {
    parts.push(`${turn.failedCount} failed`);
  }
  if (turn.stoppedCount > 0) {
    parts.push(`${turn.stoppedCount} stopped`);
  }
  return parts.join(" · ");
}
