import re

from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)

CHARS_PER_TOKEN = 4
DEFAULT_MAX_TOKENS = 120_000
DEFAULT_KEEP_RECENT = 8
MAX_DIGEST_CHARS = 6_000

PIN_KEYWORD = "!PIN"
PINNED_HEADER = "[PINNED MEMORY — NEVER COMPACT — READ BEFORE ANY ACTION]"
COMPACT_HEADER = "[Context compacted —"

# Matches lines like: "!PIN -> NEVER WRITE TO THE FOLDER" (optional leading "- ")
PIN_LINE_RE = re.compile(rf"(?i)^\s*(?:-\s*)?{re.escape(PIN_KEYWORD)}\s*->\s*(.+)$")


def estimate_tokens(messages: list[ModelMessage]) -> int:
    """Fast heuristic token estimate (~4 chars per token) across all message parts."""
    total_chars = 0
    for msg in messages:
        for part in msg.parts:
            if isinstance(part, (UserPromptPart, TextPart)):
                total_chars += len(str(part.content))
            elif isinstance(part, ToolCallPart):
                total_chars += len(part.tool_name) + len(str(part.args))
            elif isinstance(part, ToolReturnPart):
                total_chars += len(part.tool_name) + len(str(part.content))
    return total_chars // CHARS_PER_TOKEN


def extract_pinned_instructions(messages: list[ModelMessage]) -> list[str]:
    """Extract all verbatim directives following '!PIN ->' across the full session."""
    seen: set[str] = set()
    pinned: list[str] = []
    for msg in messages:
        for part in msg.parts:
            if not isinstance(part, (UserPromptPart, TextPart)):
                continue
            for line in str(part.content).splitlines():
                match = PIN_LINE_RE.match(line)
                if match:
                    directive = match.group(1).strip()
                    if directive and directive not in seen:
                        seen.add(directive)
                        pinned.append(directive)
    return pinned


def _summarize_middle(messages: list[ModelMessage]) -> str:
    """Compress older messages into a concise, deterministic step-by-step digest."""
    lines: list[str] = []
    for msg in messages:
        for part in msg.parts:
            if isinstance(part, UserPromptPart):
                snippet = str(part.content).strip().splitlines()[0][:160]
                lines.append(f"- [user] {snippet}")
            elif isinstance(part, ToolCallPart):
                args_str = str(part.args).replace("\n", " ")[:140]
                lines.append(f"- [call] {part.tool_name}({args_str})")
            elif isinstance(part, ToolReturnPart):
                first_line = (
                    str(part.content).strip().splitlines()[0][:140]
                    if part.content
                    else ""
                )
                lines.append(f"  -> [result:{part.tool_name}] {first_line}")
            elif isinstance(part, TextPart):
                snippet = (
                    part.content.strip().splitlines()[0][:160]
                    if part.content.strip()
                    else ""
                )
                if snippet:
                    lines.append(f"- [assistant] {snippet}")

    digest = "\n".join(lines)
    if len(digest) > MAX_DIGEST_CHARS:
        digest = "... [earlier steps omitted]\n" + digest[-MAX_DIGEST_CHARS:]
    return digest


def _extract_first_prompt(msg: ModelMessage) -> str:
    """Extract the original user goal from messages[0], stripping prior compaction wrappers."""
    chunks = [str(p.content) for p in msg.parts if isinstance(p, UserPromptPart)]
    raw = "\n".join(chunks).strip()
    if COMPACT_HEADER in raw:
        raw = raw.split(COMPACT_HEADER, 1)[0].strip()
    if raw.startswith(PINNED_HEADER):
        parts = raw.split("\n\n", 1)
        raw = parts[1].strip() if len(parts) > 1 else ""
    return raw


def compact_messages(
    messages: list[ModelMessage],
    *,
    keep_recent: int = DEFAULT_KEEP_RECENT,
) -> list[ModelMessage]:
    """Compact older turns while preserving pinned '!PIN ->' rules, goal, and recent tool pairs."""
    if len(messages) <= keep_recent + 2:
        return messages

    # Choose split_idx so messages[split_idx] is a ModelResponse (never an orphaned ToolReturnPart)
    split_idx = len(messages) - keep_recent
    while split_idx > 1 and not isinstance(messages[split_idx], ModelResponse):
        split_idx -= 1

    if split_idx <= 1:
        return messages

    pinned = extract_pinned_instructions(messages)
    original_goal = _extract_first_prompt(messages[0])
    digest = _summarize_middle(messages[1:split_idx])

    sections: list[str] = []
    if pinned:
        pinned_lines = "\n".join(f"- {PIN_KEYWORD} -> {rule}" for rule in pinned)
        sections.append(f"{PINNED_HEADER}\n{pinned_lines}")
    if original_goal:
        sections.append(original_goal)
    sections.append(
        f"{COMPACT_HEADER} summary of {split_idx - 1} earlier messages]\n{digest}"
    )

    compacted_head = ModelRequest(parts=[UserPromptPart(content="\n\n".join(sections))])
    return [compacted_head, *messages[split_idx:]]


def maybe_compact(
    messages: list[ModelMessage],
    *,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    keep_recent: int = DEFAULT_KEEP_RECENT,
) -> tuple[list[ModelMessage], bool]:
    """Compact messages if estimated tokens exceed max_tokens. Returns (messages, did_compact)."""
    if estimate_tokens(messages) <= max_tokens:
        return messages, False
    compacted = compact_messages(messages, keep_recent=keep_recent)
    return compacted, len(compacted) < len(messages)
