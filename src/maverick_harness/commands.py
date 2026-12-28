TUI_COMMANDS: tuple[tuple[str, str, str], ...] = (
    ("/help", "Show all commands with examples", "/help"),
    (
        "/status",
        "Show model, context usage, compactions, tokens, and trace path",
        "/status",
    ),
    ("/mcp", "Show configured MCP servers and their available tools", "/mcp"),
    ("/models", "List available installed/configured models", "/models"),
    (
        "/model",
        "List models or switch model while keeping history",
        "/model ollama:qwen3.5:4b",
    ),
    (
        "/agent",
        "Switch active persona (build, plan, explore, reviewer)",
        "/agent explore",
    ),
    ("/mode", "Switch permission mode", "/mode auto_edits"),
    (
        "/permissions",
        "View or remove always-allowed commands for this project",
        "/permissions",
    ),
    (
        "/plan",
        "Toggle plan mode lock on or off between turns",
        "/plan on",
    ),
    (
        "/queue",
        "Hold a message to run as the next turn after Mel finishes",
        "/queue run the linter next",
    ),
    (
        "/budget",
        "Inspect, set, raise, or turn off cost/token limits",
        "/budget +1",
    ),
    (
        "/verify",
        "Toggle or run verify-before-finishing (on, off, now, status)",
        "/verify now",
    ),
    (
        "/checks",
        "Toggle end-of-turn trace issue notes (on, off, status)",
        "/checks off",
    ),
    (
        "/todos",
        "Show or clear the session todo list (/todos, /todos clear)",
        "/todos",
    ),
    ("/compact", "Manually compact conversation history now", "/compact"),
    (
        "/sessions",
        "List saved terminal sessions for this folder",
        "/sessions",
    ),
    (
        "/resume",
        "Save current session and switch to another by number or id",
        "/resume 2",
    ),
    (
        "/clear",
        "Save current session and start a fresh one",
        "/clear",
    ),
    ("/exit", "Exit the session and print usage totals", "/exit"),
    ("/quit", "Alias for /exit", "/quit"),
)
