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
    ("/compact", "Manually compact conversation history now", "/compact"),
    ("/clear", "Clear conversation history and session counters", "/clear"),
    ("/exit", "Exit the session and print usage totals", "/exit"),
    ("/quit", "Alias for /exit", "/quit"),
)
