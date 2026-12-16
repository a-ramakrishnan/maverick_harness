import type { HarnessEvent, SessionInfo, TerminalSessionInfo, WorkspaceContext } from "../client";
import { applyEvent } from "@/lib/harness/session";
import type { TimelineEntry } from "@/lib/harness/timeline";
import { playScript, type Step } from "./script";

export const WORKSPACE_CONTEXT: WorkspaceContext = {
  workspace: "~/code/maverick_harness",
  instruction_files: [
    { name: "AGENTS.md", detected: true },
    { name: "MAVERICK.md", detected: true },
  ],
  skills: ["pytest-runner", "ruff-fix", "sql-migrations", "release-notes"],
};

const SONNET = "openrouter:anthropic/claude-sonnet-4.5";
const SOL = "openai:gpt-6.2-sol";
const TERRA = "openai:gpt-6.1-terra";

// ---- Session A: finished, shows every card type ----
const authTurn1: Step[] = [
  {
    kind: "tool",
    tool_name: "load_skill",
    args: { name: "pytest-runner" },
    output: "Loaded skill pytest-runner (.maverick/skills/pytest-runner/SKILL.md, 1.2k tokens)",
  },
  {
    kind: "tool",
    tool_name: "delegate_task",
    args: {
      agent: "explore",
      task: "Find where token expiry is computed and which tests depend on wall-clock time.",
    },
    output:
      "Token expiry is computed in `src/auth/middleware.py:refresh_token()` using `datetime.utcnow()` directly.\n\n- `tests/test_auth.py::test_refresh_token` compares against a second `utcnow()` call, so it fails whenever the two calls straddle a second boundary.\n- `tests/test_session.py` already injects a `Clock` fixture from `tests/conftest.py`; the auth tests do not use it.\n- No other module reads wall-clock time for expiry.",
  },
  {
    kind: "tool",
    tool_name: "read_file",
    args: { path: "src/auth/middleware.py", offset: 40, limit: 60 },
    output:
      "40  def refresh_token(token: Token) -> Token:\n41      now = datetime.utcnow()\n42      if token.expires_at - now < REFRESH_WINDOW:\n43          return issue_token(token.subject, now + TOKEN_TTL)\n44      return token",
  },
  {
    kind: "tool",
    tool_name: "grep_search",
    args: { pattern: "datetime\\.utcnow\\(", path: "src/" },
    output:
      "src/auth/middleware.py:41:    now = datetime.utcnow()\nsrc/auth/tokens.py:18:    issued_at = datetime.utcnow()\n2 matches in 2 files",
  },
  { kind: "compact" },
  {
    kind: "tool",
    tool_name: "edit_file",
    args: {
      path: "src/auth/middleware.py",
      old_string: "now = datetime.utcnow()",
      new_string: "now = clock.now()",
    },
    output:
      "Edited src/auth/middleware.py (1 replacement)\n\n⚠️ Diagnostics:\nsrc/auth/middleware.py:3:1 F401 `datetime.datetime` imported but unused\nsrc/auth/middleware.py:41:11 F821 undefined name `clock`",
  },
  {
    kind: "tool",
    tool_name: "edit_file",
    args: {
      path: "src/auth/middleware.py",
      old_string: "from datetime import datetime",
      new_string: "from maverick.clock import clock",
    },
    output: "Edited src/auth/middleware.py (1 replacement)",
  },
  {
    kind: "tool",
    tool_name: "run_bash",
    args: { command: "pytest -q tests/test_auth.py" },
    output:
      "..............                                                           [100%]\n14 passed in 0.82s",
  },
  {
    kind: "reply",
    text: "## Fixed: `test_refresh_token` flake\n\nThe test raced the wall clock. `refresh_token()` called `datetime.utcnow()` and the test compared against a second call, so it failed whenever the two straddled a second boundary.\n\n**What changed**\n\n- `src/auth/middleware.py` now reads time from the injectable `clock`\n- No files under `migrations/` were touched (pinned rule)\n\n```python\ndef refresh_token(token: Token) -> Token:\n    now = clock.now()\n    if token.expires_at - now < REFRESH_WINDOW:\n        return issue_token(token.subject, now + TOKEN_TTL)\n    return token\n```\n\n`pytest -q tests/test_auth.py` → **14 passed**.",
  },
];

const authTurn2: Step[] = [
  {
    kind: "tool",
    tool_name: "write_file",
    args: {
      path: "tests/test_auth_clock.py",
      content: "def test_refresh_under_clock_skew(frozen_clock): ...",
    },
    output: "Wrote tests/test_auth_clock.py (27 lines)",
  },
  {
    kind: "tool",
    tool_name: "run_bash",
    args: { command: "pytest -q" },
    output:
      "........................................................                 [100%]\n56 passed in 3.41s",
  },
  {
    kind: "reply",
    text: "Added `tests/test_auth_clock.py` with a regression test that freezes the clock 30 seconds ahead of the token's issue time.\n\n1. Token inside the refresh window is re-issued\n2. Token outside the window is returned unchanged\n\nFull suite: **56 passed**.",
  },
];

const authEvents: TimelineEntry[] = [
  ...playScript(
    {
      prompt:
        "test_refresh_token in tests/test_auth.py is flaky on CI. Find the cause and fix it.\n!PIN -> Never modify files under migrations/\n!PIN -> Run pytest -q before declaring a task done",
      agent_name: "build",
      model_spec: SONNET,
    },
    authTurn1,
    "2026-12-08T08:41:02.000Z",
  ),
  { event_type: "ModelSwitched", ts: "2026-12-08T08:44:10.000Z", model_spec: SOL },
  ...playScript(
    {
      prompt: "Also add a regression test for the clock skew case.",
      agent_name: "build",
      model_spec: SOL,
    },
    authTurn2,
    "2026-12-08T08:44:31.000Z",
  ),
];

// ---- Session B: mid-turn, keeps streaming after load ----
const rateEvents: TimelineEntry[] = [
  ...playScript(
    {
      prompt:
        "Add a token-bucket rate limiter to POST /api/ingest: 60 requests per minute per API key.\n!PIN -> Keep the public response schema unchanged",
      agent_name: "build",
      model_spec: SONNET,
    },
    [
      {
        kind: "tool",
        tool_name: "glob_files",
        args: { pattern: "src/api/**/*.py" },
        output:
          "src/api/__init__.py\nsrc/api/ingest.py\nsrc/api/deps.py\nsrc/api/errors.py\n4 files",
      },
      {
        kind: "tool",
        tool_name: "read_file",
        args: { path: "src/api/ingest.py" },
        output:
          '1  router = APIRouter(prefix="/api")\n2\n3  @router.post("/ingest")\n4  async def ingest(batch: Batch, key: ApiKey = Depends(require_key)):\n5      return await pipeline.submit(batch, owner=key.owner)',
      },
    ],
    "2026-12-08T09:21:40.000Z",
  ),
  {
    event_type: "ToolCallStarted",
    ts: "2026-12-08T09:21:53.000Z",
    tool_name: "grep_search",
    args: JSON.stringify({ pattern: "redis|RateLimit", path: "src/" }),
  },
];

export const rateResume: Step[] = [
  {
    kind: "finish",
    tool_name: "grep_search",
    output: "src/api/deps.py:7:from maverick.cache import redis_client\n1 match in 1 file",
  },
  {
    kind: "tool",
    tool_name: "read_file",
    args: { path: "src/api/deps.py" },
    output:
      "7  from maverick.cache import redis_client\n8\n9  async def require_key(request: Request) -> ApiKey: ...",
    ms: 2600,
  },
  {
    kind: "tool",
    tool_name: "delegate_task",
    args: {
      agent: "plan",
      task: "Propose where a token bucket should live so tests can inject a fake clock.",
    },
    output:
      "Put the bucket in `src/api/ratelimit.py` behind a `RateLimiter` protocol, and expose it as a FastAPI dependency in `deps.py`. Tests swap it with an in-memory limiter through `app.dependency_overrides`.",
    ms: 3200,
  },
  {
    kind: "tool",
    tool_name: "write_file",
    args: { path: "src/api/ratelimit.py", content: "class TokenBucket: ..." },
    output: "Wrote src/api/ratelimit.py (48 lines)",
  },
  {
    kind: "tool",
    tool_name: "edit_file",
    args: {
      path: "src/api/ingest.py",
      old_string: "key: ApiKey = Depends(require_key)",
      new_string: "key: ApiKey = Depends(require_key), _: None = Depends(rate_limit)",
    },
    output: "Edited src/api/ingest.py (1 replacement)",
  },
  {
    kind: "tool",
    tool_name: "run_bash",
    args: { command: "pytest -q tests/api" },
    output:
      ".........                                                                [100%]\n9 passed in 1.07s",
  },
  {
    kind: "reply",
    text: "`POST /api/ingest` is now limited to **60 requests per minute per API key**.\n\n- New `src/api/ratelimit.py` holds a `TokenBucket` backed by Redis\n- `ingest()` depends on `rate_limit`; over-limit calls get `429` with `Retry-After`\n- The response schema is unchanged (pinned rule)\n\n`pytest -q tests/api` → 9 passed.",
  },
];

// ---- Session C: waiting on an approval ----
export const SEED_CALL_ID = "seed-call-1";

const tomlEvents: TimelineEntry[] = [
  ...playScript(
    {
      prompt:
        "Migrate the config loader from INI to TOML and keep the old file working for one release.",
      agent_name: "build",
      model_spec: TERRA,
    },
    [
      {
        kind: "tool",
        tool_name: "read_file",
        args: { path: "src/config/loader.py" },
        output:
          "1  import configparser\n2\n3  def load(path: Path) -> Settings:\n4      parser = configparser.ConfigParser()\n5      parser.read(path)",
      },
      {
        kind: "tool",
        tool_name: "grep_search",
        args: { pattern: "maverick\\.ini", path: "." },
        output:
          'README.md:42:Copy `maverick.ini.example` to `maverick.ini`.\nsrc/config/loader.py:9:DEFAULT_PATH = Path("maverick.ini")\n2 matches in 2 files',
      },
    ],
    "2026-12-08T09:12:05.000Z",
  ),
  {
    event_type: "ApprovalRequired",
    ts: "2026-12-08T09:12:19.000Z",
    call_id: SEED_CALL_ID,
    tool_name: "run_bash",
    args: { command: "pip install tomli-w && pytest -q tests/test_config.py" },
    reason: "run_bash executes shell commands in the local sandbox and Auto-Approve is off.",
  },
];

export const tomlResume: Step[] = [
  {
    kind: "tool",
    tool_name: "run_bash",
    args: { command: "pip install tomli-w && pytest -q tests/test_config.py" },
    output:
      "Successfully installed tomli-w-1.2.0\n......                                                                   [100%]\n6 passed in 0.31s",
  },
  {
    kind: "tool",
    tool_name: "edit_file",
    args: {
      path: "src/config/loader.py",
      old_string: "parser = configparser.ConfigParser()",
      new_string: "data = tomllib.loads(path.read_text())",
    },
    output: "Edited src/config/loader.py (1 replacement)",
  },
  {
    kind: "reply",
    text: 'The loader now reads `maverick.toml` first and falls back to `maverick.ini` with a deprecation warning.\n\n```toml\n[engine]\nport = 8420\nsandbox = "local"\n```\n\n`tests/test_config.py` → 6 passed.',
  },
];

// ---- Session D: ended in a doom loop ----
const sameGrep: Step = {
  kind: "tool",
  tool_name: "grep_search",
  args: { pattern: "def retry_with_backoff", path: "src/" },
  output: "0 matches",
};

const reviewEvents: TimelineEntry[] = playScript(
  {
    prompt: "Review PR #214: does the new retry logic handle idempotency for POST requests?",
    agent_name: "reviewer",
    model_spec: SOL,
  },
  [
    {
      kind: "tool",
      tool_name: "read_file",
      args: { path: "src/http/retry.py" },
      output: "Error: file not found: src/http/retry.py",
    },
    sameGrep,
    sameGrep,
    sameGrep,
    {
      kind: "error",
      message: "doom_loop: identical grep_search call repeated 3 times, run aborted",
    },
  ],
  "2026-12-08T07:58:12.000Z",
);

// ---- Session E: a short read-only plan ----
const planEvents: TimelineEntry[] = playScript(
  {
    prompt: "Plan how to split the harness into core, tools and cli packages.",
    agent_name: "plan",
    model_spec: TERRA,
  },
  [
    {
      kind: "tool",
      tool_name: "glob_files",
      args: { pattern: "maverick_harness/**/*.py" },
      output:
        "maverick_harness/loop.py\nmaverick_harness/tools/fs.py\nmaverick_harness/tools/bash.py\nmaverick_harness/cli.py\nmaverick_harness/swarm.py\n… 23 files",
    },
    {
      kind: "reply",
      text: "### Proposed split\n\n| Package | Contents |\n| --- | --- |\n| `maverick-core` | ReAct loop, compaction, approvals |\n| `maverick-tools` | fs, bash, search, skills |\n| `maverick-cli` | `serve`, `swarm`, `eval` commands |\n\n1. Extract `tools/` first: it has no imports from the loop\n2. Move the loop behind a `Runner` protocol\n3. Leave `cli.py` importing both until the last step",
    },
  ],
  "2026-12-07T16:03:44.000Z",
);

function seed(
  session_id: string,
  title: string,
  agent_name: SessionInfo["agent_name"],
  model_spec: string,
  events: TimelineEntry[],
): { info: SessionInfo; events: TimelineEntry[] } {
  const base: SessionInfo = {
    session_id,
    title,
    agent_name,
    model_spec,
    sandbox: "local",
    auto_approve: false,
    status: "idle",
    turns: 0,
    input_tokens: 0,
    output_tokens: 0,
    cache_read_tokens: 0,
    requests: 0,
  };
  return { info: events.reduce(applyEvent, base), events };
}

export const SEED_SESSIONS = [
  seed("s-auth", "Fix flaky auth middleware test", "build", SONNET, authEvents),
  seed("s-rate", "Add rate limiter to /api/ingest", "build", SONNET, rateEvents),
  seed("s-toml", "Migrate config loader to TOML", "build", TERRA, tomlEvents),
  seed("s-review", "Review PR #214 retry logic", "reviewer", SOL, reviewEvents),
  seed("s-plan", "Plan: split harness into packages", "plan", TERRA, planEvents),
];

export const SEED_TERMINAL_SESSIONS: TerminalSessionInfo[] = [
  {
    session_id: "tui-1a2b3c4d",
    title: "Inspect flaky retry backoff in worker",
    agent_name: "build",
    model_spec: TERRA,
    workspace_root: WORKSPACE_CONTEXT.workspace,
    turns: 3,
    input_tokens: 4820,
    output_tokens: 910,
    cache_read_tokens: 1200,
    requests: 4,
    compactions: 0,
    created_at: "2026-12-16T08:10:00.000Z",
    updated_at: "2026-12-16T08:25:00.000Z",
    in_use: false,
  },
  {
    session_id: "tui-5e6f7a8b",
    title: "Profile startup latency in CLI",
    agent_name: "explore",
    model_spec: SONNET,
    workspace_root: WORKSPACE_CONTEXT.workspace,
    turns: 2,
    input_tokens: 3100,
    output_tokens: 640,
    cache_read_tokens: 800,
    requests: 2,
    compactions: 0,
    created_at: "2026-12-16T09:00:00.000Z",
    updated_at: "2026-12-16T09:12:00.000Z",
    in_use: true,
  },
];

/** Scripts that continue the seeded sessions which were left mid-turn. */
export const SEED_RESUMES: Record<string, { steps: Step[]; pendingCallId?: string }> = {
  "s-rate": { steps: rateResume },
  "s-toml": { steps: tomlResume, pendingCallId: SEED_CALL_ID },
};

const ENGINE_EVENTS = [
  "TurnStarted",
  "ToolCallStarted",
  "ToolCallFinished",
  "ApprovalRequired",
  "ContextCompacted",
  "AssistantReply",
  "RunError",
];
export const engineEvents = (events: TimelineEntry[]): HarnessEvent[] =>
  events.filter((ev): ev is HarnessEvent => ENGINE_EVENTS.includes(ev.event_type));

// ---- Saved traces ----
const renameEdit = (n: number): Step => ({
  kind: "tool",
  tool_name: "edit_file",
  args: { path: `src/models/model_${n}.py`, old_string: "user_id", new_string: "account_id" },
  output: `Edited src/models/model_${n}.py (3 replacements)`,
});

export const SEED_TRACES: { name: string; events: HarnessEvent[] }[] = [
  { name: "2026-12-08_fix-auth-flake.jsonl", events: engineEvents(authEvents) },
  { name: "2026-12-08_review-retry-logic.jsonl", events: engineEvents(reviewEvents) },
  {
    name: "2026-12-07_bulk-rename-user-id.jsonl",
    events: playScript(
      {
        prompt: "Rename user_id to account_id across src/models.",
        agent_name: "build",
        model_spec: SOL,
      },
      [
        {
          kind: "tool",
          tool_name: "grep_search",
          args: { pattern: "user_id", path: "src/models" },
          output: "214 matches in 31 files",
        },
        ...[1, 2, 3, 4, 5, 6, 7].map(renameEdit),
        { kind: "compact" },
        ...[8, 9, 10, 11, 12].map(renameEdit),
        { kind: "error", message: "max_steps_exceeded: stopped after 40 steps with 19 files left" },
      ],
      "2026-12-07T11:20:00.000Z",
    ),
  },
  {
    name: "2026-12-06_cleanup-tmp.jsonl",
    events: [
      ...playScript(
        { prompt: "Free up disk space in the workspace.", agent_name: "build", model_spec: TERRA },
        [
          {
            kind: "tool",
            tool_name: "run_bash",
            args: { command: "du -sh * | sort -h | tail -5" },
            output: "1.1G  .venv\n2.3G  data\n4.8G  .cache",
          },
        ],
        "2026-12-06T14:02:00.000Z",
      ),
      {
        event_type: "ApprovalRequired",
        ts: "2026-12-06T14:02:09.000Z",
        call_id: "call-rm",
        tool_name: "run_bash",
        args: { command: "rm -rf data .cache" },
        reason: "run_bash executes shell commands in the local sandbox and Auto-Approve is off.",
      },
      {
        event_type: "RunError",
        ts: "2026-12-06T14:02:31.000Z",
        message: "policy_refusal: user denied run_bash",
        input_tokens: 0,
        output_tokens: 0,
        cache_read_tokens: 0,
        requests: 0,
      },
    ],
  },
  {
    name: "2026-12-05_import-crash.jsonl",
    events: playScript(
      {
        prompt: "Run the nightly import and summarise failures.",
        agent_name: "build",
        model_spec: SONNET,
      },
      [
        {
          kind: "tool",
          tool_name: "load_skill",
          args: { name: "sql-migrations" },
          output: "Loaded skill sql-migrations",
        },
        {
          kind: "tool",
          tool_name: "run_bash",
          args: { command: "python -m maverick.jobs.import --nightly" },
          output:
            'Traceback (most recent call last):\n  File "jobs/import.py", line 88, in main\nConnectionResetError: [Errno 104] Connection reset by peer',
        },
        { kind: "error", message: "runtime_error: provider returned 502 after 3 retries" },
      ],
      "2026-12-05T02:00:00.000Z",
    ),
  },
];
