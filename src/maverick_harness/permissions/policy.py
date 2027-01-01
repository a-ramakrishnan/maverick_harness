import os
import re
import shlex
from collections.abc import Sequence
from pathlib import Path, PurePosixPath
from typing import Any, Literal, cast

from maverick_harness.permissions.evaluators import (
    Decision,
    NamedPolicyEvaluator,
    PermissionMode,
    PolicyContext,
    PolicyEvaluatorFn,
    PolicyResult,
    apply_evaluators,
    freeze_args,
    load_entry_point_evaluators,
    load_policy_files,
)
from maverick_harness.permissions.project_commands import (
    ProjectCommandStore,
    SandboxKind,
    is_always_allow_eligible,
    normalize_cwd_rel,
    resolve_project_root,
)
from maverick_harness.permissions.provenance import (
    ProvenanceCheckSetting,
    ProvenanceTracker,
    format_provenance_reason,
    normalize_provenance_check,
)
from maverick_harness.permissions.readonly_commands import (
    classify_read_only_command,
    load_read_only_commands_setting,
)
from maverick_harness.permissions.risk import (
    BUILTIN_TOOL_RISK,
    DEFAULT_UNKNOWN_RISK,
    RiskClass,
    ToolRiskRegistry,
)

VALID_PERMISSION_MODES: frozenset[str] = frozenset(
    {"supervised", "auto_edits", "full_access"}
)

# F232: one session-level web-access choice covers both searching and opening pages.
WEB_ACCESS_TOOLS: frozenset[str] = frozenset({"web_fetch", "web_search"})

# Higher rank = stricter permission mode (used by M8 tighten-only worker enforcement).
PERMISSION_MODE_STRICTNESS: dict[PermissionMode, int] = {
    "full_access": 0,
    "auto_edits": 1,
    "supervised": 2,
}


def normalize_permission_mode(value: str | None) -> PermissionMode:
    """Validate and return a PermissionMode, falling back to 'supervised' if None."""
    if value is None:
        return "supervised"
    if value in VALID_PERMISSION_MODES:
        return cast(PermissionMode, value)
    raise ValueError(
        f"Unknown permission_mode '{value}'. Expected one of: supervised, auto_edits, full_access."
    )


def tighten_permission_mode(
    session_mode: PermissionMode,
    requested_mode: PermissionMode | None,
    *,
    worker_name: str | None = None,
) -> tuple[PermissionMode, str | None]:
    """Apply a worker's requested permission mode only when stricter than ``session_mode``.

    Returns ``(effective_mode, warning_or_none)``. A worker can tighten
    (e.g. ``full_access -> auto_edits -> supervised``), never loosen; requesting
    a looser mode keeps ``session_mode`` and returns a warning message.
    """
    if requested_mode is None:
        return session_mode, None
    req_rank = PERMISSION_MODE_STRICTNESS[requested_mode]
    sess_rank = PERMISSION_MODE_STRICTNESS[session_mode]
    if req_rank >= sess_rank:
        return requested_mode, None
    who = f"Worker '{worker_name}'" if worker_name else "Worker"
    return (
        session_mode,
        (
            f"{who} requested looser permission mode '{requested_mode}' than session mode "
            f"'{session_mode}'; keeping '{session_mode}'."
        ),
    )


READ_ONLY_TOOL_NAMES: set[str] = {
    name for name, risk in BUILTIN_TOOL_RISK.items() if risk is RiskClass.READ
}

EDIT_TOOL_NAMES: set[str] = {
    name for name, risk in BUILTIN_TOOL_RISK.items() if risk is RiskClass.WRITE_LOCAL
}

HARD_FLOOR_WRITE_TOOLS: frozenset[str] = frozenset({"write_file", "edit_file"})

# Protected paths that trigger a hard-floor approval prompt in every mode (even full_access).
HARD_FLOOR_PROTECTED_DIRS: tuple[str, ...] = (
    ".maverick",
    ".git",
)
HARD_FLOOR_PROTECTED_FILENAMES: tuple[str, ...] = (
    "AGENTS.md",
    "MAVERICK.md",
    "CLAUDE.md",
)
HARD_FLOOR_PROTECTED_PREFIXES: tuple[str, ...] = (".env",)
HARD_FLOOR_PROTECTED_PATHS: tuple[str, ...] = (
    ".maverick/**",
    ".git/**",
    "AGENTS.md",
    "MAVERICK.md",
    "CLAUDE.md",
    ".env*",
)

_PROTECTED_DIRS_LOWER: frozenset[str] = frozenset(
    d.lower() for d in HARD_FLOOR_PROTECTED_DIRS
)
_PROTECTED_FILENAMES_LOWER: frozenset[str] = frozenset(
    f.lower() for f in HARD_FLOOR_PROTECTED_FILENAMES
)
_PROTECTED_PREFIXES_LOWER: tuple[str, ...] = tuple(
    p.lower() for p in HARD_FLOOR_PROTECTED_PREFIXES
)

_BASH_HARD_FLOOR_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(r"(?:^|[\s'\"`=<>/:;(|&])\.maverick[/\\]", re.IGNORECASE),
        "Hard floor: shell command references .maverick/",
    ),
    (
        re.compile(r"(?:^|[\s'\"`=<>/:;(|&])\.git[/\\]", re.IGNORECASE),
        "Hard floor: shell command references .git/",
    ),
)


def _match_protected_parts(parts: tuple[str, ...], display_path: str) -> str | None:
    if not parts:
        return None
    for part in parts:
        lower = part.lower()
        if lower == ".maverick":
            return f"Hard floor: edits Mel's config ({display_path})"
        if lower == ".git":
            return f"Hard floor: edits git internals ({display_path})"
        if lower in _PROTECTED_DIRS_LOWER:
            return f"Hard floor: edits protected directory '{part}' ({display_path})"
    basename_lower = parts[-1].lower()
    if basename_lower in _PROTECTED_FILENAMES_LOWER:
        return f"Hard floor: edits agent instructions ({display_path})"
    if any(basename_lower.startswith(pref) for pref in _PROTECTED_PREFIXES_LOWER):
        return f"Hard floor: edits environment file ({display_path})"
    return None


def _workspace_variants(workspace_root: Path | None) -> tuple[Path, ...]:
    """Return unique candidate workspace roots (raw and resolved), longest path first."""
    if workspace_root is None:
        return ()
    variants: list[Path] = []
    for candidate in (workspace_root.resolve(), workspace_root):
        if candidate not in variants:
            variants.append(candidate)
    variants.sort(key=lambda p: len(p.as_posix()), reverse=True)
    return tuple(variants)


def _check_write_path_hard_floor(
    raw_path: str, workspace_root: Path | None
) -> str | None:
    cleaned = raw_path.strip()
    if not cleaned:
        return None

    ws_variants = _workspace_variants(workspace_root)

    # 1. Check normalized path as written (catches ./ and .. tricks before filesystem resolution).
    #    If the path is absolute and inside the workspace (e.g. a worktree under
    #    ~/.maverick/worktrees/<sid>/), inspect only the part inside the workspace.
    posix_str = cleaned.replace("\\", "/")
    norm = os.path.normpath(posix_str)
    norm_pure = PurePosixPath(norm)
    norm_to_check = norm_pure
    if norm_pure.is_absolute() and ws_variants:
        for ws in ws_variants:
            ws_pure = PurePosixPath(os.path.normpath(ws.as_posix()))
            if norm_pure == ws_pure or norm_pure.is_relative_to(ws_pure):
                norm_to_check = norm_pure.relative_to(ws_pure)
                break
    norm_parts = tuple(
        part for part in norm_to_check.parts if part not in {"", ".", "/"}
    )
    reason = _match_protected_parts(norm_parts, cleaned)
    if reason is not None:
        return reason

    # 2. Check resolved path against workspace_root (catches symlinks pointing into protected paths).
    if workspace_root is not None:
        try:
            ws_resolved = workspace_root.resolve()
            candidate = Path(cleaned)
            if not candidate.is_absolute():
                candidate = ws_resolved / cleaned
            resolved = candidate.resolve()
            if resolved.is_relative_to(ws_resolved):
                rel_parts = resolved.relative_to(ws_resolved).parts
            else:
                rel_parts = resolved.parts
            reason = _match_protected_parts(rel_parts, cleaned)
            if reason is not None:
                return reason
        except OSError:
            pass
    return None


def _strip_workspace_prefix_from_command(
    command: str, workspace_root: Path | None
) -> str:
    """Replace occurrences of workspace_root in a shell command with '.' before floor matching."""
    ws_variants = _workspace_variants(workspace_root)
    if not ws_variants:
        return command
    scrubbed = command
    for ws in ws_variants:
        ws_str = ws.as_posix().rstrip("/")
        if not ws_str:
            continue
        # Only match the workspace path at a path/shell boundary so a sibling
        # directory like <ws>_other doesn't get stripped.
        scrubbed = re.sub(
            re.escape(ws_str) + r"(?=$|[/\\\s'\"`;|&<>])",
            ".",
            scrubbed,
        )
    return scrubbed


_GIT_EXCL_PATH_PREDICATES: frozenset[str] = frozenset(
    {"-path", "-ipath", "-wholename", "-iwholename"}
)

_GIT_EXCL_UNSAFE_SHELL_CHARS: frozenset[str] = frozenset(
    {"$", "`", ";", "|", "&", ">", "<", "(", ")", "{", "}", "\n", "\r", "\0", "\\"}
)


def _is_safe_git_exclusion_value(val: str) -> bool:
    """Return True only when an exclusion value contains no shell syntax (F132)."""
    if not val:
        return False
    return not any(ch in _GIT_EXCL_UNSAFE_SHELL_CHARS for ch in val)


def _strip_git_exclusions_from_command(command: str) -> str:
    """Remove ``.git/`` ONLY where it appears as a safe exclusion pattern (F132).

    Ignores:
    - ``! -path <pat>`` / ``-not -path <pat>`` (and ``-ipath``, ``-wholename``, ``-iwholename``)
    - ``--exclude=<pat>`` / ``--exclude <pat>`` / ``--exclude-dir=<pat>`` / ``--exclude-dir <pat>``

    If the exclusion value contains ``$``, backticks, or other shell syntax, or the
    command cannot be tokenized cleanly, it is NOT stripped (fail closed -> hard floor).
    """
    try:
        tokens = shlex.split(command)
    except ValueError:
        return command
    kept: list[str] = []
    i = 0
    n = len(tokens)
    while i < n:
        tok = tokens[i]
        # `! -path '*/.git/*'` or `-not -path '*/.git/*'`
        if (
            tok in {"!", "-not"}
            and i + 2 < n
            and tokens[i + 1] in _GIT_EXCL_PATH_PREDICATES
            and _is_safe_git_exclusion_value(tokens[i + 2])
        ):
            i += 3
            continue
        # `--exclude=.git/*`, `--exclude-dir=.git`
        if tok.startswith(("--exclude=", "--exclude-dir=")):
            val = tok.split("=", 1)[1]
            if _is_safe_git_exclusion_value(val):
                i += 1
                continue
        # `--exclude .git/*`, `--exclude-dir .git`
        if (
            tok in {"--exclude", "--exclude-dir"}
            and i + 1 < n
            and _is_safe_git_exclusion_value(tokens[i + 1])
        ):
            i += 2
            continue
        kept.append(tok)
        i += 1
    return " ".join(kept)


def check_hard_floor(
    tool_name: str,
    args: dict[str, Any],
    *,
    workspace_root: Path | None = None,
    risk_registry: ToolRiskRegistry | None = None,
) -> str | None:
    """Return a hard-floor reason string if this tool call must always ask, else None."""
    if risk_registry is not None and risk_registry.is_always_ask(tool_name):
        return f"Hard floor: tool '{tool_name}' is marked always_ask."

    if tool_name in HARD_FLOOR_WRITE_TOOLS:
        path_val = args.get("path")
        if isinstance(path_val, str):
            return _check_write_path_hard_floor(path_val, workspace_root)

    if tool_name == "run_bash":
        command = _strip_workspace_prefix_from_command(
            str(args.get("command", "")), workspace_root
        )
        command_no_git_excl = _strip_git_exclusions_from_command(command)
        for pattern, label in _BASH_HARD_FLOOR_PATTERNS:
            target_text = command_no_git_excl if ".git/" in label else command
            if pattern.search(target_text):
                return label

    return None


# Defense-in-depth denylist only. Pattern matching cannot stop every dangerous
# shell command; real protection comes from interactive approvals and Docker.
ALWAYS_DENY_BASH_PATTERNS = [
    (
        re.compile(r"\b(?:mkfs|shutdown|reboot)\b|\bdd\s+if="),
        "destructive system command",
    ),
    (re.compile(r":\(\)\s*\{\s*:\|:&\s*\};:"), "fork bomb"),
]

HOST_ONLY_DENY_BASH_PATTERNS = [
    (re.compile(r"\bsudo\b"), "privilege escalation via sudo"),
    (
        re.compile(r"(curl|wget)\b.*\|\s*(sh|bash|zsh)\b"),
        "piping remote script directly into shell",
    ),
]

_SHELL_SPLIT_RE = re.compile(r"(?:&&|\|\||[;\n|])")
_DANGEROUS_RM_TARGETS = frozenset(
    {
        "/",
        "/*",
        "~",
        "~/",
        "~/*",
        "$HOME",
        "${HOME}",
        "$HOME/",
        "${HOME}/",
        ".",
        "..",
        "*",
    }
)


def _has_destructive_rm(command: str) -> bool:
    """Detect recursive+force rm targeting root, home, or wildcard paths regardless of flag order."""
    for segment in _SHELL_SPLIT_RE.split(command):
        segment = segment.strip()
        if not segment:
            continue
        try:
            tokens = shlex.split(segment)
        except ValueError:
            tokens = segment.split()
        if not tokens:
            continue

        # Skip leading env assignments or command/sudo wrappers
        idx = 0
        while idx < len(tokens) and (
            tokens[idx] in {"sudo", "command", "env"} or "=" in tokens[idx]
        ):
            idx += 1
        if idx >= len(tokens):
            continue

        cmd = tokens[idx].rsplit("/", 1)[-1]
        if cmd != "rm":
            continue

        has_recursive = False
        has_force = False
        targets: list[str] = []
        end_of_flags = False

        for tok in tokens[idx + 1 :]:
            if end_of_flags:
                targets.append(tok)
                continue
            if tok == "--":
                end_of_flags = True
                continue
            if tok.startswith("--"):
                if tok == "--recursive":
                    has_recursive = True
                elif tok == "--force":
                    has_force = True
            elif tok.startswith("-") and len(tok) > 1:
                flags = tok[1:]
                if "r" in flags or "R" in flags:
                    has_recursive = True
                if "f" in flags:
                    has_force = True
            else:
                targets.append(tok)

        if has_recursive and has_force:
            for target in targets:
                norm = (
                    target.rstrip("/")
                    if target not in {"/", "~/", "$HOME/", "${HOME}/"}
                    else target
                )
                if target in _DANGEROUS_RM_TARGETS or norm in _DANGEROUS_RM_TARGETS:
                    return True
    return False


class PermissionPolicy:
    """Evaluates whether a tool call should be auto-allowed, prompted, or denied.

    Decision order:
    1. Hard denies (always blocked, even in ``full_access`` mode).
    2. Hard floors (always ask in every mode, including ``full_access``, and
       never bypassed by ``allowed_tools``).
    3. ``RiskClass.READ`` tools (auto-allowed).
    4. Per-tool session allowances (``allowed_tools``).
    5. Mode table by :class:`RiskClass`:
       - ``supervised``: ask for ``write_local``, ``exec``, ``egress``, and ``external``.
       - ``auto_edits``: auto-allow ``write_local``; ask for ``exec``, ``egress``, and ``external``.
       - ``full_access``: auto-allow all classes (after hard denies and hard floors).
    """

    def __init__(
        self,
        *,
        mode: PermissionMode | None = None,
        auto_approve: bool = False,
        container_mode: bool = False,
        sandbox_type: SandboxKind = "local",
        read_only_tools: set[str] | None = None,
        edit_tools: set[str] | None = None,
        allowed_tools: set[str] | None = None,
        risk_registry: ToolRiskRegistry | None = None,
        workspace_root: Path | None = None,
        evaluators: Sequence[NamedPolicyEvaluator | tuple[str, PolicyEvaluatorFn]]
        | None = None,
        warnings: Sequence[str] | None = None,
        provenance_check: ProvenanceCheckSetting | str | None = "default",
        provenance_tracker: ProvenanceTracker | None = None,
        project_command_store: ProjectCommandStore | None = None,
        allow_project_commands: bool = True,
        auto_allow_read_only_commands: bool = True,
        plan_mode: bool = False,
        pre_plan_mode: PermissionMode | None = None,
    ) -> None:
        if mode is not None:
            self.mode: PermissionMode = normalize_permission_mode(mode)
        else:
            self.mode = "full_access" if auto_approve else "supervised"
        self.container_mode = container_mode
        self.sandbox_type: SandboxKind = (
            "docker" if sandbox_type == "docker" else "local"
        )
        self._has_custom_read_only_tools = read_only_tools is not None
        self._has_custom_edit_tools = edit_tools is not None
        self.read_only_tools = (
            set(read_only_tools)
            if read_only_tools is not None
            else set(READ_ONLY_TOOL_NAMES)
        )
        self.edit_tools = (
            set(edit_tools) if edit_tools is not None else set(EDIT_TOOL_NAMES)
        )
        self.allowed_tools: set[str] = (
            set(allowed_tools) if allowed_tools is not None else set()
        )
        self.risk_registry: ToolRiskRegistry = (
            risk_registry if risk_registry is not None else ToolRiskRegistry()
        )
        self.workspace_root: Path | None = (
            workspace_root.resolve() if workspace_root is not None else None
        )
        self._evaluators: list[NamedPolicyEvaluator] = []
        if evaluators:
            for item in evaluators:
                if isinstance(item, NamedPolicyEvaluator):
                    self._evaluators.append(item)
                else:
                    ev_name, ev_fn = item
                    self.add_evaluator(ev_name, ev_fn)
        self.warnings: list[str] = list(warnings) if warnings else []
        self.provenance_check: ProvenanceCheckSetting = normalize_provenance_check(
            provenance_check
        )
        self.provenance_tracker: ProvenanceTracker | None = provenance_tracker
        self.project_command_store: ProjectCommandStore | None = project_command_store
        self.allow_project_commands: bool = allow_project_commands
        self.auto_allow_read_only_commands: bool = auto_allow_read_only_commands
        # In-memory only (never saved, cleared on restart): allows safe git status/diff/log/show
        # in this chat only once the user clicks "Allow Git viewing commands in this session".
        self.allow_git_viewing_session: bool = False
        self.plan_mode: bool = plan_mode
        self.plan_mode_source: Literal["model", "user"] | None = (
            "user" if plan_mode else None
        )
        self.pre_plan_mode: PermissionMode | None = pre_plan_mode

    def enter_plan_mode(self, *, source: Literal["model", "user"] = "model") -> bool:
        """Activate the M39 plan-mode lock without altering the underlying permission mode."""
        if self.plan_mode:
            return False
        self.plan_mode = True
        self.plan_mode_source = source
        return True

    def exit_plan_mode(self, decision: str = "approve") -> PermissionMode:
        """Leave plan mode, keeping the current permission mode (or raising supervised to auto_edits)."""
        self.plan_mode = False
        self.plan_mode_source = None
        self.pre_plan_mode = None
        if decision == "approve_auto_edits" and self.mode == "supervised":
            self.mode = "auto_edits"
        return self.mode

    @property
    def evaluators(self) -> tuple[NamedPolicyEvaluator, ...]:
        """Read-only tuple of active policy evaluators."""
        return tuple(self._evaluators)

    def add_evaluator(
        self,
        name: str,
        fn: PolicyEvaluatorFn,
        *,
        origin: str = "python",
        detail: str = "",
    ) -> None:
        """Attach a stricter-only policy evaluator callable to this policy."""
        clean_name = name.strip()
        if not clean_name:
            raise ValueError("Evaluator name must be a non-empty string.")
        self._evaluators.append(
            NamedPolicyEvaluator(name=clean_name, fn=fn, origin=origin, detail=detail)
        )

    def classify(self, tool_name: str) -> RiskClass:
        """Return the :class:`RiskClass` for ``tool_name`` (failing closed to ``external``)."""
        builtin = BUILTIN_TOOL_RISK.get(tool_name)
        if builtin is not None:
            return builtin
        if tool_name in self.risk_registry.custom_entries:
            return self.risk_registry.classify(tool_name)
        if self._has_custom_read_only_tools and tool_name in self.read_only_tools:
            return RiskClass.READ
        if self._has_custom_edit_tools and tool_name in self.edit_tools:
            return RiskClass.WRITE_LOCAL
        return DEFAULT_UNKNOWN_RISK

    def hard_floor_reason(self, tool_name: str, args: dict[str, Any]) -> str | None:
        """Return the hard-floor reason if ``(tool_name, args)`` must always ask, else None."""
        return check_hard_floor(
            tool_name,
            args,
            workspace_root=self.workspace_root,
            risk_registry=self.risk_registry,
        )

    @property
    def auto_approve(self) -> bool:
        """Backward-compatible boolean view: True iff mode is ``full_access``."""
        return self.mode == "full_access"

    @auto_approve.setter
    def auto_approve(self, value: bool) -> None:
        self.mode = "full_access" if value else "supervised"

    def is_provenance_active(self) -> bool:
        """Return True when the M11 provenance guard is active for the current mode and setting."""
        if self.provenance_check == "off":
            return False
        if self.provenance_check == "always":
            return True
        return self.mode in {"supervised", "auto_edits"}

    def _evaluate_builtin(
        self,
        tool_name: str,
        args: dict[str, Any],
        *,
        allow_project_commands: bool | None = None,
    ) -> PolicyResult:
        risk = self.classify(tool_name)

        # 1. Hard deny checks run FIRST (defense-in-depth, even in full_access mode)
        if tool_name == "run_bash":
            command = str(args.get("command", ""))
            if _has_destructive_rm(command):
                return PolicyResult(
                    decision=Decision.DENY,
                    reason="Blocked dangerous shell command (destructive recursive rm).",
                    risk_class=risk,
                    source="hard_deny",
                    once_only=False,
                )
            patterns = (
                ALWAYS_DENY_BASH_PATTERNS
                if self.container_mode
                else [*ALWAYS_DENY_BASH_PATTERNS, *HOST_ONLY_DENY_BASH_PATTERNS]
            )
            for pattern, label in patterns:
                if pattern.search(command):
                    return PolicyResult(
                        decision=Decision.DENY,
                        reason=f"Blocked dangerous shell command ({label}).",
                        risk_class=risk,
                        source="hard_deny",
                        once_only=False,
                    )

        # 2. Hard floors run BEFORE provenance, read-allow, allowed_tools, and mode checks
        floor_reason = self.hard_floor_reason(tool_name, args)
        if floor_reason is not None:
            return PolicyResult(
                decision=Decision.ASK,
                reason=floor_reason,
                risk_class=risk,
                source="hard_floor",
                once_only=True,
            )

        # 2b. Provenance guard (M11): ask before executing unreviewed agent-written files,
        # running AFTER hard floors and BEFORE session allowances / mode table.
        # Approved files only skip the provenance question; normal mode / allowed_tools
        # rules still govern the rest of the command (including redirections).
        if (
            tool_name == "run_bash"
            and self.provenance_tracker is not None
            and self.is_provenance_active()
        ):
            command = str(args.get("command", ""))
            workdir = str(args.get("workdir", "."))
            unreviewed, _approved_names, _is_single_simple = (
                self.provenance_tracker.check_bash_command(command, workdir=workdir)
            )
            if unreviewed:
                return PolicyResult(
                    decision=Decision.ASK,
                    reason=format_provenance_reason(unreviewed),
                    risk_class=risk,
                    source="provenance",
                    once_only=True,
                    provenance_matches=tuple(unreviewed),
                )

        # 2c. Plan mode lock (M39): while planning, refuse all file writes, require
        # approval every time for shell commands (even in full_access) and MCP tools,
        # and allow built-in read-only tools.
        if self.plan_mode:
            if risk is RiskClass.WRITE_LOCAL:
                return PolicyResult(
                    decision=Decision.DENY,
                    reason=(
                        f"Blocked in plan mode: '{tool_name}' cannot edit files while planning. "
                        "Call exit_plan_mode(plan=...) when your plan is ready for approval."
                    ),
                    risk_class=risk,
                    source="plan_mode",
                    once_only=False,
                )
            if tool_name == "run_bash":
                return PolicyResult(
                    decision=Decision.ASK,
                    reason=(
                        "Plan mode: shell commands require approval every time while planning."
                    ),
                    risk_class=risk,
                    source="plan_mode",
                    once_only=True,
                )
            if tool_name not in BUILTIN_TOOL_RISK:
                return PolicyResult(
                    decision=Decision.ASK,
                    reason=(
                        f"Plan mode: MCP/external tool '{tool_name}' requires approval "
                        "every time while planning."
                    ),
                    risk_class=risk,
                    source="plan_mode",
                    once_only=True,
                )

        # 3. Allow read-class tools
        if risk is RiskClass.READ:
            return PolicyResult(
                decision=Decision.ALLOW,
                reason=f"Risk class '{risk.value}': read-only tool.",
                risk_class=risk,
                source="read",
                once_only=False,
            )

        # 4. Per-tool session allowances
        if tool_name in self.allowed_tools:
            return PolicyResult(
                decision=Decision.ALLOW,
                reason=f"Risk class '{risk.value}': allowed for this session.",
                risk_class=risk,
                source="allowed_tools",
                once_only=False,
            )

        # 4b. Per-project allowed shell commands (M49 PR 1):
        # Runs after hard denies, hard floors, provenance, and plan mode, and before
        # the normal mode table. Policy evaluators still run afterwards and can tighten.
        use_project_cmds = (
            self.allow_project_commands
            if allow_project_commands is None
            else (self.allow_project_commands and allow_project_commands)
        )
        if (
            tool_name == "run_bash"
            and use_project_cmds
            and self.project_command_store is not None
            and self.workspace_root is not None
        ):
            command = str(args.get("command", ""))
            workdir = str(args.get("workdir", "."))
            cwd_rel = normalize_cwd_rel(self.workspace_root, workdir)
            sandbox_kind: SandboxKind = self.sandbox_type
            if cwd_rel is not None and is_always_allow_eligible(command)[0]:
                matched_entry, store_warn = self.project_command_store.find_match(
                    project_root=self.workspace_root,
                    command=command,
                    cwd_rel=cwd_rel,
                    sandbox_type=sandbox_kind,
                )
                if store_warn and store_warn not in self.warnings:
                    self.warnings.append(store_warn)
                if matched_entry is not None:
                    # Cross-chat provenance check: if ANY chat in this project modified a file
                    # this command runs (and that exact hash isn't approved anywhere), ask once.
                    if (
                        self.provenance_tracker is not None
                        and self.is_provenance_active()
                    ):
                        project_root = resolve_project_root(self.workspace_root)
                        cross_matches = (
                            self.provenance_tracker.check_bash_command_project_wide(
                                command,
                                workdir=workdir,
                                project_root=project_root,
                            )
                        )
                        if cross_matches:
                            return PolicyResult(
                                decision=Decision.ASK,
                                reason=format_provenance_reason(cross_matches),
                                risk_class=risk,
                                source="provenance",
                                once_only=True,
                                provenance_matches=tuple(cross_matches),
                            )
                    return PolicyResult(
                        decision=Decision.ALLOW,
                        reason="Allowed for this project",
                        risk_class=risk,
                        source="project_allowlist",
                        once_only=False,
                    )

        # 4c. Strict read-only shell command rule (M49 Phase 4 / F134) and
        # session-scoped Git viewing allowance (PR #134 review):
        # Runs after hard denies, hard floors, provenance, plan mode, and project allowlist,
        # and before the default mode table. Ignored for unattended runs, evals, swarm, and
        # read-only helpers (when use_project_cmds is False). Policy evaluators still tighten.
        if (
            tool_name == "run_bash"
            and use_project_cmds
            and self.workspace_root is not None
            and (self.auto_allow_read_only_commands or self.allow_git_viewing_session)
        ):
            command = str(args.get("command", ""))
            workdir = str(args.get("workdir", "."))
            ro_cls = classify_read_only_command(
                command,
                workspace_root=self.workspace_root,
                workdir=workdir,
            )
            if ro_cls.allowed:
                if ro_cls.has_git:
                    if self.allow_git_viewing_session:
                        return PolicyResult(
                            decision=Decision.ALLOW,
                            reason="Allowed Git viewing command for this session",
                            risk_class=risk,
                            source="git_viewing_session",
                            once_only=False,
                        )
                elif self.auto_allow_read_only_commands:
                    return PolicyResult(
                        decision=Decision.ALLOW,
                        reason="Read-only command",
                        risk_class=risk,
                        source="read_only_command",
                        once_only=False,
                    )

        # 5. Mode table by risk class
        if self.mode == "full_access":
            return PolicyResult(
                decision=Decision.ALLOW,
                reason=f"Risk class '{risk.value}': auto-approved in 'full_access' mode.",
                risk_class=risk,
                source="mode",
                once_only=False,
            )
        if self.mode == "auto_edits" and risk is RiskClass.WRITE_LOCAL:
            return PolicyResult(
                decision=Decision.ALLOW,
                reason=f"Risk class '{risk.value}': auto-approved in 'auto_edits' mode.",
                risk_class=risk,
                source="mode",
                once_only=False,
            )
        return PolicyResult(
            decision=Decision.ASK,
            reason=f"Risk class '{risk.value}': tool '{tool_name}' requires approval in '{self.mode}' mode.",
            risk_class=risk,
            source="mode",
            once_only=False,
        )

    def evaluate_detailed(
        self,
        tool_name: str,
        args: dict[str, Any],
        *,
        allow_project_commands: bool | None = None,
    ) -> PolicyResult:
        """Evaluate a tool call and return a full :class:`PolicyResult`."""
        base = self._evaluate_builtin(
            tool_name, args, allow_project_commands=allow_project_commands
        )
        if not self._evaluators or base.decision is Decision.DENY:
            return base
        ctx = PolicyContext(
            tool_name=tool_name,
            args=freeze_args(args),
            risk_class=base.risk_class,
            mode=self.mode,
            workspace_root=self.workspace_root,
            base_decision=base.decision,
            base_reason=base.reason,
            base_source=base.source,
        )
        return apply_evaluators(base, ctx, self._evaluators)

    def evaluate(self, tool_name: str, args: dict[str, Any]) -> tuple[Decision, str]:
        """Return (Decision, reason) for a proposed tool call."""
        res = self.evaluate_detailed(tool_name, args)
        return res.decision, res.reason


def build_policy(
    *,
    mode: PermissionMode | None = None,
    auto_approve: bool = False,
    container_mode: bool = False,
    sandbox_type: SandboxKind = "local",
    workspace_root: Path | None = None,
    read_only_tools: set[str] | None = None,
    edit_tools: set[str] | None = None,
    allowed_tools: set[str] | None = None,
    risk_registry: ToolRiskRegistry | None = None,
    evaluators: Sequence[NamedPolicyEvaluator | tuple[str, PolicyEvaluatorFn]]
    | None = None,
    load_files: bool = True,
    load_user_file: bool | None = None,
    load_project_file: bool | None = None,
    load_plugins: bool = True,
    user_policy_path: Path | None = None,
    user_config_path: Path | None = None,
    provenance_check: ProvenanceCheckSetting | str | None = None,
    provenance_tracker: ProvenanceTracker | None = None,
    project_command_store: ProjectCommandStore | None = None,
    allow_project_commands: bool = True,
    auto_allow_read_only_commands: bool | None = None,
) -> PermissionPolicy:
    """Build a PermissionPolicy with TOML rules files, entry-point plugins, and Python evaluators."""
    loaded_evaluators: list[NamedPolicyEvaluator | tuple[str, PolicyEvaluatorFn]] = []
    loaded_warnings: list[str] = []
    file_provenance: ProvenanceCheckSetting | None = None

    effective_user = load_files if load_user_file is None else load_user_file
    effective_project = load_files if load_project_file is None else load_project_file

    if effective_user or effective_project:
        file_res = load_policy_files(
            workspace_root=workspace_root,
            user_policy_path=user_policy_path,
            load_user_file=effective_user,
            load_project_file=effective_project,
        )
        loaded_evaluators.extend(file_res.evaluators)
        loaded_warnings.extend(file_res.warnings)
        file_provenance = file_res.provenance_check

    if load_plugins:
        plugin_res = load_entry_point_evaluators()
        loaded_evaluators.extend(plugin_res.evaluators)
        loaded_warnings.extend(plugin_res.warnings)

    if evaluators:
        loaded_evaluators.extend(evaluators)

    resolved_provenance: ProvenanceCheckSetting = normalize_provenance_check(
        provenance_check if provenance_check is not None else file_provenance
    )

    effective_cmd_store = (
        project_command_store
        if project_command_store is not None
        else (
            ProjectCommandStore()
            if (allow_project_commands and workspace_root is not None)
            else None
        )
    )

    if not allow_project_commands:
        effective_ro_commands = False
    elif auto_allow_read_only_commands is not None:
        effective_ro_commands = bool(auto_allow_read_only_commands)
    else:
        effective_ro_commands, ro_warnings = load_read_only_commands_setting(
            workspace_root, user_config_path=user_config_path
        )
        loaded_warnings.extend(ro_warnings)

    return PermissionPolicy(
        mode=mode,
        auto_approve=auto_approve,
        container_mode=container_mode,
        sandbox_type=sandbox_type,
        read_only_tools=read_only_tools,
        edit_tools=edit_tools,
        allowed_tools=allowed_tools,
        risk_registry=risk_registry,
        workspace_root=workspace_root,
        evaluators=loaded_evaluators,
        warnings=loaded_warnings,
        provenance_check=resolved_provenance,
        provenance_tracker=provenance_tracker,
        project_command_store=effective_cmd_store,
        allow_project_commands=allow_project_commands,
        auto_allow_read_only_commands=effective_ro_commands,
    )
