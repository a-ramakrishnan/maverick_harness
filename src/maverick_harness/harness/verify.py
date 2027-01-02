"""Project verify-before-finishing config, fingerprint approval store, and execution helpers (M5).

Loads ``<repo>/.maverick/verify.toml`` (or an explicit ``--verify`` command),
tracks per-file SHA-256 approvals in ``~/.maverick/verify_approvals.json`` (mode 0600,
locked atomic writes matching ``mcp/approval.py``), trims and redacts command output
(keeping start and end), and formats harness-level fix notes.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shlex
import shutil
import sys
import time
import tomllib
import uuid
from collections.abc import Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from maverick_harness.context.compaction import redact_secrets
from maverick_harness.harness.cache import (
    default_user_config_path,
    project_config_path,
)
from maverick_harness.sandbox.base import CommandResult, SandboxBackend
from maverick_harness.sandbox.local import LocalSandbox

logger = logging.getLogger(__name__)

DEFAULT_VERIFY_TIMEOUT_SECONDS: int = 300
MAX_VERIFY_TIMEOUT_SECONDS: int = 1800
DEFAULT_VERIFY_MAX_FIX_ATTEMPTS: int = 2
DEFAULT_FALLBACK_VERIFY_MAX_FIX_ATTEMPTS: int = 1
MAX_VERIFY_FIX_ATTEMPTS: int = 5
VERIFY_OUTPUT_MAX_CHARS: int = 4_000
VERIFY_PREVIEW_MAX_CHARS: int = 600
VERIFY_CONFIG_REL_PATH: Path = Path(".maverick") / "verify.toml"

STORE_VERSION: int = 1

VerifyStatus = Literal[
    "passed",
    "failed",
    "verify_failed",
    "skipped_no_changes",
    "skipped_missing_tool",
    "not_approved",
    "timeout",
]
FallbackVerifyKind = Literal["cmake", "gradle", "cargo", "go", "npm", "python"]
VerifyApprovalState = Literal["approved", "declined", "unknown", "changed"]
VerifyApprovalDecision = Literal["approved", "declined"]


class VerifyConfigError(ValueError):
    """Raised when verify.toml or --verify arguments are invalid."""


class VerifyFingerprintMismatchError(ValueError):
    """Raised when verify.toml changed between display and approval."""

    def __init__(self, *, expected: str, actual: str) -> None:
        super().__init__(
            "Project verify.toml changed since it was displayed; review it and approve again."
        )
        self.expected = expected
        self.actual = actual


@dataclass(frozen=True)
class VerifyConfig:
    """Validated verify command configuration."""

    command: str
    timeout_seconds: int = DEFAULT_VERIFY_TIMEOUT_SECONDS
    max_fix_attempts: int = DEFAULT_VERIFY_MAX_FIX_ATTEMPTS
    source: Literal["flag", "file", "eval", "auto"] = "file"
    config_path: Path | None = None
    fingerprint: str = ""
    trusted: bool = False


@dataclass(frozen=True)
class FallbackVerifySpec:
    """Auto-detected build-fallback command when no verify.toml is present (F60)."""

    kind: FallbackVerifyKind
    command: str
    required_tool: str
    config: VerifyConfig


@dataclass(frozen=True)
class ResolvedVerifyConfig:
    """Result of resolving project verify.toml or an explicit --verify override."""

    config: VerifyConfig | None
    approval_state: VerifyApprovalState | None = None
    error: str | None = None

    @property
    def is_approved(self) -> bool:
        if self.config is None:
            return False
        if self.config.trusted:
            return True
        return self.approval_state == "approved"


@dataclass(frozen=True)
class VerifyRunResult:
    """Outcome of running the verify command once inside a sandbox."""

    command: str
    status: Literal["passed", "failed", "timeout"]
    exit_code: int | None
    duration_ms: int
    output: str
    output_preview: str


def default_verify_approvals_path() -> Path:
    """Return the per-user verify approvals store path (~/.maverick/verify_approvals.json)."""
    return Path.home() / ".maverick" / "verify_approvals.json"


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _validate_command(raw: Any, *, source_label: str) -> str:
    if not isinstance(raw, str) or not raw.strip():
        raise VerifyConfigError(
            f"{source_label}: 'command' must be a non-empty string."
        )
    cmd = raw.strip()
    if "\x00" in cmd:
        raise VerifyConfigError(f"{source_label}: 'command' contains a null byte.")
    return cmd


def _validate_timeout(raw: Any, *, source_label: str) -> int:
    if raw is None:
        return DEFAULT_VERIFY_TIMEOUT_SECONDS
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise VerifyConfigError(
            f"{source_label}: 'timeout_seconds' must be an integer between 1 and {MAX_VERIFY_TIMEOUT_SECONDS}."
        )
    if raw < 1 or raw > MAX_VERIFY_TIMEOUT_SECONDS:
        raise VerifyConfigError(
            f"{source_label}: 'timeout_seconds' must be between 1 and {MAX_VERIFY_TIMEOUT_SECONDS}, got {raw}."
        )
    return raw


def _validate_max_fix_attempts(raw: Any, *, source_label: str) -> int:
    if raw is None:
        return DEFAULT_VERIFY_MAX_FIX_ATTEMPTS
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise VerifyConfigError(
            f"{source_label}: 'max_fix_attempts' must be an integer between 0 and {MAX_VERIFY_FIX_ATTEMPTS}."
        )
    if raw < 0 or raw > MAX_VERIFY_FIX_ATTEMPTS:
        raise VerifyConfigError(
            f"{source_label}: 'max_fix_attempts' must be between 0 and {MAX_VERIFY_FIX_ATTEMPTS}, got {raw}."
        )
    return raw


def verify_config_path(workspace_root: Path) -> Path:
    """Return `<workspace_root>/.maverick/verify.toml`."""
    return workspace_root.resolve() / VERIFY_CONFIG_REL_PATH


def load_verify_toml(path: Path) -> VerifyConfig:
    """Read, hash, and validate `<repo>/.maverick/verify.toml` from a single file read."""
    resolved = path.resolve()
    try:
        raw_bytes = resolved.read_bytes()
    except OSError as e:
        raise VerifyConfigError(f"Could not read {resolved}: {e}") from e
    fingerprint = _sha256_bytes(raw_bytes)
    try:
        text = raw_bytes.decode("utf-8")
        data = tomllib.loads(text)
    except (UnicodeDecodeError, tomllib.TOMLDecodeError) as e:
        raise VerifyConfigError(f"Invalid TOML in {resolved}: {e}") from e
    if not isinstance(data, dict):
        raise VerifyConfigError(f"Invalid verify config in {resolved}: expected table.")
    allowed_keys = {"command", "timeout_seconds", "max_fix_attempts"}
    unknown = sorted(set(data.keys()) - allowed_keys)
    if unknown:
        raise VerifyConfigError(
            f"{resolved}: unknown key(s): {', '.join(unknown)} "
            f"(allowed: {', '.join(sorted(allowed_keys))})."
        )
    command = _validate_command(data.get("command"), source_label=str(resolved))
    timeout_seconds = _validate_timeout(
        data.get("timeout_seconds"), source_label=str(resolved)
    )
    max_fix_attempts = _validate_max_fix_attempts(
        data.get("max_fix_attempts"), source_label=str(resolved)
    )
    return VerifyConfig(
        command=command,
        timeout_seconds=timeout_seconds,
        max_fix_attempts=max_fix_attempts,
        source="file",
        config_path=resolved,
        fingerprint=fingerprint,
        trusted=False,
    )


def build_flag_verify_config(
    command: str,
    *,
    timeout_seconds: int | None = None,
    max_fix_attempts: int | None = None,
    source: Literal["flag", "eval"] = "flag",
) -> VerifyConfig:
    """Build a trusted VerifyConfig from an explicit `--verify` CLI flag or eval case."""
    label = "--verify" if source == "flag" else "eval.verify"
    return VerifyConfig(
        command=_validate_command(command, source_label=label),
        timeout_seconds=_validate_timeout(timeout_seconds, source_label=label),
        max_fix_attempts=_validate_max_fix_attempts(
            max_fix_attempts, source_label=label
        ),
        source=source,
        config_path=None,
        fingerprint="",
        trusted=True,
    )


# ---------------------------------------------------------------------------
# Locked atomic approval store (~/.maverick/verify_approvals.json, mode 0600)
# ---------------------------------------------------------------------------


def _ensure_private_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    if os.name == "posix":
        try:
            os.chmod(path, 0o700)
        except OSError:
            pass


@contextmanager
def _store_lock(store_path: Path):
    """Advisory exclusive file lock around read-modify-write of verify_approvals.json."""
    _ensure_private_dir(store_path.parent)
    lock_path = store_path.with_name(store_path.name + ".lock")
    fh = lock_path.open("a+", encoding="utf-8")
    if os.name == "posix":
        try:
            os.chmod(lock_path, 0o600)
        except OSError:
            pass
    try:
        if sys.platform != "win32":
            import fcntl

            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        yield
    finally:
        try:
            if sys.platform != "win32":
                import fcntl

                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        finally:
            fh.close()


def _read_store_entries_unlocked(store_path: Path) -> dict[str, dict[str, Any]]:
    if not store_path.is_file():
        return {}
    try:
        raw = json.loads(store_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(raw, dict):
        return {}
    entries = raw.get("entries")
    if not isinstance(entries, dict):
        return {}
    out: dict[str, dict[str, Any]] = {}
    for k, v in entries.items():
        if isinstance(k, str) and isinstance(v, dict):
            out[k] = dict(v)
    return out


def _write_store_entries_unlocked(
    store_path: Path, entries: dict[str, dict[str, Any]]
) -> None:
    _ensure_private_dir(store_path.parent)
    payload = json.dumps(
        {"version": STORE_VERSION, "entries": entries},
        indent=2,
        sort_keys=True,
    )
    tmp_path = store_path.with_name(f".{store_path.name}.{uuid.uuid4().hex}.tmp")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    try:
        fd = os.open(tmp_path, flags, 0o600)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(payload + "\n")
                fh.flush()
                os.fsync(fh.fileno())
        except BaseException:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
            raise
        os.replace(tmp_path, store_path)
        if os.name == "posix":
            try:
                os.chmod(store_path, 0o600)
            except OSError:
                pass
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def verify_approval_state(
    config_path: Path,
    *,
    fingerprint: str | None = None,
    store_path: Path | None = None,
) -> VerifyApprovalState:
    """Return approval state for `<repo>/.maverick/verify.toml`."""
    resolved = config_path.resolve()
    key = str(resolved)
    target_store = store_path or default_verify_approvals_path()
    entries = _read_store_entries_unlocked(target_store)
    rec = entries.get(key)
    if not rec:
        return "unknown"
    stored_fp = rec.get("fingerprint")
    decision = rec.get("decision")
    if not isinstance(stored_fp, str) or decision not in ("approved", "declined"):
        return "unknown"
    if fingerprint is None:
        try:
            fingerprint = _sha256_bytes(resolved.read_bytes())
        except OSError:
            return "unknown"
    if stored_fp != fingerprint:
        return "changed"
    return "approved" if decision == "approved" else "declined"


def record_verify_approval(
    config_path: Path,
    decision: VerifyApprovalDecision = "approved",
    *,
    expected_fingerprint: str | None = None,
    store_path: Path | None = None,
) -> dict[str, Any]:
    """Record an approval or decline for `<repo>/.maverick/verify.toml` under lock."""
    resolved = config_path.resolve()
    target_store = store_path or default_verify_approvals_path()
    with _store_lock(target_store):
        cfg = load_verify_toml(resolved)
        if expected_fingerprint is not None and cfg.fingerprint != expected_fingerprint:
            raise VerifyFingerprintMismatchError(
                expected=expected_fingerprint, actual=cfg.fingerprint
            )
        entries = _read_store_entries_unlocked(target_store)
        entry = {
            "fingerprint": cfg.fingerprint,
            "decision": decision,
            "command": cfg.command,
            "timeout_seconds": cfg.timeout_seconds,
            "max_fix_attempts": cfg.max_fix_attempts,
            "updated_at": _utc_now(),
        }
        entries[str(resolved)] = entry
        _write_store_entries_unlocked(target_store, entries)
        return entry


def revoke_verify_approval(
    config_path: Path,
    *,
    store_path: Path | None = None,
) -> bool:
    """Remove any stored approval/decline for `<repo>/.maverick/verify.toml`."""
    resolved = config_path.resolve()
    key = str(resolved)
    target_store = store_path or default_verify_approvals_path()
    with _store_lock(target_store):
        entries = _read_store_entries_unlocked(target_store)
        if key not in entries:
            return False
        entries.pop(key, None)
        _write_store_entries_unlocked(target_store, entries)
        return True


def resolve_verify_config(
    workspace_root: Path,
    *,
    explicit_command: str | None = None,
    timeout_seconds: int | None = None,
    max_fix_attempts: int | None = None,
    store_path: Path | None = None,
    source: Literal["flag", "eval"] = "flag",
) -> ResolvedVerifyConfig:
    """Resolve active verify config: explicit flag overrides `<repo>/.maverick/verify.toml`."""
    if explicit_command is not None:
        cfg = build_flag_verify_config(
            explicit_command,
            timeout_seconds=timeout_seconds,
            max_fix_attempts=max_fix_attempts,
            source=source,
        )
        return ResolvedVerifyConfig(config=cfg, approval_state="approved")

    path = verify_config_path(workspace_root)
    if not path.is_file():
        return ResolvedVerifyConfig(config=None, approval_state=None)

    cfg = load_verify_toml(path)
    if timeout_seconds is not None:
        cfg = VerifyConfig(
            command=cfg.command,
            timeout_seconds=_validate_timeout(timeout_seconds, source_label="--verify"),
            max_fix_attempts=cfg.max_fix_attempts,
            source=cfg.source,
            config_path=cfg.config_path,
            fingerprint=cfg.fingerprint,
            trusted=cfg.trusted,
        )
    if max_fix_attempts is not None:
        cfg = VerifyConfig(
            command=cfg.command,
            timeout_seconds=cfg.timeout_seconds,
            max_fix_attempts=_validate_max_fix_attempts(
                max_fix_attempts, source_label="--verify"
            ),
            source=cfg.source,
            config_path=cfg.config_path,
            fingerprint=cfg.fingerprint,
            trusted=cfg.trusted,
        )
    state = verify_approval_state(
        path, fingerprint=cfg.fingerprint, store_path=store_path
    )
    return ResolvedVerifyConfig(config=cfg, approval_state=state)


# ---------------------------------------------------------------------------
# Init suggestion & formatting
# ---------------------------------------------------------------------------


def suggest_verify_command(workspace_root: Path) -> str | None:
    """Suggest a verify command for `mel verify init` (never auto-run at runtime)."""
    root = workspace_root.resolve()
    if (root / "pyproject.toml").is_file():
        return "uv run pytest -q" if (root / "uv.lock").is_file() else "pytest -q"
    if (root / "package.json").is_file():
        if (root / "pnpm-lock.yaml").is_file():
            return "pnpm test"
        if (root / "yarn.lock").is_file():
            return "yarn test"
        return "npm test"
    if (root / "Cargo.toml").is_file():
        return "cargo test"
    if (root / "go.mod").is_file():
        return "go test ./..."
    makefile = root / "Makefile"
    if makefile.is_file():
        try:
            text = makefile.read_text(encoding="utf-8", errors="ignore")
            if any(line.startswith("test:") for line in text.splitlines()):
                return "make test"
        except OSError:
            pass
    return None


# ---------------------------------------------------------------------------
# F60: build-fallback auto-detection (used only when no verify.toml exists)
# ---------------------------------------------------------------------------

_GRADLE_MARKERS: tuple[str, ...] = (
    "build.gradle",
    "build.gradle.kts",
    "settings.gradle",
    "settings.gradle.kts",
)


def _read_verify_auto_from_toml(path: Path) -> bool | None:
    """Read ``[verify].auto`` boolean from a config.toml file, or None if unset/invalid."""
    if not path.is_file():
        return None
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        logger.warning("Ignoring invalid config file '%s': %s", path, exc)
        return None
    if not isinstance(data, dict):
        return None
    verify_tbl = data.get("verify")
    if not isinstance(verify_tbl, dict):
        return None
    raw = verify_tbl.get("auto")
    if raw is None:
        return None
    if isinstance(raw, bool):
        return raw
    logger.warning("Ignoring non-boolean [verify].auto in '%s' (got %r).", path, raw)
    return None


def resolve_verify_auto_enabled(
    workspace_root: Path,
    *,
    user_config_path: Path | None = None,
) -> bool:
    """Return whether F60 build-fallback verify is enabled (repo > user > True)."""
    proj = _read_verify_auto_from_toml(project_config_path(workspace_root))
    if proj is not None:
        return proj
    u_path = (
        user_config_path if user_config_path is not None else default_user_config_path()
    )
    user_val = _read_verify_auto_from_toml(u_path)
    if user_val is not None:
        return user_val
    return True


def _npm_has_test_script(package_json: Path) -> bool:
    """Return True when package.json defines a non-placeholder ``scripts.test``."""
    try:
        data = json.loads(package_json.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(data, dict):
        return False
    scripts = data.get("scripts")
    if not isinstance(scripts, dict):
        return False
    raw_test = scripts.get("test")
    if not isinstance(raw_test, str):
        return False
    cleaned = raw_test.strip()
    if not cleaned:
        return False
    lower = cleaned.lower()
    return not ("no test specified" in lower and "exit 1" in lower)


_PYTHON_FILE_SUFFIXES: tuple[str, ...] = (".py", ".pyi")


def _all_changed_files_are_python(changed_files: Sequence[str]) -> bool:
    """Return True when ``changed_files`` is non-empty and every entry is ``.py`` or ``.pyi``."""
    seen_any = False
    for raw in changed_files:
        if not raw or not isinstance(raw, str):
            continue
        seen_any = True
        if Path(raw).suffix.lower() not in _PYTHON_FILE_SUFFIXES:
            return False
    return seen_any


def _normalize_changed_python_files(
    root: Path, changed_files: Sequence[str]
) -> list[str]:
    """Return sorted relative paths of existing changed ``.py``/``.pyi`` files inside ``root``."""
    resolved_root = root.resolve()
    rel_paths: set[str] = set()
    for raw in changed_files:
        if not raw or not isinstance(raw, str):
            continue
        p = Path(raw)
        candidate = p if p.is_absolute() else (resolved_root / p)
        try:
            resolved = candidate.resolve()
            rel = resolved.relative_to(resolved_root)
        except (OSError, ValueError):
            continue
        if resolved.suffix.lower() in _PYTHON_FILE_SUFFIXES and resolved.is_file():
            rel_paths.add(rel.as_posix())
    return sorted(rel_paths)


def detect_python_fallback_verify(
    workspace_root: Path,
    *,
    changed_files: Sequence[str] = (),
    timeout_seconds: int | None = None,
    max_fix_attempts: int | None = None,
) -> FallbackVerifySpec | None:
    """Build the trusted Python ``py_compile`` fallback verify spec for changed ``.py``/``.pyi`` files."""
    root = workspace_root.resolve()
    py_files = _normalize_changed_python_files(root, changed_files)
    if not py_files:
        return None
    eff_timeout = _validate_timeout(timeout_seconds, source_label="verify.auto")
    eff_attempts = _validate_max_fix_attempts(
        DEFAULT_FALLBACK_VERIFY_MAX_FIX_ATTEMPTS
        if max_fix_attempts is None
        else max_fix_attempts,
        source_label="verify.auto",
    )
    quoted = " ".join(shlex.quote(p) for p in py_files)
    command = (
        "tmpd=$(mktemp -d) && trap 'rm -rf \"$tmpd\"' EXIT && "
        f'PYTHONPYCACHEPREFIX="$tmpd" python3 -m py_compile {quoted}'
    )
    cfg = VerifyConfig(
        command=command,
        timeout_seconds=eff_timeout,
        max_fix_attempts=eff_attempts,
        source="auto",
        config_path=None,
        fingerprint="",
        trusted=True,
    )
    return FallbackVerifySpec(
        kind="python",
        command=command,
        required_tool="python3",
        config=cfg,
    )


def detect_fallback_verify(
    workspace_root: Path,
    *,
    changed_files: Sequence[str] = (),
    timeout_seconds: int | None = None,
    max_fix_attempts: int | None = None,
) -> FallbackVerifySpec | None:
    """Detect a single standard build-fallback command when no verify.toml exists (F60/F73).

    If every changed file is ``.py`` or ``.pyi``, always returns the trusted Python
    ``py_compile`` check regardless of other repo marker files (F73 Rule 1).
    Otherwise detects from standard project files without installing anything:
    CMakeLists.txt -> Gradle -> Cargo.toml -> go.mod -> npm test -> Python changed files.
    """
    root = workspace_root.resolve()
    eff_timeout = _validate_timeout(timeout_seconds, source_label="verify.auto")
    eff_attempts = _validate_max_fix_attempts(
        DEFAULT_FALLBACK_VERIFY_MAX_FIX_ATTEMPTS
        if max_fix_attempts is None
        else max_fix_attempts,
        source_label="verify.auto",
    )

    # F73 Rule 1: if every changed file is .py/.pyi, prefer the trusted Python check
    # whatever marker files (e.g. package.json) exist in the repo.
    if _all_changed_files_are_python(changed_files):
        py_fb = detect_python_fallback_verify(
            root,
            changed_files=changed_files,
            timeout_seconds=eff_timeout,
            max_fix_attempts=eff_attempts,
        )
        if py_fb is not None:
            return py_fb

    kind: FallbackVerifyKind | None = None
    command = ""
    required_tool = ""

    if (root / "CMakeLists.txt").is_file():
        kind = "cmake"
        required_tool = "cmake"
        command = (
            "tmpd=$(mktemp -d) && trap 'rm -rf \"$tmpd\"' EXIT && "
            'cmake -S . -B "$tmpd" && cmake --build "$tmpd"'
        )
    elif any((root / marker).is_file() for marker in _GRADLE_MARKERS):
        kind = "gradle"
        gradlew = root / "gradlew"
        if gradlew.is_file():
            required_tool = "java"
            command = (
                "./gradlew compileJava"
                if os.access(gradlew, os.X_OK)
                else "sh ./gradlew compileJava"
            )
        else:
            required_tool = "gradle"
            command = "gradle compileJava"
    elif (root / "Cargo.toml").is_file():
        kind = "cargo"
        required_tool = "cargo"
        command = "cargo build"
    elif (root / "go.mod").is_file():
        kind = "go"
        required_tool = "go"
        command = "GOTOOLCHAIN=local go build ./..."
    elif (root / "package.json").is_file() and _npm_has_test_script(
        root / "package.json"
    ):
        kind = "npm"
        required_tool = "npm"
        command = "npm test"
    else:
        return detect_python_fallback_verify(
            root,
            changed_files=changed_files,
            timeout_seconds=eff_timeout,
            max_fix_attempts=eff_attempts,
        )

    if kind is None:
        return None

    # Only pure compile checks that do not execute repo-controlled scripts/hooks
    # (Python py_compile and `go build`) are trusted automatically; cmake, gradle,
    # cargo, and npm can execute arbitrary project code and must pass through the
    # active permission policy like `run_bash`.
    cfg = VerifyConfig(
        command=command,
        timeout_seconds=eff_timeout,
        max_fix_attempts=eff_attempts,
        source="auto",
        config_path=None,
        fingerprint="",
        trusted=(kind in ("python", "go")),
    )
    return FallbackVerifySpec(
        kind=kind,
        command=command,
        required_tool=required_tool,
        config=cfg,
    )


def check_verify_tool_available(
    required_tool: str,
    sandbox: SandboxBackend,
) -> bool | None:
    """Return False when a local sandbox clearly lacks ``required_tool``, else True/None."""
    if not required_tool:
        return True
    if type(sandbox) is LocalSandbox:
        return shutil.which(required_tool) is not None
    return None


def is_missing_tool_result(
    result: VerifyRunResult,
    required_tool: str,
) -> bool:
    """Return True when a verify run failed because ``required_tool`` is not installed."""
    if result.status != "failed":
        return False
    if result.exit_code == 127:
        return True
    lower = (result.output or "").lower()
    tool_l = required_tool.lower()
    return (
        f"{tool_l}: command not found" in lower
        or f"{tool_l}: not found" in lower
        or f"'{tool_l}' is not recognized" in lower
    )


def format_verify_toml(
    command: str,
    *,
    timeout_seconds: int = DEFAULT_VERIFY_TIMEOUT_SECONDS,
    max_fix_attempts: int = DEFAULT_VERIFY_MAX_FIX_ATTEMPTS,
) -> str:
    """Render a clean `.maverick/verify.toml` document."""
    validated_cmd = _validate_command(command, source_label="verify.toml")
    validated_timeout = _validate_timeout(timeout_seconds, source_label="verify.toml")
    validated_attempts = _validate_max_fix_attempts(
        max_fix_attempts, source_label="verify.toml"
    )
    escaped_cmd = json.dumps(validated_cmd, ensure_ascii=False)
    return (
        "# Mel verify-before-finishing configuration.\n"
        "# Approve this file with `mel verify approve` before Mel runs it automatically.\n"
        f"command = {escaped_cmd}\n"
        f"timeout_seconds = {validated_timeout}\n"
        f"max_fix_attempts = {validated_attempts}\n"
    )


# ---------------------------------------------------------------------------
# Output trimming, secret redaction, note formatting, and execution
# ---------------------------------------------------------------------------


def trim_start_and_end(text: str, *, max_chars: int = VERIFY_OUTPUT_MAX_CHARS) -> str:
    """Keep the start and end of ``text`` within ``max_chars`` with an omission marker."""
    if max_chars <= 0:
        return ""
    if len(text) <= max_chars:
        return text
    # Reserve space for the omission marker; bias slightly toward the end where
    # pytest/build failures print tracebacks and summaries.
    marker_budget = 48
    if max_chars <= marker_budget + 20:
        return text[:max_chars]
    body_budget = max_chars - marker_budget
    head_len = max(1, int(body_budget * 0.45))
    tail_len = max(1, body_budget - head_len)
    omitted = len(text) - head_len - tail_len
    marker = f"\n... [{omitted:,} chars omitted] ...\n"
    return text[:head_len] + marker + text[-tail_len:]


def format_verify_output(
    stdout: str,
    stderr: str,
    *,
    max_chars: int = VERIFY_OUTPUT_MAX_CHARS,
) -> str:
    """Combine, redact, and start/end-trim verify command output."""
    parts: list[str] = []
    if stdout and stdout.strip():
        parts.append(stdout.rstrip())
    if stderr and stderr.strip():
        if parts:
            parts.append("--- stderr ---\n" + stderr.rstrip())
        else:
            parts.append(stderr.rstrip())
    combined = "\n".join(parts)
    if not combined:
        return "(no output)"
    redacted = redact_secrets(combined)
    trimmed = trim_start_and_end(redacted, max_chars=max_chars)
    return redact_secrets(trimmed)


def format_verify_failure_note(
    *,
    command: str,
    exit_code: int | None,
    output: str,
    attempt: int,
    max_attempts: int,
) -> str:
    """Format the harness-level system note sent back to the model after a verify failure."""
    code_str = str(exit_code) if exit_code is not None else "unknown"
    return (
        f"[Mel verify failed (attempt {attempt}/{max_attempts})]\n"
        f"Command: {command}\n"
        f"Exit code: {code_str}\n"
        f"Output:\n{output}\n\n"
        "Fix the failing check(s) in the workspace and explain your fix; "
        "Mel will automatically re-run the verify command when you finish."
    )


def run_verify_command(
    config: VerifyConfig,
    sandbox: SandboxBackend,
    *,
    workspace_root: Path | None = None,
) -> VerifyRunResult:
    """Execute ``config.command`` in ``sandbox`` anchored at ``workspace_root``.

    Passing the workspace root (instead of ``"."``) ensures persistent shells
    used in ``--container-mode`` always ``cd`` back to the workspace root
    before running verify, even if an earlier tool call changed directories.
    """
    t0 = time.monotonic()
    resolved_root = (
        workspace_root.resolve()
        if workspace_root is not None
        else getattr(sandbox, "workspace_root", None)
    )
    workdir = str(resolved_root) if isinstance(resolved_root, Path) else "."
    res: CommandResult = sandbox.run(
        config.command,
        workdir=workdir,
        timeout_seconds=config.timeout_seconds,
    )
    duration_ms = max(0, round((time.monotonic() - t0) * 1000))
    output = format_verify_output(
        res.stdout, res.stderr, max_chars=VERIFY_OUTPUT_MAX_CHARS
    )
    preview = format_verify_output(
        res.stdout, res.stderr, max_chars=VERIFY_PREVIEW_MAX_CHARS
    )
    if res.timed_out:
        status: Literal["passed", "failed", "timeout"] = "timeout"
        exit_code: int | None = None
    elif res.exit_code == 0:
        status = "passed"
        exit_code = 0
    else:
        status = "failed"
        exit_code = res.exit_code
    return VerifyRunResult(
        command=config.command,
        status=status,
        exit_code=exit_code,
        duration_ms=duration_ms,
        output=output,
        output_preview=preview,
    )


def format_verify_status_line(
    workspace_root: Path,
    *,
    explicit_command: str | None = None,
    enabled: bool = True,
    store_path: Path | None = None,
) -> str:
    """One-line human-readable verify summary for `mel doctor` and `/status`."""
    try:
        resolved = resolve_verify_config(
            workspace_root,
            explicit_command=explicit_command,
            store_path=store_path,
        )
    except VerifyConfigError as e:
        return f"invalid ({e})"
    if resolved.config is None:
        auto_on = resolve_verify_auto_enabled(workspace_root)
        if not auto_on:
            return "not configured (.maverick/verify.toml; auto-fallback off)"
        fb = detect_fallback_verify(workspace_root)
        if fb is not None:
            on_off = "on" if enabled else "off"
            return (
                f"{on_off} · auto-fallback ({fb.kind}) · `{fb.command}` "
                f"(max_fix {fb.config.max_fix_attempts})"
            )
        return "not configured (.maverick/verify.toml; auto-fallback on)"
    state_str = (
        "trusted (--verify)"
        if resolved.config.trusted
        else (resolved.approval_state or "unknown")
    )
    on_off = "on" if enabled else "off"
    return (
        f"{on_off} · {state_str} · `{resolved.config.command}` "
        f"(timeout {resolved.config.timeout_seconds}s, max_fix {resolved.config.max_fix_attempts})"
    )
