"""Shared safe Git runner for all Git commands Mel invokes on its own (F259).

Repository-local Git config (``.git/config``, ``config.worktree``) and hooks can
execute arbitrary programs during seemingly read-only or housekeeping operations
(``status``, ``diff``, ``ls-files``, ``add``, ``update-ref``, ``checkout``,
``worktree add``).  Every automatic Git command Mel runs MUST go through
``run_safe_git`` or ``popen_safe_git`` in this module so that:

- ``core.fsmonitor=false`` prevents launching repo-configured fsmonitor daemons.
- ``core.hooksPath=<devnull>`` prevents running repo hooks (``post-checkout``,
  ``reference-transaction``, ``post-index-change``, etc.).
- ``diff.external=`` and ``--no-ext-diff --no-textconv`` prevent external diff
  and textconv programs from running.
- ``core.pager=cat`` prevents launching a repo-configured pager.
- ``submodule.recurse=false`` and ``diff.ignoreSubmodules=all`` prevent recursing
  into nested repositories whose own config/hooks could run programs.
- Any ``filter.<name>.{clean,smudge,process,required}`` defined in ``local`` or
  ``worktree`` scope is neutralized; if the user's own ``global``/``system``
  config defines that filter (e.g. Git LFS), the user's setting is preserved.

Explicit user-clicked Git actions (Commit and Push in ``vcs/git_pr.py``) use
``run_user_git`` so user hooks (``pre-commit``, ``pre-push``), signing, and
credential helpers keep working as expected.
"""

from __future__ import annotations

import os
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, overload

_DEFAULT_GIT_TIMEOUT_SECONDS: float = 30.0
_CONFIG_PROBE_TIMEOUT_SECONDS: float = 5.0

SAFE_GIT_CONFIG_ARGS: tuple[str, ...] = (
    "-c",
    "core.fsmonitor=false",
    "-c",
    f"core.hooksPath={os.devnull}",
    "-c",
    "diff.external=",
    "-c",
    "core.pager=cat",
    "-c",
    "submodule.recurse=false",
    "-c",
    "diff.ignoreSubmodules=all",
)

OWN_COPY_FILTERS_DISABLED_NOTE: str = (
    "Project Git filters were switched off when making this copy, "
    "so some files may look different in the copy."
)

_FILTER_ATTRS: frozenset[str] = frozenset({"clean", "smudge", "process", "required"})

# Top-level git options that consume a following argument token.
_GIT_OPTS_WITH_ARG: frozenset[str] = frozenset(
    {"-c", "-C", "--git-dir", "--work-tree", "--namespace", "--config-env"}
)

# Subcommands that render diffs and should always receive --no-ext-diff --no-textconv.
_DIFF_SUBCOMMANDS: frozenset[str] = frozenset(
    {"diff", "diff-tree", "diff-index", "diff-files", "log", "show"}
)

# Only ``config`` itself must skip filter inspection (to avoid recursion).
# All other Git commands (including ``write-tree``, which can run ``clean`` on
# racy-clean index entries) receive filter overrides by default.
_NO_FILTER_SUBCOMMANDS: frozenset[str] = frozenset(
    {
        "config",
        "rev-parse",
        "update-ref",
        "commit-tree",
        "for-each-ref",
        "symbolic-ref",
    }
)


class SafeGitConfigError(RuntimeError):
    """Raised when a repository's Git config cannot be read safely before running Git."""


@dataclass(frozen=True)
class FilterOverrides:
    """Computed filter and fetch-safety overrides for a repository's local/worktree config."""

    cli_args: tuple[str, ...] = ()
    env_config_pairs: tuple[tuple[str, str], ...] = ()
    disabled_filters: tuple[str, ...] = ()
    block_fetch: bool = False


def _find_git_subcommand(args: Sequence[str]) -> tuple[int | None, str | None]:
    """Locate the Git subcommand token index and name, skipping leading global flags."""
    idx = 0
    n = len(args)
    while idx < n:
        tok = args[idx]
        if tok == "--":
            return None, None
        if tok in _GIT_OPTS_WITH_ARG:
            idx += 2
            continue
        if tok.startswith("-"):
            idx += 1
            continue
        return idx, tok
    return None, None


def _inject_diff_safety_flags(args: Sequence[str]) -> list[str]:
    """Ensure diff-producing Git subcommands always include --no-ext-diff and --no-textconv."""
    out = list(args)
    sub_idx, subcmd = _find_git_subcommand(out)
    if sub_idx is None or subcmd not in _DIFF_SUBCOMMANDS:
        return out

    # Only scan options between the subcommand and any "--" pathspec separator.
    tail_end = len(out)
    for pos in range(sub_idx + 1, len(out)):
        if out[pos] == "--":
            tail_end = pos
            break
    existing = set(out[sub_idx + 1 : tail_end])

    insert: list[str] = []
    if "--no-ext-diff" not in existing:
        insert.append("--no-ext-diff")
    if "--no-textconv" not in existing:
        insert.append("--no-textconv")
    if insert:
        out[sub_idx + 1 : sub_idx + 1] = insert
    return out


def _build_base_env(
    env: Mapping[str, str] | None, *, safe_defaults: bool
) -> dict[str, str]:
    merged = os.environ.copy()
    if safe_defaults:
        merged.setdefault("GIT_PAGER", "cat")
        merged.setdefault("GIT_TERMINAL_PROMPT", "0")
    if env:
        merged.update(env)
    return merged


def _apply_env_config_pairs(
    merged_env: dict[str, str], pairs: Sequence[tuple[str, str]]
) -> None:
    """Append key/value pairs to GIT_CONFIG_COUNT/KEY/VALUE env vars (handles '=' in keys)."""
    if not pairs:
        return
    try:
        base_count = int(merged_env.get("GIT_CONFIG_COUNT", "0"))
    except ValueError:
        base_count = 0
    base_count = max(base_count, 0)
    for offset, (key, val) in enumerate(pairs):
        idx = base_count + offset
        merged_env[f"GIT_CONFIG_KEY_{idx}"] = key
        merged_env[f"GIT_CONFIG_VALUE_{idx}"] = val
    merged_env["GIT_CONFIG_COUNT"] = str(base_count + len(pairs))


def _names_lfs_program(key: str) -> bool:
    """True if a config key names a program git-lfs may start."""
    low = key.lower()
    if not low.startswith("lfs."):
        return False
    leaf = low.rpartition(".")[2]
    return low.startswith(("lfs.extension.", "lfs.customtransfer.")) or leaf in {
        "clean",
        "smudge",
        "path",
        "args",
        "standalonetransferagent",
    }


def _names_transport_program(key: str) -> bool:
    """True if a config key names a program Git may start when fetching a missing object."""
    low = key.lower()
    section, _, _ = low.partition(".")
    leaf = low.rpartition(".")[2]
    return (
        low in {"core.sshcommand", "core.gitproxy", "core.askpass"}
        or (section == "credential" and leaf == "helper")
        or (section == "remote" and leaf in {"uploadpack", "vcs"})
        or section == "protocol"
    )


def inspect_repo_filter_overrides(
    cwd: Path,
    *,
    env: Mapping[str, str] | None = None,
    git_bin: str | None = None,
) -> FilterOverrides:
    """Read Git config via ``git config --list --show-scope --includes -z`` and build safety overrides.

    ``git config --list`` starts no hooks, fsmonitor, or filters.  For every
    ``filter.<name>`` touched in ``local`` or ``worktree`` scope, neutralizes
    ``clean``, ``smudge``, ``process``, and ``required`` unless the user's own
    ``global`` or ``system`` config defines that filter attribute, in which case
    the user's value is restored.  Also switches off ``lfs`` if the repo names
    ``lfs.extension.*``, ``lfs.customtransfer.*``, or a standalone transfer
    agent, and sets ``block_fetch=True`` if the repo names a transport program.

    Raises ``SafeGitConfigError`` if the config cannot be read (error, timeout,
    or malformed output) so callers never proceed blindly without overrides.
    """
    exe = git_bin or "git"
    merged_env = _build_base_env(env, safe_defaults=True)
    try:
        res = subprocess.run(
            [
                exe,
                "--no-pager",
                "config",
                "--list",
                "--show-scope",
                "--includes",
                "-z",
            ],
            cwd=str(cwd),
            env=merged_env,
            capture_output=True,
            timeout=_CONFIG_PROBE_TIMEOUT_SECONDS,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as e:
        raise SafeGitConfigError(f"Unable to read Git config in '{cwd}': {e}") from e

    if res.returncode != 0:
        detail = (
            res.stderr.decode("utf-8", errors="replace").strip()
            or res.stdout.decode("utf-8", errors="replace").strip()
            or f"exit {res.returncode}"
        )
        raise SafeGitConfigError(f"Unable to read Git config in '{cwd}': {detail}")

    if not res.stdout:
        return FilterOverrides()

    raw_parts = res.stdout.split(b"\x00")
    if raw_parts and raw_parts[-1] == b"":
        raw_parts = raw_parts[:-1]
    if len(raw_parts) % 2 != 0:
        raise SafeGitConfigError(
            f"Unable to parse Git config output in '{cwd}': unexpected record count"
        )

    user_filters: dict[tuple[str, str], str] = {}
    repo_filter_attrs: dict[str, set[str]] = {}
    repo_filters_with_program: set[str] = set()
    lfs_programs = False
    block_fetch = False
    protocol_allow_keys: set[str] = set()

    for idx in range(0, len(raw_parts), 2):
        scope = raw_parts[idx].decode("utf-8", errors="replace").strip().lower()
        kv = raw_parts[idx + 1].decode("utf-8", errors="surrogateescape")
        if "\n" in kv:
            key, val = kv.split("\n", 1)
        else:
            key, val = kv, ""

        if scope in {"local", "worktree"} and _names_lfs_program(key):
            lfs_programs = True
        if scope in {"local", "worktree"} and _names_transport_program(key):
            block_fetch = True
            key_low = key.lower()
            if key_low.startswith("protocol.") and key_low.endswith(".allow"):
                protocol_allow_keys.add(key)

        if key[:7].lower() != "filter.":
            continue
        rest = key[7:]
        filter_name, sep, attr = rest.rpartition(".")
        if not sep or not filter_name:
            continue
        attr_lower = attr.lower()
        if attr_lower not in _FILTER_ATTRS:
            continue

        if scope in {"system", "global"}:
            user_filters[(filter_name, attr_lower)] = val
        elif scope in {"local", "worktree"}:
            repo_filter_attrs.setdefault(filter_name, set()).add(attr_lower)
            if attr_lower in {"clean", "smudge", "process"} and val.strip():
                repo_filters_with_program.add(filter_name)

    if lfs_programs:
        # git-lfs itself starts the programs the folder names, so switch it off.
        repo_filter_attrs["lfs"] = set(_FILTER_ATTRS)
        repo_filters_with_program.add("lfs")
        for attr in _FILTER_ATTRS:
            user_filters.pop(("lfs", attr), None)

    cli_args: list[str] = []
    env_pairs: list[tuple[str, str]] = []
    disabled_filters: list[str] = []

    for pkey in sorted(protocol_allow_keys):
        if any(ch in pkey for ch in ("=", "\n", "\x00")):
            env_pairs.append((pkey, "never"))
        else:
            cli_args.extend(("-c", f"{pkey}=never"))

    if not repo_filter_attrs:
        return FilterOverrides(
            cli_args=tuple(cli_args),
            env_config_pairs=tuple(env_pairs),
            block_fetch=block_fetch,
        )

    for fname in sorted(repo_filter_attrs):
        repo_attrs = repo_filter_attrs[fname]
        has_user_program = any(
            bool(user_filters.get((fname, attr), "").strip())
            for attr in ("clean", "smudge", "process")
        )
        # If the repo added a `process` filter that the user's global config doesn't
        # define, clearing `process=` while keeping `required=true` causes Git to abort
        # instead of falling back to clean/smudge, so switch the filter off completely.
        repo_injected_process = (
            "process" in repo_attrs
            and not user_filters.get((fname, "process"), "").strip()
        )
        restore_user_filter = has_user_program and not repo_injected_process
        if not restore_user_filter and fname in repo_filters_with_program:
            disabled_filters.append(fname)

        needs_env_override = any(ch in fname for ch in ("=", "\n", "\x00"))
        for attr in ("clean", "smudge", "process", "required"):
            if restore_user_filter:
                if (fname, attr) in user_filters:
                    override_val = user_filters[(fname, attr)]
                elif attr in repo_attrs:
                    override_val = "false" if attr == "required" else ""
                else:
                    # Neither user nor repo set this attr (e.g. `process`); don't emit empty
                    # `process=` which would shadow the user's clean/smudge commands.
                    continue
            else:
                override_val = "false" if attr == "required" else ""

            full_key = f"filter.{fname}.{attr}"
            if needs_env_override or "\n" in override_val or "\x00" in override_val:
                env_pairs.append((full_key, override_val))
            else:
                cli_args.extend(("-c", f"{full_key}={override_val}"))

    return FilterOverrides(
        cli_args=tuple(cli_args),
        env_config_pairs=tuple(env_pairs),
        disabled_filters=tuple(disabled_filters),
        block_fetch=block_fetch,
    )


def _effective_git_cwd(cwd: Path, args: Sequence[str]) -> Path:
    """Resolve the effective working directory after any leading ``-C <dir>`` flags."""
    effective = cwd
    idx = 0
    n = len(args)
    while idx < n:
        tok = args[idx]
        if tok == "--":
            break
        if tok == "-C":
            if idx + 1 < n:
                nxt = Path(args[idx + 1])
                effective = nxt if nxt.is_absolute() else (effective / nxt)
            idx += 2
            continue
        if tok.startswith("-C") and len(tok) > 2:
            nxt = Path(tok[2:])
            effective = nxt if nxt.is_absolute() else (effective / nxt)
            idx += 1
            continue
        if tok in _GIT_OPTS_WITH_ARG:
            idx += 2
            continue
        if tok.startswith("-"):
            idx += 1
            continue
        break
    return effective


def build_safe_git_command(
    args: Sequence[str],
    *,
    cwd: Path,
    env: Mapping[str, str] | None = None,
    git_bin: str | None = None,
    inspect_filters: bool | None = None,
    overrides: FilterOverrides | None = None,
) -> tuple[list[str], dict[str, str], FilterOverrides]:
    """Build a hardened Git command argv, env, and filter-override summary."""
    exe = git_bin or "git"
    safe_args = _inject_diff_safety_flags(args)
    _sub_idx, subcmd = _find_git_subcommand(safe_args)

    if overrides is not None:
        eff_overrides = overrides
    else:
        should_inspect = (
            inspect_filters
            if inspect_filters is not None
            else (subcmd not in _NO_FILTER_SUBCOMMANDS)
        )
        probe_cwd = _effective_git_cwd(cwd, safe_args)
        eff_overrides = (
            inspect_repo_filter_overrides(probe_cwd, env=env, git_bin=exe)
            if should_inspect
            else FilterOverrides()
        )

    merged_env = _build_base_env(env, safe_defaults=True)
    _apply_env_config_pairs(merged_env, eff_overrides.env_config_pairs)

    fetch_args: list[str] = []
    if eff_overrides.block_fetch:
        merged_env["GIT_NO_LAZY_FETCH"] = "1"
        fetch_args = ["-c", "protocol.allow=never"]

    cmd = [exe, *SAFE_GIT_CONFIG_ARGS, *fetch_args, *eff_overrides.cli_args, *safe_args]
    return cmd, merged_env, eff_overrides


@overload
def run_safe_git(
    args: Sequence[str],
    *,
    cwd: Path,
    env: Mapping[str, str] | None = None,
    timeout: float = _DEFAULT_GIT_TIMEOUT_SECONDS,
    text: Literal[True] = True,
    check: bool = False,
    git_bin: str | None = None,
    inspect_filters: bool | None = None,
    overrides: FilterOverrides | None = None,
) -> subprocess.CompletedProcess[str]: ...


@overload
def run_safe_git(
    args: Sequence[str],
    *,
    cwd: Path,
    env: Mapping[str, str] | None = None,
    timeout: float = _DEFAULT_GIT_TIMEOUT_SECONDS,
    text: Literal[False],
    check: bool = False,
    git_bin: str | None = None,
    inspect_filters: bool | None = None,
    overrides: FilterOverrides | None = None,
) -> subprocess.CompletedProcess[bytes]: ...


def run_safe_git(
    args: Sequence[str],
    *,
    cwd: Path,
    env: Mapping[str, str] | None = None,
    timeout: float = _DEFAULT_GIT_TIMEOUT_SECONDS,
    text: bool = True,
    check: bool = False,
    git_bin: str | None = None,
    inspect_filters: bool | None = None,
    overrides: FilterOverrides | None = None,
) -> subprocess.CompletedProcess[str] | subprocess.CompletedProcess[bytes]:
    """Run a Git command Mel initiates on its own, blocking repo-local code execution."""
    cmd, merged_env, _overrides = build_safe_git_command(
        args,
        cwd=cwd,
        env=env,
        git_bin=git_bin,
        inspect_filters=inspect_filters,
        overrides=overrides,
    )
    return subprocess.run(
        cmd,
        cwd=str(cwd),
        env=merged_env,
        capture_output=True,
        text=text,
        timeout=timeout,
        check=check,
    )


def popen_safe_git(
    args: Sequence[str],
    *,
    cwd: Path,
    env: Mapping[str, str] | None = None,
    git_bin: str | None = None,
    inspect_filters: bool | None = None,
    overrides: FilterOverrides | None = None,
    stdout: int | None = subprocess.PIPE,
    stderr: int | None = subprocess.PIPE,
) -> subprocess.Popen[bytes]:
    """Start a streaming Git subprocess Mel initiates on its own, blocking repo-local code execution."""
    cmd, merged_env, _overrides = build_safe_git_command(
        args,
        cwd=cwd,
        env=env,
        git_bin=git_bin,
        inspect_filters=inspect_filters,
        overrides=overrides,
    )
    return subprocess.Popen(
        cmd,
        cwd=str(cwd),
        env=merged_env,
        stdout=stdout,
        stderr=stderr,
    )


def run_user_git(
    args: Sequence[str],
    *,
    cwd: Path,
    env: Mapping[str, str] | None = None,
    timeout: float = _DEFAULT_GIT_TIMEOUT_SECONDS,
    check: bool = False,
    git_bin: str | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run an explicit user-clicked Git action (Commit / Push) with hooks, signing, and login intact."""
    exe = git_bin or "git"
    merged_env = _build_base_env(env, safe_defaults=False)
    return subprocess.run(
        [exe, *args],
        cwd=str(cwd),
        env=merged_env,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=check,
    )
