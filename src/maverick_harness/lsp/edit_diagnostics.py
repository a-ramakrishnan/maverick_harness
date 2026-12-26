"""Post-edit LSP diagnostics diffing and filtering (M40 Phase 2 / F110, F114, F115)."""

from __future__ import annotations

import asyncio
import difflib
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from maverick_harness.lsp.config import LspLanguage, language_for_path
from maverick_harness.lsp.manager import LspManager
from maverick_harness.lsp.protocol import LspDiagnostic
from maverick_harness.lsp.trust import discover_project_lsp_artifacts

MAX_EDIT_DIAGNOSTICS: int = 10

_PYTHON_MISSING_PACKAGE_CODES: frozenset[str] = frozenset(
    {"reportMissingImports", "reportMissingModuleSource"}
)


@dataclass(frozen=True)
class PreEditDiagnosticsState:
    """State captured before writing a file for post-edit LSP error diffing."""

    language: LspLanguage
    before_diags: list[LspDiagnostic]
    deadline: float
    status: Literal["ready", "warming_up", "unconfirmed"] = "ready"
    before_text: str | None = None


def _changed_line_numbers(before_text: str, after_text: str) -> set[int]:
    """Return 1-indexed line numbers in ``after_text`` that were inserted or modified."""
    before_lines = before_text.splitlines()
    after_lines = after_text.splitlines()
    changed: set[int] = set()
    matcher = difflib.SequenceMatcher(None, before_lines, after_lines)
    for tag, _i1, _i2, j1, j2 in matcher.get_opcodes():
        if tag in {"replace", "insert"}:
            changed.update(range(j1 + 1, j2 + 1))
    return changed


def is_missing_package_diagnostic(diag: LspDiagnostic) -> bool:
    """Return True if ``diag`` looks like a missing-import / missing-package error."""
    if diag.code in _PYTHON_MISSING_PACKAGE_CODES:
        return True
    msg_low = diag.message.lower()
    return (
        "could not be resolved" in msg_low
        or "could not be resolved from source" in msg_low
    )


def has_unapproved_project_python(manager: LspManager) -> bool:
    """Return True if the workspace has a project ``.venv`` Python that isn't approved yet."""
    artifacts = discover_project_lsp_artifacts(manager.workspace_root)
    if artifacts.project_python is None:
        return False
    resolved = manager.resolve("python")
    return resolved.approval_state != "approved"


def _diag_signature(diag: LspDiagnostic) -> tuple[str, str, str, str]:
    return (diag.severity, diag.source, diag.code, diag.message.strip())


def diff_new_edit_errors(
    before: Sequence[LspDiagnostic],
    after: Sequence[LspDiagnostic],
    *,
    hide_missing_packages: bool = False,
    max_errors: int = MAX_EDIT_DIAGNOSTICS,
) -> tuple[list[LspDiagnostic], int]:
    """Return ``(new_errors_capped, total_new_count)`` introduced by an edit.

    Only ``error`` severity diagnostics are considered. Old errors that merely
    shifted lines because of insertions/deletions above them are matched by
    signature multiset and excluded so only genuinely new errors are surfaced.
    """
    before_errs = [
        d
        for d in before
        if d.severity == "error"
        and not (hide_missing_packages and is_missing_package_diagnostic(d))
    ]
    after_errs = [
        d
        for d in after
        if d.severity == "error"
        and not (hide_missing_packages and is_missing_package_diagnostic(d))
    ]
    if not after_errs:
        return [], 0

    sig_counts: Counter[tuple[str, str, str, str]] = Counter(
        _diag_signature(d) for d in before_errs
    )
    exact_counts: Counter[tuple[int, tuple[str, str, str, str]]] = Counter(
        (d.line, _diag_signature(d)) for d in before_errs
    )

    # Pass 1: consume errors still at the exact same line & signature.
    remaining: list[LspDiagnostic] = []
    for d in after_errs:
        sig = _diag_signature(d)
        if exact_counts[(d.line, sig)] > 0:
            exact_counts[(d.line, sig)] -= 1
            sig_counts[sig] -= 1
        else:
            remaining.append(d)

    # Pass 2: consume pre-existing errors that only shifted to another line.
    new_errors: list[LspDiagnostic] = []
    for d in remaining:
        sig = _diag_signature(d)
        if sig_counts[sig] > 0:
            sig_counts[sig] -= 1
        else:
            new_errors.append(d)

    return new_errors[:max_errors], len(new_errors)


async def capture_pre_edit_diagnostics(
    manager: LspManager | None,
    target: Path,
) -> PreEditDiagnosticsState | None:
    """Capture baseline diagnostics before writing ``target``, bounded by the edit timeout.

    F114: Server startup runs in a shielded background task on ``LspManager`` so
    timing out here NEVER cancels or kills a server that is still starting.
    F115: If a push-only server returns an unconfirmed empty first list, marks
    status ``"unconfirmed"`` so post-edit diffing skips comparison rather than
    reporting pre-existing errors as new.
    """
    if manager is None or manager.is_docker_sandbox:
        return None
    if not manager.config.enabled or not manager.config.diagnostics_on_edit:
        return None
    lang = language_for_path(target)
    if lang is None or manager.is_disabled_after_crash(lang):
        return None
    resolved = manager.resolve(lang)
    if resolved.command is None:
        return None

    total_budget = max(0.1, float(manager.config.edit_diagnostics_timeout_seconds))
    deadline = time.monotonic() + total_budget

    # Brand-new file: baseline is empty (0 errors before creation).
    if not target.is_file():
        return PreEditDiagnosticsState(
            language=lang, before_diags=[], deadline=deadline, status="ready"
        )

    # Fast path: reuse already-confirmed cached diagnostics in 0ms when file is unchanged!
    cached = manager.get_cached_diagnostics(lang, target)
    if cached is not None:
        cached_diags, cached_confirmed = cached
        if cached_confirmed:
            return PreEditDiagnosticsState(
                language=lang,
                before_diags=cached_diags,
                deadline=deadline,
                status="ready",
            )

    # Existing file: capture baseline diagnostics using at most ~60% of total budget.
    # Because LspManager._ensure_client shields its start_task, timing out here
    # leaves a warming server running in the background instead of killing it (F114).
    pre_budget = min(total_budget * 0.6, max(0.15, deadline - time.monotonic()))
    try:
        before, confirmed = await asyncio.wait_for(
            manager.diagnostics_with_status(lang, target, timeout=pre_budget),
            timeout=pre_budget,
        )
    except TimeoutError:
        return PreEditDiagnosticsState(
            language=lang,
            before_diags=[],
            deadline=deadline,
            status="warming_up",
        )
    except Exception:  # noqa: BLE001
        return None

    if not confirmed:
        # F115: Baseline wasn't confirmed (e.g. push-only server sent only a single
        # empty `[]`). Save the pre-edit text so post-edit checking skips untouched
        # lines (never misreporting pre-existing errors as new) while still catching
        # errors introduced directly on edited lines in clean files (e.g. TypeScript).
        before_text: str | None = None
        try:
            before_text = target.read_text(encoding="utf-8", errors="replace")
        except OSError:
            before_text = None
        return PreEditDiagnosticsState(
            language=lang,
            before_diags=[],
            deadline=deadline,
            status="unconfirmed",
            before_text=before_text,
        )

    return PreEditDiagnosticsState(
        language=lang, before_diags=before, deadline=deadline, status="ready"
    )


def _display_path(target: Path, workspace_root: Path) -> str:
    """Return ``target`` relative to ``workspace_root`` as POSIX path (F120)."""
    try:
        return target.resolve().relative_to(workspace_root.resolve()).as_posix()
    except ValueError:
        return target.name


async def collect_post_edit_diagnostics(
    manager: LspManager | None,
    target: Path,
    pre_state: PreEditDiagnosticsState | None,
) -> str:
    """Compute newly introduced LSP errors on ``target`` after an edit, within the 3s budget.

    Never raises and never blocks an edit beyond the configured timeout.
    """
    if manager is None or pre_state is None:
        return ""
    lang = pre_state.language
    display_path = _display_path(target, manager.workspace_root)
    if pre_state.status == "warming_up":
        manager.warm_file_in_background(lang, target)
        return (
            f"ℹ️ LSP note: {lang} language server is still warming up; "
            f"run lsp(action='diagnostics', path='{display_path}') to check for type errors."
        )

    changed_lines: set[int] | None = None
    if pre_state.status == "unconfirmed":
        # F115: Baseline wasn't confirmed. Skip full-file comparison so untouched
        # pre-existing errors are never reported as new; only check lines directly
        # inserted or modified by this edit.
        if pre_state.before_text is None:
            return ""
        try:
            after_text = target.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return ""
        changed_lines = _changed_line_numbers(pre_state.before_text, after_text)
        if not changed_lines:
            return ""

    remaining = pre_state.deadline - time.monotonic()
    if remaining <= 0.05:
        if pre_state.status == "unconfirmed":
            return ""
        manager.warm_file_in_background(lang, target)
        return (
            f"ℹ️ LSP note: {lang} LSP check did not finish within "
            f"{manager.config.edit_diagnostics_timeout_seconds:g}s; "
            f"run lsp(action='diagnostics', path='{display_path}') to check for type errors."
        )

    try:
        after_diags, _confirmed = await asyncio.wait_for(
            manager.diagnostics_with_status(lang, target, timeout=remaining),
            timeout=remaining,
        )
    except TimeoutError:
        if pre_state.status == "unconfirmed":
            return ""
        manager.warm_file_in_background(lang, target)
        return (
            f"ℹ️ LSP note: {lang} LSP check did not finish within "
            f"{manager.config.edit_diagnostics_timeout_seconds:g}s; "
            f"run lsp(action='diagnostics', path='{display_path}') to check for type errors."
        )
    except Exception:  # noqa: BLE001
        return ""

    hide_missing = lang == "python" and has_unapproved_project_python(manager)
    if changed_lines is not None:
        scoped_after = [d for d in after_diags if d.line in changed_lines]
        new_errors, total_new = diff_new_edit_errors(
            [],
            scoped_after,
            hide_missing_packages=hide_missing,
            max_errors=MAX_EDIT_DIAGNOSTICS,
        )
    else:
        new_errors, total_new = diff_new_edit_errors(
            pre_state.before_diags,
            after_diags,
            hide_missing_packages=hide_missing,
            max_errors=MAX_EDIT_DIAGNOSTICS,
        )
    if not new_errors:
        return ""

    lines: list[str] = ["⚠️ New LSP errors:"]
    for d in new_errors:
        meta_parts = [p for p in (d.source, d.code) if p]
        meta = f" ({':'.join(meta_parts)})" if meta_parts else ""
        lines.append(f"  line {d.line} [{d.severity}]{meta}: {d.message}")
    if total_new > len(new_errors):
        lines.append(
            f"  ... ({total_new - len(new_errors)} more new error(s) omitted; "
            "run lsp(action='diagnostics', ...) to inspect all)"
        )
    return "\n".join(lines)
