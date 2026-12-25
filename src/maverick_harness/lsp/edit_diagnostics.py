"""Post-edit LSP diagnostics diffing and filtering (M40 Phase 2 / F110)."""

from __future__ import annotations

import asyncio
import time
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from maverick_harness.lsp.config import language_for_path
from maverick_harness.lsp.manager import LspManager
from maverick_harness.lsp.protocol import LspDiagnostic
from maverick_harness.lsp.trust import discover_project_lsp_artifacts

MAX_EDIT_DIAGNOSTICS: int = 10

_PYTHON_MISSING_PACKAGE_CODES: frozenset[str] = frozenset(
    {"reportMissingImports", "reportMissingModuleSource"}
)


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
) -> tuple[list[LspDiagnostic], float] | None:
    """Capture baseline diagnostics before writing ``target``, bounded by the edit timeout.

    Returns ``(before_diags, deadline_monotonic)`` or ``None`` if edit diagnostics
    are disabled, unavailable, or could not be captured safely. Never raises.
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
        return [], deadline

    # Existing file: capture baseline diagnostics using at most half the budget.
    # If baseline capture fails or times out, skip the diff cleanly so we never
    # misreport pre-existing errors as newly introduced.
    pre_budget = min(total_budget * 0.5, max(0.15, deadline - time.monotonic()))
    try:
        before = await asyncio.wait_for(
            manager.diagnostics(lang, target, timeout=pre_budget),
            timeout=pre_budget,
        )
        return before, deadline
    except Exception:  # noqa: BLE001
        return None


async def collect_post_edit_diagnostics(
    manager: LspManager | None,
    target: Path,
    pre_state: tuple[list[LspDiagnostic], float] | None,
) -> str:
    """Compute newly introduced LSP errors on ``target`` after an edit, within the 3s budget.

    Never raises and never returns anything if there are no new errors.
    """
    if manager is None or pre_state is None:
        return ""
    lang = language_for_path(target)
    if lang is None:
        return ""
    before_diags, deadline = pre_state
    remaining = deadline - time.monotonic()
    if remaining <= 0.05:
        return ""

    try:
        after_diags = await asyncio.wait_for(
            manager.diagnostics(lang, target, timeout=remaining),
            timeout=remaining,
        )
    except Exception:  # noqa: BLE001
        return ""

    hide_missing = lang == "python" and has_unapproved_project_python(manager)
    new_errors, total_new = diff_new_edit_errors(
        before_diags,
        after_diags,
        hide_missing_packages=hide_missing,
        max_errors=MAX_EDIT_DIAGNOSTICS,
    )
    if not new_errors:
        return ""

    lines: list[str] = []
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
