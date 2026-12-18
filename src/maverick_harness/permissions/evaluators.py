"""Pluggable stricter-only policy evaluators, TOML rules, and entry-point plugins (M2 Phase 3)."""

from __future__ import annotations

import copy
import fnmatch
import importlib.metadata
import logging
import os
import re
import tomllib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Any, Literal, cast
from urllib.parse import urlparse

from maverick_harness.permissions.provenance import (
    ProvenanceCheckSetting,
    ProvenanceMatch,
    normalize_provenance_check,
)
from maverick_harness.permissions.risk import RiskClass

logger = logging.getLogger(__name__)

POLICY_EVALUATOR_ENTRY_POINT_GROUP = "maverick_harness.policy_evaluators"
MAX_POLICY_REGEX_LENGTH = 500
MAX_POLICY_COMMAND_SEARCH_CHARS = 32_000

_ALLOWED_TOP_LEVEL_KEYS: frozenset[str] = frozenset({"rules", "provenance_check"})
_PROVENANCE_STRICTNESS: dict[ProvenanceCheckSetting, int] = {
    "off": 0,
    "default": 1,
    "always": 2,
}
_ALLOWED_RULE_KEYS: frozenset[str] = frozenset(
    {
        "name",
        "tools",
        "risk",
        "paths",
        "url_hosts",
        "command_regex",
        "modes",
        "decision",
        "reason",
    }
)
_VALID_MODES: frozenset[str] = frozenset({"supervised", "auto_edits", "full_access"})
_VALID_RISKS: frozenset[str] = frozenset(r.value for r in RiskClass)
_MATCHER_KEYS: frozenset[str] = frozenset(
    {"tools", "risk", "paths", "url_hosts", "command_regex", "modes"}
)


class Decision(StrEnum):
    """Outcome of evaluating a tool call against the permission policy."""

    ALLOW = "allow"
    ASK = "ask"
    DENY = "deny"


PermissionMode = Literal["supervised", "auto_edits", "full_access"]


@dataclass(frozen=True)
class PolicyResult:
    """Rich outcome of evaluating a tool call against PermissionPolicy."""

    decision: Decision
    reason: str
    risk_class: RiskClass
    source: str
    once_only: bool = False
    provenance_matches: tuple[ProvenanceMatch, ...] = ()


@dataclass(frozen=True)
class PolicyContext:
    """Read-only context passed to policy evaluators after the built-in decision."""

    tool_name: str
    args: Mapping[str, Any]
    risk_class: RiskClass
    mode: PermissionMode
    workspace_root: Path | None
    base_decision: Decision
    base_reason: str
    base_source: str


EvaluatorVerdict = tuple[Decision, str] | Decision | PolicyResult | None
PolicyEvaluatorFn = Callable[[PolicyContext], EvaluatorVerdict]


@dataclass(frozen=True)
class NamedPolicyEvaluator:
    """A registered policy evaluator with provenance metadata for status/audit."""

    name: str
    fn: PolicyEvaluatorFn
    origin: str = "python"
    detail: str = ""
    broken: bool = False


@dataclass(frozen=True)
class PolicyLoadResult:
    """Loaded evaluators and warnings produced by TOML files or entry-point plugins."""

    evaluators: tuple[NamedPolicyEvaluator, ...] = ()
    warnings: tuple[str, ...] = ()
    provenance_check: ProvenanceCheckSetting | None = None


def freeze_args(args: Mapping[str, Any]) -> Mapping[str, Any]:
    """Return a deeply read-only copy of tool arguments so evaluators cannot mutate calls."""

    def _freeze(val: Any) -> Any:
        if isinstance(val, Mapping):
            return MappingProxyType({k: _freeze(v) for k, v in val.items()})
        if isinstance(val, list):
            return tuple(_freeze(v) for v in val)
        if isinstance(val, tuple):
            return tuple(_freeze(v) for v in val)
        if isinstance(val, (set, frozenset)):
            return frozenset(_freeze(v) for v in val)
        if isinstance(val, (str, int, float, bool, bytes, type(None))):
            return val
        try:
            return copy.deepcopy(val)
        except Exception:  # noqa: BLE001
            return val

    return MappingProxyType({k: _freeze(v) for k, v in args.items()})


def _read_brace_quantifier_max(pattern: str, start: int) -> tuple[int | None, int]:
    """Parse ``{m}``, ``{m,}``, or ``{m,n}`` starting at ``start``.

    Returns ``(max_repeat, end_index)`` where ``max_repeat`` is ``None`` for
    unbounded upper limits (``{m,}``), or ``(-1, start)`` if not a valid quantifier.
    """
    m = re.match(r"\{(\d+)(?:,(\d*))?\}", pattern[start:])
    if m is None:
        return -1, start
    low = int(m.group(1))
    high_str = m.group(2)
    end = start + m.end()
    if high_str is None:
        return low, end
    if high_str == "":
        return None, end
    return int(high_str), end


def _has_nested_quantifier(pattern: str) -> bool:
    """Return True if ``pattern`` contains nested repeating quantifiers (ReDoS risk)."""
    # Stack of frames; each frame tracks whether anything inside it contains a repeat (> 1).
    group_has_repeat: list[bool] = [False]
    in_char_class = False
    i = 0
    n = len(pattern)

    while i < n:
        ch = pattern[i]
        if ch == "\\":
            i += 2
            continue
        if in_char_class:
            if ch == "]":
                in_char_class = False
            i += 1
            continue
        if ch == "[":
            in_char_class = True
            i += 1
            if i < n and pattern[i] == "^":
                i += 1
            if i < n and pattern[i] == "]":
                i += 1
            continue
        if ch == "(":
            group_has_repeat.append(False)
            i += 1
            continue
        if ch == ")":
            inner_repeat = (
                group_has_repeat.pop() if len(group_has_repeat) > 1 else False
            )
            i += 1
            # Check if a repeating quantifier immediately follows the closing ')'
            outer_is_repeat = False
            if i < n and pattern[i] in {"*", "+"}:
                outer_is_repeat = True
                i += 1
                if i < n and pattern[i] in {"?", "+"}:
                    i += 1
            elif i < n and pattern[i] == "{":
                max_rep, end = _read_brace_quantifier_max(pattern, i)
                if max_rep != -1:
                    if max_rep is None or max_rep > 1:
                        outer_is_repeat = True
                    i = end
                    if i < n and pattern[i] in {"?", "+"}:
                        i += 1
            if outer_is_repeat and inner_repeat:
                return True
            if outer_is_repeat or inner_repeat:
                group_has_repeat[-1] = True
            continue
        if ch in {"*", "+"}:
            group_has_repeat[-1] = True
            i += 1
            if i < n and pattern[i] in {"?", "+"}:
                i += 1
            continue
        if ch == "{":
            max_rep, end = _read_brace_quantifier_max(pattern, i)
            if max_rep != -1:
                if max_rep is None or max_rep > 1:
                    group_has_repeat[-1] = True
                i = end
                if i < n and pattern[i] in {"?", "+"}:
                    i += 1
                continue
        i += 1

    return False


def _result_rank(decision: Decision, once_only: bool) -> int:
    """Strictness rank: ALLOW (0) < mode ASK (1) < once-only ASK (2) < DENY (3)."""
    if decision is Decision.DENY:
        return 3
    if decision is Decision.ASK:
        return 2 if once_only else 1
    return 0


def _normalize_verdict(
    verdict: EvaluatorVerdict,
    evaluator_name: str,
    risk_class: RiskClass,
) -> PolicyResult | None:
    if verdict is None:
        return None
    if isinstance(verdict, PolicyResult):
        decision = verdict.decision
        reason = (
            verdict.reason
            or f"Policy evaluator '{evaluator_name}' returned {decision.value}."
        )
        source = verdict.source or f"evaluator:{evaluator_name}"
        once_only = True if decision is Decision.ASK else verdict.once_only
        return PolicyResult(
            decision=decision,
            reason=reason,
            risk_class=risk_class,
            source=source,
            once_only=once_only,
        )
    if isinstance(verdict, Decision):
        return PolicyResult(
            decision=verdict,
            reason=f"Policy evaluator '{evaluator_name}' returned {verdict.value}.",
            risk_class=risk_class,
            source=f"evaluator:{evaluator_name}",
            once_only=verdict is Decision.ASK,
        )
    if (
        isinstance(verdict, tuple)
        and len(verdict) == 2
        and isinstance(verdict[0], Decision)
        and isinstance(verdict[1], str)
    ):
        dec, reason = verdict
        return PolicyResult(
            decision=dec,
            reason=reason
            or f"Policy evaluator '{evaluator_name}' returned {dec.value}.",
            risk_class=risk_class,
            source=f"evaluator:{evaluator_name}",
            once_only=dec is Decision.ASK,
        )
    raise TypeError(
        f"Policy evaluator '{evaluator_name}' returned invalid verdict: {verdict!r}"
    )


def apply_evaluators(
    base: PolicyResult,
    ctx: PolicyContext,
    evaluators: Sequence[NamedPolicyEvaluator],
) -> PolicyResult:
    """Run all evaluators on top of ``base``, keeping only strictly tighter outcomes.

    Hard denies are already maximally strict and always take precedence.
    An evaluator that raises fails closed to a once-only ``ASK`` naming the evaluator.
    """
    if base.decision is Decision.DENY or not evaluators:
        return base

    best = base
    best_rank = _result_rank(best.decision, best.once_only)

    for ev in evaluators:
        try:
            raw_verdict = ev.fn(ctx)
            candidate = _normalize_verdict(raw_verdict, ev.name, base.risk_class)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Policy evaluator '%s' raised an error: %s", ev.name, exc)
            candidate = PolicyResult(
                decision=Decision.ASK,
                reason=f"Policy evaluator '{ev.name}' failed ({exc}); failing closed.",
                risk_class=base.risk_class,
                source=f"evaluator:{ev.name}",
                once_only=True,
            )

        if candidate is None:
            continue
        cand_rank = _result_rank(candidate.decision, candidate.once_only)
        if cand_rank > best_rank:
            best = candidate
            best_rank = cand_rank

    return best


def make_fail_closed_evaluator(
    name: str,
    warning_detail: str,
    *,
    origin: str,
) -> NamedPolicyEvaluator:
    """Build an evaluator that asks on every non-read tool while leaving reads allowed."""

    def _fail_closed(ctx: PolicyContext) -> EvaluatorVerdict:
        if ctx.risk_class is RiskClass.READ:
            return None
        return (
            Decision.ASK,
            f"Failing closed ({name}): {warning_detail}",
        )

    return NamedPolicyEvaluator(
        name=name,
        fn=_fail_closed,
        origin=origin,
        detail=f"FAILED (fail-closed): {warning_detail}",
        broken=True,
    )


# ---------------------------------------------------------------------------
# TOML rules files (~/.maverick/policy.toml & <repo>/.maverick/policy.toml)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _CompiledRule:
    name: str
    decision: Decision
    reason: str
    tools: tuple[str, ...] = ()
    risks: frozenset[RiskClass] = frozenset()
    paths: tuple[str, ...] = ()
    url_hosts: tuple[str, ...] = ()
    command_regex: re.Pattern[str] | None = None
    modes: frozenset[str] = frozenset()


def _normalize_host_label_to_idna(label: str) -> str:
    """Convert a non-wildcard DNS label to lowercase ASCII punycode (IDNA)."""
    if not label or any(ch in label for ch in "*?[]"):
        return label.lower()
    if label.isascii():
        return label.lower()
    try:
        return label.encode("idna").decode("ascii").lower()
    except UnicodeError:
        return label.lower()


def _normalize_host_pattern(pattern: str) -> str:
    cleaned = pattern.strip().lower().rstrip(".")
    if not cleaned:
        return ""
    if not any(ch in cleaned for ch in "*?[]"):
        if cleaned.isascii():
            return cleaned
        try:
            return cleaned.encode("idna").decode("ascii").lower()
        except UnicodeError:
            return cleaned
    return ".".join(_normalize_host_label_to_idna(part) for part in cleaned.split("."))


def _extract_url_host(raw_url: str) -> str | None:
    try:
        parsed = urlparse(raw_url.strip())
    except ValueError:
        return None
    host = parsed.hostname
    if not host:
        return None
    cleaned = host.strip().lower().rstrip(".")
    if not cleaned:
        return None
    if cleaned.isascii():
        return cleaned
    try:
        return cleaned.encode("idna").decode("ascii").lower()
    except UnicodeError:
        return cleaned


def _host_matches(host: str, pattern: str) -> bool:
    if not host or not pattern:
        return False
    return host == pattern or fnmatch.fnmatchcase(host, pattern)


def _normalize_glob_path(path_str: str) -> str:
    posix = path_str.strip().replace("\\", "/")
    norm = os.path.normpath(posix)
    if norm == ".":
        return ""
    while norm.startswith("./"):
        norm = norm[2:]
    return norm


def _glob_matches_path(candidate: str, pattern: str) -> bool:
    cand = candidate.lstrip("/")
    pat = _normalize_glob_path(pattern).lstrip("/")
    if not cand or not pat:
        return False
    if fnmatch.fnmatchcase(cand, pat):
        return True
    if pat.endswith("/**"):
        prefix = pat[:-3]
        if cand == prefix or cand.startswith(prefix + "/"):
            return True
    return "**/" in pat and fnmatch.fnmatchcase(cand, pat.replace("**/", ""))


def _candidate_rel_paths(raw_path: str, workspace_root: Path | None) -> list[str]:
    cleaned = raw_path.strip()
    if not cleaned:
        return []
    candidates: list[str] = []

    posix_norm = _normalize_glob_path(cleaned)
    if workspace_root is not None:
        ws_resolved = workspace_root.resolve()
        ws_variants = [ws_resolved]
        if workspace_root not in ws_variants:
            ws_variants.append(workspace_root)
        norm_pure = PurePosixPath(posix_norm)
        if norm_pure.is_absolute():
            for ws in ws_variants:
                ws_pure = PurePosixPath(os.path.normpath(ws.as_posix()))
                if norm_pure == ws_pure or norm_pure.is_relative_to(ws_pure):
                    rel = norm_pure.relative_to(ws_pure).as_posix()
                    if rel and rel != "." and rel not in candidates:
                        candidates.append(rel)
                    break
        elif posix_norm and posix_norm not in candidates:
            candidates.append(posix_norm)

        # Also check symlink-resolved path relative to workspace_root
        try:
            p = Path(cleaned)
            if not p.is_absolute():
                p = ws_resolved / cleaned
            resolved = p.resolve()
            if resolved.is_relative_to(ws_resolved):
                rel_res = resolved.relative_to(ws_resolved).as_posix()
                if rel_res and rel_res != "." and rel_res not in candidates:
                    candidates.append(rel_res)
            else:
                res_str = resolved.as_posix()
                if res_str not in candidates:
                    candidates.append(res_str)
        except OSError:
            pass
    elif posix_norm:
        candidates.append(posix_norm)

    return candidates


def _rule_match_reason(rule: _CompiledRule, ctx: PolicyContext) -> str | None:
    """Return the matched reason string if ``rule`` applies to ``ctx``, else None."""
    if rule.modes and ctx.mode not in rule.modes:
        return None
    if rule.risks and ctx.risk_class not in rule.risks:
        return None
    if rule.tools and not any(
        fnmatch.fnmatchcase(ctx.tool_name, pat) for pat in rule.tools
    ):
        return None
    if rule.paths:
        raw_path = ctx.args.get("path")
        if not isinstance(raw_path, str) or not raw_path.strip():
            return None
        rels = _candidate_rel_paths(raw_path, ctx.workspace_root)
        if not any(_glob_matches_path(rel, pat) for rel in rels for pat in rule.paths):
            return None
    if rule.url_hosts:
        raw_url = ctx.args.get("url")
        if not isinstance(raw_url, str) or not raw_url.strip():
            return None
        host = _extract_url_host(raw_url)
        if not host or not any(_host_matches(host, pat) for pat in rule.url_hosts):
            return None
    if rule.command_regex is not None:
        if ctx.tool_name != "run_bash":
            return None
        cmd = ctx.args.get("command")
        if not isinstance(cmd, str):
            return None
        if len(cmd) > MAX_POLICY_COMMAND_SEARCH_CHARS:
            return (
                f"command is longer than {MAX_POLICY_COMMAND_SEARCH_CHARS} characters, "
                "too long to check safely; split it into smaller commands"
            )
        if rule.command_regex.search(cmd) is None:
            return None
    return rule.reason


def _validate_str_list(value: Any, field_name: str, rule_label: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(
        isinstance(item, str) and item.strip() for item in value
    ):
        raise ValueError(
            f"Rule {rule_label}: '{field_name}' must be a list of non-empty strings."
        )
    return tuple(item.strip() for item in value)


def _compile_rule(raw: Any, index: int) -> _CompiledRule:
    if not isinstance(raw, dict):
        raise TypeError(f"rules[{index}] must be a TOML table.")
    unknown_keys = set(raw.keys()) - _ALLOWED_RULE_KEYS
    if unknown_keys:
        raise ValueError(
            f"rules[{index}] has unknown field(s): {', '.join(sorted(unknown_keys))}."
        )

    name = raw.get("name")
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"rules[{index}] must have a non-empty string 'name'.")
    name = name.strip()
    rule_label = f"'{name}' (rules[{index}])"

    decision_raw = raw.get("decision")
    if decision_raw == "allow":
        raise ValueError(
            f"Rule {rule_label}: decision='allow' is forbidden (policy rules can only tighten)."
        )
    if decision_raw not in {"ask", "deny"}:
        raise ValueError(
            f"Rule {rule_label}: 'decision' must be 'ask' or 'deny', got {decision_raw!r}."
        )
    decision = Decision(decision_raw)

    reason_raw = raw.get("reason", "")
    if not isinstance(reason_raw, str):
        raise TypeError(f"Rule {rule_label}: 'reason' must be a string.")
    reason = reason_raw.strip() or f"Policy rule '{name}' triggered ({decision.value})."

    if not any(k in raw for k in _MATCHER_KEYS):
        raise ValueError(
            f"Rule {rule_label}: must specify at least one matcher "
            "(tools, risk, paths, url_hosts, command_regex, or modes)."
        )

    tools: tuple[str, ...] = ()
    if "tools" in raw:
        tools = _validate_str_list(raw["tools"], "tools", rule_label)

    risks: frozenset[RiskClass] = frozenset()
    if "risk" in raw:
        risk_strs = _validate_str_list(raw["risk"], "risk", rule_label)
        invalid = [r for r in risk_strs if r not in _VALID_RISKS]
        if invalid:
            raise ValueError(
                f"Rule {rule_label}: unknown risk class(es): {', '.join(invalid)}."
            )
        risks = frozenset(RiskClass(r) for r in risk_strs)

    paths: tuple[str, ...] = ()
    if "paths" in raw:
        paths = _validate_str_list(raw["paths"], "paths", rule_label)

    url_hosts: tuple[str, ...] = ()
    if "url_hosts" in raw:
        raw_hosts = _validate_str_list(raw["url_hosts"], "url_hosts", rule_label)
        normalized_hosts = tuple(_normalize_host_pattern(h) for h in raw_hosts)
        if any(not h for h in normalized_hosts):
            raise ValueError(
                f"Rule {rule_label}: 'url_hosts' entries must be non-empty host patterns."
            )
        url_hosts = normalized_hosts

    modes: frozenset[str] = frozenset()
    if "modes" in raw:
        mode_strs = _validate_str_list(raw["modes"], "modes", rule_label)
        invalid_modes = [m for m in mode_strs if m not in _VALID_MODES]
        if invalid_modes:
            raise ValueError(
                f"Rule {rule_label}: unknown mode(s): {', '.join(invalid_modes)}."
            )
        modes = frozenset(mode_strs)

    command_regex: re.Pattern[str] | None = None
    if "command_regex" in raw:
        regex_raw = raw["command_regex"]
        if not isinstance(regex_raw, str) or not regex_raw:
            raise ValueError(
                f"Rule {rule_label}: 'command_regex' must be a non-empty string."
            )
        if len(regex_raw) > MAX_POLICY_REGEX_LENGTH:
            raise ValueError(
                f"Rule {rule_label}: 'command_regex' exceeds {MAX_POLICY_REGEX_LENGTH} chars."
            )
        if _has_nested_quantifier(regex_raw):
            raise ValueError(
                f"Rule {rule_label}: 'command_regex' contains nested repeating quantifiers (ReDoS risk)."
            )
        try:
            command_regex = re.compile(regex_raw)
        except re.error as exc:
            raise ValueError(
                f"Rule {rule_label}: invalid command_regex ({exc})."
            ) from exc

    return _CompiledRule(
        name=name,
        decision=decision,
        reason=reason,
        tools=tools,
        risks=risks,
        paths=paths,
        url_hosts=url_hosts,
        command_regex=command_regex,
        modes=modes,
    )


def default_user_policy_path() -> Path:
    """Return the default per-user policy rules file path (~/.maverick/policy.toml)."""
    return Path.home() / ".maverick" / "policy.toml"


def load_policy_rules_file(
    path: Path,
    *,
    source_name: str,
    origin: str,
) -> PolicyLoadResult:
    """Load and compile a TOML policy rules file. Fails closed if the file is broken."""
    if not path.exists():
        return PolicyLoadResult()

    try:
        raw_bytes = path.read_bytes()
        data = tomllib.loads(raw_bytes.decode("utf-8"))
        if not isinstance(data, dict):
            raise TypeError("Top-level TOML document must be a table.")
        unknown_top = set(data.keys()) - _ALLOWED_TOP_LEVEL_KEYS
        if unknown_top:
            raise ValueError(
                f"Unknown top-level key(s): {', '.join(sorted(unknown_top))}."
            )
        raw_prov = data.get("provenance_check")
        file_provenance: ProvenanceCheckSetting | None = None
        if raw_prov is not None:
            if not isinstance(raw_prov, str):
                raise TypeError(
                    "'provenance_check' must be a string ('off', 'default', or 'always')."
                )
            file_provenance = normalize_provenance_check(raw_prov)
        raw_rules = data.get("rules", [])
        if not isinstance(raw_rules, list):
            raise TypeError("'rules' must be an array of tables ([[rules]]).")
        compiled = tuple(_compile_rule(item, idx) for idx, item in enumerate(raw_rules))
    except Exception as exc:  # noqa: BLE001
        warning = f"Policy file '{path}' failed to load ({exc}); non-read tools will require approval."
        logger.warning("%s", warning)
        return PolicyLoadResult(
            evaluators=(
                make_fail_closed_evaluator(
                    f"broken:{source_name}",
                    f"{path}: {exc}",
                    origin=origin,
                ),
            ),
            warnings=(warning,),
        )

    if not compiled:
        return PolicyLoadResult(provenance_check=file_provenance)

    rule_names = ", ".join(r.name for r in compiled)

    def _eval_rules(ctx: PolicyContext) -> EvaluatorVerdict:
        best_result: PolicyResult | None = None
        best_rank = -1
        for rule in compiled:
            matched_reason = _rule_match_reason(rule, ctx)
            if matched_reason is None:
                continue
            cand = PolicyResult(
                decision=rule.decision,
                reason=f"[{rule.name}] {matched_reason}",
                risk_class=ctx.risk_class,
                source=f"evaluator:{source_name}:{rule.name}",
                once_only=rule.decision is Decision.ASK,
            )
            rank = _result_rank(cand.decision, cand.once_only)
            if rank > best_rank:
                best_result = cand
                best_rank = rank
        return best_result

    return PolicyLoadResult(
        evaluators=(
            NamedPolicyEvaluator(
                name=source_name,
                fn=_eval_rules,
                origin=origin,
                detail=f"{len(compiled)} rule(s) from {path} ({rule_names})",
            ),
        ),
        warnings=(),
        provenance_check=file_provenance,
    )


def load_policy_files(
    *,
    workspace_root: Path | None = None,
    user_policy_path: Path | None = None,
    load_user_file: bool = True,
    load_project_file: bool = True,
) -> PolicyLoadResult:
    """Load ~/.maverick/policy.toml and/or <workspace>/.maverick/policy.toml."""
    evaluators: list[NamedPolicyEvaluator] = []
    warnings: list[str] = []
    seen_paths: set[Path] = set()
    effective_provenance: ProvenanceCheckSetting | None = None

    if load_user_file:
        user_path = (
            user_policy_path
            if user_policy_path is not None
            else default_user_policy_path()
        )
        if user_path.exists():
            resolved_user = user_path.resolve()
            seen_paths.add(resolved_user)
            res = load_policy_rules_file(
                user_path, source_name="user_policy", origin="user_file"
            )
            evaluators.extend(res.evaluators)
            warnings.extend(res.warnings)
            if res.provenance_check is not None:
                effective_provenance = res.provenance_check

    if load_project_file and workspace_root is not None:
        proj_path = workspace_root / ".maverick" / "policy.toml"
        if proj_path.exists():
            resolved_proj = proj_path.resolve()
            if resolved_proj not in seen_paths:
                seen_paths.add(resolved_proj)
                res = load_policy_rules_file(
                    proj_path, source_name="project_policy", origin="project_file"
                )
                evaluators.extend(res.evaluators)
                warnings.extend(res.warnings)
                if res.provenance_check is not None:
                    baseline: ProvenanceCheckSetting = effective_provenance or "default"
                    if (
                        _PROVENANCE_STRICTNESS[res.provenance_check]
                        > _PROVENANCE_STRICTNESS[baseline]
                    ):
                        effective_provenance = res.provenance_check
                    elif (
                        _PROVENANCE_STRICTNESS[res.provenance_check]
                        < _PROVENANCE_STRICTNESS[baseline]
                    ):
                        warnings.append(
                            f"Ignored project policy '{proj_path}' attempt to relax "
                            f"provenance_check to '{res.provenance_check}' "
                            f"(keeping '{baseline}')."
                        )

    return PolicyLoadResult(
        evaluators=tuple(evaluators),
        warnings=tuple(warnings),
        provenance_check=effective_provenance,
    )


# ---------------------------------------------------------------------------
# Installed package entry points (maverick_harness.policy_evaluators)
# ---------------------------------------------------------------------------


def load_entry_point_evaluators(
    *,
    group: str = POLICY_EVALUATOR_ENTRY_POINT_GROUP,
) -> PolicyLoadResult:
    """Discover and load policy evaluators from installed package entry points."""
    evaluators: list[NamedPolicyEvaluator] = []
    warnings: list[str] = []
    try:
        eps = importlib.metadata.entry_points(group=group)
    except Exception as exc:  # noqa: BLE001
        warning = f"Failed to discover policy evaluator entry points ({exc}); non-read tools will require approval."
        logger.warning("%s", warning)
        return PolicyLoadResult(
            evaluators=(
                make_fail_closed_evaluator(
                    "broken:plugins",
                    str(exc),
                    origin="entry_point",
                ),
            ),
            warnings=(warning,),
        )

    for ep in eps:
        try:
            loaded = ep.load()
            if isinstance(loaded, NamedPolicyEvaluator):
                evaluators.append(loaded)
            elif callable(loaded):
                evaluators.append(
                    NamedPolicyEvaluator(
                        name=ep.name,
                        fn=cast(PolicyEvaluatorFn, loaded),
                        origin="entry_point",
                        detail=f"plugin {ep.value}",
                    )
                )
            else:
                raise TypeError(
                    f"Entry point '{ep.name}' ({ep.value}) is not callable."
                )
        except Exception as exc:  # noqa: BLE001
            warning = (
                f"Policy evaluator plugin '{ep.name}' failed to load ({exc}); "
                "non-read tools will require approval."
            )
            logger.warning("%s", warning)
            warnings.append(warning)
            evaluators.append(
                make_fail_closed_evaluator(
                    f"broken:plugin:{ep.name}",
                    f"plugin '{ep.name}': {exc}",
                    origin="entry_point",
                )
            )

    return PolicyLoadResult(evaluators=tuple(evaluators), warnings=tuple(warnings))


def format_policy_status(
    evaluators: Sequence[NamedPolicyEvaluator],
    warnings: Sequence[str],
) -> list[str]:
    """Format loaded policy evaluators and warnings for /status and `mel doctor`."""
    lines: list[str] = []
    for ev in evaluators:
        suffix = f" — {ev.detail}" if ev.detail else ""
        lines.append(f"  - {ev.name} [{ev.origin}]{suffix}")
    for w in warnings:
        lines.append(f"  ! WARNING: {w}")
    return lines
