"""LSP configuration, language mapping, and install hints (M40)."""

from __future__ import annotations

import logging
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

logger = logging.getLogger(__name__)

LspLanguage = Literal["python", "typescript"]

SUPPORTED_LANGUAGES: tuple[LspLanguage, ...] = ("python", "typescript")

DEFAULT_IDLE_TIMEOUT_SECONDS: float = 900.0  # 15 minutes
DEFAULT_STARTUP_TIMEOUT_SECONDS: float = 10.0  # 10s to initialize
DEFAULT_REQUEST_TIMEOUT_SECONDS: float = 10.0  # 10s per lookup
DEFAULT_EDIT_DIAGNOSTICS_TIMEOUT_SECONDS: float = 3.0  # 3s after edit
DEFAULT_MAX_RESULTS: int = 100

EXTENSION_TO_LANGUAGE: dict[str, LspLanguage] = {
    ".py": "python",
    ".pyi": "python",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".mts": "typescript",
    ".cts": "typescript",
    ".js": "typescript",
    ".jsx": "typescript",
    ".mjs": "typescript",
    ".cjs": "typescript",
}

LANGUAGE_ID_FOR_EXTENSION: dict[str, str] = {
    ".py": "python",
    ".pyi": "python",
    ".ts": "typescript",
    ".mts": "typescript",
    ".cts": "typescript",
    ".tsx": "typescriptreact",
    ".js": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".jsx": "javascriptreact",
}

INSTALL_HINTS: dict[LspLanguage, str] = {
    "python": "uv tool install pyright",
    "typescript": "npm install -g typescript@6 typescript-language-server",
}

# Candidate server executables in preference order (binary name, stdio args)
SERVER_CANDIDATES: dict[LspLanguage, tuple[tuple[str, tuple[str, ...]], ...]] = {
    "python": (
        ("pyright-langserver", ("--stdio",)),
        ("basedpyright-langserver", ("--stdio",)),
    ),
    "typescript": (("typescript-language-server", ("--stdio",)),),
}


def language_for_path(path: Path | str) -> LspLanguage | None:
    """Return the supported LSP language for ``path``, or None if unsupported."""
    suffix = Path(path).suffix.lower()
    return EXTENSION_TO_LANGUAGE.get(suffix)


def language_id_for_path(path: Path | str) -> str:
    """Return the LSP ``languageId`` string for ``path``."""
    suffix = Path(path).suffix.lower()
    return LANGUAGE_ID_FOR_EXTENSION.get(suffix, "plaintext")


def extensions_for_language(language: LspLanguage) -> frozenset[str]:
    """Return the file extensions handled by ``language``."""
    return frozenset(
        ext for ext, lang in EXTENSION_TO_LANGUAGE.items() if lang == language
    )


@dataclass(frozen=True)
class LspConfig:
    """Resolved LSP settings after merging user and tighten-only project config."""

    enabled: bool = True
    diagnostics_on_edit: bool = True
    idle_timeout_seconds: float = DEFAULT_IDLE_TIMEOUT_SECONDS
    startup_timeout_seconds: float = DEFAULT_STARTUP_TIMEOUT_SECONDS
    request_timeout_seconds: float = DEFAULT_REQUEST_TIMEOUT_SECONDS
    edit_diagnostics_timeout_seconds: float = DEFAULT_EDIT_DIAGNOSTICS_TIMEOUT_SECONDS
    max_results: int = DEFAULT_MAX_RESULTS
    custom_commands: dict[LspLanguage, tuple[str, ...]] = field(default_factory=dict)
    warnings: tuple[str, ...] = ()


def _read_toml_lsp_table(path: Path) -> tuple[dict[str, object] | None, list[str]]:
    if not path.is_file():
        return None, []
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        msg = f"Ignoring invalid LSP config in '{path}': {exc}"
        logger.warning(msg)
        return None, [msg]
    if not isinstance(data, dict):
        return None, []
    tbl = data.get("lsp")
    if tbl is None:
        return None, []
    if not isinstance(tbl, dict):
        msg = f"Ignoring non-table [lsp] in '{path}'."
        logger.warning(msg)
        return None, [msg]
    return tbl, []


def _parse_positive_float(
    tbl: dict[str, object], key: str, path: Path, warnings: list[str]
) -> float | None:
    raw = tbl.get(key)
    if raw is None:
        return None
    if isinstance(raw, (int, float)) and not isinstance(raw, bool) and raw > 0:
        return float(raw)
    msg = f"Ignoring invalid [lsp].{key} in '{path}' (must be a positive number)."
    logger.warning(msg)
    warnings.append(msg)
    return None


def _parse_positive_int(
    tbl: dict[str, object], key: str, path: Path, warnings: list[str]
) -> int | None:
    raw = tbl.get(key)
    if raw is None:
        return None
    if isinstance(raw, int) and not isinstance(raw, bool) and raw > 0:
        return raw
    msg = f"Ignoring invalid [lsp].{key} in '{path}' (must be a positive integer)."
    logger.warning(msg)
    warnings.append(msg)
    return None


def _parse_user_custom_commands(
    tbl: dict[str, object], path: Path, warnings: list[str]
) -> dict[LspLanguage, tuple[str, ...]]:
    out: dict[LspLanguage, tuple[str, ...]] = {}
    servers = tbl.get("servers")
    if servers is None:
        return out
    if not isinstance(servers, dict):
        msg = f"Ignoring non-table [lsp.servers] in '{path}'."
        logger.warning(msg)
        warnings.append(msg)
        return out
    for lang_key, entry in servers.items():
        if lang_key not in SUPPORTED_LANGUAGES:
            msg = f"Ignoring unknown [lsp.servers.{lang_key}] in '{path}'."
            logger.warning(msg)
            warnings.append(msg)
            continue
        if not isinstance(entry, dict):
            msg = f"Ignoring invalid [lsp.servers.{lang_key}] in '{path}'."
            logger.warning(msg)
            warnings.append(msg)
            continue
        cmd = entry.get("command")
        if (
            isinstance(cmd, list)
            and cmd
            and all(isinstance(part, str) and part.strip() for part in cmd)
        ):
            out[lang_key] = tuple(str(part).strip() for part in cmd)
        elif cmd is not None:
            msg = (
                f"Ignoring invalid [lsp.servers.{lang_key}].command in '{path}' "
                "(must be a non-empty list of strings)."
            )
            logger.warning(msg)
            warnings.append(msg)
    return out


def load_lsp_config(
    workspace_root: Path | None = None,
    *,
    user_config_path: Path | None = None,
) -> LspConfig:
    """Load ``[lsp]`` config from user and project ``config.toml``.

    Security rule (M40): project ``.maverick/config.toml`` can ONLY switch LSP
    or post-edit diagnostics off (or tighten timeouts/limits). It can never
    enable LSP if the user turned it off, and it can never choose or override
    a server command.
    """
    u_path = (
        user_config_path
        if user_config_path is not None
        else Path.home() / ".maverick" / "config.toml"
    )
    warnings: list[str] = []
    u_tbl, u_warn = _read_toml_lsp_table(u_path)
    warnings.extend(u_warn)

    enabled = True
    diagnostics_on_edit = True
    idle_timeout = DEFAULT_IDLE_TIMEOUT_SECONDS
    startup_timeout = DEFAULT_STARTUP_TIMEOUT_SECONDS
    req_timeout = DEFAULT_REQUEST_TIMEOUT_SECONDS
    edit_timeout = DEFAULT_EDIT_DIAGNOSTICS_TIMEOUT_SECONDS
    max_results = DEFAULT_MAX_RESULTS
    custom_commands: dict[LspLanguage, tuple[str, ...]] = {}

    if u_tbl is not None:
        if isinstance(u_tbl.get("enabled"), bool):
            enabled = bool(u_tbl["enabled"])
        if isinstance(u_tbl.get("diagnostics_on_edit"), bool):
            diagnostics_on_edit = bool(u_tbl["diagnostics_on_edit"])
        v = _parse_positive_float(u_tbl, "idle_timeout_seconds", u_path, warnings)
        if v is not None:
            idle_timeout = v
        v = _parse_positive_float(u_tbl, "startup_timeout_seconds", u_path, warnings)
        if v is not None:
            startup_timeout = v
        v = _parse_positive_float(u_tbl, "request_timeout_seconds", u_path, warnings)
        if v is not None:
            req_timeout = v
        v = _parse_positive_float(
            u_tbl, "edit_diagnostics_timeout_seconds", u_path, warnings
        )
        if v is not None:
            edit_timeout = v
        vi = _parse_positive_int(u_tbl, "max_results", u_path, warnings)
        if vi is not None:
            max_results = vi
        custom_commands = _parse_user_custom_commands(u_tbl, u_path, warnings)

    if workspace_root is not None:
        p_path = workspace_root.resolve() / ".maverick" / "config.toml"
        p_tbl, p_warn = _read_toml_lsp_table(p_path)
        warnings.extend(p_warn)
        if p_tbl is not None:
            # Project config can NEVER specify commands or server overrides.
            if "servers" in p_tbl or "command" in p_tbl:
                msg = (
                    f"Ignoring server command settings in project '{p_path}': "
                    "project settings cannot choose an LSP server command."
                )
                logger.warning(msg)
                warnings.append(msg)
            # Project config can ONLY switch features off.
            if p_tbl.get("enabled") is False:
                enabled = False
            elif p_tbl.get("enabled") is True and not enabled:
                msg = (
                    f"Ignoring [lsp].enabled = true in project '{p_path}': "
                    "project settings cannot override user [lsp].enabled = false."
                )
                logger.warning(msg)
                warnings.append(msg)
            if p_tbl.get("diagnostics_on_edit") is False:
                diagnostics_on_edit = False
            elif p_tbl.get("diagnostics_on_edit") is True and not diagnostics_on_edit:
                msg = (
                    f"Ignoring [lsp].diagnostics_on_edit = true in project '{p_path}': "
                    "project settings cannot override user [lsp].diagnostics_on_edit = false."
                )
                logger.warning(msg)
                warnings.append(msg)
            # Tighten-only numeric caps
            v = _parse_positive_float(p_tbl, "idle_timeout_seconds", p_path, warnings)
            if v is not None:
                idle_timeout = min(idle_timeout, v)
            v = _parse_positive_float(
                p_tbl, "startup_timeout_seconds", p_path, warnings
            )
            if v is not None:
                startup_timeout = min(startup_timeout, v)
            v = _parse_positive_float(
                p_tbl, "request_timeout_seconds", p_path, warnings
            )
            if v is not None:
                req_timeout = min(req_timeout, v)
            v = _parse_positive_float(
                p_tbl, "edit_diagnostics_timeout_seconds", p_path, warnings
            )
            if v is not None:
                edit_timeout = min(edit_timeout, v)
            vi = _parse_positive_int(p_tbl, "max_results", p_path, warnings)
            if vi is not None:
                max_results = min(max_results, vi)

    return LspConfig(
        enabled=enabled,
        diagnostics_on_edit=diagnostics_on_edit,
        idle_timeout_seconds=idle_timeout,
        startup_timeout_seconds=startup_timeout,
        request_timeout_seconds=req_timeout,
        edit_diagnostics_timeout_seconds=edit_timeout,
        max_results=max_results,
        custom_commands=custom_commands,
        warnings=tuple(warnings),
    )
