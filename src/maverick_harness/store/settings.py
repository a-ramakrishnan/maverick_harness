"""User settings persistence (~/.maverick/settings.json) and safe config.toml role editing (M50 PR 2B).

All UI/chat preferences for the browser and Mac app are stored in
``~/.maverick/settings.json`` (mode ``0600``) using atomic writes and strict
field validation:

- ``default_permission_mode`` can NEVER be ``full_access`` (refused on write,
  and clamped back to ``supervised`` with a warning if hand-edited in the file).
- API keys, tokens, and secrets are NEVER stored in ``settings.json``.
- Role model defaults in ``~/.maverick/config.toml`` are updated with
  ``tomlkit`` so only the changed ``[models]`` keys are touched and all user
  comments and formatting are preserved. Broken TOML files are refused without
  modification.
"""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Mapping
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, cast

import tomlkit
from tomlkit.exceptions import TOMLKitError

from maverick_harness.agent.factory import parse_model_spec
from maverick_harness.agent.routing import VALID_MODELS_KEYS
from maverick_harness.harness.cache import default_user_config_path

AppearanceMode = Literal["system", "light", "dark"]
TextSizeMode = Literal["small", "default", "large"]
SendKeyMode = Literal["enter", "cmd_enter"]
SafeDefaultPermissionMode = Literal["supervised", "auto_edits"]
SandboxDefaultMode = Literal["local", "docker"]

VALID_APPEARANCES: frozenset[str] = frozenset({"system", "light", "dark"})
VALID_TEXT_SIZES: frozenset[str] = frozenset({"small", "default", "large"})
VALID_SEND_KEYS: frozenset[str] = frozenset({"enter", "cmd_enter"})
VALID_SAFE_PERMISSION_MODES: frozenset[str] = frozenset({"supervised", "auto_edits"})
VALID_SANDBOXES: frozenset[str] = frozenset({"local", "docker"})

ALLOWED_SETTINGS_FIELDS: frozenset[str] = frozenset(
    {
        "appearance",
        "text_size",
        "send_key",
        "default_model",
        "default_permission_mode",
        "default_use_worktree",
        "default_sandbox",
        "trace_summaries",
    }
)


class SettingsValidationError(ValueError):
    """Raised when a settings update contains invalid or forbidden values."""


class ConfigFileError(RuntimeError):
    """Raised when ~/.maverick/config.toml cannot be safely parsed or updated."""


def default_user_settings_path() -> Path:
    """Return the default per-user settings file path (~/.maverick/settings.json)."""
    return Path.home() / ".maverick" / "settings.json"


def _looks_like_secret_key_name(name: str) -> bool:
    lower = name.lower()
    return any(
        part in lower
        for part in ("api_key", "apikey", "secret", "token", "password", "passwd")
    )


def _atomic_write_text(target: Path, content: str) -> None:
    """Atomically write UTF-8 text to ``target`` (following symlinks) with 0600 file mode."""
    expanded = target.expanduser()
    # F267: follow symlinks (including dangling ones) so dotfiles links stay intact
    # and the real file behind the link is updated in place.
    real_target = expanded.resolve()
    parent = real_target.parent
    parent.mkdir(parents=True, exist_ok=True)
    default_dir = default_user_settings_path().expanduser().resolve().parent
    if os.name == "posix" and parent == default_dir:
        with suppress(OSError):
            os.chmod(parent, 0o700)
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=str(parent),
            prefix=f".{real_target.name}.",
            suffix=".tmp",
            delete=False,
        ) as tf:
            tmp_path = tf.name
            tf.write(content)
            tf.flush()
            os.fsync(tf.fileno())
        if os.name == "posix":
            with suppress(OSError):
                os.chmod(tmp_path, 0o600)
        os.replace(tmp_path, real_target)
        tmp_path = None
        if os.name == "posix":
            with suppress(OSError):
                os.chmod(real_target, 0o600)
    finally:
        if tmp_path is not None:
            with suppress(OSError):
                os.unlink(tmp_path)


def _validate_model_spec_or_empty(raw: Any, field_name: str) -> str:
    if raw is None:
        return ""
    if not isinstance(raw, str):
        raise SettingsValidationError(f"'{field_name}' must be a string.")
    cleaned = raw.strip()
    if not cleaned:
        return ""
    if any(ch.isspace() or ord(ch) < 32 for ch in cleaned):
        raise SettingsValidationError(
            f"'{field_name}' must not contain whitespace or control characters."
        )
    try:
        provider, model = parse_model_spec(cleaned)
    except ValueError as exc:
        raise SettingsValidationError(f"Invalid model '{cleaned}': {exc}") from exc
    return f"{provider}:{model}"


@dataclass
class UserSettings:
    """Validated user preferences saved in ~/.maverick/settings.json."""

    appearance: AppearanceMode = "system"
    text_size: TextSizeMode = "default"
    send_key: SendKeyMode = "enter"
    default_model: str = ""
    default_permission_mode: SafeDefaultPermissionMode = "supervised"
    default_use_worktree: bool = False
    default_sandbox: SandboxDefaultMode = "local"
    trace_summaries: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "appearance": self.appearance,
            "text_size": self.text_size,
            "send_key": self.send_key,
            "default_model": self.default_model,
            "default_permission_mode": self.default_permission_mode,
            "default_use_worktree": self.default_use_worktree,
            "default_sandbox": self.default_sandbox,
            "trace_summaries": self.trace_summaries,
        }


@dataclass
class LoadedSettings:
    """Result of reading ~/.maverick/settings.json with non-fatal warnings."""

    settings: UserSettings
    warnings: list[str] = field(default_factory=list)
    path: Path = field(default_factory=default_user_settings_path)
    existed: bool = False


def load_user_settings(path: Path | None = None) -> LoadedSettings:
    """Load and strictly validate ~/.maverick/settings.json, falling back to defaults."""
    target = (path or default_user_settings_path()).expanduser()
    defaults = UserSettings()
    if not target.exists():
        return LoadedSettings(
            settings=defaults, warnings=[], path=target, existed=False
        )

    warnings: list[str] = []
    try:
        raw_text = target.read_text(encoding="utf-8")
        data = json.loads(raw_text)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        warnings.append(
            f"Settings file '{target.name}' could not be read; using defaults."
        )
        return LoadedSettings(
            settings=defaults, warnings=warnings, path=target, existed=True
        )

    if not isinstance(data, dict):
        warnings.append(
            f"Settings file '{target}' must contain a JSON object; using defaults."
        )
        return LoadedSettings(
            settings=defaults, warnings=warnings, path=target, existed=True
        )

    result = UserSettings()

    for key in data:
        if not isinstance(key, str):
            continue
        if _looks_like_secret_key_name(key):
            warnings.append(
                f"Ignoring secret field '{key}' in settings.json; API keys belong only in ~/.maverick/.env."
            )
        elif key not in ALLOWED_SETTINGS_FIELDS:
            warnings.append(f"Ignoring unknown setting '{key}' in settings.json.")

    if "appearance" in data:
        val = data["appearance"]
        if isinstance(val, str) and val in VALID_APPEARANCES:
            result.appearance = cast(AppearanceMode, val)
        else:
            warnings.append("Invalid 'appearance' in settings.json; using 'system'.")

    if "text_size" in data:
        val = data["text_size"]
        if isinstance(val, str) and val in VALID_TEXT_SIZES:
            result.text_size = cast(TextSizeMode, val)
        else:
            warnings.append("Invalid 'text_size' in settings.json; using 'default'.")

    if "send_key" in data:
        val = data["send_key"]
        if isinstance(val, str) and val in VALID_SEND_KEYS:
            result.send_key = cast(SendKeyMode, val)
        else:
            warnings.append("Invalid 'send_key' in settings.json; using 'enter'.")

    if "default_model" in data:
        try:
            result.default_model = _validate_model_spec_or_empty(
                data["default_model"], "default_model"
            )
        except SettingsValidationError:
            warnings.append("Invalid 'default_model' in settings.json; using Auto.")

    if "default_permission_mode" in data:
        val = data["default_permission_mode"]
        if val == "full_access":
            warnings.append(
                "Refused 'full_access' in settings.json: full access cannot be saved as a default; using 'supervised'."
            )
            result.default_permission_mode = "supervised"
        elif isinstance(val, str) and val in VALID_SAFE_PERMISSION_MODES:
            result.default_permission_mode = cast(SafeDefaultPermissionMode, val)
        else:
            warnings.append(
                "Invalid 'default_permission_mode' in settings.json; using 'supervised'."
            )

    if "default_use_worktree" in data:
        val = data["default_use_worktree"]
        if isinstance(val, bool):
            result.default_use_worktree = val
        else:
            warnings.append(
                "Invalid 'default_use_worktree' in settings.json; using false."
            )

    if "default_sandbox" in data:
        val = data["default_sandbox"]
        if isinstance(val, str) and val in VALID_SANDBOXES:
            result.default_sandbox = cast(SandboxDefaultMode, val)
        else:
            warnings.append(
                "Invalid 'default_sandbox' in settings.json; using 'local'."
            )

    if "trace_summaries" in data:
        val = data["trace_summaries"]
        if isinstance(val, bool):
            result.trace_summaries = val
        else:
            warnings.append("Invalid 'trace_summaries' in settings.json; using false.")

    return LoadedSettings(settings=result, warnings=warnings, path=target, existed=True)


def save_user_settings_patch(
    patch: Mapping[str, Any], *, path: Path | None = None
) -> LoadedSettings:
    """Validate ``patch``, merge onto current settings, and atomically write settings.json."""
    if not isinstance(patch, Mapping):
        raise SettingsValidationError("Settings update must be a JSON object.")

    for key in patch:
        if not isinstance(key, str):
            raise SettingsValidationError("Setting names must be strings.")
        if _looks_like_secret_key_name(key):
            raise SettingsValidationError(
                f"API keys and secrets ('{key}') cannot be saved in settings.json."
            )
        if key not in ALLOWED_SETTINGS_FIELDS:
            raise SettingsValidationError(f"Unknown setting '{key}'.")

    loaded = load_user_settings(path)
    next_settings = UserSettings(**loaded.settings.to_dict())

    if "appearance" in patch:
        val = patch["appearance"]
        if not isinstance(val, str) or val not in VALID_APPEARANCES:
            raise SettingsValidationError(
                "appearance must be one of: system, light, dark."
            )
        next_settings.appearance = cast(AppearanceMode, val)

    if "text_size" in patch:
        val = patch["text_size"]
        if not isinstance(val, str) or val not in VALID_TEXT_SIZES:
            raise SettingsValidationError(
                "text_size must be one of: small, default, large."
            )
        next_settings.text_size = cast(TextSizeMode, val)

    if "send_key" in patch:
        val = patch["send_key"]
        if not isinstance(val, str) or val not in VALID_SEND_KEYS:
            raise SettingsValidationError("send_key must be one of: enter, cmd_enter.")
        next_settings.send_key = cast(SendKeyMode, val)

    if "default_model" in patch:
        next_settings.default_model = _validate_model_spec_or_empty(
            patch["default_model"], "default_model"
        )

    if "default_permission_mode" in patch:
        val = patch["default_permission_mode"]
        if val == "full_access":
            raise SettingsValidationError(
                "Full access cannot be saved as a default permission level."
            )
        if not isinstance(val, str) or val not in VALID_SAFE_PERMISSION_MODES:
            raise SettingsValidationError(
                "default_permission_mode must be 'supervised' or 'auto_edits'."
            )
        next_settings.default_permission_mode = cast(SafeDefaultPermissionMode, val)

    if "default_use_worktree" in patch:
        val = patch["default_use_worktree"]
        if not isinstance(val, bool):
            raise SettingsValidationError("default_use_worktree must be a boolean.")
        next_settings.default_use_worktree = val

    if "default_sandbox" in patch:
        val = patch["default_sandbox"]
        if not isinstance(val, str) or val not in VALID_SANDBOXES:
            raise SettingsValidationError(
                "default_sandbox must be 'local' or 'docker'."
            )
        next_settings.default_sandbox = cast(SandboxDefaultMode, val)

    if "trace_summaries" in patch:
        val = patch["trace_summaries"]
        if not isinstance(val, bool):
            raise SettingsValidationError("trace_summaries must be a boolean.")
        next_settings.trace_summaries = val

    serialized = json.dumps(next_settings.to_dict(), indent=2, sort_keys=True) + "\n"
    _atomic_write_text(loaded.path, serialized)
    return LoadedSettings(
        settings=next_settings, warnings=[], path=loaded.path, existed=True
    )


def read_user_role_models(
    config_path: Path | None = None,
) -> tuple[dict[str, tuple[str, ...]], str | None]:
    """Read raw ``[models]`` entries from ~/.maverick/config.toml (for UI display)."""
    target = (config_path or default_user_config_path()).expanduser()
    if not target.is_file():
        return {}, None
    try:
        doc = tomlkit.parse(target.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, TOMLKitError):
        return (
            {},
            f"Could not parse '{target.name}'; fix TOML syntax before editing roles.",
        )
    models_tbl = doc.get("models")
    if not isinstance(models_tbl, Mapping):
        return {}, None
    out: dict[str, tuple[str, ...]] = {}
    for key in VALID_MODELS_KEYS:
        if key not in models_tbl:
            continue
        raw = models_tbl[key]
        if isinstance(raw, str) and raw.strip():
            out[key] = (raw.strip(),)
        elif isinstance(raw, list):
            items = tuple(
                str(x).strip() for x in raw if isinstance(x, str) and x.strip()
            )
            if items:
                out[key] = items
    return out, None


def update_user_role_models(
    updates: Mapping[str, str | list[str] | None],
    *,
    config_path: Path | None = None,
) -> dict[str, list[str]]:
    """Update ONLY the specified ``[models]`` keys in ~/.maverick/config.toml using tomlkit.

    Preserves all comments, blank lines, and other tables. Refuses to modify a
    broken TOML file so the user's file is never damaged.
    """
    if not isinstance(updates, Mapping):
        raise SettingsValidationError("Role updates must be a mapping.")

    validated: dict[str, list[str]] = {}
    for key, raw_val in updates.items():
        if key not in VALID_MODELS_KEYS:
            raise SettingsValidationError(
                f"Unknown model role '{key}'. Expected one of: {', '.join(VALID_MODELS_KEYS)}."
            )
        if raw_val is None:
            validated[key] = []
        elif isinstance(raw_val, str):
            spec = _validate_model_spec_or_empty(raw_val, key)
            validated[key] = [spec] if spec else []
        elif isinstance(raw_val, list):
            specs: list[str] = []
            for item in raw_val:
                spec = _validate_model_spec_or_empty(item, key)
                if spec and spec not in specs:
                    specs.append(spec)
            validated[key] = specs
        else:
            raise SettingsValidationError(
                f"Role '{key}' must be a model string, a list of models, or empty."
            )

    target = (config_path or default_user_config_path()).expanduser()
    if target.exists():
        try:
            doc = tomlkit.parse(target.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, TOMLKitError) as exc:
            raise ConfigFileError(
                f"Refusing to modify '{target.name}' because it is not valid TOML."
            ) from exc
    else:
        doc = tomlkit.document()

    existing_models = doc.get("models")
    if existing_models is None:
        if any(validated.values()):
            models_table = tomlkit.table()
            doc["models"] = models_table
        else:
            models_table = None
    elif isinstance(existing_models, Mapping):
        models_table = existing_models
    else:
        raise ConfigFileError(
            f"Refusing to modify '{target}' because [models] is not a TOML table."
        )

    if models_table is not None:
        for key, specs in validated.items():
            if not specs:
                if key in models_table:
                    del models_table[key]  # type: ignore[operator]
            elif key == "fallback" or len(specs) > 1:
                existing_val = models_table.get(key)
                if (
                    isinstance(existing_val, list)
                    and len(existing_val) == len(specs)
                    and hasattr(existing_val, "__setitem__")
                ):
                    # Preserve inline array formatting & comments when updating entries in place (F270).
                    for idx, s in enumerate(specs):
                        existing_val[idx] = s
                else:
                    arr = tomlkit.array()
                    for s in specs:
                        arr.append(s)
                    models_table[key] = arr  # type: ignore[index]
            else:
                models_table[key] = specs[0]  # type: ignore[index]

    rendered = tomlkit.dumps(doc)
    # Verify our output parses cleanly before replacing the user's file.
    try:
        tomlkit.parse(rendered)
    except TOMLKitError as exc:
        raise ConfigFileError(f"Generated invalid TOML for '{target.name}'.") from exc

    _atomic_write_text(target, rendered)

    final_roles, _ = read_user_role_models(target)
    return {k: list(v) for k, v in final_roles.items()}
