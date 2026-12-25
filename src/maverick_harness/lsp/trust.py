"""LSP server discovery, environment scrubbing, and project trust/approval store (M40 Phase 2).

Security invariants:
- Prefer globally installed language servers (outside ``workspace_root``) first.
- Never execute a project-local server binary, project Python interpreter, or project
  TypeScript runtime before the user explicitly approves the workspace's fingerprint.
- One approval per workspace covers the project's server binaries, its Python, and its
  TypeScript; if any of those files change, the fingerprint changes and asks again.
- Never pass API keys, tokens, or secrets into the language server's environment.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import sys
import threading
import uuid
from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from maverick_harness.lsp.config import (
    INSTALL_HINTS,
    SERVER_CANDIDATES,
    SUPPORTED_LANGUAGES,
    LspConfig,
    LspLanguage,
    load_lsp_config,
)
from maverick_harness.mcp.approval import is_sensitive_env_var

logger = logging.getLogger(__name__)

LspApprovalState = Literal["not_needed", "approved", "declined", "unknown", "changed"]
LspApprovalDecision = Literal["approved", "declined"]

LSP_APPROVAL_STORE_VERSION: int = 1

_SCRUBBED_ENV_PREFIXES: tuple[str, ...] = (
    "OPENAI_",
    "ANTHROPIC_",
    "OPENROUTER_",
    "GEMINI_",
    "GOOGLE_API",
    "GOOGLE_GENERATIVE_AI",
    "AWS_SECRET",
    "AWS_SESSION",
    "AWS_ACCESS_KEY",
    "GH_TOKEN",
    "GITHUB_TOKEN",
    "HF_TOKEN",
    "HUGGINGFACE_",
    "MAVERICK_API_",
    "DEEPSEEK_",
    "MISTRAL_",
    "COHERE_",
    "GROQ_",
    "PERPLEXITY_",
    "XAI_",
    "BRAVE_API",
    "TAVILY_",
    "EXA_API",
    "FIRECRAWL_",
    "DATABASE_URL",
    "REDIS_URL",
)

LSP_APPROVAL_MISMATCH_DETAIL = (
    "Project LSP binaries or runtimes changed since they were displayed; "
    "review the updated summary and approve again."
)


class LspApprovalFingerprintMismatchError(ValueError):
    """Raised when a workspace's project LSP binaries changed between prompt and approval."""

    def __init__(self, *, expected: str, actual: str) -> None:
        super().__init__(LSP_APPROVAL_MISMATCH_DETAIL)
        self.expected = expected
        self.actual = actual


def default_lsp_approvals_path() -> Path:
    """Return the per-user LSP project approvals store path (~/.maverick/lsp_approvals.json)."""
    return Path.home() / ".maverick" / "lsp_approvals.json"


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _is_scrubbed_env_var(name: str) -> bool:
    upper = name.upper()
    if is_sensitive_env_var(name):
        return True
    return any(upper.startswith(prefix) for prefix in _SCRUBBED_ENV_PREFIXES)


def _path_entry_is_project_or_relative(entry: str, workspace_root: Path) -> bool:
    """Return True if a PATH/PYTHONPATH/NODE_PATH entry is relative or inside workspace_root."""
    stripped = entry.strip()
    if not stripped:
        return True
    try:
        p = Path(stripped).expanduser()
    except OSError:
        return True
    if not p.is_absolute():
        return True
    return _is_inside_workspace(p, workspace_root)


def _filter_path_list(raw: str, workspace_root: Path) -> str:
    kept = [
        entry
        for entry in raw.split(os.pathsep)
        if not _path_entry_is_project_or_relative(entry, workspace_root)
    ]
    return os.pathsep.join(kept)


_PROJECT_ENV_PATH_VARS: tuple[str, ...] = (
    "VIRTUAL_ENV",
    "CONDA_PREFIX",
    "PYTHONHOME",
    "UV_PROJECT_ENVIRONMENT",
)


def build_lsp_env(
    base_env: Mapping[str, str] | None = None,
    *,
    workspace_root: Path | None = None,
    allow_project_paths: bool = False,
) -> dict[str, str]:
    """Build a child environment for an LSP subprocess.

    Always removes API keys/tokens/secrets. When ``workspace_root`` is provided and
    ``allow_project_paths`` is False (F104), also strips workspace directories from
    ``PATH``, ``PYTHONPATH``, ``NODE_PATH``, and ``VIRTUAL_ENV`` / ``CONDA_PREFIX`` /
    ``PYTHONHOME`` so an unapproved project's ``.venv`` or ``node_modules/.bin`` cannot
    be executed implicitly by a global language server.
    """
    source = os.environ if base_env is None else base_env
    cleaned = {k: v for k, v in source.items() if not _is_scrubbed_env_var(k)}
    if workspace_root is None or allow_project_paths:
        return cleaned

    root = workspace_root.resolve()
    if "PATH" in cleaned:
        cleaned["PATH"] = _filter_path_list(cleaned["PATH"], root)
    for list_var in ("PYTHONPATH", "NODE_PATH"):
        if list_var in cleaned:
            filtered = _filter_path_list(cleaned[list_var], root)
            if filtered:
                cleaned[list_var] = filtered
            else:
                cleaned.pop(list_var, None)
    for var in _PROJECT_ENV_PATH_VARS:
        val = cleaned.get(var)
        if val is not None and _path_entry_is_project_or_relative(val, root):
            cleaned.pop(var, None)
    return cleaned


_SHA256_CACHE_LOCK = threading.Lock()
_SHA256_CACHE: dict[Path, tuple[int, int, int, int, int, str]] = {}
_SHA256_CACHE_MAX_ENTRIES = 8192


def _sha256_file(path: Path) -> str:
    """Return SHA-256 hex digest for ``path``, cached by file stat metadata (F112)."""
    try:
        st = path.stat()
        stat_key = (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
    except OSError:
        stat_key = None

    if stat_key is not None:
        with _SHA256_CACHE_LOCK:
            cached = _SHA256_CACHE.get(path)
            if cached is not None and cached[:5] == stat_key:
                return cached[5]

    with path.open("rb") as fh:
        digest = hashlib.file_digest(fh, "sha256").hexdigest()

    if stat_key is not None:
        with _SHA256_CACHE_LOCK:
            if len(_SHA256_CACHE) >= _SHA256_CACHE_MAX_ENTRIES:
                _SHA256_CACHE.clear()
            _SHA256_CACHE[path] = (*stat_key, digest)
    return digest


def _hash_artifact(path: Path) -> str:
    """Hash an artifact file (including symlink target if symlinked) so any change alters digest."""
    h = hashlib.sha256()
    if path.is_symlink():
        try:
            h.update(f"symlink:{os.readlink(path)}\n".encode("utf-8", errors="replace"))
        except OSError:
            pass
    try:
        resolved = path.resolve()
        if resolved.is_file():
            h.update(f"file:{_sha256_file(resolved)}\n".encode())
    except OSError:
        h.update(b"missing\n")
    return h.hexdigest()


def _is_inside_workspace(candidate: Path, workspace_root: Path) -> bool:
    try:
        resolved_ws = workspace_root.resolve()
        # Check both un-resolved (symlink inside .venv/node_modules) and resolved paths.
        if candidate.absolute().is_relative_to(resolved_ws):
            return True
        return candidate.resolve().is_relative_to(resolved_ws)
    except (OSError, ValueError):
        return False


def _is_executable_file(path: Path) -> bool:
    try:
        return path.is_file() and os.access(path, os.X_OK)
    except OSError:
        return False


def _candidate_executable_names(name: str) -> tuple[str, ...]:
    if sys.platform != "win32":
        return (name,)
    if Path(name).suffix:
        return (name,)
    pathext = os.environ.get("PATHEXT", ".COM;.EXE;.BAT;.CMD")
    exts = [e for e in pathext.split(";") if e]
    return (name, *(f"{name}{ext}" for ext in exts))


def _find_global_executable(
    name: str,
    workspace_root: Path,
    *,
    search_path: str | None = None,
) -> Path | None:
    """Find ``name`` on PATH strictly outside ``workspace_root``."""
    raw_path = os.environ.get("PATH", "") if search_path is None else search_path
    if not raw_path:
        return None
    cand_names = _candidate_executable_names(name)
    for entry in raw_path.split(os.pathsep):
        if not entry:
            continue
        try:
            dir_path = Path(entry).expanduser()
        except OSError:
            continue
        if _is_inside_workspace(dir_path, workspace_root):
            continue
        for cand_name in cand_names:
            cand = dir_path / cand_name
            if not _is_executable_file(cand):
                continue
            if _is_inside_workspace(cand, workspace_root):
                continue
            return cand
    return None


def find_global_tsdk(
    workspace_root: Path,
    *,
    server_binary: Path | None = None,
    search_path: str | None = None,
) -> Path | None:
    """Locate a global ``typescript/lib`` directory (containing ``tsserver.js``) strictly outside ``workspace_root``.

    Used to pin ``typescript-language-server``'s ``initializationOptions.tsserver.path`` to
    a host TypeScript install until the project is explicitly approved (F105).
    """
    root = workspace_root.resolve()
    candidates: list[Path] = []

    def _add_if_outside(tsserver_js: Path) -> Path | None:
        if not tsserver_js.is_file():
            return None
        try:
            resolved = tsserver_js.resolve()
        except OSError:
            return None
        if _is_inside_workspace(tsserver_js, root) or _is_inside_workspace(
            resolved, root
        ):
            return None
        return resolved.parent

    # 1. Sibling / ancestor node_modules relative to the global server binary
    if server_binary is not None:
        try:
            resolved_srv = server_binary.resolve()
        except OSError:
            resolved_srv = server_binary
        cur = resolved_srv.parent
        for _ in range(5):
            candidates.append(
                cur / "node_modules" / "typescript" / "lib" / "tsserver.js"
            )
            candidates.append(cur / "typescript" / "lib" / "tsserver.js")
            candidates.append(
                cur / "lib" / "node_modules" / "typescript" / "lib" / "tsserver.js"
            )
            if cur.parent == cur:
                break
            cur = cur.parent

    # 2. Global `tsserver` or `tsc` on PATH (strictly outside workspace_root)
    for exe_name in ("tsserver", "tsc"):
        exe = _find_global_executable(exe_name, root, search_path=search_path)
        if exe is not None:
            try:
                res_exe = exe.resolve()
            except OSError:
                res_exe = exe
            candidates.append(res_exe.parent / "tsserver.js")
            candidates.append(res_exe.parent.parent / "lib" / "tsserver.js")
            candidates.append(
                res_exe.parent / "node_modules" / "typescript" / "lib" / "tsserver.js"
            )

    # 3. Global `node` / `npm` prefixes on PATH
    for exe_name in ("node", "npm"):
        exe = _find_global_executable(exe_name, root, search_path=search_path)
        if exe is not None:
            for base in (exe.parent.parent, exe.resolve().parent.parent):
                candidates.append(
                    base / "lib" / "node_modules" / "typescript" / "lib" / "tsserver.js"
                )
                candidates.append(
                    base / "node_modules" / "typescript" / "lib" / "tsserver.js"
                )

    for cand in candidates:
        found = _add_if_outside(cand)
        if found is not None:
            return found
    return None


def _project_bin_dirs(workspace_root: Path) -> tuple[Path, ...]:
    root = workspace_root.resolve()
    return (
        root / ".venv" / "bin",
        root / ".venv" / "Scripts",
        root / "venv" / "bin",
        root / "venv" / "Scripts",
    )


def _find_project_server(
    language: LspLanguage, workspace_root: Path
) -> tuple[Path, tuple[str, ...]] | None:
    root = workspace_root.resolve()
    if language == "python":
        for bin_dir in _project_bin_dirs(root):
            if not bin_dir.is_dir():
                continue
            for exe_name, args in SERVER_CANDIDATES["python"]:
                for suffix in ("", ".exe"):
                    cand = bin_dir / f"{exe_name}{suffix}"
                    if _is_executable_file(cand):
                        return cand, args
        return None

    if language == "typescript":
        nm_bin = root / "node_modules" / ".bin"
        if nm_bin.is_dir():
            for exe_name, args in SERVER_CANDIDATES["typescript"]:
                for suffix in ("", ".cmd", ".exe"):
                    cand = nm_bin / f"{exe_name}{suffix}"
                    if _is_executable_file(cand):
                        return cand, args
    return None


def _find_project_python(workspace_root: Path) -> Path | None:
    for bin_dir in _project_bin_dirs(workspace_root):
        if not bin_dir.is_dir():
            continue
        for name in ("python", "python3", "python.exe"):
            cand = bin_dir / name
            if _is_executable_file(cand):
                return cand
    return None


def _find_project_tsdk(workspace_root: Path) -> Path | None:
    root = workspace_root.resolve()
    ts_lib = root / "node_modules" / "typescript" / "lib"
    if (ts_lib / "tsserver.js").is_file():
        return ts_lib
    return None


@dataclass(frozen=True)
class ProjectLspArtifacts:
    """All project-local LSP executables and runtimes discovered inside a workspace."""

    workspace_root: Path
    project_servers: dict[LspLanguage, tuple[Path, tuple[str, ...]]] = field(
        default_factory=dict
    )
    project_python: Path | None = None
    project_tsdk: Path | None = None

    @property
    def has_any(self) -> bool:
        return bool(
            self.project_servers
            or self.project_python is not None
            or self.project_tsdk is not None
        )


def discover_project_lsp_artifacts(workspace_root: Path) -> ProjectLspArtifacts:
    """Inspect ``workspace_root`` for project-local servers, Python venv, and TypeScript."""
    root = workspace_root.resolve()
    servers: dict[LspLanguage, tuple[Path, tuple[str, ...]]] = {}
    for lang in SUPPORTED_LANGUAGES:
        found = _find_project_server(lang, root)
        if found is not None:
            servers[lang] = found
    return ProjectLspArtifacts(
        workspace_root=root,
        project_servers=servers,
        project_python=_find_project_python(root),
        project_tsdk=_find_project_tsdk(root),
    )


@dataclass(frozen=True)
class ProjectLspFingerprint:
    """Combined content hash covering project LSP servers, Python, and TypeScript."""

    artifact_hashes: dict[str, str]
    digest: str


_PACKAGE_CODE_SUFFIXES: frozenset[str] = frozenset(
    {
        ".py",
        ".js",
        ".cjs",
        ".mjs",
        ".json",
        ".sh",
        ".cmd",
        ".bat",
        ".node",
        ".exe",
        ".dll",
        ".so",
        ".dylib",
    }
)
_PRUNED_PACKAGE_DIRS: frozenset[str] = frozenset(
    {"__pycache__", ".git", "typeshed-fallback", "node_modules"}
)


def _venv_site_packages_dirs(venv_root: Path) -> list[Path]:
    dirs: list[Path] = []
    lib_dir = venv_root / "lib"
    if lib_dir.is_dir():
        for py_dir in sorted(lib_dir.glob("python*")):
            sp = py_dir / "site-packages"
            if sp.is_dir():
                dirs.append(sp)
    win_sp = venv_root / "Lib" / "site-packages"
    if win_sp.is_dir():
        dirs.append(win_sp)
    return dirs


def _find_node_package_root(path: Path, workspace_root: Path) -> Path | None:
    """Walk up from a resolved JS entry file to its containing package dir inside workspace_root."""
    try:
        cur = path.resolve()
    except OSError:
        return None
    if cur.is_file():
        cur = cur.parent
    root = workspace_root.resolve()
    while _is_inside_workspace(cur, root) and cur != root:
        if (cur / "package.json").is_file():
            return cur
        if cur.parent.name == "node_modules":
            return cur
        if cur.parent == cur:
            break
        cur = cur.parent
    return None


def _hash_package_code_dir(
    pkg_dir: Path,
    workspace_root: Path,
    hashes: dict[str, str],
    label_prefix: str,
) -> None:
    """Hash executable/code/manifest files inside a project package directory (F106)."""
    if not pkg_dir.is_dir():
        return
    root = workspace_root.resolve()
    pkg_resolved = pkg_dir.resolve()
    if not _is_inside_workspace(pkg_resolved, root):
        return
    for dirpath, dirnames, filenames in os.walk(pkg_resolved):
        dirnames[:] = sorted(d for d in dirnames if d not in _PRUNED_PACKAGE_DIRS)
        for fname in sorted(filenames):
            fpath = Path(dirpath) / fname
            if not fpath.is_file():
                continue
            suffix = Path(fname).suffix.lower()
            # F112: Include known code/binary suffixes, extensionless files (such as
            # nodejs_wheel/bin/node), and any executable file.
            if (
                suffix != ""
                and suffix not in _PACKAGE_CODE_SUFFIXES
                and not _is_executable_file(fpath)
            ):
                continue
            try:
                rel = fpath.relative_to(root).as_posix()
            except ValueError:
                rel = str(fpath)
            key = f"{label_prefix}:{rel}"
            if key not in hashes:
                hashes[key] = _hash_artifact(fpath)


def compute_project_lsp_fingerprint(
    workspace_root: Path,
    *,
    artifacts: ProjectLspArtifacts | None = None,
) -> ProjectLspFingerprint:
    """Hash project-local server launchers, underlying package code, Python hooks, and TypeScript lib (F106)."""
    root = workspace_root.resolve()
    art = artifacts if artifacts is not None else discover_project_lsp_artifacts(root)
    hashes: dict[str, str] = {}

    def _add(label: str, path: Path) -> None:
        try:
            rel = path.relative_to(root).as_posix()
        except ValueError:
            rel = str(path)
        key = f"{label}:{rel}"
        if key not in hashes:
            hashes[key] = _hash_artifact(path)

    for lang in sorted(art.project_servers):
        srv_path, _args = art.project_servers[lang]
        _add(f"server:{lang}", srv_path)
        if lang == "python":
            # Hash underlying Python package code (pyright / basedpyright / nodejs_wheel)
            venv_root = srv_path.parent.parent
            for sp in _venv_site_packages_dirs(venv_root):
                for pkg_name in ("pyright", "basedpyright", "nodejs_wheel", "nodeenv"):
                    _hash_package_code_dir(
                        sp / pkg_name, root, hashes, f"server_pkg:{lang}"
                    )
                    mod_file = sp / f"{pkg_name}.py"
                    if mod_file.is_file():
                        _add(f"server_pkg:{lang}", mod_file)
            # Also handle node_modules-installed pyright/basedpyright
            for pkg_name in ("pyright", "basedpyright"):
                _hash_package_code_dir(
                    root / "node_modules" / pkg_name, root, hashes, f"server_pkg:{lang}"
                )
        elif lang == "typescript":
            # Hash resolved target package + node_modules/typescript-language-server
            pkg_root = _find_node_package_root(srv_path, root)
            if pkg_root is not None:
                _hash_package_code_dir(pkg_root, root, hashes, "server_pkg:typescript")
            _hash_package_code_dir(
                root / "node_modules" / "typescript-language-server",
                root,
                hashes,
                "server_pkg:typescript",
            )

    if art.project_python is not None:
        _add("python", art.project_python)
        venv_root = art.project_python.parent.parent
        pyvenv_cfg = venv_root / "pyvenv.cfg"
        if pyvenv_cfg.is_file():
            _add("pyvenv", pyvenv_cfg)
        # Hash Python startup hooks (*.pth, sitecustomize.py, usercustomize.py)
        for sp in _venv_site_packages_dirs(venv_root):
            for pth in sorted(sp.glob("*.pth")):
                if pth.is_file():
                    _add("python_hook", pth)
            for hook_name in ("sitecustomize.py", "usercustomize.py"):
                hook = sp / hook_name
                if hook.is_file():
                    _add("python_hook", hook)

    if art.project_tsdk is not None:
        ts_pkg = art.project_tsdk.parent / "package.json"
        if ts_pkg.is_file():
            _add("typescript_pkg", ts_pkg)
        # Hash all executable JS/JSON files inside node_modules/typescript/lib/
        _hash_package_code_dir(art.project_tsdk, root, hashes, "typescript_lib")

    combined = hashlib.sha256()
    for key in sorted(hashes):
        combined.update(f"{key}={hashes[key]}\n".encode())
    return ProjectLspFingerprint(artifact_hashes=hashes, digest=combined.hexdigest())


# ---------------------------------------------------------------------------
# Locked 0600 approval store (~/.maverick/lsp_approvals.json)
# ---------------------------------------------------------------------------


def _ensure_private_file(path: Path) -> None:
    if sys.platform == "win32":
        return
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass


@contextmanager
def _store_lock(store_path: Path):
    store_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = store_path.with_suffix(store_path.suffix + ".lock")
    fh = lock_path.open("a+", encoding="utf-8")
    _ensure_private_file(lock_path)
    try:
        if sys.platform != "win32":
            import fcntl

            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        yield
    finally:
        if sys.platform != "win32":
            import fcntl

            try:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass
        fh.close()


def _load_store_unlocked(store_path: Path) -> dict[str, Any]:
    if not store_path.is_file():
        return {"version": LSP_APPROVAL_STORE_VERSION, "projects": {}}
    try:
        raw = json.loads(store_path.read_text(encoding="utf-8"))
        if isinstance(raw, dict) and isinstance(raw.get("projects"), dict):
            return raw
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("Ignoring corrupt LSP approvals store '%s': %s", store_path, exc)
    return {"version": LSP_APPROVAL_STORE_VERSION, "projects": {}}


def _save_store_unlocked(store_path: Path, data: dict[str, Any]) -> None:
    store_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = store_path.with_name(f".{store_path.name}.{uuid.uuid4().hex[:8]}.tmp")
    payload = json.dumps(data, indent=2, sort_keys=True) + "\n"
    fd = os.open(tmp_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    _ensure_private_file(tmp_path)
    os.replace(tmp_path, store_path)
    _ensure_private_file(store_path)


def approval_state_for_workspace(
    workspace_root: Path,
    *,
    approvals_path: Path | None = None,
    artifacts: ProjectLspArtifacts | None = None,
) -> LspApprovalState:
    """Return the project LSP approval state for ``workspace_root``."""
    root = workspace_root.resolve()
    art = artifacts if artifacts is not None else discover_project_lsp_artifacts(root)
    if not art.has_any:
        return "not_needed"

    store_path = (approvals_path or default_lsp_approvals_path()).expanduser().resolve()
    data = _load_store_unlocked(store_path)
    entry = data.get("projects", {}).get(str(root))
    if not isinstance(entry, dict):
        return "unknown"

    stored_digest = str(entry.get("fingerprint") or "")
    current = compute_project_lsp_fingerprint(root, artifacts=art)
    if stored_digest != current.digest:
        return "changed"

    decision = str(entry.get("decision") or "")
    if decision == "approved":
        return "approved"
    if decision == "declined":
        return "declined"
    return "unknown"


def record_lsp_approval(
    workspace_root: Path,
    decision: LspApprovalDecision,
    *,
    expected_fingerprint: str | None = None,
    approvals_path: Path | None = None,
    artifacts: ProjectLspArtifacts | None = None,
) -> ProjectLspFingerprint:
    """Record ``approved`` or ``declined`` for ``workspace_root``'s project LSP artifacts."""
    root = workspace_root.resolve()
    art = artifacts if artifacts is not None else discover_project_lsp_artifacts(root)
    fp = compute_project_lsp_fingerprint(root, artifacts=art)
    if expected_fingerprint is not None and fp.digest != expected_fingerprint:
        raise LspApprovalFingerprintMismatchError(
            expected=expected_fingerprint, actual=fp.digest
        )

    store_path = (approvals_path or default_lsp_approvals_path()).expanduser().resolve()
    with _store_lock(store_path):
        data = _load_store_unlocked(store_path)
        projects = data.setdefault("projects", {})
        projects[str(root)] = {
            "decision": decision,
            "fingerprint": fp.digest,
            "artifact_hashes": fp.artifact_hashes,
            "decided_at": _utc_now(),
        }
        _save_store_unlocked(store_path, data)
    return fp


def revoke_lsp_approval(
    workspace_root: Path,
    *,
    approvals_path: Path | None = None,
) -> bool:
    """Remove any stored LSP approval decision for ``workspace_root``."""
    root = workspace_root.resolve()
    store_path = (approvals_path or default_lsp_approvals_path()).expanduser().resolve()
    if not store_path.is_file():
        return False
    with _store_lock(store_path):
        data = _load_store_unlocked(store_path)
        projects = data.get("projects")
        if not isinstance(projects, dict) or str(root) not in projects:
            return False
        del projects[str(root)]
        _save_store_unlocked(store_path, data)
    return True


def build_project_lsp_approval_summary(
    workspace_root: Path,
    *,
    artifacts: ProjectLspArtifacts | None = None,
) -> tuple[str, str]:
    """Return ``(summary_text, fingerprint_digest)`` describing project LSP artifacts."""
    root = workspace_root.resolve()
    art = artifacts if artifacts is not None else discover_project_lsp_artifacts(root)
    fp = compute_project_lsp_fingerprint(root, artifacts=art)
    lines = [f"Project LSP artifacts in {root}:"]
    for lang in sorted(art.project_servers):
        srv_path, _args = art.project_servers[lang]
        try:
            rel = srv_path.relative_to(root).as_posix()
        except ValueError:
            rel = str(srv_path)
        lines.append(f"  - {lang} server: {rel}")
    if art.project_python is not None:
        try:
            rel = art.project_python.relative_to(root).as_posix()
        except ValueError:
            rel = str(art.project_python)
        lines.append(f"  - project Python: {rel}")
    if art.project_tsdk is not None:
        try:
            rel = art.project_tsdk.relative_to(root).as_posix()
        except ValueError:
            rel = str(art.project_tsdk)
        lines.append(f"  - project TypeScript: {rel}")
    lines.append(f"  Fingerprint: {fp.digest[:16]}")
    return "\n".join(lines), fp.digest


# ---------------------------------------------------------------------------
# Server resolution (global first, then approved project)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ResolvedLspServer:
    """Resolved server launch plan for one language in a workspace."""

    language: LspLanguage
    command: tuple[str, ...] | None
    source: Literal["user_config", "global", "project", "none"]
    python_path: Path | None = None
    tsdk_path: Path | None = None
    uses_project_code: bool = False
    approval_state: LspApprovalState = "not_needed"
    project_artifacts_present: bool = False
    unavailable_reason: str = ""
    install_hint: str = ""


def resolve_lsp_server(
    language: LspLanguage,
    workspace_root: Path,
    *,
    config: LspConfig | None = None,
    approvals_path: Path | None = None,
    search_path: str | None = None,
    is_docker_sandbox: bool = False,
) -> ResolvedLspServer:
    """Resolve the LSP server command and approved project runtimes for ``language``.

    Order:
    1. Docker sandbox -> always off.
    2. ``[lsp].enabled = false`` -> always off.
    3. User ``~/.maverick/config.toml`` ``[lsp.servers.<lang>].command`` (trusted user config).
    4. Globally installed server on PATH (outside ``workspace_root``) — preferred first!
    5. Project-local server inside ``workspace_root`` — ONLY if project approval is ``approved``.

    Project Python (``.venv/bin/python``) and TypeScript (``node_modules/typescript/lib``)
    are ONLY attached when project approval is ``approved``; never before approval.
    """
    hint = INSTALL_HINTS[language]
    root = workspace_root.resolve()
    if is_docker_sandbox:
        return ResolvedLspServer(
            language=language,
            command=None,
            source="none",
            unavailable_reason="LSP is disabled in the Docker sandbox (the language server would run on the host).",
            install_hint=hint,
        )

    cfg = config if config is not None else load_lsp_config(root)
    if not cfg.enabled:
        return ResolvedLspServer(
            language=language,
            command=None,
            source="none",
            unavailable_reason="LSP is disabled by [lsp].enabled = false.",
            install_hint=hint,
        )

    artifacts = discover_project_lsp_artifacts(root)
    state = approval_state_for_workspace(
        root, approvals_path=approvals_path, artifacts=artifacts
    )
    approved = state == "approved"

    # Project runtimes are attached ONLY when the workspace is explicitly approved.
    python_path = (
        artifacts.project_python if (language == "python" and approved) else None
    )
    project_tsdk = (
        artifacts.project_tsdk if (language == "typescript" and approved) else None
    )

    def _resolve_tsdk_for_non_project_server(
        srv_bin: Path | None,
    ) -> tuple[Path | None, bool, str]:
        """Return ``(tsdk_path, blocked_by_unapproved_project_ts, block_reason)`` (F105)."""
        if language != "typescript":
            return None, False, ""
        if project_tsdk is not None:
            return project_tsdk, False, ""
        global_tsdk = find_global_tsdk(
            root, server_binary=srv_bin, search_path=search_path
        )
        if global_tsdk is not None:
            return global_tsdk, False, ""
        if artifacts.project_tsdk is not None and not approved:
            if state == "changed":
                msg = (
                    "Project TypeScript (node_modules/typescript) changed since approval "
                    "and no global TypeScript install was found to isolate it; "
                    "re-approve the project LSP or install global TypeScript (npm install -g typescript)."
                )
            else:
                msg = (
                    "Found unapproved project TypeScript (node_modules/typescript) and no "
                    "global TypeScript install to isolate typescript-language-server; "
                    "approve the project LSP or install global TypeScript (npm install -g typescript)."
                )
            return None, True, msg
        return None, False, ""

    # 1. Explicit user config server command
    user_cmd = cfg.custom_commands.get(language)
    if user_cmd is not None:
        user_bin = Path(user_cmd[0]) if user_cmd else None
        tsdk_path, blocked, block_reason = _resolve_tsdk_for_non_project_server(
            user_bin
        )
        if blocked:
            return ResolvedLspServer(
                language=language,
                command=None,
                source="none",
                uses_project_code=False,
                approval_state=state,
                project_artifacts_present=True,
                unavailable_reason=block_reason,
                install_hint=hint,
            )
        return ResolvedLspServer(
            language=language,
            command=user_cmd,
            source="user_config",
            python_path=python_path,
            tsdk_path=tsdk_path,
            uses_project_code=bool(python_path or project_tsdk),
            approval_state=state,
            project_artifacts_present=artifacts.has_any,
            install_hint=hint,
        )

    # 2. Global server on PATH (strictly outside workspace_root) — preferred first!
    for exe_name, stdio_args in SERVER_CANDIDATES[language]:
        found = _find_global_executable(exe_name, root, search_path=search_path)
        if found is not None:
            tsdk_path, blocked, block_reason = _resolve_tsdk_for_non_project_server(
                found
            )
            if blocked:
                return ResolvedLspServer(
                    language=language,
                    command=None,
                    source="none",
                    uses_project_code=False,
                    approval_state=state,
                    project_artifacts_present=True,
                    unavailable_reason=block_reason,
                    install_hint=hint,
                )
            return ResolvedLspServer(
                language=language,
                command=(str(found), *stdio_args),
                source="global",
                python_path=python_path,
                tsdk_path=tsdk_path,
                uses_project_code=bool(python_path or project_tsdk),
                approval_state=state,
                project_artifacts_present=artifacts.has_any,
                install_hint=hint,
            )

    # 3. Project-local server inside workspace_root — ONLY if approved!
    proj_srv = artifacts.project_servers.get(language)
    if proj_srv is not None:
        srv_path, stdio_args = proj_srv
        if approved:
            return ResolvedLspServer(
                language=language,
                command=(str(srv_path), *stdio_args),
                source="project",
                python_path=python_path,
                tsdk_path=project_tsdk,
                uses_project_code=True,
                approval_state=state,
                project_artifacts_present=True,
                install_hint=hint,
            )
        if state == "changed":
            reason = (
                f"Project {language} language server changed since approval; "
                "re-approval is required before starting it."
            )
        elif state == "declined":
            reason = (
                f"Project {language} language server was declined; "
                f"install a global server ({hint}) or approve the project server."
            )
        else:
            reason = (
                f"Found project-local {language} language server ({srv_path.name}), "
                f"but project approval is required before starting it (or install globally: {hint})."
            )
        return ResolvedLspServer(
            language=language,
            command=None,
            source="none",
            uses_project_code=False,
            approval_state=state,
            project_artifacts_present=True,
            unavailable_reason=reason,
            install_hint=hint,
        )

    # 4. No server found anywhere
    return ResolvedLspServer(
        language=language,
        command=None,
        source="none",
        uses_project_code=False,
        approval_state=state,
        project_artifacts_present=artifacts.has_any,
        unavailable_reason=(
            f"No {language} language server found on PATH. Install with: {hint}"
        ),
        install_hint=hint,
    )


def has_any_available_lsp_server(
    workspace_root: Path,
    *,
    config: LspConfig | None = None,
    approvals_path: Path | None = None,
    search_path: str | None = None,
    is_docker_sandbox: bool = False,
) -> bool:
    """Return True if at least one supported language server can launch right now."""
    if is_docker_sandbox:
        return False
    cfg = config if config is not None else load_lsp_config(workspace_root)
    if not cfg.enabled:
        return False
    for lang in SUPPORTED_LANGUAGES:
        res = resolve_lsp_server(
            lang,
            workspace_root,
            config=cfg,
            approvals_path=approvals_path,
            search_path=search_path,
            is_docker_sandbox=is_docker_sandbox,
        )
        if res.command is not None:
            return True
    return False


def has_any_discoverable_lsp_server(
    workspace_root: Path,
    *,
    config: LspConfig | None = None,
    approvals_path: Path | None = None,
    search_path: str | None = None,
    is_docker_sandbox: bool = False,
) -> bool:
    """Return True if a language server is ready OR waiting for project approval (M40 PR 2).

    Used to decide whether to expose the ``lsp`` tool at session start so that a
    project-local server awaiting user approval is not hidden from the agent.
    """
    if is_docker_sandbox:
        return False
    cfg = config if config is not None else load_lsp_config(workspace_root)
    if not cfg.enabled:
        return False
    root = workspace_root.resolve()
    artifacts = discover_project_lsp_artifacts(root)
    for lang in SUPPORTED_LANGUAGES:
        res = resolve_lsp_server(
            lang,
            root,
            config=cfg,
            approvals_path=approvals_path,
            search_path=search_path,
            is_docker_sandbox=is_docker_sandbox,
        )
        if res.command is not None:
            return True
        if res.approval_state in {"unknown", "changed"}:
            if lang in artifacts.project_servers:
                return True
            if (
                lang == "typescript"
                and artifacts.project_tsdk is not None
                and _find_global_executable(
                    "typescript-language-server", root, search_path=search_path
                )
                is not None
            ):
                return True
    return False


def _has_any_server_for_language(
    language: LspLanguage,
    workspace_root: Path,
    *,
    config: LspConfig,
    artifacts: ProjectLspArtifacts,
    search_path: str | None = None,
) -> bool:
    """Return True if a server exists for ``language`` (user config, global, or project-local)."""
    if language in config.custom_commands:
        return True
    if language in artifacts.project_servers:
        return True
    for exe_name, _args in SERVER_CANDIDATES[language]:
        if _find_global_executable(exe_name, workspace_root, search_path=search_path):
            return True
    return False


def build_project_lsp_approval_info(
    workspace_root: Path,
    *,
    approvals_path: Path | None = None,
    config: LspConfig | None = None,
    search_path: str | None = None,
    is_docker_sandbox: bool = False,
) -> dict[str, Any] | None:
    """Build structured project-LSP approval metadata for UI/server/Zed/CLI screens.

    Returns ``None`` when LSP is disabled, running in Docker, the workspace
    contains no project-local LSP servers or runtimes, OR no language server
    exists for the discovered runtimes (F116: don't prompt on a plain ``.venv``
    when no Python language server is installed anywhere).
    """
    if is_docker_sandbox:
        return None
    root = workspace_root.resolve()
    cfg = config if config is not None else load_lsp_config(root)
    if not cfg.enabled:
        return None
    artifacts = discover_project_lsp_artifacts(root)
    if not artifacts.has_any:
        return None

    has_py_server = _has_any_server_for_language(
        "python", root, config=cfg, artifacts=artifacts, search_path=search_path
    )
    has_ts_server = _has_any_server_for_language(
        "typescript", root, config=cfg, artifacts=artifacts, search_path=search_path
    )

    items: list[dict[str, str]] = []
    if has_py_server:
        if "python" in artifacts.project_servers:
            srv_path, _args = artifacts.project_servers["python"]
            try:
                rel = srv_path.relative_to(root).as_posix()
            except ValueError:
                rel = str(srv_path)
            items.append(
                {"kind": "python_server", "label": "python server", "path": rel}
            )
        if artifacts.project_python is not None:
            try:
                rel = artifacts.project_python.relative_to(root).as_posix()
            except ValueError:
                rel = str(artifacts.project_python)
            items.append({"kind": "python", "label": "project Python", "path": rel})
    if has_ts_server:
        if "typescript" in artifacts.project_servers:
            srv_path, _args = artifacts.project_servers["typescript"]
            try:
                rel = srv_path.relative_to(root).as_posix()
            except ValueError:
                rel = str(srv_path)
            items.append(
                {"kind": "typescript_server", "label": "typescript server", "path": rel}
            )
        if artifacts.project_tsdk is not None:
            try:
                rel = artifacts.project_tsdk.relative_to(root).as_posix()
            except ValueError:
                rel = str(artifacts.project_tsdk)
            items.append(
                {"kind": "typescript", "label": "project TypeScript", "path": rel}
            )

    # F116: No server exists for any discovered project runtime -> nothing to approve.
    if not items:
        return None

    state = approval_state_for_workspace(
        root, approvals_path=approvals_path, artifacts=artifacts
    )
    summary_text, fp_digest = build_project_lsp_approval_summary(
        root, artifacts=artifacts
    )
    return {
        "status": state,
        "needs_approval": state in {"unknown", "changed"},
        "fingerprint": fp_digest,
        "artifacts": items,
        "summary": summary_text,
        "workspace_root": str(root),
    }
