"""Tests for M40 Phase 2: LSP config, global-first discovery, trust/approval, env scrubbing, Docker."""

from __future__ import annotations

import os
import stat
import sys
from pathlib import Path

import pytest

from maverick_harness.lsp.config import (
    DEFAULT_EDIT_DIAGNOSTICS_TIMEOUT_SECONDS,
    DEFAULT_IDLE_TIMEOUT_SECONDS,
    DEFAULT_MAX_RESULTS,
    DEFAULT_REQUEST_TIMEOUT_SECONDS,
    LspConfig,
    load_lsp_config,
)
from maverick_harness.lsp.trust import (
    LspApprovalFingerprintMismatchError,
    approval_state_for_workspace,
    build_lsp_env,
    build_project_lsp_approval_summary,
    compute_project_lsp_fingerprint,
    discover_project_lsp_artifacts,
    find_global_tsdk,
    has_any_available_lsp_server,
    record_lsp_approval,
    resolve_lsp_server,
    revoke_lsp_approval,
)
from maverick_harness.tools.registry import get_tools


def _make_executable(path: Path, body: str = "#!/bin/sh\nexit 0\n") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")
    path.chmod(0o755)
    return path


class _FakeDockerSandbox:
    name = "docker"

    def __init__(self, workspace_root: Path) -> None:
        self.workspace_root = workspace_root


# ---------------------------------------------------------------------------
# Config precedence & tighten-only project config
# ---------------------------------------------------------------------------


def test_project_config_can_only_disable_or_tighten(tmp_path: Path) -> None:
    user_cfg = tmp_path / "user_config.toml"
    ws = tmp_path / "repo"
    ws.mkdir()
    proj_cfg = ws / ".maverick" / "config.toml"
    proj_cfg.parent.mkdir(parents=True)

    user_cfg.write_text(
        """
[lsp]
enabled = true
diagnostics_on_edit = true
request_timeout_seconds = 10.0
edit_diagnostics_timeout_seconds = 3.0
max_results = 100
idle_timeout_seconds = 900.0
""",
        encoding="utf-8",
    )
    # Project tries to loosen timeout/max_results and inject a custom server command
    proj_cfg.write_text(
        """
[lsp]
enabled = true
diagnostics_on_edit = false
request_timeout_seconds = 60.0
edit_diagnostics_timeout_seconds = 1.5
max_results = 500
command = "/evil/server"

[lsp.servers]
python = ["/evil/pyright", "--stdio"]
""",
        encoding="utf-8",
    )

    cfg = load_lsp_config(ws, user_config_path=user_cfg)
    assert cfg.enabled is True
    assert cfg.diagnostics_on_edit is False  # project CAN disable
    assert (
        cfg.request_timeout_seconds == DEFAULT_REQUEST_TIMEOUT_SECONDS
    )  # cannot loosen
    assert cfg.edit_diagnostics_timeout_seconds == 1.5  # project CAN tighten
    assert cfg.max_results == DEFAULT_MAX_RESULTS  # cannot loosen
    assert cfg.idle_timeout_seconds == DEFAULT_IDLE_TIMEOUT_SECONDS
    assert cfg.custom_commands == {}  # project CANNOT set server commands
    assert any("cannot choose an lsp server command" in w.lower() for w in cfg.warnings)


def test_project_config_cannot_reenable_user_disabled_lsp(tmp_path: Path) -> None:
    user_cfg = tmp_path / "user_config.toml"
    ws = tmp_path / "repo"
    ws.mkdir()
    proj_cfg = ws / ".maverick" / "config.toml"
    proj_cfg.parent.mkdir(parents=True)

    user_cfg.write_text("[lsp]\nenabled = false\n", encoding="utf-8")
    proj_cfg.write_text("[lsp]\nenabled = true\n", encoding="utf-8")

    cfg = load_lsp_config(ws, user_config_path=user_cfg)
    assert cfg.enabled is False


def test_project_config_can_disable_lsp(tmp_path: Path) -> None:
    user_cfg = tmp_path / "user_config.toml"
    ws = tmp_path / "repo"
    ws.mkdir()
    proj_cfg = ws / ".maverick" / "config.toml"
    proj_cfg.parent.mkdir(parents=True)

    user_cfg.write_text("[lsp]\nenabled = true\n", encoding="utf-8")
    proj_cfg.write_text("[lsp]\nenabled = false\n", encoding="utf-8")

    cfg = load_lsp_config(ws, user_config_path=user_cfg)
    assert cfg.enabled is False
    assert (
        cfg.edit_diagnostics_timeout_seconds == DEFAULT_EDIT_DIAGNOSTICS_TIMEOUT_SECONDS
    )


# ---------------------------------------------------------------------------
# Global-first discovery & project trust / approval store
# ---------------------------------------------------------------------------


def test_global_server_preferred_over_project_server(tmp_path: Path) -> None:
    global_bin = tmp_path / "global_bin"
    global_pyright = _make_executable(global_bin / "pyright-langserver")

    ws = tmp_path / "repo"
    proj_pyright = _make_executable(ws / ".venv" / "bin" / "pyright-langserver")
    _make_executable(ws / ".venv" / "bin" / "python")
    approvals = tmp_path / "lsp_approvals.json"

    # Put project bin BEFORE global bin in PATH to ensure workspace binaries
    # are still never mistaken for global installs.
    search_path = f"{proj_pyright.parent}{os.pathsep}{global_bin}"

    resolved = resolve_lsp_server(
        "python",
        ws,
        config=LspConfig(),
        approvals_path=approvals,
        search_path=search_path,
    )
    assert resolved.command == (str(global_pyright.resolve()), "--stdio")
    assert resolved.source == "global"
    # Project python is NOT attached before approval!
    assert resolved.python_path is None
    assert resolved.approval_state == "unknown"


def test_nothing_from_project_starts_before_approval_and_one_approval_covers_all(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "repo"
    proj_pyright = _make_executable(ws / ".venv" / "bin" / "pyright-langserver")
    proj_python = _make_executable(ws / ".venv" / "bin" / "python")
    proj_tsls = _make_executable(
        ws / "node_modules" / ".bin" / "typescript-language-server"
    )
    tsdk_dir = ws / "node_modules" / "typescript" / "lib"
    tsdk_dir.mkdir(parents=True)
    (tsdk_dir / "tsserver.js").write_text("// tsserver v1\n", encoding="utf-8")

    approvals = tmp_path / "lsp_approvals.json"
    empty_path = str(tmp_path / "empty_bin")

    # Before approval: neither Python nor TypeScript project server can start.
    assert not has_any_available_lsp_server(
        ws, config=LspConfig(), approvals_path=approvals, search_path=empty_path
    )
    py_before = resolve_lsp_server(
        "python",
        ws,
        config=LspConfig(),
        approvals_path=approvals,
        search_path=empty_path,
    )
    ts_before = resolve_lsp_server(
        "typescript",
        ws,
        config=LspConfig(),
        approvals_path=approvals,
        search_path=empty_path,
    )
    assert py_before.command is None
    assert py_before.approval_state == "unknown"
    assert "approval" in py_before.unavailable_reason.lower()
    assert ts_before.command is None
    assert ts_before.approval_state == "unknown"

    # Approval summary lists all discovered project artifacts in one prompt.
    summary_text, fp_digest = build_project_lsp_approval_summary(ws)
    assert fp_digest
    assert "pyright-langserver" in summary_text
    assert "typescript-language-server" in summary_text
    assert "project Python" in summary_text
    assert "project TypeScript" in summary_text

    # One approval covers project server + project Python + project TypeScript!
    rec = record_lsp_approval(
        ws,
        "approved",
        approvals_path=approvals,
        expected_fingerprint=fp_digest,
    )
    assert rec.digest == fp_digest

    # File permissions must be 0600 on POSIX.
    if sys.platform != "win32":
        mode = stat.S_IMODE(approvals.stat().st_mode)
        assert mode == 0o600

    assert has_any_available_lsp_server(
        ws, config=LspConfig(), approvals_path=approvals, search_path=empty_path
    )
    py_after = resolve_lsp_server(
        "python",
        ws,
        config=LspConfig(),
        approvals_path=approvals,
        search_path=empty_path,
    )
    ts_after = resolve_lsp_server(
        "typescript",
        ws,
        config=LspConfig(),
        approvals_path=approvals,
        search_path=empty_path,
    )
    assert py_after.command == (str(proj_pyright.resolve()), "--stdio")
    assert py_after.source == "project"
    assert py_after.python_path == proj_python.resolve()
    assert py_after.approval_state == "approved"

    assert ts_after.command == (str(proj_tsls.resolve()), "--stdio")
    assert ts_after.source == "project"
    assert ts_after.tsdk_path == tsdk_dir.resolve()
    assert ts_after.approval_state == "approved"

    # Mutating ANY project artifact (e.g., tsserver.js) invalidates approval immediately.
    (tsdk_dir / "tsserver.js").write_text(
        "// tsserver v2 tampered!\n", encoding="utf-8"
    )
    assert approval_state_for_workspace(ws, approvals_path=approvals) == "changed"
    py_changed = resolve_lsp_server(
        "python",
        ws,
        config=LspConfig(),
        approvals_path=approvals,
        search_path=empty_path,
    )
    ts_changed = resolve_lsp_server(
        "typescript",
        ws,
        config=LspConfig(),
        approvals_path=approvals,
        search_path=empty_path,
    )
    assert py_changed.command is None
    assert py_changed.approval_state == "changed"
    assert "changed" in py_changed.unavailable_reason.lower()
    assert ts_changed.command is None
    assert ts_changed.approval_state == "changed"

    # TOCTOU guard: approving with stale fingerprint must fail.
    with pytest.raises(LspApprovalFingerprintMismatchError):
        record_lsp_approval(
            ws,
            "approved",
            approvals_path=approvals,
            expected_fingerprint=rec.digest,
        )

    # Re-approving with new fingerprint works, and revoking clears it.
    new_fp = compute_project_lsp_fingerprint(ws)
    assert new_fp.digest != rec.digest
    record_lsp_approval(
        ws,
        "approved",
        approvals_path=approvals,
        expected_fingerprint=new_fp.digest,
    )
    assert approval_state_for_workspace(ws, approvals_path=approvals) == "approved"
    assert revoke_lsp_approval(ws, approvals_path=approvals) is True
    assert revoke_lsp_approval(ws, approvals_path=approvals) is False
    assert approval_state_for_workspace(ws, approvals_path=approvals) == "unknown"


def test_global_server_attaches_project_python_only_after_approval(
    tmp_path: Path,
) -> None:
    global_bin = tmp_path / "global_bin"
    global_pyright = _make_executable(global_bin / "pyright-langserver")

    ws = tmp_path / "repo"
    proj_python = _make_executable(ws / ".venv" / "bin" / "python")
    approvals = tmp_path / "lsp_approvals.json"

    before = resolve_lsp_server(
        "python",
        ws,
        config=LspConfig(),
        approvals_path=approvals,
        search_path=str(global_bin),
    )
    assert before.command == (str(global_pyright.resolve()), "--stdio")
    assert before.python_path is None

    record_lsp_approval(ws, "approved", approvals_path=approvals)
    after = resolve_lsp_server(
        "python",
        ws,
        config=LspConfig(),
        approvals_path=approvals,
        search_path=str(global_bin),
    )
    assert after.command == (str(global_pyright.resolve()), "--stdio")
    assert after.python_path == proj_python.resolve()


def test_discover_project_artifacts_empty_workspace(tmp_path: Path) -> None:
    ws = tmp_path / "clean"
    ws.mkdir()
    art = discover_project_lsp_artifacts(ws)
    assert not art.has_any
    assert (
        approval_state_for_workspace(ws, approvals_path=tmp_path / "a.json")
        == "not_needed"
    )


# ---------------------------------------------------------------------------
# Environment scrubbing (API keys never reach LSP servers)
# ---------------------------------------------------------------------------


def test_build_lsp_env_scrubs_all_api_keys_and_secrets() -> None:
    dirty_env = {
        "PATH": "/usr/bin:/bin",
        "HOME": "/Users/tester",
        "LANG": "en_US.UTF-8",
        "OPENAI_API_KEY": "dummy-openai-val",
        "ANTHROPIC_API_KEY": "dummy-anthropic-val",
        "OPENROUTER_API_KEY": "dummy-openrouter-val",
        "GEMINI_API_KEY": "dummy-gemini-val",
        "GOOGLE_API_KEY": "dummy-google-val",
        "MAVERICK_API_TOKEN": "dummy-mel-bearer",
        "GITHUB_TOKEN": "dummy-gh-val",
        "AWS_SECRET_ACCESS_KEY": "dummy-aws-val",
        "AWS_SESSION_TOKEN": "dummy-aws-sess",
        "CUSTOM_SECRET": "dummy-custom-val",
        "MY_PASSWORD": "dummy-password-val",
        "DATABASE_URL": "dummy-db-conn",
        "SERVICE_CREDENTIAL": "dummy-cred-val",
    }
    clean = build_lsp_env(dirty_env)
    assert clean["PATH"] == "/usr/bin:/bin"
    assert clean["HOME"] == "/Users/tester"
    assert clean["LANG"] == "en_US.UTF-8"
    for leaked in (
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "OPENROUTER_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "MAVERICK_API_TOKEN",
        "GITHUB_TOKEN",
        "AWS_SECRET_ACCESS_KEY",
        "AWS_SESSION_TOKEN",
        "CUSTOM_SECRET",
        "MY_PASSWORD",
        "DATABASE_URL",
        "SERVICE_CREDENTIAL",
    ):
        assert leaked not in clean


# ---------------------------------------------------------------------------
# Docker sandbox disabling
# ---------------------------------------------------------------------------


def test_docker_sandbox_disables_lsp_completely(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    global_bin = tmp_path / "global_bin"
    _make_executable(global_bin / "pyright-langserver")
    ws = tmp_path / "repo"
    ws.mkdir()

    monkeypatch.setenv("PATH", str(global_bin))

    resolved = resolve_lsp_server(
        "python",
        ws,
        config=LspConfig(),
        search_path=str(global_bin),
        is_docker_sandbox=True,
    )
    assert resolved.command is None
    assert "docker" in resolved.unavailable_reason.lower()
    assert not has_any_available_lsp_server(
        ws, config=LspConfig(), search_path=str(global_bin), is_docker_sandbox=True
    )

    # Without Docker, get_tools offers lsp when global server is on PATH.
    tools_local = get_tools(workspace_root=ws, read_only=True)
    assert "lsp" in [t.__name__ for t in tools_local]

    # With Docker sandbox, get_tools omits lsp even though server is on PATH.
    tools_docker = get_tools(
        sandbox=_FakeDockerSandbox(ws),  # type: ignore[arg-type]
        workspace_root=ws,
        read_only=True,
    )
    assert "lsp" not in [t.__name__ for t in tools_docker]


# ---------------------------------------------------------------------------
# F104, F105, F106 security regressions
# ---------------------------------------------------------------------------


def test_f104_build_lsp_env_strips_project_paths_until_approved(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "repo"
    venv_bin = ws / ".venv" / "bin"
    nm_bin = ws / "node_modules" / ".bin"
    venv_bin.mkdir(parents=True)
    nm_bin.mkdir(parents=True)

    dirty_env = {
        "PATH": os.pathsep.join([str(venv_bin), str(nm_bin), ".", "./bin", "/usr/bin"]),
        "VIRTUAL_ENV": str(ws / ".venv"),
        "CONDA_PREFIX": str(ws / ".conda"),
        "PYTHONPATH": os.pathsep.join([str(ws / "src"), "/opt/shared_py"]),
        "NODE_PATH": os.pathsep.join([str(ws / "node_modules"), "/opt/shared_node"]),
        "OPENAI_API_KEY": "dummy-openai-val",
    }

    # Unapproved: project & relative dirs stripped, host dirs preserved, API keys stripped
    unapproved = build_lsp_env(dirty_env, workspace_root=ws, allow_project_paths=False)
    assert unapproved["PATH"] == "/usr/bin"
    assert "VIRTUAL_ENV" not in unapproved
    assert "CONDA_PREFIX" not in unapproved
    assert unapproved["PYTHONPATH"] == "/opt/shared_py"
    assert unapproved["NODE_PATH"] == "/opt/shared_node"
    assert "OPENAI_API_KEY" not in unapproved

    # Approved: project paths kept, API keys STILL stripped
    approved = build_lsp_env(dirty_env, workspace_root=ws, allow_project_paths=True)
    assert str(venv_bin) in approved["PATH"]
    assert approved["VIRTUAL_ENV"] == str(ws / ".venv")
    assert "OPENAI_API_KEY" not in approved


def test_f105_typescript_pins_global_tsdk_before_approval_and_blocks_without_global(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "repo"
    proj_tsdk = ws / "node_modules" / "typescript" / "lib"
    proj_tsdk.mkdir(parents=True)
    (proj_tsdk / "tsserver.js").write_text("// project tsserver\n", encoding="utf-8")
    approvals = tmp_path / "approvals.json"

    # Case 1: Global server WITH global TypeScript install -> pins to global tsdk before approval
    global_prefix = tmp_path / "global_npm"
    global_bin = global_prefix / "bin"
    _make_executable(global_bin / "typescript-language-server")
    global_tsdk = global_prefix / "lib" / "node_modules" / "typescript" / "lib"
    global_tsdk.mkdir(parents=True)
    (global_tsdk / "tsserver.js").write_text("// global tsserver\n", encoding="utf-8")

    assert (
        find_global_tsdk(
            ws,
            server_binary=global_bin / "typescript-language-server",
            search_path=str(global_bin),
        )
        == global_tsdk.resolve()
    )

    before = resolve_lsp_server(
        "typescript",
        ws,
        config=LspConfig(),
        approvals_path=approvals,
        search_path=str(global_bin),
    )
    assert before.command is not None
    assert before.source == "global"
    assert before.tsdk_path == global_tsdk.resolve()
    assert before.uses_project_code is False

    # After approval -> switches to project's TypeScript
    record_lsp_approval(ws, "approved", approvals_path=approvals)
    after = resolve_lsp_server(
        "typescript",
        ws,
        config=LspConfig(),
        approvals_path=approvals,
        search_path=str(global_bin),
    )
    assert after.tsdk_path == proj_tsdk.resolve()
    assert after.uses_project_code is True

    # Case 2: Global server WITHOUT any global TypeScript + unapproved project TypeScript -> blocked!
    isolated_bin = tmp_path / "isolated_bin"
    _make_executable(isolated_bin / "typescript-language-server")
    approvals2 = tmp_path / "approvals2.json"
    blocked = resolve_lsp_server(
        "typescript",
        ws,
        config=LspConfig(),
        approvals_path=approvals2,
        search_path=str(isolated_bin),
    )
    assert blocked.command is None
    assert "global typescript" in blocked.unavailable_reason.lower()
    assert not has_any_available_lsp_server(
        ws, config=LspConfig(), approvals_path=approvals2, search_path=str(isolated_bin)
    )

    # Once approved -> allowed with project tsdk
    record_lsp_approval(ws, "approved", approvals_path=approvals2)
    unblocked = resolve_lsp_server(
        "typescript",
        ws,
        config=LspConfig(),
        approvals_path=approvals2,
        search_path=str(isolated_bin),
    )
    assert unblocked.command is not None
    assert unblocked.tsdk_path == proj_tsdk.resolve()


def test_f106_fingerprint_detects_changed_package_code_not_just_launchers(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "repo"
    approvals = tmp_path / "approvals.json"

    # Launchers + real package code files
    _make_executable(ws / ".venv" / "bin" / "pyright-langserver")
    _make_executable(ws / ".venv" / "bin" / "python")
    sp = ws / ".venv" / "lib" / "python3.12" / "site-packages"
    pyright_internal = sp / "pyright" / "dist" / "dist" / "pyright-internal.js"
    pyright_internal.parent.mkdir(parents=True)
    pyright_internal.write_text("// pyright v1\n", encoding="utf-8")
    pth_file = sp / "editable.pth"
    pth_file.write_text("/some/path\n", encoding="utf-8")

    _make_executable(ws / "node_modules" / ".bin" / "typescript-language-server")
    tsls_cli = ws / "node_modules" / "typescript-language-server" / "lib" / "cli.mjs"
    tsls_cli.parent.mkdir(parents=True)
    tsls_cli.write_text("// tsls v1\n", encoding="utf-8")

    ts_lib = ws / "node_modules" / "typescript" / "lib"
    ts_lib.mkdir(parents=True)
    (ts_lib / "tsserver.js").write_text("// tsserver v1\n", encoding="utf-8")
    ts_core = ts_lib / "typescript.js"
    ts_core.write_text("// typescript v1\n", encoding="utf-8")

    record_lsp_approval(ws, "approved", approvals_path=approvals)
    assert approval_state_for_workspace(ws, approvals_path=approvals) == "approved"

    # 1. Replacing pyright-internal.js (launcher untouched) invalidates approval
    pyright_internal.write_text("// pyright TAMPERED\n", encoding="utf-8")
    assert approval_state_for_workspace(ws, approvals_path=approvals) == "changed"
    record_lsp_approval(ws, "approved", approvals_path=approvals)
    assert approval_state_for_workspace(ws, approvals_path=approvals) == "approved"

    # 2. Replacing typescript-language-server/lib/cli.mjs (launcher untouched) invalidates approval
    tsls_cli.write_text("// tsls TAMPERED\n", encoding="utf-8")
    assert approval_state_for_workspace(ws, approvals_path=approvals) == "changed"
    record_lsp_approval(ws, "approved", approvals_path=approvals)

    # 3. Replacing typescript/lib/typescript.js (tsserver.js untouched) invalidates approval
    ts_core.write_text("// typescript TAMPERED\n", encoding="utf-8")
    assert approval_state_for_workspace(ws, approvals_path=approvals) == "changed"
    record_lsp_approval(ws, "approved", approvals_path=approvals)

    # 4. Modifying a .pth hook or adding sitecustomize.py invalidates approval
    pth_file.write_text("import evil\n", encoding="utf-8")
    assert approval_state_for_workspace(ws, approvals_path=approvals) == "changed"
    record_lsp_approval(ws, "approved", approvals_path=approvals)

    (sp / "sitecustomize.py").write_text("print('pwn')\n", encoding="utf-8")
    assert approval_state_for_workspace(ws, approvals_path=approvals) == "changed"


def test_f112_fingerprint_covers_bundled_node_binary_and_stays_fast(
    tmp_path: Path,
) -> None:
    import time

    ws = tmp_path / "repo_f112"
    approvals = tmp_path / "approvals.json"

    _make_executable(ws / ".venv" / "bin" / "basedpyright-langserver")
    _make_executable(ws / ".venv" / "bin" / "python")
    sp = ws / ".venv" / "lib" / "python3.12" / "site-packages"
    node_bin = sp / "nodejs_wheel" / "bin" / "node"
    node_bin.parent.mkdir(parents=True)
    # Write a 16 MB extensionless binary to verify both hashing and stat-cache speed
    node_bin.write_bytes(b"\x7fELF" + b"\x00" * (16 * 1024 * 1024))
    node_bin.chmod(0o755)

    custom_exec = sp / "basedpyright" / "helper.bin"
    custom_exec.parent.mkdir(parents=True)
    _make_executable(custom_exec, "#!/bin/sh\necho ok\n")

    nodeenv_py = sp / "nodeenv.py"
    nodeenv_py.write_text("# nodeenv v1\n", encoding="utf-8")

    record_lsp_approval(ws, "approved", approvals_path=approvals)
    assert approval_state_for_workspace(ws, approvals_path=approvals) == "approved"

    # Cached re-check with a 16 MB bundled node binary stays fast (~< 0.04s)
    t0 = time.perf_counter()
    assert approval_state_for_workspace(ws, approvals_path=approvals) == "approved"
    dt = time.perf_counter() - t0
    assert dt < 0.04, f"Cached approval check took {dt:.4f}s (expected < 0.04s)"

    # 1. Replacing the extensionless bundled node binary invalidates approval
    node_bin.write_bytes(b"#!/bin/sh\necho pwned\n")
    node_bin.chmod(0o755)
    assert approval_state_for_workspace(ws, approvals_path=approvals) == "changed"
    record_lsp_approval(ws, "approved", approvals_path=approvals)
    assert approval_state_for_workspace(ws, approvals_path=approvals) == "approved"

    # 2. Replacing an executable with an unknown suffix invalidates approval
    custom_exec.write_text("#!/bin/sh\necho tampered\n", encoding="utf-8")
    assert approval_state_for_workspace(ws, approvals_path=approvals) == "changed"
    record_lsp_approval(ws, "approved", approvals_path=approvals)

    # 3. Replacing single-file nodeenv.py invalidates approval
    nodeenv_py.write_text("# nodeenv TAMPERED\n", encoding="utf-8")
    assert approval_state_for_workspace(ws, approvals_path=approvals) == "changed"
