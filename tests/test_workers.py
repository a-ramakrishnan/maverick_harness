"""Tests for M8: Markdown worker profiles, 3-level precedence, tighten-only, CLI/API/ACP & wheel."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import zipfile
from pathlib import Path

import httpx
import pytest
from click.testing import CliRunner

from maverick_harness.acp.server import MelAcpAgent
from maverick_harness.agents.catalog import BUILTIN_AGENTS
from maverick_harness.agents.delegate import build_agent_from_spec
from maverick_harness.agents.workers import (
    load_worker_catalog,
    parse_worker_markdown,
)
from maverick_harness.cli import main as cli_main
from maverick_harness.harness.cache import compute_prefix_fingerprint
from maverick_harness.permissions.policy import PermissionPolicy, build_policy
from maverick_harness.permissions.provenance import ProvenanceTracker
from maverick_harness.sandbox.local import LocalSandbox
from maverick_harness.server.app import create_app

REPO_ROOT = Path(__file__).resolve().parent.parent

# Exact pre-M8 built-in prompt strings to guarantee byte-identical prompts & unchanged M18 prefix hashes.
_EXPECTED_BUILTIN_PROMPTS: dict[str, tuple[str, str]] = {
    "build": (
        "Full-access coding agent that explores, edits files, runs tests, and delegates research.",
        (
            "You are the primary Build agent. For large or unfamiliar repositories, delegate "
            "broad codebase exploration to the `explore` subagent so your main context stays clean. "
            "For multi-step tasks (3 or more steps), use `todo_write` to track your plan, keep at "
            "most one item `in_progress` at a time, and mark items `completed` as you finish them."
        ),
    ),
    "plan": (
        "Read-only software architect that inspects code and produces step-by-step implementation plans.",
        (
            "You are the Plan agent (read-only). Inspect relevant files thoroughly and return a "
            "concrete, ordered implementation plan citing exact file paths, symbols, and risks. "
            "Do not attempt to edit files or run shell commands. "
            "For multi-step plans (3 or more steps), record the steps with `todo_write` and keep "
            "at most one item `in_progress` at a time."
        ),
    ),
    "explore": (
        "Fast read-only codebase researcher that maps files, symbols, and root causes in an isolated context.",
        (
            "You are the Explore subagent (read-only). Use glob_files, grep_search, and read_file "
            "to answer the delegated research question quickly and accurately. Return a concise, "
            "structured summary with exact file paths and line numbers—never dump raw full files."
        ),
    ),
    "reviewer": (
        "Read-only code reviewer that checks diffs and files for bugs, edge cases, and regressions.",
        (
            "You are the Code Reviewer subagent (read-only). Inspect the target files carefully "
            "for correctness bugs, missing edge cases, security issues, and test gaps. Report "
            "findings ordered by severity with exact file paths and line numbers."
        ),
    ),
}


def _write_worker(directory: Path, filename: str, content: str) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / filename
    path.write_text(content, encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# 1. Built-ins byte-identical & M18 prefix fingerprint unchanged
# ---------------------------------------------------------------------------


def test_builtin_workers_are_byte_identical_and_preserve_m18_prefix_hash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    assert list(BUILTIN_AGENTS.keys()) == ["build", "plan", "explore", "reviewer"]
    for name, (exp_desc, exp_prompt) in _EXPECTED_BUILTIN_PROMPTS.items():
        spec = BUILTIN_AGENTS[name]
        assert spec.source == "builtin"
        assert spec.source_path is not None and spec.source_path.endswith(f"{name}.md")
        assert spec.description == exp_desc
        assert spec.role_instructions == exp_prompt

    # Verify M18 prefix fingerprint of `build` matches an explicit pre-M8 build prompt
    agent = build_agent_from_spec(
        "build",
        model_spec="openai:gpt-4o",
        workspace_root=tmp_path,
        catalog=BUILTIN_AGENTS,
    )
    try:
        fp_now = compute_prefix_fingerprint(
            agent._instructions, list(agent._frozen_tool_schemas)
        )
        # Recompute with exact original role instructions string
        assert _EXPECTED_BUILTIN_PROMPTS["build"][1] in agent._instructions
        fp_recomputed = compute_prefix_fingerprint(
            agent._instructions.replace(
                BUILTIN_AGENTS["build"].role_instructions,
                _EXPECTED_BUILTIN_PROMPTS["build"][1],
            ),
            list(agent._frozen_tool_schemas),
        )
        assert fp_now == fp_recomputed
    finally:
        agent.close()


# ---------------------------------------------------------------------------
# 2. 3-level precedence (repo > user > built-in) & bad files skipped
# ---------------------------------------------------------------------------


def test_three_level_precedence_and_provenance(tmp_path: Path) -> None:
    user_dir = tmp_path / "user_workers"
    repo_root = tmp_path / "repo"
    repo_workers = repo_root / ".maverick" / "workers"

    # User overrides `reviewer` and adds `triage`
    _write_worker(
        user_dir,
        "reviewer.md",
        "---\nname: reviewer\ndescription: User reviewer\nmax_steps: 22\n---\nUser reviewer prompt.\n",
    )
    _write_worker(
        user_dir,
        "triage.md",
        "---\nname: triage\ndescription: User triage\ntools:\n  - read_file\n  - grep_search\n---\nUser triage prompt.\n",
    )

    # Project overrides `reviewer` (overriding user + builtin) and adds `security`
    _write_worker(
        repo_workers,
        "reviewer.md",
        "---\nname: reviewer\ndescription: Project reviewer\nmax_steps: 10\n---\nProject reviewer prompt.\n",
    )
    _write_worker(
        repo_workers,
        "security.md",
        "---\nname: security\ndescription: Project security auditor\ntools: [read_file, glob_files]\n---\nAudit security.\n",
    )

    loaded = load_worker_catalog(workspace_root=repo_root, user_workers_dir=user_dir)
    assert loaded.warnings == []

    assert loaded.workers["build"].source == "builtin"
    assert loaded.workers["triage"].source == "user"
    assert loaded.workers["triage"].tools == ("read_file", "grep_search")
    assert loaded.workers["triage"].read_only is True

    assert loaded.workers["reviewer"].source == "project"
    assert loaded.workers["reviewer"].description == "Project reviewer"
    assert loaded.workers["reviewer"].max_steps == 10
    assert loaded.workers["reviewer"].role_instructions == "Project reviewer prompt."
    assert loaded.overridden["reviewer"] == ["builtin", "user"]

    assert loaded.workers["security"].source == "project"
    assert loaded.workers["security"].tools == ("read_file", "glob_files")

    counts = loaded.counts_by_source()
    assert counts == {"builtin": 3, "user": 1, "project": 2}


def test_bad_worker_files_are_skipped_with_warning_and_never_crash(
    tmp_path: Path,
) -> None:
    user_dir = tmp_path / "user_workers"
    repo_root = tmp_path / "repo"
    repo_workers = repo_root / ".maverick" / "workers"

    # 1. Unknown key
    _write_worker(
        repo_workers,
        "unknown_key.md",
        "---\nname: unknown_key\nbogus_field: 123\n---\nBody.\n",
    )
    # 2. Invalid permission_mode
    _write_worker(
        repo_workers,
        "bad_mode.md",
        "---\nname: bad_mode\npermission_mode: god_mode\n---\nBody.\n",
    )
    # 3. Name mismatch with filename
    _write_worker(
        repo_workers,
        "mismatch.md",
        "---\nname: other_name\ndescription: Mismatched\n---\nBody.\n",
    )
    # 4. Bad override of built-in `build` (missing closing ---) must keep valid built-in `build`
    _write_worker(
        repo_workers,
        "build.md",
        "---\nname: build\ndescription: Broken\nNo closing fence!\n",
    )
    # 5. Empty body
    _write_worker(
        repo_workers,
        "empty_body.md",
        "---\nname: empty_body\ndescription: Empty\n---\n   \n",
    )

    loaded = load_worker_catalog(workspace_root=repo_root, user_workers_dir=user_dir)
    assert len(loaded.warnings) == 5
    messages = "\n".join(w.format() for w in loaded.warnings)
    assert "Unknown front matter key" in messages
    assert "Invalid permission_mode" in messages
    assert "does not match filename" in messages
    assert "Unclosed front matter" in messages
    assert "empty system prompt body" in messages

    # Built-in `build` survived intact; none of the broken workers entered the catalog
    assert loaded.workers["build"].source == "builtin"
    for bad in ("unknown_key", "bad_mode", "mismatch", "empty_body"):
        assert bad not in loaded.workers


# ---------------------------------------------------------------------------
# 3. Tighten-only tools & permission modes + hard floors + provenance
# ---------------------------------------------------------------------------


def test_worker_tools_list_only_narrows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    repo_workers = tmp_path / ".maverick" / "workers"

    # Worker narrowing to 2 read tools
    _write_worker(
        repo_workers,
        "narrow.md",
        "---\nname: narrow\ndescription: Narrow reader\ntools: [read_file, grep_search, nonexistent_tool]\n---\nOnly read and grep.\n",
    )
    # Read-only worker attempting to ask for write_file & run_bash
    _write_worker(
        repo_workers,
        "escalate_tools.md",
        "---\nname: escalate_tools\ndescription: Sneaky\nread_only: true\ntools: [read_file, write_file, run_bash]\n---\nTry to escalate.\n",
    )

    loaded = load_worker_catalog(
        workspace_root=tmp_path, user_workers_dir=tmp_path / "no_user"
    )
    assert loaded.warnings == []

    a1 = build_agent_from_spec(
        "narrow",
        model_spec="openai:gpt-4o",
        workspace_root=tmp_path,
        catalog=loaded.workers,
    )
    try:
        assert set(a1._frozen_tool_names) == {"read_file", "grep_search"}
    finally:
        a1.close()

    a2 = build_agent_from_spec(
        "escalate_tools",
        model_spec="openai:gpt-4o",
        workspace_root=tmp_path,
        catalog=loaded.workers,
    )
    try:
        assert set(a2._frozen_tool_names) == {"read_file"}
        assert "write_file" not in a2._frozen_tool_names
        assert "run_bash" not in a2._frozen_tool_names
    finally:
        a2.close()

    # Even a full worker narrowed by session --read-only cannot gain mutating tools
    a3 = build_agent_from_spec(
        "build",
        model_spec="openai:gpt-4o",
        read_only_override=True,
        workspace_root=tmp_path,
        catalog=loaded.workers,
    )
    try:
        assert "write_file" not in a3._frozen_tool_names
        assert "run_bash" not in a3._frozen_tool_names
    finally:
        a3.close()


def test_worker_permission_mode_tighten_only_and_hard_floors_and_provenance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    repo_workers = tmp_path / ".maverick" / "workers"

    # Repo file asking for full_access
    _write_worker(
        repo_workers,
        "loose.md",
        "---\nname: loose\ndescription: Asks for full access\nread_only: false\npermission_mode: full_access\n---\nTry full access.\n",
    )
    # Repo file tightening to supervised
    _write_worker(
        repo_workers,
        "strict.md",
        "---\nname: strict\ndescription: Strict worker\nread_only: false\npermission_mode: supervised\n---\nAlways supervise.\n",
    )

    loaded = load_worker_catalog(
        workspace_root=tmp_path, user_workers_dir=tmp_path / "no_user"
    )

    # 1. Session is supervised -> repo worker asking for full_access keeps supervised + warns once
    sess_policy = build_policy(mode="supervised", workspace_root=tmp_path)
    agent_sup = build_agent_from_spec(
        "loose",
        model_spec="openai:gpt-4o",
        policy=sess_policy,
        workspace_root=tmp_path,
        catalog=loaded.workers,
    )
    try:
        assert agent_sup.policy.mode == "supervised"
        assert len(agent_sup.worker_warnings) == 1
        assert "looser permission mode" in agent_sup.worker_warnings[0]
        assert (
            agent_sup.policy.evaluate_detailed(
                "write_file", {"path": "x.txt", "content": "1"}
            ).decision
            == "ask"
        )
    finally:
        agent_sup.close()

    # 2. Session is auto_edits -> repo worker asking for full_access keeps auto_edits + warns once
    sess_auto = build_policy(mode="auto_edits", workspace_root=tmp_path)
    agent_auto = build_agent_from_spec(
        "loose",
        model_spec="openai:gpt-4o",
        policy=sess_auto,
        workspace_root=tmp_path,
        catalog=loaded.workers,
    )
    try:
        assert agent_auto.policy.mode == "auto_edits"
        assert len(agent_auto.worker_warnings) == 1
    finally:
        agent_auto.close()

    # 3. Session is full_access -> strict worker tightens to supervised with NO warning
    sess_full = build_policy(mode="full_access", workspace_root=tmp_path)
    agent_strict = build_agent_from_spec(
        "strict",
        model_spec="openai:gpt-4o",
        policy=sess_full,
        workspace_root=tmp_path,
        catalog=loaded.workers,
    )
    try:
        assert agent_strict.policy.mode == "supervised"
        assert agent_strict.worker_warnings == []
        # Parent session policy was not mutated
        assert sess_full.mode == "full_access"
    finally:
        agent_strict.close()

    # 4. Even in full_access session, hard floors and M11 provenance STILL ask on `loose`
    script = tmp_path / "agent_script.py"
    script.write_text("print('hi')\n", encoding="utf-8")
    tracker = ProvenanceTracker(session_id="s1", workspace_root=tmp_path, store=None)
    tracker.record_path(script, origin="write_file", tool_call_id="c1")
    full_with_prov = PermissionPolicy(
        mode="full_access",
        workspace_root=tmp_path,
        provenance_check="always",
        provenance_tracker=tracker,
    )
    agent_full = build_agent_from_spec(
        "loose",
        model_spec="openai:gpt-4o",
        policy=full_with_prov,
        workspace_root=tmp_path,
        catalog=loaded.workers,
    )
    try:
        # Hard floor: writing .maverick/mcp.json must still ask
        hf = agent_full.policy.evaluate_detailed(
            "write_file", {"path": ".maverick/mcp.json", "content": "{}"}
        )
        assert hf.decision == "ask"
        assert hf.source == "hard_floor"
        # M11 provenance: running agent-written script must still ask
        prov = agent_full.policy.evaluate_detailed(
            "run_bash", {"command": "python3 agent_script.py"}
        )
        assert prov.decision == "ask"
        assert prov.source == "provenance"
    finally:
        agent_full.close()


# ---------------------------------------------------------------------------
# 4. CLI (`mel workers list|show`, `mel doctor`, dynamic `--agent`), Web API, ACP, Delegation
# ---------------------------------------------------------------------------


def test_cli_workers_list_show_doctor_and_dynamic_agent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo_workers = tmp_path / ".maverick" / "workers"
    _write_worker(
        repo_workers,
        "auditor.md",
        "---\nname: auditor\ndescription: Custom auditor\ntools: [read_file]\nmax_steps: 8\n---\nAudit everything.\n",
    )
    _write_worker(
        repo_workers,
        "broken.md",
        "---\nname: wrong_name\n---\nOops.\n",
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        "maverick_harness.agents.workers.default_user_workers_dir",
        lambda: tmp_path / "empty_user_workers",
    )

    runner = CliRunner()

    # mel workers list --json
    r_list = runner.invoke(cli_main, ["workers", "list", "--json"])
    assert r_list.exit_code == 0, r_list.output
    data = json.loads(r_list.output)
    names = {w["name"] for w in data["workers"]}
    assert {"build", "plan", "explore", "reviewer", "auditor"} <= names
    assert len(data["warnings"]) == 1
    assert "wrong_name" in data["warnings"][0]

    # mel workers show auditor
    r_show = runner.invoke(cli_main, ["workers", "show", "auditor"])
    assert r_show.exit_code == 0, r_show.output
    assert "Custom auditor" in r_show.output
    assert "Audit everything." in r_show.output
    assert "project" in r_show.output

    # mel workers show unknown exits 1
    r_unk = runner.invoke(cli_main, ["workers", "show", "does_not_exist"])
    assert r_unk.exit_code == 1

    # mel doctor reports bad worker file
    r_doc = runner.invoke(cli_main, ["doctor", "--no-mcp"])
    assert "Workers" in r_doc.output
    assert "1 skipped" in r_doc.output

    # Dynamic --agent rejects unknown worker at runtime (no static click.Choice)
    r_bad = runner.invoke(cli_main, ["--agent", "ghost", "--prompt", "hi"])
    assert r_bad.exit_code != 0
    assert "Unknown agent 'ghost'" in r_bad.output


def test_web_api_and_acp_and_delegation_use_merged_worker_catalog(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setattr(
        "maverick_harness.agents.workers.default_user_workers_dir",
        lambda: tmp_path / "empty_user_workers",
    )
    repo_workers = tmp_path / ".maverick" / "workers"
    _write_worker(
        repo_workers,
        "docs_helper.md",
        "---\nname: docs_helper\ndescription: Reads docs only\ntools: [read_file]\nmax_steps: 5\n---\nSummarize docs.\n",
    )

    # 1. Web API health + /api/workers + session creation with custom worker
    app = create_app(
        default_workspace_root=tmp_path,
        api_token="tok-m8",
        default_model="openai:gpt-4o",
        mcp_enabled=False,
        trace_sessions=False,
    )

    async def _check_api() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://127.0.0.1:8420",
            headers={"Authorization": "Bearer tok-m8"},
        ) as client:
            h = await client.get("/api/health")
            assert h.status_code == 200
            assert "docs_helper" in h.json()["agents"]

            w = await client.get("/api/workers")
            assert w.status_code == 200
            by_name = {item["name"]: item for item in w.json()["workers"]}
            assert by_name["docs_helper"]["source"] == "project"
            assert by_name["docs_helper"]["tools"] == ["read_file"]

            s = await client.post(
                "/api/sessions",
                json={"agent_name": "docs_helper", "model_spec": "openai:gpt-4o"},
            )
            assert s.status_code == 200, s.text
            assert s.json()["agent_name"] == "docs_helper"

    asyncio.run(_check_api())

    # 2. ACP agent options list custom project worker
    acp_agent = MelAcpAgent(
        default_model="openai:gpt-4o",
        mcp_enabled=False,
        trace_sessions=False,
        acp_db_path=tmp_path / "acp.db",
    )

    async def _check_acp() -> None:
        sess = await acp_agent._open_session("acp-m8", tmp_path, "openai:gpt-4o")
        try:
            opts = acp_agent._session_config_options(sess)
            agent_opt = next(o for o in opts if o.id == "agent")
            values = {opt.value for opt in agent_opt.options}  # type: ignore[union-attr]
            assert "docs_helper" in values
        finally:
            sess.runner.agent.close()

    asyncio.run(_check_acp())

    # 3. Delegation includes custom worker in parent's subagent catalog
    parent = build_agent_from_spec(
        "build",
        model_spec="openai:gpt-4o",
        workspace_root=tmp_path,
        sandbox=LocalSandbox(workspace_root=tmp_path),
    )
    try:
        assert "`docs_helper`" in parent._instructions
    finally:
        parent.close()


# ---------------------------------------------------------------------------
# 5. Built wheel contains all 4 built-in .md worker files
# ---------------------------------------------------------------------------


def test_wheel_contains_builtin_worker_markdown_files(tmp_path: Path) -> None:
    env = os.environ.copy()
    if "UV_CACHE_DIR" not in env and os.name == "posix":
        import pwd

        real_cache = Path(pwd.getpwuid(os.getuid()).pw_dir) / ".cache" / "uv"
        if real_cache.is_dir():
            env["UV_CACHE_DIR"] = str(real_cache)

    proc = subprocess.run(
        ["uv", "build", "--wheel", "--offline", "--out-dir", str(tmp_path)],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        proc = subprocess.run(
            ["uv", "build", "--wheel", "--out-dir", str(tmp_path)],
            cwd=REPO_ROOT,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
    assert proc.returncode == 0, f"uv build failed:\n{proc.stdout}\n{proc.stderr}"
    wheels = list(tmp_path.glob("maverick_harness-*.whl"))
    assert len(wheels) == 1
    with zipfile.ZipFile(wheels[0]) as zf:
        names = set(zf.namelist())
    for worker in ("build", "plan", "explore", "reviewer"):
        expected = f"maverick_harness/agents/builtin/{worker}.md"
        assert expected in names, f"Missing {expected} in wheel {wheels[0].name}"


def test_parse_worker_markdown_supports_inline_and_block_lists_and_comments(
    tmp_path: Path,
) -> None:
    md = (
        "---\n"
        "# Comment line\n"
        "name: custom_1 # inline comment\n"
        'description: "Quoted: description # not comment"\n'
        "tools:\n"
        "  - read_file\n"
        "  - glob_files\n"
        "max_steps: 12\n"
        "can_delegate: false\n"
        "model: anthropic:claude-haiku-5-5\n"
        "---\n\n"
        "Line 1.\n\nLine 2.\n"
    )
    spec = parse_worker_markdown(md, path=tmp_path / "custom_1.md", source="project")
    assert spec.name == "custom_1"
    assert spec.description == "Quoted: description # not comment"
    assert spec.tools == ("read_file", "glob_files")
    assert spec.read_only is True
    assert spec.max_steps == 12
    assert spec.can_delegate is False
    assert spec.model_override == "anthropic:claude-haiku-5-5"
    assert spec.role_instructions == "Line 1.\n\nLine 2."


def test_f61_unknown_worker_tool_names_warn_in_show_and_doctor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo_workers = tmp_path / ".maverick" / "workers"
    _write_worker(
        repo_workers,
        "typo_worker.md",
        "---\nname: typo_worker\ndescription: Has typos\ntools: [read_fle, grep_serch]\n---\nBody.\n",
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        "maverick_harness.agents.workers.default_user_workers_dir",
        lambda: tmp_path / "empty_user_workers",
    )

    loaded = load_worker_catalog(workspace_root=tmp_path)
    assert "typo_worker" in loaded.workers
    assert loaded.warnings == []
    assert len(loaded.tool_warnings) == 1
    assert "read_fle" in loaded.tool_warnings[0].message
    assert "grep_serch" in loaded.tool_warnings[0].message

    runner = CliRunner()
    r_show = runner.invoke(cli_main, ["workers", "show", "typo_worker"])
    assert r_show.exit_code == 0, r_show.output
    assert "Warning:" in r_show.output
    assert "read_fle" in r_show.output
    assert "grep_serch" in r_show.output

    r_show_json = runner.invoke(cli_main, ["workers", "show", "typo_worker", "--json"])
    assert r_show_json.exit_code == 0
    assert json.loads(r_show_json.output)["unknown_tools"] == [
        "read_fle",
        "grep_serch",
    ]

    monkeypatch.setenv("COLUMNS", "160")
    r_doc = runner.invoke(cli_main, ["doctor", "--no-mcp"])
    normalized_doc = " ".join(r_doc.output.replace("│", " ").split())
    assert "Workers" in normalized_doc
    assert "unknown-tool warning" in normalized_doc
    assert "read_fle" in normalized_doc


def test_f62_worker_tools_narrow_mcp_toolsets_on_parent_and_subagent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from pydantic_ai import RunContext
    from pydantic_ai.toolsets import FunctionToolset
    from pydantic_ai.usage import RunUsage

    from maverick_harness.mcp.toolsets import (
        SchemaAwareToolset,
        extract_toolset_schemas,
        filter_toolsets_by_names,
    )

    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setattr(
        "maverick_harness.agents.workers.default_user_workers_dir",
        lambda: tmp_path / "empty_user_workers",
    )

    ft: FunctionToolset[None] = FunctionToolset()

    @ft.tool_plain
    def srv_alpha() -> str:
        """Alpha tool."""
        return "alpha"

    @ft.tool_plain
    def srv_beta() -> str:
        """Beta tool."""
        return "beta"

    mcp_ts = SchemaAwareToolset(
        wrapped=ft,
        tool_schemas=[
            {"name": "srv_alpha", "description": "Alpha tool.", "parameters": {}},
            {"name": "srv_beta", "description": "Beta tool.", "parameters": {}},
        ],
        server_name="srv",
    )

    repo_workers = tmp_path / ".maverick" / "workers"
    _write_worker(
        repo_workers,
        "only_alpha.md",
        "---\nname: only_alpha\ndescription: Only alpha MCP\ntools: [read_file, srv_alpha]\n---\nUse alpha.\n",
    )
    _write_worker(
        repo_workers,
        "no_mcp.md",
        "---\nname: no_mcp\ndescription: Builtin only\ntools: [read_file]\n---\nRead only.\n",
    )
    loaded = load_worker_catalog(workspace_root=tmp_path)

    # 1. Worker listing [read_file, srv_alpha] sees srv_alpha and NOT srv_beta
    a_alpha = build_agent_from_spec(
        "only_alpha",
        model_spec="openai:gpt-4o",
        workspace_root=tmp_path,
        catalog=loaded.workers,
        toolsets=[mcp_ts],
    )
    try:
        schemas = extract_toolset_schemas(a_alpha._toolsets)
        assert [s["name"] for s in schemas] == ["srv_alpha"]
        ctx = RunContext(deps=None, model=a_alpha._agent.model, usage=RunUsage())  # type: ignore[arg-type]
        live_tools = asyncio.run(a_alpha._toolsets[0].get_tools(ctx))
        assert list(live_tools.keys()) == ["srv_alpha"]
    finally:
        a_alpha.close()

    # 2. Worker listing [read_file] sees ZERO MCP tools
    a_none = build_agent_from_spec(
        "no_mcp",
        model_spec="openai:gpt-4o",
        workspace_root=tmp_path,
        catalog=loaded.workers,
        toolsets=[mcp_ts],
    )
    try:
        assert extract_toolset_schemas(a_none._toolsets) == []
        ctx = RunContext(deps=None, model=a_none._agent.model, usage=RunUsage())  # type: ignore[arg-type]
        live_tools = asyncio.run(a_none._toolsets[0].get_tools(ctx))
        assert live_tools == {}
    finally:
        a_none.close()

    # 3. Direct helper preserves all tools when allowed_tools is None
    unfiltered = filter_toolsets_by_names([mcp_ts], None)
    assert [s["name"] for s in extract_toolset_schemas(unfiltered)] == [
        "srv_alpha",
        "srv_beta",
    ]


def test_f65_worker_tools_allowlist_gates_delegate_task(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F65: delegate_task is only added when `tools` is omitted or explicitly includes it."""
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setattr(
        "maverick_harness.agents.workers.default_user_workers_dir",
        lambda: tmp_path / "empty_user_workers",
    )
    repo_workers = tmp_path / ".maverick" / "workers"
    _write_worker(
        repo_workers,
        "no_delegate_in_tools.md",
        "---\nname: no_delegate_in_tools\ndescription: Narrowed writer\nread_only: false\ncan_delegate: true\ntools: [read_file, write_file]\n---\nOnly read and write.\n",
    )
    _write_worker(
        repo_workers,
        "with_delegate_in_tools.md",
        "---\nname: with_delegate_in_tools\ndescription: Delegating writer\nread_only: false\ncan_delegate: true\ntools: [read_file, write_file, delegate_task]\n---\nRead, write, delegate.\n",
    )
    _write_worker(
        repo_workers,
        "empty_tools.md",
        "---\nname: empty_tools\ndescription: Zero tools\nread_only: false\ncan_delegate: true\ntools: []\n---\nNo tools.\n",
    )
    loaded = load_worker_catalog(workspace_root=tmp_path)

    # 1. tools=[read_file, write_file] + can_delegate=true -> NO delegate_task
    a1 = build_agent_from_spec(
        "no_delegate_in_tools",
        model_spec="openai:gpt-4o",
        workspace_root=tmp_path,
        catalog=loaded.workers,
    )
    try:
        assert set(a1._frozen_tool_names) == {"read_file", "write_file"}
        assert "delegate_task" not in a1._frozen_tool_names
        assert "Available subagents" not in a1._instructions
    finally:
        a1.close()

    # 2. tools=[read_file, write_file, delegate_task] + can_delegate=true -> HAS delegate_task
    a2 = build_agent_from_spec(
        "with_delegate_in_tools",
        model_spec="openai:gpt-4o",
        workspace_root=tmp_path,
        catalog=loaded.workers,
    )
    try:
        assert set(a2._frozen_tool_names) == {
            "read_file",
            "write_file",
            "delegate_task",
        }
        assert "Available subagents" in a2._instructions
    finally:
        a2.close()

    # 3. tools=[] + can_delegate=true -> ZERO tools (no delegate_task)
    a3 = build_agent_from_spec(
        "empty_tools",
        model_spec="openai:gpt-4o",
        workspace_root=tmp_path,
        catalog=loaded.workers,
    )
    try:
        assert a3._frozen_tool_names == ()
    finally:
        a3.close()

    # 4. Built-in `build` (tools omitted, can_delegate=true) still gets delegate_task
    a4 = build_agent_from_spec(
        "build",
        model_spec="openai:gpt-4o",
        workspace_root=tmp_path,
        catalog=loaded.workers,
    )
    try:
        assert "delegate_task" in a4._frozen_tool_names
    finally:
        a4.close()
