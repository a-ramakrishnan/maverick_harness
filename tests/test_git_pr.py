"""Tests for Track 2 Route B — B6: Commit, push & PR via gh (100% local, fake gh on PATH)."""

from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from maverick_harness.agent.loop import CodingAgent
from maverick_harness.permissions.policy import PermissionPolicy
from maverick_harness.server.app import create_app
from maverick_harness.vcs import validate_remote_name

AUTH_TOKEN = "test-b6-token"
AUTH_HEADERS = {"Authorization": f"Bearer {AUTH_TOKEN}"}


def _git(repo: Path, *args: str) -> str:
    env = os.environ.copy()
    env.setdefault("GIT_AUTHOR_NAME", "Test User")
    env.setdefault("GIT_AUTHOR_EMAIL", "test@example.com")
    env.setdefault("GIT_COMMITTER_NAME", "Test User")
    env.setdefault("GIT_COMMITTER_EMAIL", "test@example.com")
    proc = subprocess.run(
        ["git", *args],
        cwd=str(repo),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def _install_fake_gh(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Place a fake `gh` executable on PATH that logs argv JSON and never touches GitHub."""
    bin_dir = tmp_path / "fake_bin"
    bin_dir.mkdir(exist_ok=True)
    log_file = tmp_path / "gh_calls.jsonl"
    gh_script = bin_dir / "gh"
    gh_script.write_text(
        f"#!{sys.executable}\n"
        "import json, pathlib, sys\n"
        f"log = pathlib.Path({str(log_file)!r})\n"
        "with log.open('a', encoding='utf-8') as f:\n"
        "    f.write(json.dumps(sys.argv[1:]) + '\\n')\n"
        "print('https://github.com/example/mel-test/pull/99')\n",
        encoding="utf-8",
    )
    gh_script.chmod(stat.S_IRWXU)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}")
    return log_file


def _init_repo_with_local_origin(tmp_path: Path) -> tuple[Path, Path]:
    bare = tmp_path / "origin.git"
    bare.mkdir()
    _git(bare, "init", "--bare", "-b", "main")

    repo = tmp_path / "workspace"
    repo.mkdir()
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.name", "Real Dev")
    _git(repo, "config", "user.email", "dev@example.com")
    (repo / "README.md").write_text("# Demo\n", encoding="utf-8")
    _git(repo, "add", "README.md")
    _git(repo, "commit", "-m", "initial")
    _git(repo, "remote", "add", "origin", str(bare))
    _git(repo, "push", "-u", "origin", "main")
    return repo, bare


def test_validate_remote_name_rejects_option_and_shell_injection() -> None:
    assert validate_remote_name("origin") == "origin"
    assert validate_remote_name("upstream-1") == "upstream-1"
    for bad in ["", "--upload-pack=evil", "-o", "origin;rm", "a/b", "a..b"]:
        with pytest.raises(ValueError, match="Invalid git remote name"):
            validate_remote_name(bad)


def test_git_pr_flow_requires_confirmation_rejects_unsafe_branches_and_uses_fake_gh(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo, bare = _init_repo_with_local_origin(tmp_path)
    gh_log = _install_fake_gh(tmp_path, monkeypatch)

    def _draft_model(_m: list[ModelMessage], _i: AgentInfo) -> ModelResponse:
        return ModelResponse(
            parts=[
                TextPart(
                    content=json.dumps(
                        {
                            "message": "feat: add greeting helper",
                            "pr_title": "Add greeting helper",
                            "pr_body": "## Summary\n\n- Adds greet.py helper",
                        }
                    )
                )
            ]
        )

    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda _spec: FunctionModel(_draft_model),
    )

    def _builder(agent_name: str, **kwargs: Any) -> CodingAgent:
        return CodingAgent(
            model_spec=kwargs.get("model_spec", "openai:gpt-6.1-terra"),
            agent_name=agent_name,
            policy=kwargs.get("policy") or PermissionPolicy(mode="supervised"),
            approver=kwargs.get("approver"),
            sandbox=kwargs.get("sandbox"),
            workspace_root=kwargs.get("workspace_root"),
        )

    app = create_app(
        api_token=AUTH_TOKEN,
        agent_builder=_builder,
        default_workspace_root=repo,
        sessions_db_path=tmp_path / ".maverick" / "sessions.db",
    )
    client = TestClient(app, base_url="http://127.0.0.1:8420")
    sid = client.post(
        "/api/sessions",
        headers=AUTH_HEADERS,
        json={"workspace_root": str(repo)},
    ).json()["session_id"]

    # Make an uncommitted edit in the repo
    (repo / "greet.py").write_text("def greet():\n    return 'hi'\n", encoding="utf-8")
    initial_head = _git(repo, "rev-parse", "HEAD")

    # 1. Draft commit is strictly read-only and uses the model draft
    draft_resp = client.post(
        f"/api/sessions/{sid}/git/draft-commit",
        headers=AUTH_HEADERS,
        json={"use_model": True},
    )
    assert draft_resp.status_code == 200
    draft = draft_resp.json()
    assert draft["source"] == "model"
    assert draft["message"] == "feat: add greeting helper"
    assert draft["pr_title"] == "Add greeting helper"
    assert "greet.py" in draft["files"]
    assert _git(repo, "rev-parse", "HEAD") == initial_head
    assert not gh_log.exists()

    # 2. Zero action without explicit confirmed=true
    assert (
        client.post(
            f"/api/sessions/{sid}/git/commit",
            headers=AUTH_HEADERS,
            json={"message": "should not commit", "confirmed": False},
        ).status_code
        == 400
    )
    assert (
        client.post(
            f"/api/sessions/{sid}/git/push",
            headers=AUTH_HEADERS,
            json={"confirmed": False},
        ).status_code
        == 400
    )
    assert (
        client.post(
            f"/api/sessions/{sid}/git/pr",
            headers=AUTH_HEADERS,
            json={"title": "Should not open", "confirmed": False},
        ).status_code
        == 400
    )
    assert _git(repo, "rev-parse", "HEAD") == initial_head
    assert not gh_log.exists()

    # 3. Reject unsafe branch names & unsafe remotes even when confirmed=true
    for bad_branch in ["feat;rm -rf /", "$(whoami)", "-flag", "a..b"]:
        assert (
            client.post(
                f"/api/sessions/{sid}/git/commit",
                headers=AUTH_HEADERS,
                json={
                    "message": "bad branch",
                    "branch": bad_branch,
                    "paths": ["greet.py"],
                    "confirmed": True,
                },
            ).status_code
            == 400
        )
        assert (
            client.post(
                f"/api/sessions/{sid}/git/push",
                headers=AUTH_HEADERS,
                json={"branch": bad_branch, "confirmed": True},
            ).status_code
            == 400
        )
        assert (
            client.post(
                f"/api/sessions/{sid}/git/pr",
                headers=AUTH_HEADERS,
                json={
                    "title": "PR",
                    "head": bad_branch,
                    "confirmed": True,
                },
            ).status_code
            == 400
        )
    assert (
        client.post(
            f"/api/sessions/{sid}/git/push",
            headers=AUTH_HEADERS,
            json={"remote": "--upload-pack=evil", "confirmed": True},
        ).status_code
        == 400
    )
    assert _git(repo, "rev-parse", "HEAD") == initial_head
    assert not gh_log.exists()

    # 4. Confirmed commit on a new feature branch (requires explicit paths)
    commit_resp = client.post(
        f"/api/sessions/{sid}/git/commit",
        headers=AUTH_HEADERS,
        json={
            "message": "feat: add greeting helper (edited by user)",
            "branch": "feat/greeting",
            "paths": ["greet.py"],
            "confirmed": True,
        },
    )
    assert commit_resp.status_code == 200
    c_body = commit_resp.json()
    assert c_body["branch"] == "feat/greeting"
    assert c_body["files_committed"] == ["greet.py"]
    assert _git(repo, "rev-parse", "HEAD") == c_body["commit_sha"]
    assert _git(repo, "log", "-1", "--pretty=%s") == (
        "feat: add greeting helper (edited by user)"
    )

    # 5. Confirmed push to local bare origin
    push_resp = client.post(
        f"/api/sessions/{sid}/git/push",
        headers=AUTH_HEADERS,
        json={"branch": "feat/greeting", "confirmed": True},
    )
    assert push_resp.status_code == 200
    assert push_resp.json()["branch"] == "feat/greeting"
    assert _git(bare, "rev-parse", "refs/heads/feat/greeting") == c_body["commit_sha"]

    # 6. Confirmed PR creation invokes fake `gh` with exact argument list (never real GitHub)
    pr_resp = client.post(
        f"/api/sessions/{sid}/git/pr",
        headers=AUTH_HEADERS,
        json={
            "title": "Add greeting helper",
            "body": "## Summary\n- Adds greet.py",
            "base": "main",
            "head": "feat/greeting",
            "draft": True,
            "confirmed": True,
        },
    )
    assert pr_resp.status_code == 200
    assert pr_resp.json()["url"] == "https://github.com/example/mel-test/pull/99"

    recorded = [
        json.loads(line)
        for line in gh_log.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert recorded == [
        [
            "pr",
            "create",
            "--title",
            "Add greeting helper",
            "--body",
            "## Summary\n- Adds greet.py",
            "--base",
            "main",
            "--head",
            "feat/greeting",
            "--draft",
        ]
    ]


def test_git_pr_excludes_secrets_preserves_author_selects_session_files_and_protects_base_branch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo, bare = _init_repo_with_local_origin(tmp_path)
    # Ensure git uses repo user.name / user.email (not env overrides)
    for var in (
        "GIT_AUTHOR_NAME",
        "GIT_AUTHOR_EMAIL",
        "GIT_COMMITTER_NAME",
        "GIT_COMMITTER_EMAIL",
    ):
        monkeypatch.delenv(var, raising=False)

    # Pre-existing unrelated dirty file and untracked secret files BEFORE session starts
    (repo / "notes_wip.txt").write_text("personal work-in-progress\n", encoding="utf-8")
    (repo / ".env.local").write_text(
        "OPENAI_API_KEY=sk-top-secret-value-999\n", encoding="utf-8"
    )
    (repo / "id_rsa").write_text(
        "-----BEGIN PRIVATE KEY-----\nSUPER_SECRET_RSA_BODY\n", encoding="utf-8"
    )

    seen_prompts: list[str] = []

    def _capturing_model(messages: list[ModelMessage], _i: AgentInfo) -> ModelResponse:
        for m in messages:
            for part in getattr(m, "parts", []):
                content = getattr(part, "content", None)
                if isinstance(content, str):
                    seen_prompts.append(content)
        return ModelResponse(
            parts=[
                TextPart(
                    content=json.dumps(
                        {
                            "message": "feat: add feature module",
                            "pr_title": "Add feature module",
                            "pr_body": "## Summary\n- Adds feature.py",
                        }
                    )
                )
            ]
        )

    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda _spec: FunctionModel(_capturing_model),
    )

    def _builder(agent_name: str, **kwargs: Any) -> CodingAgent:
        return CodingAgent(
            model_spec=kwargs.get("model_spec", "openai:gpt-6.1-terra"),
            agent_name=agent_name,
            policy=kwargs.get("policy") or PermissionPolicy(mode="supervised"),
            approver=kwargs.get("approver"),
            sandbox=kwargs.get("sandbox"),
            workspace_root=kwargs.get("workspace_root"),
        )

    app = create_app(
        api_token=AUTH_TOKEN,
        agent_builder=_builder,
        default_workspace_root=repo,
        sessions_db_path=tmp_path / ".maverick" / "sessions.db",
    )
    client = TestClient(app, base_url="http://127.0.0.1:8420")
    sid = client.post(
        "/api/sessions",
        headers=AUTH_HEADERS,
        json={"workspace_root": str(repo)},
    ).json()["session_id"]

    # Agent writes feature.py AFTER session turn-0 checkpoint
    (repo / "feature.py").write_text("def run():\n    return 42\n", encoding="utf-8")

    # 1. Draft excludes secrets from files AND from model prompt, selects only session file,
    #    and suggests a non-main branch when currently on main.
    draft_resp = client.post(
        f"/api/sessions/{sid}/git/draft-commit",
        headers=AUTH_HEADERS,
        json={"use_model": True},
    )
    assert draft_resp.status_code == 200
    draft = draft_resp.json()
    assert draft["current_branch"] == "main"
    assert draft["branch"] != "main"
    assert draft["branch"].startswith("mel/")
    assert set(draft["excluded_secrets"]) == {".env.local", "id_rsa"}
    assert ".env.local" not in draft["files"]
    assert "id_rsa" not in draft["files"]

    entries_by_path = {e["path"]: e for e in draft["file_entries"]}
    assert set(entries_by_path) == {"feature.py", "notes_wip.txt"}
    assert entries_by_path["feature.py"]["selected"] is True
    assert entries_by_path["notes_wip.txt"]["selected"] is False

    prompt_blob = "\n".join(seen_prompts)
    assert "feature.py" in prompt_blob
    assert "sk-top-secret-value-999" not in prompt_blob
    assert "SUPER_SECRET_RSA_BODY" not in prompt_blob
    assert ".env.local" not in prompt_blob
    assert "id_rsa" not in prompt_blob

    # 2. Pushing directly to main is refused with 409 Conflict
    push_main = client.post(
        f"/api/sessions/{sid}/git/push",
        headers=AUTH_HEADERS,
        json={"branch": "main", "confirmed": True},
    )
    assert push_main.status_code == 409

    # 3. Committing with empty paths (no git add -A), directory paths, or secret paths is refused
    for bad_paths in [
        [],
        ["."],
        [".env.local"],
        ["id_rsa"],
        ["feature.py", ".env.local"],
    ]:
        resp = client.post(
            f"/api/sessions/{sid}/git/commit",
            headers=AUTH_HEADERS,
            json={
                "message": "should fail",
                "branch": draft["branch"],
                "paths": bad_paths,
                "confirmed": True,
            },
        )
        assert resp.status_code == 400
    assert _git(repo, "rev-parse", "--abbrev-ref", "HEAD") == "main"

    # 4. Committing only the session-selected file commits feature.py with the real git author
    commit_resp = client.post(
        f"/api/sessions/{sid}/git/commit",
        headers=AUTH_HEADERS,
        json={
            "message": draft["message"],
            "branch": draft["branch"],
            "paths": ["feature.py"],
            "confirmed": True,
        },
    )
    assert commit_resp.status_code == 200
    c_body = commit_resp.json()
    assert c_body["branch"] == draft["branch"]
    assert c_body["files_committed"] == ["feature.py"]

    # Author comes from repo git config, NOT Mel Harness <mel@local>
    assert _git(repo, "log", "-1", "--pretty=%an <%ae>") == "Real Dev <dev@example.com>"
    committed_tree = set(
        _git(repo, "ls-tree", "-r", "--name-only", "HEAD").splitlines()
    )
    assert "feature.py" in committed_tree
    assert "notes_wip.txt" not in committed_tree
    assert ".env.local" not in committed_tree
    assert "id_rsa" not in committed_tree

    # 5. Explicitly ticking an unrelated file commits it when requested
    commit_notes = client.post(
        f"/api/sessions/{sid}/git/commit",
        headers=AUTH_HEADERS,
        json={
            "message": "chore: include notes",
            "branch": draft["branch"],
            "paths": ["notes_wip.txt"],
            "confirmed": True,
        },
    )
    assert commit_notes.status_code == 200
    assert commit_notes.json()["files_committed"] == ["notes_wip.txt"]

    # 6. Pushing the suggested feature branch succeeds; remote main stays untouched
    push_feat = client.post(
        f"/api/sessions/{sid}/git/push",
        headers=AUTH_HEADERS,
        json={"branch": draft["branch"], "confirmed": True},
    )
    assert push_feat.status_code == 200
    assert (
        _git(bare, "rev-parse", f"refs/heads/{draft['branch']}")
        == commit_notes.json()["commit_sha"]
    )

    # 7. Explicit allow_base_push=True can still override the 409 guard when requested
    push_override = client.post(
        f"/api/sessions/{sid}/git/push",
        headers=AUTH_HEADERS,
        json={"branch": "main", "confirmed": True, "allow_base_push": True},
    )
    assert push_override.status_code == 200
