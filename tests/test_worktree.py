"""Tests for Track 2 Route B — B5: Optional git worktree per thread."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic_ai.messages import (
    ModelMessage,
    ModelResponse,
    TextPart,
    ToolCallPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel

from maverick_harness.agent.loop import CodingAgent
from maverick_harness.context.compaction import is_date_note
from maverick_harness.permissions.policy import PermissionPolicy
from maverick_harness.server.app import create_app
from maverick_harness.vcs import (
    CHECKPOINT_REF_PREFIX,
    DirtyWorktreeError,
    create_session_worktree,
    default_worktrees_dir,
    remove_session_worktree,
    validate_branch_name,
)

AUTH_TOKEN = "test-b5-token"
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


def _init_repo(repo: Path) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    _git(repo, "init", "-b", "main")
    (repo / "shared.txt").write_text("original\n", encoding="utf-8")
    _git(repo, "add", "shared.txt")
    _git(repo, "commit", "-m", "initial")


def test_validate_branch_name_rejects_unsafe_inputs() -> None:
    assert validate_branch_name("mel/sess-1234") == "mel/sess-1234"
    assert validate_branch_name("feat/my_branch.1") == "feat/my_branch.1"
    for bad in [
        "",
        "-flag",
        "a;rm -rf /",
        "feat..main",
        "a//b",
        "foo.lock",
        "foo@{1}",
        "has space",
        "$(whoami)",
    ]:
        with pytest.raises(ValueError, match="Invalid git branch name"):
            validate_branch_name(bad)


def test_vcs_worktree_create_dirty_refusal_and_clean_removal(tmp_path: Path) -> None:
    repo = tmp_path / "main_repo"
    _init_repo(repo)

    wt = create_session_worktree(repo, "sess-wt-1")
    assert wt.worktree_path.is_dir()
    assert wt.worktree_path.is_relative_to(default_worktrees_dir().resolve())
    assert wt.branch_name == "mel/sess-wt-1"
    assert (wt.worktree_path / "shared.txt").read_text(encoding="utf-8") == "original\n"

    # Dirty worktree must be refused (never --force)
    (wt.worktree_path / "shared.txt").write_text("dirty edit\n", encoding="utf-8")
    with pytest.raises(DirtyWorktreeError) as exc_info:
        remove_session_worktree(
            wt.repo_root, wt.worktree_path, branch_name=wt.branch_name
        )
    assert any("shared.txt" in line for line in exc_info.value.dirty_entries)
    assert wt.worktree_path.exists()
    assert (repo / "shared.txt").read_text(encoding="utf-8") == "original\n"

    # Restore clean state -> removal succeeds and cleans up the merged mel/ branch
    (wt.worktree_path / "shared.txt").write_text("original\n", encoding="utf-8")
    assert remove_session_worktree(
        wt.repo_root, wt.worktree_path, branch_name=wt.branch_name
    ) == (True, "")
    assert not wt.worktree_path.exists()
    assert "mel/sess-wt-1" not in _git(repo, "branch", "--list")


def test_two_worktree_sessions_edit_same_file_independently_and_guard_delete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "shared_repo"
    _init_repo(repo)
    db_path = tmp_path / ".maverick" / "sessions.db"

    def _model_fn(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        user_texts = [
            str(p.content)
            for m in messages
            for p in m.parts
            if isinstance(p, UserPromptPart) and not is_date_note(str(p.content))
        ]
        latest = user_texts[-1] if user_texts else ""
        has_tool_return = any(
            getattr(p, "part_kind", "") == "tool-return" for p in messages[-1].parts
        )
        if not has_tool_return and "WRITE:" in latest:
            content = latest.split("WRITE:", 1)[1].strip() + "\n"
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="write_file",
                        args={"path": "shared.txt", "content": content},
                        tool_call_id="tc_wt",
                    )
                ]
            )
        return ModelResponse(parts=[TextPart(content="Done.")])

    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda _spec: FunctionModel(_model_fn),
    )

    def _builder(agent_name: str, **kwargs: Any) -> CodingAgent:
        return CodingAgent(
            model_spec=kwargs.get("model_spec", "openai:gpt-6.1-terra"),
            agent_name=agent_name,
            policy=kwargs.get("policy") or PermissionPolicy(mode="auto_edits"),
            approver=kwargs.get("approver"),
            sandbox=kwargs.get("sandbox"),
            workspace_root=kwargs.get("workspace_root"),
        )

    app1 = create_app(
        api_token=AUTH_TOKEN,
        agent_builder=_builder,
        default_workspace_root=repo,
        sessions_db_path=db_path,
    )
    client1 = TestClient(app1, base_url="http://127.0.0.1:8420")

    # Non-git workspace with use_worktree=True returns 400 cleanly
    plain = tmp_path / "plain"
    plain.mkdir()
    assert (
        client1.post(
            "/api/sessions",
            headers=AUTH_HEADERS,
            json={"workspace_root": str(plain), "use_worktree": True},
        ).status_code
        == 400
    )

    # Create two isolated worktree sessions from the same repo
    s1 = client1.post(
        "/api/sessions",
        headers=AUTH_HEADERS,
        json={
            "permission_mode": "auto_edits",
            "workspace_root": str(repo),
            "use_worktree": True,
        },
    ).json()
    s2 = client1.post(
        "/api/sessions",
        headers=AUTH_HEADERS,
        json={
            "permission_mode": "auto_edits",
            "workspace_root": str(repo),
            "use_worktree": True,
        },
    ).json()

    sid1, sid2 = s1["session_id"], s2["session_id"]
    wt1, wt2 = Path(s1["workspace_root"]), Path(s2["workspace_root"])
    assert s1["use_worktree"] is True and s2["use_worktree"] is True
    assert s1["worktree_branch"] == f"mel/{sid1}"
    assert s2["worktree_branch"] == f"mel/{sid2}"
    assert wt1 != wt2 and wt1 != repo.resolve() and wt2 != repo.resolve()

    # Both sessions edit shared.txt simultaneously in their own worktrees
    assert (
        client1.post(
            f"/api/sessions/{sid1}/turns",
            headers=AUTH_HEADERS,
            json={"prompt": "WRITE: from session 1"},
        ).status_code
        == 200
    )
    assert (
        client1.post(
            f"/api/sessions/{sid2}/turns",
            headers=AUTH_HEADERS,
            json={"prompt": "WRITE: from session 2"},
        ).status_code
        == 200
    )

    # Each worktree has its own content; main checkout is 100% untouched!
    assert (wt1 / "shared.txt").read_text(encoding="utf-8") == "from session 1\n"
    assert (wt2 / "shared.txt").read_text(encoding="utf-8") == "from session 2\n"
    assert (repo / "shared.txt").read_text(encoding="utf-8") == "original\n"

    # Deleting a dirty worktree session is refused with 409; session & files remain intact
    refused = client1.delete(f"/api/sessions/{sid1}", headers=AUTH_HEADERS)
    assert refused.status_code == 409
    assert "dirty worktree" in refused.json()["detail"].lower()
    assert (wt1 / "shared.txt").read_text(encoding="utf-8") == "from session 1\n"
    assert any(
        item["session_id"] == sid1
        for item in client1.get("/api/sessions", headers=AUTH_HEADERS).json()
    )

    # Revert sid1 to turn 0 so its worktree is clean -> delete now succeeds on a restarted app!
    assert (
        client1.post(f"/api/sessions/{sid1}/revert/0", headers=AUTH_HEADERS).status_code
        == 200
    )
    app1.state.session_store.close()
    app2 = create_app(
        api_token=AUTH_TOKEN,
        agent_builder=_builder,
        default_workspace_root=repo,
        sessions_db_path=db_path,
    )
    client2 = TestClient(app2, base_url="http://127.0.0.1:8420")
    deleted = client2.delete(f"/api/sessions/{sid1}", headers=AUTH_HEADERS)
    assert deleted.status_code == 200
    assert not wt1.exists()
    assert _git(repo, "for-each-ref", f"{CHECKPOINT_REF_PREFIX}/{sid1}/") == ""

    # Clean up sid2 too (revert then delete)
    assert (
        client2.post(f"/api/sessions/{sid2}/revert/0", headers=AUTH_HEADERS).status_code
        == 200
    )
    assert (
        client2.delete(f"/api/sessions/{sid2}", headers=AUTH_HEADERS).status_code == 200
    )
    assert not wt2.exists()
