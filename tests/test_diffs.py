"""Tests for Track 2 Route B — B4: Changes view & structured session git diffs."""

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
    compute_session_diff,
    parse_unified_diff,
    resolve_branch_base,
)

AUTH_TOKEN = "test-b4-token"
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


def _init_repo_with_main(repo: Path) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    _git(repo, "init", "-b", "main")
    (repo / ".gitignore").write_text(".env\n", encoding="utf-8")
    (repo / "app.py").write_text("line1\nline2\nline3\n", encoding="utf-8")
    (repo / ".env").write_text("SECRET=1\n", encoding="utf-8")
    _git(repo, "add", ".gitignore", "app.py")
    _git(repo, "commit", "-m", "initial")


def test_parse_unified_diff_handles_added_modified_deleted_renamed_and_binary() -> None:
    raw = (
        "diff --git a/app.py b/app.py\n"
        "index 111..222 100644\n"
        "--- a/app.py\n"
        "+++ b/app.py\n"
        "@@ -1,3 +1,3 @@\n"
        " line1\n"
        "-line2\n"
        "+line2_updated\n"
        " line3\n"
        "diff --git a/new.txt b/new.txt\n"
        "new file mode 100644\n"
        "--- /dev/null\n"
        "+++ b/new.txt\n"
        "@@ -0,0 +1,2 @@\n"
        "+hello\n"
        "+world\n"
        "diff --git a/old.txt b/old.txt\n"
        "deleted file mode 100644\n"
        "--- a/old.txt\n"
        "+++ /dev/null\n"
        "@@ -1,1 +0,0 @@\n"
        "-bye\n"
        "diff --git a/a.py b/b.py\n"
        "similarity index 100%\n"
        "rename from a.py\n"
        "rename to b.py\n"
        "diff --git a/img.png b/img.png\n"
        "Binary files a/img.png and b/img.png differ\n"
    )
    files = parse_unified_diff(raw)
    assert [f.path for f in files] == [
        "app.py",
        "new.txt",
        "old.txt",
        "b.py",
        "img.png",
    ]
    assert [f.status for f in files] == [
        "modified",
        "added",
        "deleted",
        "renamed",
        "modified",
    ]
    assert files[0].additions == 1 and files[0].deletions == 1
    assert [
        (ln.kind, ln.old_line, ln.new_line, ln.text) for ln in files[0].hunks[0].lines
    ] == [
        ("context", 1, 1, "line1"),
        ("del", 2, None, "line2"),
        ("add", None, 2, "line2_updated"),
        ("context", 3, 3, "line3"),
    ]
    assert files[1].additions == 2 and files[2].deletions == 1
    assert files[3].old_path == "a.py" and files[3].path == "b.py"
    assert files[4].binary is True


def test_branch_base_prefers_origin_head_and_falls_back_to_main(tmp_path: Path) -> None:
    # 1. Local-only repo falls back to main
    local_only = tmp_path / "local_only"
    _init_repo_with_main(local_only)
    assert resolve_branch_base(local_only) == "main"

    # 2. Cloned repo with origin/HEAD -> origin/trunk resolves origin/trunk
    bare = tmp_path / "origin.git"
    bare.mkdir()
    _git(bare, "init", "--bare", "-b", "trunk")

    seed = tmp_path / "seed"
    seed.mkdir()
    _git(seed, "init", "-b", "trunk")
    (seed / "base.txt").write_text("base\n", encoding="utf-8")
    _git(seed, "add", "base.txt")
    _git(seed, "commit", "-m", "base")
    _git(seed, "remote", "add", "origin", str(bare))
    _git(seed, "push", "-u", "origin", "trunk")

    clone = tmp_path / "clone"
    _git(tmp_path, "clone", str(bare), str(clone))
    assert resolve_branch_base(clone) == "origin/trunk"


def test_diff_endpoint_scopes_validation_and_security(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    _init_repo_with_main(repo)

    # Create a feature branch with one committed change relative to main
    _git(repo, "checkout", "-b", "feat-diff")
    (repo / "branch_file.py").write_text("branch_line = 1\n", encoding="utf-8")
    _git(repo, "add", "branch_file.py")
    _git(repo, "commit", "-m", "branch commit")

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
        if "T1" in latest:
            if not has_tool_return:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="edit_file",
                            args={
                                "path": "app.py",
                                "old_text": "line2",
                                "new_text": "line2_t1",
                            },
                            tool_call_id="tc_1",
                        )
                    ]
                )
            return ModelResponse(parts=[TextPart(content="Edited app.py in T1.")])
        if "T2" in latest:
            if not has_tool_return:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="write_file",
                            args={"path": "turn2_new.py", "content": "x = 42\n"},
                            tool_call_id="tc_2",
                        )
                    ]
                )
            return ModelResponse(
                parts=[TextPart(content="Created turn2_new.py in T2.")]
            )
        return ModelResponse(parts=[TextPart(content="ok")])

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
        json={"permission_mode": "auto_edits", "workspace_root": str(repo)},
    ).json()["session_id"]

    # Turn 1 edits app.py, Turn 2 creates turn2_new.py
    assert (
        client.post(
            f"/api/sessions/{sid}/turns", headers=AUTH_HEADERS, json={"prompt": "T1"}
        ).status_code
        == 200
    )
    assert (
        client.post(
            f"/api/sessions/{sid}/turns", headers=AUTH_HEADERS, json={"prompt": "T2"}
        ).status_code
        == 200
    )

    # 1. scope=turn -> ONLY turn2_new.py (not app.py from Turn 1)
    r_turn = client.get(f"/api/sessions/{sid}/diff?scope=turn", headers=AUTH_HEADERS)
    assert r_turn.status_code == 200
    d_turn = r_turn.json()
    assert d_turn["is_git_repo"] is True
    assert [f["path"] for f in d_turn["files"]] == ["turn2_new.py"]
    assert d_turn["files"][0]["status"] == "added"

    # 2. scope=uncommitted -> app.py + turn2_new.py (matches git diff HEAD for tracked app.py; ignores .env)
    r_uncomm = client.get(
        f"/api/sessions/{sid}/diff?scope=uncommitted", headers=AUTH_HEADERS
    )
    assert r_uncomm.status_code == 200
    d_uncomm = r_uncomm.json()
    assert sorted(f["path"] for f in d_uncomm["files"]) == ["app.py", "turn2_new.py"]
    git_diff_app = _git(repo, "diff", "HEAD", "--", "app.py")
    assert "-line2\n+line2_t1" in git_diff_app
    assert "-line2\n+line2_t1" in d_uncomm["raw_diff"]
    assert ".env" not in d_uncomm["raw_diff"]

    # 3. scope=branch -> includes branch_file.py + app.py + turn2_new.py against base main
    r_branch = client.get(
        f"/api/sessions/{sid}/diff?scope=branch", headers=AUTH_HEADERS
    )
    assert r_branch.status_code == 200
    d_branch = r_branch.json()
    assert d_branch["base_ref"] == "main"
    assert sorted(f["path"] for f in d_branch["files"]) == [
        "app.py",
        "branch_file.py",
        "turn2_new.py",
    ]

    # 4. Bad scope -> 422
    assert (
        client.get(
            f"/api/sessions/{sid}/diff?scope=invalid", headers=AUTH_HEADERS
        ).status_code
        == 422
    )
    assert (
        client.get(
            f"/api/sessions/{sid}/diff?scope=branch;rm", headers=AUTH_HEADERS
        ).status_code
        == 422
    )

    # 5. Auth & loopback Host guards still apply
    assert client.get(f"/api/sessions/{sid}/diff?scope=uncommitted").status_code == 401
    assert (
        client.get(
            f"/api/sessions/{sid}/diff?scope=uncommitted",
            headers={**AUTH_HEADERS, "Host": "evil.example:8420"},
        ).status_code
        == 403
    )

    # 6. Non-git workspace returns is_git_repo=False gracefully
    plain = tmp_path / "plain_dir"
    plain.mkdir()
    plain_diff = compute_session_diff(plain, "sess-plain", "uncommitted")
    assert plain_diff.is_git_repo is False
    assert plain_diff.files == []


def test_large_or_generated_files_never_drop_other_files_from_inventory(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo_large"
    _init_repo_with_main(repo)

    # Alphabetically first: a 300 KB minified 1-line bundle (would blow a flat 256 KB raw cap)
    (repo / "aaa_bundle.min.js").write_text(
        "var x='" + ("a" * 300_000) + "';\n", encoding="utf-8"
    )
    # Also a 2,500-line file exceeding per-file line limit
    (repo / "bbb_huge.txt").write_text(
        "".join(f"row {i}\n" for i in range(2_500)), encoding="utf-8"
    )
    # A normal lockfile (generated)
    (repo / "package-lock.json").write_text(
        '{"lockfileVersion": 3}\n', encoding="utf-8"
    )
    # Alphabetically last: a small normal source file that MUST keep its full hunks
    (repo / "zzz_feature.py").write_text(
        "def greet():\n    return 'hi'\n", encoding="utf-8"
    )

    diff = compute_session_diff(repo, "sess-large", "uncommitted")
    by_path = {f.path: f for f in diff.files}
    assert set(by_path.keys()) == {
        "aaa_bundle.min.js",
        "bbb_huge.txt",
        "package-lock.json",
        "zzz_feature.py",
    }
    assert diff.truncated is True

    # Large minified bundle and 2,500-line file are marked too_large with no hunks, but keep +/- counts
    assert by_path["aaa_bundle.min.js"].generated is True
    assert by_path["aaa_bundle.min.js"].too_large is True
    assert by_path["aaa_bundle.min.js"].additions == 1
    assert by_path["aaa_bundle.min.js"].hunks == []

    assert by_path["bbb_huge.txt"].too_large is True
    assert by_path["bbb_huge.txt"].additions == 2_500
    assert by_path["bbb_huge.txt"].hunks == []

    # Small generated lockfile is marked generated=True
    assert by_path["package-lock.json"].generated is True

    # Normal source file after the huge files still has its complete hunks!
    assert by_path["zzz_feature.py"].too_large is False
    assert by_path["zzz_feature.py"].generated is False
    assert by_path["zzz_feature.py"].additions == 2
    assert len(by_path["zzz_feature.py"].hunks) == 1

    # Even with a tiny total hunk budget, ALL 4 files remain in the inventory
    tight = compute_session_diff(repo, "sess-large", "uncommitted", max_total_chars=10)
    assert len(tight.files) == 4
    assert tight.truncated is True
    assert all(f.too_large for f in tight.files)
