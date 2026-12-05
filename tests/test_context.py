from pathlib import Path

import pytest
from pydantic_ai.messages import (
    ModelRequest,
    ModelResponse,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)

from maverick_harness.context.compaction import (
    compact_messages,
    estimate_tokens,
    extract_pinned_instructions,
    maybe_compact,
)
from maverick_harness.context.diagnostics import check_file_diagnostics
from maverick_harness.context.memory import load_project_memory
from maverick_harness.context.skills import format_skills_catalog, load_skill
from maverick_harness.tools.files import write_file


def test_load_project_memory_discovers_and_truncates(tmp_path: Path) -> None:
    (tmp_path / "AGENTS.md").write_text("Always run pytest.", encoding="utf-8")
    mem = load_project_memory(tmp_path)
    assert "### AGENTS.md" in mem
    assert "Always run pytest." in mem

    (tmp_path / "MAVERICK.md").write_text("X" * 1000, encoding="utf-8")
    truncated = load_project_memory(tmp_path, max_chars=200)
    assert "project memory truncated" in truncated


def test_diagnostics_and_write_file_hook(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)

    bad_py = tmp_path / "bad.py"
    bad_py.write_text("def oops(:\n    pass\n", encoding="utf-8")
    assert "SyntaxError" in check_file_diagnostics(bad_py)

    bad_json = tmp_path / "bad.json"
    bad_json.write_text('{"a": 1,}', encoding="utf-8")
    assert "JSONDecodeError" in check_file_diagnostics(bad_json)

    # Verify write_file surfaces diagnostics automatically
    msg = write_file("undef.py", "print(not_defined_var)\n")
    assert "Diagnostics" in msg
    assert "not_defined_var" in msg


def test_compaction_and_pinned_rules_survive_multiple_rounds() -> None:
    msgs = [
        ModelRequest(parts=[UserPromptPart(content="Refactor core module.")]),
        ModelRequest(
            parts=[UserPromptPart(content="!PIN -> NEVER WRITE TO THE FOLDER")]
        ),
    ]
    for i in range(20):
        msgs.append(
            ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="read_file",
                        args={"path": f"f{i}.py"},
                        tool_call_id=f"c{i}",
                    )
                ]
            )
        )
        msgs.append(
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name="read_file", content="x" * 5000, tool_call_id=f"c{i}"
                    )
                ]
            )
        )

    before_tok = estimate_tokens(msgs)
    c1, did = maybe_compact(msgs, max_tokens=10_000, keep_recent=6)
    assert did is True
    assert estimate_tokens(c1) < before_tok
    assert isinstance(c1[1], ModelResponse)

    # Add a 2nd pinned rule + more steps and compact a second time
    c1.append(ModelRequest(parts=[UserPromptPart(content="!PIN -> ALWAYS RUN PYTEST")]))
    for i in range(15):
        c1.append(
            ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="read_file",
                        args={"path": f"g{i}.py"},
                        tool_call_id=f"d{i}",
                    )
                ]
            )
        )
        c1.append(
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name="read_file", content="y" * 5000, tool_call_id=f"d{i}"
                    )
                ]
            )
        )

    c2 = compact_messages(c1, keep_recent=6)
    pinned = extract_pinned_instructions(c2)
    assert pinned == ["NEVER WRITE TO THE FOLDER", "ALWAYS RUN PYTEST"]
    assert str(c2[0].parts[0].content).startswith("[PINNED MEMORY")


def test_skills_progressive_disclosure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    skill_dir = tmp_path / ".maverick" / "skills" / "demo-skill"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        "---\nname: demo-skill\ndescription: Short summary.\n---\n# Detailed Playbook\nStep 1.\n",
        encoding="utf-8",
    )

    catalog = format_skills_catalog(tmp_path)
    assert "`demo-skill`: Short summary." in catalog
    assert "Detailed Playbook" not in catalog

    assert "Detailed Playbook" in load_skill("demo-skill")
    assert "not found" in load_skill("missing-skill")
