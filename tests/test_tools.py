from pathlib import Path

import pytest

from maverick_harness.tools.files import (
    edit_file,
    glob_files,
    grep_search,
    make_file_tools,
    read_file,
    write_file,
)
from maverick_harness.tools.shell import run_bash


def test_write_read_and_edit_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)

    write_msg = write_file("app.py", "def greet():\n    return 'hello'\n")
    assert "Wrote" in write_msg
    assert "Diagnostics" not in write_msg

    read_out = read_file("app.py", start_line=1, end_line=2)
    assert "1 | def greet():" in read_out
    assert "2 |     return 'hello'" in read_out

    edit_msg = edit_file("app.py", "return 'hello'", "return 'maverick'")
    assert "Successfully edited" in edit_msg
    assert "return 'maverick'" in (tmp_path / "app.py").read_text(encoding="utf-8")


def test_edit_file_mismatch_gives_line_hint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    write_file("sample.py", "alpha = 1\nbeta = 2\ngamma = 3\n")

    err = edit_file("sample.py", "beta = 2\nwrong_line = 9", "beta = 20")
    assert "old_text not found" in err
    assert "lines 2..3" in err
    assert "line 3:" in err
    assert "wrong_line = 9" in err
    assert "gamma = 3" in err


def test_secret_and_escape_protection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    # monkeypatch.delenv("MAVERICK_CONTAINER_MODE", raising=False)
    (tmp_path / ".env").write_text("OPENAI_API_KEY=secret\n", encoding="utf-8")
    (tmp_path / ".env.example").write_text("OPENAI_API_KEY=\n", encoding="utf-8")

    assert "blocked" in read_file(".env")
    assert ".env.example" in read_file(".env.example")
    assert "escapes workspace root" in read_file("../../etc/hosts")
    assert ".env\n" not in glob_files("**/*") + "\n"


def test_absolute_glob_host_vs_container_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    assert "escapes workspace root" in glob_files("/etc/hosts*")

    container_ro, _ = make_file_tools(allow_outside_workspace=True)
    container_glob = container_ro[1]
    out = container_glob(f"{tmp_path}/*.py")
    assert "No files matched" in out  # Did NOT crash with NotImplementedError


def test_regex_grep_search(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    write_file("mod.py", "class AlphaModel:\n    pass\n")

    assert "mod.py:1:" in grep_search(r"class \w+Model", "**/*.py")
    assert "invalid regex" in grep_search("[unclosed")


def test_run_bash_truncation_and_workdir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "sub").mkdir()

    out = run_bash(
        "python3 -c \"print('A' * 20000 + '\\nBOTTOM_TRACEBACK')\"",
        timeout_seconds=999999,
    )
    assert "BOTTOM_TRACEBACK" in out
    assert "omitted" in out

    sub_out = run_bash("pwd", workdir="sub")
    assert "sub" in sub_out
    assert "escapes workspace root" in run_bash("pwd", workdir="..")
