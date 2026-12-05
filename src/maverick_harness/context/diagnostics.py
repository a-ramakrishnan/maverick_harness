import ast
import json
import shutil
import subprocess
from pathlib import Path

DIAG_TIMEOUT_SECONDS = 5
MAX_DIAG_CHARS = 1_500


def _run_checker(cmd: list[str]) -> str:
    """Run a fast static checker CLI and return combined stderr/stdout if it fails."""
    try:
        res = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=DIAG_TIMEOUT_SECONDS,
            check=False,
        )
    except (subprocess.TimeoutExpired, OSError):
        return ""
    if res.returncode == 0:
        return ""
    output = (res.stdout + "\n" + res.stderr).strip()
    return output[:MAX_DIAG_CHARS]


def check_file_diagnostics(path: Path) -> str:
    """Run fast, non-executing syntax/static checks on a written or edited file.

    Returns an empty string when clean, or a short diagnostic message on error.
    """
    suffix = path.suffix.lower()

    if suffix == ".py":
        try:
            source = path.read_text(encoding="utf-8")
            ast.parse(source, filename=str(path))
        except SyntaxError as e:
            return f"SyntaxError at line {e.lineno}: {e.msg}"
        except (OSError, UnicodeDecodeError):
            return ""

        if shutil.which("ruff"):
            # Only fatal/undefined-name rules (no formatting noise)
            return _run_checker(
                ["ruff", "check", "--no-cache", "--select", "E9,F63,F7,F82", str(path)]
            )
        return ""

    if suffix == ".json":
        try:
            json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as e:
            return f"JSONDecodeError at line {e.lineno}, col {e.colno}: {e.msg}"
        except (OSError, UnicodeDecodeError):
            return ""
        return ""

    if suffix in {".sh", ".bash"} and shutil.which("bash"):
        return _run_checker(["bash", "-n", str(path)])

    if suffix == ".c" and shutil.which("gcc"):
        return _run_checker(["gcc", "-fsyntax-only", str(path)])

    return ""
