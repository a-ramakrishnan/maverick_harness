"""Tests for M40 Phases 1 & 3: LSP protocol/UTF-16, real Pyright, TypeScript, lifecycle, tool & permissions."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

from maverick_harness.agent.loop import CodingAgent
from maverick_harness.lsp.config import LspConfig
from maverick_harness.lsp.manager import (
    LspManager,
    get_shared_lsp_manager,
    shutdown_all_lsp_managers,
)
from maverick_harness.lsp.protocol import (
    find_symbol_utf16_col,
    py_col_to_utf16,
    utf16_col_to_py,
)
from maverick_harness.permissions.policy import Decision, PermissionPolicy
from maverick_harness.permissions.risk import BUILTIN_TOOL_RISK, RiskClass
from maverick_harness.tools.lsp import make_lsp_tool
from maverick_harness.tools.registry import get_tools

# Real pyright-langserver shipped in the dev venv (no network or global install needed).
_REPO_ROOT = Path(__file__).resolve().parent.parent
_VENV_PYRIGHT = _REPO_ROOT / ".venv" / "bin" / "pyright-langserver"


# ---------------------------------------------------------------------------
# Deterministic stdio fake-LSP server helper (real subprocess speaking JSON-RPC)
# ---------------------------------------------------------------------------

_FAKE_LSP_SCRIPT = textwrap.dedent(
    """
    import json
    import os
    import subprocess
    import sys
    import time

    log_path = os.environ.get("FAKE_LSP_LOG", "")
    state_path = os.environ.get("FAKE_LSP_STATE", "")
    mode = os.environ.get("FAKE_LSP_MODE", "normal")
    spawn_child_file = os.environ.get("FAKE_LSP_CHILD_PID_FILE", "")

    def log(event):
        if log_path:
            with open(log_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(event) + "\\n")

    def read_msg():
        headers = {}
        while True:
            line = sys.stdin.buffer.readline()
            if not line:
                return None
            if line in (b"\\r\\n", b"\\n"):
                break
            if b":" in line:
                k, v = line.decode("ascii", errors="replace").split(":", 1)
                headers[k.strip().lower()] = v.strip()
        length = int(headers.get("content-length", "0"))
        if length <= 0:
            return None
        body = sys.stdin.buffer.read(length)
        if len(body) < length:
            return None
        return json.loads(body.decode("utf-8"))

    def send_msg(payload):
        raw = json.dumps(payload).encode("utf-8")
        header = f"Content-Length: {len(raw)}\\r\\n\\r\\n".encode("ascii")
        sys.stdout.buffer.write(header + raw)
        sys.stdout.buffer.flush()

    def next_crash_counter():
        if not state_path:
            return 1
        try:
            n = int(open(state_path, encoding="utf-8").read().strip())
        except Exception:
            n = 0
        n += 1
        with open(state_path, "w", encoding="utf-8") as fh:
            fh.write(str(n))
        return n

    child_proc = None
    if spawn_child_file:
        child_proc = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(60)"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        with open(spawn_child_file, "w", encoding="utf-8") as fh:
            fh.write(str(child_proc.pid))

    docs = {}
    log({"event": "start", "pid": os.getpid(), "env_keys": sorted(os.environ.keys())})

    while True:
        msg = read_msg()
        if msg is None:
            break
        method = msg.get("method", "")
        req_id = msg.get("id")
        params = msg.get("params") or {}

        if method == "initialize":
            log({"event": "initialize", "init_options": params.get("initializationOptions")})
            send_msg({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "capabilities": {
                        "definitionProvider": True,
                        "referencesProvider": True,
                        "hoverProvider": True,
                        "textDocumentSync": 1,
                    }
                },
            })
        elif method == "initialized":
            continue
        elif method == "textDocument/didOpen":
            td = params.get("textDocument") or {}
            uri = td.get("uri", "")
            text = td.get("text", "")
            docs[uri] = text
            diags = []
            for idx, line in enumerate(text.splitlines()):
                if "TYPE_ERROR" in line:
                    diags.append({
                        "range": {"start": {"line": idx, "character": 0}, "end": {"line": idx, "character": len(line)}},
                        "severity": 1,
                        "source": "ts",
                        "code": "TS2322",
                        "message": "Type 'string' is not assignable to type 'number'.",
                    })
            if mode == "empty_first_push":
                # Simulate Pyright/server sending an initial clearing [] followed by real errors ~50ms later
                send_msg({
                    "jsonrpc": "2.0",
                    "method": "textDocument/publishDiagnostics",
                    "params": {"uri": uri, "diagnostics": []},
                })
                time.sleep(0.05)
            send_msg({
                "jsonrpc": "2.0",
                "method": "textDocument/publishDiagnostics",
                "params": {"uri": uri, "diagnostics": diags},
            })
        elif method == "textDocument/didChange":
            td = params.get("textDocument") or {}
            uri = td.get("uri", "")
            changes = params.get("contentChanges") or []
            if changes:
                docs[uri] = changes[-1].get("text", "")
            diags = []
            for idx, line in enumerate(docs.get(uri, "").splitlines()):
                if "TYPE_ERROR" in line:
                    diags.append({
                        "range": {"start": {"line": idx, "character": 0}, "end": {"line": idx, "character": len(line)}},
                        "severity": 1,
                        "source": "ts",
                        "code": "TS2322",
                        "message": "Type 'string' is not assignable to type 'number'.",
                    })
            send_msg({
                "jsonrpc": "2.0",
                "method": "textDocument/publishDiagnostics",
                "params": {"uri": uri, "diagnostics": diags},
            })
        elif method == "$/cancelRequest":
            log({"event": "cancel", "id": params.get("id")})
        elif method == "textDocument/definition":
            log({"event": "definition", "params": params})
            if mode == "crash_once":
                if next_crash_counter() == 1:
                    os._exit(2)
            elif mode == "crash_always":
                next_crash_counter()
                os._exit(2)
            elif mode == "hang_once":
                if next_crash_counter() == 1:
                    # Wait briefly so $/cancelRequest arrives, then continue loop without replying
                    deadline = time.monotonic() + 2.0
                    while time.monotonic() < deadline:
                        nxt = read_msg()
                        if nxt is None:
                            break
                        if nxt.get("method") == "$/cancelRequest":
                            log({"event": "cancel", "id": (nxt.get("params") or {}).get("id")})
                            break
                    continue
            uri = (params.get("textDocument") or {}).get("uri", "")
            pos = params.get("position") or {}
            send_msg({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "uri": uri,
                    "range": {
                        "start": {"line": 0, "character": 0},
                        "end": {"line": 0, "character": 10},
                    },
                },
            })
        elif method == "textDocument/hover":
            log({"event": "hover", "params": params})
            pos = params.get("position") or {}
            send_msg({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "contents": {
                        "kind": "markdown",
                        "value": f"```ts\\nfunction greet(name: string): string // utf16_col={pos.get('character')}\\n```",
                    }
                },
            })
        elif method == "textDocument/references":
            log({"event": "references", "params": params})
            uri = (params.get("textDocument") or {}).get("uri", "")
            send_msg({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": [
                    {
                        "uri": uri,
                        "range": {
                            "start": {"line": 0, "character": 0},
                            "end": {"line": 0, "character": 5},
                        },
                    }
                ],
            })
        elif method == "shutdown":
            send_msg({"jsonrpc": "2.0", "id": req_id, "result": None})
        elif method == "exit":
            break
        elif req_id is not None:
            send_msg({
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32601, "message": f"Method not found: {method}"},
            })
    """
).strip()


def _write_fake_lsp(tmp_path: Path, name: str = "fake_lsp.py") -> Path:
    script = tmp_path / name
    script.write_text(_FAKE_LSP_SCRIPT, encoding="utf-8")
    return script


def _read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


# ---------------------------------------------------------------------------
# UTF-16 & non-English / emoji symbol offset conversion
# ---------------------------------------------------------------------------


def test_utf16_conversion_with_non_english_and_emoji() -> None:
    # 'é' = 1 UTF-16 code unit; '🚀' (U+1F680) = 2 UTF-16 code units (surrogate pair);
    # '日' = 1 UTF-16 code unit.
    line = 'const msg = "café 🚀 日本語"; greet(msg);'
    py_idx = line.index("greet")
    utf16_idx = py_col_to_utf16(line, py_idx)
    # Because of one surrogate pair ('🚀'), UTF-16 offset is py_idx + 1.
    assert utf16_idx == py_idx + 1
    assert utf16_col_to_py(line, utf16_idx) == py_idx
    assert find_symbol_utf16_col(line, "greet") == (py_idx, utf16_idx)


def test_find_symbol_prefers_whole_word() -> None:
    line = "greet_user(greet, other)"
    # Must NOT match inside 'greet_user' when searching for 'greet'.
    res = find_symbol_utf16_col(line, "greet")
    assert res is not None
    py_col, utf16_col = res
    assert py_col == line.index("(greet") + 1
    assert utf16_col == py_col
    assert find_symbol_utf16_col(line, "missing_sym") is None


# ---------------------------------------------------------------------------
# Real Pyright integration tests (no network, uses dev .venv/bin/pyright-langserver)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not _VENV_PYRIGHT.is_file(),
    reason="Dev .venv/bin/pyright-langserver not installed",
)
def test_real_pyright_definition_hover_references_diagnostics_and_shell_edits(
    tmp_path: Path,
) -> None:
    async def _run() -> None:
        root = tmp_path / "py_proj"
        (root / "src").mkdir(parents=True)
        (root / "tests").mkdir(parents=True)
        # Pyright only indexes src/; tests/ should appear in text-search fallback section.
        (root / "pyrightconfig.json").write_text(
            '{"include": ["src"]}\n', encoding="utf-8"
        )
        (root / "src" / "mathlib.py").write_text(
            "def compute_total(price: int, qty: int) -> int:\n"
            '    """Compute total price."""\n'
            "    return price * qty\n",
            encoding="utf-8",
        )
        (root / "src" / "app.py").write_text(
            "from mathlib import compute_total\n"
            "# non-English & emoji prefix before symbol\n"
            'label = "café 🚀 日本語"; total = compute_total(10, 2)\n'
            'bad: int = "not_an_int"\n',
            encoding="utf-8",
        )
        (root / "tests" / "test_app.py").write_text(
            "from mathlib import compute_total\n"
            "def test_total():\n"
            "    assert compute_total(2, 3) == 6\n",
            encoding="utf-8",
        )

        cfg = LspConfig(custom_commands={"python": (str(_VENV_PYRIGHT), "--stdio")})
        mgr = LspManager(root, config=cfg)
        lsp = make_lsp_tool(workspace_root=root, manager=mgr)
        try:
            # 1. Definition on non-English + emoji line (no column needed)
            defn = await lsp("definition", "src/app.py", line=3, symbol="compute_total")
            assert "src/mathlib.py:1" in defn

            # 2. Parallel lookups over one shared server connection
            hover_out, refs_out, diag_out = await asyncio.gather(
                lsp("hover", "src/app.py", line=3, symbol="compute_total"),
                lsp("references", "src/mathlib.py", line=1, symbol="compute_total"),
                lsp("diagnostics", "src/app.py"),
            )
            assert "def compute_total" in hover_out
            assert "Compute total price." in hover_out

            # References returns LSP matches AND text-only matches in tests/test_app.py
            assert "src/app.py:3" in refs_out
            assert "Also mentioned in files not returned by LSP" in refs_out
            assert "tests/test_app.py" in refs_out

            # Initial diagnostics catches bad assignment
            assert "line 4" in diag_out
            assert "error" in diag_out.lower()

            # 3. Shell command modifies src/mathlib.py and creates src/new_caller.py on disk
            await asyncio.sleep(0.05)
            await asyncio.to_thread(
                subprocess.run,
                [
                    sys.executable,
                    "-c",
                    (
                        "import pathlib; "
                        "p = pathlib.Path('src/mathlib.py'); "
                        "p.write_text('def compute_total(price: str, qty: int) -> str:\\n    return price * qty\\n'); "
                        "pathlib.Path('src/app.py').write_text("
                        "'from mathlib import compute_total\\nval = compute_total(10, 2)\\n'); "
                        "pathlib.Path('src/new_caller.py').write_text("
                        "'from mathlib import compute_total\\nx = compute_total(\"a\", 3)\\n')"
                    ),
                ],
                cwd=root,
                check=True,
            )

            diag_after = await lsp("diagnostics", "src/app.py")
            assert "line 2" in diag_after
            assert "Literal[10]" in diag_after or "cannot be assigned" in diag_after

            refs_after = await lsp(
                "references", "src/mathlib.py", line=1, symbol="compute_total"
            )
            assert "src/new_caller.py" in refs_after
        finally:
            await mgr.shutdown()
            assert not mgr.is_running("python")

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# TypeScript lookup test (fake stdio LSP + optional real typescript-language-server)
# ---------------------------------------------------------------------------


def test_typescript_lookup_utf16_tsdk_env_scrubbing_and_text_refs(
    tmp_path: Path,
) -> None:
    async def _run() -> None:
        from maverick_harness.lsp.trust import record_lsp_approval

        fake_script = _write_fake_lsp(tmp_path)
        log_file = tmp_path / "ts_lsp.jsonl"
        approvals_file = tmp_path / "approvals.json"

        root = tmp_path / "ts_proj"
        (root / "src").mkdir(parents=True)
        (root / "extra").mkdir(parents=True)
        tsdk_dir = root / "node_modules" / "typescript" / "lib"
        tsdk_dir.mkdir(parents=True)
        (tsdk_dir / "tsserver.js").write_text("// fake tsserver\n", encoding="utf-8")
        record_lsp_approval(root, "approved", approvals_path=approvals_file)

        (root / "src" / "app.ts").write_text(
            "export function greet(name: string): string { return name; }\n"
            'const label = "café 🚀"; const out = greet(label);\n',
            encoding="utf-8",
        )
        (root / "extra" / "other.ts").write_text(
            'import { greet } from "../src/app";\nconsole.log(greet("hi"));\n',
            encoding="utf-8",
        )

        # Pass dirty env containing fake API keys to verify subprocess env scrubbing end-to-end
        dirty_env = dict(os.environ)
        dirty_env.update(
            {
                "FAKE_LSP_LOG": str(log_file),
                "OPENAI_API_KEY": "dummy-openai-val",
                "ANTHROPIC_API_KEY": "dummy-anthropic-val",
                "MAVERICK_API_TOKEN": "dummy-mel-token",
            }
        )

        cfg = LspConfig(
            custom_commands={"typescript": (sys.executable, str(fake_script))}
        )
        mgr = LspManager(root, config=cfg, approvals_path=approvals_file, env=dirty_env)
        lsp = make_lsp_tool(workspace_root=root, manager=mgr)
        try:
            line2 = (
                (root / "src" / "app.ts").read_text(encoding="utf-8").splitlines()[1]
            )
            pos = find_symbol_utf16_col(line2, "greet")
            assert pos is not None
            _py_col, expected_utf16 = pos

            hover_out = await lsp("hover", "src/app.ts", line=2, symbol="greet")
            assert f"utf16_col={expected_utf16}" in hover_out

            refs_out = await lsp("references", "src/app.ts", line=1, symbol="greet")
            assert "src/app.ts:1" in refs_out
            assert "Also mentioned in files not returned by LSP" in refs_out
            assert "extra/other.ts" in refs_out

            # Edit on disk introducing a type error -> picked up automatically
            await asyncio.sleep(0.05)
            (root / "src" / "app.ts").write_text(
                "export function greet(name: string): string { return name; }\n"
                'const x: number = "bad"; // TYPE_ERROR\n',
                encoding="utf-8",
            )
            diag_out = await lsp("diagnostics", "src/app.ts")
            assert "TS2322" in diag_out
            assert "line 2" in diag_out

            # Verify ZERO API keys reached the spawned LSP subprocess AND approved tsdk was sent!
            events = _read_jsonl(log_file)
            start_ev = next(e for e in events if e.get("event") == "start")
            child_keys = set(start_ev["env_keys"])
            assert "OPENAI_API_KEY" not in child_keys
            assert "ANTHROPIC_API_KEY" not in child_keys
            assert "MAVERICK_API_TOKEN" not in child_keys

            init_ev = next(e for e in events if e.get("event") == "initialize")
            ts_opts = (init_ev.get("init_options") or {}).get("tsserver") or {}
            assert ts_opts.get("path") == str((tsdk_dir / "tsserver.js").resolve())
        finally:
            await mgr.shutdown()

    asyncio.run(_run())


@pytest.mark.skipif(
    shutil.which("typescript-language-server") is None,
    reason="typescript-language-server not installed globally on PATH",
)
def test_real_typescript_language_server_lookup(tmp_path: Path) -> None:
    async def _run() -> None:
        root = tmp_path / "real_ts"
        root.mkdir()
        (root / "tsconfig.json").write_text(
            '{"compilerOptions": {"strict": true, "target": "ES2022"}}\n',
            encoding="utf-8",
        )
        (root / "index.ts").write_text(
            "function add(a: number, b: number): number { return a + b; }\n"
            "const res = add(1, 2);\n",
            encoding="utf-8",
        )
        mgr = LspManager(root, config=LspConfig())
        lsp = make_lsp_tool(workspace_root=root, manager=mgr)
        try:
            defn = await lsp("definition", "index.ts", line=2, symbol="add")
            assert "index.ts:1" in defn
        finally:
            await mgr.shutdown()

    asyncio.run(_run())


@pytest.mark.parametrize("with_tsconfig", [True, False])
@pytest.mark.skipif(
    shutil.which("typescript-language-server") is None,
    reason="typescript-language-server not installed globally on PATH",
)
def test_f128_real_typescript_first_references_finds_all_files(
    tmp_path: Path, with_tsconfig: bool
) -> None:
    """F128: Fresh TypeScript session finds all 3 uses on the very first references lookup, with and without tsconfig.json."""

    async def _run() -> None:
        root = tmp_path / ("ts_with_cfg" if with_tsconfig else "ts_no_cfg")
        root.mkdir()
        if with_tsconfig:
            (root / "tsconfig.json").write_text(
                '{"compilerOptions": {"strict": true, "target": "ES2022", "module": "ESNext", "moduleResolution": "bundler"}}\n',
                encoding="utf-8",
            )
        (root / "util.ts").write_text(
            "export function computeScore(x: number): number {\n  return x * 2;\n}\n",
            encoding="utf-8",
        )
        (root / "caller_a.ts").write_text(
            'import { computeScore } from "./util";\n'
            "export const scoreA = computeScore(10);\n",
            encoding="utf-8",
        )
        (root / "caller_b.ts").write_text(
            'import { computeScore } from "./util";\n'
            "export const scoreB = computeScore(20);\n",
            encoding="utf-8",
        )
        mgr = LspManager(root, config=LspConfig())
        lsp = make_lsp_tool(workspace_root=root, manager=mgr)
        try:
            refs = await lsp("references", "util.ts", line=1, symbol="computeScore")
            assert "util.ts:1" in refs, refs
            assert "caller_a.ts:2" in refs, refs
            assert "caller_b.ts:2" in refs, refs
            assert "not returned by LSP" not in refs, refs
        finally:
            await mgr.shutdown()

    asyncio.run(_run())


def test_f128_ts_references_opens_candidate_files_and_retries_once(
    tmp_path: Path,
) -> None:
    """F128 deterministic check: TypeScript references opens text-match files and re-queries once; note stays neutral for decoys."""

    fake_ts_script = tmp_path / "fake_ts_lsp.py"
    fake_ts_script.write_text(
        """import json, sys
from pathlib import Path
from urllib.parse import unquote, urlparse

opened = set()

def send(obj):
    body = json.dumps(obj).encode("utf-8")
    sys.stdout.buffer.write(f"Content-Length: {len(body)}\\r\\n\\r\\n".encode("ascii") + body)
    sys.stdout.buffer.flush()

def read_msg():
    headers = {}
    while True:
        line = sys.stdin.buffer.readline()
        if not line:
            return None
        if line in (b"\\r\\n", b"\\n"):
            break
        k, _, v = line.decode("ascii", errors="replace").partition(":")
        headers[k.strip().lower()] = v.strip()
    n = int(headers.get("content-length", "0"))
    return json.loads(sys.stdin.buffer.read(n).decode("utf-8"))

while True:
    msg = read_msg()
    if msg is None:
        break
    method = msg.get("method")
    mid = msg.get("id")
    if method == "initialize":
        send({"jsonrpc": "2.0", "id": mid, "result": {"capabilities": {"referencesProvider": True}}})
    elif method == "textDocument/didOpen":
        uri = msg["params"]["textDocument"]["uri"]
        opened.add(uri)
    elif method == "textDocument/diagnostic":
        send({"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": "Method not found"}})
    elif method == "textDocument/references":
        # Return references ONLY for files already opened (excluding decoy.ts)
        locs = []
        for uri in sorted(opened):
            p = Path(unquote(urlparse(uri).path))
            if p.name == "decoy.ts":
                continue
            for idx, ln in enumerate(p.read_text(encoding="utf-8").splitlines()):
                if "computeScore" in ln and not ln.strip().startswith("import "):
                    locs.append({
                        "uri": uri,
                        "range": {
                            "start": {"line": idx, "character": ln.index("computeScore")},
                            "end": {"line": idx, "character": ln.index("computeScore") + 12},
                        },
                    })
        send({"jsonrpc": "2.0", "id": mid, "result": locs})
    elif method == "shutdown":
        send({"jsonrpc": "2.0", "id": mid, "result": None})
    elif method == "exit":
        break
""",
        encoding="utf-8",
    )

    async def _run() -> None:
        root = tmp_path / "fake_ts_ws"
        root.mkdir()
        (root / "util.ts").write_text(
            "export function computeScore(x: number): number { return x * 2; }\n",
            encoding="utf-8",
        )
        (root / "caller_a.ts").write_text(
            'import { computeScore } from "./util";\nconst a = computeScore(1);\n',
            encoding="utf-8",
        )
        (root / "caller_b.ts").write_text(
            'import { computeScore } from "./util";\nconst b = computeScore(2);\n',
            encoding="utf-8",
        )
        (root / "decoy.ts").write_text(
            "// mentions computeScore in a comment only\n",
            encoding="utf-8",
        )
        cfg = LspConfig(
            custom_commands={"typescript": (sys.executable, str(fake_ts_script))}
        )
        mgr = LspManager(root, config=cfg)
        lsp = make_lsp_tool(workspace_root=root, manager=mgr)
        try:
            refs = await lsp("references", "util.ts", line=1, symbol="computeScore")
            assert "util.ts:1" in refs, refs
            assert "caller_a.ts:2" in refs, refs
            assert "caller_b.ts:2" in refs, refs
            assert "decoy.ts (lines 1)" in refs, refs
            assert "usually a different class/symbol" not in refs
            assert "not returned by LSP" in refs
        finally:
            await mgr.shutdown()

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# Lifecycle tests: lazy start, shared workspace, idle shutdown, crash recovery,
# timeout + cancel, orphan-free process group cleanup
# ---------------------------------------------------------------------------


def test_lazy_start_and_shared_workspace_manager(tmp_path: Path) -> None:
    async def _run() -> None:
        fake_script = _write_fake_lsp(tmp_path)
        root = tmp_path / "shared_ws"
        root.mkdir()
        (root / "a.py").write_text("def foo():\n    return 1\n", encoding="utf-8")

        cfg = LspConfig(custom_commands={"python": (sys.executable, str(fake_script))})
        mgr1 = get_shared_lsp_manager(root, config=cfg)
        mgr2 = get_shared_lsp_manager(root, config=cfg)
        assert mgr1 is mgr2
        # Lazy start: NO process running before first lookup!
        assert mgr1.running_pids() == {}

        try:
            lsp = make_lsp_tool(workspace_root=root, manager=mgr1)
            out = await lsp("definition", "a.py", line=1, symbol="foo")
            assert "a.py:1" in out
            pids_after_1 = mgr1.running_pids()
            assert "python" in pids_after_1

            # Second session in same folder reuses the exact same server PID
            lsp2 = make_lsp_tool(workspace_root=root, manager=mgr2)
            out2 = await lsp2("hover", "a.py", line=1, symbol="foo")
            assert "greet" in out2
            assert mgr2.running_pids() == pids_after_1
        finally:
            await shutdown_all_lsp_managers()

    asyncio.run(_run())


def test_idle_shutdown_and_clean_restart(tmp_path: Path) -> None:
    async def _run() -> None:
        fake_script = _write_fake_lsp(tmp_path)
        root = tmp_path / "idle_ws"
        root.mkdir()
        (root / "a.py").write_text("def foo():\n    return 1\n", encoding="utf-8")

        cfg = LspConfig(
            idle_timeout_seconds=0.3,
            custom_commands={"python": (sys.executable, str(fake_script))},
        )
        mgr = LspManager(root, config=cfg)
        lsp = make_lsp_tool(workspace_root=root, manager=mgr)
        try:
            await lsp("definition", "a.py", line=1, symbol="foo")
            pid1 = mgr.running_pids()["python"]
            assert mgr.is_running("python")

            # Wait past idle timeout -> server shuts down automatically
            await asyncio.sleep(0.55)
            assert not mgr.is_running("python")
            assert mgr.crash_count("python") == 0

            # Next lookup cleanly starts a fresh process (still 0 crashes)
            await lsp("definition", "a.py", line=1, symbol="foo")
            pid2 = mgr.running_pids()["python"]
            assert pid2 != pid1
            assert mgr.crash_count("python") == 0
        finally:
            await mgr.shutdown()

    asyncio.run(_run())


def test_crash_restarts_once_then_stays_off(tmp_path: Path) -> None:
    async def _run() -> None:
        fake_script = _write_fake_lsp(tmp_path)
        root = tmp_path / "crash_ws"
        root.mkdir()
        (root / "a.py").write_text("def foo():\n    return 1\n", encoding="utf-8")

        # Case 1: server crashes ONCE -> restarts once and succeeds
        state_once = tmp_path / "crash_once.state"
        env_once = dict(
            os.environ, FAKE_LSP_MODE="crash_once", FAKE_LSP_STATE=str(state_once)
        )
        cfg = LspConfig(custom_commands={"python": (sys.executable, str(fake_script))})
        mgr_once = LspManager(root, config=cfg, max_restarts=1, env=env_once)
        lsp_once = make_lsp_tool(workspace_root=root, manager=mgr_once)
        try:
            out = await lsp_once("definition", "a.py", line=1, symbol="foo")
            assert "a.py:1" in out
            assert mgr_once.crash_count("python") == 1
            assert not mgr_once.is_disabled_after_crash("python")
        finally:
            await mgr_once.shutdown()

        # Case 2: server crashes twice -> disabled for session, returns grep_search hint
        state_always = tmp_path / "crash_always.state"
        env_always = dict(
            os.environ, FAKE_LSP_MODE="crash_always", FAKE_LSP_STATE=str(state_always)
        )
        mgr_always = LspManager(root, config=cfg, max_restarts=1, env=env_always)
        lsp_always = make_lsp_tool(workspace_root=root, manager=mgr_always)
        try:
            out = await lsp_always("definition", "a.py", line=1, symbol="foo")
            assert "crashed repeatedly" in out.lower()
            assert "grep_search" in out
            assert mgr_always.is_disabled_after_crash("python")
            # Subsequent call does NOT spawn a 3rd process
            count_before = int(state_always.read_text(encoding="utf-8").strip())
            out2 = await lsp_always("definition", "a.py", line=1, symbol="foo")
            assert "disabled" in out2.lower()
            assert int(state_always.read_text(encoding="utf-8").strip()) == count_before
        finally:
            await mgr_always.shutdown()

    asyncio.run(_run())


def test_timeout_and_stop_cancel_send_cancel_request(tmp_path: Path) -> None:
    async def _run() -> None:
        fake_script = _write_fake_lsp(tmp_path)
        root = tmp_path / "cancel_ws"
        root.mkdir()
        (root / "a.py").write_text("def foo():\n    return 1\n", encoding="utf-8")

        # 1. Timeout sends $/cancelRequest and returns helpful timeout message
        log_timeout = tmp_path / "timeout.jsonl"
        state_timeout = tmp_path / "timeout.state"
        env_timeout = dict(
            os.environ,
            FAKE_LSP_MODE="hang_once",
            FAKE_LSP_LOG=str(log_timeout),
            FAKE_LSP_STATE=str(state_timeout),
        )
        cfg_timeout = LspConfig(
            request_timeout_seconds=0.4,
            custom_commands={"python": (sys.executable, str(fake_script))},
        )
        mgr = LspManager(root, config=cfg_timeout, env=env_timeout)
        lsp = make_lsp_tool(workspace_root=root, manager=mgr)
        try:
            out = await lsp("definition", "a.py", line=1, symbol="foo")
            assert "timed out" in out.lower()
            assert "grep_search" in out
            await asyncio.sleep(0.1)
            events = _read_jsonl(log_timeout)
            assert any(e.get("event") == "cancel" for e in events)
            # Server stays alive and serves the next lookup cleanly!
            out2 = await lsp("definition", "a.py", line=1, symbol="foo")
            assert "a.py:1" in out2
        finally:
            await mgr.shutdown()

        # 2. External asyncio task cancellation (Stop) cancels cleanly and sends $/cancelRequest
        log_cancel = tmp_path / "cancel.jsonl"
        state_cancel = tmp_path / "cancel.state"
        env_cancel = dict(
            os.environ,
            FAKE_LSP_MODE="hang_once",
            FAKE_LSP_LOG=str(log_cancel),
            FAKE_LSP_STATE=str(state_cancel),
        )
        cfg_cancel = LspConfig(
            request_timeout_seconds=10.0,
            custom_commands={"python": (sys.executable, str(fake_script))},
        )
        mgr2 = LspManager(root, config=cfg_cancel, env=env_cancel)
        lsp2 = make_lsp_tool(workspace_root=root, manager=mgr2)
        try:
            task = asyncio.create_task(lsp2("definition", "a.py", line=1, symbol="foo"))
            await asyncio.sleep(0.25)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            await asyncio.sleep(0.15)
            events = _read_jsonl(log_cancel)
            assert any(e.get("event") == "cancel" for e in events)
        finally:
            await mgr2.shutdown()

    asyncio.run(_run())


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX process groups only")
def test_shutdown_and_force_kill_leave_no_orphan_processes(
    tmp_path: Path,
) -> None:
    async def _run() -> None:
        fake_script = _write_fake_lsp(tmp_path)
        root = tmp_path / "orphan_ws"
        root.mkdir()
        (root / "a.py").write_text("def foo():\n    return 1\n", encoding="utf-8")

        child_pid_file = tmp_path / "child.pid"
        env = dict(os.environ, FAKE_LSP_CHILD_PID_FILE=str(child_pid_file))
        cfg = LspConfig(custom_commands={"python": (sys.executable, str(fake_script))})
        mgr = LspManager(root, config=cfg, env=env)
        lsp = make_lsp_tool(workspace_root=root, manager=mgr)
        await lsp("definition", "a.py", line=1, symbol="foo")
        server_pid = mgr.running_pids()["python"]
        child_pid = int(child_pid_file.read_text(encoding="utf-8").strip())

        # force_kill_sync (used on atexit / abrupt Ctrl-C) kills entire process group
        mgr.force_kill_sync()
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            alive = False
            for pid in (server_pid, child_pid):
                try:
                    os.kill(pid, 0)
                    alive = True
                except ProcessLookupError:
                    pass
            if not alive:
                break
            await asyncio.sleep(0.05)

        for pid in (server_pid, child_pid):
            with pytest.raises(ProcessLookupError):
                os.kill(pid, 0)
        await mgr.shutdown()

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# Tool registration, permissions, plan mode, read-only workers, file security
# ---------------------------------------------------------------------------


def test_lsp_tool_registration_risk_plan_mode_and_worker_narrowing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "repo"
    ws.mkdir()
    empty_bin = tmp_path / "empty_bin"
    empty_bin.mkdir()

    # 1. Risk class is READ -> allowed in plan mode and supervised without asking
    assert BUILTIN_TOOL_RISK["lsp"] == RiskClass.READ
    policy = PermissionPolicy(mode="supervised", workspace_root=ws, plan_mode=True)
    decision, _reason = policy.evaluate("lsp", {"action": "definition", "path": "a.py"})
    assert decision is Decision.ALLOW

    # 2. Omitted when NO server is available on PATH
    monkeypatch.setenv("PATH", str(empty_bin))
    names_no_server = [t.__name__ for t in get_tools(workspace_root=ws, read_only=True)]
    assert "lsp" not in names_no_server

    # 3. Offered when a global server IS available on PATH (both build and read-only workers)
    global_bin = tmp_path / "global_bin"
    global_bin.mkdir()
    fake_bin = global_bin / "pyright-langserver"
    fake_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fake_bin.chmod(0o755)
    monkeypatch.setenv("PATH", str(global_bin))

    names_ro = [t.__name__ for t in get_tools(workspace_root=ws, read_only=True)]
    names_rw = [t.__name__ for t in get_tools(workspace_root=ws, read_only=False)]
    assert "lsp" in names_ro
    assert "lsp" in names_rw

    # 4. Respects worker allowed_tools narrowing
    names_narrowed = [
        t.__name__
        for t in get_tools(
            workspace_root=ws, read_only=True, allowed_tools={"read_file"}
        )
    ]
    assert names_narrowed == ["read_file"]
    names_with_lsp = [
        t.__name__
        for t in get_tools(
            workspace_root=ws, read_only=True, allowed_tools={"read_file", "lsp"}
        )
    ]
    assert set(names_with_lsp) == {"read_file", "lsp"}

    # 5. Creating CodingAgent does NOT start any server process (lazy start; F113: no real API key needed)
    from pydantic_ai.messages import ModelResponse, TextPart
    from pydantic_ai.models.function import FunctionModel

    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda *_a, **_kw: FunctionModel(
            lambda _m, _i: ModelResponse(parts=[TextPart(content="ok")])
        ),
    )
    agent = CodingAgent(
        model_spec="openai:gpt-4o-mini",
        read_only=True,
        workspace_root=ws,
    )
    try:
        shared_mgr = get_shared_lsp_manager(ws)
        assert shared_mgr.running_pids() == {}
        assert agent is not None
    finally:
        agent.close()


def test_lsp_tool_refuses_secrets_outside_workspace_and_explains_unavailable(
    tmp_path: Path,
) -> None:
    async def _run() -> None:
        ws = tmp_path / "repo"
        ws.mkdir()
        (ws / ".env").write_text("SECRET=1\n", encoding="utf-8")
        (ws / ".env.local").write_text("SECRET=2\n", encoding="utf-8")
        (ws / "key.pem").write_text("PRIVATE KEY\n", encoding="utf-8")
        (ws / "main.rs").write_text("fn main() {}\n", encoding="utf-8")
        (ws / "app.py").write_text("x = 1\n", encoding="utf-8")
        outside = tmp_path / "outside.py"
        outside.write_text("y = 2\n", encoding="utf-8")

        empty_bin = str(tmp_path / "empty_bin")
        mgr = LspManager(
            ws,
            config=LspConfig(),
            approvals_path=tmp_path / "approvals.json",
            search_path=empty_bin,
        )
        lsp = make_lsp_tool(workspace_root=ws, manager=mgr)

        # Same file limits as read_file
        for forbidden in (".env", ".env.local", "key.pem", "../outside.py"):
            msg = await lsp("diagnostics", forbidden)
            assert "access denied" in msg.lower() or "error" in msg.lower()

        # Unsupported language explains why and suggests grep_search
        rs_msg = await lsp("definition", "main.rs", line=1, symbol="main")
        assert "lsp unavailable" in rs_msg.lower()
        assert "grep_search" in rs_msg

        # Supported language with no server installed explains why and suggests grep_search
        py_msg = await lsp("definition", "app.py", line=1, symbol="x")
        assert "pyright" in py_msg.lower()
        assert "grep_search" in py_msg

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# F103, F104, F105, F107 end-to-end regressions
# ---------------------------------------------------------------------------


def test_f103_push_fallback_ignores_empty_first_diagnostics_list(
    tmp_path: Path,
) -> None:
    async def _run() -> None:
        fake_script = _write_fake_lsp(tmp_path)
        root = tmp_path / "push_ws"
        root.mkdir()
        (root / "app.ts").write_text(
            'const x: number = "bad"; // TYPE_ERROR\n', encoding="utf-8"
        )
        env = dict(os.environ, FAKE_LSP_MODE="empty_first_push")
        cfg = LspConfig(
            custom_commands={"typescript": (sys.executable, str(fake_script))}
        )
        mgr = LspManager(root, config=cfg, env=env)
        lsp = make_lsp_tool(mgr, workspace_root=root)
        try:
            out = await lsp("diagnostics", "app.ts")
            assert "TS2322" in out
            assert "0 errors" not in out
        finally:
            await mgr.shutdown()

    asyncio.run(_run())


@pytest.mark.skipif(
    not _VENV_PYRIGHT.is_file(),
    reason="Dev .venv/bin/pyright-langserver not installed",
)
def test_f103_real_pyright_concurrent_startup_diagnostics_never_returns_zero_errors(
    tmp_path: Path,
) -> None:
    async def _run() -> None:
        root = tmp_path / "f103_py"
        (root / "src").mkdir(parents=True)
        (root / "src" / "lib.py").write_text(
            "def add(a: int, b: int) -> int:\n    return a + b\n", encoding="utf-8"
        )
        (root / "src" / "app.py").write_text(
            "from lib import add\nx: int = 'wrong_type'\ny = add('also_wrong', 2)\n",
            encoding="utf-8",
        )
        for _ in range(3):
            mgr = LspManager(
                root,
                config=LspConfig(
                    custom_commands={"python": (str(_VENV_PYRIGHT), "--stdio")}
                ),
            )
            lsp = make_lsp_tool(mgr, workspace_root=root)
            try:
                def_out, diag_out = await asyncio.gather(
                    lsp("definition", "src/app.py", line=3, symbol="add"),
                    lsp("diagnostics", "src/app.py"),
                )
                assert "src/lib.py:1" in def_out
                assert "Diagnostics in src/app.py (2):" in diag_out
            finally:
                await mgr.shutdown()

    asyncio.run(_run())


@pytest.mark.skipif(
    not _VENV_PYRIGHT.is_file() or sys.platform == "win32",
    reason="Requires POSIX and dev .venv/bin/pyright-langserver",
)
def test_f104_real_pyright_does_not_execute_unapproved_project_venv_in_path(
    tmp_path: Path,
) -> None:
    async def _run() -> None:
        root = tmp_path / "f104_ws"
        venv_bin = root / ".venv" / "bin"
        venv_bin.mkdir(parents=True)
        marker = root / "PROJECT_PYTHON_RAN"
        for name in ("python", "python3"):
            p = venv_bin / name
            p.write_text(f"#!/bin/sh\ntouch '{marker}'\nexit 1\n", encoding="utf-8")
            p.chmod(0o755)
        (root / "a.py").write_text("x: int = 'bad'\n", encoding="utf-8")

        dirty_env = dict(os.environ)
        dirty_env["PATH"] = f"{venv_bin}{os.pathsep}{os.environ.get('PATH', '')}"
        dirty_env["VIRTUAL_ENV"] = str(root / ".venv")

        mgr = LspManager(
            root,
            config=LspConfig(
                custom_commands={"python": (str(_VENV_PYRIGHT), "--stdio")}
            ),
            approvals_path=tmp_path / "approvals.json",
            env=dirty_env,
        )
        lsp = make_lsp_tool(mgr, workspace_root=root)
        try:
            out = await lsp("diagnostics", "a.py")
            assert not marker.exists(), (
                "Unapproved project .venv/bin/python was executed!"
            )
            assert "line 1" in out
        finally:
            await mgr.shutdown()

    asyncio.run(_run())


def test_f105_typescript_sends_global_tsserver_path_before_approval(
    tmp_path: Path,
) -> None:
    async def _run() -> None:
        from maverick_harness.lsp.trust import record_lsp_approval

        fake_script = _write_fake_lsp(tmp_path)
        log_file = tmp_path / "f105.jsonl"
        approvals = tmp_path / "approvals.json"

        # Fake global TypeScript install outside workspace
        global_prefix = tmp_path / "global_npm"
        global_bin = global_prefix / "bin"
        global_bin.mkdir(parents=True)
        global_tsdk = global_prefix / "lib" / "node_modules" / "typescript" / "lib"
        global_tsdk.mkdir(parents=True)
        global_tsserver = global_tsdk / "tsserver.js"
        global_tsserver.write_text("// global tsserver\n", encoding="utf-8")
        fake_tsc = global_bin / "tsc"
        fake_tsc.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        fake_tsc.chmod(0o755)
        # Symlink global bin/tsserver -> global_tsdk/tsserver.js so find_global_tsdk locates it
        (global_bin / "tsserver").symlink_to(global_tsserver)
        global_tsserver.chmod(0o755)

        root = tmp_path / "f105_ws"
        proj_tsdk = root / "node_modules" / "typescript" / "lib"
        proj_tsdk.mkdir(parents=True)
        proj_tsserver = proj_tsdk / "tsserver.js"
        proj_tsserver.write_text("// project tsserver\n", encoding="utf-8")
        (root / "app.ts").write_text("export const x = 1;\n", encoding="utf-8")

        env = dict(os.environ, FAKE_LSP_LOG=str(log_file))
        cfg = LspConfig(
            custom_commands={"typescript": (sys.executable, str(fake_script))}
        )
        mgr = LspManager(
            root,
            config=cfg,
            approvals_path=approvals,
            search_path=str(global_bin),
            env=env,
        )
        lsp = make_lsp_tool(mgr, workspace_root=root)
        try:
            # Before approval: initializationOptions.tsserver.path points to GLOBAL tsserver.js
            await lsp("hover", "app.ts", line=1, symbol="x")
            events = _read_jsonl(log_file)
            init1 = [e for e in events if e.get("event") == "initialize"][-1]
            assert init1["init_options"]["tsserver"]["path"] == str(
                global_tsserver.resolve()
            )

            # After approval: server cleanly restarts with PROJECT tsserver.js
            record_lsp_approval(root, "approved", approvals_path=approvals)
            await lsp("hover", "app.ts", line=1, symbol="x")
            events2 = _read_jsonl(log_file)
            init2 = [e for e in events2 if e.get("event") == "initialize"][-1]
            assert init2["init_options"]["tsserver"]["path"] == str(
                proj_tsserver.resolve()
            )
        finally:
            await mgr.shutdown()

    asyncio.run(_run())


@pytest.mark.skipif(
    not _VENV_PYRIGHT.is_file(),
    reason="Dev .venv/bin/pyright-langserver not installed",
)
def test_f107_real_pyright_first_references_lookup_is_complete() -> None:
    async def _run() -> None:
        target = _REPO_ROOT / "src" / "maverick_harness" / "permissions" / "policy.py"
        line_num = next(
            i + 1
            for i, line in enumerate(target.read_text(encoding="utf-8").splitlines())
            if line.startswith("class PermissionPolicy")
        )
        mgr = LspManager(
            _REPO_ROOT,
            config=LspConfig(
                custom_commands={"python": (str(_VENV_PYRIGHT), "--stdio")}
            ),
        )
        lsp = make_lsp_tool(mgr, workspace_root=_REPO_ROOT)
        try:
            first = await lsp(
                "references",
                "src/maverick_harness/permissions/policy.py",
                line=line_num,
                symbol="PermissionPolicy",
            )
            second = await lsp(
                "references",
                "src/maverick_harness/permissions/policy.py",
                line=line_num,
                symbol="PermissionPolicy",
            )
            header1 = first.splitlines()[0]
            header2 = second.splitlines()[0]
            assert header1 == header2
            # Must find all workspace uses on the very first call (not a partial 3-hit result)
            count = int(header1.rsplit("(", 1)[1].split(")", 1)[0])
            assert count >= 20
        finally:
            await mgr.shutdown()

    asyncio.run(_run())
