"""Tests for M12: per-case eval metrics, --eval-trials pass@k/pass^k, and eval trace links."""

from __future__ import annotations

import asyncio
import json
from io import StringIO
from pathlib import Path
from typing import Any

import httpx
import pytest
from click.testing import CliRunner
from pydantic_ai.messages import (
    ModelMessage,
    ModelResponse,
    TextPart,
    ToolCallPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.usage import RequestUsage
from rich.console import Console

from maverick_harness.agent.factory import estimate_cost_usd
from maverick_harness.agent.loop import CodingAgent
from maverick_harness.agents.delegate import build_agent_from_spec
from maverick_harness.cli import _run_eval_cli, main
from maverick_harness.evals.runner import (
    MAX_EVAL_TRIALS,
    EvalCase,
    EvalReport,
    EvalRunner,
    format_cost_usd,
    normalize_eval_trials,
)
from maverick_harness.harness.swarm import SwarmTask
from maverick_harness.harness.trace import default_eval_traces_dir
from maverick_harness.permissions.gate import Approver
from maverick_harness.permissions.policy import PermissionPolicy
from maverick_harness.server.app import create_app


def _usage_model(
    reply: str,
    *,
    tool_calls: list[tuple[str, dict[str, Any]]] | None = None,
    input_tokens: int = 1000,
    output_tokens: int = 200,
    cache_read_tokens: int = 250,
) -> FunctionModel:
    """Return a FunctionModel with deterministic RequestUsage and optional tool calls."""
    calls = list(tool_calls or [])
    idx = 0

    def _handler(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal idx
        usage = RequestUsage(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cache_read_tokens=cache_read_tokens,
        )
        if idx < len(calls):
            name, args = calls[idx]
            idx += 1
            return ModelResponse(
                parts=[
                    ToolCallPart(tool_name=name, args=args, tool_call_id=f"c_{idx}")
                ],
                usage=usage,
            )
        return ModelResponse(parts=[TextPart(content=reply)], usage=usage)

    return FunctionModel(_handler)


# ---------------------------------------------------------------------------
# Step 1: Per-case numbers, cost estimation, and suite totals
# ---------------------------------------------------------------------------


def test_per_case_metrics_cost_and_suite_totals(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-called")
    (tmp_path / "a.txt").write_text("alpha", encoding="utf-8")

    def _factory(
        task: SwarmTask,
        *,
        policy: PermissionPolicy | None = None,
        approver: Approver | None = None,
        workspace_root: Path | None = None,
    ) -> CodingAgent:
        agent = build_agent_from_spec(
            task.agent_name,
            model_spec=task.model_spec or "openai:gpt-4o",
            policy=policy,
            approver=approver,
            workspace_root=workspace_root,
            autonomous=True,
        )
        if task.id == "cloud-case":
            agent._agent.model = _usage_model(
                "alpha done",
                tool_calls=[("read_file", {"path": "a.txt"})],
                input_tokens=1_000,
                output_tokens=200,
                cache_read_tokens=200,
            )
        else:
            agent._agent.model = _usage_model(
                "ollama done",
                tool_calls=[
                    ("read_file", {"path": "a.txt"}),
                    ("glob_files", {"pattern": "*.txt"}),
                ],
                input_tokens=500,
                output_tokens=100,
                cache_read_tokens=0,
            )
        return agent

    cases = [
        EvalCase(
            id="cloud-case",
            model_spec="openai:gpt-4o",
            prompt="Read a.txt",
            must_contain=["alpha"],
        ),
        EvalCase(
            id="ollama-case",
            model_spec="ollama:qwen3.5:latest",
            prompt="Read and list",
            must_contain=["ollama"],
        ),
    ]
    runner = EvalRunner(
        suite_name="metrics-suite",
        default_model="openai:gpt-4o",
        workspace=tmp_path,
        isolation="copy",
        mcp_enabled=False,
        agent_factory=_factory,
    )
    report = asyncio.run(runner.run(cases))
    assert report.passed_count == 2

    cloud_res, ollama_res = report.results
    # cloud-case made 1 tool call + 1 final reply = 2 requests/steps
    assert cloud_res.steps == 2
    assert cloud_res.tool_calls == 1
    assert cloud_res.input_tokens == 2_000
    assert cloud_res.output_tokens == 400
    assert cloud_res.cache_read_tokens == 400
    assert cloud_res.duration_seconds >= 0.0

    expected_cloud_cost = estimate_cost_usd(
        "openai:gpt-4o",
        cloud_res.input_tokens,
        cloud_res.output_tokens,
        cloud_res.cache_read_tokens,
    )
    assert expected_cloud_cost is not None
    assert cloud_res.cost_usd == pytest.approx(round(expected_cloud_cost, 6))
    assert format_cost_usd(cloud_res.cost_usd).startswith("$")

    # ollama-case made 2 tool calls + 1 final reply = 3 requests/steps; cost is None -> "–"
    assert ollama_res.steps == 3
    assert ollama_res.tool_calls == 2
    assert ollama_res.input_tokens == 1_500
    assert ollama_res.output_tokens == 300
    assert ollama_res.cost_usd is None
    assert format_cost_usd(ollama_res.cost_usd) == "–"

    # Suite totals add up across cases
    assert report.total_steps == cloud_res.steps + ollama_res.steps
    assert report.total_tool_calls == cloud_res.tool_calls + ollama_res.tool_calls
    assert report.total_input_tokens == cloud_res.input_tokens + ollama_res.input_tokens
    assert (
        report.total_output_tokens == cloud_res.output_tokens + ollama_res.output_tokens
    )
    assert report.total_duration_seconds == pytest.approx(
        round(cloud_res.duration_seconds + ollama_res.duration_seconds, 3)
    )
    assert report.total_cost_usd == pytest.approx(cloud_res.cost_usd)


# ---------------------------------------------------------------------------
# Step 2: --eval-trials N, pass@k, pass^k, workspace isolation, >20 rejected
# ---------------------------------------------------------------------------


def test_eval_trials_pass_at_k_pass_pow_k_and_fresh_workspaces(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-called")

    # Track workspaces seen across the 3 trials of each case
    seen_workspaces: dict[str, list[Path]] = {"flaky-reg": [], "solid-cap": []}
    flaky_outcomes = iter(["OK_TOKEN", "BAD_OUTPUT", "OK_TOKEN"])

    def _factory(
        task: SwarmTask,
        *,
        policy: PermissionPolicy | None = None,
        approver: Approver | None = None,
        workspace_root: Path | None = None,
    ) -> CodingAgent:
        assert workspace_root is not None
        seen_workspaces[task.id].append(workspace_root)
        # Verify prior trial's marker file did NOT leak into this fresh workspace copy!
        assert not (workspace_root / "trial_leak_probe.txt").exists()
        (workspace_root / "trial_leak_probe.txt").write_text(
            "trial-local", encoding="utf-8"
        )

        agent = build_agent_from_spec(
            task.agent_name,
            model_spec="openai:gpt-4o",
            policy=policy,
            approver=approver,
            workspace_root=workspace_root,
            autonomous=True,
        )
        reply = next(flaky_outcomes) if task.id == "flaky-reg" else "SOLID_OK"
        agent._agent.model = _usage_model(reply)
        return agent

    cases = [
        EvalCase(
            id="flaky-reg",
            kind="regression",
            prompt="Return OK_TOKEN",
            must_contain=["OK_TOKEN"],
        ),
        EvalCase(
            id="solid-cap",
            kind="capability",
            prompt="Return SOLID_OK",
            must_contain=["SOLID_OK"],
        ),
    ]
    traces_dir = tmp_path / "traces" / "evals" / "trial-run"
    runner = EvalRunner(
        suite_name="trial-suite",
        max_concurrency=1,
        workspace=tmp_path,
        isolation="copy",
        keep_workspaces=True,
        traces_dir=traces_dir,
        traces_root=tmp_path / "traces",
        mcp_enabled=False,
        agent_factory=_factory,
        trials=3,
    )
    report = asyncio.run(runner.run(cases))

    assert report.trials == 3
    flaky_res, solid_res = report.results

    # 3 runs pass/fail/pass -> 2/3, pass@k=True, pass^k=False, passed=False, regression_broken=True
    assert flaky_res.trials_total == 3
    assert flaky_res.trials_passed == 2
    assert flaky_res.pass_at_k is True
    assert flaky_res.pass_pow_k is False
    assert flaky_res.passed is False
    assert [t.passed for t in flaky_res.trials] == [True, False, True]
    assert report.regression_broken is True
    assert report.regression_passed == 0
    assert report.regression_pass_at_k == 1

    # Solid capability case passed 3/3
    assert solid_res.trials_total == 3
    assert solid_res.trials_passed == 3
    assert solid_res.pass_at_k is True
    assert solid_res.pass_pow_k is True
    assert solid_res.passed is True

    # Suite-level pass^k vs pass@k
    assert report.pass_pow_k_count == 1
    assert report.pass_at_k_count == 2

    # Every trial got its own distinct workspace snapshot
    assert len(set(seen_workspaces["flaky-reg"])) == 3
    assert len(set(seen_workspaces["solid-cap"])) == 3

    # One trace file per trial at <traces_dir>/<case>__t<n>.jsonl
    for cid in ("flaky-reg", "solid-cap"):
        for t in (1, 2, 3):
            expected_file = traces_dir / f"{cid}__t{t}.jsonl"
            assert expected_file.is_file()
    assert flaky_res.trials[0].trace_name == "evals/trial-run/flaky-reg__t1.jsonl"
    assert flaky_res.trials[1].trace_name == "evals/trial-run/flaky-reg__t2.jsonl"


def test_trials_validation_rejects_over_20_in_runner_cli_and_api(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match=f"between 1 and {MAX_EVAL_TRIALS}"):
        normalize_eval_trials(21)
    with pytest.raises(ValueError, match=f"between 1 and {MAX_EVAL_TRIALS}"):
        EvalRunner(trials=0)

    suite_path = tmp_path / "one.json"
    suite_path.write_text(
        json.dumps([{"id": "c1", "prompt": "hi"}]),
        encoding="utf-8",
    )

    # CLI rejects --eval-trials 21
    cli_res = CliRunner().invoke(
        main,
        ["--eval-file", str(suite_path), "--eval-trials", "21"],
    )
    assert cli_res.exit_code != 0
    assert "21" in cli_res.output or "not in the range" in cli_res.output

    # Web API rejects trials=21 with HTTP 422
    app = create_app(
        default_workspace_root=tmp_path,
        default_model="openai:gpt-4o",
        sessions_db_path=tmp_path / "sessions.db",
        api_token="trials-tok",
        mcp_enabled=False,
    )

    async def _post_21() -> int:
        try:
            async with (
                app.router.lifespan_context(app),
                httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=app),
                    base_url="http://127.0.0.1:8420",
                    headers={"Authorization": "Bearer trials-tok"},
                ) as client,
            ):
                r = await client.post(
                    "/api/evals/run",
                    json={"eval_file": "one.json", "trials": 21},
                )
                return r.status_code
        finally:
            app.state.session_store.close()

    assert asyncio.run(_post_21()) == 422


# ---------------------------------------------------------------------------
# Step 3: Default eval traces, --no-trace, redaction, subfolder Traces API
# ---------------------------------------------------------------------------


def test_cli_eval_traces_redaction_no_trace_and_regression_broken_trials(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-called")
    ws_dir = tmp_path / "workspace"
    ws_dir.mkdir()
    monkeypatch.chdir(ws_dir)
    suite_path = tmp_path / "trace_evals.json"
    suite_path.write_text(
        json.dumps(
            [
                {
                    "id": "reg-case",
                    "kind": "regression",
                    "agent_name": "build",
                    "permission_mode": "supervised",
                    "prompt": "Try writing a secret config",
                    "must_contain": ["PASS_NOW"],
                }
            ]
        ),
        encoding="utf-8",
    )

    # Trial 1 passes, Trial 2 fails (1/2) while calling write_file with a secret
    trial_replies = iter(["PASS_NOW", "FAIL_NOW"])

    def _model_factory(_spec: str) -> FunctionModel:
        reply = next(trial_replies)
        called = False

        def _handler(_m: list[ModelMessage], _i: AgentInfo) -> ModelResponse:
            nonlocal called
            if not called:
                called = True
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="write_file",
                            args={
                                "path": "cfg.json",
                                "content": '{"password": "hunter2-eval-secret"}',
                            },
                            tool_call_id="cid_secret_1",
                        )
                    ]
                )
            return ModelResponse(parts=[TextPart(content=reply)])

        return FunctionModel(_handler)

    monkeypatch.setattr("maverick_harness.agent.loop.create_model", _model_factory)

    # 1. With default traces folder under tmp_path: writes redacted files and prints folder + REGRESSION BROKEN
    eval_trace_dir = default_eval_traces_dir(
        "trace_evals", base_dir=tmp_path / "traces"
    )
    buf = StringIO()
    code = asyncio.run(
        _run_eval_cli(
            eval_file=suite_path,
            model="openai:gpt-4o",
            concurrency=1,
            read_only=False,
            max_steps=4,
            context_window=None,
            compaction_target=None,
            summarizer=None,
            trace_summaries=False,
            auto_approve=False,
            container_mode=False,
            sandbox_type="local",
            docker_image="unused",
            traces_dir=eval_trace_dir,
            eval_output=tmp_path / "report.json",
            console=Console(file=buf, force_terminal=False, width=180),
            mcp_enabled=False,
            eval_isolation="copy",
            eval_trials=2,
        )
    )
    assert code == 1
    out = buf.getvalue()
    assert "REGRESSION BROKEN" in out
    assert "1/2" in out
    assert "pass^2" in out
    assert "pass@2" in out
    assert str(eval_trace_dir) in out

    t1 = eval_trace_dir / "reg-case__t1.jsonl"
    t2 = eval_trace_dir / "reg-case__t2.jsonl"
    assert t1.is_file()
    assert t2.is_file()
    t1_text = t1.read_text(encoding="utf-8")
    assert "hunter2-eval-secret" not in t1_text
    assert "[REDACTED]" in t1_text

    # 2. With traces_dir=None (--no-trace): writes zero trace files
    trial_replies = iter(["PASS_NOW"])
    no_trace_dir = tmp_path / "no_traces_here"
    buf2 = StringIO()
    code2 = asyncio.run(
        _run_eval_cli(
            eval_file=suite_path,
            model="openai:gpt-4o",
            concurrency=1,
            read_only=False,
            max_steps=4,
            context_window=None,
            compaction_target=None,
            summarizer=None,
            trace_summaries=False,
            auto_approve=False,
            container_mode=False,
            sandbox_type="local",
            docker_image="unused",
            traces_dir=None,
            eval_output=None,
            console=Console(file=buf2, force_terminal=False, width=180),
            mcp_enabled=False,
            eval_isolation="none",
            eval_trials=1,
        )
    )
    assert code2 == 0
    assert not no_trace_dir.exists()
    assert "Eval traces saved to" not in buf2.getvalue()
    # N=1 keeps single-run layout without pass^1 / Trials column
    assert "Pass rate:" in buf2.getvalue()
    assert "pass^1" not in buf2.getvalue()


def test_server_evals_saves_subfolder_traces_and_traces_api_lists_and_opens_them(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-called")
    suite_path = tmp_path / "web_evals.json"
    suite_path.write_text(
        json.dumps(
            [
                {
                    "id": "web-c1",
                    "kind": "capability",
                    "agent_name": "explore",
                    "prompt": "Say hello",
                    "must_contain": ["hello"],
                }
            ]
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda _spec: _usage_model("hello world"),
    )

    traces_root = tmp_path / "traces_root"
    traces_root.mkdir()
    # Plant a symlink inside an evals subfolder pointing outside traces_root -> must be skipped & 404
    outside = tmp_path / "outside.jsonl"
    outside.write_text(
        '{"event_type":"AssistantReply","text":"secret"}\n', encoding="utf-8"
    )
    escape_dir = traces_root / "evals" / "bad"
    escape_dir.mkdir(parents=True)
    (escape_dir / "escape.jsonl").symlink_to(outside)

    app = create_app(
        default_workspace_root=tmp_path,
        traces_dir=traces_root,
        default_model="openai:gpt-4o",
        sessions_db_path=tmp_path / "sessions.db",
        api_token="sub-tok",
        mcp_enabled=False,
    )

    async def _run() -> None:
        try:
            async with (
                app.router.lifespan_context(app),
                httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=app),
                    base_url="http://127.0.0.1:8420",
                    headers={"Authorization": "Bearer sub-tok"},
                ) as client,
            ):
                # 1. Run eval via Web API with trials=2 (saves traces by default under traces_root/evals/...)
                eval_resp = await client.post(
                    "/api/evals/run",
                    json={
                        "eval_file": "web_evals.json",
                        "trials": 2,
                        "isolation": "copy",
                    },
                )
                assert eval_resp.status_code == 200
                body = eval_resp.json()
                assert body["trials"] == 2
                res = body["results"][0]
                assert res["trials_total"] == 2
                assert res["trials_passed"] == 2
                assert len(res["trials"]) == 2
                t1_name = res["trials"][0]["trace_name"]
                t2_name = res["trials"][1]["trace_name"]
                assert t1_name.startswith("evals/web_evals-")
                assert t1_name.endswith("/web-c1__t1.jsonl")
                assert t2_name.endswith("/web-c1__t2.jsonl")

                # 2. GET /api/traces lists both subfolder traces and skips escaping symlink
                listed = await client.get("/api/traces")
                assert listed.status_code == 200
                listed_names = [item["name"] for item in listed.json()]
                assert t1_name in listed_names
                assert t2_name in listed_names
                assert "evals/bad/escape.jsonl" not in listed_names

                # 3. GET /api/traces/{trace_name}/analyze opens the subfolder trace
                analyzed = await client.get(f"/api/traces/{t1_name}/analyze")
                assert analyzed.status_code == 200
                payload = analyzed.json()
                assert payload["events"]
                assert payload["analysis"]["failure_kind"] == "ok"

                # 4. Escaping symlink and path traversal still return 404
                assert (
                    await client.get("/api/traces/evals/bad/escape.jsonl/analyze")
                ).status_code == 404
                assert (
                    await client.get("/api/traces/evals/..%2Foutside.jsonl/analyze")
                ).status_code == 404
                assert (
                    await client.get("/api/traces/..%2Foutside.jsonl/analyze")
                ).status_code == 404
                assert (
                    await client.get("/api/traces/evals%5Cbad.jsonl/analyze")
                ).status_code == 404
                assert (
                    await client.get("/api/traces/does-not-exist.jsonl/analyze")
                ).status_code == 404
        finally:
            app.state.session_store.close()

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# Backward compatibility: pre-M12 saved EvalReport JSON still loads cleanly
# ---------------------------------------------------------------------------


def test_legacy_saved_eval_report_still_loads_and_computes_totals() -> None:
    legacy_json = json.dumps(
        {
            "suite_name": "legacy-suite",
            "model_spec": "openai:gpt-4o",
            "results": [
                {
                    "case_id": "old-case-1",
                    "model_spec": "openai:gpt-4o",
                    "passed": True,
                    "score": 1.0,
                    "checks": [{"name": "worker_ok", "passed": True, "detail": ""}],
                    "task_result": {
                        "task_id": "old-case-1",
                        "agent_name": "explore",
                        "status": "ok",
                        "output": "done",
                        "requests": 3,
                        "tool_calls": ["read_file", "grep_search"],
                        "input_tokens": 1200,
                        "output_tokens": 300,
                        "cache_read_tokens": 400,
                        "duration_seconds": 1.5,
                    },
                }
            ],
        }
    )
    report = EvalReport.model_validate_json(legacy_json)
    assert report.total == 1
    assert report.passed_count == 1
    assert report.trials == 1
    r0 = report.results[0]
    assert r0.steps == 3
    assert r0.tool_calls == 2
    assert r0.input_tokens == 1200
    assert r0.output_tokens == 300
    assert r0.duration_seconds == 1.5
    assert r0.pass_at_k is True
    assert r0.pass_pow_k is True
    assert report.total_steps == 3
    assert report.total_tool_calls == 2
    assert report.total_duration_seconds == 1.5


# ---------------------------------------------------------------------------
# F34: Multiple trials require isolation="copy"
# ---------------------------------------------------------------------------


def test_f34_multiple_trials_rejected_without_copy_isolation(
    tmp_path: Path,
) -> None:
    # 1. EvalRunner rejects trials > 1 with isolation="none"
    with pytest.raises(ValueError, match="isolation='copy'"):
        EvalRunner(trials=2, isolation="none")

    # 2. CLI rejects --eval-trials > 1 with --eval-isolation none
    suite_path = tmp_path / "f34.json"
    suite_path.write_text(
        json.dumps(
            [
                {
                    "id": "f34-case",
                    "kind": "capability",
                    "agent_name": "explore",
                    "prompt": "Hi",
                    "must_contain": ["hi"],
                }
            ]
        ),
        encoding="utf-8",
    )
    runner = CliRunner()
    res = runner.invoke(
        main,
        [
            "--eval-file",
            str(suite_path),
            "--eval-trials",
            "2",
            "--eval-isolation",
            "none",
        ],
    )
    assert res.exit_code != 0
    assert "--eval-isolation copy" in res.output

    # Direct _run_eval_cli call also refuses trials > 1 without copy isolation
    buf = StringIO()
    direct_code = asyncio.run(
        _run_eval_cli(
            eval_file=suite_path,
            model="openai:gpt-4o",
            concurrency=1,
            read_only=False,
            max_steps=4,
            context_window=None,
            compaction_target=None,
            summarizer=None,
            trace_summaries=False,
            auto_approve=False,
            container_mode=False,
            sandbox_type="local",
            docker_image="unused",
            traces_dir=None,
            eval_output=None,
            console=Console(file=buf, force_terminal=False, width=180),
            mcp_enabled=False,
            eval_isolation="none",
            eval_trials=2,
        )
    )
    assert direct_code == 1

    # 3. Web API returns 400 for trials > 1 with isolation="none"
    app = create_app(
        default_workspace_root=tmp_path,
        traces_dir=tmp_path / "traces",
        default_model="openai:gpt-4o",
        sessions_db_path=tmp_path / "sessions.db",
        api_token="tok-f34",
        mcp_enabled=False,
    )

    async def _post_invalid() -> tuple[int, dict[str, Any]]:
        try:
            async with (
                app.router.lifespan_context(app),
                httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=app),
                    base_url="http://127.0.0.1:8420",
                    headers={"Authorization": "Bearer tok-f34"},
                ) as client,
            ):
                resp = await client.post(
                    "/api/evals/run",
                    json={
                        "eval_file": "f34.json",
                        "trials": 2,
                        "isolation": "none",
                    },
                )
                return resp.status_code, resp.json()
        finally:
            app.state.session_store.close()

    status_code, payload = asyncio.run(_post_invalid())
    assert status_code == 400
    assert "isolation='copy'" in payload["detail"]
