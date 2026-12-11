import json
import os
import re
import shlex
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from harbor.agents.base import BaseAgent
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext
from harbor.models.trajectories import (
    Agent as AtifAgent,
)
from harbor.models.trajectories import (
    FinalMetrics,
    Observation,
    ObservationResult,
    Step,
    ToolCall,
    Trajectory,
)

from maverick_harness.agent.factory import SUPPORTED_PROVIDERS
from maverick_harness.evals.replay import classify_error_message

REPO_ROOT = Path(__file__).resolve().parent.parent
CONTAINER_APP_DIR = "/tmp/maverick"
CONTAINER_BIN = f"{CONTAINER_APP_DIR}/.venv/bin/maverick-harness"
_LOCALHOST_URL_RE = re.compile(r"(://)(?:localhost|127\.0\.0\.1|\[::1\])(?=[/:]|$)")


def _rewrite_localhost_for_container(url: str) -> str:
    """Rewrite loopback hostnames to host.docker.internal for local Docker Desktop containers."""
    return _LOCALHOST_URL_RE.sub(r"\1host.docker.internal", url)


def extract_trace_summary(trace_path: Path) -> dict[str, Any] | None:
    """Extract usage & refusal metadata from a Maverick JSONL trace.

    Returns None when the trace is missing or contains no usage metrics
    (so Harbor leaves token fields as None/unknown instead of misleading 0).
    """
    if not trace_path.exists():
        return None

    in_tok = out_tok = cache_tok = reqs = 0
    saw_usage = False
    error_kind: str | None = None

    for line in trace_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue

        et = ev.get("event_type")
        if et in {"ToolCallFinished", "AssistantReply", "RunError"}:
            ev_in = int(ev.get("input_tokens", 0) or 0)
            ev_out = int(ev.get("output_tokens", 0) or 0)
            ev_cache = int(ev.get("cache_read_tokens", 0) or 0)
            ev_reqs = int(ev.get("requests", 0) or 0)
            if ev_in or ev_out or ev_reqs:
                saw_usage = True
                in_tok = max(in_tok, ev_in)
                out_tok = max(out_tok, ev_out)
                cache_tok = max(cache_tok, ev_cache)
                reqs = max(reqs, ev_reqs)

        if et == "RunError":
            error_kind = classify_error_message(str(ev.get("message", "")))

    if not saw_usage and error_kind is None:
        return None

    return {
        "n_input_tokens": in_tok if saw_usage else None,
        "n_output_tokens": out_tok if saw_usage else None,
        "n_cache_tokens": cache_tok if saw_usage else None,
        "requests": reqs if saw_usage else None,
        "error_kind": error_kind,
    }


def _safe_args_dict(raw_args: Any) -> dict[str, Any]:
    if isinstance(raw_args, dict):
        return raw_args
    if isinstance(raw_args, str) and raw_args.strip():
        try:
            parsed = json.loads(raw_args)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
        return {"raw_args": raw_args}
    return {}


def build_atif_trajectory(
    trace_path: Path,
    *,
    session_id: str,
    agent_name: str,
    agent_version: str,
    model_name: str,
) -> Trajectory | None:
    """Convert a Maverick JSONL trace into a validated Harbor ATIF Trajectory."""
    if not trace_path.exists():
        return None

    events: list[dict[str, Any]] = []
    for line in trace_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            continue

    if not events:
        return None

    steps: list[Step] = []
    pending_calls: list[tuple[int, str, str]] = []  # (step_index, call_id, tool_name)
    call_counter = 0

    for ev in events:
        et = ev.get("event_type")
        ts = ev.get("ts")

        if et == "TurnStarted":
            steps.append(
                Step(
                    step_id=len(steps) + 1,
                    timestamp=ts,
                    source="user",
                    message=str(ev.get("prompt", "")),
                )
            )
        elif et == "ToolCallStarted":
            call_counter += 1
            call_id = f"call_{call_counter}"
            tool_name = str(ev.get("tool_name", "unknown"))
            args_dict = _safe_args_dict(ev.get("args"))
            step_idx = len(steps)
            steps.append(
                Step(
                    step_id=step_idx + 1,
                    timestamp=ts,
                    source="agent",
                    model_name=model_name,
                    message="",
                    tool_calls=[
                        ToolCall(
                            tool_call_id=call_id,
                            function_name=tool_name,
                            arguments=args_dict,
                        )
                    ],
                )
            )
            pending_calls.append((step_idx, call_id, tool_name))
        elif et == "ToolCallFinished":
            tool_name = str(ev.get("tool_name", "unknown"))
            content = str(ev.get("full_output") or ev.get("output_preview", ""))
            matched_pos = next(
                (
                    i
                    for i, (_, _, name) in enumerate(pending_calls)
                    if name == tool_name
                ),
                None,
            )
            if matched_pos is not None:
                step_idx, call_id, _ = pending_calls.pop(matched_pos)
                steps[step_idx].observation = Observation(
                    results=[ObservationResult(source_call_id=call_id, content=content)]
                )
        elif et == "ContextCompacted":
            steps.append(
                Step(
                    step_id=len(steps) + 1,
                    timestamp=ts,
                    source="system",
                    message=(
                        f"Context compacted: {ev.get('before_messages', 0)} -> "
                        f"{ev.get('after_messages', 0)} messages "
                        f"(~{ev.get('tokens_before', 0)} -> ~{ev.get('tokens_after', 0)} tokens)"
                    ),
                )
            )
        elif et == "AssistantReply":
            steps.append(
                Step(
                    step_id=len(steps) + 1,
                    timestamp=ts,
                    source="agent",
                    model_name=model_name,
                    message=str(ev.get("text", "")),
                )
            )
        elif et == "RunError":
            msg = str(ev.get("message", ""))
            steps.append(
                Step(
                    step_id=len(steps) + 1,
                    timestamp=ts,
                    source="agent",
                    model_name=model_name,
                    message=f"[RunError] {msg}",
                    extra={"error_kind": classify_error_message(msg)},
                )
            )

    if not steps:
        return None

    summary = extract_trace_summary(trace_path)
    final_metrics = FinalMetrics(
        total_prompt_tokens=summary["n_input_tokens"] if summary else None,
        total_completion_tokens=summary["n_output_tokens"] if summary else None,
        total_cached_tokens=summary["n_cache_tokens"] if summary else None,
        total_steps=len(steps),
    )

    return Trajectory(
        session_id=session_id,
        agent=AtifAgent(
            name=agent_name,
            version=agent_version,
            model_name=model_name,
        ),
        steps=steps,
        final_metrics=final_metrics,
    )


class MaverickHarborAgent(BaseAgent):
    """Thin Harbor adapter that installs and runs maverick-harness inside Terminal-Bench containers."""

    def __init__(
        self,
        *args: Any,
        max_steps: int = 120,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.max_steps = int(max_steps)

    @staticmethod
    def name() -> str:
        return "maverick-harness"

    def version(self) -> str | None:
        return "0.1.0"

    def _resolve_model_spec(self) -> str:
        """Convert Harbor's 'provider/model[:tag]' into Maverick's 'provider:model[:tag]'."""
        if not self.model_name:
            return "openai:gpt-6.1-terra"
        raw = self.model_name.strip()
        lower = raw.lower()
        supported_colon = tuple(f"{p}:" for p in SUPPORTED_PROVIDERS)
        if lower.startswith(supported_colon):
            return raw
        if "/" in raw:
            provider, model = raw.split("/", 1)
            provider_l = provider.strip().lower()
            if provider_l in SUPPORTED_PROVIDERS and model.strip():
                return f"{provider_l}:{model.strip()}"
            supported = ", ".join(f"'{p}'" for p in SUPPORTED_PROVIDERS)
            raise ValueError(
                f"Unsupported provider '{provider}' in model '{raw}'. Supported: {supported}."
            )
        supported = ", ".join(f"'{p}'" for p in SUPPORTED_PROVIDERS)
        raise ValueError(
            f"Invalid model '{raw}'. Expected 'provider/model' or 'provider:model' "
            f"(supported providers: {supported})."
        )

    async def setup(self, environment: BaseEnvironment) -> None:
        """Upload maverick_harness source and install into an isolated venv inside the container."""
        await environment.exec(f"mkdir -p {CONTAINER_APP_DIR}")
        await environment.upload_file(
            REPO_ROOT / "pyproject.toml", f"{CONTAINER_APP_DIR}/pyproject.toml"
        )
        await environment.upload_file(
            REPO_ROOT / "README.md", f"{CONTAINER_APP_DIR}/README.md"
        )
        await environment.upload_dir(REPO_ROOT / "src", f"{CONTAINER_APP_DIR}/src")

        install_cmd = (
            "set -e; "
            'export PATH="$HOME/.local/bin:/root/.local/bin:$PATH"; '
            "export UV_HTTP_TIMEOUT=120; "
            "if ! command -v uv >/dev/null 2>&1; then "
            "  if ! command -v curl >/dev/null 2>&1 && ! command -v wget >/dev/null 2>&1; then "
            "    if command -v apt-get >/dev/null 2>&1; then "
            "      apt-get update -qq && apt-get install -y -qq curl ca-certificates >/dev/null; "
            "    elif command -v apk >/dev/null 2>&1; then "
            "      apk add --no-cache curl ca-certificates >/dev/null; "
            "    fi; "
            "  fi; "
            "  if command -v curl >/dev/null 2>&1; then "
            "    curl -LsSf https://astral.sh/uv/install.sh | sh; "
            "  else "
            "    wget -qO- https://astral.sh/uv/install.sh | sh; "
            "  fi; "
            "fi; "
            'export PATH="$HOME/.local/bin:/root/.local/bin:$PATH"; '
            f"(uv venv {CONTAINER_APP_DIR}/.venv --python 3.12 "
            f"|| uv venv {CONTAINER_APP_DIR}/.venv --python 3.12) && "
            f"uv pip install --python {CONTAINER_APP_DIR}/.venv/bin/python {CONTAINER_APP_DIR}"
        )
        res = await environment.exec(install_cmd, timeout_sec=420)
        if res.return_code != 0:
            raise RuntimeError(
                f"Failed to install maverick-harness in container:\n"
                f"stdout: {res.stdout}\nstderr: {res.stderr}"
            )

    async def run(
        self,
        instruction: str,
        environment: BaseEnvironment,
        context: AgentContext,
    ) -> None:
        """Invoke maverick-harness headlessly inside the container for one benchmark task.

        Notes for local models (`ollama:`, `lmstudio:`):
        - Loopback base URLs (`localhost` / `127.0.0.1`) are rewritten to
          `host.docker.internal`, which works on local Docker Desktop (Linux Docker
          requires `--add-host=host.docker.internal:host-gateway`, and remote Modal
          containers cannot reach a local host).
        - `OLLAMA_NUM_CTX` only tells the harness what context window to assume;
          Ollama itself serves models at its default (e.g. 4,096) unless
          `OLLAMA_CONTEXT_LENGTH` is also configured on the Ollama server.
        """
        load_dotenv(REPO_ROOT / ".env")
        model_spec = self._resolve_model_spec()
        provider = model_spec.split(":", 1)[0].lower()

        env_vars: dict[str, str] = {"PYTHONUNBUFFERED": "1"}
        if provider == "openai":
            if v := os.getenv("OPENAI_API_KEY"):
                env_vars["OPENAI_API_KEY"] = v
        elif provider == "anthropic":
            if v := os.getenv("ANTHROPIC_API_KEY"):
                env_vars["ANTHROPIC_API_KEY"] = v
        elif provider == "openrouter":
            if v := os.getenv("OPENROUTER_API_KEY"):
                env_vars["OPENROUTER_API_KEY"] = v
        elif provider == "ollama":
            base_url = os.getenv(
                "OLLAMA_BASE_URL", "http://host.docker.internal:11434/v1"
            )
            env_vars["OLLAMA_BASE_URL"] = _rewrite_localhost_for_container(base_url)
            if v := os.getenv("OLLAMA_NUM_CTX"):
                env_vars["OLLAMA_NUM_CTX"] = v
        elif provider == "lmstudio":
            base_url = os.getenv(
                "LMSTUDIO_BASE_URL", "http://host.docker.internal:1234/v1"
            )
            env_vars["LMSTUDIO_BASE_URL"] = _rewrite_localhost_for_container(base_url)
            if v := os.getenv("LMSTUDIO_CONTEXT_LENGTH"):
                env_vars["LMSTUDIO_CONTEXT_LENGTH"] = v

        trace_file = f"{self.environment_logs_dir}/maverick_trace.jsonl"
        run_log = f"{self.environment_logs_dir}/maverick_run.log"
        inner_cmd = (
            f"{CONTAINER_BIN} "
            f"--container-mode --auto-approve --max-steps {self.max_steps} "
            f"--model {shlex.quote(model_spec)} "
            f"--trace {shlex.quote(trace_file)} "
            f"--prompt {shlex.quote(instruction)}"
        )
        # Pure POSIX sh redirection: works on Alpine, preserves container PATH, survives timeouts
        q_log = shlex.quote(run_log)
        cmd = (
            f"{inner_cmd} > {q_log} 2>&1; "
            f'rc=$?; printf \'\\nexit=%s\\n\' "$rc" >> {q_log}; exit "$rc"'
        )
        # Cap exec at 30 min so a dropped Modal gRPC stream never hangs a batch indefinitely
        await environment.exec(cmd, env=env_vars, timeout_sec=1500)

    def populate_context_post_run(self, context: AgentContext) -> None:
        """Populate Harbor's AgentContext and write ATIF trajectory.json (local & cloud safe)."""
        trace_path = self.logs_dir / "maverick_trace.jsonl"
        model_spec = self._resolve_model_spec()

        trajectory = build_atif_trajectory(
            trace_path,
            session_id=self.logs_dir.parent.name or "maverick-session",
            agent_name=self.name(),
            agent_version=self.version() or "0.1.0",
            model_name=model_spec,
        )
        if trajectory is not None:
            (self.logs_dir / "trajectory.json").write_text(
                trajectory.model_dump_json(indent=2), encoding="utf-8"
            )

        summary = extract_trace_summary(trace_path)
        if summary is None:
            return
        context.n_input_tokens = summary["n_input_tokens"]
        context.n_output_tokens = summary["n_output_tokens"]
        context.n_cache_tokens = summary["n_cache_tokens"]
        meta: dict[str, Any] = {
            **(context.metadata or {}),
            "model_spec": model_spec,
            "max_steps": self.max_steps,
        }
        if summary["requests"] is not None:
            meta["requests"] = summary["requests"]
        if summary["error_kind"] is not None:
            meta["error_kind"] = summary["error_kind"]
        context.metadata = meta
