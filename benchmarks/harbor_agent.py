import json
import os
import shlex
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from harbor.agents.base import BaseAgent
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

from maverick_harness.evals.replay import classify_error_message

REPO_ROOT = Path(__file__).resolve().parent.parent
CONTAINER_APP_DIR = "/opt/maverick"
CONTAINER_BIN = f"{CONTAINER_APP_DIR}/.venv/bin/maverick-harness"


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


class MaverickHarborAgent(BaseAgent):
    """Thin Harbor adapter that installs and runs maverick-harness inside Terminal-Bench containers."""

    def __init__(
        self,
        *args: Any,
        max_steps: int = 100,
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
        """Convert Harbor's 'openai/gpt-6.1-terra' into Maverick's 'openai:gpt-6.1-terra'."""
        if not self.model_name:
            return "openai:gpt-6.1-terra"
        if ":" in self.model_name:
            return self.model_name
        return self.model_name.replace("/", ":", 1)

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
        """Invoke maverick-harness headlessly inside the container for one benchmark task."""
        load_dotenv(REPO_ROOT / ".env")
        env_vars = {
            "PYTHONUNBUFFERED": "1",
            **{
                k: v
                for k in ("OPENAI_API_KEY", "OPENROUTER_API_KEY")
                if (v := os.getenv(k))
            },
        }

        trace_file = f"{self.environment_logs_dir}/maverick_trace.jsonl"
        run_log = f"{self.environment_logs_dir}/maverick_run.log"
        model_spec = self._resolve_model_spec()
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
        # Defer timeout enforcement to Harbor's per-task timeout & --timeout-multiplier
        await environment.exec(cmd, env=env_vars, timeout_sec=None)

    def populate_context_post_run(self, context: AgentContext) -> None:
        """Populate Harbor's AgentContext after logs are synced back (local & cloud safe)."""
        summary = extract_trace_summary(self.logs_dir / "maverick_trace.jsonl")
        if summary is None:
            return
        context.n_input_tokens = summary["n_input_tokens"]
        context.n_output_tokens = summary["n_output_tokens"]
        context.n_cache_tokens = summary["n_cache_tokens"]
        meta: dict[str, Any] = {
            **(context.metadata or {}),
            "model_spec": self._resolve_model_spec(),
            "max_steps": self.max_steps,
        }
        if summary["requests"] is not None:
            meta["requests"] = summary["requests"]
        if summary["error_kind"] is not None:
            meta["error_kind"] = summary["error_kind"]
        context.metadata = meta
