import os
import shlex
from pathlib import Path

from dotenv import load_dotenv
from harbor.agents.base import BaseAgent
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

REPO_ROOT = Path(__file__).resolve().parent.parent
CONTAINER_APP_DIR = "/opt/maverick"
CONTAINER_BIN = f"{CONTAINER_APP_DIR}/.venv/bin/maverick-harness"


class MaverickHarborAgent(BaseAgent):
    """Thin Harbor adapter that installs and runs maverick-harness inside Terminal-Bench containers."""

    @staticmethod
    def name() -> str:
        return "maverick-harness"

    def version(self) -> str | None:
        return "0.1.0"

    def _resolve_model_spec(self) -> str:
        """Convert Harbor's 'openai/gpt-5-mini' into Maverick's 'openai:gpt-5-mini'."""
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
            f"uv venv {CONTAINER_APP_DIR}/.venv --python 3.12 && "
            f"uv pip install --python {CONTAINER_APP_DIR}/.venv/bin/python {CONTAINER_APP_DIR}"
        )
        res = await environment.exec(install_cmd, timeout_sec=300)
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
            k: v
            for k in ("OPENAI_API_KEY", "OPENROUTER_API_KEY")
            if (v := os.getenv(k))
        }

        trace_file = f"{self.environment_logs_dir}/maverick_trace.jsonl"
        model_spec = self._resolve_model_spec()
        cmd = (
            f"{CONTAINER_BIN} "
            f"--container-mode --auto-approve --max-steps 50 "
            f"--model {shlex.quote(model_spec)} "
            f"--trace {shlex.quote(trace_file)} "
            f"--prompt {shlex.quote(instruction)}"
        )

        res = await environment.exec(cmd, env=env_vars, timeout_sec=600)

        # Persist raw stdout/stderr alongside Harbor's trial logs for easy debugging
        log_path = self.logs_dir / "maverick_run.log"
        log_path.write_text(
            f"return_code: {res.return_code}\n\n"
            f"--- STDOUT ---\n{res.stdout or ''}\n\n"
            f"--- STDERR ---\n{res.stderr or ''}\n",
            encoding="utf-8",
        )
