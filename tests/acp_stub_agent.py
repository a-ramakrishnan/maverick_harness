"""Standalone ACP stdio stub wrapper used by real-subprocess ACP tests."""

from __future__ import annotations

import asyncio

from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel

import maverick_harness.agent.loop as agent_loop
from maverick_harness.acp.server import run_acp_stdio
from maverick_harness.context.compaction import is_date_note


def _stub_model(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
    if messages and isinstance(messages[-1], ModelRequest):
        for part in messages[-1].parts:
            if isinstance(part, UserPromptPart) and isinstance(part.content, str):
                text = part.content.strip()
                if text == "history?":
                    prior = [
                        p.content
                        for m in messages
                        if isinstance(m, ModelRequest)
                        for p in m.parts
                        if isinstance(p, UserPromptPart)
                        and isinstance(p.content, str)
                        and not is_date_note(p.content)
                    ]
                    return ModelResponse(
                        parts=[TextPart(content="history:" + "|".join(prior))]
                    )
                if text.startswith("bash:"):
                    cmd = text[len("bash:") :].strip()
                    return ModelResponse(
                        parts=[
                            ToolCallPart(
                                tool_name="run_bash",
                                args={"command": cmd, "timeout_seconds": 60},
                                tool_call_id="stub_bash_1",
                            )
                        ]
                    )
                return ModelResponse(parts=[TextPart(content=f"stub:{text}")])
    return ModelResponse(parts=[TextPart(content="stub:done")])


def main() -> None:
    agent_loop.create_model = lambda _spec: FunctionModel(_stub_model)  # type: ignore[assignment]
    asyncio.run(run_acp_stdio(default_model="openai:gpt-6.1-terra"))


if __name__ == "__main__":
    main()
