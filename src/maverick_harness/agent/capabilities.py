"""Read-only model capability registry (M9 Step 2).

Wraps existing tables without duplicating them:
- Context windows come from ``context.compaction.context_window_for_model`` (which
  already handles Ollama/LM Studio env overrides and fetched OpenRouter windows).
- Prices come from ``agent.pricing.load_price_table`` (``prices.toml`` + user overrides).
- Local vs cloud classification comes from ``agent.pricing.is_local_model``.
- Capability flags (``tool_calling``, ``vision``, ``thinking``) use ``True``, ``False``,
  or ``"unknown"`` so future filters never block models Mel doesn't know about.
"""

from __future__ import annotations

import json
import os
import urllib.request
from dataclasses import dataclass
from typing import Any, Literal

from maverick_harness.agent.factory import ModelPool, parse_model_spec, urlopen_local
from maverick_harness.agent.pricing import (
    ModelPrice,
    PriceTable,
    is_local_model,
    load_price_table,
    normalize_model_name,
)
from maverick_harness.context.compaction import context_window_for_model

CapFlag = Literal[True, False, "unknown"]


@dataclass(frozen=True)
class _CapFlags:
    tool_calling: CapFlag = "unknown"
    vision: CapFlag = "unknown"
    thinking: CapFlag = "unknown"


# Built-in capability flags for the cloud models listed in agent/prices.toml.
# Context windows and prices are NOT duplicated here; they come from
# context_window_for_model() and prices.toml respectively.
BUILTIN_MODEL_CAPABILITIES: dict[str, _CapFlags] = {
    "gpt-6.1-terra": _CapFlags(tool_calling=True, vision=True, thinking=True),
    "gpt-6.2-sol": _CapFlags(tool_calling=True, vision=True, thinking=True),
    "gpt-6.2-astra": _CapFlags(tool_calling=True, vision=True, thinking=True),
    "gpt-4o-mini": _CapFlags(tool_calling=True, vision=True, thinking=False),
    "gpt-4o": _CapFlags(tool_calling=True, vision=True, thinking=False),
    "gpt-4.1-mini": _CapFlags(tool_calling=True, vision=True, thinking=False),
    "gpt-4.1": _CapFlags(tool_calling=True, vision=True, thinking=False),
    "claude-haiku-4-5": _CapFlags(tool_calling=True, vision=True, thinking=True),
    "claude-haiku-5-5": _CapFlags(tool_calling=True, vision=True, thinking=True),
    "claude-sonnet-4": _CapFlags(tool_calling=True, vision=True, thinking=True),
    "claude-sonnet-4.5": _CapFlags(tool_calling=True, vision=True, thinking=True),
    "claude-sonnet-4-5": _CapFlags(tool_calling=True, vision=True, thinking=True),
    "claude-sonnet-4-6": _CapFlags(tool_calling=True, vision=True, thinking=True),
    "claude-sonnet-5": _CapFlags(tool_calling=True, vision=True, thinking=True),
    "claude-sonnet-5-5": _CapFlags(tool_calling=True, vision=True, thinking=True),
    "claude-opus-4": _CapFlags(tool_calling=True, vision=True, thinking=True),
    "claude-opus-4.5": _CapFlags(tool_calling=True, vision=True, thinking=True),
    "claude-opus-4-5": _CapFlags(tool_calling=True, vision=True, thinking=True),
    "claude-opus-4-6": _CapFlags(tool_calling=True, vision=True, thinking=True),
    "claude-opus-4-7": _CapFlags(tool_calling=True, vision=True, thinking=True),
    "claude-opus-4-8": _CapFlags(tool_calling=True, vision=True, thinking=True),
    "claude-opus-5": _CapFlags(tool_calling=True, vision=True, thinking=True),
    "claude-opus-5-5": _CapFlags(tool_calling=True, vision=True, thinking=True),
    "claude-fable-5-2": _CapFlags(tool_calling=True, vision=True, thinking=True),
}


@dataclass(frozen=True)
class ModelCapabilities:
    """Single capability record for a model spec (joining window, flags, prices, local/cloud)."""

    model_spec: str
    provider: str
    model_name: str
    context_window: int
    tool_calling: CapFlag
    vision: CapFlag
    thinking: CapFlag
    price: ModelPrice | None
    is_local: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_spec": self.model_spec,
            "provider": self.provider,
            "model_name": self.model_name,
            "context_window": self.context_window,
            "tool_calling": self.tool_calling,
            "vision": self.vision,
            "thinking": self.thinking,
            "is_local": self.is_local,
            "price": (
                {
                    "input": self.price.input,
                    "cache_read": self.price.cache_read,
                    "cache_write": self.price.cache_write,
                    "cache_write_1h": self.price.cache_write_1h,
                    "output": self.price.output,
                }
                if self.price is not None
                else None
            ),
        }


def detect_ollama_model_capabilities(
    model_name: str,
    *,
    base_url: str | None = None,
    timeout: float = 1.0,
) -> tuple[CapFlag, CapFlag, CapFlag]:
    """Query Ollama ``/api/show`` for a model's reported capabilities; return ``'unknown'`` on fallback."""
    raw = (
        (base_url or os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1"))
        .rstrip("/")
        .removesuffix("/v1")
    )
    show_url = f"{raw}/api/show"
    body = json.dumps({"name": model_name}).encode("utf-8")
    try:
        req = urllib.request.Request(
            show_url,
            data=body,
            headers={
                "Accept": "application/json",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        with urlopen_local(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except Exception:  # noqa: BLE001
        return ("unknown", "unknown", "unknown")

    caps = payload.get("capabilities")
    if not isinstance(caps, list) or not caps:
        return ("unknown", "unknown", "unknown")
    norm = {str(c).strip().lower() for c in caps if isinstance(c, str)}
    if not norm:
        return ("unknown", "unknown", "unknown")
    return (
        "tools" in norm,
        "vision" in norm,
        "thinking" in norm,
    )


def get_model_capabilities(
    model_spec: str,
    *,
    price_table: PriceTable | None = None,
    probe_ollama: bool = False,
    ollama_base_url: str | None = None,
) -> ModelCapabilities:
    """Return the capability record for ``model_spec`` (reusing context_window & prices.toml)."""
    if ":" in model_spec:
        provider, model_name = parse_model_spec(model_spec)
    else:
        provider, model_name = "", model_spec.strip()

    tbl = price_table if price_table is not None else load_price_table()
    price = tbl.lookup(model_spec)
    ctx_window = context_window_for_model(model_spec)
    local = is_local_model(model_spec)

    tool_calling: CapFlag = "unknown"
    vision: CapFlag = "unknown"
    thinking: CapFlag = "unknown"

    if provider == "ollama":
        if probe_ollama and model_name:
            tool_calling, vision, thinking = detect_ollama_model_capabilities(
                model_name, base_url=ollama_base_url
            )
    else:
        norm_name = normalize_model_name(model_spec)
        flags = BUILTIN_MODEL_CAPABILITIES.get(norm_name)
        if flags is not None:
            tool_calling = flags.tool_calling
            vision = flags.vision
            thinking = flags.thinking

    return ModelCapabilities(
        model_spec=model_spec,
        provider=provider,
        model_name=model_name,
        context_window=ctx_window,
        tool_calling=tool_calling,
        vision=vision,
        thinking=thinking,
        price=price,
        is_local=local,
    )


def build_pool_capabilities(
    pool: ModelPool,
    *,
    price_table: PriceTable | None = None,
    probe_ollama: bool = True,
) -> list[ModelCapabilities]:
    """Join every model in ``pool`` with its capability registry record."""
    tbl = price_table if price_table is not None else load_price_table()
    return [
        get_model_capabilities(
            spec,
            price_table=tbl,
            probe_ollama=probe_ollama,
        )
        for spec in pool.all_models
    ]


def format_cap_flag(flag: CapFlag) -> str:
    """Format a capability flag for CLI tables."""
    if flag is True:
        return "yes"
    if flag is False:
        return "no"
    return "unknown"
