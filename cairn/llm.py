"""Optional LLM answering over an OpenAI-compatible endpoint.

cairn answers offline by default. When a key is present, this module builds an
:data:`~cairn.engine.Answerer` that hands the graph-grounded context (reasoning
path plus source chunks) to a chat model and returns its prose, so the evidence
still comes from the graph and only the wording comes from the model.

It speaks the OpenAI chat-completions API, which both OpenAI and Google Gemini
(via its compatibility endpoint) expose, and uses only the standard library, so
the core package keeps its single NumPy dependency. The transport is injectable
so it can be exercised without a network.
"""

from __future__ import annotations

import json
import os
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass

# transport(config, messages) -> assistant message content
Transport = Callable[["LLMConfig", list[dict[str, str]]], str]

_SYSTEM_PROMPT = (
    "You are a precise assistant answering questions over a knowledge graph. "
    "Use ONLY the provided reasoning path and sources. If they do not contain "
    "the answer, say so. Keep the answer to a few sentences and stay faithful "
    "to the evidence."
)


@dataclass(frozen=True)
class LLMConfig:
    """Where and how to reach the model."""

    base_url: str
    api_key: str
    model: str


def config_from_env(env: dict[str, str] | None = None) -> LLMConfig | None:
    """Resolve provider config from the environment (Gemini, then OpenAI).

    Gemini is preferred because its API is free to start with. The model can be
    overridden with ``CAIRN_MODEL``; otherwise a current default is used.
    """
    env = env if env is not None else dict(os.environ)
    model_override = env.get("CAIRN_MODEL")
    if env.get("GEMINI_API_KEY"):
        return LLMConfig(
            base_url="https://generativelanguage.googleapis.com/v1beta/openai",
            api_key=env["GEMINI_API_KEY"],
            model=model_override or "gemini-2.5-flash",
        )
    if env.get("OPENAI_API_KEY"):
        return LLMConfig(
            base_url="https://api.openai.com/v1",
            api_key=env["OPENAI_API_KEY"],
            model=model_override or "gpt-5",
        )
    return None


def is_configured(env: dict[str, str] | None = None) -> bool:
    """Whether an LLM answerer can be built from the environment."""
    return config_from_env(env) is not None


def build_answerer(
    config: LLMConfig | None = None,
    transport: Transport | None = None,
) -> Callable[[str, str], str] | None:
    """Build an answerer, or return ``None`` if no provider is configured."""
    config = config or config_from_env()
    if config is None:
        return None
    send = transport or _http_transport

    def answer(question: str, context: str) -> str:
        messages = [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": f"{context}\n\nQuestion: {question}"},
        ]
        return send(config, messages).strip()

    return answer


def _http_transport(config: LLMConfig, messages: list[dict[str, str]]) -> str:  # pragma: no cover
    """Default transport: a plain urllib POST to the chat-completions endpoint."""
    body = json.dumps({"model": config.model, "messages": messages}).encode("utf-8")
    request = urllib.request.Request(
        f"{config.base_url}/chat/completions",
        data=body,
        headers={
            "Authorization": f"Bearer {config.api_key}",
            "Content-Type": "application/json",
        },
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        payload = json.loads(response.read())
    return str(payload["choices"][0]["message"]["content"])
