"""Thin wrapper for structured LLM calls, so modules can share one client and
tests can swap in a stub."""

from __future__ import annotations

import os
import re
from typing import Protocol, TypeVar

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


class StructuredLLM(Protocol):
    name: str

    def structured(self, response_model: type[T], system: str, user: str) -> T: ...


# OpenAI's newer models (GPT-5 onward, o-series) reject tool calls with reasoning on
# /v1/chat/completions and require /v1/responses. Older ones work on either route.
_RESPONSES_API = re.compile(r"^openai/(gpt-[5-9]|gpt-\d{2,}|o\d)")


def uses_responses_api(model: str) -> bool:
    override = os.getenv("DOCGRAPH_OPENAI_API")  # "responses" or "chat" to force a route
    if model.startswith("openai/") and override in ("responses", "chat"):
        return override == "responses"
    return bool(_RESPONSES_API.match(model))


def make_client(model: str):
    """An instructor client for 'openai/...', 'anthropic/...' or 'ollama/...'."""
    import instructor

    if uses_responses_api(model):
        return instructor.from_provider(model, mode=instructor.Mode.RESPONSES_TOOLS)
    return instructor.from_provider(model)


def request_kwargs(model: str) -> dict:
    # Anthropic requires max_tokens; newer OpenAI models reject it.
    return {"max_tokens": 2048} if model.startswith("anthropic/") else {}


class InstructorLLM:
    """Any provider instructor supports: 'openai/...', 'anthropic/...', 'ollama/...'."""

    def __init__(self, model: str, max_retries: int = 2):
        self.name = model
        self.client = make_client(model)
        self.max_retries = max_retries

    def structured(self, response_model: type[T], system: str, user: str) -> T:
        return self.client.chat.completions.create(
            response_model=response_model,
            max_retries=self.max_retries,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            **request_kwargs(self.name),
        )
