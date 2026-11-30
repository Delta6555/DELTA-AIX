"""Connection to Claude, plus an offline stand-in for tests and demos.

Every agent talks to a model through `LLM.structured(...)`, which returns a
validated Pydantic object. Two backends implement it:

* `ClaudeLLM`  - the real thing, via the Anthropic Python SDK.
* `OfflineLLM` - a deterministic rule-based stand-in. It needs no API key and
                 exists so the training loop, grading and tests can run anywhere.
"""

from __future__ import annotations

import os
from typing import Protocol, TypeVar

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)

MODEL = os.environ.get("DELTA_MODEL", "claude-opus-5-5")


class LLM(Protocol):
    def structured(self, *, task: str, system: str, user: str, schema: type[T]) -> T:
        """Run one request and return an instance of `schema`.

        `task` names the job ("diagnose", "draft_spec", "revise_spec") so the
        offline backend can route it; the Claude backend ignores it.
        """
        ...


class ModelRefused(RuntimeError):
    """Claude (and its fallback) declined the request."""


class ClaudeLLM:
    def __init__(self, model: str = MODEL, effort: str = "high"):
        import anthropic  # imported here so offline mode needs no SDK

        self.client = anthropic.Anthropic()
        self.model = model
        self.effort = effort

    def structured(self, *, task: str, system: str, user: str, schema: type[T]) -> T:
        response = self.client.beta.messages.parse(
            model=self.model,
            max_tokens=16000,
            system=system,
            messages=[{"role": "user", "content": user}],
            thinking={"type": "adaptive"},
            output_config={"effort": self.effort},
            output_format=schema,
            # If a safety classifier declines, the API retries on a fallback model.
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
        if response.stop_reason == "refusal":
            raise ModelRefused(f"{task}: request declined ({response.stop_details})")
        if response.stop_reason == "max_tokens":
            raise RuntimeError(f"{task}: output hit max_tokens before finishing")
        if response.parsed_output is None:
            raise RuntimeError(f"{task}: model returned no structured output")
        return response.parsed_output


def get_llm(offline: bool | None = None) -> LLM:
    """Offline when asked, or when no Anthropic credentials are configured."""
    if offline is None:
        offline = os.environ.get("DELTA_OFFLINE") == "1" or not (
            os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")
        )
    if offline:
        from delta.offline import OfflineLLM

        return OfflineLLM()
    return ClaudeLLM()
