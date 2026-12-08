"""LLM provider layer.

Two real adapters cover almost every vendor:

* ``AnthropicProvider``        - Claude models via the official ``anthropic`` SDK.
* ``OpenAICompatibleProvider`` - anything that speaks the OpenAI chat-completions
  protocol: OpenAI, Groq, OpenRouter, Together, Gemini's OpenAI-compat endpoint,
  and local servers such as Ollama / vLLM (just set ``base_url``).

``MockProvider`` is used by the tests so the whole pipeline can be verified
without network access or API keys.

SDKs are imported lazily so that the rest of the package works without them.
"""
from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Callable, List, Optional, Union

from .config import GenerationConfig


@dataclass
class LLMResponse:
    text: str
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None


class LLMProvider(ABC):
    name = "base"

    def __init__(self, model: str, max_retries: int = 3):
        self.model = model
        self.max_retries = max_retries

    @abstractmethod
    def _complete(self, system: str, user: str, max_tokens: int,
                  temperature: Optional[float]) -> LLMResponse:
        ...

    def complete(self, system: str, user: str, max_tokens: int = 700,
                 temperature: Optional[float] = 0.0) -> LLMResponse:
        """Call the model with exponential-backoff retries."""
        last_exc: Optional[Exception] = None
        for attempt in range(self.max_retries):
            try:
                return self._complete(system, user, max_tokens, temperature)
            except Exception as exc:  # network errors, 429, 5xx ...
                last_exc = exc
                if attempt < self.max_retries - 1:
                    # 5s, 15s, 45s ... (capped at 60s): long enough for per-minute rate limits
                    time.sleep(min(5 * 3 ** attempt, 60))
        raise RuntimeError(
            f"LLM call failed after {self.max_retries} attempts: {last_exc}"
        ) from last_exc


class AnthropicProvider(LLMProvider):
    name = "anthropic"

    def __init__(self, model: str, api_key: Optional[str] = None,
                 timeout_s: float = 60.0, max_retries: int = 3):
        super().__init__(model, max_retries)
        import anthropic  # lazy import
        # SDK-level retries disabled: we retry ourselves so behaviour is the
        # same for every provider.
        self.client = anthropic.Anthropic(api_key=api_key, timeout=timeout_s, max_retries=0)

    def _complete(self, system, user, max_tokens, temperature):
        kwargs = dict(
            model=self.model,
            max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        if temperature is not None:
            kwargs["temperature"] = temperature
        msg = self.client.messages.create(**kwargs)
        text = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
        return LLMResponse(text, msg.usage.input_tokens, msg.usage.output_tokens)


class OpenAICompatibleProvider(LLMProvider):
    name = "openai"

    def __init__(self, model: str, api_key: Optional[str] = None, base_url: Optional[str] = None,
                 timeout_s: float = 60.0, max_retries: int = 3):
        super().__init__(model, max_retries)
        if not model:
            raise ValueError("LLM_MODEL must be set for the OpenAI-compatible provider.")
        from openai import OpenAI  # lazy import
        # Local servers (Ollama) ignore the key, but the SDK requires a non-empty one.
        self.client = OpenAI(api_key=api_key or "not-needed", base_url=base_url,
                             timeout=timeout_s, max_retries=0)

    def _complete(self, system, user, max_tokens, temperature):
        kwargs = dict(
            model=self.model,
            max_tokens=max_tokens,
            messages=[{"role": "system", "content": system},
                      {"role": "user", "content": user}],
        )
        if temperature is not None:
            kwargs["temperature"] = temperature
        resp = self.client.chat.completions.create(**kwargs)
        usage = getattr(resp, "usage", None)
        return LLMResponse(resp.choices[0].message.content or "",
                           getattr(usage, "prompt_tokens", None),
                           getattr(usage, "completion_tokens", None))


class MockProvider(LLMProvider):
    """Scripted provider for tests/demos.

    ``responses`` is a string, a list of strings (consumed in order, the last one
    repeats) or a callable ``(system, user) -> str``.
    """
    name = "mock"

    def __init__(self, responses: Union[str, List[str], Callable[[str, str], str]] = "",
                 model: str = "mock-model"):
        super().__init__(model, max_retries=1)
        self.responses = [responses] if isinstance(responses, str) else responses
        self.calls: List[dict] = []

    def _complete(self, system, user, max_tokens, temperature):
        self.calls.append({"system": system, "user": user})
        if callable(self.responses):
            text = self.responses(system, user)
        else:
            text = self.responses[min(len(self.calls) - 1, len(self.responses) - 1)]
        return LLMResponse(text, 0, 0)


def create_provider(cfg: GenerationConfig) -> LLMProvider:
    if cfg.provider == "anthropic":
        return AnthropicProvider(cfg.model, cfg.api_key, cfg.timeout_s, cfg.max_retries)
    if cfg.provider == "openai":
        return OpenAICompatibleProvider(cfg.model, cfg.api_key, cfg.base_url,
                                        cfg.timeout_s, cfg.max_retries)
    if cfg.provider == "mock":
        return MockProvider()
    raise ValueError(f"Unknown LLM_PROVIDER '{cfg.provider}'. Use anthropic | openai | mock.")
