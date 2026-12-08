"""Central configuration for the answer-generation stage.

All values can be overridden with environment variables so that no secret or
tunable ever needs to be hard-coded.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional

# Default model per provider. Only Anthropic gets a default; for OpenAI-compatible
# endpoints (OpenAI, Groq, Ollama, Gemini-compat, OpenRouter...) model names change
# too often, so LLM_MODEL must be set explicitly.
DEFAULT_MODELS = {"anthropic": "claude-haiku-5-5"}


def _float_or_none(value: Optional[str], default: Optional[float]) -> Optional[float]:
    if value is None:
        return default
    value = value.strip()
    return None if value == "" else float(value)


@dataclass
class GenerationConfig:
    # --- LLM ---------------------------------------------------------------
    provider: str = "anthropic"          # anthropic | openai | mock
    model: str = ""                      # empty -> DEFAULT_MODELS[provider]
    api_key: Optional[str] = None        # falls back to the SDK's own env var
    base_url: Optional[str] = None       # for OpenAI-compatible servers
    temperature: Optional[float] = 0.0   # None -> do not send the parameter
    max_output_tokens: int = 700
    timeout_s: float = 60.0
    max_retries: int = 3
    # Minimum seconds between two LLM calls (rate-limit friendly, e.g. Groq free-tier TPM).
    # Only questions that actually reach the LLM wait; ones stopped by the
    # retrieval-score gate cost nothing and never sleep.
    request_delay_s: float = 0.0

    # --- Retrieval / context ----------------------------------------------
    top_k: int = 3                       # value used in the final evaluation
    max_context_chars: int = 9000        # ~2,250 tokens; 5 chunks of 300 tokens fit easily

    # --- Abstention --------------------------------------------------------
    # Gate on the TOP-1 cosine score from Member 3's retriever. 0.673 was
    # calibrated on this project's data (bge-small-en-v1.5 + 120 in-scope /
    # 17 out-of-scope questions). Re-run scripts/calibrate_threshold.py if the
    # embedding model, chunking or corpus changes.
    min_top_score: float = 0.673
    # Optional lexical groundedness gate (0 disables it; see validation.py).
    min_support_ratio: float = 0.0

    prompt_version: str = "v1.0"

    @classmethod
    def from_env(cls) -> "GenerationConfig":
        env = os.environ
        provider = env.get("LLM_PROVIDER", "anthropic").lower()
        return cls(
            provider=provider,
            model=env.get("LLM_MODEL", "") or DEFAULT_MODELS.get(provider, ""),
            api_key=env.get("LLM_API_KEY") or None,
            base_url=env.get("LLM_BASE_URL") or None,
            temperature=_float_or_none(env.get("LLM_TEMPERATURE"), 0.0),
            max_output_tokens=int(env.get("LLM_MAX_OUTPUT_TOKENS", 700)),
            timeout_s=float(env.get("LLM_TIMEOUT_S", 60)),
            max_retries=int(env.get("LLM_MAX_RETRIES", 3)),
            request_delay_s=float(env.get("LLM_REQUEST_DELAY_S", 0)),
            top_k=int(env.get("RAG_TOP_K", 3)),
            max_context_chars=int(env.get("RAG_MAX_CONTEXT_CHARS", 9000)),
            min_top_score=float(env.get("RAG_MIN_TOP_SCORE", 0.673)),
            min_support_ratio=float(env.get("RAG_MIN_SUPPORT_RATIO", 0.0)),
        )
