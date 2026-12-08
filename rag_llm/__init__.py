"""Member 4 - LLM integration & context-grounded answer generation."""
from .abstention import AbstainReason, AbstentionPolicy, abstain_message
from .config import GenerationConfig
from .generator import ABSTAINED, ANSWERED, AnswerGenerator, AnswerResult
from .providers import (AnthropicProvider, LLMProvider, MockProvider,
                        OpenAICompatibleProvider, create_provider)

__all__ = [
    "AnswerGenerator", "AnswerResult", "ANSWERED", "ABSTAINED",
    "GenerationConfig", "AbstentionPolicy", "AbstainReason", "abstain_message",
    "LLMProvider", "AnthropicProvider", "OpenAICompatibleProvider", "MockProvider",
    "create_provider",
]
