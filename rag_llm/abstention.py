"""Abstention mechanism.

Four independent layers; any one of them can stop an unsupported answer:

1. PRE-GATE (before any LLM call): no chunks retrieved, or the best retrieval
   score is below ``min_top_score``  ->  abstain, zero tokens spent.
2. PROMPT: the model is instructed to abstain when the excerpts are insufficient
   and reports ``"status": "abstained"``.
3. CITATION CHECK: an "answered" reply with no valid [n] citation pointing at a
   real excerpt is rejected (an answer that cannot point to evidence is
   treated as unsupported).
4. SUPPORT CHECK (optional, off by default): lexical overlap between the answer
   and the cited excerpts below ``min_support_ratio``.

Failures of the machinery itself (unparsable model output) also resolve to
abstention - the safe default.
"""
from __future__ import annotations

import re
from enum import Enum
from typing import Dict, List, Optional

from .prompts import ABSTAIN_MESSAGES

_ARABIC = re.compile(r"[\u0600-\u06FF]")


class AbstainReason(str, Enum):
    NO_CONTEXT = "no_context"                    # retriever returned nothing usable
    LOW_RETRIEVAL_SCORE = "low_retrieval_score"  # best chunk below threshold
    MODEL_ABSTAINED = "model_abstained"          # LLM judged the context insufficient
    NO_VALID_CITATIONS = "no_valid_citations"    # answered, but no real evidence cited
    LOW_SUPPORT = "low_support"                  # answer words not found in cited text
    INVALID_MODEL_OUTPUT = "invalid_model_output"  # reply was not the expected JSON
    EMPTY_ANSWER = "empty_answer"


def abstain_message(question: str) -> str:
    """Fixed, user-facing abstention text in the question's language (ar/en)."""
    return ABSTAIN_MESSAGES["ar" if _ARABIC.search(question or "") else "en"]


class AbstentionPolicy:
    def __init__(self, min_top_score: float = 0.673, min_support_ratio: float = 0.0):
        self.min_top_score = min_top_score
        self.min_support_ratio = min_support_ratio

    def pre_check(self, chunks: List[Dict]) -> Optional[AbstainReason]:
        """Layer 1 - decided from retrieval results alone."""
        if not chunks:
            return AbstainReason.NO_CONTEXT
        top = max(float(c.get("score", 0.0)) for c in chunks)
        if top < self.min_top_score:
            return AbstainReason.LOW_RETRIEVAL_SCORE
        return None

    def post_check(self, *, answer: str, n_valid_citations: int,
                   support: Optional[float]) -> Optional[AbstainReason]:
        """Layers 3-4 - applied to an 'answered' reply from the model."""
        if not answer.strip():
            return AbstainReason.EMPTY_ANSWER
        if n_valid_citations == 0:
            return AbstainReason.NO_VALID_CITATIONS
        if (self.min_support_ratio > 0 and support is not None
                and support < self.min_support_ratio):
            return AbstainReason.LOW_SUPPORT
        return None
