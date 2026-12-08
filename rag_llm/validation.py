"""Parsing and validation of the model's reply.

The model is *asked* to cite and abstain correctly, but we never trust that:
everything it returns is parsed and checked here.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

_CITE = re.compile(r"\[(\d{1,3})\]")
_WORD = re.compile(r"[a-z0-9][a-z0-9\-]{3,}")
_STOP = frozenset(
    "that this with from have been were which their there these those about into than then "
    "also such other more most only does what when where while would could should being "
    "between because according document documents excerpt excerpts provided".split()
)


@dataclass
class ParsedOutput:
    status: str                      # "answered" | "abstained"
    answer: str
    declared_citations: List[int]
    reason: str = ""


def parse_model_output(text: str) -> Optional[ParsedOutput]:
    """Extract the JSON object from the reply. Tolerates ```json fences and
    chatter around the object. Returns None if no valid object is found."""
    if not text:
        return None
    start = text.find("{")
    while start != -1:
        try:
            obj, _ = json.JSONDecoder().raw_decode(text[start:])
        except json.JSONDecodeError:
            start = text.find("{", start + 1)
            continue
        if isinstance(obj, dict) and "status" in obj:
            status = str(obj.get("status", "")).strip().lower()
            if status not in ("answered", "abstained"):
                return None
            cites = []
            for c in obj.get("citations") or []:
                try:
                    cites.append(int(c))
                except (TypeError, ValueError):
                    pass
            return ParsedOutput(
                status=status,
                answer=str(obj.get("answer") or "").strip(),
                declared_citations=cites,
                reason=str(obj.get("reason") or "").strip(),
            )
        start = text.find("{", start + 1)
    return None


@dataclass
class CitationCheck:
    valid: List[int] = field(default_factory=list)      # sorted, within 1..n
    invalid: List[int] = field(default_factory=list)    # referenced but not in context
    cleaned_answer: str = ""                            # answer with invalid [n] markers removed


def check_citations(answer: str, declared: Sequence[int], n_excerpts: int) -> CitationCheck:
    """Combine the declared citation list with the inline [n] markers and keep
    only numbers that really exist in the context we sent."""
    inline = {int(m) for m in _CITE.findall(answer)}
    referenced = set(declared) | inline
    valid = sorted(i for i in referenced if 1 <= i <= n_excerpts)
    invalid = sorted(i for i in referenced if not 1 <= i <= n_excerpts)
    cleaned = answer
    for bad in invalid:
        cleaned = cleaned.replace(f"[{bad}]", "")
    return CitationCheck(valid, invalid, re.sub(r"[ \t]{2,}", " ", cleaned).strip())


def support_ratio(answer: str, cited_texts: Sequence[str]) -> Optional[float]:
    """Cheap lexical groundedness signal: share of the answer's content words
    that also appear in the cited excerpts (0..1).

    * Diagnostic only by default (the gate is off unless min_support_ratio > 0).
    * Returns None when it cannot be computed (non-Latin answer, e.g. Arabic,
      or too few content words) so callers never penalise those answers.
    """
    text = _CITE.sub(" ", answer).lower()
    ascii_letters = sum(ch.isascii() and ch.isalpha() for ch in text)
    all_letters = sum(ch.isalpha() for ch in text)
    if all_letters == 0 or ascii_letters / all_letters < 0.8:
        return None
    words = {w for w in _WORD.findall(text) if w not in _STOP}
    if len(words) < 4:
        return None
    haystack = " ".join(cited_texts).lower()
    hay_words = set(_WORD.findall(haystack))
    hits = sum(1 for w in words if w in hay_words or w.rstrip("s") in hay_words)
    return hits / len(words)
