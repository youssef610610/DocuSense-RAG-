"""AnswerGenerator - the single entry point used by the application.

    retriever.retrieve(question)  ->  abstention pre-gate  ->  context block
    -> LLM (RAG prompt)  ->  parse + citation validation  ->  abstention post-check
    -> AnswerResult

Usage
-----
    from rag_llm import AnswerGenerator, GenerationConfig
    gen = AnswerGenerator.from_env(retriever)      # retriever = Member 3's RAGRetriever
    result = gen.answer("What is a membership inference attack?")
    print(result.status, result.answer)
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

from .abstention import AbstainReason, AbstentionPolicy, abstain_message
from .config import GenerationConfig
from .context import build_context, pages_label
from .prompts import SYSTEM_PROMPT, build_user_prompt
from .providers import LLMProvider, create_provider
from .validation import check_citations, parse_model_output, support_ratio

ANSWERED = "answered"
ABSTAINED = "abstained"


@dataclass
class AnswerResult:
    question: str
    status: str                                   # "answered" | "abstained"
    answer: str
    abstain_reason: Optional[str] = None          # AbstainReason value when abstained
    model_reason: str = ""                        # the LLM's own explanation, if any
    citations: List[Dict[str, Any]] = field(default_factory=list)
    retrieved: List[Dict[str, Any]] = field(default_factory=list)   # compact, no text
    top_score: Optional[float] = None
    support_ratio: Optional[float] = None
    warnings: List[str] = field(default_factory=list)
    model: str = ""
    prompt_version: str = ""
    llm_called: bool = False
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    latency_s: float = 0.0

    @property
    def answered(self) -> bool:
        return self.status == ANSWERED

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _source(idx: int, chunk: Dict) -> Dict[str, Any]:
    return {
        "ref": idx,
        "chunk_id": chunk.get("chunk_id"),
        "document_name": chunk.get("document_name"),
        "start_page": chunk.get("start_page"),
        "end_page": chunk.get("end_page"),
        "pages": pages_label(chunk.get("start_page", 0), chunk.get("end_page", 0)),
        "score": round(float(chunk.get("score", 0.0)), 4),
    }


class AnswerGenerator:
    def __init__(self, retriever, provider: LLMProvider,
                 config: Optional[GenerationConfig] = None,
                 policy: Optional[AbstentionPolicy] = None):
        self.retriever = retriever
        self.provider = provider
        self.cfg = config or GenerationConfig()
        self.policy = policy or AbstentionPolicy(self.cfg.min_top_score,
                                                 self.cfg.min_support_ratio)
        self._last_llm_call = None   # monotonic time of the previous LLM call

    @classmethod
    def from_env(cls, retriever) -> "AnswerGenerator":
        cfg = GenerationConfig.from_env()
        return cls(retriever, create_provider(cfg), cfg)

    def _respect_rate_limit(self) -> None:
        """Sleep just enough so consecutive LLM calls are >= request_delay_s apart."""
        delay = self.cfg.request_delay_s
        if delay > 0 and self._last_llm_call is not None:
            wait = delay - (time.monotonic() - self._last_llm_call)
            if wait > 0:
                time.sleep(wait)
        self._last_llm_call = time.monotonic()

    # ------------------------------------------------------------------ core
    def answer(self, question: str, top_k: Optional[int] = None) -> AnswerResult:
        t0 = time.perf_counter()
        if not question or not question.strip():
            raise ValueError("Question cannot be empty.")
        question = question.strip()
        cfg = self.cfg

        chunks = self.retriever.retrieve(question, top_k=top_k or cfg.top_k,
                                         exclude_references=True)
        base = dict(question=question, model=self.provider.model,
                    prompt_version=cfg.prompt_version)
        top_score = max((float(c.get("score", 0.0)) for c in chunks), default=None)

        def abstain(reason: AbstainReason, *, model_reason: str = "", answer: str = "",
                    used=None, **extra) -> AnswerResult:
            res = AnswerResult(
                status=ABSTAINED,
                answer=answer or abstain_message(question),
                abstain_reason=reason.value,
                model_reason=model_reason,
                retrieved=[_source(i + 1, c) for i, c in enumerate(used if used is not None else chunks)],
                top_score=top_score,
                latency_s=round(time.perf_counter() - t0, 3),
                **base, **extra,
            )
            return res

        # Layer 1: pre-gate (no LLM call, no cost)
        reason = self.policy.pre_check(chunks)
        if reason is not None:
            return abstain(reason)

        context, used = build_context(chunks, cfg.max_context_chars)
        if not used:
            return abstain(AbstainReason.NO_CONTEXT)

        self._respect_rate_limit()
        resp = self.provider.complete(
            SYSTEM_PROMPT, build_user_prompt(question, context),
            max_tokens=cfg.max_output_tokens, temperature=cfg.temperature,
        )
        usage = dict(llm_called=True, input_tokens=resp.input_tokens,
                     output_tokens=resp.output_tokens)

        parsed = parse_model_output(resp.text)
        if parsed is None:
            return abstain(AbstainReason.INVALID_MODEL_OUTPUT, used=used, **usage)

        # Layer 2: the model itself abstained
        if parsed.status == ABSTAINED:
            return abstain(AbstainReason.MODEL_ABSTAINED, model_reason=parsed.reason,
                           answer=parsed.answer, used=used, **usage)

        # Layers 3-4: never trust an "answered" reply without evidence
        check = check_citations(parsed.answer, parsed.declared_citations, len(used))
        cited_texts = [used[i - 1].get("text", "") for i in check.valid]
        support = support_ratio(check.cleaned_answer, cited_texts)
        reason = self.policy.post_check(answer=check.cleaned_answer,
                                        n_valid_citations=len(check.valid),
                                        support=support)
        if reason is not None:
            return abstain(reason, used=used, support_ratio=support, **usage)

        warnings = []
        if check.invalid:
            warnings.append(f"removed citations to non-existent excerpts: {check.invalid}")

        return AnswerResult(
            status=ANSWERED,
            answer=check.cleaned_answer,
            citations=[_source(i, used[i - 1]) for i in check.valid],
            retrieved=[_source(i + 1, c) for i, c in enumerate(used)],
            top_score=top_score,
            support_ratio=None if support is None else round(support, 3),
            warnings=warnings,
            latency_s=round(time.perf_counter() - t0, 3),
            **base, **usage,
        )
