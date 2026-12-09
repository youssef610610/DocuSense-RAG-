"""Pick the retrieval-score threshold for the abstention pre-gate from data."""
from __future__ import annotations

from typing import Dict, Sequence


def best_threshold(in_scope: Sequence[float], out_of_scope: Sequence[float]) -> Dict[str, float]:
    """Sweep candidate thresholds over top-1 scores.

    A question is *kept* (sent to the LLM) when score >= threshold.
    Maximises balanced accuracy = (share of in-scope kept + share of out-of-scope blocked) / 2.
    Ties are broken toward the LOWER threshold (the pre-gate should be conservative:
    the LLM and citation checks still guard the answer, while a too-high gate
    silently loses answerable questions).
    """
    if not in_scope or not out_of_scope:
        raise ValueError("Need scores for both in-scope and out-of-scope questions.")
    candidates = sorted(set(in_scope) | set(out_of_scope))
    best = None
    for t in candidates:
        kept = sum(s >= t for s in in_scope) / len(in_scope)
        blocked = sum(s < t for s in out_of_scope) / len(out_of_scope)
        bal = (kept + blocked) / 2
        if best is None or bal > best["balanced_accuracy"] + 1e-12:
            best = {"threshold": t, "in_scope_kept": kept, "out_of_scope_blocked": blocked,
                    "balanced_accuracy": bal}
    return best
