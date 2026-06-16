from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Sequence

from app.retriever import RetrievedChunk, keyword_coverage


@dataclass
class GateDecision:
    action: str
    confidence: float
    reason: str
    is_false_premise: bool
    citation_count: int
    coverage: float


class TruthGate:
    def __init__(self, threshold: float | None = None) -> None:
        self.threshold = threshold if threshold is not None else float(os.getenv("TRUTHGATE_THRESHOLD", "0.72"))

    def score(self, question: str, chunks: Sequence[RetrievedChunk]) -> tuple[float, float, float, int]:
        if not chunks:
            return 0.0, 0.0, 0.0, 0
        retrieval = max(chunk.retrieval_score for chunk in chunks)
        rerank = max(chunk.rerank_score for chunk in chunks)
        context = "\n".join(chunk.text for chunk in chunks[:5])
        coverage = keyword_coverage(question, context)
        citations = len({chunk.url for chunk in chunks if chunk.url})
        return retrieval, rerank, coverage, citations

    def decide(self, question: str, chunks: Sequence[RetrievedChunk]) -> GateDecision:
        retrieval, rerank, coverage, citations = self.score(question, chunks)
        confidence = (0.4 * retrieval) + (0.4 * rerank) + (0.2 * coverage)
        false_premise = coverage < 0.2 and confidence < self.threshold
        if citations < 2:
            reason = "insufficient citations"
            return GateDecision("refuse", confidence, reason, false_premise, citations, coverage)
        if false_premise:
            reason = "question appears to contain an unsupported premise"
            return GateDecision("refuse", confidence, reason, True, citations, coverage)
        if confidence < self.threshold:
            reason = "confidence below threshold"
            return GateDecision("refuse", confidence, reason, False, citations, coverage)
        return GateDecision("answer", confidence, "supported by retrieved context", False, citations, coverage)


def make_truthgate() -> TruthGate:
    return TruthGate()
