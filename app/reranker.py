from __future__ import annotations

import os
import re
from functools import lru_cache
from math import exp
from typing import Sequence

from sentence_transformers import CrossEncoder

from app.retriever import RetrievedChunk


def _sigmoid(value: float) -> float:
    return 1.0 / (1.0 + exp(-value))


@lru_cache(maxsize=1)
def get_reranker() -> CrossEncoder:
    model_name = os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
    try:
        return CrossEncoder(model_name)
    except Exception:
        return None


class Reranker:
    def __init__(self) -> None:
        self.model = get_reranker()

    def rerank(self, question: str, chunks: Sequence[RetrievedChunk], top_k: int = 5) -> list[RetrievedChunk]:
        if not chunks:
            return []
        ranked: list[RetrievedChunk] = []
        if self.model is not None:
            pairs = [(question, chunk.text) for chunk in chunks]
            raw_scores = self.model.predict(pairs)
            for chunk, score in zip(chunks, raw_scores):
                chunk.rerank_score = float(_sigmoid(float(score)))
                ranked.append(chunk)
        else:
            question_terms = set(re.findall(r"[a-zA-Z0-9_.-]+", question.lower()))
            for chunk in chunks:
                chunk_terms = set(re.findall(r"[a-zA-Z0-9_.-]+", chunk.text.lower()))
                overlap = len(question_terms & chunk_terms)
                union = len(question_terms | chunk_terms) or 1
                chunk.rerank_score = overlap / union
                ranked.append(chunk)
        ranked.sort(key=lambda item: item.rerank_score, reverse=True)
        return ranked[:top_k]


def make_reranker() -> Reranker:
    return Reranker()
