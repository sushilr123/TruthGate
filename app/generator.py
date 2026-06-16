from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Sequence

import requests

from app.retriever import RetrievedChunk
from app.truthgate import GateDecision


@dataclass
class GenerationResult:
    answer: str
    citations: list[dict[str, str]]
    cost: float = 0.0


class Generator:
    def __init__(self) -> None:
        self.ollama_host = os.getenv("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
        self.model = os.getenv("OLLAMA_MODEL", "mistral")

    def _build_prompt(self, question: str, chunks: Sequence[RetrievedChunk], decision: GateDecision) -> str:
        context_lines = []
        for index, chunk in enumerate(chunks[:5], start=1):
            context_lines.append(f"[{index}] {chunk.title} | {chunk.url}\n{chunk.text}")
        context = "\n\n".join(context_lines)
        return (
            "You are TruthGate. Answer only using the provided context. "
            "If the answer is not supported, say REFUSE and explain briefly.\n\n"
            f"Decision: {decision.action} | confidence={decision.confidence:.2f} | reason={decision.reason}\n\n"
            f"Question: {question}\n\nContext:\n{context}\n\nAnswer with concise markdown and cite the supporting sources."
        )

    def _ollama_generate(self, prompt: str) -> str | None:
        try:
            response = requests.post(
                f"{self.ollama_host}/api/generate",
                json={"model": self.model, "prompt": prompt, "stream": False},
                timeout=60,
            )
            response.raise_for_status()
            payload = response.json()
            return payload.get("response")
        except Exception:
            return None

    def generate(self, question: str, chunks: Sequence[RetrievedChunk], decision: GateDecision) -> GenerationResult:
        citations = [
            {"title": chunk.title, "url": chunk.url, "chunk_id": chunk.chunk_id}
            for chunk in chunks[:5]
            if chunk.url
        ]
        if decision.action != "answer":
            return GenerationResult(answer=f"REFUSE: {decision.reason}", citations=citations, cost=0.0)
        prompt = self._build_prompt(question, chunks, decision)
        answer = self._ollama_generate(prompt)
        if not answer:
            summary = " ".join(chunk.text[:240] for chunk in chunks[:3])
            answer = f"{summary.strip()}"
        return GenerationResult(answer=answer.strip(), citations=citations, cost=0.0)


def make_generator() -> Generator:
    return Generator()
