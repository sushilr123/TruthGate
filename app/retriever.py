from __future__ import annotations

import os
import re
import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import chromadb
import numpy as np
from sentence_transformers import SentenceTransformer


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


@dataclass
class RetrievedChunk:
    chunk_id: str
    title: str
    section: str
    url: str
    text: str
    retrieval_score: float = 0.0
    rerank_score: float = 0.0
    metadata: dict[str, str] = field(default_factory=dict)


class ChromaRetriever:
    def __init__(
        self,
        persist_directory: str | Path | None = None,
        embedding_model: str | None = None,
        collection_name: str = "truthgate",
    ) -> None:
        self.persist_directory = Path(persist_directory or os.getenv("CHROMA_PATH", "data/chroma_db"))
        self.persist_directory.mkdir(parents=True, exist_ok=True)
        self.embedding_model_name = embedding_model or os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
        self.collection_name = collection_name
        self._model: SentenceTransformer | None = None
        self._model_failed: bool = False
        self._fallback_embedding_dim = 256
        self._client = chromadb.PersistentClient(path=str(self.persist_directory))
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    @property
    def model(self) -> SentenceTransformer:
        if self._model is None and not self._model_failed:
            try:
                self._model = SentenceTransformer(self.embedding_model_name)
            except Exception:
                self._model_failed = True
                self._model = None
        return self._model

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if self.model is not None:
            vectors = self.model.encode(list(texts), normalize_embeddings=True)
            return np.asarray(vectors, dtype=np.float32).tolist()
        return [self._fallback_embed(text) for text in texts]

    def _fallback_embed(self, text: str) -> list[float]:
        vector = np.zeros(self._fallback_embedding_dim, dtype=np.float32)
        tokens = re.findall(r"[a-zA-Z0-9_.-]+", text.lower())
        for token in tokens:
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "little") % self._fallback_embedding_dim
            vector[index] += 1.0
        norm = float(np.linalg.norm(vector))
        if norm > 0:
            vector /= norm
        return vector.tolist()

    def add_documents(self, chunks: Sequence[dict[str, str]]) -> None:
        if not chunks:
            return
        documents = [_normalize_text(chunk["text"]) for chunk in chunks]
        ids = [chunk["chunk_id"] for chunk in chunks]
        metadatas = [
            {
                "title": chunk.get("title", ""),
                "section": chunk.get("section", ""),
                "url": chunk.get("url", ""),
            }
            for chunk in chunks
        ]
        embeddings = self.embed(documents)
        self._collection.upsert(ids=ids, documents=documents, metadatas=metadatas, embeddings=embeddings)

    def retrieve(self, question: str, top_k: int = 15) -> list[RetrievedChunk]:
        question_vector = self.embed([question])[0]
        result = self._collection.query(
            query_embeddings=[question_vector],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )
        chunks: list[RetrievedChunk] = []
        distances = result.get("distances", [[]])[0]
        documents = result.get("documents", [[]])[0]
        metadatas = result.get("metadatas", [[]])[0]
        ids = result.get("ids", [[]])[0]
        for index, chunk_id in enumerate(ids):
            distance = distances[index] if index < len(distances) else 1.0
            score = max(0.0, 1.0 - float(distance))
            metadata = metadatas[index] if index < len(metadatas) else {}
            chunks.append(
                RetrievedChunk(
                    chunk_id=chunk_id,
                    title=metadata.get("title", ""),
                    section=metadata.get("section", ""),
                    url=metadata.get("url", ""),
                    text=documents[index] if index < len(documents) else "",
                    retrieval_score=score,
                    metadata=dict(metadata),
                )
            )
        return chunks

    def count(self) -> int:
        return int(self._collection.count())


def make_retriever() -> ChromaRetriever:
    return ChromaRetriever()


def extract_keywords(text: str) -> list[str]:
    stopwords = {
        "the",
        "a",
        "an",
        "and",
        "or",
        "to",
        "of",
        "in",
        "on",
        "for",
        "with",
        "how",
        "what",
        "why",
        "is",
        "are",
        "do",
        "does",
        "did",
        "can",
        "could",
        "should",
        "would",
        "you",
        "i",
        "it",
        "this",
        "that",
    }
    words = re.findall(r"[a-zA-Z0-9_.-]+", text.lower())
    return [word for word in words if word not in stopwords and len(word) > 2]


def keyword_coverage(question: str, context: str) -> float:
    keywords = extract_keywords(question)
    if not keywords:
        return 0.0
    context_lower = context.lower()
    matched = sum(1 for keyword in keywords if keyword in context_lower)
    return matched / len(keywords)
