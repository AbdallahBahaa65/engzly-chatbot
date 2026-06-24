"""Semantic retrieval over the Engzly knowledge base.

Encodes every Q&A pair with a sentence-transformer and serves nearest-neighbor
lookups by cosine similarity. Returns top-k entries with similarity scores so
the chatbot layer can decide how confident the answer is.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


class EngzlyKnowledgeBase:
    def __init__(self, kb_path: Path | str, embedder: SentenceTransformer) -> None:
        self.path = Path(kb_path)
        self.embedder = embedder
        with self.path.open("r", encoding="utf-8") as f:
            self.entries: list[dict] = json.load(f)
        # Index over question + answer for richer retrieval.
        corpus = [f"{e['question']} {e['answer']}" for e in self.entries]
        self._embeds = self.embedder.encode(corpus, normalize_embeddings=True)

    def search(self, query: str, top_k: int = 3) -> list[dict]:
        if not query.strip():
            return []
        q = self.embedder.encode([query], normalize_embeddings=True)
        sims = cosine_similarity(q, self._embeds)[0]
        idx = np.argsort(-sims)[:top_k]
        return [
            {**self.entries[i], "score": float(sims[i])}
            for i in idx
        ]

    def topics(self) -> list[str]:
        return sorted({e["topic"] for e in self.entries})