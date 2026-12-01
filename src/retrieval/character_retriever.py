"""Accent-insensitive character n-gram candidates for informal Vietnamese queries."""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from typing import Any

from .base import RetrievedChunk
from .sparse_retriever import SparseRetriever


def _normalized_terms(text: str) -> list[str]:
    value = unicodedata.normalize("NFD", str(text).lower().replace("\u0111", "d"))
    value = "".join(char for char in value if unicodedata.category(char) != "Mn")
    return re.findall(r"[a-z0-9]+", value)


def _character_ngrams(text: str) -> Counter[str]:
    terms: Counter[str] = Counter()
    for token in _normalized_terms(text):
        padded = f"^{token}$"
        size = min(3, len(padded))
        for index in range(max(1, len(padded) - size + 1)):
            terms[padded[index : index + size]] += 1
    return terms


class CharacterNgramRetriever:
    """Build an in-memory accent-folded candidate index from frozen BM25 chunks.

    This retriever only proposes candidates. The existing cross-encoder and
    evidence threshold still decide what may reach generation.
    """

    def __init__(self, source: SparseRetriever) -> None:
        self.chunks = source.chunks
        self.chunk_ids = source.chunk_ids
        self._terms = [_character_ngrams(str(chunk["text"])) for chunk in self.chunks]
        document_frequency: Counter[str] = Counter()
        for terms in self._terms:
            document_frequency.update(terms.keys())

        count = len(self._terms)
        self._idf = {
            term: math.log(1.0 + count / (1.0 + frequency))
            for term, frequency in document_frequency.items()
        }
        self._norms = [self._norm(terms) for terms in self._terms]

    def _norm(self, terms: Counter[str]) -> float:
        return math.sqrt(
            sum((frequency * self._idf.get(term, 0.0)) ** 2 for term, frequency in terms.items())
        ) or 1.0

    def retrieve(self, query: str, top_k: int) -> list[RetrievedChunk]:
        if not query or not query.strip():
            raise ValueError("query không được rỗng")
        if top_k <= 0:
            raise ValueError("top_k phải > 0")

        query_terms = _character_ngrams(query)
        query_norm = self._norm(query_terms)
        scores: list[float] = []
        for index, document_terms in enumerate(self._terms):
            dot = sum(
                query_frequency
                * document_terms.get(term, 0)
                * self._idf.get(term, 0.0) ** 2
                for term, query_frequency in query_terms.items()
            )
            scores.append(dot / (query_norm * self._norms[index]))

        ranked_indices = sorted(
            range(len(scores)),
            key=lambda index: (-scores[index], self.chunk_ids[index]),
        )[:top_k]
        results = []
        for index in ranked_indices:
            chunk: dict[str, Any] = self.chunks[index]
            results.append(
                RetrievedChunk(
                    chunk_id=self.chunk_ids[index],
                    text=str(chunk["text"]),
                    score=float(scores[index]),
                    source_type="character",
                    metadata=dict(chunk.get("metadata") or {}),
                )
            )
        return results
