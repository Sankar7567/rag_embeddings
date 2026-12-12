"""Dense retrieval with an IDF-weighted lexical reranking pass."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

import numpy as np

from .chunker import TextChunk
from .vector_store import FAISSVectorStore

_STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "does", "for", "from",
    "how", "i", "in", "is", "it", "of", "on", "or", "the", "to", "was", "what", "when",
    "where", "which", "who", "why", "with",
}


def tokenize(text: str) -> list[str]:
    tokens = []
    for token in re.findall(r"[a-z0-9]+", text.casefold()):
        if token in _STOP_WORDS:
            continue
        if token in {"dimensionality", "dimensional", "dimensions"}:
            token = "dimension"
        elif len(token) > 4 and token.endswith("ies"):
            token = token[:-3] + "y"
        elif len(token) > 4 and token.endswith("s") and not token.endswith("ss"):
            token = token[:-1]
        tokens.append(token)
    return tokens


@dataclass(frozen=True)
class RetrievalResult:
    chunk: TextChunk
    score: float
    dense_score: float
    lexical_score: float


class HybridRetriever:
    def __init__(self, vector_store: FAISSVectorStore, alpha: float = 0.75, min_similarity_threshold: float = 0.25):
        if not 0 <= alpha <= 1:
            raise ValueError("alpha must be between 0 and 1")
        self.vector_store = vector_store
        self.alpha = alpha
        self.min_similarity_threshold = min_similarity_threshold

    def _lexical_scores(self, query: str, chunks: list[TextChunk]) -> list[float]:
        terms = set(tokenize(query))
        if not terms or not chunks:
            return [0.0] * len(chunks)
        document_tokens = [Counter(tokenize(chunk.text)) for chunk in chunks]
        document_frequency = {term: sum(term in counts for counts in document_tokens) for term in terms}
        idf = {term: math.log(1.0 + (len(chunks) - df + 0.5) / (df + 0.5)) for term, df in document_frequency.items()}
        query_weight = sum(idf.values()) or 1.0
        values = []
        for counts in document_tokens:
            # Saturating term frequency avoids rewarding repeated keywords indefinitely.
            overlap = sum(idf[term] * (2.2 * counts[term] / (1.2 + counts[term])) for term in terms)
            values.append(float(overlap / query_weight))
        return values

    def retrieve(self, query: str, query_embedding: np.ndarray, top_k: int = 4, source_filter: str | None = None) -> list[RetrievalResult]:
        if top_k <= 0:
            return []
        candidates = self.vector_store.search(query_embedding, top_k=top_k * 3, source_filter=source_filter)
        lexical = self._lexical_scores(query, [candidate.chunk for candidate in candidates])
        ranked = [
            RetrievalResult(
                candidate.chunk,
                self.alpha * candidate.score + (1 - self.alpha) * lexical_score,
                candidate.score,
                lexical_score,
            )
            for candidate, lexical_score in zip(candidates, lexical)
        ]
        ranked.sort(key=lambda item: (-item.score, -item.dense_score, item.chunk.chunk_id))
        thresholded = [item for item in ranked if item.score >= self.min_similarity_threshold]
        return thresholded[:top_k]

    def retrieve_dense(self, query_embedding: np.ndarray, top_k: int = 4, source_filter: str | None = None) -> list[RetrievalResult]:
        dense = self.vector_store.search(query_embedding, top_k=top_k, source_filter=source_filter)
        return [RetrievalResult(item.chunk, item.score, item.score, 0.0) for item in dense]
