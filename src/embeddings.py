"""Normalized dense embedding implementations for online and offline use."""

from __future__ import annotations

import hashlib
import re
from abc import ABC, abstractmethod
from collections.abc import Sequence

import numpy as np

_STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "does", "for", "from",
    "how", "i", "in", "is", "it", "of", "on", "or", "the", "to", "was", "what", "when",
    "where", "which", "who", "why", "with",
}


def _normalize(matrix: np.ndarray) -> np.ndarray:
    values = np.asarray(matrix, dtype=np.float32)
    if values.ndim == 1:
        values = values.reshape(1, -1)
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    return np.divide(values, norms, out=np.zeros_like(values), where=norms != 0).astype(np.float32)


class BaseEmbedder(ABC):
    dimension: int

    @abstractmethod
    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        raise NotImplementedError

    def embed_query(self, query: str) -> np.ndarray:
        return self.embed_documents([query])[0]


class SentenceTransformerEmbedder(BaseEmbedder):
    """Lazy wrapper for the 384-dimensional MiniLM sentence transformer."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.model_name = model_name
        self.dimension = 384
        self._model = None

    def _get_model(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise RuntimeError("Install sentence-transformers to use the sbert embedder.") from exc
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self.dimension), dtype=np.float32)
        vectors = self._get_model().encode(
            list(texts), convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False
        )
        result = _normalize(np.asarray(vectors, dtype=np.float32))
        self.dimension = int(result.shape[1])
        return result


class DeterministicHashEmbedder(BaseEmbedder):
    """Fast deterministic character/word n-gram vectors for offline demos."""

    def __init__(self, dim: int = 384):
        if dim < 8:
            raise ValueError("dim must be at least 8")
        self.dimension = dim

    def _features(self, text: str) -> list[tuple[str, float]]:
        normalized = text.casefold()
        raw_tokens = re.findall(r"[a-z0-9]+", normalized)
        tokens = [_canonical_token(token) for token in raw_tokens if token not in _STOP_WORDS]
        features: list[tuple[str, float]] = [(f"w:{token}", 1.0) for token in tokens]
        for token in tokens:
            padded = f"^{token}$"
            for width in (3, 4, 5):
                features.extend((f"c:{padded[i:i + width]}", 0.35 / width) for i in range(max(0, len(padded) - width + 1)))
        for left, right in zip(tokens, tokens[1:]):
            features.append((f"b:{left}_{right}", 0.5))
        return features

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        vectors = np.zeros((len(texts), self.dimension), dtype=np.float32)
        for row, text in enumerate(texts):
            for feature, weight in self._features(text):
                digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
                number = int.from_bytes(digest, "little")
                column = number % self.dimension
                sign = 1.0 if (number >> 32) & 1 else -1.0
                vectors[row, column] += sign * weight
        return _normalize(vectors)


def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    a = np.asarray(vec_a, dtype=np.float32).reshape(-1)
    b = np.asarray(vec_b, dtype=np.float32).reshape(-1)
    if a.shape != b.shape:
        raise ValueError("Vectors must have the same shape")
    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denominator == 0:
        return 0.0
    return float(np.dot(a, b) / denominator)


def _canonical_token(token: str) -> str:
    if token in {"dimensionality", "dimensional", "dimensions"}:
        return "dimension"
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 4 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token
