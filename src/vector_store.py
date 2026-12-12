"""Exact inner-product vector search with a JSON provenance sidecar."""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .chunker import TextChunk

try:
    import faiss  # type: ignore
except ImportError:  # Offline test/demo fallback; installs use native FAISS.
    faiss = None


@dataclass(frozen=True)
class VectorSearchResult:
    chunk: TextChunk
    score: float


class _NumpyFlatIP:
    """Small exact IndexFlatIP-compatible fallback for dependency-light demos."""

    def __init__(self, dimension: int):
        self.d = dimension
        self.vectors = np.empty((0, dimension), dtype=np.float32)

    @property
    def ntotal(self) -> int:
        return int(self.vectors.shape[0])

    def add(self, vectors: np.ndarray) -> None:
        values = np.asarray(vectors, dtype=np.float32).reshape(-1, self.d)
        self.vectors = np.concatenate((self.vectors, values), axis=0)

    def search(self, query: np.ndarray, k: int):
        scores = np.asarray(query, dtype=np.float32).reshape(-1, self.d) @ self.vectors.T
        all_scores = np.full((scores.shape[0], k), -np.inf, dtype=np.float32)
        all_indices = np.full((scores.shape[0], k), -1, dtype=np.int64)
        for row, values in enumerate(scores):
            order = np.argsort(-values, kind="stable")[: min(k, len(values))]
            all_scores[row, : len(order)] = values[order]
            all_indices[row, : len(order)] = order
        return all_scores, all_indices


class FAISSVectorStore:
    """A normalized IndexFlatIP store whose rows align with metadata entries."""

    def __init__(self, dimension: int):
        if dimension < 1:
            raise ValueError("dimension must be positive")
        self.dimension = dimension
        self.index = faiss.IndexFlatIP(dimension) if faiss is not None else _NumpyFlatIP(dimension)
        self.metadata: list[TextChunk] = []

    @property
    def count(self) -> int:
        return len(self.metadata)

    def add_chunks(self, chunks: list[TextChunk], embeddings: np.ndarray) -> None:
        vectors = np.asarray(embeddings, dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape != (len(chunks), self.dimension):
            raise ValueError(f"Expected embeddings with shape ({len(chunks)}, {self.dimension})")
        if not chunks:
            return
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        vectors = np.divide(vectors, norms, out=np.zeros_like(vectors), where=norms != 0)
        self.index.add(np.ascontiguousarray(vectors, dtype=np.float32))
        self.metadata.extend(chunks)

    def search(self, query_embedding: np.ndarray, top_k: int = 4, source_filter: str | None = None) -> list[VectorSearchResult]:
        if top_k <= 0 or not self.metadata:
            return []
        query = np.asarray(query_embedding, dtype=np.float32).reshape(1, -1)
        if query.shape[1] != self.dimension:
            raise ValueError(f"Expected query embedding dimension {self.dimension}, got {query.shape[1]}")
        norm = float(np.linalg.norm(query))
        if norm:
            query = query / norm
        # Search all rows so source filtering cannot hide a matching lower-ranked row.
        scores, indices = self.index.search(np.ascontiguousarray(query), len(self.metadata))
        results = []
        for score, index in zip(scores[0], indices[0]):
            if index < 0:
                continue
            chunk = self.metadata[int(index)]
            if source_filter is not None and source_filter not in chunk.source:
                continue
            results.append(VectorSearchResult(chunk, float(score)))
            if len(results) >= top_k:
                break
        return results

    @staticmethod
    def _chunk_from_dict(row: dict) -> TextChunk:
        return TextChunk(**row)

    def save(self, directory: str | Path) -> None:
        target = Path(directory)
        target.mkdir(parents=True, exist_ok=True)
        index_path = target / "index.faiss"
        metadata_path = target / "metadata.json"
        with tempfile.NamedTemporaryFile(dir=target, delete=False) as handle:
            index_tmp = Path(handle.name)
        metadata_tmp = index_tmp.with_suffix(".json.tmp")
        try:
            if faiss is not None and not isinstance(self.index, _NumpyFlatIP):
                faiss.write_index(self.index, str(index_tmp))
                index_format = "faiss"
            else:
                with index_tmp.open("wb") as handle:
                    np.save(handle, self.index.vectors, allow_pickle=False)
                index_format = "numpy-flat-ip"
            payload = {
                "dimension": self.dimension,
                "count": len(self.metadata),
                "index_format": index_format,
                "chunks": [asdict(chunk) for chunk in self.metadata],
            }
            metadata_tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(index_tmp, index_path)
            os.replace(metadata_tmp, metadata_path)
        finally:
            index_tmp.unlink(missing_ok=True)
            metadata_tmp.unlink(missing_ok=True)

    @classmethod
    def load(cls, directory: str | Path) -> "FAISSVectorStore":
        target = Path(directory)
        metadata_path = target / "metadata.json"
        index_path = target / "index.faiss"
        payload = json.loads(metadata_path.read_text(encoding="utf-8"))
        dimension = int(payload["dimension"])
        if payload.get("index_format") == "faiss":
            if faiss is None:
                raise RuntimeError("This index was saved with FAISS; install faiss-cpu to load it.")
            store = cls(dimension)
            store.index = faiss.read_index(str(index_path))
        else:
            store = cls(dimension)
            with index_path.open("rb") as handle:
                vectors = np.load(handle, allow_pickle=False)
            if vectors.ndim != 2 or vectors.shape[1] != dimension:
                raise RuntimeError("Persisted vector index has an invalid dimension")
            store.index.add(np.ascontiguousarray(vectors, dtype=np.float32))
        store.metadata = [cls._chunk_from_dict(row) for row in payload["chunks"]]
        expected = int(payload.get("count", len(store.metadata)))
        if store.index.ntotal != len(store.metadata) or expected != len(store.metadata):
            raise RuntimeError(
                f"FAISS index/metadata row-count mismatch: index={store.index.ntotal}, "
                f"metadata={len(store.metadata)}, declared={expected}"
            )
        return store
