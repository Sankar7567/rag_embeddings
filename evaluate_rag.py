#!/usr/bin/env python3
"""Small reproducible retrieval benchmark over the bundled sample corpus."""

from __future__ import annotations

import time
from pathlib import Path

from src.chunker import RecursiveTextChunker
from src.document_loader import DocumentLoader
from src.embeddings import DeterministicHashEmbedder
from src.retriever import HybridRetriever
from src.vector_store import FAISSVectorStore


QUESTIONS = [
    ("What is the dimensionality of the recommended MiniLM embeddings?", "384-dimensional"),
    ("How does unit normalization make inner product useful?", "cosine similarity"),
    ("What is the complexity of full self-attention?", "O(n^2)"),
    ("What does a decoder causal mask prevent?", "future tokens"),
    ("How many replicas are needed to commit a Raft log entry?", "majority quorum"),
    ("What does a Raft server do when it observes a higher term?", "steps down"),
    ("What are leader heartbeats in Raft?", "AppendEntries messages"),
    ("What title is used for Codomax Module 04?", "RAG, Embeddings & Vector Databases"),
]


def reciprocal_rank(results, answer_phrase: str, k: int) -> float:
    needle = answer_phrase.casefold()
    for rank, result in enumerate(results[:k], start=1):
        if needle in result.chunk.text.casefold():
            return 1.0 / rank
    return 0.0


def run_benchmark() -> list[dict[str, float | int | str]]:
    root = Path(__file__).resolve().parent
    pages = DocumentLoader().load_path(root / "sample_docs")
    embedder = DeterministicHashEmbedder()
    rows = []
    for chunk_size in (250, 450, 800):
        chunks = RecursiveTextChunker(chunk_size, min(80, chunk_size // 4)).split_documents(pages)
        vectors = embedder.embed_documents([chunk.text for chunk in chunks])
        store = FAISSVectorStore(embedder.dimension)
        store.add_chunks(chunks, vectors)
        retriever = HybridRetriever(store, alpha=0.75, min_similarity_threshold=0.0)
        for mode in ("Dense-Only Cosine", "Hybrid Dense + Lexical"):
            reciprocal_ranks = []
            recall_hits = 0
            elapsed_ms = []
            for question, answer_phrase in QUESTIONS:
                query_vector = embedder.embed_query(question)
                start = time.perf_counter()
                if mode == "Dense-Only Cosine":
                    results = retriever.retrieve_dense(query_vector, top_k=3)
                else:
                    results = retriever.retrieve(question, query_vector, top_k=3)
                elapsed_ms.append((time.perf_counter() - start) * 1000)
                rank = reciprocal_rank(results, answer_phrase, 3)
                reciprocal_ranks.append(rank)
                recall_hits += rank > 0
            rows.append({
                "chunk_size": chunk_size,
                "mode": mode,
                "recall_at_3": recall_hits / len(QUESTIONS),
                "mrr_at_3": sum(reciprocal_ranks) / len(QUESTIONS),
                "avg_ms": sum(elapsed_ms) / len(elapsed_ms),
            })
    return rows


def main() -> int:
    rows = run_benchmark()
    print("| Chunk size | Retrieval mode | Recall@3 | MRR@3 | Avg_Retrieval_ms |")
    print("|---:|---|---:|---:|---:|")
    for row in rows:
        print(f"| {row['chunk_size']} | {row['mode']} | {row['recall_at_3']:.3f} | {row['mrr_at_3']:.3f} | {row['avg_ms']:.3f} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
