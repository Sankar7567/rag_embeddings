#!/usr/bin/env python3
"""Interactive command line for chatting with a local document collection."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from src.embeddings import DeterministicHashEmbedder, SentenceTransformerEmbedder
from src.rag_pipeline import RAGAnswer, RAGGenerator, RAGPipeline


def load_environment() -> None:
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass


def make_pipeline(args) -> RAGPipeline:
    embedder = SentenceTransformerEmbedder() if args.embedder == "sbert" else DeterministicHashEmbedder()
    generator = RAGGenerator(args.backend)
    pipeline = RAGPipeline(
        embedder=embedder,
        generator=generator,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        min_similarity_threshold=args.threshold,
    )
    chunks = pipeline.ingest(args.docs)
    if not chunks:
        raise RuntimeError(f"No readable document text found under {args.docs}")
    return pipeline


def print_sources(answer: RAGAnswer) -> None:
    for position, result in enumerate(answer.sources, start=1):
        page = f", page {result.chunk.page_number}" if result.chunk.page_number is not None else ""
        print(f"[{position}] {result.chunk.source}{page} | score={result.score:.3f} | dense={result.dense_score:.3f}")


def run_repl(pipeline: RAGPipeline, top_k: int) -> None:
    print("Ask questions about your documents. Commands: /sources, /chunks <question>, /compare <question>, /ingest <path>, /exit")
    while True:
        try:
            line = input("\nrag> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue
        if line in {"/exit", "/quit"}:
            break
        if line == "/sources":
            for source, count in pipeline.source_summary():
                print(f"{source}: {count} chunks")
            continue
        if line.startswith("/ingest "):
            path = line[len("/ingest "):].strip().strip('"')
            try:
                chunks = pipeline.ingest(Path(path))
                print(f"Indexed {len(chunks)} chunks from {path}.")
            except (OSError, ValueError, RuntimeError) as exc:
                print(f"Could not ingest {path}: {exc}")
            continue
        if line.startswith("/chunks "):
            question = line[len("/chunks "):].strip()
            results = pipeline.retrieve(question, top_k=top_k)
            if not results:
                print("No chunks passed the similarity threshold.")
            for position, result in enumerate(results, start=1):
                print(f"[{position}] score={result.score:.3f} dense={result.dense_score:.3f} lexical={result.lexical_score:.3f}")
                print(f"    {result.chunk.source}: {result.chunk.text.strip()}")
            continue
        if line.startswith("/compare "):
            question = line[len("/compare "):].strip()
            comparison = pipeline.compare_with_without_rag(question, top_k)
            answer = comparison["with_rag"]
            print("\nWITHOUT RAG\n" + str(comparison["without_rag"]))
            print("\nWITH RAG\n" + answer.answer)
            print_sources(answer)
            continue
        answer = pipeline.answer(line, top_k)
        print(answer.answer)
        if answer.sources:
            print_sources(answer)


def main() -> int:
    parser = argparse.ArgumentParser(description="Chat with your PDF, Markdown, and text documents.")
    parser.add_argument("--docs", default="sample_docs", help="File or directory to index (default: sample_docs)")
    parser.add_argument("--backend", choices=RAGGenerator.MODELS, default="mock")
    parser.add_argument("--embedder", choices=("hash", "sbert"), default="hash")
    parser.add_argument("--chunk-size", type=int, default=450)
    parser.add_argument("--chunk-overlap", type=int, default=80)
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--threshold", type=float, default=0.25)
    args = parser.parse_args()
    load_environment()
    try:
        pipeline = make_pipeline(args)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    print(f"Indexed {pipeline.vector_store.count} chunks from {len(pipeline.source_summary())} documents using {args.embedder} embeddings.")
    run_repl(pipeline, args.top_k)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
