"""End-to-end document ingestion, retrieval, and grounded answer generation."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .chunker import RecursiveTextChunker, TextChunk
from .document_loader import DocumentLoader
from .embeddings import BaseEmbedder, DeterministicHashEmbedder, SentenceTransformerEmbedder
from .retriever import HybridRetriever, RetrievalResult
from .vector_store import FAISSVectorStore

ABSTENTION = "Insufficient information in the indexed documents to answer this question."


class RAGGenerator:
    """One interface for Groq, Gemini, Ollama, and deterministic mock output."""

    MODELS = {
        "groq": "llama-3.1-8b-instant",
        "gemini": "gemini-2.5-flash",
        "ollama": "qwen3:8b",
        "mock": "mock-grounded",
    }

    def __init__(self, backend: str = "mock", model: str | None = None):
        if backend not in self.MODELS:
            raise ValueError(f"Unknown backend {backend!r}. Choose from: {', '.join(self.MODELS)}")
        self.backend = backend
        self.model = model or self.MODELS[backend]

    @staticmethod
    def _context(results: list[RetrievalResult]) -> str:
        blocks = []
        for number, result in enumerate(results, start=1):
            page = f", page {result.chunk.page_number}" if result.chunk.page_number is not None else ""
            blocks.append(f"[{number}] Source: {result.chunk.source}{page}\n{result.chunk.text}")
        return "\n\n".join(blocks)

    def _mock_answer(self, question: str, context: str, results: list[RetrievalResult]) -> str:
        if not results:
            return ABSTENTION
        from .retriever import tokenize
        question_terms = set(tokenize(question))
        context_terms = set(tokenize(" ".join(result.chunk.text for result in results)))
        if not question_terms or len(question_terms & context_terms) / len(question_terms) < 0.25:
            return ABSTENTION
        # Keep mock behavior auditable: it quotes a short passage and always cites its block.
        selected = results[0]
        text = " ".join(selected.chunk.text.split())
        excerpt = text[:420].rstrip()
        if len(text) > 420:
            excerpt += "…"
        page = f", page {selected.chunk.page_number}" if selected.chunk.page_number is not None else ""
        return f"The indexed documents state: “{excerpt}” [{1}] (source: {selected.chunk.source}{page})."

    def generate(self, question: str, results: list[RetrievalResult]) -> str:
        context = self._context(results)
        if self.backend == "mock":
            return self._mock_answer(question, context, results)
        if not results:
            return ABSTENTION
        prompt = (
            "Answer the question strictly using only the numbered context blocks below. "
            "Do not add outside facts. Cite every factual claim inline with its block number, "
            "for example [1]. If the context does not contain the answer, reply exactly: "
            f"{ABSTENTION}\n\nQuestion: {question}\n\nContext:\n{context}"
        )
        if self.backend == "groq":
            api_key = os.getenv("GROQ_API_KEY")
            if not api_key:
                raise RuntimeError("Set GROQ_API_KEY to use the Groq backend.")
            try:
                from groq import Groq
            except ImportError as exc:
                raise RuntimeError("Install groq to use the Groq backend.") from exc
            client = Groq(api_key=api_key)
            response = client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
            )
            return response.choices[0].message.content or ABSTENTION
        if self.backend == "gemini":
            api_key = os.getenv("GEMINI_API_KEY")
            if not api_key:
                raise RuntimeError("Set GEMINI_API_KEY to use the Gemini backend.")
            try:
                from google import genai
            except ImportError as exc:
                raise RuntimeError("Install google-genai to use the Gemini backend.") from exc
            client = genai.Client(api_key=api_key)
            response = client.models.generate_content(model=self.model, contents=prompt)
            return response.text or ABSTENTION
        return self._ollama(prompt)

    def _ollama(self, prompt: str) -> str:
        base = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
        request = urllib.request.Request(
            f"{base}/api/generate",
            data=json.dumps({"model": self.model, "prompt": prompt, "stream": False, "options": {"temperature": 0}}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError) as exc:
            raise RuntimeError(f"Could not reach Ollama at {base}: {exc}") from exc
        return str(payload.get("response", "")).strip() or ABSTENTION

    def generate_without_context(self, question: str) -> str:
        if self.backend == "mock":
            return "Without retrieval, the model has no access to this repository’s private source documents, so a specific answer would be an unverified guess."
        bare_prompt = (
            "Answer from your general model knowledge. Do not claim to have read private documents. "
            f"Question: {question}"
        )
        if self.backend == "ollama":
            return self._ollama(bare_prompt)
        return self.generate(question, []) if self.backend == "mock" else self._generate_bare_hosted(bare_prompt)

    def _generate_bare_hosted(self, prompt: str) -> str:
        if self.backend == "groq":
            api_key = os.getenv("GROQ_API_KEY")
            if not api_key:
                raise RuntimeError("Set GROQ_API_KEY to use the Groq backend.")
            from groq import Groq
            response = Groq(api_key=api_key).chat.completions.create(
                model=self.model, messages=[{"role": "user", "content": prompt}], temperature=0
            )
            return response.choices[0].message.content or "No answer returned."
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("Set GEMINI_API_KEY to use the Gemini backend.")
        from google import genai
        return genai.Client(api_key=api_key).models.generate_content(model=self.model, contents=prompt).text or "No answer returned."


@dataclass(frozen=True)
class RAGAnswer:
    question: str
    answer: str
    sources: list[RetrievalResult]


class RAGPipeline:
    def __init__(
        self,
        embedder: BaseEmbedder | None = None,
        generator: RAGGenerator | None = None,
        chunk_size: int = 450,
        chunk_overlap: int = 80,
        alpha: float = 0.75,
        min_similarity_threshold: float = 0.25,
        vector_store: FAISSVectorStore | None = None,
    ):
        self.embedder = embedder or DeterministicHashEmbedder()
        self.generator = generator or RAGGenerator("mock")
        self.chunker = RecursiveTextChunker(chunk_size, chunk_overlap)
        self.vector_store = vector_store or FAISSVectorStore(self.embedder.dimension)
        if self.vector_store.dimension != self.embedder.dimension:
            raise ValueError("Embedder and vector store dimensions must match")
        self.retriever = HybridRetriever(self.vector_store, alpha, min_similarity_threshold)
        self.loader = DocumentLoader()

    @classmethod
    def from_directory(cls, directory: str | Path, **kwargs) -> "RAGPipeline":
        pipeline = cls(**kwargs)
        pipeline.ingest(directory)
        return pipeline

    def ingest(self, path: str | Path) -> list[TextChunk]:
        pages = self.loader.load_path(path)
        return self.ingest_pages(pages)

    def ingest_pages(self, pages) -> list[TextChunk]:
        chunks = self.chunker.split_documents(list(pages))
        if chunks:
            embeddings = self.embedder.embed_documents([chunk.text for chunk in chunks])
            self.vector_store.add_chunks(chunks, embeddings)
        return chunks

    def save(self, directory: str | Path) -> None:
        self.vector_store.save(directory)

    @classmethod
    def load(cls, directory: str | Path, **kwargs) -> "RAGPipeline":
        embedder = kwargs.pop("embedder", None) or DeterministicHashEmbedder()
        store = FAISSVectorStore.load(directory)
        if store.dimension != embedder.dimension:
            raise ValueError("Loaded index dimension does not match embedder dimension")
        return cls(embedder=embedder, vector_store=store, **kwargs)

    def retrieve(self, question: str, top_k: int = 4, source_filter: str | None = None) -> list[RetrievalResult]:
        query_vector = self.embedder.embed_query(question)
        return self.retriever.retrieve(question, query_vector, top_k, source_filter)

    def answer(self, question: str, top_k: int = 4) -> RAGAnswer:
        sources = self.retrieve(question, top_k=top_k)
        return RAGAnswer(question, self.generator.generate(question, sources), sources)

    def compare_with_without_rag(self, question: str, top_k: int = 4) -> dict[str, str | RAGAnswer]:
        return {
            "without_rag": self.generator.generate_without_context(question),
            "with_rag": self.answer(question, top_k),
        }

    def source_summary(self) -> list[tuple[str, int]]:
        counts: dict[str, int] = {}
        for chunk in self.vector_store.metadata:
            counts[chunk.source] = counts.get(chunk.source, 0) + 1
        return sorted(counts.items())
