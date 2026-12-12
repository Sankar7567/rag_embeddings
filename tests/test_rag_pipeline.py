from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.chunker import RecursiveTextChunker, TextChunk
from src.document_loader import DocumentLoader
from src.embeddings import DeterministicHashEmbedder, cosine_similarity
from src.rag_pipeline import ABSTENTION, RAGGenerator, RAGPipeline
from src.retriever import HybridRetriever
from src.vector_store import FAISSVectorStore


class DocumentAndChunkTests(unittest.TestCase):
    def test_loader_reads_markdown_and_text(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "note.md").write_text("# Notes\nSome markdown.", encoding="utf-8")
            (root / "plain.txt").write_text("Plain text.", encoding="utf-8")
            pages = DocumentLoader().load_path(root)
            self.assertEqual(len(pages), 2)
            self.assertIn("# Notes", pages[0].text)
            self.assertIsNone(pages[0].page_number)

    def test_chunker_respects_size_and_overlaps_boundaries(self):
        text = " ".join(f"token{i}" for i in range(70))
        chunks = RecursiveTextChunker(chunk_size=80, chunk_overlap=15).split_text(text)
        self.assertGreater(len(chunks), 2)
        self.assertTrue(all(len(chunk) <= 80 for chunk in chunks))
        for previous, following in zip(chunks, chunks[1:]):
            self.assertGreaterEqual(len(previous[-15:]), 10)
            self.assertTrue(previous[-15:] in following[:15] or following.startswith(previous[-15:]))


class EmbeddingTests(unittest.TestCase):
    def test_hash_embeddings_are_l2_normalized_and_cosine_is_consistent(self):
        embedder = DeterministicHashEmbedder(384)
        vectors = embedder.embed_documents(["Raft leader election", "Raft leader election", "ocean water"])
        np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), np.ones(3), atol=1e-6)
        self.assertAlmostEqual(cosine_similarity(vectors[0], vectors[1]), 1.0, places=6)
        self.assertLess(cosine_similarity(vectors[0], vectors[2]), 0.5)


class VectorStoreTests(unittest.TestCase):
    def _chunk(self, index: int, text: str) -> TextChunk:
        return TextChunk(f"id-{index}", text, f"source-{index}.txt", None, index)

    def test_faiss_store_save_load_and_metadata_integrity(self):
        store = FAISSVectorStore(4)
        chunks = [self._chunk(0, "alpha"), self._chunk(1, "beta")]
        vectors = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], dtype=np.float32)
        store.add_chunks(chunks, vectors)
        with tempfile.TemporaryDirectory() as directory:
            store.save(directory)
            loaded = FAISSVectorStore.load(directory)
            self.assertEqual(loaded.count, 2)
            self.assertEqual(loaded.search(np.array([1, 0, 0, 0], dtype=np.float32), 1)[0].chunk.text, "alpha")
            metadata_path = Path(directory) / "metadata.json"
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            metadata["chunks"].pop()
            metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "row-count mismatch"):
                FAISSVectorStore.load(directory)

    def test_store_rejects_embedding_shape_mismatch(self):
        store = FAISSVectorStore(4)
        with self.assertRaises(ValueError):
            store.add_chunks([self._chunk(0, "alpha")], np.ones((1, 3), dtype=np.float32))


class RetrievalAndPipelineTests(unittest.TestCase):
    def test_lexical_reranking_uplifts_exact_technical_terms(self):
        store = FAISSVectorStore(4)
        irrelevant = TextChunk("a", "This passage discusses general cluster operations.", "a.txt", None, 0)
        exact = TextChunk("b", "Raft quorum lease expiration and election term are replicated.", "b.txt", None, 1)
        store.add_chunks([irrelevant, exact], np.array([[1, 0, 0, 0], [1, 0, 0, 0]], dtype=np.float32))
        retriever = HybridRetriever(store, alpha=0.75, min_similarity_threshold=0.0)
        results = retriever.retrieve("Raft quorum lease expiration election term", np.array([1, 0, 0, 0]), 1)
        self.assertEqual(results[0].chunk.chunk_id, "b")
        dense = retriever.retrieve_dense(np.array([1, 0, 0, 0]), 1)
        self.assertEqual(dense[0].chunk.chunk_id, "a")

    def test_unrelated_question_abstains(self):
        root = Path(__file__).resolve().parents[1]
        pipeline = RAGPipeline(generator=RAGGenerator("mock"))
        pipeline.ingest(root / "sample_docs")
        answer = pipeline.answer("What is the best recipe for a chocolate soufflé?")
        self.assertEqual(answer.answer, ABSTENTION)
        self.assertEqual(answer.sources, [])


if __name__ == "__main__":
    unittest.main()
