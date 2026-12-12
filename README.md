# rag-knowledge-assistant

**Module 04: RAG, Embeddings & Vector Databases** — a document-grounded question-answering CLI by Kuchibhotla Sankar ([Sankar7567](https://github.com/Sankar7567)). It ingests PDF, Markdown, and text, retrieves cited passages, and asks a selected language model to answer from those passages.

The built-in `mock` + `hash` setup runs offline without API keys or model downloads. For semantic embeddings, `sbert` lazily downloads `sentence-transformers/all-MiniLM-L6-v2`. The FAISS backend uses exact `IndexFlatIP`; when FAISS is not installed, an exact NumPy fallback keeps offline examples and tests usable.

## Learning objectives

### Objective 1 — Ground LLM answers with retrieval

An LLM can produce fluent answers from patterns in its training data even when it has no reliable evidence for a specific fact. Retrieval-augmented generation (RAG) looks up relevant passages in a document collection at question time, places those passages in the prompt, and asks the model to answer from that evidence. The prompt requires numbered inline citations and an explicit abstention when the evidence is insufficient. The offline mock quotes a retrieved passage and abstains when retrieval has no meaningful question-term overlap.

### Objective 2 — Embeddings, similarity, chunking, and FAISS

The MiniLM model maps each passage to a 384-dimensional dense vector. Vectors are L2-normalized, so their inner product equals cosine similarity:

```text
cosine(q, d) = (q · d) / (||q|| ||d||)
if ||q|| = ||d|| = 1, then cosine(q, d) = q · d
```

`IndexFlatIP` ranks all stored vectors by exact inner product. It is a simple exact baseline without approximate-index recall loss. `RecursiveTextChunker` prefers paragraph, line, sentence, then word boundaries; overlap retains context across adjacent chunks. Smaller chunks improve focus but can separate facts from qualifiers; larger chunks preserve context but can add irrelevant text to the prompt.

`DeterministicHashEmbedder` supplies repeatable normalized word and character n-gram vectors for instant offline demos and tests. It is a demo/testing option, not a substitute for a trained semantic embedding model.

### Objective 3 — Improve retrieval and reduce unsupported answers

`HybridRetriever` starts with the top `3 × k` dense candidates, then combines cosine similarity with IDF-weighted lexical overlap:

```text
final_score = alpha × dense_score + (1 − alpha) × lexical_score
```

The default `alpha=0.75` favors dense similarity while allowing exact technical terms to improve ranking. A configurable score threshold filters weak candidates before generation. Retrieved chunks retain their source and PDF page number so the answer can cite its evidence.

### Objective 4 — End-to-end chat and evaluation

```mermaid
flowchart LR
    A[PDF / Markdown / TXT] --> B[Load pages with provenance]
    B --> C[Recursive chunks with overlap]
    C --> D[Normalized embeddings]
    D --> E[Exact FAISS IndexFlatIP]
    E --> F[Dense candidates]
    F --> G[IDF lexical reranking + threshold]
    G --> H[Grounded prompt with numbered sources]
    H --> I[Groq / Gemini / Ollama / Mock]
    I --> J[Cited answer or abstention]
```

## Quickstart

Python 3.10+ is recommended. Create an environment and install the dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Start the fully offline demo:

```bash
python3 chat_docs.py --docs ./sample_docs --backend mock --embedder hash
```

Ask a question at `rag>`. The REPL supports:

| Command | Action |
|---|---|
| `/sources` | List indexed files and chunk counts |
| `/chunks <question>` | Inspect retrieved chunks and dense/lexical/final scores |
| `/compare <question>` | Compare a no-retrieval response with the cited RAG response |
| `/ingest <path>` | Add a PDF, Markdown, text file, or directory during the session |
| `/exit` | Leave the REPL |

Try a question with evidence and one without:

```text
What is the dimensionality of the recommended MiniLM embeddings?
/compare What is the recipe for the best chocolate soufflé?
```

## Language model backends

Copy `.env.example` to `.env`, then set the key for the hosted backend you use. `.env` is ignored by Git.

```bash
cp .env.example .env
python3 chat_docs.py --docs ./sample_docs --backend groq --embedder sbert
python3 chat_docs.py --docs ./sample_docs --backend gemini --embedder sbert
python3 chat_docs.py --docs ./sample_docs --backend ollama --embedder hash
```

Defaults are Groq `llama-3.1-8b-instant`, Gemini `gemini-2.5-flash`, and local Ollama `qwen3:8b`. Availability, provider quotas, model naming, and API terms are set by the respective providers. Ollama must be installed and serving locally. Hash embeddings make no model download; sentence-transformer mode downloads its model weights on first use.

## Persistence and Python API

The vector store writes `index.faiss` and `metadata.json` into the requested directory. Metadata row counts are checked during load to catch index/sidecar drift. Keep generated indexes out of source control (`vector_index/` is ignored).

```python
from src.rag_pipeline import RAGPipeline, RAGGenerator

pipeline = RAGPipeline.from_directory(
    "sample_docs",
    generator=RAGGenerator("mock"),
)
answer = pipeline.answer("How does Raft decide that a log entry is committed?")
print(answer.answer)
pipeline.save("vector_index")
```

Set `embedder=SentenceTransformerEmbedder()` for MiniLM embeddings. A persisted index must be reopened with the same embedding model and dimension used to create it.

## Retrieval benchmark

Run `python3 evaluate_rag.py` to compare chunk sizes 250, 450, and 800 using eight answer-phrase ground-truth questions. Recall@3 is the fraction of questions whose supporting chunk appears in the top three; MRR@3 is the mean reciprocal rank of that chunk. The table below is a recorded offline HashEmbedder run. Retrieval times are machine- and load-dependent; embedding time is excluded. This environment did not have `faiss-cpu` installed, so this run used the exact NumPy fallback; installing requirements uses FAISS `IndexFlatIP`.

| Chunk size | Retrieval mode | Recall@3 | MRR@3 | Avg_Retrieval_ms |
|---:|---|---:|---:|---:|
| 250 | Dense-Only Cosine | 1.000 | 0.938 | 0.046 |
| 250 | Hybrid Dense + Lexical | 1.000 | 0.938 | 0.312 |
| 450 | Dense-Only Cosine | 1.000 | 0.875 | 0.057 |
| 450 | Hybrid Dense + Lexical | 1.000 | 0.938 | 0.397 |
| 800 | Dense-Only Cosine | 1.000 | 0.938 | 0.037 |
| 800 | Hybrid Dense + Lexical | 1.000 | 0.938 | 0.374 |

These results are a small benchmark on the bundled sample corpus, not a general retrieval-quality claim. Use `evaluate_rag.py` with your own labeled questions and documents before choosing chunking or reranking settings.

## Tests

```bash
python3 -m unittest discover -s tests -v
python3 evaluate_rag.py
printf '/sources\n/exit\n' | python3 chat_docs.py --docs ./sample_docs --backend mock --embedder hash
```

The unit suite covers text loading, chunk overlap, normalized embeddings, exact search persistence and metadata integrity, hybrid lexical reranking, and abstention for unrelated questions. PDF extraction and hosted/local model calls require their respective optional runtime setup.

## Repository layout

```text
src/document_loader.py  PDF/Markdown/text loading and page provenance
src/chunker.py          Recursive splitting and overlap
src/embeddings.py       MiniLM and deterministic hash embeddings
src/vector_store.py     Persistent exact inner-product index
src/retriever.py        Dense + lexical hybrid retrieval
src/rag_pipeline.py     Generation backends and end-to-end pipeline
chat_docs.py            Interactive CLI
evaluate_rag.py         Chunk-size and retrieval-mode benchmark
tests/                  Offline unit tests
sample_docs/            Bundled demo corpus
```
