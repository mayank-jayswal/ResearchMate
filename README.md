# ResearchMate — AI-Powered Research Paper Assistant

ResearchMate is a Retrieval-Augmented Generation (RAG) application for exploring, summarizing, and comparing academic PDFs with grounded page-level citations.

## Architecture

```text
PDF Upload ──▶ PyPDF (Page + Metadata) ──▶ Recursive Splitter ──▶ HuggingFace Embeddings ──▶ ChromaDB
                                                                                                 │
User Query ──▶ MMR / Hybrid (Vector + BM25 RRF) Retrieval ◀──────────────────────────────────────┘
                     │
                     ▼
        Grounded Prompt + Groq (Llama 3.3) ──▶ Cited Answer + Source Excerpts + Latency Metrics
```

## Key Engineering Features
- **SHA-256 Deduplication:** Re-uploading an already indexed PDF skips duplicate chunking and embedding.
- **Multiple Retrieval Strategies:** Switch between **MMR** (Maximal Marginal Relevance for diversity), **Hybrid Search** (Vector + BM25 with Reciprocal Rank Fusion), and standard **Semantic Similarity**.
- **Metadata Filtering:** Scope Q&A to specific papers or compare methodologies and findings across multiple papers.
- **Grounded Citations & Guardrails:** Enforces inline `[filename, p. X]` citations and refuses to hallucinate answers absent from retrieved excerpts.
- **Observability:** Displays retrieval latency, LLM generation latency, and expandable source snippets for every answer.

## Tech Stack
- **LLM:** Groq API (`openai/gpt-oss-120b`, `openai/gpt-oss-20b`, `qwen/qwen3.8-27b`)
- **Framework:** LangChain
- **Embeddings:** Hugging Face `sentence-transformers/all-MiniLM-L6-v2` (local, free)
- **Vector Store:** ChromaDB (persistent local storage)
- **PDF Parsing:** PyPDF
- **UI:** Streamlit
- **Testing:** Pytest

## Quickstart

```bash
cd ResearchMate
source .venv/bin/activate

# 1. Configure your free Groq API key (https://console.groq.com/keys)
cp .env.example .env
# Edit .env and set GROQ_API_KEY=...

# 2. Run unit tests
pytest

# 3. Launch the Streamlit app
streamlit run app.py
```

## Project Structure

```text
ResearchMate/
├── app.py                # Streamlit UI (Q&A, Summarization, Multi-Paper Comparison)
├── requirements.txt      # Python dependencies
├── .env.example          # Environment variable template
├── .gitignore
├── src/
│   ├── config.py         # Centralized settings
│   ├── ingestion.py      # PDF parsing, SHA-256 dedup, chunking, ChromaDB indexing
│   ├── retrieval.py      # MMR, Semantic, and Hybrid (Vector + BM25 RRF) retrieval
│   └── llm.py            # Groq client & grounded Q&A / summary / comparison chains
└── tests/
    └── test_rag.py       # Unit tests for hashing, chunking, RRF, and formatting
```

