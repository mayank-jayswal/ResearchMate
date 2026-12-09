"""Unit tests for ResearchMate ingestion and retrieval helpers."""

from langchain_core.documents import Document

from src.ingestion import chunk_documents, compute_file_hash
from src.retrieval import format_context, hybrid_rrf_rerank


def test_compute_file_hash_is_deterministic():
    data = b"sample research paper bytes"
    assert compute_file_hash(data) == compute_file_hash(data)
    assert compute_file_hash(data) != compute_file_hash(b"different bytes")


def test_chunk_documents_preserves_metadata():
    long_text = " ".join(["Transformer attention mechanism."] * 120)
    docs = [
        Document(
            page_content=long_text,
            metadata={"doc_id": "abc123", "source": "paper.pdf", "page": 3},
        )
    ]
    chunks = chunk_documents(docs, chunk_size=300, chunk_overlap=50)

    assert len(chunks) > 1
    for idx, chunk in enumerate(chunks):
        assert chunk.metadata["doc_id"] == "abc123"
        assert chunk.metadata["source"] == "paper.pdf"
        assert chunk.metadata["page"] == 3
        assert chunk.metadata["chunk_index"] == idx


def test_hybrid_rrf_rerank_boosts_keyword_match():
    candidates = [
        Document(
            page_content="General overview of neural networks and gradient descent.",
            metadata={"source": "a.pdf", "page": 1},
        ),
        Document(
            page_content="We introduce LoRA low-rank adaptation for fine-tuning LLMs.",
            metadata={"source": "b.pdf", "page": 4},
        ),
        Document(
            page_content="Training details and hyperparameter schedules.",
            metadata={"source": "a.pdf", "page": 2},
        ),
    ]
    reranked = hybrid_rrf_rerank(
        query="What is LoRA low-rank adaptation?", candidates=candidates, top_k=2
    )
    assert len(reranked) == 2
    assert "LoRA" in reranked[0].page_content


def test_format_context_includes_source_and_page():
    docs = [
        Document(
            page_content="Attention is all you need.",
            metadata={"source": "vaswani.pdf", "page": 1},
        )
    ]
    formatted = format_context(docs)
    assert "vaswani.pdf" in formatted
    assert "Page 1" in formatted
    assert "Attention is all you need." in formatted

