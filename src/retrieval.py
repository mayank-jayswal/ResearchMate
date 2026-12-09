"""Semantic, MMR, and Hybrid (Vector + BM25 RRF) retrieval over ChromaDB."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass

from langchain_chroma import Chroma
from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

from src.config import settings


@dataclass(frozen=True)
class RetrievalResult:
    """Retrieved document chunks along with timing and mode metadata."""

    documents: list[Document]
    latency_ms: float
    mode: str


def _build_where_filter(doc_ids: list[str] | None) -> dict | None:
    """Build a ChromaDB metadata filter for one or more document IDs."""
    if not doc_ids:
        return None
    if len(doc_ids) == 1:
        return {"doc_id": doc_ids[0]}
    return {"doc_id": {"$in": doc_ids}}


def _tokenize(text: str) -> list[str]:
    """Simple lowercase alphanumeric tokenizer for BM25 keyword scoring."""
    return re.findall(r"\w+", text.lower())


def hybrid_rrf_rerank(
    query: str, candidates: list[Document], top_k: int, rrf_k: int = 60
) -> list[Document]:
    """Combine vector rank and BM25 rank using Reciprocal Rank Fusion (RRF)."""
    if len(candidates) <= 1:
        return candidates[:top_k]

    tokenized_corpus = [_tokenize(doc.page_content) for doc in candidates]
    bm25 = BM25Okapi(tokenized_corpus)
    bm25_scores = bm25.get_scores(_tokenize(query))

    bm25_order = sorted(
        range(len(candidates)), key=lambda i: bm25_scores[i], reverse=True
    )
    bm25_rank = {idx: rank + 1 for rank, idx in enumerate(bm25_order)}

    rrf_scores: dict[int, float] = {}
    for vec_rank, idx in enumerate(range(len(candidates)), start=1):
        score = 1.0 / (rrf_k + vec_rank)
        if bm25_scores[idx] > 0:
            score += 1.0 / (rrf_k + bm25_rank[idx])
        rrf_scores[idx] = score

    ranked_indices = sorted(
        rrf_scores.keys(), key=lambda i: rrf_scores[i], reverse=True
    )
    return [candidates[i] for i in ranked_indices[:top_k]]


def retrieve_chunks(
    vectorstore: Chroma,
    query: str,
    doc_ids: list[str] | None = None,
    top_k: int = settings.top_k,
    use_mmr: bool = True,
    use_hybrid: bool = False,
) -> RetrievalResult:
    """Retrieve relevant chunks using MMR, similarity search, or Hybrid RRF."""
    start = time.perf_counter()
    where_filter = _build_where_filter(doc_ids)

    if use_hybrid:
        pool_size = max(settings.fetch_k, top_k * 3)
        candidates = vectorstore.similarity_search(
            query=query, k=pool_size, filter=where_filter
        )
        docs = hybrid_rrf_rerank(query=query, candidates=candidates, top_k=top_k)
        mode = "Hybrid (Vector + BM25 RRF)"
    elif use_mmr:
        docs = vectorstore.max_marginal_relevance_search(
            query=query,
            k=top_k,
            fetch_k=max(settings.fetch_k, top_k * 2),
            filter=where_filter,
        )
        mode = "MMR (Diverse Semantic)"
    else:
        docs = vectorstore.similarity_search(
            query=query, k=top_k, filter=where_filter
        )
        mode = "Semantic Similarity"

    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return RetrievalResult(documents=docs, latency_ms=elapsed_ms, mode=mode)


def get_paper_chunks(
    vectorstore: Chroma, doc_id: str, max_chunks: int = 12
) -> list[Document]:
    """Fetch evenly spaced chunks from a paper in reading order for summarization."""
    data = vectorstore.get(
        where={"doc_id": doc_id}, include=["documents", "metadatas"]
    )
    texts = data.get("documents") or []
    metas = data.get("metadatas") or []

    docs = [
        Document(page_content=text, metadata=meta or {})
        for text, meta in zip(texts, metas)
    ]
    docs.sort(key=lambda d: (d.metadata.get("page", 0), d.metadata.get("chunk_index", 0)))

    if len(docs) <= max_chunks:
        return docs

    step = len(docs) / max_chunks
    return [docs[int(i * step)] for i in range(max_chunks)]


def format_context(documents: list[Document]) -> str:
    """Format retrieved chunks with explicit source and page labels."""
    formatted: list[str] = []
    for idx, doc in enumerate(documents, start=1):
        source = doc.metadata.get("source", "Unknown")
        page = doc.metadata.get("page", "?")
        formatted.append(
            f"[Excerpt {idx} | Source: {source} | Page {page}]\n{doc.page_content}"
        )
    return "\n\n---\n\n".join(formatted)

