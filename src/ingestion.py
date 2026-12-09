"""PDF ingestion, deduplication, chunking, and ChromaDB indexing."""

from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass
from functools import lru_cache

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from src.config import settings


@dataclass(frozen=True)
class IngestionResult:
    """Result summary for a single PDF ingestion."""

    doc_id: str
    filename: str
    num_pages: int
    num_chunks: int
    already_indexed: bool


def compute_file_hash(file_bytes: bytes) -> str:
    """Return a short SHA-256 fingerprint for deduplicating PDFs."""
    return hashlib.sha256(file_bytes).hexdigest()[:16]


def extract_pages_from_pdf(
    pdf_bytes: bytes, filename: str, doc_id: str
) -> list[Document]:
    """Extract non-empty text pages from a PDF with source metadata."""
    reader = PdfReader(io.BytesIO(pdf_bytes))
    total_pages = len(reader.pages)
    documents: list[Document] = []

    for page_idx, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if not text:
            continue
        documents.append(
            Document(
                page_content=text,
                metadata={
                    "doc_id": doc_id,
                    "source": filename,
                    "page": page_idx,
                    "total_pages": total_pages,
                },
            )
        )
    return documents


def chunk_documents(
    documents: list[Document],
    chunk_size: int = settings.chunk_size,
    chunk_overlap: int = settings.chunk_overlap,
) -> list[Document]:
    """Split page documents into overlapping chunks while preserving metadata."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(documents)
    for idx, chunk in enumerate(chunks):
        chunk.metadata["chunk_index"] = idx
    return chunks


@lru_cache(maxsize=1)
def get_embeddings() -> HuggingFaceEmbeddings:
    """Load and cache the local Hugging Face sentence-transformer model."""
    return HuggingFaceEmbeddings(
        model_name=settings.embedding_model,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def get_vectorstore() -> Chroma:
    """Return the persistent ChromaDB vector store."""
    settings.chroma_dir.mkdir(parents=True, exist_ok=True)
    return Chroma(
        collection_name=settings.collection_name,
        embedding_function=get_embeddings(),
        persist_directory=str(settings.chroma_dir),
    )


def is_paper_indexed(vectorstore: Chroma, doc_id: str) -> bool:
    """Check whether chunks for doc_id already exist in ChromaDB."""
    existing = vectorstore.get(where={"doc_id": doc_id}, limit=1, include=[])
    return bool(existing and existing.get("ids"))


def list_indexed_papers(vectorstore: Chroma) -> list[dict]:
    """Return metadata summaries for all indexed papers."""
    data = vectorstore.get(include=["metadatas"])
    metadatas = data.get("metadatas") or []
    papers: dict[str, dict] = {}

    for meta in metadatas:
        if not meta:
            continue
        doc_id = meta.get("doc_id")
        if not doc_id:
            continue
        if doc_id not in papers:
            papers[doc_id] = {
                "doc_id": doc_id,
                "source": meta.get("source", "Unknown"),
                "total_pages": meta.get("total_pages", 0),
                "chunk_count": 0,
            }
        papers[doc_id]["chunk_count"] += 1

    return sorted(papers.values(), key=lambda p: p["source"].lower())


def ingest_pdf(
    pdf_bytes: bytes, filename: str, vectorstore: Chroma | None = None
) -> IngestionResult:
    """Parse, chunk, and index a PDF if not already present."""
    store = vectorstore or get_vectorstore()
    doc_id = compute_file_hash(pdf_bytes)

    if is_paper_indexed(store, doc_id):
        existing = [p for p in list_indexed_papers(store) if p["doc_id"] == doc_id]
        info = existing[0] if existing else {}
        return IngestionResult(
            doc_id=doc_id,
            filename=info.get("source", filename),
            num_pages=info.get("total_pages", 0),
            num_chunks=info.get("chunk_count", 0),
            already_indexed=True,
        )

    pages = extract_pages_from_pdf(pdf_bytes, filename=filename, doc_id=doc_id)
    if not pages:
        raise ValueError(
            f"No extractable text found in '{filename}'. "
            "If it is a scanned PDF, OCR is required."
        )

    chunks = chunk_documents(pages)
    chunk_ids = [f"{doc_id}_{i}" for i in range(len(chunks))]
    store.add_documents(documents=chunks, ids=chunk_ids)

    return IngestionResult(
        doc_id=doc_id,
        filename=filename,
        num_pages=pages[0].metadata.get("total_pages", len(pages)),
        num_chunks=len(chunks),
        already_indexed=False,
    )


def delete_paper(vectorstore: Chroma, doc_id: str) -> None:
    """Remove all indexed chunks belonging to doc_id."""
    vectorstore.delete(where={"doc_id": doc_id})

