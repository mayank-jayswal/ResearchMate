"""Groq LLM orchestration for grounded Q&A, summarization, and comparison."""

from __future__ import annotations

import time
from dataclasses import dataclass

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_groq import ChatGroq

from src.config import settings
from src.retrieval import format_context, get_paper_chunks, retrieve_chunks

QA_SYSTEM_PROMPT = """You are ResearchMate, an academic research paper assistant.
Answer the user's question using ONLY the provided paper excerpts.

Rules:
1. Cite your claims inline using [filename, p. X] format.
2. If the provided excerpts do not contain enough information to answer, say:
   "I could not find enough information in the uploaded paper(s) to answer that."
3. Do not invent citations, numbers, or facts not present in the excerpts.
4. Keep explanations clear, accurate, and well-structured."""

SUMMARY_SYSTEM_PROMPT = """You are ResearchMate, an academic research paper assistant.
Using ONLY the provided excerpts from the paper, write a concise, structured summary with these exact sections:
- **Core Objective & Problem Statement**
- **Methodology / Architecture**
- **Key Findings & Results**
- **Limitations / Future Work** (if mentioned in the excerpts)

Cite page numbers inline as [p. X]."""

COMPARE_SYSTEM_PROMPT = """You are ResearchMate, an academic research paper assistant.
Compare the selected research papers using ONLY the provided excerpts.

Output:
1. A concise **Markdown comparison table** covering: Objective, Methodology, Dataset/Setup, and Key Findings.
2. A **Key Differences & Synthesis** section highlighting where the papers agree, differ, or complement each other.

Cite every claim inline as [filename, p. X]. If a detail is missing for a paper, state "Not mentioned in retrieved excerpts"."""


@dataclass(frozen=True)
class LLMResponse:
    """Structured response including citations and latency metrics."""

    answer: str
    sources: list[dict]
    retrieval_ms: float
    llm_ms: float
    retrieval_mode: str
    model: str


def get_llm(
    api_key: str | None = None,
    model: str | None = None,
    temperature: float = 0.2,
) -> ChatGroq:
    """Create a configured ChatGroq client."""
    resolved_key = (api_key or settings.groq_api_key).strip()
    if not resolved_key:
        raise ValueError(
            "GROQ_API_KEY is missing. Add it to .env or enter it in the sidebar."
        )
    return ChatGroq(
        api_key=resolved_key,
        model=model or settings.groq_model,
        temperature=temperature,
    )


def _extract_sources(documents: list[Document]) -> list[dict]:
    """Convert retrieved Documents into UI-friendly source dictionaries."""
    sources: list[dict] = []
    for doc in documents:
        sources.append(
            {
                "source": doc.metadata.get("source", "Unknown"),
                "page": doc.metadata.get("page", "?"),
                "snippet": doc.page_content,
            }
        )
    return sources


def answer_question(
    vectorstore: Chroma,
    question: str,
    doc_ids: list[str] | None = None,
    chat_history: list[dict] | None = None,
    use_mmr: bool = True,
    use_hybrid: bool = False,
    top_k: int = settings.top_k,
    api_key: str | None = None,
    model: str | None = None,
) -> LLMResponse:
    """Retrieve relevant chunks and generate a grounded answer via Groq."""
    retrieval = retrieve_chunks(
        vectorstore=vectorstore,
        query=question,
        doc_ids=doc_ids,
        top_k=top_k,
        use_mmr=use_mmr,
        use_hybrid=use_hybrid,
    )

    if not retrieval.documents:
        return LLMResponse(
            answer="No indexed paper chunks matched your selection. Please upload and select at least one PDF.",
            sources=[],
            retrieval_ms=retrieval.latency_ms,
            llm_ms=0.0,
            retrieval_mode=retrieval.mode,
            model=model or settings.groq_model,
        )

    context = format_context(retrieval.documents)
    messages: list = [SystemMessage(content=QA_SYSTEM_PROMPT)]

    # Include up to last 4 conversation turns for follow-up continuity
    if chat_history:
        for turn in chat_history[-4:]:
            role = turn.get("role")
            content = turn.get("content", "")
            if role == "user":
                messages.append(HumanMessage(content=content))
            elif role == "assistant":
                messages.append(AIMessage(content=content))

    messages.append(
        HumanMessage(
            content=f"Paper Excerpts:\n{context}\n\nQuestion: {question}"
        )
    )

    llm_name = model or settings.groq_model
    llm = get_llm(api_key=api_key, model=llm_name)
    start = time.perf_counter()
    reply = llm.invoke(messages)
    llm_ms = (time.perf_counter() - start) * 1000.0

    return LLMResponse(
        answer=str(reply.content),
        sources=_extract_sources(retrieval.documents),
        retrieval_ms=retrieval.latency_ms,
        llm_ms=llm_ms,
        retrieval_mode=retrieval.mode,
        model=llm_name,
    )


def summarize_paper(
    vectorstore: Chroma,
    doc_id: str,
    api_key: str | None = None,
    model: str | None = None,
) -> LLMResponse:
    """Generate a structured summary for a single indexed paper."""
    start_ret = time.perf_counter()
    docs = get_paper_chunks(vectorstore=vectorstore, doc_id=doc_id, max_chunks=12)
    retrieval_ms = (time.perf_counter() - start_ret) * 1000.0

    if not docs:
        return LLMResponse(
            answer="No content found for the selected paper.",
            sources=[],
            retrieval_ms=retrieval_ms,
            llm_ms=0.0,
            retrieval_mode="Ordered Sample",
            model=model or settings.groq_model,
        )

    context = format_context(docs)
    llm_name = model or settings.groq_model
    llm = get_llm(api_key=api_key, model=llm_name)

    start_llm = time.perf_counter()
    reply = llm.invoke(
        [
            SystemMessage(content=SUMMARY_SYSTEM_PROMPT),
            HumanMessage(content=f"Paper Excerpts:\n{context}"),
        ]
    )
    llm_ms = (time.perf_counter() - start_llm) * 1000.0

    return LLMResponse(
        answer=str(reply.content),
        sources=_extract_sources(docs),
        retrieval_ms=retrieval_ms,
        llm_ms=llm_ms,
        retrieval_mode="Ordered Sample",
        model=llm_name,
    )


def compare_papers(
    vectorstore: Chroma,
    doc_ids: list[str],
    focus_topic: str = "methodology, datasets, key findings, and conclusions",
    api_key: str | None = None,
    model: str | None = None,
) -> LLMResponse:
    """Retrieve excerpts from each selected paper and compare them via Groq."""
    if len(doc_ids) < 2:
        raise ValueError("Select at least 2 papers to compare.")

    all_docs: list[Document] = []
    total_ret_ms = 0.0
    per_paper_k = max(3, 10 // len(doc_ids))

    for doc_id in doc_ids:
        res = retrieve_chunks(
            vectorstore=vectorstore,
            query=focus_topic,
            doc_ids=[doc_id],
            top_k=per_paper_k,
            use_mmr=True,
        )
        all_docs.extend(res.documents)
        total_ret_ms += res.latency_ms

    context = format_context(all_docs)
    llm_name = model or settings.groq_model
    llm = get_llm(api_key=api_key, model=llm_name)

    start_llm = time.perf_counter()
    reply = llm.invoke(
        [
            SystemMessage(content=COMPARE_SYSTEM_PROMPT),
            HumanMessage(
                content=(
                    f"Comparison Focus: {focus_topic}\n\n"
                    f"Paper Excerpts:\n{context}"
                )
            ),
        ]
    )
    llm_ms = (time.perf_counter() - start_llm) * 1000.0

    return LLMResponse(
        answer=str(reply.content),
        sources=_extract_sources(all_docs),
        retrieval_ms=total_ret_ms,
        llm_ms=llm_ms,
        retrieval_mode="Per-Paper MMR",
        model=llm_name,
    )

