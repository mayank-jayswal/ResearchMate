"""Streamlit frontend for ResearchMate."""

from __future__ import annotations

import streamlit as st

from src.config import settings
from src.ingestion import delete_paper, get_vectorstore, ingest_pdf, list_indexed_papers
from src.llm import answer_question, compare_papers, summarize_paper

st.set_page_config(
    page_title="ResearchMate — AI Research Assistant",
    page_icon="📚",
    layout="wide",
)


@st.cache_resource
def load_vectorstore():
    """Initialize and cache the ChromaDB vector store."""
    return get_vectorstore()


def render_sources(sources: list[dict]) -> None:
    """Render retrieved source excerpts in an expandable block."""
    if not sources:
        return
    with st.expander(f"View {len(sources)} Retrieved Source Excerpts"):
        for idx, src in enumerate(sources, start=1):
            st.markdown(f"**{idx}. {src['source']} — Page {src['page']}**")
            st.caption(src["snippet"])


def render_metrics(retrieval_ms: float, llm_ms: float, mode: str, model: str) -> None:
    """Display retrieval and LLM latency metadata."""
    st.caption(
        f"Mode: `{mode}` | Model: `{model}` | "
        f"Retrieval: `{retrieval_ms:.0f} ms` | LLM: `{llm_ms:.0f} ms`"
    )


def main() -> None:
    st.title("ResearchMate — AI Research Paper Assistant")
    st.caption(
        "Grounded RAG over academic PDFs using LangChain, ChromaDB, "
        "Hugging Face Embeddings, and Groq."
    )

    vectorstore = load_vectorstore()

    if "messages" not in st.session_state:
        st.session_state.messages = []

    # --- Sidebar: Config, Upload, Paper Management ---
    with st.sidebar:
        st.header("Configuration")
        api_key = st.text_input(
            "Groq API Key",
            value=settings.groq_api_key,
            type="password",
            help="Free key from console.groq.com. Can also be set in .env.",
        )
        model_name = st.selectbox(
            "Groq Model",
            options=["openai/gpt-oss-120b", "openai/gpt-oss-20b", "qwen/qwen3.8-27b"],
            index=0,
        )
        retrieval_mode = st.selectbox(
            "Retrieval Strategy",
            options=[
                "MMR (Diverse Semantic)",
                "Hybrid (Vector + BM25 RRF)",
                "Semantic Similarity",
            ],
            index=0,
        )
        top_k = st.slider("Chunks to Retrieve (Top-K)", min_value=2, max_value=10, value=5)

        st.divider()
        st.header("Upload Papers")
        uploaded_files = st.file_uploader(
            "Upload PDF research papers",
            type=["pdf"],
            accept_multiple_files=True,
        )
        if uploaded_files and st.button("Index Uploaded PDFs", use_container_width=True):
            for uploaded in uploaded_files:
                with st.spinner(f"Processing {uploaded.name}..."):
                    try:
                        result = ingest_pdf(
                            pdf_bytes=uploaded.getvalue(),
                            filename=uploaded.name,
                            vectorstore=vectorstore,
                        )
                        if result.already_indexed:
                            st.info(
                                f"Skipped `{result.filename}` (already indexed: "
                                f"{result.num_chunks} chunks)."
                            )
                        else:
                            st.success(
                                f"Indexed `{result.filename}` ({result.num_pages} pages, "
                                f"{result.num_chunks} chunks)."
                            )
                    except Exception as exc:
                        st.error(f"Failed to index `{uploaded.name}`: {exc}")

        st.divider()
        st.header("Indexed Library")
        papers = list_indexed_papers(vectorstore)
        selected_doc_ids: list[str] = []

        if not papers:
            st.info("No papers indexed yet. Upload a PDF above to begin.")
        else:
            for paper in papers:
                col1, col2 = st.columns([0.82, 0.18])
                with col1:
                    checked = st.checkbox(
                        f"{paper['source']} ({paper['total_pages']}p)",
                        value=True,
                        key=f"sel_{paper['doc_id']}",
                    )
                    if checked:
                        selected_doc_ids.append(paper["doc_id"])
                with col2:
                    if st.button("🗑️", key=f"del_{paper['doc_id']}", help="Remove paper"):
                        delete_paper(vectorstore, paper["doc_id"])
                        st.rerun()

    # --- Main Workspace Tabs ---
    tab_qa, tab_summary, tab_compare = st.tabs(
        ["💬 Ask Papers", "📝 Summarize Paper", "⚖️ Compare Papers"]
    )

    with tab_qa:
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg["role"] == "assistant":
                    render_metrics(
                        msg.get("retrieval_ms", 0.0),
                        msg.get("llm_ms", 0.0),
                        msg.get("mode", ""),
                        msg.get("model", ""),
                    )
                    render_sources(msg.get("sources", []))

        if prompt := st.chat_input("Ask a question about the selected paper(s)..."):
            if not papers:
                st.warning("Please upload and index at least one PDF first.")
            elif not selected_doc_ids:
                st.warning("Select at least one paper in the sidebar.")
            else:
                st.session_state.messages.append({"role": "user", "content": prompt})
                with st.chat_message("user"):
                    st.markdown(prompt)

                with st.chat_message("assistant"):
                    with st.spinner("Searching papers and generating answer..."):
                        try:
                            response = answer_question(
                                vectorstore=vectorstore,
                                question=prompt,
                                doc_ids=selected_doc_ids,
                                chat_history=st.session_state.messages[:-1],
                                use_mmr=(retrieval_mode == "MMR (Diverse Semantic)"),
                                use_hybrid=(retrieval_mode == "Hybrid (Vector + BM25 RRF)"),
                                top_k=top_k,
                                api_key=api_key,
                                model=model_name,
                            )
                            st.markdown(response.answer)
                            render_metrics(
                                response.retrieval_ms,
                                response.llm_ms,
                                response.retrieval_mode,
                                response.model,
                            )
                            render_sources(response.sources)
                            st.session_state.messages.append(
                                {
                                    "role": "assistant",
                                    "content": response.answer,
                                    "sources": response.sources,
                                    "retrieval_ms": response.retrieval_ms,
                                    "llm_ms": response.llm_ms,
                                    "mode": response.retrieval_mode,
                                    "model": response.model,
                                }
                            )
                        except Exception as exc:
                            st.error(f"Error: {exc}")

    with tab_summary:
        if not papers:
            st.info("Upload and index a paper to generate a summary.")
        else:
            paper_map = {p["source"]: p["doc_id"] for p in papers}
            chosen_title = st.selectbox(
                "Select a paper to summarize", options=list(paper_map.keys())
            )
            if st.button("Generate Structured Summary", type="primary"):
                with st.spinner(f"Summarizing {chosen_title}..."):
                    try:
                        res = summarize_paper(
                            vectorstore=vectorstore,
                            doc_id=paper_map[chosen_title],
                            api_key=api_key,
                            model=model_name,
                        )
                        st.markdown(res.answer)
                        render_metrics(
                            res.retrieval_ms, res.llm_ms, res.retrieval_mode, res.model
                        )
                        render_sources(res.sources)
                    except Exception as exc:
                        st.error(f"Error: {exc}")

    with tab_compare:
        if len(papers) < 2:
            st.info("Upload and index at least 2 papers to compare them.")
        else:
            paper_map = {p["source"]: p["doc_id"] for p in papers}
            chosen_titles = st.multiselect(
                "Select 2 or more papers to compare",
                options=list(paper_map.keys()),
                default=list(paper_map.keys())[:2],
            )
            focus_topic = st.text_input(
                "Comparison focus",
                value="methodology, datasets, evaluation metrics, and key findings",
            )
            if st.button("Compare Selected Papers", type="primary"):
                if len(chosen_titles) < 2:
                    st.warning("Please select at least 2 papers.")
                else:
                    with st.spinner("Retrieving passages and comparing papers..."):
                        try:
                            res = compare_papers(
                                vectorstore=vectorstore,
                                doc_ids=[paper_map[t] for t in chosen_titles],
                                focus_topic=focus_topic,
                                api_key=api_key,
                                model=model_name,
                            )
                            st.markdown(res.answer)
                            render_metrics(
                                res.retrieval_ms, res.llm_ms, res.retrieval_mode, res.model
                            )
                            render_sources(res.sources)
                        except Exception as exc:
                            st.error(f"Error: {exc}")


if __name__ == "__main__":
    main()

