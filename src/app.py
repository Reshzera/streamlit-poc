from __future__ import annotations

import streamlit as st

from src.chunker import split_documents
from src.config import settings
from src.document_loader import load_documents
from src.rag import generate_answer
from src.vector_store import VectorStore


def init_session_state() -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "documents" not in st.session_state:
        st.session_state.documents = []
    if "chunks" not in st.session_state:
        st.session_state.chunks = []
    if "vector_store" not in st.session_state:
        st.session_state.vector_store = None
    if "index_ready" not in st.session_state:
        st.session_state.index_ready = False
    if "uploader_key" not in st.session_state:
        st.session_state.uploader_key = 0


def clear_session() -> None:
    st.session_state.messages = []
    st.session_state.documents = []
    st.session_state.chunks = []
    st.session_state.vector_store = None
    st.session_state.index_ready = False
    st.session_state.uploader_key += 1


def render_sources(sources: list[dict]) -> None:
    with st.expander("Sources"):
        if not sources:
            st.write("No supporting document excerpts were retrieved.")
            return

        for source in sources:
            st.markdown(
                f"**{source['source']}** | page {source['page']} | score {source.get('score', 0):.2f}"
            )
            st.write(source["text"])


def process_documents(files) -> None:
    if settings.chunk_size is None or settings.chunk_overlap is None:
        st.error("CHUNK_SIZE and CHUNK_OVERLAP must be set in the environment.")
        return

    try:
        with st.spinner("Processing documents..."):
            documents = load_documents(files)
            chunks = split_documents(
                documents,
                chunk_size=settings.chunk_size,
                chunk_overlap=settings.chunk_overlap,
            )
            vector_store = VectorStore.from_chunks(chunks)

        st.session_state.documents = documents
        st.session_state.chunks = chunks
        st.session_state.vector_store = vector_store
        st.session_state.index_ready = bool(chunks)

        if chunks:
            st.success("Documents processed successfully.")
        else:
            st.warning("No usable content was found in the uploaded files.")
    except Exception as exc:
        st.session_state.documents = []
        st.session_state.chunks = []
        st.session_state.vector_store = None
        st.session_state.index_ready = False
        st.error(str(exc))


def answer_question(question: str) -> None:
    if not st.session_state.index_ready or st.session_state.vector_store is None:
        st.warning("Please upload and process documents first.")
        return

    if settings.top_k is None:
        st.error("TOP_K must be set in the environment.")
        return

    st.session_state.messages.append({"role": "user", "content": question})

    try:
        with st.spinner("Searching documents and generating answer..."):
            contexts = st.session_state.vector_store.search(question, settings.top_k)
            result = generate_answer(question, contexts)

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": result["answer"],
                "sources": result["sources"],
            }
        )
    except Exception as exc:
        st.error(str(exc))


def main() -> None:
    st.set_page_config(page_title="Chat with Documents", page_icon="📄", layout="wide")
    init_session_state()

    st.title("Chat with Documents")
    st.write(
        "Upload PDF or TXT files, process them into a local vector index, and ask questions grounded in their contents."
    )

    with st.sidebar:
        st.header("Documents")
        uploaded_files = st.file_uploader(
            "Upload files",
            type=["pdf", "txt"],
            accept_multiple_files=True,
            key=f"uploader_{st.session_state.uploader_key}",
        )

        if st.button("Process Documents", use_container_width=True):
            if not uploaded_files:
                st.warning("Upload at least one PDF or TXT file before processing.")
            else:
                process_documents(uploaded_files)

        if st.button("Clear Session", use_container_width=True):
            clear_session()
            st.success("Session cleared.")
            st.rerun()

        st.subheader("Status")
        if uploaded_files:
            st.write("Uploaded files:")
            for file in uploaded_files:
                st.write(f"- {file.name}")
        else:
            st.warning("No files uploaded.")

        st.write(f"Chunks: {len(st.session_state.chunks)}")
        if st.session_state.index_ready:
            st.success("Index is ready.")
        else:
            st.warning("Index not ready.")

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant":
                render_sources(message.get("sources", []))

    question = st.chat_input("Ask something about your documents...")
    if question:
        answer_question(question)
        st.rerun()


if __name__ == "__main__":
    main()
