import os
import tempfile

import streamlit as st
from dotenv import load_dotenv

from rag_core import index_pdf, make_chain

load_dotenv()

st.set_page_config(page_title="CourseMate AI", page_icon="📚")
st.title("CourseMate AI")
st.caption("Ask questions and get answers grounded in your uploaded PDF.")

if "store" not in st.session_state:
    st.session_state.store = None
if "messages" not in st.session_state:
    st.session_state.messages = []
if "doc_name" not in st.session_state:
    st.session_state.doc_name = None

with st.sidebar:
    st.header("Document settings")
    api_key = os.getenv("GOOGLE_API_KEY")
    if api_key:
        st.caption("Google API key loaded from .env.")
    else:
        st.warning("Set GOOGLE_API_KEY in .env to use Gemini.")

    upload = st.file_uploader("Upload a PDF", type=["pdf"])
    chunk_size = st.number_input(
        "Chunk size", min_value=200, max_value=3000, value=1000, step=100
    )
    overlap = st.number_input(
        "Chunk overlap", min_value=0, max_value=1000, value=200, step=50
    )
    k = st.slider("Retrieved passages", min_value=1, max_value=10, value=4)

    if st.button("Index PDF", type="primary", disabled=upload is None):
        if not api_key:
            st.error("Enter your Google API key first.")
        elif overlap >= chunk_size:
            st.error("Chunk overlap must be smaller than chunk size.")
        else:
            temp_path = None
            try:
                with st.spinner("Reading and indexing the PDF..."):
                    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                        tmp.write(upload.getvalue())
                        temp_path = tmp.name

                    pages, count, store = index_pdf(
                        temp_path,
                        db_dir="chroma_db",
                        chunk_size=int(chunk_size),
                        chunk_overlap=int(overlap),
                    )

                st.session_state.store = store
                st.session_state.doc_name = upload.name
                st.session_state.messages = []
                st.success(f"Indexed {pages} pages into {count} passages.")
            except Exception as exc:
                st.error(f"Could not index the PDF: {exc}")
            finally:
                if temp_path and os.path.exists(temp_path):
                    os.unlink(temp_path)

if st.session_state.doc_name:
    st.caption(f"Current PDF: {st.session_state.doc_name}")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            with st.expander("Sources"):
                st.write(", ".join(message["sources"]))

question = st.chat_input(
    "Ask a question about the PDF...",
    disabled=st.session_state.store is None,
)

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            chain, retriever = make_chain(st.session_state.store, k=int(k))
            answer = st.write_stream(chain.stream(question))
            docs = retriever.invoke(question)

            pages = sorted(
                {int(doc.metadata.get("page", 0)) + 1 for doc in docs}
            )
            source_labels = [f"PDF page {page}" for page in pages]
            with st.expander("Sources"):
                for doc in docs:
                    page = int(doc.metadata.get("page", 0)) + 1
                    st.markdown(f"**PDF page {page}**")
                    st.write(doc.page_content[:1200])

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": answer,
                    "sources": source_labels,
                }
            )
        except Exception as exc:
            st.error(f"Could not answer that question: {exc}")
