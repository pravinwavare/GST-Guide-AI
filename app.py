"""Streamlit Q&A over locally indexed tax guidance PDFs."""

from __future__ import annotations

import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")
DB_DIR = ROOT / "chroma_db"
COLLECTION_NAME = "taxguide"
EMBED_MODEL = os.getenv("EMBED_MODEL", "models/gemini-embedding-001")
CHAT_MODEL = os.getenv("CHAT_MODEL", "gemini-3.8-flash")
TOP_K = 4

PROMPT = """You are TaxGuide AI, an assistant that answers questions about tax rules.
Answer only from the supplied context. If the context does not contain the answer,
say: "I could not find this in the provided documents." Do not guess or rely on
outside knowledge. Keep the answer short and clear. Do not invent citations.

Context:
{context}

Question: {question}

Answer:"""


@st.cache_resource
def load_components():
    if not os.getenv("GOOGLE_API_KEY"):
        raise RuntimeError("GOOGLE_API_KEY is missing. Add it to .env and restart the app.")
    if not DB_DIR.exists():
        raise RuntimeError("The vector store is missing. Run `python ingest.py` first.")

    embeddings = GoogleGenerativeAIEmbeddings(model=EMBED_MODEL)
    db = Chroma(
        persist_directory=str(DB_DIR),
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
    )
    if db._collection.count() == 0:
        raise RuntimeError("The vector store is empty. Add PDFs to docs/ and run `python ingest.py`.")
    llm = ChatGoogleGenerativeAI(model=CHAT_MODEL, temperature=0)
    return db, llm


def answer(question: str):
    db, llm = load_components()
    documents = db.similarity_search(question, k=TOP_K)
    context = "\n\n".join(
        f"[{doc.metadata.get('source', 'Unknown PDF')} p.{doc.metadata.get('page', '?')}]\n"
        f"{doc.page_content}"
        for doc in documents
    )
    response = llm.invoke(PROMPT.format(context=context, question=question))
    content = response.content
    if isinstance(content, list):
        content = "\n".join(
            part.get("text", "") if isinstance(part, dict) else str(part)
            for part in content
        )
    return str(content), documents


def source_label(document) -> str:
    return f"{document.metadata.get('source', 'Unknown PDF')}, page {document.metadata.get('page', '?')}"


st.set_page_config(page_title="TaxGuide AI", page_icon="🧾")
st.title("🧾 TaxGuide AI")
st.caption("Ask questions about GST/VAT. Answers are grounded in your PDFs, with sources.")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])
        if message["role"] == "assistant" and message.get("sources"):
            with st.expander("Sources"):
                for source in message["sources"]:
                    st.markdown(f"**{source['label']}**")
                    st.caption(source["excerpt"])

question = st.chat_input("e.g. What is the GST rate on software services?")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.write(question)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching documents..."):
                reply, documents = answer(question)
            st.write(reply)
            seen = set()
            sources = []
            for document in documents:
                label = source_label(document)
                if label in seen:
                    continue
                seen.add(label)
                sources.append({"label": label, "excerpt": document.page_content[:300].strip()})
            if sources:
                with st.expander("Sources"):
                    for source in sources:
                        st.markdown(f"**{source['label']}**")
                        st.caption(source["excerpt"] + ("…" if len(source["excerpt"]) == 300 else ""))
            st.session_state.messages.append(
                {"role": "assistant", "content": reply, "sources": sources}
            )
        except Exception as exc:
            st.error(str(exc))
