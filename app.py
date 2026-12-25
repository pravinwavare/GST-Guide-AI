"""GST Guide AI - RAG-based tax document assistant."""

from __future__ import annotations

import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_google_genai import (
    ChatGoogleGenerativeAI,
    GoogleGenerativeAIEmbeddings,
)


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent

load_dotenv(ROOT / ".env")

DB_DIR = ROOT / "chroma_db"

COLLECTION_NAME = "taxguide"

SUCCESS_MARKER = ROOT / ".ingestion_complete"

EMBED_MODEL = os.getenv(
    "EMBED_MODEL",
    "models/gemini-embedding-001"
)

CHAT_MODEL = os.getenv(
    "CHAT_MODEL",
    "gemini-3.8-flash"
)

TOP_K = 4


# --------------------------------------------------
# 2. RAG PROMPT
# --------------------------------------------------

PROMPT = """
You are GST Guide AI, an assistant that answers questions about GST.

Rules:
1. Answer only using the supplied context.
2. Do not use outside knowledge.
3. If the answer is not available in the context, say:
   "I could not find this in the provided documents."
4. Do not guess or invent information.
5. Keep answers short and clear.
6. Do not invent citations.

Context:
{context}

Question:
{question}

Answer:
"""


# --------------------------------------------------
# 3. API KEY
# --------------------------------------------------

def get_api_key():

    api_key = None

    try:
        api_key = st.secrets.get("GOOGLE_API_KEY")
    except Exception:
        pass

    if not api_key:
        api_key = os.getenv("GOOGLE_API_KEY")

    if not api_key:
        raise RuntimeError(
            "GOOGLE_API_KEY is missing. "
            "Configure it in Streamlit Secrets."
        )

    os.environ["GOOGLE_API_KEY"] = api_key

    return api_key


# --------------------------------------------------
# 4. BUILD VECTOR DATABASE
# --------------------------------------------------

def build_vector_store():

    st.info(
        "First-time setup: Building the vector database "
        "from your PDF documents. Please wait..."
    )

    import ingest

    ingest.main()


# --------------------------------------------------
# 5. LOAD COMPONENTS
# --------------------------------------------------

@st.cache_resource
def load_components():

    # Validate API key.
    get_api_key()

    # Check whether successful ingestion was completed.
    if not SUCCESS_MARKER.exists():

        build_vector_store()

    # Verify database directory.
    if not DB_DIR.exists():

        raise RuntimeError(
            "ChromaDB directory is missing."
        )

    # Initialize embeddings.
    embeddings = GoogleGenerativeAIEmbeddings(
        model=EMBED_MODEL,
        batch_size=5,
    )

    # Connect to ChromaDB.
    db = Chroma(
        persist_directory=str(DB_DIR),
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
    )

    # Verify stored vectors.
    count = db._collection.count()

    if count == 0:

        SUCCESS_MARKER.unlink(missing_ok=True)

        raise RuntimeError(
            "Vector database is empty. "
            "Please restart the application to rebuild it."
        )

    # Initialize Gemini chat model.
    llm = ChatGoogleGenerativeAI(
        model=CHAT_MODEL,
        temperature=0,
    )

    return db, llm


# --------------------------------------------------
# 6. ANSWER GENERATION
# --------------------------------------------------

def answer(question: str):

    db, llm = load_components()

    # Retrieve relevant chunks.
    documents = db.similarity_search(
        question,
        k=TOP_K,
    )

    if not documents:

        return (
            "I could not find this in the provided documents.",
            [],
        )

    # Build context.
    context = "\n\n".join(
        f"[Source: {doc.metadata.get('source', 'Unknown PDF')} "
        f"| Page: {doc.metadata.get('page', '?')}]\n"
        f"{doc.page_content}"
        for doc in documents
    )

    # Generate grounded answer.
    response = llm.invoke(
        PROMPT.format(
            context=context,
            question=question,
        )
    )

    content = response.content

    if isinstance(content, list):

        content = "\n".join(
            part.get("text", "")
            if isinstance(part, dict)
            else str(part)
            for part in content
        )

    return str(content), documents


# --------------------------------------------------
# 7. SOURCE FORMATTING
# --------------------------------------------------

def source_label(document):

    source = document.metadata.get(
        "source",
        "Unknown PDF"
    )

    page = document.metadata.get(
        "page",
        "?"
    )

    return f"{source}, page {page}"


def get_sources(documents):

    sources = []
    seen = set()

    for document in documents:

        label = source_label(document)

        if label in seen:
            continue

        seen.add(label)

        excerpt = document.page_content[:300].strip()

        sources.append({
            "label": label,
            "excerpt": excerpt,
        })

    return sources


# --------------------------------------------------
# 8. STREAMLIT INTERFACE
# --------------------------------------------------

st.set_page_config(
    page_title="GST Guide AI",
    page_icon="🧾",
    layout="centered",
)

st.title("🧾 GST Guide AI")

st.caption(
    "Ask questions about GST. "
    "Answers are grounded in your PDF documents."
)

st.info(
    "This assistant provides document-based information "
    "and is not a substitute for professional tax or legal advice."
)


# --------------------------------------------------
# 9. CHAT HISTORY
# --------------------------------------------------

if "messages" not in st.session_state:

    st.session_state.messages = []


for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.write(message["content"])

        if (
            message["role"] == "assistant"
            and message.get("sources")
        ):

            with st.expander("📚 Sources"):

                for source in message["sources"]:

                    st.markdown(
                        f"**{source['label']}**"
                    )

                    st.caption(
                        source["excerpt"]
                    )


# --------------------------------------------------
# 10. USER INPUT
# --------------------------------------------------

question = st.chat_input(
    "Ask a GST-related question..."
)


if question:

    st.session_state.messages.append({
        "role": "user",
        "content": question,
    })

    with st.chat_message("user"):

        st.write(question)

    with st.chat_message("assistant"):

        try:

            with st.spinner(
                "Searching documents and generating answer..."
            ):

                reply, documents = answer(question)

                sources = get_sources(documents)

            st.write(reply)

            if sources:

                with st.expander("📚 Sources"):

                    for source in sources:

                        st.markdown(
                            f"**{source['label']}**"
                        )

                        st.caption(
                            source["excerpt"]
                            + (
                                "..."
                                if len(source["excerpt"]) == 300
                                else ""
                            )
                        )

            st.session_state.messages.append({
                "role": "assistant",
                "content": reply,
                "sources": sources,
            })

        except Exception as exc:

            st.error(
                f"Something went wrong: {exc}"
            )