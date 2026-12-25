"""Build a ChromaDB vector index from PDF files in ./docs."""

from __future__ import annotations

import hashlib
import os
import time
from pathlib import Path

import chromadb
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter


# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent

load_dotenv(ROOT / ".env")

DOCS_DIR = ROOT / "docs"
DB_DIR = ROOT / "chroma_db"

COLLECTION_NAME = "taxguide"

EMBED_MODEL = os.getenv(
    "EMBED_MODEL",
    "models/gemini-embedding-001"
)

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
BATCH_SIZE = 50


# --------------------------------------------------
# 2. API KEY CONFIGURATION
# --------------------------------------------------

def get_api_key() -> str:
    """Get Google API key from environment or Streamlit Secrets."""

    api_key = os.getenv("GOOGLE_API_KEY")

    # Streamlit Secrets fallback when running on Streamlit Cloud.
    if not api_key:
        try:
            import streamlit as st
            api_key = st.secrets.get("GOOGLE_API_KEY")
        except Exception:
            api_key = None

    if not api_key:
        raise RuntimeError(
            "GOOGLE_API_KEY is missing. "
            "Configure it in Streamlit Secrets or your local .env file."
        )

    os.environ["GOOGLE_API_KEY"] = api_key

    return api_key


# --------------------------------------------------
# 3. LOAD PDF DOCUMENTS
# --------------------------------------------------

def load_documents():
    """Extract PDF pages and preserve source filenames and page numbers."""

    if not DOCS_DIR.exists():
        raise FileNotFoundError(
            f"Documents folder not found: {DOCS_DIR}"
        )

    pdf_files = sorted(DOCS_DIR.glob("*.pdf"))

    if not pdf_files:
        raise FileNotFoundError(
            f"No PDF files found in {DOCS_DIR}. "
            "Upload your tax guideline PDFs."
        )

    documents = []

    for pdf_path in pdf_files:

        try:
            loader = PyPDFLoader(str(pdf_path))
            pages = loader.load()

            for page in pages:

                # Preserve PDF filename.
                page.metadata["source"] = pdf_path.name

                # Convert zero-based page numbering to one-based.
                page.metadata["page"] = (
                    int(page.metadata.get("page", 0)) + 1
                )

            documents.extend(pages)

            print(
                f"Loaded {len(pages)} pages from {pdf_path.name}"
            )

        except Exception as exc:

            raise RuntimeError(
                f"Failed to read PDF {pdf_path.name}: {exc}"
            ) from exc

    if not documents:
        raise RuntimeError(
            "No PDF pages could be extracted."
        )

    return documents


# --------------------------------------------------
# 4. DOCUMENT CHUNKING
# --------------------------------------------------

def split_documents(documents):
    """Split PDF pages into smaller overlapping text chunks."""

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", " ", ""],
    )

    chunks = splitter.split_documents(documents)

    # Remove empty chunks.
    chunks = [
        chunk for chunk in chunks
        if chunk.page_content.strip()
    ]

    if not chunks:
        raise RuntimeError(
            "No text chunks were generated. "
            "Your PDFs may be scanned and require OCR."
        )

    print(f"Created {len(chunks)} chunks.")

    return chunks


# --------------------------------------------------
# 5. GENERATE STABLE CHUNK IDS
# --------------------------------------------------

def chunk_id(document, chunk_index: int) -> str:
    """Generate a unique and reproducible ID for each chunk."""

    identity = "|".join([
        str(document.metadata.get("source", "")),
        str(document.metadata.get("page", "")),
        str(chunk_index),
        document.page_content,
    ])

    return hashlib.sha256(
        identity.encode("utf-8")
    ).hexdigest()


# --------------------------------------------------
# 6. INITIALIZE GEMINI EMBEDDINGS
# --------------------------------------------------

def create_embeddings():
    """Initialize Google's embedding model."""

    return GoogleGenerativeAIEmbeddings(
        model=EMBED_MODEL
    )


# --------------------------------------------------
# 7. CREATE CHROMADB VECTOR STORE
# --------------------------------------------------

def create_vector_store(chunks, embeddings):
    """Store document embeddings in a persistent ChromaDB collection."""

    DB_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    client = chromadb.PersistentClient(
        path=str(DB_DIR)
    )

    # Delete the old collection before rebuilding.
    try:
        client.delete_collection(
            COLLECTION_NAME
        )
        print("Deleted existing vector collection.")

    except Exception:
        print("No previous collection found. Creating a new one.")

    db = Chroma(
        client=client,
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
    )

    # Add document chunks in batches.
    total_chunks = len(chunks)

    for start in range(0, total_chunks, BATCH_SIZE):

        batch = chunks[
            start:start + BATCH_SIZE
        ]

        batch_ids = [
            chunk_id(chunk, start + offset)
            for offset, chunk in enumerate(batch)
        ]

        db.add_documents(
            documents=batch,
            ids=batch_ids,
        )

        processed = min(
            start + len(batch),
            total_chunks
        )

        print(
            f"Stored {processed}/{total_chunks} chunks."
        )

        if start + BATCH_SIZE < total_chunks:
            time.sleep(1)

    print("\nVector database created successfully!")

    print(f"Database location: {DB_DIR}")

    print(
        f"Total indexed chunks: {total_chunks}"
    )

    return db


# --------------------------------------------------
# 8. MAIN INGESTION PIPELINE
# --------------------------------------------------

def main():
    """Execute the complete PDF-to-vector database pipeline."""

    print("\nStarting TaxGuide AI ingestion...\n")

    # Step 1: Validate API key.
    get_api_key()

    print("Google API key verified.")

    # Step 2: Load PDF documents.
    print("\nLoading PDF documents...")

    pages = load_documents()

    print(
        f"Total PDF pages loaded: {len(pages)}"
    )

    # Step 3: Split documents.
    print("\nSplitting documents into chunks...")

    chunks = split_documents(pages)

    # Step 4: Initialize embeddings.
    print("\nInitializing Gemini embeddings...")

    embeddings = create_embeddings()

    # Step 5: Store embeddings in ChromaDB.
    print("\nCreating ChromaDB vector store...")

    db = create_vector_store(
        chunks,
        embeddings
    )

    # Step 6: Verify database.
    count = db._collection.count()

    if count == 0:
        raise RuntimeError(
            "Vector database creation failed. "
            "No chunks were stored."
        )

    print("\n--------------------------------")
    print("TAXGUIDE AI INGESTION COMPLETED")
    print("--------------------------------")
    print(f"PDF pages: {len(pages)}")
    print(f"Text chunks: {len(chunks)}")
    print(f"Stored vectors: {count}")
    print(f"Database: {DB_DIR}")
    print("--------------------------------\n")

    return db


# --------------------------------------------------
# 9. SCRIPT ENTRY POINT
# --------------------------------------------------

if __name__ == "__main__":
    main()
