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
# 1. CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent

load_dotenv(ROOT / ".env")

DOCS_DIR = ROOT / "docs"
DB_DIR = ROOT / "chroma_db"

COLLECTION_NAME = "taxguide"

# Marker is created only after successful ingestion.
SUCCESS_MARKER = ROOT / ".ingestion_complete"

EMBED_MODEL = os.getenv(
    "EMBED_MODEL",
    "models/gemini-embedding-001"
)

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150

# Small batches help control Gemini API request rates.
BATCH_SIZE = 5

# Delay between batches.
BATCH_DELAY = 2

MAX_RETRIES = 6


# --------------------------------------------------
# 2. API KEY
# --------------------------------------------------

def get_api_key():

    api_key = os.getenv("GOOGLE_API_KEY")

    if not api_key:
        raise RuntimeError(
            "GOOGLE_API_KEY is missing. "
            "Configure it in Streamlit Secrets or .env."
        )

    os.environ["GOOGLE_API_KEY"] = api_key

    return api_key


# --------------------------------------------------
# 3. LOAD PDF DOCUMENTS
# --------------------------------------------------

def load_documents():

    if not DOCS_DIR.exists():
        raise FileNotFoundError(
            f"Documents folder not found: {DOCS_DIR}"
        )

    pdf_files = sorted(DOCS_DIR.glob("*.pdf"))

    if not pdf_files:
        raise FileNotFoundError(
            "No PDF files found inside docs/."
        )

    documents = []

    for pdf_path in pdf_files:

        try:

            loader = PyPDFLoader(str(pdf_path))

            pages = loader.load()

            for page in pages:

                page.metadata["source"] = pdf_path.name

                # Convert zero-based to one-based page numbers.
                page.metadata["page"] = (
                    int(page.metadata.get("page", 0)) + 1
                )

            documents.extend(pages)

            print(
                f"Loaded {len(pages)} pages from {pdf_path.name}"
            )

        except Exception as exc:

            raise RuntimeError(
                f"Failed to read {pdf_path.name}: {exc}"
            ) from exc

    if not documents:
        raise RuntimeError("No PDF pages were extracted.")

    return documents


# --------------------------------------------------
# 4. DOCUMENT CHUNKING
# --------------------------------------------------

def split_documents(documents):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", " ", ""],
    )

    chunks = splitter.split_documents(documents)

    chunks = [
        chunk for chunk in chunks
        if chunk.page_content.strip()
    ]

    if not chunks:
        raise RuntimeError(
            "No text extracted. Scanned PDFs may require OCR."
        )

    print(f"Created {len(chunks)} chunks.")

    return chunks


# --------------------------------------------------
# 5. STABLE CHUNK IDS
# --------------------------------------------------

def chunk_id(document, chunk_index):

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
# 6. GEMINI EMBEDDINGS
# --------------------------------------------------

def create_embeddings():

    return GoogleGenerativeAIEmbeddings(
        model=EMBED_MODEL,

        # Limit the number of texts sent per embedding request.
        batch_size=BATCH_SIZE,
    )


# --------------------------------------------------
# 7. RATE LIMIT DETECTION
# --------------------------------------------------

def is_rate_limit_error(exc):

    error_message = str(exc).upper()

    return any(
        keyword in error_message
        for keyword in [
            "429",
            "RESOURCE_EXHAUSTED",
            "RATE LIMIT",
            "QUOTA EXCEEDED",
        ]
    )


# --------------------------------------------------
# 8. ADD DOCUMENTS WITH RETRY
# --------------------------------------------------

def add_batch_with_retry(db, batch, batch_ids):

    for attempt in range(MAX_RETRIES):

        try:

            db.add_documents(
                documents=batch,
                ids=batch_ids,
            )

            return

        except Exception as exc:

            if not is_rate_limit_error(exc):
                raise

            if attempt == MAX_RETRIES - 1:
                raise RuntimeError(
                    "Gemini embedding quota remained exhausted "
                    "after multiple retries. Please try again later."
                ) from exc

            wait_time = min(
                20 * (2 ** attempt),
                120
            )

            print(
                f"Gemini rate limit reached. "
                f"Retrying in {wait_time} seconds. "
                f"Attempt {attempt + 1}/{MAX_RETRIES}"
            )

            time.sleep(wait_time)


# --------------------------------------------------
# 9. CREATE VECTOR DATABASE
# --------------------------------------------------

def create_vector_store(chunks, embeddings):

    DB_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    client = chromadb.PersistentClient(
        path=str(DB_DIR)
    )

    # Remove the previous collection before rebuilding.
    try:

        client.delete_collection(
            COLLECTION_NAME
        )

        print("Previous collection deleted.")

    except Exception:

        print("Creating a new collection.")

    db = Chroma(
        client=client,
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
    )

    total_chunks = len(chunks)

    # Process small batches.
    for start in range(0, total_chunks, BATCH_SIZE):

        batch = chunks[
            start:start + BATCH_SIZE
        ]

        batch_ids = [
            chunk_id(chunk, start + offset)
            for offset, chunk in enumerate(batch)
        ]

        print(
            f"Processing chunks "
            f"{start + 1} to {start + len(batch)} "
            f"of {total_chunks}"
        )

        add_batch_with_retry(
            db,
            batch,
            batch_ids,
        )

        processed = min(
            start + len(batch),
            total_chunks
        )

        print(
            f"Successfully stored {processed}/{total_chunks} chunks."
        )

        if processed < total_chunks:
            time.sleep(BATCH_DELAY)

    return db


# --------------------------------------------------
# 10. MAIN INGESTION PIPELINE
# --------------------------------------------------

def main():

    print("\nStarting TaxGuide AI ingestion...\n")

    # Remove the old success marker first.
    SUCCESS_MARKER.unlink(missing_ok=True)

    # Step 1: Validate API key.
    get_api_key()

    # Step 2: Load PDFs.
    print("Loading PDF documents...")

    pages = load_documents()

    print(f"Total pages: {len(pages)}")

    # Step 3: Chunk documents.
    print("\nSplitting documents...")

    chunks = split_documents(pages)

    # Step 4: Initialize Gemini.
    print("\nInitializing Gemini embeddings...")

    embeddings = create_embeddings()

    # Step 5: Create ChromaDB.
    print("\nCreating vector database...")

    db = create_vector_store(
        chunks,
        embeddings
    )

    # Step 6: Verify stored vectors.
    count = db._collection.count()

    if count != len(chunks):
        raise RuntimeError(
            f"Vector verification failed. "
            f"Expected {len(chunks)}, found {count}."
        )

    # Step 7: Mark ingestion successful.
    SUCCESS_MARKER.write_text(
        f"Indexed {count} chunks successfully.",
        encoding="utf-8"
    )

    print("\n================================")
    print("INGESTION COMPLETED SUCCESSFULLY")
    print("================================")
    print(f"PDF pages: {len(pages)}")
    print(f"Chunks: {len(chunks)}")
    print(f"Stored vectors: {count}")
    print(f"Database: {DB_DIR}")
    print("================================\n")

    return db


if __name__ == "__main__":
    main()