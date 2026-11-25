"""Build a Chroma index from PDF files in ./docs."""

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

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")
DOCS_DIR = ROOT / "docs"
DB_DIR = ROOT / "chroma_db"
COLLECTION_NAME = "taxguide"
EMBED_MODEL = os.getenv("EMBED_MODEL", "models/gemini-embedding-001")


def load_documents():
    """Load PDF pages, recording a portable source name and one-based page."""
    pdf_files = sorted(DOCS_DIR.glob("*.pdf"))
    if not pdf_files:
        raise SystemExit(f"No PDFs found in {DOCS_DIR}. Add PDFs and run ingestion again.")

    documents = []
    for pdf_path in pdf_files:
        pages = PyPDFLoader(str(pdf_path)).load()
        for page in pages:
            page.metadata["source"] = pdf_path.name
            # PyPDFLoader reports zero-based page numbers; display one-based numbers.
            page.metadata["page"] = int(page.metadata.get("page", 0)) + 1
        documents.extend(pages)
        print(f"Loaded {len(pages)} pages from {pdf_path.name}")
    return documents


def chunk_id(document, chunk_index: int) -> str:
    """Return a stable ID so identical chunks have predictable identities."""
    identity = "|".join(
        [
            str(document.metadata.get("source", "")),
            str(document.metadata.get("page", "")),
            str(chunk_index),
            document.page_content,
        ]
    )
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()


def main() -> None:
    if not os.getenv("GOOGLE_API_KEY"):
        raise SystemExit("GOOGLE_API_KEY is missing. Add it to your .env file first.")

    pages = load_documents()
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    chunks = splitter.split_documents(pages)
    print(f"Created {len(chunks)} chunks")
    if not chunks:
        raise SystemExit("No text was extracted from the PDFs. Scanned PDFs may need OCR.")

    embeddings = GoogleGenerativeAIEmbeddings(model=EMBED_MODEL)

    # Rebuild the collection so removed or changed PDFs don't leave stale chunks.
    DB_DIR.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(DB_DIR))
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass
    db = Chroma(
        client=client,
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
    )

    batch_size = 50
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        batch_ids = [chunk_id(chunk, start + offset) for offset, chunk in enumerate(batch)]
        db.add_documents(batch, ids=batch_ids)
        print(f"Stored {min(start + len(batch), len(chunks))}/{len(chunks)} chunks")
        if start + batch_size < len(chunks):
            time.sleep(1)  # gentle pacing for API rate limits

    print(f"Done. Vector store saved in {DB_DIR}")


if __name__ == "__main__":
    main()
