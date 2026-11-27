# GST Guide AI

A Streamlit Q&A assistant that retrieves passages from official GST/VAT guideline PDFs and asks Gemini to answer using that context. Retrieved sources are shown with their PDF filename and page number.

## Requirements

- Python 3.10 or newer
- A Google AI Studio API key
- Text-based PDFs placed in `docs/`

Scanned PDFs may need OCR before ingestion.

## Setup (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

Open `.env` and set `GOOGLE_API_KEY` to your key. Optionally set `EMBED_MODEL` or `CHAT_MODEL`; defaults are shown in `.env.example`.

Copy official PDF guidance into `docs/`, then build the vector store and launch the app:

```powershell
python ingest.py
streamlit run app.py
```

Each ingestion run rebuilds the `chroma_db/` collection from the PDFs currently in `docs/`. The vector database is local and excluded from version control.

## How it works

1. `ingest.py` loads PDFs one page at a time, keeping the filename and one-based page number.
2. Page text is split into 1,000-character chunks with 150 characters of overlap.
3. Gemini embeddings are stored in a local Chroma collection in batches.
4. `app.py` retrieves the four most similar chunks for each question.
5. Gemini answers with temperature zero and instructions to use only the retrieved context. The UI shows source filenames, pages, and excerpts.

## Limitations

- Scanned PDFs require OCR before text can be indexed.
- Retrieval uses vector similarity only; there is no hybrid search or re-ranking.
- The answer can only be as complete as the retrieved passages. Check the cited source pages for important tax decisions.
