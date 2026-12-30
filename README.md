# Company Knowledge Assistant – RAG Based AI Application

An AI-powered internal knowledge assistant that lets employees upload company PDF documents and ask questions about their contents, returning grounded answers with document name and page-number citations.

## Features

- **Multi-PDF Upload & Validation**: Upload multiple PDFs at once; invalid, empty, or encrypted files are caught cleanly without crashing.
- **Page-Preserving Chunking**: Extracts text page-by-page with `pypdf` and splits it into overlapping chunks that preserve `source` and `page_number`.
- **Local Semantic Embeddings**: Uses `sentence-transformers` (`all-MiniLM-L6-v2`) locally—no external embedding API calls required.
- **Persistent Vector Search**: Stores embeddings and metadata in `chromadb` (`./data/vector_store`) for fast cosine-similarity search.
- **Grounded Gemini Answers**: Uses the official `google-genai` SDK (`gemini-4-hydrogen`) instructed to answer *only* from retrieved excerpts, and clearly states when information is unavailable.
- **Interactive Chat UI**: Clean Streamlit interface with chat history, collapsible source citations, and one-click chat/knowledge-base reset.

## Architecture & RAG Workflow

```text
[PDF Upload] -> [PyPDF Extractor] -> [Overlapping Chunker] -> [Sentence Transformers] -> [ChromaDB]
                                                                                            |
[Streamlit Chat UI] <- [Gemini API (Grounded Answer + Citations)] <- [Top-K Semantic Search]
```

## Project Structure

```text
RAG/
├── src/
│   ├── __init__.py
│   ├── app.py                 # Streamlit web interface
│   ├── config.py              # Environment variables & validation
│   ├── pdf_loader.py          # PDF validation & page-level extraction
│   ├── chunker.py             # Overlapping text chunker
│   ├── embeddings.py          # Sentence Transformers wrapper
│   ├── vector_store.py        # ChromaDB storage & cosine search
│   └── rag_pipeline.py        # End-to-end ingestion & Gemini Q&A
├── tests/
│   ├── __init__.py
│   ├── test_config.py         # Configuration tests
│   ├── test_pdf_loader.py     # PDF validation & extraction tests
│   ├── test_chunker.py        # Chunking & metadata tests
│   ├── test_embeddings.py     # Embedding wrapper tests
│   ├── test_vector_store.py   # Vector search & filtering tests
│   ├── test_rag_pipeline.py   # RAG pipeline unit tests
│   └── test_end_to_end.py     # End-to-end integration tests
├── data/
│   ├── documents/             # Uploaded / source documents
│   ├── processed/             # Processed intermediate artifacts
│   └── vector_store/          # Local ChromaDB storage (gitignored)
├── .env.example               # Template for environment variables
├── .gitignore
├── requirements.txt
└── README.md
```

## Setup & Installation

1. **Create and activate a virtual environment:**
   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   ```

2. **Install dependencies:**
   ```powershell
   pip install -r requirements.txt
   ```

3. **Configure environment variables:**
   Copy `.env.example` to `.env` and set your Gemini API key:
   ```env
   GEMINI_API_KEY=your_actual_api_key
   ```

| Variable | Default | Description |
| :--- | :--- | :--- |
| `GEMINI_API_KEY` | *(required)* | Your Google Gemini API key |
| `GEMINI_MODEL` | `gemini-4-hydrogen` | Gemini model used for answer generation |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Local Sentence Transformer model |
| `CHUNK_SIZE` | `500` | Max characters per text chunk |
| `CHUNK_OVERLAP` | `100` | Overlapping characters between adjacent chunks |
| `TOP_K` | `4` | Number of chunks retrieved per question |
| `CHROMA_PERSIST_DIR` | `./data/vector_store` | Directory for local ChromaDB storage |

## Running the Application

```powershell
streamlit run src/app.py
```

## Running Tests

```powershell
python -m unittest discover -s tests -v
```
