# 📚 Company Knowledge Assistant

AI-powered RAG assistant that lets employees upload company PDFs and ask questions with grounded, page-cited answers.

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-UI-FF4B4B?logo=streamlit&logoColor=white)
![PyPDF](https://img.shields.io/badge/PyPDF-Extraction-2B5B84)
![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector_Store-F59E0B)
![Gemini](https://img.shields.io/badge/Gemini_API-gemini--4--hydrogen-4285F4?logo=googlegemini&logoColor=white)

## ✨ Features
- **Multi-PDF Upload & Validation:** Upload multiple PDFs via the hero dropzone or sidebar; invalid, empty, or encrypted files are handled gracefully.
- **Page-Preserving Chunking:** Extracts text page-by-page (`pypdf`) and splits into overlapping chunks (`500` chars, `100` overlap) with source & page metadata.
- **Local Semantic Search:** Generates normalized embeddings locally (`all-MiniLM-L6-v2`) and queries ChromaDB (`cosine` similarity) with an adjustable threshold.
- **Grounded Gemini Answers:** Answers strictly from retrieved excerpts using `google-genai` (`gemini-4-hydrogen`, `store=False`) and states when info is unavailable.
- **Interactive Chat UI:** Dark starfield interface with collapsible sidebar, `/` search shortcut, source citations, and thumbs feedback.

## 🛠 Tech stack
- **Frontend:** Streamlit (`src/app.py`, `.streamlit/config.toml`)
- **PDF & Chunking:** PyPDF + custom overlapping chunker
- **Embeddings & Vector DB:** Sentence Transformers + ChromaDB (`./data/vector_store`)
- **LLM & Config:** Google Gemini (`google-genai`) + `python-dotenv`

## 🚀 Setup
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env   # Add your GEMINI_API_KEY
streamlit run src/app.py
```
Run tests: `python -m pytest -v`

## 📁 Structure
```text
├── .streamlit/config.toml     # Dark theme & typography
├── src/
│   ├── app.py                 # Streamlit chat & upload UI
│   ├── config.py              # Environment & validation
│   ├── pdf_loader.py          # PDF validation & extraction
│   ├── chunker.py             # Overlapping text chunker
│   ├── embeddings.py          # Sentence Transformers wrapper
│   ├── vector_store.py        # ChromaDB storage & search
│   └── rag_pipeline.py        # End-to-end RAG & Gemini Q&A
├── tests/                     # Unit, integration & AppTest UI tests
├── data/vector_store/         # Local ChromaDB persistence (gitignored)
├── .env.example
└── requirements.txt
```

## 📸 Screenshot
![Company Knowledge Assistant Demo](docs/demo.jpg)

## 👩‍💻 Author
Built with ❤️ as a modular, beginner-friendly RAG application.

## Website Link
https://company-knowledge-assistant-rag-based-ai-application.streamlit.app/