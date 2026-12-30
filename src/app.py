"""Streamlit web interface for the Company Knowledge Assistant."""

import uuid
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

from src.config import Settings, load_settings
from src.embeddings import EmbeddingModel
from src.rag_pipeline import RAGPipeline, SourceReference
from src.vector_store import VectorStore

SUGGESTIONS: dict[str, str] = {
    ":blue[:material/policy:] Summarize leave policy": "What is the company leave and PTO policy?",
    ":green[:material/security:] Security and VPN rules": "What are the security, MFA, and VPN requirements?",
    ":violet[:material/receipt_long:] Expense reimbursement": "How do expense reimbursements and travel claims work?",
}


@st.cache_resource
def get_pipeline_components() -> tuple[Settings, EmbeddingModel, VectorStore]:
    """Initialize and cache heavy models/clients across Streamlit reruns."""
    settings = load_settings()
    embedding_model = EmbeddingModel(model_name=settings.embedding_model)
    vector_store = VectorStore(
        persist_dir=settings.chroma_persist_dir,
        collection_name=settings.collection_name,
    )
    return settings, embedding_model, vector_store


def init_session_state() -> None:
    """Ensure chat history and uploaded document tracking exist in session state."""
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("uploaded_docs", [])


def render_sources(sources: list[SourceReference]) -> None:
    """Display deduplicated document and page references beneath an answer."""
    if not sources:
        return
    with st.expander(f"Sources ({len(sources)})", icon=":material/source:", expanded=False):
        for ref in sources:
            st.markdown(
                f"- **{ref.source}** — Page {ref.page_number} "
                f"(similarity: `{ref.similarity:.2f}`)"
            )


def render_sidebar(pipeline: RAGPipeline, vector_store: VectorStore) -> float:
    """Render PDF upload controls, document list, search settings, and reset actions."""
    with st.sidebar:
        st.header("Company documents", anchor=False)
        uploaded_files = st.file_uploader(
            "Upload PDF files",
            type=["pdf"],
            accept_multiple_files=True,
            help="Upload one or more company PDFs (handbooks, policies, SOPs).",
            key="pdf_uploader",
        )

        if st.button(
            "Process and index PDFs",
            icon=":material/upload_file:",
            width="stretch",
            type="primary",
            key="process_pdfs",
        ):
            if not uploaded_files:
                st.warning("Select at least one PDF file first.", icon=":material/warning:")
            else:
                with st.spinner("Extracting text and indexing chunks..."):
                    file_inputs = [(f, f.name) for f in uploaded_files]
                    added_count, errors = pipeline.ingest_pdfs(file_inputs)

                for err in errors:
                    st.error(err, icon=":material/error:")

                if added_count > 0:
                    for f in uploaded_files:
                        if f.name not in st.session_state.uploaded_docs:
                            st.session_state.uploaded_docs.append(f.name)
                    st.success(
                        f"Indexed {added_count} text chunks.",
                        icon=":material/check_circle:",
                    )

        st.divider()
        with st.container(border=True):
            st.metric("Indexed chunks", vector_store.count())
            if st.session_state.uploaded_docs:
                st.caption("Uploaded this session:")
                for doc_name in st.session_state.uploaded_docs:
                    st.markdown(f":material/description: `{doc_name}`")
            else:
                st.caption("No documents uploaded in this session yet.")

        with st.expander("Search settings", icon=":material/tune:", expanded=False):
            min_similarity = st.slider(
                "Minimum similarity threshold",
                min_value=0.0,
                max_value=0.8,
                value=0.25,
                step=0.05,
                help="Higher values require closer semantic matches before answering.",
                key="min_similarity",
            )

        st.divider()
        if st.button(
            "Clear chat history",
            icon=":material/delete_sweep:",
            width="stretch",
            key="clear_chat",
        ):
            st.session_state.messages = []
            st.rerun()

        if st.button(
            "Reset knowledge base",
            icon=":material/restart_alt:",
            width="stretch",
            key="reset_kb",
        ):
            vector_store.clear()
            st.session_state.uploaded_docs = []
            st.rerun()

    return min_similarity


st.set_page_config(
    page_title="Company knowledge assistant",
    page_icon=":material/menu_book:",
    layout="wide",
)

init_session_state()
settings, embedding_model, vector_store = get_pipeline_components()
pipeline = RAGPipeline(
    settings=settings,
    embedding_model=embedding_model,
    vector_store=vector_store,
)

min_similarity = render_sidebar(pipeline, vector_store)

st.title("Company knowledge assistant", anchor=False)
st.caption(
    "Upload internal company PDFs in the sidebar and ask questions grounded in their contents."
)

if not settings.gemini_api_key or settings.gemini_api_key == "your_gemini_api_key_here":
    st.warning(
        "GEMINI_API_KEY is not configured. Add it to your `.env` file to generate answers.",
        title="API key required",
        icon=":material/key:",
    )

# Display existing conversation history.
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            if msg.get("sources"):
                render_sources(msg["sources"])
            st.feedback(
                "thumbs",
                key=f"feedback_{msg['id']}",
                persist_state="session",
            )

# Chat input and start-screen suggestion chips.
prompt = st.chat_input(
    "Ask a question about your company documents...",
    submit_mode="disable",
    key="chat_input",
)

if not st.session_state.messages:
    suggestions_slot = st.empty()
    with suggestions_slot.container():
        st.caption("Try asking:")
        selected = st.pills(
            "Suggested questions",
            list(SUGGESTIONS.keys()),
            label_visibility="collapsed",
            key="starter_suggestions",
        )
    if selected:
        prompt = SUGGESTIONS[selected]
    if prompt:
        suggestions_slot.empty()

if prompt:
    user_msg = {"id": uuid.uuid4().hex, "role": "user", "content": prompt}
    st.session_state.messages.append(user_msg)
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        try:
            with st.status(":shimmer[Searching company documents...]", type="compact") as status:
                response = pipeline.answer_question(prompt, min_similarity=min_similarity)
                if response.found_context:
                    status.update(
                        label=f"Retrieved {len(response.sources)} matching source(s)",
                        state="complete",
                    )
                else:
                    status.update(label="No matching excerpts found", state="complete")

            st.markdown(response.answer)
            render_sources(response.sources)

            assistant_id = uuid.uuid4().hex
            st.feedback(
                "thumbs",
                key=f"feedback_{assistant_id}",
                persist_state="session",
            )
            st.session_state.messages.append(
                {
                    "id": assistant_id,
                    "role": "assistant",
                    "content": response.answer,
                    "sources": response.sources,
                }
            )
        except ValueError as exc:
            st.error(f"Configuration or input error: {exc}", icon=":material/error:")
        except Exception as exc:
            st.error(f"Failed to generate answer: {exc}", icon=":material/error:")
