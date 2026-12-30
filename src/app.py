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
    ":material/policy: Summarize leave policy": "What is the company leave and PTO policy?",
    ":material/security: Security and VPN rules": "What are the security, MFA, and VPN requirements?",
    ":material/receipt_long: Expense reimbursement": "How do expense reimbursements and travel claims work?",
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


def render_background_atmosphere(dimmed: bool) -> None:
    """Render a non-blocking starfield grid and warm bottom wave glow."""
    star_opacity = "0.18" if dimmed else "0.52"
    wave_opacity = "0.22" if dimmed else "0.75"

    st.html(
        f"""
        <style>
            .stApp {{
                background-color: #050507;
            }}
            [data-testid="stHeader"] {{
                background: transparent;
            }}
            .cka-bg-layer {{
                position: fixed;
                inset: 0;
                pointer-events: none;
                z-index: 0;
                overflow: hidden;
            }}
            .cka-stars {{
                position: absolute;
                inset: -20px;
                opacity: {star_opacity};
                background-image:
                    radial-gradient(1px 1px at 24px 36px, rgba(255, 255, 255, 0.55) 100%, transparent),
                    radial-gradient(1px 1px at 96px 84px, rgba(255, 255, 255, 0.30) 100%, transparent),
                    radial-gradient(1.2px 1.2px at 148px 28px, rgba(255, 255, 255, 0.40) 100%, transparent),
                    radial-gradient(1px 1px at 64px 140px, rgba(255, 255, 255, 0.25) 100%, transparent);
                background-size: 180px 180px;
                animation: cka-star-drift 48s linear infinite;
            }}
            .cka-wave-glow {{
                position: absolute;
                left: -12%;
                right: -12%;
                bottom: -140px;
                height: 360px;
                opacity: {wave_opacity};
                background:
                    radial-gradient(60% 70% at 50% 85%, rgba(217, 119, 6, 0.26) 0%, rgba(180, 83, 9, 0.12) 45%, transparent 75%),
                    radial-gradient(45% 55% at 32% 92%, rgba(245, 158, 11, 0.16) 0%, transparent 70%),
                    radial-gradient(45% 55% at 68% 92%, rgba(234, 88, 12, 0.16) 0%, transparent 70%);
                filter: blur(28px);
                animation: cka-wave-float 14s ease-in-out infinite alternate;
            }}
            .cka-wave-line {{
                position: absolute;
                left: -5%;
                right: -5%;
                bottom: 0;
                height: 180px;
                opacity: {wave_opacity};
                animation: cka-wave-float 16s ease-in-out infinite alternate-reverse;
            }}
            .stMainBlockContainer {{
                position: relative;
                z-index: 1;
            }}
            .cka-hero-wrap {{
                text-align: center;
                padding: 4.5rem 1rem 1.75rem 1rem;
            }}
            .cka-hero-title {{
                margin: 0;
                font-size: clamp(2.25rem, 5vw, 3.75rem);
                font-weight: 600;
                line-height: 1.08;
                letter-spacing: -0.03em;
                background: linear-gradient(180deg, #FFFFFF 0%, #9CA3AF 100%);
                -webkit-background-clip: text;
                -webkit-text-fill-color: transparent;
                background-clip: text;
            }}
            .cka-hero-sub {{
                margin: 0.9rem auto 0 auto;
                max-width: 34rem;
                color: #A1A1AA;
                font-size: 0.95rem;
                line-height: 1.5;
            }}
            .st-key-hero_search_box {{
                max-width: 620px;
                margin: 0 auto;
            }}
            .st-key-hero_search_box [data-testid="stChatInput"] {{
                background-color: #0B0B0F;
                border: 1px solid #27272A;
                border-radius: 14px;
                box-shadow: 0 12px 32px rgba(0, 0, 0, 0.55);
            }}
            .st-key-hero_search_box [data-testid="stChatInput"] textarea {{
                padding-left: 2.35rem;
                background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='16' height='16' viewBox='0 0 24 24' fill='none' stroke='%2371717A' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Ccircle cx='11' cy='11' r='8'/%3E%3Cpath d='m21 21-4.3-4.3'/%3E%3C/svg%3E");
                background-repeat: no-repeat;
                background-position: 0.75rem 0.7rem;
            }}
            .st-key-hero_suggestions {{
                max-width: 660px;
                margin: 0.65rem auto 0 auto;
                text-align: center;
            }}
            @keyframes cka-star-drift {{
                0% {{ transform: translate3d(0, 0, 0); }}
                100% {{ transform: translate3d(-45px, -45px, 0); }}
            }}
            @keyframes cka-wave-float {{
                0% {{ transform: translate3d(-1.5%, 4px, 0) scaleY(0.98); }}
                100% {{ transform: translate3d(1.5%, -6px, 0) scaleY(1.03); }}
            }}
            @media (max-width: 640px) {{
                .cka-hero-wrap {{
                    padding-top: 2.5rem;
                }}
            }}
            @media (prefers-reduced-motion: reduce) {{
                .cka-stars,
                .cka-wave-glow,
                .cka-wave-line {{
                    animation: none !important;
                }}
            }}
        </style>
        <div class="cka-bg-layer" aria-hidden="true">
            <div class="cka-stars"></div>
            <div class="cka-wave-glow"></div>
            <svg class="cka-wave-line" viewBox="0 0 1440 200" preserveAspectRatio="none">
                <defs>
                    <linearGradient id="ckaWaveStroke" x1="0%" y1="0%" x2="100%" y2="0%">
                        <stop offset="0%" stop-color="rgba(217, 119, 6, 0)" />
                        <stop offset="30%" stop-color="rgba(245, 158, 11, 0.28)" />
                        <stop offset="50%" stop-color="rgba(251, 191, 36, 0.42)" />
                        <stop offset="70%" stop-color="rgba(234, 88, 12, 0.28)" />
                        <stop offset="100%" stop-color="rgba(217, 119, 6, 0)" />
                    </linearGradient>
                </defs>
                <path
                    d="M0,120 C240,65 480,175 720,120 C960,65 1200,165 1440,110"
                    fill="none"
                    stroke="url(#ckaWaveStroke)"
                    stroke-width="1.6"
                />
            </svg>
        </div>
        """
    )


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
    initial_sidebar_state="collapsed",
)

init_session_state()
settings, embedding_model, vector_store = get_pipeline_components()
pipeline = RAGPipeline(
    settings=settings,
    embedding_model=embedding_model,
    vector_store=vector_store,
)

min_similarity = render_sidebar(pipeline, vector_store)
has_messages = bool(st.session_state.messages)
render_background_atmosphere(dimmed=has_messages)

if not settings.gemini_api_key or settings.gemini_api_key.startswith("your_"):
    st.warning(
        "GEMINI_API_KEY is not configured. Add it to your `.env` file to generate answers.",
        title="API key required",
        icon=":material/key:",
    )

prompt: str | None = None

if not has_messages:
    hero_slot = st.empty()
    with hero_slot.container():
        st.html(
            """
            <div class="cka-hero-wrap">
                <h1 class="cka-hero-title">Ask your<br>documents anything</h1>
                <p class="cka-hero-sub">
                    Open the sidebar in the top-left to upload company PDFs, then ask a question below.
                </p>
            </div>
            """
        )
        with st.container(key="hero_search_box"):
            prompt = st.chat_input(
                "What do you want to know?",
                submit_mode="disable",
                key="chat_input",
            )
        with st.container(key="hero_suggestions"):
            selected = st.pills(
                "Suggested questions",
                list(SUGGESTIONS.keys()),
                label_visibility="collapsed",
                key="starter_suggestions",
            )
        if selected:
            prompt = SUGGESTIONS[selected]

    if prompt:
        hero_slot.empty()
else:
    st.title("Company knowledge assistant", anchor=False)
    st.caption(
        "Grounded answers from your uploaded company PDFs. Open the sidebar to manage documents."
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

    prompt = st.chat_input(
        "What do you want to know?",
        submit_mode="disable",
        key="chat_input",
    )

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
