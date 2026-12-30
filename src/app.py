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

SUGGESTIONS_ROW_1: list[tuple[str, str]] = [
    ("Summarize leave policy", "What is the company leave and PTO policy?"),
    ("Security and VPN rules", "What are the security, MFA, and VPN requirements?"),
    ("Expense reimbursement", "How do expense reimbursements and travel claims work?"),
    ("Remote work guidelines", "What is the remote and hybrid work policy?"),
    ("Onboarding checklist", "What are the steps in the new employee onboarding checklist?"),
    ("Holiday calendar", "Which public holidays and company days off are listed?"),
]

SUGGESTIONS_ROW_2: list[tuple[str, str]] = [
    ("Password policy", "What are the password complexity and rotation rules?"),
    ("Health benefits", "What health and insurance benefits are covered?"),
    ("Equipment requests", "How do employees request laptops or office equipment?"),
    ("Incident reporting", "How should security or IT incidents be reported?"),
    ("Travel approval", "What is the approval process for business travel?"),
    ("Performance reviews", "When and how are performance reviews conducted?"),
]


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
    """Render an interactive 40px starfield canvas and warm bottom wave."""
    canvas_opacity = "0.28" if dimmed else "0.95"
    wave_opacity = "0.20" if dimmed else "0.80"

    st.html(
        f"""
        <style>
            @import url('https://fonts.googleapis.com/css2?family=Figtree:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

            html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {{
                background-color: #050507 !important;
                font-family: 'Figtree', sans-serif;
            }}
            [data-testid="stHeader"] {{
                background: transparent !important;
                z-index: 3;
            }}
            [data-testid="stSidebarCollapsedControl"] {{
                visibility: visible !important;
                opacity: 1 !important;
                color: #E4E4E7 !important;
                z-index: 4;
            }}
            .cka-bg-layer {{
                position: fixed;
                inset: 0;
                pointer-events: none !important;
                z-index: 0;
                overflow: hidden;
            }}
            #cka-star-canvas {{
                position: absolute;
                inset: 0;
                width: 100%;
                height: 100%;
                opacity: {canvas_opacity};
                pointer-events: none !important;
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
                pointer-events: none !important;
            }}
            .stMainBlockContainer {{
                position: relative;
                z-index: 1;
                padding-bottom: 1rem !important;
            }}
            .st-key-hero_center {{
                min-height: calc(100vh - 210px);
                display: flex !important;
                flex-direction: column !important;
                justify-content: center !important;
                align-items: center !important;
                gap: 1.5rem;
            }}
            .cka-hero-wrap {{
                text-align: center;
                padding: 0 1rem;
            }}
            .cka-hero-title {{
                margin: 0;
                font-family: 'Figtree', sans-serif;
                font-size: clamp(2.75rem, 6vw, 5rem);
                font-weight: 600;
                line-height: 1.04;
                letter-spacing: -0.035em;
                background: linear-gradient(180deg, #FFFFFF 0%, #8E8E98 100%);
                -webkit-background-clip: text;
                -webkit-text-fill-color: transparent;
                background-clip: text;
            }}
            .st-key-hero_search_box {{
                width: min(400px, calc(100vw - 2rem)) !important;
                max-width: 400px !important;
                margin: 0 auto !important;
            }}
            .st-key-hero_search_box [data-testid="stChatInput"] {{
                background-color: #0B0B0F !important;
                border: 1px solid #27272A !important;
                border-radius: 14px !important;
                height: 56px !important;
                min-height: 56px !important;
                max-height: 56px !important;
                display: flex !important;
                align-items: center !important;
                padding: 0 0.55rem !important;
                box-shadow: 0 12px 34px rgba(0, 0, 0, 0.6);
            }}
            .st-key-hero_search_box [data-testid="stChatInput"] > div {{
                display: flex !important;
                align-items: center !important;
                width: 100% !important;
            }}
            .st-key-hero_search_box [data-testid="stChatInput"] textarea {{
                font-family: 'Figtree', sans-serif !important;
                font-size: 0.94rem !important;
                line-height: 24px !important;
                height: 40px !important;
                min-height: 40px !important;
                max-height: 40px !important;
                padding: 8px 0.75rem !important;
                overflow: hidden !important;
                resize: none !important;
            }}
            .st-key-hero_search_box [data-testid="stChatInputSubmitButton"] {{
                display: flex !important;
                align-items: center !important;
                justify-content: center !important;
                align-self: center !important;
                height: 36px !important;
                width: 36px !important;
                color: #A1A1AA !important;
                margin: 0 !important;
            }}
            .st-key-marquee_wrapper {{
                position: fixed !important;
                left: 0 !important;
                right: 0 !important;
                bottom: 1.15rem !important;
                z-index: 2 !important;
                width: 100vw !important;
                overflow: hidden !important;
                padding: 0.25rem 0 !important;
                mask-image: linear-gradient(90deg, transparent 0%, #000 8%, #000 92%, transparent 100%);
                -webkit-mask-image: linear-gradient(90deg, transparent 0%, #000 8%, #000 92%, transparent 100%);
            }}
            .st-key-marquee_row_1 > div,
            .st-key-marquee_row_2 > div {{
                display: flex !important;
                flex-direction: row !important;
                flex-wrap: nowrap !important;
                align-items: center !important;
                width: max-content !important;
                gap: 0.65rem !important;
                padding: 0.25rem 0 !important;
            }}
            .st-key-marquee_row_1 [data-testid="stElementContainer"],
            .st-key-marquee_row_2 [data-testid="stElementContainer"] {{
                width: auto !important;
                flex: 0 0 auto !important;
            }}
            .st-key-marquee_row_1 > div {{
                animation: cka-marquee-left 42s linear infinite;
            }}
            .st-key-marquee_row_2 > div {{
                animation: cka-marquee-right 46s linear infinite;
            }}
            .st-key-marquee_wrapper:hover .st-key-marquee_row_1 > div,
            .st-key-marquee_wrapper:hover .st-key-marquee_row_2 > div {{
                animation-play-state: paused;
            }}
            .st-key-marquee_wrapper button {{
                font-family: 'JetBrains Mono', monospace !important;
                text-transform: uppercase !important;
                font-size: 0.72rem !important;
                letter-spacing: 0.06em !important;
                background-color: #0B0B0F !important;
                border: 1px solid #27272A !important;
                color: #A1A1AA !important;
                border-radius: 999px !important;
                padding: 0.42rem 0.95rem !important;
                white-space: nowrap !important;
                width: auto !important;
                transition: border-color 0.2s ease, color 0.2s ease, background-color 0.2s ease;
            }}
            .st-key-marquee_wrapper button:hover {{
                color: #FFFFFF !important;
                border-color: #52525B !important;
                background-color: #141419 !important;
            }}
            @keyframes cka-marquee-left {{
                0% {{ transform: translateX(0); }}
                100% {{ transform: translateX(-50%); }}
            }}
            @keyframes cka-marquee-right {{
                0% {{ transform: translateX(-50%); }}
                100% {{ transform: translateX(0); }}
            }}
            @media (max-width: 640px) {{
                .st-key-hero_center {{
                    min-height: calc(100vh - 230px);
                }}
                .cka-hero-title {{
                    font-size: 2.5rem;
                }}
                .st-key-marquee_wrapper {{
                    bottom: 0.75rem !important;
                }}
                .st-key-marquee_wrapper button {{
                    font-size: 0.66rem !important;
                    padding: 0.35rem 0.75rem !important;
                }}
            }}
            @media (prefers-reduced-motion: reduce) {{
                .st-key-marquee_row_1 > div,
                .st-key-marquee_row_2 > div {{
                    animation: none !important;
                }}
            }}
        </style>
        <div class="cka-bg-layer" aria-hidden="true">
            <canvas id="cka-star-canvas"></canvas>
            <div class="cka-wave-glow"></div>
        </div>
        <script>
            (() => {{
                const canvas = document.getElementById("cka-star-canvas");
                if (!canvas) return;
                const ctx = canvas.getContext("2d");
                if (!ctx) return;

                if (window.__ckaStarCleanup) {{
                    window.__ckaStarCleanup();
                }}

                const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
                const GRID = 40;
                const REPEL_RADIUS = 145;
                const REPEL_FORCE = 28;
                let stars = [];
                let mouse = {{ x: -9999, y: -9999, active: false }};
                let rafId = null;

                function buildGrid() {{
                    const dpr = window.devicePixelRatio || 1;
                    const w = window.innerWidth;
                    const h = window.innerHeight;
                    canvas.width = Math.floor(w * dpr);
                    canvas.height = Math.floor(h * dpr);
                    canvas.style.width = w + "px";
                    canvas.style.height = h + "px";
                    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

                    stars = [];
                    const cols = Math.ceil(w / GRID) + 1;
                    const rows = Math.ceil(h / GRID) + 1;
                    for (let r = 0; r < rows; r++) {{
                        for (let c = 0; c < cols; c++) {{
                            const hx = c * GRID + GRID * 0.5;
                            const hy = r * GRID + GRID * 0.5;
                            const shape = (r * 7 + c * 13) % 3; // 0: 4-pt sparkle, 1: plus, 2: diamond
                            stars.push({{
                                hx,
                                hy,
                                x: hx,
                                y: hy,
                                vx: 0,
                                vy: 0,
                                glow: 0,
                                shape,
                                size: 4.2 + ((r + c) % 2) * 0.8, // 8-10px visual span
                                trail: [],
                            }});
                        }}
                    }}
                }}

                function drawShape(x, y, size, shape, color) {{
                    ctx.fillStyle = color;
                    ctx.strokeStyle = color;
                    if (shape === 0) {{
                        // 4-point sparkle star
                        const inner = size * 0.28;
                        ctx.beginPath();
                        ctx.moveTo(x, y - size);
                        ctx.lineTo(x + inner, y - inner);
                        ctx.lineTo(x + size, y);
                        ctx.lineTo(x + inner, y + inner);
                        ctx.lineTo(x, y + size);
                        ctx.lineTo(x - inner, y + inner);
                        ctx.lineTo(x - size, y);
                        ctx.lineTo(x - inner, y - inner);
                        ctx.closePath();
                        ctx.fill();
                    }} else if (shape === 1) {{
                        // Crisp plus/cross star
                        ctx.lineWidth = 1.25;
                        ctx.beginPath();
                        ctx.moveTo(x - size * 0.85, y);
                        ctx.lineTo(x + size * 0.85, y);
                        ctx.moveTo(x, y - size * 0.85);
                        ctx.lineTo(x, y + size * 0.85);
                        ctx.stroke();
                    }} else {{
                        // Diamond star
                        ctx.beginPath();
                        ctx.moveTo(x, y - size * 0.9);
                        ctx.lineTo(x + size * 0.72, y);
                        ctx.lineTo(x, y + size * 0.9);
                        ctx.lineTo(x - size * 0.72, y);
                        ctx.closePath();
                        ctx.fill();
                    }}
                }}

                function renderFrame() {{
                    ctx.clearRect(0, 0, window.innerWidth, window.innerHeight);

                    for (let i = 0; i < stars.length; i++) {{
                        const s = stars[i];

                        if (!reducedMotion && mouse.active) {{
                            const dx = s.x - mouse.x;
                            const dy = s.y - mouse.y;
                            const dist = Math.hypot(dx, dy);
                            if (dist < REPEL_RADIUS && dist > 0.001) {{
                                const strength = 1 - dist / REPEL_RADIUS;
                                const push = strength * REPEL_FORCE;
                                s.vx += (dx / dist) * push * 0.14;
                                s.vy += (dy / dist) * push * 0.14;
                                s.glow = Math.max(s.glow, strength);
                            }}
                        }}

                        // Smooth spring return
                        s.vx += (s.hx - s.x) * 0.065;
                        s.vy += (s.hy - s.y) * 0.065;
                        s.vx *= 0.80;
                        s.vy *= 0.80;
                        s.x += s.vx;
                        s.y += s.vy;
                        s.glow *= 0.93;

                        const moved = Math.hypot(s.x - s.hx, s.y - s.hy);
                        if (!reducedMotion && moved > 0.5) {{
                            s.trail.push({{ x: s.x, y: s.y }});
                            if (s.trail.length > 8) s.trail.shift();
                        }} else if (s.trail.length > 0) {{
                            s.trail.shift();
                        }}

                        if (s.trail.length > 1) {{
                            ctx.lineCap = "round";
                            for (let t = 0; t < s.trail.length - 1; t++) {{
                                const progress = (t + 1) / s.trail.length;
                                const alpha = progress * 0.45 * Math.min(1, s.glow + 0.25);
                                ctx.strokeStyle = `rgba(245, 180, 65, ${{alpha.toFixed(3)}})`;
                                ctx.lineWidth = 1.1 + progress * 1.4;
                                ctx.beginPath();
                                ctx.moveTo(s.trail[t].x, s.trail[t].y);
                                ctx.lineTo(s.trail[t + 1].x, s.trail[t + 1].y);
                                ctx.stroke();
                            }}
                        }}

                        const g = Math.min(1, s.glow);
                        const r = Math.round(145 + g * 106);
                        const gr = Math.round(145 + g * 46);
                        const b = Math.round(155 - g * 105);
                        const a = 0.28 + g * 0.70;
                        drawShape(s.x, s.y, s.size + g * 1.2, s.shape, `rgba(${{r}},${{gr}},${{b}},${{a.toFixed(3)}})`);
                    }}

                    if (!reducedMotion) {{
                        rafId = window.requestAnimationFrame(renderFrame);
                    }}
                }}

                function onMouseMove(e) {{
                    mouse.x = e.clientX;
                    mouse.y = e.clientY;
                    mouse.active = true;
                }}

                function onMouseLeave() {{
                    mouse.active = false;
                }}

                buildGrid();
                renderFrame();

                window.addEventListener("mousemove", onMouseMove, {{ passive: true }});
                window.addEventListener("mouseleave", onMouseLeave);
                window.addEventListener("resize", buildGrid);

                window.__ckaStarCleanup = () => {{
                    if (rafId) window.cancelAnimationFrame(rafId);
                    window.removeEventListener("mousemove", onMouseMove);
                    window.removeEventListener("mouseleave", onMouseLeave);
                    window.removeEventListener("resize", buildGrid);
                }};
            }})();
        </script>
        """,
        unsafe_allow_javascript=True,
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
        with st.container(key="hero_center"):
            st.html(
                """
                <div class="cka-hero-wrap">
                    <h1 class="cka-hero-title">Ask your<br>documents anything</h1>
                </div>
                """
            )
            with st.container(key="hero_search_box"):
                prompt = st.chat_input(
                    "What do you want to know?",
                    submit_mode="disable",
                    key="chat_input",
                )
        with st.container(key="marquee_wrapper"):
            with st.container(key="marquee_row_1", horizontal=True):
                for copy_idx in range(2):
                    for idx, (label, question) in enumerate(SUGGESTIONS_ROW_1):
                        if st.button(label, key=f"suggestion_r1_{copy_idx}_{idx}"):
                            prompt = question
            with st.container(key="marquee_row_2", horizontal=True):
                for copy_idx in range(2):
                    for idx, (label, question) in enumerate(SUGGESTIONS_ROW_2):
                        if st.button(label, key=f"suggestion_r2_{copy_idx}_{idx}"):
                            prompt = question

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
