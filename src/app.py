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
    st.session_state.setdefault("hero_ingested_files", set())


def ingest_uploaded_files(pipeline: RAGPipeline, uploaded_files: list) -> tuple[int, list[str]]:
    """Run PDF ingestion and record newly indexed filenames in session state."""
    file_inputs = [(f, f.name) for f in uploaded_files]
    added_count, errors = pipeline.ingest_pdfs(file_inputs)
    if added_count > 0:
        for f in uploaded_files:
            if f.name not in st.session_state.uploaded_docs:
                st.session_state.uploaded_docs.append(f.name)
    return added_count, errors


def render_background_atmosphere(dimmed: bool) -> None:
    """Render an interactive 40px starfield canvas, warm wave, and '/' shortcut."""
    canvas_opacity = "0.28" if dimmed else "0.95"
    wave_opacity = "0.20" if dimmed else "0.80"

    st.html(
        f"""
        <style>
            @import url('https://fonts.googleapis.com/css2?family=Figtree:wght@400;500;600;700&display=swap');

            html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"], [data-testid="stSidebar"] {{
                background-color: #050507 !important;
                font-family: 'Figtree', sans-serif !important;
            }}
            .stApp p, .stApp label, .stApp button, .stApp input, .stApp textarea, .stApp h1, .stApp h2, .stApp h3 {{
                font-family: 'Figtree', sans-serif;
            }}
            [data-testid="stSidebar"] {{
                font-size: 18px !important;
            }}
            [data-testid="stSidebar"][aria-expanded="true"] {{
                width: 320px !important;
                min-width: 320px !important;
            }}
            [data-testid="stSidebar"][aria-expanded="true"] > div:first-child {{
                width: 320px !important;
            }}
            [data-testid="stSidebar"][aria-expanded="false"] {{
                width: 0 !important;
                min-width: 0 !important;
            }}
            [data-testid="stSidebar"] [data-testid="stVerticalBlock"] {{
                gap: 0.9rem !important;
            }}
            [data-testid="stSidebar"] h1,
            [data-testid="stSidebar"] h2 {{
                font-family: 'Figtree', sans-serif !important;
                font-size: 24px !important;
                font-weight: 700 !important;
                line-height: 1.15 !important;
                white-space: nowrap !important;
                background: linear-gradient(180deg, #FFFFFF 0%, #8E8E98 100%);
                -webkit-background-clip: text;
                -webkit-text-fill-color: transparent;
                background-clip: text;
            }}
            [data-testid="stSidebar"] label,
            [data-testid="stSidebar"] label p,
            [data-testid="stSidebar"] button,
            [data-testid="stSidebar"] button p,
            [data-testid="stSidebar"] [data-testid="stExpander"] summary,
            [data-testid="stSidebar"] [data-testid="stExpander"] summary p {{
                font-size: 18px !important;
                font-weight: 500 !important;
                margin: 0 !important;
            }}
            [data-testid="stSidebar"] [data-testid="stCaptionContainer"],
            [data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {{
                font-size: 15px !important;
                font-weight: 400 !important;
                color: #A1A1AA !important;
            }}
            [data-testid="stSidebar"] [data-testid="stMetricValue"] {{
                font-family: 'Figtree', sans-serif !important;
                font-size: 44px !important;
                font-weight: 700 !important;
                line-height: 1.1 !important;
            }}
            [data-testid="stSidebar"] button,
            [data-testid="stSidebar"] [data-testid="stExpander"] summary {{
                min-height: 52px !important;
                height: 52px !important;
                width: 100% !important;
                display: flex !important;
                align-items: center !important;
                justify-content: flex-start !important;
                gap: 0.6rem !important;
                padding: 0 1rem !important;
                border-radius: 14px !important;
                transition: border-color 0.25s ease, box-shadow 0.25s ease, background-color 0.25s ease;
            }}
            [data-testid="stSidebar"] [data-testid="stVerticalBlockBorderWrapper"],
            [data-testid="stSidebar"] [data-testid="stExpander"] {{
                min-height: 52px !important;
                border-radius: 14px !important;
                transition: border-color 0.25s ease, box-shadow 0.25s ease, background-color 0.25s ease;
            }}
            [data-testid="stSidebar"] button:hover,
            [data-testid="stSidebar"] [data-testid="stVerticalBlockBorderWrapper"]:hover,
            [data-testid="stSidebar"] [data-testid="stExpander"]:hover {{
                border-color: rgba(245, 180, 65, 0.55) !important;
                box-shadow: 0 0 18px rgba(245, 158, 11, 0.16) !important;
            }}
            [data-testid="stHeader"] {{
                background: transparent !important;
                z-index: 3;
            }}
            [data-testid="stSidebarCollapsedControl"] {{
                position: fixed !important;
                top: 0.75rem !important;
                left: 0.75rem !important;
                visibility: visible !important;
                opacity: 1 !important;
                color: #E4E4E7 !important;
                z-index: 5 !important;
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
                width: 100% !important;
                padding-bottom: 1rem !important;
            }}
            .st-key-hero_center {{
                width: 100% !important;
                max-width: 100% !important;
                min-height: calc(100vh - 160px);
                display: flex !important;
                flex-direction: column !important;
                justify-content: center !important;
                align-items: center !important;
                text-align: center !important;
                gap: 1.5rem;
            }}
            .st-key-hero_center > div {{
                width: 100% !important;
                display: flex !important;
                flex-direction: column !important;
                align-items: center !important;
            }}
            .st-key-hero_center [data-testid="stElementContainer"] {{
                width: 100% !important;
                display: flex !important;
                justify-content: center !important;
            }}
            .cka-hero-wrap {{
                text-align: center;
                padding: 0 1rem;
                animation: cka-fade-up 0.65s cubic-bezier(0.16, 1, 0.3, 1) both;
            }}
            .cka-hero-title {{
                margin: 0;
                padding-bottom: 0.14em;
                font-family: 'Figtree', sans-serif !important;
                font-size: clamp(56px, 7vw, 112px);
                font-weight: 600;
                line-height: 1.1;
                letter-spacing: -0.035em;
                background: linear-gradient(180deg, #FFFFFF 0%, #8E8E98 100%);
                -webkit-background-clip: text;
                -webkit-text-fill-color: transparent;
                background-clip: text;
            }}
            .st-key-hero_search_box {{
                width: min(600px, 92vw) !important;
                max-width: 600px !important;
                margin: 0 auto 0.25rem auto !important;
                animation: cka-fade-up 0.65s cubic-bezier(0.16, 1, 0.3, 1) 0.10s both;
            }}
            .st-key-hero_search_box [data-testid="stChatInput"] {{
                background-color: #0B0B0F !important;
                border: 1px solid #27272A !important;
                border-radius: 16px !important;
                width: 100% !important;
                height: 64px !important;
                min-height: 64px !important;
                max-height: 64px !important;
                display: flex !important;
                flex-direction: row !important;
                flex-wrap: nowrap !important;
                align-items: center !important;
                padding: 0 0.75rem !important;
                box-shadow: 0 12px 34px rgba(0, 0, 0, 0.6);
                transition: border-color 0.25s ease, box-shadow 0.25s ease;
            }}
            .st-key-hero_search_box [data-testid="stChatInput"]:focus-within {{
                border-color: rgba(245, 180, 65, 0.55) !important;
                box-shadow:
                    0 0 0 1px rgba(245, 180, 65, 0.35),
                    0 0 28px rgba(245, 158, 11, 0.18),
                    0 12px 34px rgba(0, 0, 0, 0.6) !important;
            }}
            .st-key-hero_search_box [data-testid="stChatInput"] > div {{
                display: flex !important;
                flex-direction: row !important;
                flex-wrap: nowrap !important;
                align-items: center !important;
                flex: 1 1 auto !important;
                min-width: 0 !important;
                width: 100% !important;
                border: none !important;
                box-shadow: none !important;
                background: transparent !important;
            }}
            .st-key-hero_search_box [data-testid="stChatInput"] > div > div {{
                display: flex !important;
                align-items: center !important;
                flex: 1 1 auto !important;
                min-width: 0 !important;
                border: none !important;
                box-shadow: none !important;
                background: transparent !important;
            }}
            .st-key-hero_search_box [data-testid="stChatInput"] textarea {{
                flex: 1 1 auto !important;
                min-width: 0 !important;
                font-family: 'Figtree', sans-serif !important;
                font-size: 18px !important;
                line-height: 26px !important;
                height: 44px !important;
                min-height: 44px !important;
                max-height: 44px !important;
                padding: 9px 0.75rem !important;
                white-space: nowrap !important;
                overflow: hidden !important;
                text-overflow: ellipsis !important;
                resize: none !important;
                border: none !important;
                box-shadow: none !important;
                background: transparent !important;
            }}
            .st-key-hero_search_box [data-testid="stChatInput"] textarea::placeholder {{
                white-space: nowrap !important;
                overflow: hidden !important;
                text-overflow: ellipsis !important;
            }}
            .st-key-hero_search_box [data-testid="stChatInputSubmitButton"] {{
                flex: 0 0 auto !important;
                display: flex !important;
                align-items: center !important;
                justify-content: center !important;
                align-self: center !important;
                position: static !important;
                height: 40px !important;
                width: 40px !important;
                color: #A1A1AA !important;
                margin: 0 !important;
            }}
            .st-key-drop_pdf_pill {{
                width: auto !important;
                max-width: 240px !important;
                margin: 0 auto !important;
                display: flex !important;
                justify-content: center !important;
                animation: cka-fade-up 0.65s cubic-bezier(0.16, 1, 0.3, 1) 0.18s both;
            }}
            .st-key-drop_pdf_pill [data-testid="stFileUploaderDropzone"] {{
                background: rgba(255, 255, 255, 0.04) !important;
                backdrop-filter: blur(12px) !important;
                -webkit-backdrop-filter: blur(12px) !important;
                border: 1px solid #27272A !important;
                border-radius: 999px !important;
                padding: 0.55rem 1.35rem !important;
                min-height: 0 !important;
                display: inline-flex !important;
                flex-direction: row !important;
                align-items: center !important;
                justify-content: center !important;
                text-align: center !important;
                gap: 0.5rem !important;
                margin: 0 auto !important;
                cursor: pointer !important;
                transition: border-color 0.25s ease, box-shadow 0.25s ease, background-color 0.25s ease;
            }}
            .st-key-drop_pdf_pill [data-testid="stFileUploaderDropzone"]:hover {{
                background: rgba(255, 255, 255, 0.07) !important;
                border-color: rgba(245, 180, 65, 0.55) !important;
                box-shadow: 0 0 20px rgba(245, 158, 11, 0.20) !important;
            }}
            .st-key-drop_pdf_pill [data-testid="stFileUploaderDropzone"] svg {{
                display: inline-flex !important;
                align-items: center !important;
                justify-content: center !important;
                width: 18px !important;
                height: 18px !important;
                color: #E4E4E7 !important;
                flex-shrink: 0 !important;
                margin: 0 !important;
            }}
            .st-key-drop_pdf_pill [data-testid="stFileUploaderDropzoneInstructions"] {{
                display: inline-flex !important;
                flex-direction: row !important;
                align-items: center !important;
                justify-content: center !important;
                text-align: center !important;
                gap: 0.45rem !important;
                margin: 0 !important;
                padding: 0 !important;
            }}
            .st-key-drop_pdf_pill [data-testid="stFileUploaderDropzoneInstructions"] > div > span {{
                display: none !important;
            }}
            .st-key-drop_pdf_pill [data-testid="stFileUploaderDropzoneInstructions"]::after {{
                content: "Drop PDF";
                font-family: 'Figtree', sans-serif !important;
                font-size: 15px !important;
                font-weight: 500 !important;
                color: #E4E4E7;
            }}
            .st-key-drop_pdf_pill [data-testid="stFileUploaderDropzone"] small,
            .st-key-drop_pdf_pill [data-testid="stFileUploaderDropzone"] button {{
                display: none !important;
            }}
            @keyframes cka-fade-up {{
                0% {{
                    opacity: 0;
                    transform: translateY(14px);
                }}
                100% {{
                    opacity: 1;
                    transform: translateY(0);
                }}
            }}
            @media (max-width: 640px) {{
                .st-key-hero_center {{
                    min-height: calc(100vh - 180px);
                }}
                .cka-hero-title {{
                    font-size: 56px;
                }}
            }}
            @media (prefers-reduced-motion: reduce) {{
                .cka-hero-wrap,
                .st-key-hero_search_box,
                .st-key-drop_pdf_pill {{
                    animation: none !important;
                }}
            }}
            [data-testid="stChatInput"]{{position:relative!important;height:64px!important}}
            [data-testid="stChatInput"] div{{position:static!important;height:62px!important;min-height:0!important;margin:0!important;padding:0!important}}
            [data-testid="stChatInput"] textarea{{box-sizing:border-box!important;width:100%!important;height:62px!important;min-height:0!important;padding:19px 70px 19px 24px!important;line-height:24px!important;white-space:nowrap!important;overflow:hidden!important}}
            [data-testid="stChatInputSubmitButton"]{{position:absolute!important;right:14px!important;top:50%!important;transform:translateY(-50%)!important}}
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
                            const shape = (r * 7 + c * 13) % 3;
                            stars.push({{
                                hx,
                                hy,
                                x: hx,
                                y: hy,
                                vx: 0,
                                vy: 0,
                                glow: 0,
                                shape,
                                size: 4.2 + ((r + c) % 2) * 0.8,
                                trail: [],
                            }});
                        }}
                    }}
                }}

                function drawShape(x, y, size, shape, color) {{
                    ctx.fillStyle = color;
                    ctx.strokeStyle = color;
                    if (shape === 0) {{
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
                        ctx.lineWidth = 1.25;
                        ctx.beginPath();
                        ctx.moveTo(x - size * 0.85, y);
                        ctx.lineTo(x + size * 0.85, y);
                        ctx.moveTo(x, y - size * 0.85);
                        ctx.lineTo(x, y + size * 0.85);
                        ctx.stroke();
                    }} else {{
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

                function onKeyDown(e) {{
                    if (e.key !== "/" || e.ctrlKey || e.metaKey || e.altKey) return;
                    const active = document.activeElement;
                    if (
                        active &&
                        (active.tagName === "INPUT" ||
                            active.tagName === "TEXTAREA" ||
                            active.isContentEditable)
                    ) {{
                        return;
                    }}
                    const input = document.querySelector('[data-testid="stChatInput"] textarea');
                    if (input) {{
                        e.preventDefault();
                        input.focus();
                    }}
                }}

                buildGrid();
                renderFrame();

                window.addEventListener("mousemove", onMouseMove, {{ passive: true }});
                window.addEventListener("mouseleave", onMouseLeave);
                window.addEventListener("resize", buildGrid);
                window.addEventListener("keydown", onKeyDown);

                window.__ckaStarCleanup = () => {{
                    if (rafId) window.cancelAnimationFrame(rafId);
                    window.removeEventListener("mousemove", onMouseMove);
                    window.removeEventListener("mouseleave", onMouseLeave);
                    window.removeEventListener("resize", buildGrid);
                    window.removeEventListener("keydown", onKeyDown);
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
                    added_count, errors = ingest_uploaded_files(pipeline, uploaded_files)

                for err in errors:
                    st.error(err, icon=":material/error:")

                if added_count > 0:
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
            st.session_state.hero_ingested_files = set()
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
            with st.container(key="drop_pdf_pill"):
                hero_files = st.file_uploader(
                    "Drop PDF",
                    type=["pdf"],
                    accept_multiple_files=True,
                    label_visibility="collapsed",
                    key="hero_pdf_uploader",
                )
                if hero_files:
                    pending = [
                        f
                        for f in hero_files
                        if (f.name, f.size) not in st.session_state.hero_ingested_files
                    ]
                    if pending:
                        with st.spinner("Indexing PDF..."):
                            added_count, errors = ingest_uploaded_files(pipeline, pending)
                        for f in pending:
                            st.session_state.hero_ingested_files.add((f.name, f.size))
                        for err in errors:
                            st.error(err, icon=":material/error:")
                        if added_count > 0:
                            st.success(
                                f"Indexed {added_count} chunks.",
                                icon=":material/check_circle:",
                            )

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
