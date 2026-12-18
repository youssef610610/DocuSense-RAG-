
from __future__ import annotations

import hashlib
import html
import os
import shutil
from pathlib import Path

import numpy as np
import streamlit as st

ROOT = Path(__file__).resolve().parent

# FAISS index is stored in the repository root.
# Create the legacy path expected by the existing integration loader.
FAISS_ROOT = ROOT / "faiss.index"
FAISS_LEGACY_DIR = ROOT / "team_components" / "member3"
FAISS_LEGACY_PATH = FAISS_LEGACY_DIR / "faiss.index"

if FAISS_ROOT.is_file():
    FAISS_LEGACY_DIR.mkdir(parents=True, exist_ok=True)

    same_file = (
        FAISS_LEGACY_PATH.exists()
        and FAISS_LEGACY_PATH.resolve() == FAISS_ROOT.resolve()
    )

    if not same_file and not FAISS_LEGACY_PATH.exists():
        try:
            FAISS_LEGACY_PATH.symlink_to(FAISS_ROOT)
        except (OSError, NotImplementedError):
            shutil.copy2(FAISS_ROOT, FAISS_LEGACY_PATH)
try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env", override=False)
except ImportError:
    pass

try:
    for key, value in st.secrets.items():
        if isinstance(value, str):
            os.environ.setdefault(key, value)
except Exception:
    pass

from integration import (  # noqa: E402
    CombinedRetriever,
    process_uploaded_pdf,
    embed_chunks,
    load_team_retriever,
    make_answer_generator,
)

st.markdown("""
<style>
[data-testid="stAlert"] {
    background: #171920 !important;
    border: 1px solid #343640 !important;
    border-radius: 14px !important;
    color: #FFFFFF !important;
}
[data-testid="stAlert"] p,
[data-testid="stAlert"] span,
[data-testid="stAlert"] div {
    color: #F5F5F7 !important;
}
[data-testid="stAlert"][kind="error"] {
    border-left: 3px solid #C8102E !important;
}
</style>
""", unsafe_allow_html=True)

st.set_page_config(
    page_title="DocuSense | Document Workspace",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -----------------------------------------------------------------------------
# Visual theme
# -----------------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700;800&display=swap');

    :root {
      --bg:#090a0e; --surface:#111319; --surface-2:#171a22; --surface-3:#1d2029;
      --text:#f7f7f9; --muted:#a0a4af; --line:rgba(255,255,255,.085);
      --red:#c8102e; --red-hot:#f0183d; --red-soft:rgba(200,16,46,.16);
    }
    html, body, [class*="css"] { font-family:'Manrope',sans-serif; }
    .stApp { background:radial-gradient(ellipse at 78% 0%,rgba(200,16,46,.12),transparent 32%),var(--bg); color:var(--text); }
    [data-testid="stHeader"] { background:rgba(9,10,14,.96); }
    [data-testid="stBottom"] { background:linear-gradient(180deg,rgba(9,10,14,0),#090a0e 24%) !important; }
    [data-testid="stBottom"] > div { background:#090a0e !important; }
    [data-testid="stChatInput"] { background:#171920 !important; border:1px solid rgba(255,255,255,.16) !important; border-radius:16px !important; }
    [data-testid="stChatInput"] textarea { background:#171920 !important; color:#ffffff !important; caret-color:#ff3153 !important; }
    [data-testid="stChatInput"] textarea::placeholder { color:#aeb3bf !important; opacity:1 !important; }
    [data-testid="stChatInput"] button { background:#c8102e !important; color:#fff !important; border:0 !important; }
    [data-testid="stChatInput"] button:hover { background:#f0183d !important; }
    [data-testid="stSidebar"] { background:linear-gradient(180deg,#101116 0%,#0b0c11 100%); border-right:1px solid var(--line); }
    [data-testid="stSidebar"] > div:first-child { padding-top:1.35rem; }
    [data-testid="stSidebar"] * { color:var(--text); }
    .block-container { max-width:1320px; padding-top:1.65rem; padding-bottom:3rem; }
    .brand { display:flex; align-items:center; gap:13px; margin-bottom:25px; }
    .brand-mark { width:46px; height:46px; border-radius:15px; display:flex; align-items:center; justify-content:center;
      color:#fff; font-size:22px; font-weight:800; background:linear-gradient(145deg,#f0183d,#8e0922);
      box-shadow:0 8px 30px rgba(200,16,46,.34); border:1px solid rgba(255,255,255,.13); }
    .brand-name { font-size:19px; font-weight:800; letter-spacing:-.6px; color:#fff; }
    .brand-caption { color:#a3a5ae; font-size:10px; margin-top:2px; letter-spacing:1.7px; font-weight:700; }
    .hero { background:linear-gradient(112deg,rgba(25,27,35,.98) 0%,rgba(39,18,27,.98) 57%,rgba(112,10,34,.98) 100%);
      border:1px solid rgba(255,255,255,.10); border-radius:25px; padding:34px 36px; color:#fff; margin-bottom:25px;
      box-shadow:0 22px 55px rgba(0,0,0,.32),inset 0 1px 0 rgba(255,255,255,.06); position:relative; overflow:hidden; }
    .hero:before { content:''; position:absolute; width:330px; height:330px; border-radius:50%; right:-75px; top:-175px;
      border:1px solid rgba(255,255,255,.16); box-shadow:0 0 0 35px rgba(255,255,255,.025),0 0 0 75px rgba(255,255,255,.018),0 0 80px rgba(240,24,61,.18); }
    .hero:after { content:''; position:absolute; width:150px; height:150px; border-radius:50%; right:110px; bottom:-115px; background:rgba(240,24,61,.20); filter:blur(35px); }
    .hero-kicker { font-size:10px; letter-spacing:2.2px; text-transform:uppercase; color:#ff9aaa; font-weight:800; position:relative; z-index:1; }
    .hero-title { font-size:clamp(29px,3vw,39px); line-height:1.17; font-weight:800; letter-spacing:-1.5px; margin:12px 0 10px; position:relative; z-index:1; }
    .hero-copy { color:#e1dce0; font-size:13px; max-width:670px; line-height:1.8; position:relative; z-index:1; }
    .section-title { font-size:17px; font-weight:800; color:#fff; margin:10px 0 4px; letter-spacing:-.3px; }
    .section-subtitle { color:#969aa5; font-size:12px; margin-bottom:16px; }
    .metric-card { background:linear-gradient(145deg,#171920,#111319); border:1px solid var(--line); border-radius:18px; padding:18px 19px;
      box-shadow:0 12px 30px rgba(0,0,0,.16); position:relative; overflow:hidden; }
    .metric-card:after { content:''; position:absolute; width:85px; height:85px; border-radius:50%; right:-35px; top:-40px; background:rgba(200,16,46,.13); filter:blur(8px); }
    .metric-label { color:#a4a7b1; font-size:10px; font-weight:800; text-transform:uppercase; letter-spacing:1.15px; }
    .metric-value { color:#fff; font-size:27px; font-weight:800; margin-top:7px; letter-spacing:-.8px; }
    .metric-note { color:#858995; font-size:10px; margin-top:2px; }
    .panel { background:linear-gradient(145deg,#171920,#111319); border:1px solid var(--line); border-radius:19px; padding:21px; box-shadow:0 14px 35px rgba(0,0,0,.18); }
    .panel-title { color:#ffffff !important; }
    .panel-copy { color:#c3c7d1 !important; }
    .side-heading { font-size:10px; font-weight:800; letter-spacing:1.6px; color:#ff8295; text-transform:uppercase; margin:9px 0 13px; }
    .side-note { color:#a0a4af; font-size:11px; line-height:1.7; }
    .status-dot { display:inline-block; width:7px; height:7px; border-radius:50%; background:#f0183d; margin-right:8px; box-shadow:0 0 10px rgba(240,24,61,.65); }
    .stMarkdown, .stText, p, label { color:var(--text); }
    .stCaption, [data-testid="stCaptionContainer"] { color:#9b9eaa !important; }
    .stButton > button { border-radius:11px; font-weight:800; min-height:43px; border:1px solid rgba(255,255,255,.12); background:#20232c; color:#fff; transition:all .18s ease; }
    .stButton > button:hover { border-color:rgba(240,24,61,.7); color:#fff; transform:translateY(-1px); box-shadow:0 7px 20px rgba(200,16,46,.15); }
    .stButton > button[kind="primary"] { background:linear-gradient(115deg,#f0183d,#a80c2a); border:1px solid #e3183a; color:#fff; box-shadow:0 8px 22px rgba(200,16,46,.22); }
    .stButton > button[kind="primary"]:hover { background:linear-gradient(115deg,#ff3153,#bd1033); border-color:#ff3153; }
    .stChatInput textarea, [data-testid="stChatInput"] textarea { background:#171920 !important; color:#fff !important; border:1px solid rgba(255,255,255,.13) !important; border-radius:15px !important; }
    [data-testid="stChatInput"] { border-color:rgba(255,255,255,.12) !important; }
    [data-testid="stChatMessage"] { background:#14161d; border:1px solid var(--line); border-radius:17px; padding:15px 17px; }
    [data-testid="stFileUploader"] section { background:#171920; border:1px dashed rgba(240,24,61,.48); border-radius:14px; }
    [data-testid="stFileUploader"] section * { color:#f4f4f6 !important; }
    [data-testid="stFileUploader"] button { background:#f7f7f9 !important; color:#171920 !important; border:1px solid #d9dbe2 !important; }
    [data-testid="stFileUploader"] button * { color:#171920 !important; }
    [data-testid="stFileUploader"] small, [data-testid="stFileUploader"] span { color:#c3c7d1 !important; }
    [data-testid="stExpander"] { background:#14161d; border:1px solid var(--line); border-radius:13px; }
    [data-testid="stExpander"] summary { color:#fff; }
    [data-testid="stAlert"] { background:#1b1d25; border:1px solid var(--line); color:#fff; }
    [data-testid="stMetric"] { background:#15171e; border:1px solid var(--line); padding:14px; border-radius:14px; }
    input, textarea { color:#fff !important; }
    input::placeholder, textarea::placeholder { color:#aeb3bf !important; opacity:1 !important; }
    [data-testid="stAlert"] [data-testid="stMarkdownContainer"], [data-testid="stAlert"] p { color:#f7f7f9 !important; }
    [data-testid="stAlert"] svg { color:#ff7188 !important; fill:currentColor !important; }

    [data-testid="stChatMessage"] {
      background:#171920 !important;
      background-color:#171920 !important;
      border:1px solid rgba(255,255,255,.12) !important;
      border-radius:17px !important;
      color:#f7f7f9 !important;
    }
    [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"],
    [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] *,
    [data-testid="stChatMessage"] p,
    [data-testid="stChatMessage"] li,
    [data-testid="stChatMessage"] h1,
    [data-testid="stChatMessage"] h2,
    [data-testid="stChatMessage"] h3,
    [data-testid="stChatMessage"] strong,
    [data-testid="stChatMessage"] em {
      color:#f7f7f9 !important;
      -webkit-text-fill-color:#f7f7f9 !important;
    }
    [data-testid="stChatMessage"] code,
    [data-testid="stChatMessage"] pre {
      background:#0f1117 !important;
      color:#ffffff !important;
      border:1px solid rgba(255,255,255,.10) !important;
    }
    [data-testid="stChatMessage"] a { color:#ff8295 !important; }
    [data-testid="stAlert"],
    [data-testid="stAlert"] > div {
      background:#171920 !important;
      background-color:#171920 !important;
      color:#f7f7f9 !important;
      -webkit-text-fill-color:#f7f7f9 !important;
      border-color:rgba(255,255,255,.13) !important;
    }

    [data-testid="stBottom"],
    [data-testid="stBottom"] > div,
    [data-testid="stBottomBlockContainer"],
    [data-testid="stBottomBlockContainer"] > div,
    [data-testid="stBottom"] form,
    [data-testid="stChatInput"],
    [data-testid="stChatInput"] > div,
    [data-testid="stChatInput"] form,
    [data-testid="stChatInput"] [data-baseweb="textarea"],
    [data-testid="stChatInput"] [data-baseweb="textarea"] > div {
      background:#090a0e !important;
      background-color:#090a0e !important;
      box-shadow:none !important;
    }
    [data-testid="stBottomBlockContainer"] {
      border:0 !important;
      padding-top:10px !important;
      padding-bottom:16px !important;
    }
    [data-testid="stChatInput"] {
      border:1px solid rgba(255,255,255,.72) !important;
      border-radius:16px !important;
      padding:5px 8px !important;
    }
    [data-testid="stChatInput"] textarea {
      background:#171920 !important;
      color:#ffffff !important;
      -webkit-text-fill-color:#ffffff !important;
      caret-color:#ff3153 !important;
    }
    [data-testid="stChatInput"] textarea::placeholder {
      color:#b9bdc8 !important;
      -webkit-text-fill-color:#b9bdc8 !important;
      opacity:1 !important;
    }
    [data-testid="stChatInput"] button {
      background:#c8102e !important;
      color:#ffffff !important;
      border:0 !important;
      border-radius:10px !important;
    }
    [data-testid="stChatInput"] button svg { fill:#ffffff !important; color:#ffffff !important; }

    .connection-card {
      background:linear-gradient(145deg,#191c24,#12141a) !important;
      border:1px solid rgba(255,255,255,.13) !important;
      border-left:3px solid #c8102e !important;
      border-radius:12px !important;
      padding:12px 13px !important;
      margin:4px 0 12px !important;
      color:#f7f7f9 !important;
    }
    .connection-card * { color:#f7f7f9 !important; }
    .connection-card .connection-label { font-size:12px; font-weight:800; line-height:1.5; }
    .connection-card .connection-detail { color:#c3c7d1 !important; font-size:11px; line-height:1.65; margin-top:7px; overflow-wrap:anywhere; }
    .connection-card .connection-state { display:inline-block; width:7px; height:7px; border-radius:50%; margin-right:7px; vertical-align:middle; }
    .connection-card.is-ready { border-left-color:#35c98a !important; }
    .connection-card.is-ready .connection-state { background:#35c98a; box-shadow:0 0 9px rgba(53,201,138,.45); }
    .connection-card.is-warning .connection-state { background:#f0183d; box-shadow:0 0 9px rgba(240,24,61,.45); }
    [data-testid="stSidebar"] [data-testid="stAlert"] { background:#191c24 !important; color:#fff !important; border:1px solid rgba(255,255,255,.14) !important; }
    [data-testid="stSidebar"] [data-testid="stAlert"] * { color:#fff !important; -webkit-text-fill-color:#fff !important; }
    [data-testid="stSidebar"] [data-testid="stExpander"] { background:#151820 !important; border:1px solid rgba(255,255,255,.14) !important; }
    [data-testid="stSidebar"] [data-testid="stExpander"] summary,
    [data-testid="stSidebar"] [data-testid="stExpander"] summary * { color:#fff !important; }
    [data-testid="stSidebar"] [data-testid="stExpander"] [data-testid="stMarkdownContainer"],
    [data-testid="stSidebar"] [data-testid="stExpander"] p { color:#c3c7d1 !important; }
    [data-baseweb="select"] > div, [data-baseweb="input"] > div { background:#171920; border-color:var(--line); }
    hr { border-color:var(--line); }
    a { color:#ff6b83 !important; }
    footer { visibility:hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)

# Focused visual overrides: preserve the existing layout and brand palette.
st.markdown(
    """
    <style>
    [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-assistant"]),
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) {
      background:linear-gradient(118deg,#191b23 0%,#17151d 58%,#29131d 100%) !important;
      background-color:#191b23 !important;
      border:1px solid rgba(255,255,255,.12) !important;
      box-shadow:0 12px 30px rgba(0,0,0,.18), inset 0 1px 0 rgba(255,255,255,.025) !important;
      color:#ffffff !important;
    }
    [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"],
    [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] * {
      color:#f7f7f9 !important;
      -webkit-text-fill-color:#f7f7f9 !important;
    }

    [data-testid="stFileUploader"] section,
    [data-testid="stFileUploader"] [data-testid="stFileUploaderDropzone"] {
      background:linear-gradient(135deg,#171920 0%,#191720 65%,#24131b 100%) !important;
      border:1px dashed rgba(240,24,61,.48) !important;
      border-radius:14px !important;
    }
    [data-testid="stFileUploader"] [data-testid="stFileUploaderFile"],
    [data-testid="stFileUploader"] [data-testid="stFileUploaderFile"] > div,
    [data-testid="stFileUploader"] [data-testid="stFileUploaderFile"] > div > div {
      background:linear-gradient(135deg,#20232c 0%,#191b23 72%,#29141d 100%) !important;
      border:1px solid rgba(255,255,255,.12) !important;
      border-radius:10px !important;
      color:#ffffff !important;
    }
    [data-testid="stFileUploader"] [data-testid="stFileUploaderFile"] *,
    [data-testid="stFileUploader"] [data-testid="stFileUploaderFile"] p,
    [data-testid="stFileUploader"] [data-testid="stFileUploaderFile"] span,
    [data-testid="stFileUploader"] [data-testid="stFileUploaderFile"] small {
      color:#f7f7f9 !important;
      -webkit-text-fill-color:#f7f7f9 !important;
      opacity:1 !important;
    }
    [data-testid="stFileUploader"] [data-testid="stFileUploaderFile"] button {
      background:#30333d !important;
      border:1px solid rgba(255,255,255,.16) !important;
      color:#ffffff !important;
    }
    [data-testid="stFileUploader"] [data-testid="stFileUploaderFile"] button svg {
      color:#ffffff !important;
      fill:#ffffff !important;
    }
    [data-testid="stFileUploader"] [data-testid*="File"],
    [data-testid="stFileUploader"] [class*="uploadedFile"],
    [data-testid="stFileUploader"] li,
    [data-testid="stFileUploader"] [role="listitem"] {
      background:linear-gradient(135deg,#20232c 0%,#191b23 72%,#29141d 100%) !important;
      color:#f7f7f9 !important;
      border-color:rgba(255,255,255,.14) !important;
      border-radius:10px !important;
    }
    [data-testid="stFileUploader"] [data-testid*="File"] *,
    [data-testid="stFileUploader"] [class*="uploadedFile"] *,
    [data-testid="stFileUploader"] li *,
    [data-testid="stFileUploader"] [role="listitem"] * {
      color:#f7f7f9 !important;
      -webkit-text-fill-color:#f7f7f9 !important;
    }

    [data-testid="stFileUploader"] section button {
      background:#292c36 !important;
      border:1px solid rgba(255,255,255,.16) !important;
      color:#ffffff !important;
    }
    [data-testid="stFileUploader"] section button * {
      color:#ffffff !important;
      -webkit-text-fill-color:#ffffff !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="brand">
      <div class="brand-mark">▤</div>
      <div><div class="brand-name">DocuSense</div><div class="brand-caption">DOCUMENT WORKSPACE</div></div>
    </div>
    <div class="hero">
      <div class="hero-kicker">A SMARTER WAY TO WORK WITH DOCUMENTS</div>
      <div class="hero-title">Your documents.<br>Under your command.</div>
      <div class="hero-copy">One focused workspace for your PDF library. Search what matters, get clear answers, and jump straight to the source pages.</div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.session_state.setdefault("messages", [])
st.session_state.setdefault("uploaded_chunks", [])
st.session_state.setdefault("uploaded_vectors", np.empty((0, 384), dtype=np.float32))
st.session_state.setdefault("processed_uploads", {})
st.session_state.setdefault("upload_reports", {})
st.session_state.setdefault("generator", None)
st.session_state.setdefault("generator_config_signature", None)


def config_signature():
    keys = ("LLM_PROVIDER", "LLM_MODEL", "LLM_BASE_URL", "RAG_TOP_K", "RAG_MIN_TOP_SCORE")
    secret = os.getenv("LLM_API_KEY") or os.getenv("ANTHROPIC_API_KEY") or ""
    return tuple(os.getenv(key, "") for key in keys) + (hashlib.sha256(secret.encode()).hexdigest(),)


def _usable_secret(value):
    value = (value or "").strip()
    return bool(value) and not any(token in value.lower() for token in ("replace-with", "your-api-key", "placeholder", "<key>"))


def llm_config_problem():
    provider = os.getenv("LLM_PROVIDER", "anthropic").lower()
    if provider == "anthropic":
        if not (_usable_secret(os.getenv("LLM_API_KEY")) or _usable_secret(os.getenv("ANTHROPIC_API_KEY"))):
            return "Add your real ANTHROPIC_API_KEY or LLM_API_KEY to .env to enable answers."
    elif provider == "openai":
        base_url = os.getenv("LLM_BASE_URL", "").lower()
        local_endpoint = "localhost" in base_url or "127.0.0.1" in base_url
        if not _usable_secret(os.getenv("LLM_API_KEY")) and not local_endpoint:
            return "Add your real LLM_API_KEY to .env to connect your language model provider."
        if not os.getenv("LLM_MODEL") or "your-model" in os.getenv("LLM_MODEL", "").lower():
            return "Set LLM_MODEL in .env to the model name supported by your provider."
    elif provider == "mock":
        return "The mock provider is intended for testing. Select a configured provider in your .env file."
    else:
        return f"Unknown LLM_PROVIDER value: {provider}"
    return None


@st.cache_resource(show_spinner=False)
def get_base_retriever():
    return load_team_retriever()


def render_sources(sources, heading="Sources"):
    if not sources:
        return
    st.markdown(f"**{heading}**")
    for source in sources:
        name = source.get("document_name", "Unknown document")
        pages = source.get("pages")
        if not pages:
            start = source.get("start_page", "?")
            end = source.get("end_page", start)
            pages = str(start) if start == end else f"{start}–{end}"
        ref = source.get("ref")
        prefix = f"[{ref}] " if ref is not None else ""
        st.markdown(f"- {prefix}`{name}` · Page {pages}")


with st.sidebar:
    st.markdown('<div class="side-heading">Your library</div>', unsafe_allow_html=True)
    st.markdown("**Add PDF documents**")

    uploaded_files = st.file_uploader(
        "Choose one or more PDF files",
        type=["pdf"],
        accept_multiple_files=True,
        help="Text-based PDF pages can be indexed. Image-only pages require OCR and may not be searchable.",
        label_visibility="collapsed",
    )

    process_clicked = st.button(
        "＋  Process documents",
        type="primary",
        disabled=not uploaded_files,
        use_container_width=True,
    )

    if process_clicked and uploaded_files:
        try:
            with st.spinner("Preparing your documents…"):
                base = get_base_retriever()
                added_files, skipped_files, upload_errors = [], [], []

                for uploaded_file in uploaded_files:
                    try:
                        raw = uploaded_file.getvalue()
                        digest = hashlib.sha256(
                            uploaded_file.name.encode("utf-8") + b"\0" + raw
                        ).hexdigest()

                        if digest in st.session_state.processed_uploads:
                            skipped_files.append(uploaded_file.name)
                            continue

                        pages, chunks = process_uploaded_pdf(uploaded_file.name, raw)

                        page_report = (
                            pages[["page_number", "extraction_status", "quality_status"]]
                            .to_dict(orient="records")
                            if not pages.empty else []
                        )

                        st.session_state.upload_reports[digest] = page_report

                        visual_pages = sum(
                            1 for row in page_report
                            if row["extraction_status"] == "skipped_visual_content"
                        )
                        review_pages = sum(
                            1 for row in page_report
                            if row["quality_status"] == "needs_review"
                        )

                        if visual_pages:
                            ocr_hint = (
                                "Enable OCR_ENABLED=true after installing Tesseract to attempt OCR."
                                if os.getenv("OCR_ENABLED", "false").lower() not in {"1", "true", "yes"}
                                else "Some scanned pages remained unreadable by OCR."
                            )
                            st.warning(
                                f"{uploaded_file.name}: {visual_pages} image-only page(s) "
                                f"could not be extracted as text. {ocr_hint}"
                            )

                        if review_pages:
                            st.warning(
                                f"{uploaded_file.name}: {review_pages} page(s) were marked "
                                "needs_review by Member 1's extraction checks."
                            )

                        if not chunks:
                            st.session_state.processed_uploads[digest] = uploaded_file.name
                            st.warning(f"No searchable text was found in {uploaded_file.name}.")
                            continue

                        vectors = embed_chunks(chunks, base.model)
                        st.session_state.uploaded_chunks.extend(chunks)

                        if len(st.session_state.uploaded_vectors) == 0:
                            st.session_state.uploaded_vectors = vectors
                        else:
                            st.session_state.uploaded_vectors = np.vstack(
                                [st.session_state.uploaded_vectors, vectors]
                            )

                        st.session_state.processed_uploads[digest] = uploaded_file.name
                        added_files.append((uploaded_file.name, len(chunks)))

                    except Exception as file_exc:
                        upload_errors.append(f"{uploaded_file.name}: {file_exc}")

                for name, count in added_files:
                    st.success(f"Added {name} · {count} searchable sections")

                if skipped_files:
                    st.info("Already processed in this session: " + ", ".join(skipped_files))

                for error in upload_errors:
                    st.error(f"Could not process this PDF: {error}")

        except Exception as exc:
            st.error(f"Document processing failed: {exc}")

    st.divider()
    st.markdown('<div class="side-heading">Workspace overview</div>', unsafe_allow_html=True)

    st.markdown(
        f"<div class='side-note'><span class='status-dot'></span>"
        f"{len(st.session_state.processed_uploads)} uploaded file(s) in this session</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        f"<div class='side-note' style='margin-top:7px'>"
        f"{len(st.session_state.uploaded_chunks)} searchable section(s) added</div>",
        unsafe_allow_html=True,
    )

    if st.session_state.processed_uploads:
        if st.button("Clear uploaded documents", use_container_width=True):
            st.session_state.uploaded_chunks = []
            st.session_state.uploaded_vectors = np.empty((0, 384), dtype=np.float32)
            st.session_state.processed_uploads = {}
            st.session_state.upload_reports = {}
            st.rerun()

    st.divider()
    st.markdown('<div class="side-heading">Connection</div>', unsafe_allow_html=True)

    problem = llm_config_problem()

    if problem:
        connection_detail = html.escape(problem)
        st.markdown(
            "<div class='connection-card is-warning'>"
            "<div class='connection-label'><span class='connection-state'></span>"
            "Response service needs configuration</div>"
            f"<div class='connection-detail'>{connection_detail}</div>"
            "</div>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            "<div class='connection-card is-ready'>"
            "<div class='connection-label'><span class='connection-state'></span>"
            "Response service is configured</div>"
            "<div class='connection-detail'>Your workspace is connected and ready to answer questions.</div>"
            "</div>",
            unsafe_allow_html=True,
        )

    ocr_enabled = os.getenv("OCR_ENABLED", "false").lower() in {"1", "true", "yes"}

    ocr_note = (
        "OCR is enabled for image-only pages when Tesseract and the selected language are installed."
        if ocr_enabled
        else "Image-only PDF pages are not processed with OCR. Enable OCR_ENABLED=true and install Tesseract to attempt OCR."
    )

    st.markdown(
        "<div class='side-note'>Uploaded documents remain available for this session only. "
        + html.escape(ocr_note)
        + "</div>",
        unsafe_allow_html=True,
    )

# -----------------------------------------------------------------------------
# Workspace metrics
# -----------------------------------------------------------------------------
col_a, col_b, col_c = st.columns(3)

with col_a:
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">Uploaded files</div>'
        f'<div class="metric-value">{len(st.session_state.processed_uploads)}</div>'
        f'<div class="metric-note">Current session</div></div>',
        unsafe_allow_html=True,
    )

with col_b:
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">Searchable sections</div>'
        f'<div class="metric-value">{len(st.session_state.uploaded_chunks)}</div>'
        f'<div class="metric-note">Ready to retrieve</div></div>',
        unsafe_allow_html=True,
    )

with col_c:
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">Conversation</div>'
        f'<div class="metric-value">{sum(1 for m in st.session_state.messages if m["role"] == "user")}</div>'
        f'<div class="metric-note">Questions asked</div></div>',
        unsafe_allow_html=True,
    )

st.markdown(
    '<div class="section-title">Document assistant</div>'
    '<div class="section-subtitle">Search your knowledge base and get answers grounded in your documents.</div>',
    unsafe_allow_html=True,
)

if not st.session_state.messages:
    st.markdown(
        """
        <div class="panel" style="margin-bottom:18px">
          <div class="panel-title" style="font-size:15px;font-weight:800;margin-bottom:6px">Ready when you are</div>
          <div class="panel-copy" style="font-size:13px;line-height:1.65">
            Add your PDF files from the left panel, then ask a question. Relevant answers
            are presented with source documents and page references.
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        if message.get("status") == "abstained":
            st.info(
                "There is not enough supporting information in the retrieved passages "
                "to provide a reliable answer."
            )
            if message.get("retrieved"):
                with st.expander("Review retrieved passages"):
                    render_sources(message["retrieved"], heading="Retrieved passages")

        elif message.get("citations"):
            render_sources(message["citations"], heading="Sources")

        if message.get("error"):
            st.error(message["error"])

question = st.chat_input("Ask anything about your documents...")

if question:
    st.session_state.messages.append({"role": "user", "content": question})

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        problem = llm_config_problem()

        if problem:
            response = (
                "The response service is not configured yet. "
                "Please review the Connection section in the sidebar."
            )
            st.warning(problem)
            st.markdown(response)

            st.session_state.messages.append({
                "role": "assistant",
                "content": response,
                "error": problem,
            })

        else:
            try:
                with st.spinner("Searching your documents…"):
                    base = get_base_retriever()

                    combined = CombinedRetriever(
                        base,
                        st.session_state.uploaded_chunks,
                        st.session_state.uploaded_vectors,
                    )

                    signature = config_signature()
                    generator = st.session_state.generator

                    if (
                        generator is None
                        or st.session_state.generator_config_signature != signature
                    ):
                        generator = make_answer_generator(combined)
                        st.session_state.generator = generator
                        st.session_state.generator_config_signature = signature
                    else:
                        generator.retriever = combined

                    result = generator.answer(question)

                st.markdown(result.answer)

                citations = result.citations if result.status == "answered" else []
                retrieved = result.retrieved if result.status == "abstained" else []

                if result.status == "answered":
                    render_sources(citations, heading="Sources")
                else:
                    st.info(
                        "There is not enough supporting information in the retrieved "
                        "passages to provide a reliable answer."
                    )
                    if retrieved:
                        with st.expander("Review retrieved passages"):
                            render_sources(retrieved, heading="Retrieved passages")

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": result.answer,
                    "status": result.status,
                    "citations": citations,
                    "retrieved": retrieved,
                })

            except Exception as exc:
                response = (
                    "Something went wrong while preparing the response. "
                    "Please check the workspace configuration and dependencies."
                )
                st.error(f"{response}\n\nDetails: {exc}")

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": response,
                    "error": str(exc),
                })
