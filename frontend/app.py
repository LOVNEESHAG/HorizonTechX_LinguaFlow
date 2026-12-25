"""LinguaFlow Streamlit Frontend.

Runs server-side in Python so BACKEND_URL and API_KEY stay in frontend/.env
and are never exposed to the browser.

Run from `frontend/`:
    streamlit run app.py
"""

from __future__ import annotations

import os
from pathlib import Path

import requests
import streamlit as st
from dotenv import load_dotenv

# Load local config from frontend/.env (never hardcoded)
load_dotenv(Path(__file__).resolve().parent / ".env")

BACKEND_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8000").rstrip("/")
API_KEY = os.getenv("API_KEY", "").strip()
FALLBACK_LANGUAGES = [
    "English", "Hindi", "Bengali", "Gujarati", "Marathi", "Punjabi",
    "Tamil", "Telugu", "Kannada", "Malayalam", "Odia", "Assamese",
]
MAX_CHARS = 5000

st.set_page_config(page_title="LinguaFlow", page_icon="🌐", layout="centered")


def auth_headers() -> dict[str, str]:
    """Build request headers with the secret API key."""
    return {"X-API-Key": API_KEY} if API_KEY else {}


@st.cache_data(ttl=60)
def fetch_languages() -> list[str]:
    """Fetch supported languages from the backend, with a safe fallback."""
    try:
        resp = requests.get(f"{BACKEND_URL}/languages", timeout=3)
        if resp.ok:
            return resp.json().get("languages", FALLBACK_LANGUAGES)
    except requests.RequestException:
        pass
    return FALLBACK_LANGUAGES


def check_health() -> dict | None:
    """Check if the FastAPI backend is reachable."""
    try:
        resp = requests.get(f"{BACKEND_URL}/health", timeout=3)
        return resp.json() if resp.ok else None
    except requests.RequestException:
        return None


def show_api_error(resp: requests.Response) -> None:
    """Display a clean, user-friendly error message from the API."""
    try:
        detail = resp.json().get("detail", resp.text)
    except ValueError:
        detail = resp.text or f"HTTP {resp.status_code}"
    st.error(f"Request failed ({resp.status_code}): {detail}")


def swap_languages() -> None:
    """Swap source and target language selections in session state."""
    st.session_state.src_lang, st.session_state.tgt_lang = (
        st.session_state.tgt_lang,
        st.session_state.src_lang,
    )


# --- Header & Sidebar Status ---
st.title("🌐 LinguaFlow")
st.caption("Multilingual translation across English and 11 Indic languages (powered by IndicTrans2)")

with st.sidebar:
    st.subheader("Backend Status")
    health = check_health()
    if health:
        st.success(f"Connected ({health.get('device', 'cpu').upper()})")
        st.caption(f"Distilled mode: `{health.get('distilled')}` | Model loaded: `{health.get('model_loaded')}`")
    else:
        st.error("Backend unreachable. Start FastAPI first.")

    if not API_KEY:
        st.warning("`API_KEY` is not set in `frontend/.env`.")

# Initialize language state
languages = fetch_languages()
if "src_lang" not in st.session_state:
    st.session_state.src_lang = "English"
if "tgt_lang" not in st.session_state:
    st.session_state.tgt_lang = "Hindi"

# Shared language selector row with Swap button
col_src, col_swap, col_tgt = st.columns([5, 1, 5])
with col_src:
    source = st.selectbox("From", languages, key="src_lang")
with col_swap:
    st.write("")
    st.write("")
    st.button("⇄", on_click=swap_languages, help="Swap languages", use_container_width=True)
with col_tgt:
    target = st.selectbox("To", languages, key="tgt_lang")

tab_text, tab_doc = st.tabs(["Text Translation", "Document Translation"])

# --- Tab 1: Text Translation ---
with tab_text:
    input_text = st.text_area(
        "Enter text to translate",
        height=160,
        max_chars=MAX_CHARS,
        placeholder="Type or paste text here...",
    )
    st.caption(f"{len(input_text)} / {MAX_CHARS} characters")

    if st.button("Translate Text", type="primary", use_container_width=True):
        if not input_text.strip():
            st.warning("Please enter some text first.")
        else:
            with st.spinner("Translating..."):
                try:
                    resp = requests.post(
                        f"{BACKEND_URL}/translate",
                        json={"text": input_text, "source": source, "target": target},
                        headers=auth_headers(),
                        timeout=180,
                    )
                    if resp.ok:
                        st.session_state.last_translation = resp.json().get("translated_text", "")
                    else:
                        show_api_error(resp)
                except requests.RequestException as exc:
                    st.error(f"Could not reach backend: {exc}")

    if "last_translation" in st.session_state and st.session_state.last_translation:
        st.subheader("Translation")
        # st.code includes a built-in one-click copy button in Streamlit
        st.code(st.session_state.last_translation, language=None, wrap_lines=True)

# --- Tab 2: Document Translation ---
with tab_doc:
    uploaded = st.file_uploader(
        "Upload a document",
        type=["txt", "pdf", "docx", "csv"],
        help="Supported formats: .txt, .pdf, .docx, .csv",
    )
    out_format = st.selectbox("Output format", ["pdf", "docx", "txt", "csv"])

    if st.button("Translate Document", type="primary", use_container_width=True):
        if uploaded is None:
            st.warning("Please upload a file first.")
        else:
            with st.spinner("Translating document..."):
                try:
                    resp = requests.post(
                        f"{BACKEND_URL}/translate-file",
                        files={"file": (uploaded.name, uploaded.getvalue())},
                        data={"source": source, "target": target, "output_format": out_format},
                        headers=auth_headers(),
                        timeout=300,
                    )
                    if resp.ok:
                        st.session_state.doc_bytes = resp.content
                        st.session_state.doc_name = f"translated_{target.lower()}.{out_format}"
                        st.success("Document translated! Click below to download.")
                    else:
                        show_api_error(resp)
                except requests.RequestException as exc:
                    st.error(f"Could not reach backend: {exc}")

    if "doc_bytes" in st.session_state:
        st.download_button(
            label=f"Download {st.session_state.doc_name}",
            data=st.session_state.doc_bytes,
            file_name=st.session_state.doc_name,
            mime="application/octet-stream",
            use_container_width=True,
        )
