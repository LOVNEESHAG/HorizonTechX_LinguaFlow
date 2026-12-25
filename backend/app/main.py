"""Protected FastAPI backend for LinguaFlow (IndicTrans2).

Run locally from `backend/`:
    uvicorn app.main:app --reload
"""

from __future__ import annotations

import hmac
import logging
import os
import shutil
import tempfile
import threading
import time
import uuid
from collections import deque
from pathlib import Path
from typing import Deque, Dict

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field
from starlette.background import BackgroundTask

from app.documents import ALLOWED_INPUT_EXTS, ALLOWED_OUTPUT_EXTS, extract_text, save_document
from app.translator import LANGUAGES, LinguaFlowTranslator

# Load secrets from backend/.env if python-dotenv is installed
try:
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
except ImportError:
    pass

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("linguaflow")

# Read settings from environment (never hardcode real secrets)
API_KEY = os.getenv("API_KEY", "").strip()
ALLOWED_ORIGINS = [
    origin.strip()
    for origin in os.getenv("ALLOWED_ORIGINS", "http://localhost:3000,http://localhost:5173").split(",")
    if origin.strip()
]
USE_DISTILLED = os.getenv("USE_DISTILLED", "false").lower() == "true"
MAX_TEXT_CHARS = int(os.getenv("MAX_TEXT_CHARS", "5000"))
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_MB", "5")) * 1024 * 1024
RATE_LIMIT_PER_MIN = int(os.getenv("RATE_LIMIT_PER_MIN", "30"))

# Single shared translator instance (lazy-loads model on first request)
translator = LinguaFlowTranslator(use_distilled=USE_DISTILLED)

# Simple in-memory per-IP rate limiter (no Redis needed for small deployments)
_rate_lock = threading.Lock()
_request_times: Dict[str, Deque[float]] = {}

app = FastAPI(title="LinguaFlow API", version="1.0.0")

# Allow only configured frontend origins
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "X-API-Key"],
)


@app.middleware("http")
async def add_security_headers(request: Request, call_next):
    """Attach basic hardening headers to every HTTP response."""
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    return response


@app.exception_handler(Exception)
async def safe_error_handler(request: Request, exc: Exception):
    """Log full errors server-side and return a clean message without secrets."""
    logger.exception("Unhandled error on %s", request.url.path)
    return JSONResponse(status_code=500, content={"detail": "Internal server error."})


def verify_api_key(x_api_key: str = Header(default="")) -> None:
    """Protect write/compute endpoints with a constant-time API key check."""
    if not API_KEY:
        # Fail closed if the server admin forgot to configure API_KEY
        raise HTTPException(status_code=503, detail="Server API key is not configured.")
    if not hmac.compare_digest(x_api_key.encode("utf-8"), API_KEY.encode("utf-8")):
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key header.")


def check_rate_limit(request: Request) -> None:
    """Allow at most RATE_LIMIT_PER_MIN requests per minute per client IP."""
    client_ip = request.client.host if request.client else "unknown"
    now = time.monotonic()
    cutoff = now - 60.0

    with _rate_lock:
        timestamps = _request_times.setdefault(client_ip, deque())
        while timestamps and timestamps[0] < cutoff:
            timestamps.popleft()
        if len(timestamps) >= RATE_LIMIT_PER_MIN:
            raise HTTPException(status_code=429, detail="Rate limit exceeded. Try again shortly.")
        timestamps.append(now)


def _validate_pair(source: str, target: str) -> None:
    if source not in LANGUAGES or target not in LANGUAGES:
        raise HTTPException(status_code=400, detail="Unsupported source or target language.")


def _cleanup_dir(path: str) -> None:
    shutil.rmtree(path, ignore_errors=True)


class TranslateRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=MAX_TEXT_CHARS)
    source: str
    target: str


@app.get("/health")
def health():
    """Public health check (exposes no secrets)."""
    return {
        "status": "ok",
        "device": translator.device,
        "distilled": USE_DISTILLED,
        "model_loaded": translator._current_model_id is not None,
    }


@app.get("/languages")
def languages():
    """Return supported language names for the frontend dropdown."""
    return {"languages": list(LANGUAGES.keys())}


@app.post("/translate", dependencies=[Depends(verify_api_key), Depends(check_rate_limit)])
def translate_text(payload: TranslateRequest):
    """Translate plain text (sync route runs in threadpool so /health stays fast)."""
    _validate_pair(payload.source, payload.target)
    try:
        translated = translator.translate(payload.text, source=payload.source, target=payload.target)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return {"translated_text": translated, "source": payload.source, "target": payload.target}


@app.post("/translate-file", dependencies=[Depends(verify_api_key), Depends(check_rate_limit)])
def translate_file(
    file: UploadFile = File(...),
    source: str = Form(...),
    target: str = Form(...),
    output_format: str = Form("pdf"),
):
    """Upload a document, translate it, return the result, and delete temp files."""
    _validate_pair(source, target)

    in_ext = Path(file.filename or "").suffix.lower()
    if in_ext not in ALLOWED_INPUT_EXTS:
        raise HTTPException(status_code=400, detail=f"Unsupported input format: {in_ext or 'none'}")

    out_ext = f".{output_format.lower().lstrip('.')}"
    if out_ext not in ALLOWED_OUTPUT_EXTS:
        raise HTTPException(status_code=400, detail=f"Unsupported output format: {output_format}")

    # Store files under a random UUID name so user input can never touch arbitrary paths
    tmp_dir = tempfile.mkdtemp(prefix="linguaflow_")
    in_path = Path(tmp_dir) / f"in_{uuid.uuid4().hex}{in_ext}"
    out_path = Path(tmp_dir) / f"out_{uuid.uuid4().hex}{out_ext}"

    try:
        # Read in chunks to block oversized uploads before filling disk/RAM
        total_bytes = 0
        with open(in_path, "wb") as out_f:
            while chunk := file.file.read(64 * 1024):
                total_bytes += len(chunk)
                if total_bytes > MAX_UPLOAD_BYTES:
                    raise HTTPException(status_code=413, detail="Uploaded file is too large.")
                out_f.write(chunk)

        extracted = extract_text(in_path)
        if not extracted.strip():
            raise HTTPException(status_code=400, detail="No readable text found in uploaded file.")
        if len(extracted) > MAX_TEXT_CHARS:
            raise HTTPException(
                status_code=413,
                detail=f"Document text exceeds maximum of {MAX_TEXT_CHARS} characters.",
            )

        translated = translator.translate(extracted, source=source, target=target)
        save_document(translated, out_path, target_language=target)
    except HTTPException:
        _cleanup_dir(tmp_dir)
        raise
    except ValueError as exc:
        _cleanup_dir(tmp_dir)
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception:
        _cleanup_dir(tmp_dir)
        raise

    download_name = f"translated_{target.lower()}{out_ext}"
    return FileResponse(
        path=str(out_path),
        filename=download_name,
        media_type="application/octet-stream",
        background=BackgroundTask(_cleanup_dir, tmp_dir),
    )
