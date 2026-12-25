# LinguaFlow Backend

A minimal, secured FastAPI backend wrapping **AI4Bharat IndicTrans2** for text and document translation (`.txt`, `.pdf`, `.docx`, `.csv`).

## Requirements

- **Live GPU deployment:** Linux/Cloud with **Python 3.10–3.12** and a CUDA GPU (recommended for 1B models).
- **Hugging Face access:** Accept the gated model licenses for:
  - `ai4bharat/indictrans2-en-indic-1B`
  - `ai4bharat/indictrans2-indic-en-1B`
  - `ai4bharat/indictrans2-indic-indic-1B`
  *(or the smaller `dist-200M` / `dist-320M` checkpoints when `USE_DISTILLED=true`).*

## Setup

```bash
cd backend
python -m venv venv
# Windows PowerShell: venv\Scripts\Activate.ps1
# Mac / Linux:        source venv/bin/activate
pip install -r requirements.txt
```

Create your local `.env` file from the template:

```bash
# Windows PowerShell: Copy-Item .env.example .env
# Mac / Linux:        cp .env.example .env
```

Generate a strong random `API_KEY`:

```bash
python -c "import secrets; print(secrets.token_urlsafe(32))"
```

## Environment Variables (`backend/.env`)

| Variable | Description | Default |
|---|---|---|
| `HF_TOKEN` | Hugging Face token with IndicTrans2 access | *(required for live model)* |
| `API_KEY` | Secret key expected in `X-API-Key` header | *(required; fails closed with 503 if unset)* |
| `ALLOWED_ORIGINS` | Comma-separated frontend URLs allowed by CORS | `http://localhost:3000,http://localhost:5173` |
| `USE_DISTILLED` | `true` for 200M/320M models, `false` for 1B | `false` |
| `MAX_TEXT_CHARS` | Maximum characters per request/document | `5000` |
| `MAX_UPLOAD_MB` | Maximum upload file size in MB | `5` |
| `RATE_LIMIT_PER_MIN` | Max protected requests per IP per minute | `30` |

> **Never commit `backend/.env`.** It is already ignored by the root `.gitignore`.

## Run the Server

```bash
uvicorn app.main:app --reload
```

- Swagger UI: `http://127.0.0.1:8000/docs`
- Health check: `http://127.0.0.1:8000/health`

## API Endpoints

| Method | Path | Auth | Description |
|---|---|---|---|
| `GET` | `/health` | Public | Server status, active device, model load state |
| `GET` | `/languages` | Public | List of 12 supported language names |
| `POST` | `/translate` | `X-API-Key` | Translate JSON text |
| `POST` | `/translate-file` | `X-API-Key` | Upload `.txt`/`.pdf`/`.docx`/`.csv`, download translated file |

### Examples

```bash
# 1. Health check
curl http://127.0.0.1:8000/health

# 2. Translate text
curl -X POST http://127.0.0.1:8000/translate \
  -H "Content-Type: application/json" \
  -H "X-API-Key: YOUR_API_KEY" \
  -d '{"text":"Hello, how are you?","source":"English","target":"Hindi"}'

# 3. Translate a file to a shaped Hindi PDF
curl -X POST http://127.0.0.1:8000/translate-file \
  -H "X-API-Key: YOUR_API_KEY" \
  -F "file=@sample.txt" \
  -F "source=English" \
  -F "target=Hindi" \
  -F "output_format=pdf" \
  --output translated_hindi.pdf
```

## Security Notes

- **Fail-closed auth:** `/translate` and `/translate-file` return `503` if `API_KEY` is missing and `401` on invalid keys (checked via constant-time `hmac.compare_digest`).
- **Rate limiting:** Per-IP sliding window (`429` when exceeded). For multi-worker cloud deployments, move rate limiting to Redis or an API gateway.
- **Upload safety:** Only `.txt`, `.pdf`, `.docx`, `.csv` allowed; files are streamed with a strict size limit (`413`), saved under random UUID names (prevents path traversal), and auto-deleted after the response finishes.
- **Error hygiene:** Unexpected errors are logged server-side and return generic `500` JSON without stack traces or keys.
- **Browser frontend note:** Do **not** expose your real `API_KEY` inside public client-side JS/React code. Call this backend from a server-side proxy (e.g., Next.js API route / Cloudflare Worker) or replace `X-API-Key` with user authentication (JWT/OAuth) before public launch.
- **PDF fonts:** On first PDF request for a language, `documents.py` downloads its Google Noto Sans variable font into `backend/linguaflow_fonts/` (git-ignored).
