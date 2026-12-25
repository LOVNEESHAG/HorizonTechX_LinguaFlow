# LinguaFlow Frontend (Streamlit)

Simple, beginner-friendly Streamlit UI for **LinguaFlow** that connects securely to the FastAPI backend.

Because Streamlit runs on the server side in Python, your `API_KEY` stays in `frontend/.env` and is **never exposed to the browser**.

## Setup

```bash
cd frontend
pip install -r requirements.txt
```

Create `frontend/.env` from the template:

```powershell
# Windows PowerShell
Copy-Item .env.example .env
```

Set `BACKEND_URL` (default `http://127.0.0.1:8000`) and `API_KEY` (must match `backend/.env`).

## Run

1. Make sure the backend is running (`uvicorn app.main:app --reload` inside `backend/`).
2. Start Streamlit:
   ```bash
   streamlit run app.py
   ```
3. Open the local URL shown in your terminal (usually `http://localhost:8501`).
