# LinguaFlow

Multilingual translation backend powered by **AI4Bharat IndicTrans2** and **FastAPI**.
Supports **12 languages**: English, Hindi, Bengali, Gujarati, Marathi, Punjabi, Tamil, Telugu, Kannada, Malayalam, Odia, and Assamese.

## Project Structure

```text
Linguaflow/
├── .gitignore                        # Keeps secrets, venv, and test outputs off GitHub
├── README.md                         # This guide
├── backend/
│   ├── .env.example                  # Safe template for environment variables
│   ├── .env                          # Local secrets ONLY (ignored by git)
│   ├── requirements.txt              # Python dependencies
│   ├── README.md                     # Backend setup, API usage & security guide
│   └── app/
│       ├── __init__.py               # Package marker
│       ├── translator.py             # IndicTrans2 model wrapper
│       ├── documents.py              # Text extraction & shaped Indic PDF export
│       ├── main.py                   # Protected FastAPI server
│       └── LinguaFlow_Model_Development.ipynb  # Colab / reference notebook
└── frontend/                         # Frontend app (to be added later)
```

## Quick Start

See [backend/README.md](backend/README.md) for full instructions. In short:

```bash
cd backend
python -m venv venv
# Windows: venv\Scripts\activate   |   Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env      # Fill in HF_TOKEN and API_KEY
uvicorn app.main:app --reload
```

Then open `http://127.0.0.1:8000/docs` to test the API interactively.

## Safe GitHub Upload Checklist

Run these from the root `Linguaflow/` folder when you are ready to push to GitHub:

1. **Initialize git and check ignored files:**
   ```bash
   git init
   git status
   ```
   Confirm that **NONE** of these appear in `git status`:
   - `backend/.env`
   - `backend/venv/`
   - `linguaflow_fonts/`
   - `LinguaFlow_*.pdf` / `.docx` / `.txt`
   - `IndicTrans2-main/`

2. **Double-check no secrets are hardcoded:**
   Search your files for `hf_` or your `API_KEY` value before committing.

3. **Commit and push:**
   ```bash
   git add .
   git commit -m "Add secured LinguaFlow backend"
   git branch -M main
   git remote add origin https://github.com/<your-username>/<your-repo>.git
   git push -u origin main
   ```

> **If a key is ever committed by mistake:** immediately revoke/rotate it on Hugging Face or generate a new `API_KEY` — deleting the file in a new commit does not erase git history.
