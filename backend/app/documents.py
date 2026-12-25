"""Safe document extraction and multilingual export helpers for LinguaFlow.

Supports .txt, .pdf, .docx, and .csv for both input and output.
PDF export uses fpdf2 + uharfbuzz (HarfBuzz) with Google Noto Sans fonts
so Indic conjuncts and vowel signs render properly.
"""

from __future__ import annotations

import os
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlretrieve

# Whitelisted file extensions
ALLOWED_INPUT_EXTS = {".txt", ".pdf", ".docx", ".csv"}
ALLOWED_OUTPUT_EXTS = {".txt", ".pdf", ".docx", ".csv"}

# Local cache folder for downloaded Noto Sans fonts (git-ignored)
FONTS_DIR = Path(__file__).resolve().parent.parent / "linguaflow_fonts"

# Language -> (Google Fonts folder, TTF filename, (OpenType script, lang code))
FONT_CONFIG = {
    "English":   ("notosans",           "NotoSans[wdth,wght].ttf",           ("latn", "en")),
    "Hindi":     ("notosansdevanagari", "NotoSansDevanagari[wdth,wght].ttf", ("deva", "hi")),
    "Marathi":   ("notosansdevanagari", "NotoSansDevanagari[wdth,wght].ttf", ("deva", "mr")),
    "Bengali":   ("notosansbengali",    "NotoSansBengali[wdth,wght].ttf",    ("beng", "bn")),
    "Assamese":  ("notosansbengali",    "NotoSansBengali[wdth,wght].ttf",    ("beng", "as")),
    "Gujarati":  ("notosansgujarati",   "NotoSansGujarati[wdth,wght].ttf",   ("gujr", "gu")),
    "Punjabi":   ("notosansgurmukhi",   "NotoSansGurmukhi[wdth,wght].ttf",   ("guru", "pa")),
    "Tamil":     ("notosanstamil",      "NotoSansTamil[wdth,wght].ttf",      ("taml", "ta")),
    "Telugu":    ("notosanstelugu",     "NotoSansTelugu[wdth,wght].ttf",     ("telu", "te")),
    "Kannada":   ("notosanskannada",    "NotoSansKannada[wdth,wght].ttf",    ("knda", "kn")),
    "Malayalam": ("notosansmalayalam",  "NotoSansMalayalam[wdth,wght].ttf",  ("mlym", "ml")),
    "Odia":      ("notosansoriya",      "NotoSansOriya[wdth,wght].ttf",      ("orya", "or")),
}


def ensure_font(language: str) -> str:
    """Download and cache the Noto Sans variable font for a supported language."""
    if language not in FONT_CONFIG:
        raise ValueError(f"Unsupported font language: {language}")

    FONTS_DIR.mkdir(parents=True, exist_ok=True)
    folder, filename, _ = FONT_CONFIG[language]
    local_path = FONTS_DIR / filename

    if not local_path.exists():
        url = quote(
            f"https://raw.githubusercontent.com/google/fonts/main/ofl/{folder}/{filename}",
            safe=":/",
        )
        urlretrieve(url, local_path)

    return str(local_path)


def extract_text(file_path: str | Path) -> str:
    """Extract plain text from a whitelisted .txt, .pdf, .docx, or .csv file."""
    path = Path(file_path)
    ext = path.suffix.lower()
    if ext not in ALLOWED_INPUT_EXTS:
        raise ValueError(f"Unsupported input format: {ext}")

    if ext == ".txt":
        return path.read_text(encoding="utf-8", errors="replace")

    if ext == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        return "\n".join(page.extract_text() or "" for page in reader.pages)

    if ext == ".docx":
        from docx import Document

        return "\n".join(p.text for p in Document(str(path)).paragraphs)

    # .csv
    import pandas as pd

    return pd.read_csv(path).to_string(index=False)


def save_document(text: str, output_path: str | Path, target_language: str) -> str:
    """Save translated text to .txt, .docx, .csv, or HarfBuzz-shaped .pdf."""
    path = Path(output_path)
    ext = path.suffix.lower()
    if ext not in ALLOWED_OUTPUT_EXTS:
        raise ValueError(f"Unsupported output format: {ext}")

    if ext == ".txt":
        path.write_text(text, encoding="utf-8")

    elif ext == ".docx":
        from docx import Document

        doc = Document()
        doc.add_heading("LinguaFlow - Translated Document", level=1)
        for line in text.splitlines():
            doc.add_paragraph(line)
        doc.save(str(path))

    elif ext == ".csv":
        import pandas as pd

        pd.DataFrame({"translated_text": text.splitlines()}).to_csv(
            path, index=False, encoding="utf-8-sig"
        )

    else:
        # .pdf with OpenType shaping for Indic scripts
        from fpdf import FPDF

        font_path = ensure_font(target_language)
        script, lang_code = FONT_CONFIG[target_language][2]

        pdf = FPDF()
        pdf.set_auto_page_break(auto=True, margin=15)
        pdf.add_page()
        pdf.add_font(family="LinguaFont", fname=font_path)
        pdf.set_font("LinguaFont", size=12)
        pdf.set_text_shaping(
            use_shaping_engine=True,
            direction="ltr",
            script=script,
            language=lang_code,
        )
        pdf.multi_cell(w=0, h=9, text=text)
        pdf.output(str(path))

    return os.fspath(path)
