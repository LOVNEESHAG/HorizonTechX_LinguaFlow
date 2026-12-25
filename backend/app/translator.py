"""LinguaFlow translation engine built on AI4Bharat IndicTrans2.

Supports all 12 LinguaFlow languages across:
- English -> Indic  (en-indic)
- Indic   -> English (indic-en)
- Indic   -> Indic   (indic-indic)

Only one model is kept in memory at a time so it fits comfortably on a
16 GB GPU (e.g., Colab T4) or CPU.
"""

from __future__ import annotations

import gc
import os
import re
import threading
from typing import List, Optional, Sequence

import torch
import transformers
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
from transformers.utils import (
    is_flash_attn_2_available,
    is_flash_attn_greater_or_equal_2_10,
)

# Display name -> FLORES-200 language/script code expected by IndicTrans2.
LANGUAGES = {
    "English": "eng_Latn",
    "Hindi": "hin_Deva",
    "Bengali": "ben_Beng",
    "Gujarati": "guj_Gujr",
    "Marathi": "mar_Deva",
    "Punjabi": "pan_Guru",
    "Tamil": "tam_Taml",
    "Telugu": "tel_Telu",
    "Kannada": "kan_Knda",
    "Malayalam": "mal_Mlym",
    "Odia": "ory_Orya",
    "Assamese": "asm_Beng",
}

# Full 1B checkpoints (best quality, ~2.3 GB VRAM each in fp16).
FULL_MODELS = {
    "en-indic": "ai4bharat/indictrans2-en-indic-1B",
    "indic-en": "ai4bharat/indictrans2-indic-en-1B",
    "indic-indic": "ai4bharat/indictrans2-indic-indic-1B",
}

# Smaller distilled checkpoints (faster on CPU or low-VRAM GPUs).
DISTILLED_MODELS = {
    "en-indic": "ai4bharat/indictrans2-en-indic-dist-200M",
    "indic-en": "ai4bharat/indictrans2-indic-en-dist-200M",
    "indic-indic": "ai4bharat/indictrans2-indic-indic-dist-320M",
}

# Split on English sentence punctuation or Indic danda (। / ॥) followed by whitespace.
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?।॥])\s+")

# Transformers 5.x prefers `dtype`, while 4.x uses `torch_dtype`.
_DTYPE_KW = "dtype" if int(transformers.__version__.split(".")[0]) >= 5 else "torch_dtype"


def split_sentences(text: str) -> List[str]:
    """Split a paragraph into non-empty sentences for safe max_length generation."""
    cleaned = text.strip()
    if not cleaned:
        return []
    return [part.strip() for part in _SENTENCE_SPLIT_RE.split(cleaned) if part.strip()]


class LinguaFlowTranslator:
    """Thread-safe, lazy-loading wrapper around IndicTrans2 Seq2Seq models."""

    def __init__(
        self,
        device: Optional[str] = None,
        use_distilled: bool = False,
        hf_token: Optional[str] = None,
    ) -> None:
        # Auto-select GPU when available; fall back to CPU otherwise.
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.float16 if self.device.startswith("cuda") else torch.float32
        self.model_ids = DISTILLED_MODELS if use_distilled else FULL_MODELS

        # Pass token only when provided; None lets Hugging Face reuse cached login.
        self.hf_token = (
            hf_token
            or os.getenv("HF_TOKEN")
            or os.getenv("HUGGINGFACE_HUB_TOKEN")
            or None
        )

        # Enable FlashAttention-2 only on CUDA with a compatible package version.
        use_fa2 = (
            self.device.startswith("cuda")
            and is_flash_attn_2_available()
            and is_flash_attn_greater_or_equal_2_10()
        )
        self.attn_impl = "flash_attention_2" if use_fa2 else "eager"

        # Lazy state guarded by a lock so concurrent requests don't collide.
        self._lock = threading.Lock()
        self._processor = None
        self._tokenizer = None
        self._model = None
        self._current_model_id: Optional[str] = None

    def _get_processor(self):
        """Import and initialize IndicProcessor lazily (keeps module import fast)."""
        if self._processor is None:
            from IndicTransToolkit.processor import IndicProcessor

            self._processor = IndicProcessor(inference=True)
        return self._processor

    @staticmethod
    def _validate_languages(source: str, target: str) -> tuple[str, str]:
        """Validate display names and return (src_code, tgt_code)."""
        if source not in LANGUAGES:
            raise ValueError(f"Unsupported source language: {source}")
        if target not in LANGUAGES:
            raise ValueError(f"Unsupported target language: {target}")
        return LANGUAGES[source], LANGUAGES[target]

    def _select_model_id(self, src_code: str, tgt_code: str) -> str:
        """Pick the right checkpoint for the translation direction."""
        if src_code == "eng_Latn":
            return self.model_ids["en-indic"]
        if tgt_code == "eng_Latn":
            return self.model_ids["indic-en"]
        return self.model_ids["indic-indic"]

    def _load_model(self, model_id: str) -> None:
        """Load the requested model, freeing the previous one first (call under lock)."""
        if self._current_model_id == model_id and self._model is not None:
            return

        self._unload_unlocked()

        self._tokenizer = AutoTokenizer.from_pretrained(
            model_id,
            trust_remote_code=True,
            token=self.hf_token,
        )
        self._model = AutoModelForSeq2SeqLM.from_pretrained(
            model_id,
            trust_remote_code=True,
            token=self.hf_token,
            low_cpu_mem_usage=True,
            attn_implementation=self.attn_impl,
            **{_DTYPE_KW: self.dtype},
        ).to(self.device)
        self._model.eval()
        self._current_model_id = model_id

    def _unload_unlocked(self) -> None:
        """Release model weights from RAM/VRAM (caller must hold self._lock)."""
        self._model = None
        self._tokenizer = None
        self._current_model_id = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def unload(self) -> None:
        """Public helper to free the cached model from memory."""
        with self._lock:
            self._unload_unlocked()

    def translate_batch(
        self,
        texts: Sequence[str],
        source: str,
        target: str,
        batch_size: int = 8,
        max_length: int = 256,
        num_beams: int = 5,
    ) -> List[str]:
        """Translate a sequence of strings while preserving order and blank entries."""
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")

        src_code, tgt_code = self._validate_languages(source, target)
        if not texts or src_code == tgt_code:
            return list(texts)

        # Skip empty strings so the model only runs on real text.
        results = list(texts)
        non_empty = [(idx, txt.strip()) for idx, txt in enumerate(texts) if txt and txt.strip()]
        if not non_empty:
            return results

        model_id = self._select_model_id(src_code, tgt_code)
        processor = self._get_processor()

        with self._lock:
            self._load_model(model_id)

            for start in range(0, len(non_empty), batch_size):
                chunk = non_empty[start : start + batch_size]
                chunk_texts = [txt for _, txt in chunk]

                # 1. Normalize script, replace entities, and prepend direction tags.
                preprocessed = processor.preprocess_batch(
                    chunk_texts,
                    src_lang=src_code,
                    tgt_lang=tgt_code,
                )

                # 2. Tokenize and move tensors to the active device.
                inputs = self._tokenizer(
                    preprocessed,
                    truncation=True,
                    padding="longest",
                    return_tensors="pt",
                    return_attention_mask=True,
                ).to(self.device)

                # 3. Generate translations with beam search and KV caching.
                with torch.inference_mode():
                    generated = self._model.generate(
                        **inputs,
                        use_cache=True,
                        max_length=max_length,
                        num_beams=num_beams,
                        num_return_sequences=1,
                    )

                # 4. Decode tokens and restore entities/script formatting.
                decoded = self._tokenizer.batch_decode(
                    generated,
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=True,
                )
                translated = processor.postprocess_batch(decoded, lang=tgt_code)

                for (idx, _), out_text in zip(chunk, translated):
                    results[idx] = out_text

        return results

    def translate(
        self,
        text: str,
        source: str,
        target: str,
        batch_size: int = 8,
        max_length: int = 256,
        num_beams: int = 5,
    ) -> str:
        """Translate a single string or multi-line paragraph without dropping sentences."""
        src_code, tgt_code = self._validate_languages(source, target)
        if not text.strip() or src_code == tgt_code:
            return text

        # Split line by line and then sentence by sentence to avoid truncation.
        lines = text.splitlines()
        flat_sentences: List[str] = []
        line_slices: List[tuple[int, int]] = []

        for line in lines:
            sents = split_sentences(line)
            start = len(flat_sentences)
            flat_sentences.extend(sents)
            line_slices.append((start, len(flat_sentences)))

        translated_sents = self.translate_batch(
            flat_sentences,
            source=source,
            target=target,
            batch_size=batch_size,
            max_length=max_length,
            num_beams=num_beams,
        )

        # Rebuild the original line breaks.
        return "\n".join(
            " ".join(translated_sents[start:end]) if start < end else ""
            for start, end in line_slices
        )


if __name__ == "__main__":
    # Quick local check (requires IndicTransToolkit + HF access to gated models).
    translator = LinguaFlowTranslator(use_distilled=not torch.cuda.is_available())
    print(f"Device: {translator.device} | dtype: {translator.dtype} | attn: {translator.attn_impl}")
    sample = "Hello, how are you? India is a beautiful country."
    print("EN -> HI:", translator.translate(sample, source="English", target="Hindi"))
