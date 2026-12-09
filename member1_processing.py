"""Member 1-compatible PDF processing adapter used by the live upload path.

The delivered Member 1 archive contains the processed dataset and its methodology
report, but no reusable Python extraction module. This adapter therefore applies
the documented PyMuPDF extraction rules and preserves the same page-level schema.
It deliberately flags repeated header/footer candidates instead of deleting them,
matching Member 1's documented decision not to remove potentially meaningful text.
OCR is not performed, as documented by Member 1.
"""
from __future__ import annotations

import hashlib
import os
import re
from collections import Counter
from typing import Any

import fitz
import pandas as pd


def _clean_text(text: str) -> str:
    text = (text or "").replace("\r\n", "\n").replace("\r", "\n")
    text = "\n".join(line.strip() for line in text.split("\n"))
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _repeated_margin_lines(page_texts: list[str], min_fraction: float = 0.30) -> set[str]:
    """Find repeated first/last two non-empty lines; never remove them automatically."""
    if len(page_texts) < 3:
        return set()
    counts: Counter[str] = Counter()
    for text in page_texts:
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        for line in set(lines[:2] + lines[-2:]):
            if len(line) >= 3:
                counts[line] += 1
    threshold = max(3, int(len(page_texts) * min_fraction + 0.999))
    return {line for line, count in counts.items() if count >= threshold}


def extract_pdf_pages(filename: str, pdf_bytes: bytes) -> pd.DataFrame:
    """Return page records matching Member 1's extraction/quality conventions."""
    if not pdf_bytes:
        raise ValueError(f"{filename}: uploaded PDF is empty.")
    digest = hashlib.sha256(filename.encode("utf-8") + b"\0" + pdf_bytes).hexdigest()[:12]
    document_id = f"upload_{digest}"
    try:
        with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
            raw_pages: list[dict[str, Any]] = []
            for page_idx, page in enumerate(doc):
                raw_text = page.get_text("text") or ""
                text = _clean_text(raw_text)
                has_images = bool(page.get_images(full=True))
                ocr_status = "not_needed"
                if not text and has_images and os.getenv("OCR_ENABLED", "false").lower() in {"1", "true", "yes"}:
                    try:
                        ocr_page = page.get_textpage_ocr(
                            language=os.getenv("OCR_LANGUAGE", "eng"), dpi=300, full=True
                        )
                        raw_text = page.get_text("text", textpage=ocr_page) or ""
                        text = _clean_text(raw_text)
                        ocr_status = "completed" if text else "no_text_found"
                    except Exception as ocr_exc:
                        ocr_status = f"unavailable: {type(ocr_exc).__name__}"
                char_count = len(re.sub(r"\s+", "", text))
                if char_count >= 20:
                    extraction_status, quality_status = "extracted", "good"
                elif text:
                    extraction_status, quality_status = "low_text", "needs_review"
                elif has_images:
                    extraction_status, quality_status = "skipped_visual_content", "visual_content_skipped"
                else:
                    extraction_status, quality_status = "empty", "empty_page"
                raw_pages.append({
                    "document_id": document_id,
                    "document_name": filename,
                    "page_number": page_idx + 1,
                    "text": text,
                    "char_count": char_count,
                    "extraction_status": extraction_status,
                    "quality_status": quality_status,
                    "original_char_count": len(re.sub(r"\s+", "", raw_text)),
                    "cleaned_char_count": char_count,
                    "has_images": has_images,
                    "ocr_status": ocr_status,
                })
    except Exception as exc:
        raise ValueError(f"Could not read '{filename}' as a valid PDF: {exc}") from exc

    candidates = _repeated_margin_lines([row["text"] for row in raw_pages])
    for row in raw_pages:
        lines = [line.strip() for line in row["text"].splitlines() if line.strip()]
        row["repeated_header_footer_candidates"] = [line for line in set(lines[:2] + lines[-2:]) if line in candidates]
    return pd.DataFrame(raw_pages)
