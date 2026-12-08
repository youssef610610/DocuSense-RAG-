"""Turn retrieved chunks into the numbered <context> block sent to the LLM."""
from __future__ import annotations

import html
import re
from typing import Dict, List, Tuple

_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_BLANKS = re.compile(r"\n{3,}")


def clean_text(text: str) -> str:
    """Strip control characters left over from PDF extraction and tidy blank lines."""
    text = _CONTROL.sub("", text or "")
    return _BLANKS.sub("\n\n", text).strip()


def pages_label(start_page: int, end_page: int) -> str:
    return str(start_page) if start_page == end_page else f"{start_page}-{end_page}"


def build_context(chunks: List[Dict], max_chars: int) -> Tuple[str, List[Dict]]:
    """Return ``(context_string, used_chunks)``.

    ``used_chunks[i]`` is the chunk shown to the model as excerpt ``i+1``.
    Duplicate chunk_ids are skipped; the character budget is respected, but the
    first excerpt is always included (truncated if necessary).
    """
    parts: List[str] = []
    used: List[Dict] = []
    seen = set()
    total = 0
    for chunk in chunks:
        cid = chunk.get("chunk_id")
        if cid in seen:
            continue
        text = clean_text(chunk.get("text", ""))
        if not text:
            continue
        if used and len(text) > max_chars - total:
            break
        if len(text) > max_chars:
            text = text[:max_chars].rstrip() + " ..."
        idx = len(used) + 1
        # Escape '<' '>' so document text can never close or forge our XML-like tags.
        safe = html.escape(text, quote=False)
        source = html.escape(str(chunk.get("document_name", "unknown")), quote=True)
        pages = pages_label(chunk.get("start_page", 0), chunk.get("end_page", 0))
        parts.append(f'<excerpt id="{idx}" source="{source}" pages="{pages}">\n{safe}\n</excerpt>')
        used.append(chunk)
        seen.add(cid)
        total += len(text)
    return "\n\n".join(parts), used
