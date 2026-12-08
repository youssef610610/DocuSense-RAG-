"""
chunking_module.py  -  Member 2 (Chunking & Embeddings)

Turns the page-level output of Document Processing (extracted_documents.jsonl +
extraction_quality.csv) into chunks with metadata, ready for embedding.

Final settings chosen from our experiments:
    chunk size    = 300 tokens (tiktoken cl100k_base)
    chunk overlap = 30 tokens (10%)

Usage (Python / Colab):
    from chunking_module import run_pipeline
    final = run_pipeline("extracted_documents.jsonl", "extraction_quality.csv", out_dir="out")

Usage (command line):
    python chunking_module.py extracted_documents.jsonl extraction_quality.csv --out out

Requires: pandas, tiktoken, langchain-text-splitters
"""

import argparse
import bisect
import json
import os
import re

import pandas as pd

DEFAULT_CHUNK_SIZE = 300
DEFAULT_CHUNK_OVERLAP = 30

# Recursive order: paragraph -> sentence -> line -> word -> character.
# Sentence separators come BEFORE "\n" because the PDF text is hard-wrapped
# (most single newlines are line wraps, not paragraph breaks).
SEPARATORS = ["\n\n", ". ", "? ", "! ", "\n", " ", ""]

# Pages with no usable text: kept as references only, never chunked.
EXCLUDED_STATUSES = ["empty", "skipped_visual_content"]

_CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_YEAR = re.compile(r"\b(19|20)\d{2}[a-z]?\b")
_URL = re.compile(r"https?://|doi[:.]|arxiv", re.I)


# --------------------------------------------------------------------------
# 1) Loading and page preparation
# --------------------------------------------------------------------------
def load_pages(jsonl_path, quality_csv):
    """Load page records and attach quality_status (joined on document_id + page_number)."""
    with open(jsonl_path, encoding="utf-8") as f:
        pages = pd.DataFrame([json.loads(line) for line in f if line.strip()])
    quality = pd.read_csv(quality_csv)
    return pages.merge(
        quality[["document_id", "page_number", "quality_status"]],
        on=["document_id", "page_number"],
        how="left",
        validate="one_to_one",
    )


def prepare_pages(pages):
    """Split into (usable, excluded) pages and remove soft hyphens from the text.

    Only soft hyphens (U+00AD) are removed: they are invisible hyphenation marks
    that split words such as 'Bag<SHY>\\nging'. Nothing else in the text is changed
    (equations / control characters are intentionally left untouched).
    """
    excluded = pages[pages["extraction_status"].isin(EXCLUDED_STATUSES)].copy()
    usable = pages[~pages.index.isin(excluded.index)].copy()
    usable = usable.sort_values(["document_id", "page_number"]).reset_index(drop=True)

    usable["text_raw"] = usable["text"]
    usable["text"] = (
        usable["text"]
        .str.replace("\xad\n", "", regex=False)
        .str.replace("\xad", "", regex=False)
    )
    return usable, excluded


# --------------------------------------------------------------------------
# 2) Chunking
# --------------------------------------------------------------------------
def make_token_counter():
    """Token counter. disallowed_special=() is required: some pages contain the literal
    text '<|endoftext|>' which tiktoken otherwise refuses to encode."""
    import tiktoken

    enc = tiktoken.get_encoding("cl100k_base")

    def count_tokens(text):
        return len(enc.encode(text, disallowed_special=()))

    return count_tokens


def build_chunks(usable, chunk_size=DEFAULT_CHUNK_SIZE, chunk_overlap=DEFAULT_CHUNK_OVERLAP,
                 count_tokens=None):
    """Chunk each document separately (chunks never mix documents) and keep page ranges.

    Each document's pages are concatenated so a sentence that runs across a page
    break stays intact; the start offset of every page is remembered so each chunk
    can be mapped back to start_page / end_page.
    """
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    count_tokens = count_tokens or make_token_counter()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=count_tokens,
        separators=SEPARATORS,
        keep_separator="end",  # sentence punctuation stays at the end of its sentence
        add_start_index=True,
    )

    all_chunks = []
    for doc_id, g in usable.groupby("document_id", sort=True):
        g = g.sort_values("page_number")

        full_text, page_starts = "", []
        for text in g["text"]:
            page_starts.append(len(full_text))
            full_text += text + "\n"
        page_nums = g["page_number"].tolist()
        page_quals = g["quality_status"].tolist()
        doc_name = g["document_name"].iloc[0]

        cursor = 0
        for i, piece in enumerate(splitter.create_documents([full_text])):
            start = piece.metadata["start_index"]
            if start < 0:  # fallback if the splitter could not locate the chunk
                start = full_text.find(piece.page_content[:80], cursor)
                if start < 0:
                    start = cursor
            cursor = max(cursor, start)
            end = min(start + len(piece.page_content) - 1, len(full_text) - 1)

            si = bisect.bisect_right(page_starts, start) - 1
            ei = bisect.bisect_right(page_starts, end) - 1

            all_chunks.append({
                "chunk_id": f"{doc_id}_chunk_{i:04d}",
                "chunk_index": i,
                "document_id": doc_id,
                "document_name": doc_name,
                "start_page": page_nums[si],
                "end_page": page_nums[ei],
                "quality_flag": "needs_review" if "needs_review" in page_quals[si:ei + 1] else "good",
                "token_count": count_tokens(piece.page_content),
                "char_count": len(piece.page_content),
                "text": piece.page_content,
            })
    return all_chunks


# --------------------------------------------------------------------------
# 3) Metadata flags
# --------------------------------------------------------------------------
def ref_density(text):
    """Years + 2 x (URLs/DOIs) per 100 words. Reference lists score high."""
    words = max(len(text.split()), 1)
    return 100 * (len(_YEAR.findall(text)) + 2 * len(_URL.findall(text))) / words


def add_flags(chunks, verbose=True):
    """Add metadata flags and drop header-only chunks.

    has_control_chars : chunk contains control characters (garbled equations from
                        extraction). Flagged only, never modified.
    is_reference      : chunk looks like a bibliography. Flagged only, not removed;
                        the retrieval stage decides whether to filter it.
    Dropped           : chunks that are a repeated page header and nothing else
                        (< 30 tokens and the same text appears 5+ times).
    """
    cdf = pd.DataFrame(chunks)

    cdf["has_control_chars"] = cdf["text"].apply(lambda s: bool(_CTRL.search(s)))

    bib_lines = cdf["text"].apply(lambda t: len(re.findall(r"(?m)^\s*\[\d+\]", t)))
    density = cdf["text"].apply(ref_density)
    doc_pages = cdf.groupby("document_id")["end_page"].transform("max")
    in_back_part = cdf["start_page"] >= 0.4 * doc_pages
    cdf["is_reference"] = (bib_lines >= 3) | ((density >= 8) & in_back_part)

    norm = cdf["text"].str.strip()
    header_only = (cdf["token_count"] < 30) & (norm.map(norm.value_counts()) >= 5)
    if verbose:
        print("header-only chunks dropped:", int(header_only.sum()))
    return cdf[~header_only].reset_index(drop=True)


# --------------------------------------------------------------------------
# 4) End-to-end pipeline
# --------------------------------------------------------------------------
def run_pipeline(jsonl_path, quality_csv, out_dir=None,
                 chunk_size=DEFAULT_CHUNK_SIZE, chunk_overlap=DEFAULT_CHUNK_OVERLAP):
    """pages -> chunks with metadata. Saves chunks.jsonl, chunks.csv and
    excluded_pages.csv into out_dir (if given) and returns the chunks DataFrame.

    Row i of the returned DataFrame / chunks.jsonl must be the same row i of any
    embeddings array generated from final['text'].
    """
    pages = load_pages(jsonl_path, quality_csv)
    usable, excluded = prepare_pages(pages)
    print(f"pages: {len(pages)} | usable: {len(usable)} | excluded: {len(excluded)}")

    final = add_flags(build_chunks(usable, chunk_size, chunk_overlap))
    print(f"chunks: {len(final)} | references: {int(final['is_reference'].sum())} | "
          f"control chars: {int(final['has_control_chars'].sum())} | "
          f"needs_review: {int((final['quality_flag'] == 'needs_review').sum())}")

    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        final.to_json(os.path.join(out_dir, "chunks.jsonl"), orient="records", lines=True, force_ascii=False)
        final.to_csv(os.path.join(out_dir, "chunks.csv"), index=False)
        excluded[["document_id", "document_name", "page_number", "extraction_status"]].to_csv(
            os.path.join(out_dir, "excluded_pages.csv"), index=False)
        print("saved to:", out_dir)
    return final


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Chunk extracted PDF pages with metadata.")
    ap.add_argument("jsonl_path")
    ap.add_argument("quality_csv")
    ap.add_argument("--out", default="out")
    ap.add_argument("--size", type=int, default=DEFAULT_CHUNK_SIZE)
    ap.add_argument("--overlap", type=int, default=DEFAULT_CHUNK_OVERLAP)
    a = ap.parse_args()
    run_pipeline(a.jsonl_path, a.quality_csv, a.out, a.size, a.overlap)
