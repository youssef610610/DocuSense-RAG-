"""Adapters that integrate the team's existing RAG modules.

The copied Member 2/3/4 source files are kept unchanged. This module only
connects their public interfaces and adds per-session PDF upload support.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parent
COMPONENTS = ROOT / "team_components"
MEMBER1_DIR = COMPONENTS / "member1"
MEMBER2_DIR = COMPONENTS / "member2"
MEMBER3_DIR = COMPONENTS / "member3"
MEMBER4_DIR = COMPONENTS / "member4"

for _path in (str(MEMBER1_DIR), str(MEMBER2_DIR), str(MEMBER3_DIR), str(MEMBER4_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from member1_processing import extract_pdf_pages  # noqa: E402
from chunking_module import add_flags, build_chunks, prepare_pages  # noqa: E402
from rag_llm import AnswerGenerator  # noqa: E402

QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
EMBEDDING_MODEL_NAME = "BAAI/bge-small-en-v1.5"


def load_team_retriever():
    """Load Member 3's delivered FAISS index and retrieval implementation.

    Import the FAISS-backed module only when the real index is requested. This
    keeps lightweight adapter/unit tests runnable without the optional vector
    runtime installed.
    """
    from retrieval import RAGRetriever  # noqa: E402

    return RAGRetriever(
        index_path=str(MEMBER3_DIR / "faiss.index"),
        metadata_path=str(MEMBER3_DIR / "metadata.jsonl"),
        model_name=EMBEDDING_MODEL_NAME,
    )


def process_uploaded_pdf(filename: str, pdf_bytes: bytes):
    """Run Member 1 extraction/quality flags, then Member 2's unchanged chunker."""
    pages = extract_pdf_pages(filename, pdf_bytes)
    if pages.empty:
        return pages, []

    usable, _excluded = prepare_pages(pages)
    if usable.empty:
        return pages, []

    chunks = build_chunks(usable)  # Member 2 defaults: 300 tokens / 30 overlap
    if not chunks:
        return pages, []

    final = add_flags(chunks, verbose=False)
    return pages, ([] if final.empty else final.to_dict(orient="records"))


def chunk_uploaded_pdf(filename: str, pdf_bytes: bytes) -> List[Dict[str, Any]]:
    """Backward-compatible wrapper returning only the generated chunks."""
    _pages, chunks = process_uploaded_pdf(filename, pdf_bytes)
    return chunks


def embed_chunks(chunks: Sequence[Dict[str, Any]], model) -> np.ndarray:
    """Embed upload chunks with the same BGE model used by Member 3."""
    if not chunks:
        return np.empty((0, 384), dtype=np.float32)
    texts = [str(chunk.get("text", "")) for chunk in chunks]
    vectors = model.encode(
        texts,
        batch_size=32,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    vectors = np.asarray(vectors, dtype=np.float32)
    if vectors.ndim != 2 or vectors.shape[1] != 384:
        raise ValueError(f"Member 3 expects 384-dimensional BGE embeddings; received shape {vectors.shape}.")
    if not np.isfinite(vectors).all():
        raise ValueError("Embedding model returned non-finite values; upload was not indexed.")
    return vectors


class CombinedRetriever:
    """Merge Member 3 retrieval with upload vectors held only in session memory.

    The original FAISS index is read-only. Both corpora use normalized BGE vectors
    and cosine similarity scores, so their results can be merged by score.
    """

    def __init__(self, base_retriever, uploaded_chunks=None, uploaded_vectors=None):
        self.base = base_retriever
        self.uploaded_chunks = list(uploaded_chunks or [])
        self.uploaded_vectors = (
            np.empty((0, 384), dtype=np.float32)
            if uploaded_vectors is None
            else np.asarray(uploaded_vectors, dtype=np.float32)
        )
        if self.uploaded_vectors.ndim != 2 or self.uploaded_vectors.shape[1] != 384:
            raise ValueError(f"Uploaded vectors must have shape (n, 384); received {self.uploaded_vectors.shape}.")
        if len(self.uploaded_chunks) != len(self.uploaded_vectors):
            raise ValueError("Uploaded chunks and embedding rows must have equal lengths.")
        required = {"chunk_id", "document_id", "document_name", "start_page", "end_page", "text"}
        for i, chunk in enumerate(self.uploaded_chunks):
            missing = required.difference(chunk)
            if missing:
                raise ValueError(f"Uploaded chunk {i} is missing metadata fields: {', '.join(sorted(missing))}.")

    def retrieve(self, question: str, top_k: int = 5, exclude_references: bool = True):
        if not question or not question.strip():
            raise ValueError("Question cannot be empty.")
        k = max(int(top_k), 1)

        results = self.base.retrieve(
            question, top_k=k, exclude_references=exclude_references
        )

        if self.uploaded_chunks:
            query_vector = self.base.model.encode(
                [QUERY_PREFIX + question.strip()],
                normalize_embeddings=True,
                convert_to_numpy=True,
            )
            query_vector = np.asarray(query_vector, dtype=np.float32)[0]
            scores = self.uploaded_vectors @ query_vector

            added = 0
            for idx in np.argsort(-scores):
                chunk = self.uploaded_chunks[int(idx)]
                if exclude_references and chunk.get("is_reference", False):
                    continue
                results.append({
                    "rank": 0,
                    "chunk_id": chunk["chunk_id"],
                    "score": float(scores[int(idx)]),
                    "document_id": chunk["document_id"],
                    "document_name": chunk["document_name"],
                    "start_page": int(chunk["start_page"]),
                    "end_page": int(chunk["end_page"]),
                    "text": chunk["text"],
                })
                added += 1
                if added >= k:
                    break

        results.sort(key=lambda item: float(item.get("score", 0.0)), reverse=True)
        deduped, seen = [], set()
        for item in results:
            cid = item.get("chunk_id")
            if cid in seen:
                continue
            seen.add(cid)
            item = dict(item)
            item["rank"] = len(deduped) + 1
            deduped.append(item)
            if len(deduped) >= k:
                break
        return deduped


def make_answer_generator(retriever) -> AnswerGenerator:
    """Use Member 4's AnswerGenerator and its configured provider unchanged."""
    return AnswerGenerator.from_env(retriever)
