# Chunking & Embeddings: Dataset Documentation & Handoff

**Owner:** Member 2 (Chunking & Embeddings)
**Input from:** Member 1 (Document Processing, `extracted_documents.jsonl` + `extraction_quality.csv`)
**Hand off to:** whoever builds the Vector DB / Retrieval stage

This folder contains the chunked and embedded version of the 12 PDF documents (1,548 pages) prepared by Member 1, together with the experiments used to choose the chunking settings and the embedding model.

---

## 1. Status at a glance

| Deliverable | Status | File(s) |
|---|---|---|
| Chunking Module | Done | `chunking_module.py` |
| Chunking Experiments | Done | `chunking_experiments.csv` |
| Embedding Model Comparison | Done | `embedding_comparison.csv`, `truncation_check.csv` |
| Chunks with Metadata | Done | `chunks.jsonl`, `chunks.csv` |
| Embedding Output | Done | `embeddings_BGE-small.npy` (recommended), `embeddings_MiniLM-L6.npy`, `embeddings_MPNet.npy` |

**Final choices:** recursive character splitting, **300 tokens** per chunk, **30 tokens** overlap, embedding model **BAAI/bge-small-en-v1.5** (384 dimensions).

**Not done (see section 9):** vector database, retrieval pipeline, answer generation, error analysis of the failed retrieval questions, semantic chunking, OCR for visual pages.

---

## 2. Folder contents

```text
rag_member2/
│
├── README.md
├── chunking_module.py
├── chunks.jsonl
├── chunks.csv
├── embeddings_BGE-small.npy
├── embeddings_MiniLM-L6.npy
├── embeddings_MPNet.npy
├── chunking_experiments.csv
├── truncation_check.csv
├── embedding_comparison.csv
└── excluded_pages.csv
```

| File | What it is |
|---|---|
| `chunking_module.py` | Reproducible pipeline: pages -> chunks with metadata. |
| `chunks.jsonl` | **Primary chunk file.** One JSON object per chunk (3,495 chunks). |
| `chunks.csv` | Same data as `chunks.jsonl` in table form, for inspection. Do not treat it as a separate dataset. |
| `embeddings_*.npy` | NumPy float32 arrays, one row per chunk, L2-normalized. See section 6. |
| `chunking_experiments.csv` | 9 chunking configurations (3 sizes x 3 overlaps) with structural metrics. |
| `truncation_check.csv` | How many chunks each embedding model would truncate, for 300/30 and 500/50 chunks. |
| `embedding_comparison.csv` | Retrieval quality (Recall@k, MRR@10) of the 3 models on the team's question set. |
| `excluded_pages.csv` | The 14 pages that were not chunked (empty or visual-only). Kept as references. |

The original PDFs, Member 1's four files and the team's `evaluation_questions.jsonl` are **not** included here.

---

## 3. Chunk format (`chunks.jsonl`)

```json
{
  "chunk_id": "doc_001_chunk_0042",
  "chunk_index": 42,
  "document_id": "doc_001",
  "document_name": "AI_Cybersecurity.pdf",
  "start_page": 29,
  "end_page": 30,
  "quality_flag": "good",
  "token_count": 287,
  "char_count": 1304,
  "has_control_chars": false,
  "is_reference": false,
  "text": "Chunk content..."
}
```

| Field | Description |
|---|---|
| `chunk_id` | Unique ID: `<document_id>_chunk_<index>`. |
| `chunk_index` | Position of the chunk inside its document (starts at 0). There can be gaps because header-only chunks were removed. |
| `document_id`, `document_name` | Same values as in Member 1's files. |
| `start_page`, `end_page` | Source page range. A chunk can span two pages. **Use both when citing** (for example "p. 29-30"; if equal, a single page). |
| `quality_flag` | `needs_review` if any source page was `needs_review` in `extraction_quality.csv`, otherwise `good`. |
| `token_count` | Chunk length in tokens (tiktoken `cl100k_base`). Not the same as the embedding model's own token count. |
| `char_count` | Chunk length in characters. |
| `has_control_chars` | `true` if the chunk contains control characters. These come from garbled equations during PDF extraction. The text is left unchanged. |
| `is_reference` | `true` if the chunk looks like a bibliography or reference list (heuristic, see section 5). Flagged only, never removed. |
| `text` | The chunk text. |

**Counts:** 3,540 chunks were produced, and 45 header-only chunks were dropped, leaving **3,495**. To get the counts of flagged chunks:

```python
import pandas as pd
df = pd.read_json("chunks.jsonl", lines=True)
print(len(df), df["is_reference"].sum(), df["has_control_chars"].sum(), (df["quality_flag"] == "needs_review").sum())
```

---

## 4. How the chunks were built

1. **Input:** `extracted_documents.jsonl` joined with `extraction_quality.csv` on `document_id + page_number` (not on row order).
2. **Excluded pages:** pages with `extraction_status` `empty` (4) or `skipped_visual_content` (10) are not chunked (`excluded_pages.csv`). `low_text` and `needs_review` pages are kept.
3. **Soft hyphen cleanup:** 698 soft hyphens (U+00AD, 690 of them in `AI_Cybersecurity.pdf`) were removed, so words split like `Bag<SHY>⏎ging` become `Bagging`. This is the **only** change made to the text.
4. **One document at a time:** all pages of a document are concatenated (so a sentence that runs across a page break stays whole) and the start offset of every page is remembered. Chunks never mix documents.
5. **Recursive splitting** with separators `["\n\n", ". ", "? ", "! ", "\n", " ", ""]` (paragraph, sentence, line, word, character), `keep_separator="end"`, chunk size 300 and overlap 30 measured in `cl100k_base` tokens.
6. **Page mapping:** each chunk's character offsets are mapped back to `start_page` / `end_page`.
7. **Flags and clean-up:** `has_control_chars`, `is_reference`, and removal of header-only chunks (see section 5).

Two things worth knowing about the splitter:

- **Sentence separators come before `"\n"` on purpose.** The extracted PDF text is hard-wrapped (about 63,000 single newlines vs about 2,400 paragraph breaks). With `"\n"` first, about 70% of chunks ended mid-sentence and about 35% started mid-sentence. After the change, chunks start and end at sentence boundaries far more often.
- **The effective overlap is smaller than requested** because the splitter repeats whole sentences only (a 10% overlap setting gave about 3% extra tokens).

---

## 5. Flags and what was removed

| Item | Treatment | Why |
|---|---|---|
| Soft hyphens | Removed from the text | Invisible formatting characters that break words for the tokenizer. |
| Header-only chunks (45) | **Dropped** | A repeated page header with nothing else (for example `AN INTRODUCTION TO INFORMATION SECURITY`, a 6-token chunk that appeared many times in `Cybersecurity_Information_Security.pdf`). Rule: fewer than 30 tokens and the same text appears 5+ times. |
| Control characters | Flagged (`has_control_chars`), **not changed** | Garbled equations, mostly in `Quantum_Electrical_Circuits.pdf` and `Healthcare_&_Public Health.pdf`. Member 1's README says not to guess or replace them. |
| Reference lists | Flagged (`is_reference`), **not removed** | They are keyword-rich and can compete with real answers in retrieval. The filter decision belongs to the retrieval stage. |
| Running headers inside chunks | Not removed | Some page headers (for example `NIST AI 100-2e2025 March 2025`) are still embedded in the middle of chunk text. |

**How `is_reference` is computed** (a heuristic, not perfect):

- the chunk has 3 or more lines starting with `[number]`, **or**
- `(number of years + 2 x number of URLs/DOIs) per 100 words >= 8` **and** the chunk is in the last 60% of its document (`start_page >= 0.4 x document length`).

It was calibrated by hand on a small number of pages. It can miss some reference lists and, rarely, flag a normal chunk. Excluding flagged chunks never reduced recall on the question set (section 7).

---

## 6. Embeddings

| File | Model | Dimensions | Max input (tokens) |
|---|---|---|---|
| `embeddings_BGE-small.npy` | `BAAI/bge-small-en-v1.5` | 384 | 512 |
| `embeddings_MiniLM-L6.npy` | `sentence-transformers/all-MiniLM-L6-v2` | 384 | 256 |
| `embeddings_MPNet.npy` | `sentence-transformers/all-mpnet-base-v2` | 768 | 384 |

Rules for using them:

1. **Row i of every `.npy` file is row i of `chunks.jsonl`.** Never re-sort or filter `chunks.jsonl` before pairing them. If you need a subset, filter both with the same boolean mask.
2. **The vectors are L2-normalized**, so cosine similarity equals the dot product.
3. **BGE-small needs a prefix on queries only.** Prefix every *query* with `Represent this sentence for searching relevant passages: ` and do **not** prefix the chunks (they were embedded without it). Without the prefix, retrieval quality drops.
4. Generated with `sentence-transformers`, `batch_size=64`, `normalize_embeddings=True`. On a T4 GPU all three models take about a minute each. On CPU the same job takes over an hour.

Minimal retrieval example:

```python
import numpy as np, pandas as pd
from sentence_transformers import SentenceTransformer

chunks = pd.read_json("chunks.jsonl", lines=True)
emb = np.load("embeddings_BGE-small.npy")
assert len(chunks) == emb.shape[0]

model = SentenceTransformer("BAAI/bge-small-en-v1.5")
PREFIX = "Represent this sentence for searching relevant passages: "
q = model.encode([PREFIX + "What is a membership inference attack?"], normalize_embeddings=True)

scores = (q @ emb.T)[0]
scores[chunks["is_reference"].values] = -1       # optional: hide reference chunks
for i in np.argsort(-scores)[:5]:
    r = chunks.iloc[i]
    print(round(float(scores[i]), 3), r["document_name"], f"p.{r['start_page']}-{r['end_page']}")
```

---

## 7. Experiment results

### 7.1 Chunking experiments (`chunking_experiments.csv`)

Token counts use tiktoken `cl100k_base`. Overlap is in tokens.

| size | overlap | chunks | mean tok | tiny % (<50 tok) | cross-page % | ends clean % | starts lower % | inflation |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 300 | 0 | 3478 | 218 | 5.6 | 37.3 | 76.0 | 7.2 | 1.00 |
| 300 | 30 | 3540 | 220 | 4.8 | 37.6 | 76.3 | 6.8 | 1.03 |
| 300 | 60 | 3703 | 224 | 3.2 | 37.9 | 77.1 | 7.0 | 1.09 |
| 500 | 0 | 1997 | 380 | 3.0 | 60.5 | 70.4 | 8.7 | 1.00 |
| 500 | 50 | 2057 | 381 | 2.2 | 60.0 | 71.0 | 7.1 | 1.03 |
| 500 | 100 | 2172 | 389 | 2.0 | 60.6 | 72.1 | 7.4 | 1.11 |
| 800 | 0 | 1164 | 651 | 0.9 | 86.4 | 67.5 | 9.1 | 1.00 |
| 800 | 80 | 1207 | 657 | 1.0 | 87.0 | 67.9 | 9.6 | 1.05 |
| 800 | 160 | 1285 | 667 | 0.5 | 86.8 | 67.9 | 8.2 | 1.13 |

Column meanings: *cross-page %* is the share of chunks spanning two pages (higher means less precise citations). *ends clean %* is the share ending in `. ? ! : ; )`, and *starts lower %* is the share starting with a lowercase letter (a sign of a mid-sentence start). *inflation* is total chunk tokens divided by original tokens. These are structural metrics only. They say nothing about retrieval quality. Low "ends clean" values are partly expected because reference lists, tables and equations do not end with a sentence mark.

### 7.2 Truncation by embedding model (`truncation_check.csv`)

Share of chunks longer than the model's maximum input, counted with each model's own tokenizer:

| Model | Max input | 300/30 truncated | 500/50 truncated |
|---|---:|---:|---:|
| MiniLM-L6 | 256 | 31.1% | 80.7% |
| BGE-small | 512 | 0.6% | 0.9% |
| MPNet | 384 | 0.7% | 54.6% |

The 800-token setting was dropped from consideration: its average chunk (about 650 tokens) is above the 512-token limit of every model tested. This is an inference from the averages, it was not measured directly.

### 7.3 Retrieval comparison (`embedding_comparison.csv`)

Evaluated on the team's `evaluation_questions.jsonl` (120 questions, 10 per document; **119 used**). A question counts as a hit when a returned chunk comes from the correct document and its page range covers the correct page. `refs_excluded = True` means reference chunks were hidden before ranking.

| Model | refs excluded | Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR@10 |
|---|---|---:|---:|---:|---:|---:|
| **BGE-small** | no | **0.639** | 0.849 | 0.874 | 0.924 | **0.748** |
| **BGE-small** | yes | 0.639 | 0.849 | 0.874 | 0.924 | 0.748 |
| MiniLM-L6 | no | 0.462 | 0.714 | 0.807 | 0.908 | 0.609 |
| MiniLM-L6 | yes | 0.471 | 0.723 | 0.807 | 0.916 | 0.616 |
| MPNet | no | 0.479 | 0.739 | 0.807 | 0.849 | 0.620 |
| MPNet | yes | 0.496 | 0.739 | 0.807 | 0.849 | 0.631 |

Reading the table:

- BGE-small is clearly best at the top ranks (about 17 points higher Recall@1 and 13 points higher MRR@10 than the others). With 119 questions, one question is about 0.8 points, so differences of 1-3 points are noise.
- The gap narrows at Recall@10 (0.924 vs 0.908 for MiniLM).
- Hiding reference chunks did not hurt any model. Note the question set contains no question whose answer is inside a reference list, so this does not measure that case.
- MiniLM-L6 is handicapped: its 256-token limit truncates 31% of the 300-token chunks.

### 7.4 Problems found in the question set

- The question "How often may daytime asthma symptoms occur for asthma to count as well controlled under this protocol?" is labeled `AI_Ethics_and_Governance_in_Healthcare.pdf` p.23, but the answer is in `Healthcare_&_Public Health.pdf` p.23. It was **excluded** from the evaluation. The label should be fixed in the source file.
- Two questions about "a photo after it is shared online" (`Fundamentals_of_Cybersecurity.pdf`, pages 6 and 8) are near-duplicates, and both pages cover the topic. Pages 6 **and** 8 were accepted as correct for both.
- Many questions say "on this page" or "described here" and cannot be answered by any retrieval model. Absolute scores are therefore lower than they would be with standalone questions.

---

## 8. How to reproduce

```bash
pip install pandas tiktoken langchain-text-splitters
python chunking_module.py extracted_documents.jsonl extraction_quality.csv --out out
```

or from Python:

```python
from chunking_module import run_pipeline
final = run_pipeline("extracted_documents.jsonl", "extraction_quality.csv", out_dir="out",
                     chunk_size=300, chunk_overlap=30)
```

The output should have **3,495 chunks**. Expect a different count if the input files or the settings change.

Notes and pitfalls:

- **`disallowed_special=()` is required** when counting tokens. Some pages contain the literal text `<|endoftext|>`, and tiktoken raises an error on it otherwise. The module already handles this.
- `keep_separator="end"` needs a recent `langchain-text-splitters`.
- Embeddings must be regenerated whenever the chunks change, because row order and count must match.
- Use a GPU for embedding generation (`device="cuda"`). In Colab the local files disappear when the runtime resets, so copy outputs to Drive.

---

## 9. Known limitations and suggested next steps

**Inherited from Document Processing (Member 1):** no OCR, no image or diagram understanding, and partly garbled equations (mainly `Physics_Condensed_Matter.pdf` and `Quantum_Electrical_Circuits.pdf`). Page-level quality labels are heuristic.

**Specific to this stage:**

- Running page headers can still appear inside chunk text.
- `is_reference` is a heuristic and may be wrong for a few chunks.
- Page ranges are derived from character offsets, and a chunk that spans two pages cites both even if the answer is on only one.
- Chunk size was chosen from structural metrics and embedding-model limits, then checked on one retrieval question set. Only sizes 300, 500 and 800 with three overlaps were tried.
- Semantic chunking was not tried (the project plan lists it as optional).

**Suggested next steps for the next person:**

1. Load `chunks.jsonl` and `embeddings_BGE-small.npy` into the vector store (FAISS or ChromaDB), keeping all metadata fields. Store `is_reference`, `has_control_chars` and `quality_flag` so they can be used as filters.
2. Decide the default for reference chunks (recommended: filter them out at query time, but keep them in the index).
3. Remember the BGE query prefix (section 6).
4. Run an error analysis on the questions that missed the top 10 (about 8% for BGE-small) to separate real retrieval failures from unanswerable "on this page" questions.
5. Consider returning neighboring chunks (same document, adjacent `chunk_index`) to give the language model more context, since the chunks are short.
6. Possible improvements: a reranker, hybrid keyword + vector search, a larger embedding model, and removing the remaining page headers from the chunk text.
