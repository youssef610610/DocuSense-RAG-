import json
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

class RAGRetriever:
    def __init__(
        self,
        index_path,
        metadata_path,
        model_name="BAAI/bge-small-en-v1.5"
    ):
        self.index = faiss.read_index(index_path)

        with open(metadata_path, "r", encoding="utf-8") as f:
            self.metadata = [
                json.loads(line)
                for line in f
            ]

        self.model = SentenceTransformer(model_name)
        self.query_prefix = (
            "Represent this sentence for searching relevant passages: "
        )

        assert self.index.ntotal == len(self.metadata), (
            "Index and metadata size mismatch!"
        )

    def retrieve(
        self,
        question,
        top_k=5,
        exclude_references=True
    ):
        if not question or not question.strip():
            raise ValueError("Question cannot be empty.")

        query = self.query_prefix + question

        query_vector = self.model.encode(
            [query],
            normalize_embeddings=True,
            convert_to_numpy=True
        )

        query_vector = np.asarray(
            query_vector,
            dtype=np.float32
        )

        scores, indices = self.index.search(
            query_vector,
            self.index.ntotal
        )

        results = []

        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue

            metadata = self.metadata[int(idx)]

            if exclude_references and metadata.get("is_reference", False):
                continue

            results.append({
                "rank": len(results) + 1,
                "chunk_id": metadata["chunk_id"],
                "score": float(score),
                "document_id": metadata["document_id"],
                "document_name": metadata["document_name"],
                "start_page": metadata["start_page"],
                "end_page": metadata["end_page"],
                "text": metadata["text"]
            })

            if len(results) >= top_k:
                break

        return results
