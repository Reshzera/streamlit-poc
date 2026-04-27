from __future__ import annotations

import faiss
import numpy as np

from src.embeddings import embed_query, embed_texts


class VectorStore:
    def __init__(self, index: faiss.Index | None, chunks: list[dict]) -> None:
        self.index = index
        self.chunks = chunks

    @classmethod
    def from_chunks(cls, chunks: list[dict]) -> "VectorStore":
        if not chunks:
            return cls(index=None, chunks=[])

        texts = [chunk["text"] for chunk in chunks]
        vectors = embed_texts(texts)

        if vectors.size == 0:
            return cls(index=None, chunks=[])

        embeddings = np.asarray(vectors, dtype=np.float32)
        index = faiss.IndexFlatIP(embeddings.shape[1])
        index.add(embeddings)

        return cls(index=index, chunks=chunks)

    def search(self, query: str, top_k: int) -> list[dict]:
        if self.index is None or not self.chunks or top_k <= 0:
            return []

        query_vector = embed_query(query)
        query_vector = np.asarray([query_vector], dtype=np.float32)

        limit = min(top_k, len(self.chunks))
        scores, indices = self.index.search(query_vector, limit)

        results: list[dict] = []
        for score, index_position in zip(scores[0], indices[0], strict=False):
            if index_position < 0:
                continue

            chunk = self.chunks[index_position]
            results.append(
                {
                    "text": chunk["text"],
                    "source": chunk["source"],
                    "page": chunk["page"],
                    "chunk_id": chunk["chunk_id"],
                    "score": float(score),
                }
            )

        return results
