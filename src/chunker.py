from __future__ import annotations

import hashlib


def split_documents(documents, chunk_size, chunk_overlap) -> list[dict]:
    if chunk_size <= chunk_overlap:
        raise ValueError("chunk_size must be greater than chunk_overlap.")

    chunks: list[dict] = []
    step = chunk_size - chunk_overlap

    for document in documents:
        text = document.get("text", "")
        source = document.get("source")
        page = document.get("page")

        if not text or not text.strip():
            continue

        normalized_text = text.strip()

        for start in range(0, len(normalized_text), step):
            chunk_text = normalized_text[start : start + chunk_size].strip()
            if not chunk_text:
                continue

            chunk_hash = hashlib.sha256(
                f"{source}:{page}:{start}:{chunk_text}".encode("utf-8")
            ).hexdigest()

            chunks.append(
                {
                    "text": chunk_text,
                    "source": source,
                    "page": page,
                    "chunk_id": chunk_hash,
                }
            )

    return chunks
