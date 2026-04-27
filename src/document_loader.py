from __future__ import annotations

from pathlib import Path
from typing import Any

from pypdf import PdfReader


def _load_pdf(file: Any, source: str) -> list[dict]:
    file.seek(0)
    reader = PdfReader(file)
    documents: list[dict] = []

    for index, page in enumerate(reader.pages, start=1):
        text = page.extract_text()
        if not text or not text.strip():
            continue

        documents.append(
            {
                "text": text.strip(),
                "source": source,
                "page": index,
            }
        )

    return documents


def _load_txt(file: Any, source: str) -> list[dict]:
    file.seek(0)
    raw_content = file.read()
    if isinstance(raw_content, str):
        text = raw_content
    else:
        text = raw_content.decode("utf-8", errors="replace")

    if not text or not text.strip():
        return []

    return [
        {
            "text": text.strip(),
            "source": source,
            "page": 1,
        }
    ]


def load_documents(files) -> list[dict]:
    if not files:
        return []

    documents: list[dict] = []

    for file in files:
        source = Path(getattr(file, "name", "uploaded_file")).name
        suffix = Path(source).suffix.lower()

        if suffix == ".pdf":
            documents.extend(_load_pdf(file, source))
            continue

        if suffix == ".txt":
            documents.extend(_load_txt(file, source))
            continue

        raise ValueError(f"Unsupported file type for '{source}'. Only .pdf and .txt are supported.")

    return documents
