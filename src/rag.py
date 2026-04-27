from __future__ import annotations

from openai import OpenAI

from src.config import settings

FALLBACK_ANSWER = "I could not find this information in the provided documents."


def generate_answer(question: str, contexts: list[dict]) -> dict:
    if not contexts:
        return {
            "answer": FALLBACK_ANSWER,
            "sources": contexts,
        }

    if not settings.openai_api_key:
        raise ValueError(
            "OPENAI_API_KEY is missing. Set it in your environment before generating answers."
        )

    if not settings.model_name:
        raise ValueError(
            "MODEL_NAME is missing. Set it in your environment before generating answers."
        )

    context_blocks = []
    for index, context in enumerate(contexts, start=1):
        source = context.get("source", "unknown")
        page = context.get("page", "unknown")
        text = context.get("text", "")
        context_blocks.append(f"[{index}] Source: {source} | Page: {page}\n{text}")

    prompt = "\n\n".join(
        [
            "Answer the question using only the provided context.",
            "Context:",
            "\n\n".join(context_blocks),
            f"Question: {question}",
        ]
    )

    client = OpenAI(api_key=settings.openai_api_key)

    try:
        response = client.chat.completions.create(
            model=settings.model_name,
            messages=[
                {
                    "role": "system",
                    "content": "You answer questions only from the provided document context.",
                },
                {
                    "role": "user",
                    "content": prompt,
                },
            ],
        )
    except Exception as exc:
        raise RuntimeError(f"Failed to generate answer from OpenAI: {exc}") from exc

    answer = response.choices[0].message.content or FALLBACK_ANSWER

    return {
        "answer": answer,
        "sources": contexts,
    }
