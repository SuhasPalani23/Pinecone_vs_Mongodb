"""OpenAI embeddings + LLM wrappers with batching and retries."""
from __future__ import annotations

import logging
import os
import time
from typing import List

from openai import OpenAI
from tenacity import retry, stop_after_attempt, wait_exponential

logger = logging.getLogger(__name__)

_client: OpenAI | None = None


def client() -> OpenAI:
    global _client
    if _client is None:
        _client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    return _client


def embed_model() -> str:
    return os.getenv("OPENAI_EMBED_MODEL", "text-embedding-3-large")


def llm_model() -> str:
    return os.getenv("OPENAI_LLM_MODEL", "gpt-4o-mini")


@retry(stop=stop_after_attempt(4), wait=wait_exponential(min=1, max=10))
def _embed_batch(texts: List[str]) -> List[List[float]]:
    resp = client().embeddings.create(model=embed_model(), input=texts)
    return [d.embedding for d in resp.data]


def embed_texts(texts: List[str], batch_size: int = 64) -> tuple[List[List[float]], float]:
    """Return (embeddings, total_seconds)."""
    out: List[List[float]] = []
    t0 = time.perf_counter()
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        out.extend(_embed_batch(batch))
    return out, time.perf_counter() - t0


def embed_query(text: str) -> tuple[List[float], float]:
    t0 = time.perf_counter()
    vec = _embed_batch([text])[0]
    return vec, time.perf_counter() - t0


@retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=8))
def chat(messages: list[dict], temperature: float = 0.0) -> str:
    resp = client().chat.completions.create(
        model=llm_model(), messages=messages, temperature=temperature
    )
    return resp.choices[0].message.content or ""


def answer_with_context(question: str, contexts: List[str]) -> str:
    ctx_block = "\n\n---\n\n".join(f"[Chunk {i+1}]\n{c}" for i, c in enumerate(contexts))
    msgs = [
        {
            "role": "system",
            "content": (
                "You are an expert tutor for the textbook 'Artificial Intelligence: "
                "A Modern Approach' (Russell & Norvig). Answer ONLY using the provided "
                "context. Be concise (3-6 sentences). If the context is insufficient, say so."
            ),
        },
        {
            "role": "user",
            "content": f"Context:\n{ctx_block}\n\nQuestion: {question}\nAnswer:",
        },
    ]
    return chat(msgs)


def grade_answer(question: str, expected: str, generated: str) -> float:
    """LLM-as-judge: returns score in [0,1]."""
    prompt = (
        "You are grading an answer against a reference answer. "
        "Output ONLY a number between 0 and 1 (two decimals) representing semantic correctness "
        "and completeness.\n\n"
        f"Question: {question}\nReference: {expected}\nCandidate: {generated}\n\nScore:"
    )
    try:
        raw = chat([{"role": "user", "content": prompt}], temperature=0.0).strip()
        # extract first float
        import re

        m = re.search(r"[0-1](?:\.\d+)?", raw)
        return float(m.group(0)) if m else 0.0
    except Exception as e:
        logger.warning("Grading failed: %s", e)
        return 0.0


def cosine(a: List[float], b: List[float]) -> float:
    import math

    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0
