"""Pinecone vector store adapter (serverless)."""
from __future__ import annotations

import logging
import os
import time
from typing import List

from pinecone import Pinecone, ServerlessSpec

logger = logging.getLogger(__name__)


class PineconeStore:
    def __init__(self, dimension: int) -> None:
        api_key = os.getenv("PINECONE_API_KEY")
        if not api_key:
            raise RuntimeError("PINECONE_API_KEY not set")
        self.pc = Pinecone(api_key=api_key)
        self.index_name = os.getenv("PINECONE_INDEX", "aima-bench")
        self.dimension = dimension
        self._ensure_index()
        self.index = self.pc.Index(self.index_name)

    def _ensure_index(self) -> None:
        existing = {i["name"] for i in self.pc.list_indexes()}
        if self.index_name not in existing:
            logger.info("Creating Pinecone index %s", self.index_name)
            self.pc.create_index(
                name=self.index_name,
                dimension=self.dimension,
                metric="cosine",
                spec=ServerlessSpec(
                    cloud=os.getenv("PINECONE_CLOUD", "aws"),
                    region=os.getenv("PINECONE_REGION", "us-east-1"),
                ),
            )
            # wait for ready
            for _ in range(60):
                desc = self.pc.describe_index(self.index_name)
                if desc.status.get("ready"):
                    break
                time.sleep(2)

    def reset(self) -> None:
        try:
            self.index.delete(delete_all=True)
        except Exception as e:
            logger.warning("Pinecone reset: %s", e)

    def upsert(self, ids: List[str], texts: List[str], embeddings: List[List[float]],
               metadatas: List[dict]) -> float:
        vectors = []
        for _id, txt, emb, meta in zip(ids, texts, embeddings, metadatas):
            md = {"text": txt[:30000], **meta}
            vectors.append({"id": _id, "values": emb, "metadata": md})
        t0 = time.perf_counter()
        B = 100
        for i in range(0, len(vectors), B):
            self.index.upsert(vectors=vectors[i : i + B])
        return time.perf_counter() - t0

    def query(self, vector: List[float], top_k: int = 5) -> tuple[list[dict], float]:
        # include_values=True returns the stored vector so the caller can
        # compute the same cosine similarity used for MongoDB — keeping the
        # two retrieval scores directly comparable.
        t0 = time.perf_counter()
        res = self.index.query(
            vector=vector, top_k=top_k, include_metadata=True, include_values=True
        )
        elapsed = time.perf_counter() - t0
        out = []
        for m in res.matches:
            md = m.metadata or {}
            out.append(
                {
                    "_id": m.id,
                    "text": md.get("text", ""),
                    "page_start": md.get("page_start"),
                    "page_end": md.get("page_end"),
                    "embedding": list(m.values) if m.values else None,
                    "raw_score": m.score,
                }
            )
        return out, elapsed

    def count(self) -> int:
        try:
            stats = self.index.describe_index_stats()
            return int(stats.total_vector_count)
        except Exception:
            return 0
