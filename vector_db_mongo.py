"""MongoDB Atlas Vector Search adapter."""
from __future__ import annotations

import logging
import os
import time
from typing import List

from pymongo import MongoClient, UpdateOne
from pymongo.operations import SearchIndexModel

logger = logging.getLogger(__name__)


class MongoVectorStore:
    def __init__(self) -> None:
        uri = os.getenv("MONGODB_URI")
        if not uri:
            raise RuntimeError("MONGODB_URI not set")
        self.client = MongoClient(uri)
        self.db = self.client[os.getenv("MONGODB_DB", "vector_bench")]
        self.coll = self.db[os.getenv("MONGODB_COLLECTION", "aima_chunks")]
        self.index_name = os.getenv("MONGODB_VECTOR_INDEX", "vector_index")
        logger.info(
            "MongoVectorStore: db=%s coll=%s index=%s",
            self.db.name, self.coll.name, self.index_name,
        )

    def diagnostics(self) -> dict:
        """Inspect collection + search index state. Logs and returns a summary."""
        info: dict = {
            "db": self.db.name,
            "collection": self.coll.name,
            "configured_index_name": self.index_name,
            "doc_count": 0,
            "search_indexes": [],
            "issues": [],
        }
        try:
            info["doc_count"] = self.coll.estimated_document_count()
        except Exception as e:
            info["issues"].append(f"count failed: {e}")

        try:
            for idx in self.coll.list_search_indexes():
                info["search_indexes"].append(
                    {
                        "name": idx.get("name"),
                        "type": idx.get("type"),
                        "status": idx.get("status"),
                        "queryable": idx.get("queryable"),
                        "latestDefinition": idx.get("latestDefinition"),
                    }
                )
        except Exception as e:
            info["issues"].append(f"list_search_indexes failed: {e}")

        names = {i["name"] for i in info["search_indexes"]}
        if self.index_name not in names:
            info["issues"].append(
                f"Index '{self.index_name}' not found. Existing: {sorted(names)}"
            )
        for idx in info["search_indexes"]:
            if idx["name"] == self.index_name and not idx.get("queryable"):
                info["issues"].append(
                    f"Index '{self.index_name}' exists but status={idx['status']} "
                    "(not yet queryable — wait for build to finish)"
                )

        if info["doc_count"] == 0:
            info["issues"].append("Collection is empty — ingest first.")

        logger.info("Mongo diagnostics: %s", info)
        return info

    def reset(self) -> None:
        self.coll.delete_many({})

    def ensure_vector_index(self, dimension: int, similarity: str = "cosine") -> dict:
        """Create the Atlas Vector Search index if it doesn't already exist.
        Requires an Atlas cluster (M0+). Returns a status dict.
        """
        existing = {i["name"]: i for i in self.coll.list_search_indexes()}
        if self.index_name in existing:
            idx = existing[self.index_name]
            return {
                "created": False,
                "name": self.index_name,
                "queryable": idx.get("queryable"),
                "status": idx.get("status"),
            }

        definition = {
            "fields": [
                {
                    "type": "vector",
                    "path": "embedding",
                    "numDimensions": dimension,
                    "similarity": similarity,
                }
            ]
        }
        model = SearchIndexModel(
            definition=definition, name=self.index_name, type="vectorSearch"
        )
        logger.info(
            "Creating Atlas Vector Search index '%s' (dim=%d, sim=%s)",
            self.index_name, dimension, similarity,
        )
        self.coll.create_search_index(model=model)
        # Poll until queryable (can take a minute or two on free tiers)
        for _ in range(120):
            for idx in self.coll.list_search_indexes():
                if idx["name"] == self.index_name and idx.get("queryable"):
                    return {
                        "created": True,
                        "name": self.index_name,
                        "queryable": True,
                        "status": idx.get("status"),
                    }
            time.sleep(2)
        return {"created": True, "name": self.index_name, "queryable": False,
                "status": "still building — check Atlas UI"}

    def upsert(self, ids: List[str], texts: List[str], embeddings: List[List[float]],
               metadatas: List[dict]) -> float:
        ops = []
        for _id, txt, emb, meta in zip(ids, texts, embeddings, metadatas):
            doc = {"_id": _id, "text": txt, "embedding": emb, **meta}
            ops.append(UpdateOne({"_id": _id}, {"$set": doc}, upsert=True))
        t0 = time.perf_counter()
        if ops:
            # write in batches to avoid 16MB limit
            B = 200
            for i in range(0, len(ops), B):
                self.coll.bulk_write(ops[i : i + B], ordered=False)
        return time.perf_counter() - t0

    def query(self, vector: List[float], top_k: int = 5,
              num_candidates: int = 100) -> tuple[list[dict], float]:
        # NOTE: also return the embedding so the caller can compute true cosine
        # client-side. Atlas's `vectorSearchScore` is a normalized variant
        # ((1+cos)/2 for cosine indexes) and has been observed to drop through
        # `$project` in some setups, so we don't rely on it for the metric.
        pipeline = [
            {
                "$vectorSearch": {
                    "index": self.index_name,
                    "path": "embedding",
                    "queryVector": vector,
                    "numCandidates": max(num_candidates, top_k * 10),
                    "limit": top_k,
                }
            },
            {
                "$project": {
                    "_id": 1,
                    "text": 1,
                    "page_start": 1,
                    "page_end": 1,
                    "embedding": 1,
                    "raw_score": {"$meta": "vectorSearchScore"},
                }
            },
        ]
        t0 = time.perf_counter()
        results = list(self.coll.aggregate(pipeline))
        elapsed = time.perf_counter() - t0

        # Some Atlas configurations strip the indexed embedding field from
        # $vectorSearch projections. If that happens, fetch the embeddings in a
        # separate find() so the caller can compute cosine client-side.
        missing = [r["_id"] for r in results if not r.get("embedding")]
        if missing:
            extra = {
                d["_id"]: d.get("embedding")
                for d in self.coll.find(
                    {"_id": {"$in": missing}}, {"embedding": 1}
                )
            }
            for r in results:
                if not r.get("embedding"):
                    r["embedding"] = extra.get(r["_id"])
        logger.info(
            "Mongo query returned %d matches (%d needed embedding backfill)",
            len(results),
            len(missing),
        )
        if not results:
            # Helpful diagnostic when the search returns nothing.
            try:
                cnt = self.coll.estimated_document_count()
            except Exception:
                cnt = -1
            logger.warning(
                "Mongo $vectorSearch returned 0 results. "
                "doc_count=%d, configured_index='%s', queryVector_dim=%d. "
                "Run diagnostics() to inspect the index. Most common causes: "
                "(1) index name mismatch with MONGODB_VECTOR_INDEX, "
                "(2) numDimensions in index != embedding dim (e.g. 1536 vs 3072), "
                "(3) wrong path (must be 'embedding'), "
                "(4) index still building.",
                cnt, self.index_name, len(vector),
            )
        return results, elapsed

    def count(self) -> int:
        return self.coll.estimated_document_count()
