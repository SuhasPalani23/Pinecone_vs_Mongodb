"""Benchmark orchestration for MongoDB Atlas vs Pinecone."""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field, asdict
from typing import Any, Callable, List

from embeddings import answer_with_context, cosine, embed_query, grade_answer

logger = logging.getLogger(__name__)


# Fixed evaluation set. Reference answers are short and factual.
EVAL_QUESTIONS: list[dict] = [
    {
        "question": "What is a rational agent in AI?",
        "expected": (
            "A rational agent is one that, for each possible percept sequence, "
            "selects an action expected to maximize its performance measure, given "
            "the evidence provided by the percept sequence and any built-in knowledge."
        ),
    },
    {
        "question": "Explain the difference between uninformed and informed search strategies.",
        "expected": (
            "Uninformed (blind) search uses only the problem definition with no extra "
            "knowledge about state distance to the goal (e.g., BFS, DFS, UCS). Informed "
            "(heuristic) search uses problem-specific knowledge via a heuristic function "
            "h(n) to guide search more efficiently (e.g., greedy best-first, A*)."
        ),
    },
    {
        "question": "What is the A* search algorithm and what makes it optimal?",
        "expected": (
            "A* is a best-first search that minimizes f(n)=g(n)+h(n), where g(n) is "
            "the cost from the start to n and h(n) is a heuristic estimate to the goal. "
            "A* is optimal when h is admissible (never overestimates) for tree search "
            "and consistent (monotonic) for graph search."
        ),
    },
    {
        "question": "Describe the minimax algorithm used in adversarial games.",
        "expected": (
            "Minimax computes optimal play in two-player, zero-sum games by recursively "
            "assuming MAX picks the action maximizing the value and MIN picks the action "
            "minimizing it, propagating utilities from terminal states up the game tree. "
            "Alpha-beta pruning improves efficiency without changing the result."
        ),
    },
    {
        "question": "What is the difference between supervised, unsupervised, and reinforcement learning?",
        "expected": (
            "Supervised learning learns a function from labeled input-output pairs. "
            "Unsupervised learning finds structure (e.g., clusters) in unlabeled data. "
            "Reinforcement learning learns a policy from rewards and punishments received "
            "through interaction with an environment."
        ),
    },
]


@dataclass
class QueryResult:
    db: str
    question: str
    expected: str
    answer: str
    embed_time: float
    query_time: float
    llm_time: float
    total_time: float
    accuracy: float
    avg_retrieval_score: float
    top_k_scores: list[float] = field(default_factory=list)
    contexts: list[str] = field(default_factory=list)


def run_query(db_name: str, store, question: str, expected: str, top_k: int) -> QueryResult:
    qvec, t_emb = embed_query(question)
    matches, t_query = store.query(qvec, top_k=top_k)
    contexts = [m.get("text", "") for m in matches]

    # Compute true cosine similarity client-side from the actual vectors so the
    # score is identical-formula across both DBs (Atlas normalizes its
    # vectorSearchScore; Pinecone returns raw cosine — not directly comparable).
    scores: list[float] = []
    for m in matches:
        emb = m.get("embedding")
        if emb:
            scores.append(cosine(qvec, emb))
        elif m.get("raw_score") is not None:
            # Fallback: use whatever the DB returned.
            scores.append(float(m["raw_score"]))
        else:
            scores.append(0.0)
    t0 = time.perf_counter()
    answer = answer_with_context(question, contexts)
    t_llm = time.perf_counter() - t0
    accuracy = grade_answer(question, expected, answer)
    return QueryResult(
        db=db_name,
        question=question,
        expected=expected,
        answer=answer,
        embed_time=t_emb,
        query_time=t_query,
        llm_time=t_llm,
        total_time=t_emb + t_query + t_llm,
        accuracy=accuracy,
        avg_retrieval_score=(sum(scores) / len(scores)) if scores else 0.0,
        top_k_scores=scores,
        contexts=contexts,
    )


def run_benchmark(
    stores: dict[str, Any],
    top_k: int = 5,
    progress: Callable[[str], None] | None = None,
) -> List[QueryResult]:
    results: list[QueryResult] = []
    for q in EVAL_QUESTIONS:
        for name, store in stores.items():
            if progress:
                progress(f"[{name}] {q['question'][:60]}")
            try:
                r = run_query(name, store, q["question"], q["expected"], top_k)
            except Exception as e:
                logger.exception("Query failed for %s", name)
                r = QueryResult(
                    db=name, question=q["question"], expected=q["expected"],
                    answer=f"ERROR: {e}", embed_time=0, query_time=0, llm_time=0,
                    total_time=0, accuracy=0.0, avg_retrieval_score=0.0,
                )
            results.append(r)
    return results


def aggregate(results: List[QueryResult]) -> dict[str, dict[str, float]]:
    agg: dict[str, dict[str, float]] = {}
    by_db: dict[str, list[QueryResult]] = {}
    for r in results:
        by_db.setdefault(r.db, []).append(r)
    for db, rows in by_db.items():
        n = len(rows) or 1
        agg[db] = {
            "avg_embed_time": sum(r.embed_time for r in rows) / n,
            "avg_query_time": sum(r.query_time for r in rows) / n,
            "avg_llm_time": sum(r.llm_time for r in rows) / n,
            "avg_total_time": sum(r.total_time for r in rows) / n,
            "throughput_qps": n / max(sum(r.total_time for r in rows), 1e-6),
            "avg_accuracy": sum(r.accuracy for r in rows) / n,
            "avg_retrieval_score": sum(r.avg_retrieval_score for r in rows) / n,
            "queries": float(n),
        }
    return agg


def pick_winner(agg: dict[str, dict[str, float]],
                w_accuracy: float = 0.6, w_latency: float = 0.4) -> tuple[str, dict[str, float]]:
    """Composite score: weighted accuracy minus normalized latency."""
    if not agg:
        return "n/a", {}
    max_lat = max(v["avg_total_time"] for v in agg.values()) or 1.0
    scores = {}
    for db, v in agg.items():
        norm_lat = v["avg_total_time"] / max_lat   # 0..1, lower better
        composite = w_accuracy * v["avg_accuracy"] + w_latency * (1 - norm_lat)
        scores[db] = composite
    winner = max(scores, key=scores.get)
    return winner, scores


def results_to_dicts(results: List[QueryResult]) -> list[dict]:
    return [asdict(r) for r in results]
