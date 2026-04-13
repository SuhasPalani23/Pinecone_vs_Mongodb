"""Streamlit app: Vector DB benchmark — MongoDB Atlas vs Pinecone."""
from __future__ import annotations

import logging
import os
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
from dotenv import load_dotenv

from benchmark import (
    EVAL_QUESTIONS,
    aggregate,
    pick_winner,
    results_to_dicts,
    run_benchmark,
)
from embeddings import embed_texts
from pdf_parser import parse_and_chunk
from report_generator import generate_report
from vector_db_mongo import MongoVectorStore
from vector_db_pinecone import PineconeStore

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

st.set_page_config(page_title="Vector DB Benchmark", layout="wide")
st.title("Vector DB Benchmark — MongoDB Atlas vs Pinecone")
st.caption("Textbook: Artificial Intelligence: A Modern Approach (3rd ed.)")

PDF_PATH = "tb.pdf"
REPORT_PATH = "benchmark_results.pdf"

# ---------------- Sidebar config ----------------
with st.sidebar:
    st.header("Configuration")
    chunk_size = st.slider("Chunk size (words)", 200, 2000, 800, 50)
    overlap = st.slider("Chunk overlap (words)", 0, 400, 120, 10)
    max_chunks = st.number_input(
        "Max chunks (0 = all)", min_value=0, max_value=100000, value=400, step=50,
        help="Cap number of chunks to limit ingestion cost on first run.",
    )
    top_k = st.slider("Top-K retrieval", 1, 10, 5)
    w_acc = st.slider("Verdict weight: accuracy", 0.0, 1.0, 0.6, 0.05)
    w_lat = 1 - w_acc
    st.write(f"Latency weight: **{w_lat:.2f}**")
    st.divider()
    use_mongo = st.checkbox("Enable MongoDB Atlas", value=True)
    use_pine = st.checkbox("Enable Pinecone", value=True)
    reset_each_run = st.checkbox(
        "Reset & re-ingest before every benchmark", value=True,
        help="Wipes both DBs and re-upserts all chunks before running queries.",
    )

# ---------------- Session state ----------------
ss = st.session_state
ss.setdefault("chunks", None)
ss.setdefault("embeddings", None)
ss.setdefault("ingested", {"mongo": False, "pinecone": False})
ss.setdefault("results", None)
ss.setdefault("agg", None)
ss.setdefault("winner", None)
ss.setdefault("composite", None)


def _check_env() -> list[str]:
    missing = []
    if not os.getenv("OPENAI_API_KEY"):
        missing.append("OPENAI_API_KEY")
    if use_mongo and not os.getenv("MONGODB_URI"):
        missing.append("MONGODB_URI")
    if use_pine and not os.getenv("PINECONE_API_KEY"):
        missing.append("PINECONE_API_KEY")
    return missing


# ---------------- Step 1: Load & ingest ----------------
st.header("1. Load PDF & Build Index")
col1, col2 = st.columns([1, 2])

with col1:
    if not Path(PDF_PATH).exists():
        st.error(f"`{PDF_PATH}` not found in working directory.")
    else:
        st.success(f"`{PDF_PATH}` ready ({Path(PDF_PATH).stat().st_size/1e6:.1f} MB)")

    if st.button("Parse & Embed", type="primary", width="stretch"):
        missing = _check_env()
        if missing:
            st.error(f"Missing env vars: {', '.join(missing)}")
        else:
            with st.status("Parsing PDF...", expanded=True) as status:
                st.write("Parsing and chunking...")
                cap = max_chunks if max_chunks > 0 else None
                chunks = parse_and_chunk(PDF_PATH, chunk_size, overlap, cap)
                st.write(f"Created **{len(chunks)}** chunks")
                ss.chunks = chunks

                st.write("Generating embeddings...")
                embs, t_emb = embed_texts([c.text for c in chunks])
                st.write(f"Embedded in **{t_emb:.1f}s** (dim={len(embs[0])})")
                ss.embeddings = embs
                status.update(label="Parsing & embedding complete", state="complete")

    if ss.chunks is not None:
        if st.button("Ingest into vector DBs", width="stretch"):
            chunks = ss.chunks
            embs = ss.embeddings
            ids = [c.id for c in chunks]
            texts = [c.text for c in chunks]
            metas = [{"page_start": c.page_start, "page_end": c.page_end} for c in chunks]

            if use_mongo:
                with st.spinner("Upserting to MongoDB Atlas..."):
                    try:
                        m = MongoVectorStore()
                        m.reset()
                        t = m.upsert(ids, texts, embs, metas)
                        ss.ingested["mongo"] = True
                        st.success(f"MongoDB upsert complete in {t:.1f}s ({m.count()} docs)")

                        # Auto-create the vector search index if missing.
                        with st.spinner("Ensuring Atlas Vector Search index exists (may take 1–2 min)..."):
                            idx_status = m.ensure_vector_index(dimension=len(embs[0]))
                        if idx_status["created"]:
                            st.success(
                                f"Created Atlas Vector Search index '{idx_status['name']}' "
                                f"(queryable={idx_status['queryable']}, status={idx_status['status']})"
                            )
                        else:
                            st.info(
                                f"Vector index '{idx_status['name']}' already exists "
                                f"(queryable={idx_status['queryable']})"
                            )

                        diag = m.diagnostics()
                        with st.expander("MongoDB diagnostics"):
                            st.json(diag)
                        if diag["issues"]:
                            for msg in diag["issues"]:
                                st.warning(msg)
                    except Exception as e:
                        st.error(f"MongoDB error: {e}")
            if use_pine:
                with st.spinner("Upserting to Pinecone..."):
                    try:
                        p = PineconeStore(dimension=len(embs[0]))
                        p.reset()
                        t = p.upsert(ids, texts, embs, metas)
                        ss.ingested["pinecone"] = True
                        st.success(f"Pinecone upsert complete in {t:.1f}s ({p.count()} vectors)")
                    except Exception as e:
                        st.error(f"Pinecone error: {e}")

with col2:
    if ss.chunks:
        df_preview = pd.DataFrame(
            [{"id": c.id, "pages": f"{c.page_start}-{c.page_end}",
              "preview": c.text[:140] + "..."} for c in ss.chunks[:8]]
        )
        st.subheader("Chunk preview")
        st.dataframe(df_preview, width="stretch", hide_index=True)
    st.subheader("Evaluation questions")
    st.dataframe(pd.DataFrame(EVAL_QUESTIONS), width="stretch", hide_index=True)

# ---------------- Step 2: Run benchmark ----------------
st.header("2. Run Benchmark")
ready_dbs = []
if use_mongo and ss.ingested["mongo"]:
    ready_dbs.append("MongoDB Atlas")
if use_pine and ss.ingested["pinecone"]:
    ready_dbs.append("Pinecone")

st.write("Ready DBs: " + (", ".join(ready_dbs) if ready_dbs else "_none — ingest first_"))

if st.button("Run Benchmark", type="primary", disabled=not ready_dbs):
    stores = {}
    if "MongoDB Atlas" in ready_dbs:
        stores["MongoDB Atlas"] = MongoVectorStore()
    if "Pinecone" in ready_dbs:
        stores["Pinecone"] = PineconeStore(dimension=len(ss.embeddings[0]))

    # Optionally wipe and re-ingest from scratch for a clean run.
    if reset_each_run and ss.chunks and ss.embeddings:
        ids = [c.id for c in ss.chunks]
        texts = [c.text for c in ss.chunks]
        metas = [{"page_start": c.page_start, "page_end": c.page_end} for c in ss.chunks]
        embs = ss.embeddings
        for name, store in stores.items():
            with st.spinner(f"Resetting + re-ingesting {name}..."):
                try:
                    store.reset()
                    store.upsert(ids, texts, embs, metas)
                    st.success(f"{name}: re-ingested {len(ids)} chunks")
                except Exception as e:
                    st.error(f"{name} reset/upsert failed: {e}")
        if "MongoDB Atlas" in stores:
            diag = stores["MongoDB Atlas"].diagnostics()
            with st.expander("MongoDB diagnostics (pre-benchmark)"):
                st.json(diag)
            for msg in diag["issues"]:
                st.warning(f"MongoDB: {msg}")

    progress = st.progress(0.0)
    log_box = st.empty()
    total_steps = len(EVAL_QUESTIONS) * len(stores)
    counter = {"i": 0}

    def cb(msg: str) -> None:
        counter["i"] += 1
        progress.progress(counter["i"] / total_steps)
        log_box.write(msg)

    with st.spinner("Running benchmark..."):
        results = run_benchmark(stores, top_k=top_k, progress=cb)
    progress.progress(1.0)

    ss.results = results
    ss.agg = aggregate(results)
    ss.winner, ss.composite = pick_winner(ss.agg, w_acc, w_lat)
    st.success(f"Benchmark complete. Winner: **{ss.winner}**")

# ---------------- Step 3: Dashboard ----------------
if ss.results:
    st.header("3. Comparison Dashboard")

    rows = results_to_dicts(ss.results)
    df = pd.DataFrame(rows)
    show_cols = ["db", "question", "answer", "embed_time", "query_time",
                 "llm_time", "total_time", "accuracy", "avg_retrieval_score"]
    st.subheader("Per-question results")
    st.dataframe(df[show_cols], width="stretch", hide_index=True)

    st.subheader("Aggregate metrics")
    agg_df = pd.DataFrame(ss.agg).T.reset_index().rename(columns={"index": "db"})
    st.dataframe(agg_df, width="stretch", hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        fig = px.bar(
            agg_df, x="db",
            y=["avg_embed_time", "avg_query_time", "avg_llm_time"],
            title="Avg latency breakdown (s)", barmode="group",
        )
        st.plotly_chart(fig, width="stretch")
    with c2:
        fig2 = px.bar(
            agg_df, x="db", y=["avg_accuracy", "avg_retrieval_score"],
            title="Accuracy & retrieval", barmode="group",
        )
        st.plotly_chart(fig2, width="stretch")

    fig3 = px.bar(
        df, x="question", y="total_time", color="db", barmode="group",
        title="Total response time per query",
    )
    fig3.update_xaxes(tickangle=20)
    st.plotly_chart(fig3, width="stretch")

    st.header("4. Final Verdict")
    cscores = ", ".join(f"**{k}** = {v:.3f}" for k, v in ss.composite.items())
    st.markdown(
        f"### Best Vector Database: **{ss.winner}**\n\n"
        f"Composite score (accuracy w={w_acc:.2f}, latency w={w_lat:.2f}): {cscores}"
    )

    st.header("5. Export Report")
    if st.button("Generate PDF report"):
        cfg = {
            "PDF": PDF_PATH,
            "chunks": len(ss.chunks),
            "chunk_size": chunk_size,
            "overlap": overlap,
            "top_k": top_k,
            "embed_model": os.getenv("OPENAI_EMBED_MODEL", "text-embedding-3-large"),
            "llm_model": os.getenv("OPENAI_LLM_MODEL", "gpt-4o-mini"),
            "weights": f"acc={w_acc:.2f}, lat={w_lat:.2f}",
        }
        generate_report(REPORT_PATH, rows, ss.agg, ss.winner, ss.composite, cfg)
        st.success(f"Saved {REPORT_PATH}")
        with open(REPORT_PATH, "rb") as f:
            st.download_button("Download benchmark_results.pdf", f,
                               file_name="benchmark_results.pdf", mime="application/pdf")
