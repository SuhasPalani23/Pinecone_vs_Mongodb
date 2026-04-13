# Vector DB Benchmark — MongoDB Atlas vs Pinecone

A Streamlit app that benchmarks **MongoDB Atlas Vector Search** against **Pinecone** as
retrieval backends for a RAG pipeline over *Artificial Intelligence: A Modern Approach (3rd ed.)*.

## Features

- PDF parsing & configurable chunking (`pdf_parser.py`)
- OpenAI embeddings + LLM (`embeddings.py`)
- MongoDB Atlas Vector Search adapter (`vector_db_mongo.py`)
- Pinecone serverless adapter (`vector_db_pinecone.py`)
- Benchmark with 5 fixed eval questions and LLM-as-judge grading (`benchmark.py`)
- PDF report export (`report_generator.py`)
- Interactive Streamlit UI with charts and final verdict (`app.py`)

## Layout

```
tb.pdf
app.py
pdf_parser.py
embeddings.py
vector_db_mongo.py
vector_db_pinecone.py
benchmark.py
report_generator.py
requirements.txt
.env.example
```

## Setup

1. **Install dependencies** (Python 3.10+ recommended):

   ```bash
   python -m venv .venv && source .venv/bin/activate
   pip install -r requirements.txt
   ```
2. **Create `.env`** in the project root by copying the template:

   ```bash
   cp .env.example .env
   ```

   Then fill in the values:

   | Variable                 | Description                                                                        |
   | ------------------------ | ---------------------------------------------------------------------------------- |
   | `OPENAI_API_KEY`       | Your OpenAI API key                                                                |
   | `OPENAI_EMBED_MODEL`   | e.g.`text-embedding-3-large` (3072-dim) or `text-embedding-3-small` (1536-dim) |
   | `OPENAI_LLM_MODEL`     | e.g.`gpt-4o-mini`                                                                |
   | `MONGODB_URI`          | Atlas connection string                                                            |
   | `MONGODB_DB`           | Database name (default `vector_bench`)                                           |
   | `MONGODB_COLLECTION`   | Collection name (default `aima_chunks`)                                          |
   | `MONGODB_VECTOR_INDEX` | Name of the Atlas Vector Search index                                              |
   | `PINECONE_API_KEY`     | Your Pinecone API key                                                              |
   | `PINECONE_INDEX`       | Index name (auto-created)                                                          |
   | `PINECONE_CLOUD`       | `aws` / `gcp` / `azure`                                                      |
   | `PINECONE_REGION`      | e.g.`us-east-1`                                                                  |
3. **Create the MongoDB Atlas Vector Search index** in the Atlas UI on the
   `aima_chunks` collection. Use this JSON definition (match dimensions to
   your embedding model — 3072 for `text-embedding-3-large`):

   ```json
   {
     "fields": [
       {
         "type": "vector",
         "path": "embedding",
         "numDimensions": 3072,
         "similarity": "cosine"
       }
     ]
   }
   ```

   Name the index exactly the value you set in `MONGODB_VECTOR_INDEX`.
4. **Place `tb.pdf`** (Russell & Norvig, AIMA 3rd ed.) in the project root.

## Run

```bash
python -m streamlit run app.py

```

Workflow inside the app:

1. **Configure** chunk size, top-k, and verdict weights in the sidebar.
2. Click **Parse & Embed** to chunk the PDF and generate embeddings.
3. Click **Ingest into vector DBs** to upsert into MongoDB and Pinecone.
4. Click **Run Benchmark** — runs the 5 evaluation questions through both DBs.
5. Inspect the comparison dashboard, then **Generate PDF report** to save
   `benchmark_results.pdf`.

## Notes

- The `Max chunks` slider caps ingestion to control cost on the first run.
  Set to `0` to ingest the full book.
- Accuracy scoring uses an LLM-as-judge prompt that returns a 0–1 score.
- The composite verdict score = `w_accuracy * accuracy + w_latency * (1 - normalized_latency)`.
