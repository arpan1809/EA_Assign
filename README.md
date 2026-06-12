# RAG-Based Technical Documentation Assistant

A self-corrective Retrieval-Augmented Generation (RAG) system built with **LangGraph**, **FastAPI**, and **Google Gemini**. The assistant ingests technical documentation, retrieves relevant chunks, grades their relevance, and generates grounded answers with source citations.

**Corpus:** [FastAPI official documentation](https://fastapi.tiangolo.com/) (3 pages, seeded via `scripts/seed_data.py`).

## Features

- **Query analysis** — rewrites user questions for better vector retrieval
- **Self-corrective LangGraph workflow** — grades retrieved chunks; rewrites and re-retrieves when context is insufficient (max 2 retries)
- **Document ingestion** — URLs or file uploads (`.md`, `.txt`)
- **FastAPI backend** — query, ingest, list documents, feedback
- **Simple web UI** — interactive Q&A at `http://127.0.0.1:8000`

## Architecture

```mermaid
graph TD
    A[Start] --> B[Analyze Query]
    B --> C[Retrieve]
    C --> D[Grade Documents]
    D -- "Relevant docs found" --> E[Generate]
    D -- "No relevant docs" --> F[Transform Query]
    F -- "Retry" --> C
    E --> G[End]
    F -- "Retry limit reached" --> G
```

### LangGraph nodes

| Node | Purpose |
|------|---------|
| `analyze_query` | Rewrites the raw question into a retrieval-optimized query |
| `retrieve` | Top-k similarity search in ChromaDB (k=5) |
| `grade_documents` | LLM grades retrieved chunks for relevance |
| `transform_query` | Rewrites the question when all chunks are irrelevant |
| `generate` | Produces a grounded answer with source citations |

### State schema

```python
class GraphState(TypedDict):
    question: str           # original (may be rewritten on retry)
    generation: str         # final LLM answer
    documents: List[Document]
    retry_count: int        # tracks transform_query retries (limit: 2)
    query_analysis: str     # optimized retrieval query
```

## Setup

### Prerequisites

- Python 3.10+
- [Google Gemini API key](https://aistudio.google.com/apikey)

### Install

```bash
git clone <your-repo-url>
cd EA_Assign
py -3.10 -m venv .venv
.\.venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

### Environment

Create `.env` in the project root:

```env
GOOGLE_API_KEY=your_gemini_api_key
```

### Seed the corpus

```bash
py -3.10 scripts/seed_data.py
```

This fetches 3 FastAPI documentation pages and indexes them into `chroma_db/`.

### Run

```bash
py -3.10 -m uvicorn app.main:app --reload
```

Open **http://127.0.0.1:8000** in your browser.

## API Examples

### Query

```bash
curl -X POST http://127.0.0.1:8000/query \
  -H "Content-Type: application/json" \
  -d "{\"question\": \"How do I install FastAPI?\"}"
```

**Response:**

```json
{
  "answer": "Create a virtual environment and run pip install fastapi... Source: https://fastapi.tiangolo.com/",
  "sources": ["https://fastapi.tiangolo.com/", "https://fastapi.tiangolo.com/tutorial/"]
}
```

### Ingest URLs

```bash
curl -X POST http://127.0.0.1:8000/ingest \
  -H "Content-Type: application/json" \
  -d "{\"urls\": [\"https://fastapi.tiangolo.com/features/\"]}"
```

**Response:**

```json
{
  "message": "Successfully ingested 3 chunks."
}
```

### Ingest file upload

```bash
curl -X POST http://127.0.0.1:8000/ingest \
  -F "files=@./my-notes.md"
```

### List indexed documents

```bash
curl http://127.0.0.1:8000/documents
```

**Response:**

```json
{
  "documents": [
    "https://fastapi.tiangolo.com/",
    "https://fastapi.tiangolo.com/features/",
    "https://fastapi.tiangolo.com/tutorial/"
  ]
}
```

### Submit feedback

```bash
curl -X POST http://127.0.0.1:8000/feedback \
  -H "Content-Type: application/json" \
  -d "{\"question\": \"How do I install FastAPI?\", \"answer\": \"...\", \"feedback\": \"up\", \"comment\": null}"
```

**Response:**

```json
{
  "status": "success",
  "message": "Feedback received"
}
```

## Design Decisions & Tradeoffs

### Chunking strategy

- **Splitter:** `RecursiveCharacterTextSplitter` with tiktoken encoding
- **Chunk size:** 1000 tokens, **overlap:** 100 tokens
- **Why:** Technical docs mix prose and code; recursive splitting preserves paragraph/code boundaries better than fixed windows. Overlap reduces the chance that a concept is split across two chunks and missed at retrieval time.

### Embedding strategy

- **Model:** `gemini-embedding-001` (Google Gemini API)
- **Vector store:** ChromaDB (local, persisted to `./chroma_db`)
- **Why:** Gemini embeddings are free-tier friendly and pair naturally with Gemini LLMs. ChromaDB requires no external service and is ideal for a local prototype.

### LLM choice

- **Model:** `gemini-2.5-flash-lite`
- **Why:** Fast, cost-effective, and has a separate free-tier quota from `gemini-2.5-flash`. Used for query analysis, grading, and generation.

### Document grading (batched vs per-chunk)

The assignment suggests grading **each chunk individually**. This implementation uses a **single batched LLM call** that returns relevant document indices.

| Approach | Pros | Cons |
|----------|------|------|
| Per-chunk (spec) | Fine-grained control; matches CRAG pattern exactly | 5+ API calls per query; hits rate limits quickly |
| **Batched (chosen)** | One call; faster; fewer quota issues | Slightly less granular; truncates chunks to 600 chars for the prompt |

On grading failure (e.g. rate limit), the pipeline **falls back to using all retrieved documents** rather than blocking the user.

### Retrieval fallback

If embedding fails on the rewritten query, retrieval automatically retries with the **original question**.

### Query analysis fallback

If the LLM call in `analyze_query` fails, the pipeline uses the **original question** unchanged.

## Assumptions

1. **Single-user, local deployment** — no authentication or multi-tenancy
2. **English technical documentation** — prompts and corpus are English
3. **Internet required** for initial URL ingestion and all Gemini API calls
4. **Python 3.10** — dependencies are tested on 3.10; use one Python version consistently (see `requirements.txt`)
5. **Feedback is logged to stdout** — not persisted to a database
6. **Retry limit of 2** — after two failed retrieval cycles, the API returns a generic fallback answer
7. **Corpus size is small** — ChromaDB in-process storage is sufficient; no sharding or cloud vector DB

## Future Improvements

- **Hallucination check** — verify generated answers against retrieved context before returning
- **Web search fallback** — Tavily/Serper when local corpus has no relevant results
- **Conversation memory** — LangGraph checkpointer for multi-turn follow-ups
- **Per-chunk grading** — optional mode for higher grading fidelity when API quota allows
- **Query type classification** — route conceptual vs how-to vs API-reference queries differently

---

*Developed for the Express Analytics AI/ML Engineer Intern Take-Home Assignment.*
