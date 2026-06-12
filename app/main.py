import json
import os
from typing import List, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from app.graph.workflow import create_graph
from app.services.ingestion import (
    ingest_from_urls,
    ingest_from_bytes,
    list_indexed_documents,
)
from dotenv import load_dotenv

load_dotenv()

app = FastAPI(title="RAG Tech Doc Assistant", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

rag_graph = create_graph()

class QueryRequest(BaseModel):
    question: str

class QueryResponse(BaseModel):
    answer: str
    sources: List[str]

class IngestURLRequest(BaseModel):
    urls: List[str]

class FeedbackRequest(BaseModel):
    question: str
    answer: str
    feedback: str  # "up" or "down"
    comment: Optional[str] = None

@app.post("/query", response_model=QueryResponse)
async def query_endpoint(request: QueryRequest):
    try:
        inputs = {"question": request.question, "retry_count": 0}
        result = rag_graph.invoke(inputs)

        sources = list(
            set(
                doc.metadata.get("source", "unknown")
                for doc in result.get("documents", [])
            )
        )

        return QueryResponse(
            answer=result.get(
                "generation", "I'm sorry, I couldn't find a relevant answer."
            ),
            sources=sources,
        )
    except Exception as e:
        error = str(e)
        if "RESOURCE_EXHAUSTED" in error or "429" in error:
            raise HTTPException(
                status_code=429,
                detail="Gemini API rate limit reached. Wait about a minute and try again.",
            )
        raise HTTPException(status_code=500, detail=error)

@app.post("/ingest")
async def ingest_endpoint(request: Request):
    """
    Ingest documents from URLs (JSON body or form field) and/or uploaded files.
    - JSON: {"urls": ["https://example.com/docs"]}
    - Multipart: files=<file> and/or urls='["https://example.com"]'
    """
    total_chunks = 0
    url_list: List[str] = []

    content_type = request.headers.get("content-type", "")
    if "application/json" in content_type:
        body = await request.json()
        url_list = body.get("urls") or []
    elif "multipart/form-data" in content_type:
        form = await request.form()
        urls_field = form.get("urls")
        if urls_field:
            try:
                parsed = json.loads(str(urls_field))
                url_list = parsed if isinstance(parsed, list) else [parsed]
            except json.JSONDecodeError:
                url_list = [u.strip() for u in str(urls_field).split(",") if u.strip()]
        for _, value in form.multi_items():
            if hasattr(value, "read") and hasattr(value, "filename") and value.filename:
                try:
                    content = await value.read()
                    total_chunks += ingest_from_bytes(content, value.filename)
                except ValueError as e:
                    raise HTTPException(status_code=422, detail=str(e))
    else:
        raise HTTPException(
            status_code=415,
            detail="Use application/json or multipart/form-data.",
        )

    try:
        if url_list:
            total_chunks += ingest_from_urls(url_list)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {e}")

    if total_chunks == 0:
        raise HTTPException(
            status_code=400,
            detail="No content provided. Send URLs (JSON/form) and/or file uploads.",
        )

    return {"message": f"Successfully ingested {total_chunks} chunks."}

@app.get("/documents")
async def get_documents():
    docs = list_indexed_documents()
    return {"documents": docs}

@app.post("/feedback")
async def submit_feedback(request: FeedbackRequest):
    log_line = (
        f"Feedback: {request.feedback} | Q: {request.question[:80]} | "
        f"Comment: {request.comment or 'none'}"
    )
    print(log_line)
    return {"status": "success", "message": "Feedback received"}

app.mount("/static", StaticFiles(directory="app/static"), name="static")

@app.get("/")
async def root():
    return FileResponse(
        "app/static/index.html",
        headers={"Cache-Control": "no-cache, no-store, must-revalidate"},
    )
