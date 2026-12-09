
"""
Module 8 Project — Containerized RAG Assistant
Backend: FastAPI Application

Provides endpoints for document ingestion, RAG queries,
collection statistics, and service health monitoring.
"""

import requests

from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator

from config import settings
import rag


app = FastAPI(title="RAG API", version="1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

DOCS_DIR = Path(__file__).resolve().parent / "docs"


# ── Request / Response schemas ─────────────────────────────

class AskRequest(BaseModel):
    """Request parameters for a RAG query."""

    question: str

    n_results: int = Field(
        default=settings.max_results,
        ge=1,
        le=20
    )

    max_distance: float = Field(
        default=settings.confidence_threshold,
        ge=0,
        le=2
    )

    @field_validator("question")
    @classmethod
    def not_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("question must not be empty")

        return v.strip()


class SourceChunk(BaseModel):
    """Retrieved document chunk and source information."""

    text: str
    source: str
    distance: float


class AskResponse(BaseModel):
    """Structured response from the RAG pipeline."""

    answer: str
    sources: list[SourceChunk]
    confidence: str


class IngestResponse(BaseModel):
    """Document ingestion result."""

    chunks_ingested: int
    message: str


# ── Root endpoint ──────────────────────────────────────────

@app.get("/")
def root():
    """Return the API welcome message."""

    return {
        "message": "RAG API is running",
        "docs": "/docs"
    }


# ── RAG query endpoint ─────────────────────────────────────

@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    """Retrieve relevant context and generate a grounded answer."""

    chunks = rag.retrieve(
        req.question,
        req.n_results,
        req.max_distance
    )

    # Guardrail: do not generate without relevant context
    if not chunks:
        return AskResponse(
            answer=(
                "I don't have enough information in the "
                "document collection to answer this question."
            ),
            sources=[],
            confidence="low"
        )

    messages = rag.build_prompt(req.question, chunks)

    try:
        answer = rag.generate(messages)

    except RuntimeError as exc:
        raise HTTPException(
            status_code=503,
            detail=str(exc)
        ) from exc

    sources = [
        SourceChunk(
            text=chunk["text"],
            source=chunk["metadata"]["source"],
            distance=chunk["distance"]
        )
        for chunk in chunks
    ]

    return AskResponse(
        answer=answer,
        sources=sources,
        confidence=rag.compute_confidence(chunks)
    )


# ── Document ingestion endpoint ────────────────────────────

@app.post("/ingest", response_model=IngestResponse)
def ingest():
    """Index current documents and remove obsolete chunks."""

    if not DOCS_DIR.is_dir():
        raise HTTPException(
            status_code=404,
            detail="Document directory not found."
        )

    documents = rag.load_documents(str(DOCS_DIR))

    if not documents:
        return IngestResponse(
            chunks_ingested=0,
            message="No documents found to ingest."
        )

    # Identify existing and newly generated chunk IDs
    existing_ids = set(
        rag.collection.get(include=[])["ids"]
    )

    new_ids = {doc["id"] for doc in documents}

    # Insert or update current document chunks
    rag.collection.upsert(
        documents=[doc["text"] for doc in documents],
        metadatas=[doc["metadata"] for doc in documents],
        ids=[doc["id"] for doc in documents]
    )

    # Remove obsolete chunks after successful indexing
    obsolete_ids = existing_ids - new_ids

    if obsolete_ids:
        rag.collection.delete(ids=list(obsolete_ids))

    return IngestResponse(
        chunks_ingested=len(documents),
        message="Documents successfully ingested."
    )


# ── Statistics endpoint ────────────────────────────────────

@app.get("/stats")
def stats():
    """Return collection statistics and model configuration."""

    return {
        "document_count": rag.collection.count(),
        "model": settings.model_name,
        "db_path": settings.chroma_path
    }


# ── Health endpoint ────────────────────────────────────────

@app.get("/health")
def health():
    """Check ChromaDB availability and Ollama connectivity."""

    chromadb_status = "ok"
    ollama_status = "disconnected"
    document_count = 0

    try:
        document_count = rag.collection.count()

    except Exception:
        chromadb_status = "error"

    try:
        response = requests.get(
            f"{settings.ollama_url}/api/tags",
            timeout=5
        )

        response.raise_for_status()
        ollama_status = "connected"

    except requests.exceptions.RequestException:
        ollama_status = "disconnected"

    overall_status = (
        "ok"
        if chromadb_status == "ok"
        and ollama_status == "connected"
        else "degraded"
    )

    return {
        "status": overall_status,
        "chromadb": chromadb_status,
        "ollama": ollama_status,
        "document_count": document_count
    }
