"""
L5 — Connecting RAG to FastAPI  (STARTER)
==========================================
Run with:
    uvicorn my_rag_api:app --reload --port 8000

Then open http://localhost:8000/docs to test all endpoints in Swagger UI.

Prerequisites:
    pip install fastapi uvicorn chromadb requests pydantic
    A docs/ folder with text files.
    Ollama running (or handle the 503 case gracefully).

Your goal: wrap the RAG pipeline in a FastAPI application.

Endpoints to implement:
    POST /ask     — accept AskRequest, return AskResponse
    POST /ingest  — load docs/ into ChromaDB, return IngestResponse
    GET  /stats   — return document count + model name
    GET  /health  — check ChromaDB and Ollama, return status dict

Key concepts:
    CORS middleware (add before any routes):
        from fastapi.middleware.cors import CORSMiddleware
        app.add_middleware(CORSMiddleware,
            allow_origins=["*"], allow_credentials=True,
            allow_methods=["*"], allow_headers=["*"])

    Pydantic validation:
        class AskRequest(BaseModel):
            question: str          # Pydantic raises 422 for empty string
                                   # only if you add a validator — add one!
            n_results: int = 3
            max_distance: float = 1.2

    HTTPException for 503:
        from fastapi import HTTPException
        raise HTTPException(status_code=503, detail="Ollama is not running")

    Checking Ollama liveness:
        GET http://localhost:11434/api/tags  — returns 200 if Ollama is up
        Catch requests.exceptions.ConnectionError to detect it's down
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, field_validator
import chromadb
import requests
import os

app = FastAPI(title="RAG API", version="1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)

# ── Config ─────────────────────────────────────────────────────────────────
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
MODEL = os.getenv("MODEL_NAME","llama3.2:1b")
DB_PATH = os.getenv("CHROMA_PATH","./rag_db")
DOCS_DIR = "./docs"

# ── ChromaDB setup ─────────────────────────────────────────────────────────
client = chromadb.PersistentClient(path=DB_PATH)
collection = client.get_or_create_collection(
    "documents", configuration={"hnsw": {"space": "cosine"}}
)


# ── Pydantic schemas ───────────────────────────────────────────────────────

class AskRequest(BaseModel):
    question: str
    n_results: int = 3
    max_distance: float = 1.2

    @field_validator("question")
    @classmethod
    def validate_question(cls, value):
        if not value.strip():
            raise ValueError("Question cannot be empty")
        return value.strip()

class SourceChunk(BaseModel):
    text: str
    source: str
    distance: float


class AskResponse(BaseModel):
    answer: str
    sources: list[SourceChunk]
    confidence: str


class IngestResponse(BaseModel):
    chunks_ingested: int
    message: str


# ── RAG helpers ────────────────────────────────────────────────────────────
# (Paste / adapt functions from your my_rag.py / rag_pipeline.py)

SYSTEM_PROMPT = (
    "You are a helpful AI assistant. Answer ONLY from the provided context. "
    "If the context doesn't contain the answer, say you don't have enough "
    "information. Cite source documents by name. Keep responses under 200 words."
)


def load_documents(directory: str) -> list[dict]:
    documents = []

    for filename in sorted(os.listdir(directory)):
        if filename.endswith(".txt"):
            filepath = os.path.join(directory, filename)

            with open(filepath, "r", encoding="utf-8") as file:
                text = file.read()

            chunks = text.split("\n\n")

            for i, chunk in enumerate(chunks):
                if chunk.strip():
                    documents.append({
                        "id": f"{filename}_{i}",
                        "text": chunk.strip(),
                        "source": filename
                    })

    return documents


def retrieve(query: str, n_results: int = 3, max_distance: float = 1.2) -> list[dict]:
    """Query ChromaDB, filter by max_distance, return chunk dicts."""

    if collection.count() == 0:
        return []

    results = collection.query(
        query_texts=[query],
        n_results=min(n_results, collection.count()),
        include=["documents", "metadatas", "distances"]
    )

    chunks = []

    for text, metadata, distance in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0]
    ):
        if distance <= max_distance:
            chunks.append({
                "text": text,
                "source": metadata["source"],
                "distance": distance
            })

    return chunks

def compute_confidence(chunks: list[dict]) -> str:
    if not chunks:
        return "low"

    best_distance = min(chunk["distance"] for chunk in chunks)

    if best_distance <= 0.4:
        return "high"
    elif best_distance <= 0.8:
        return "medium"
    else:
        return "low"
def call_ollama(messages: list[dict]) -> str:
    """Call Ollama (non-streaming). Raise HTTPException 503 if unreachable."""

    try:
        response = requests.post(
            f"{OLLAMA_URL}/api/chat",
            json={
                "model": MODEL,
                "messages": messages,
                "stream": False
            },
            timeout=120
        )

        response.raise_for_status()

        return response.json()["message"]["content"]

    except requests.exceptions.ConnectionError:
        raise HTTPException(
            status_code=503,
            detail="Ollama is not running"
        )

    except requests.exceptions.RequestException:
        raise HTTPException(
            status_code=503,
            detail="Unable to communicate with Ollama"
        )


def check_ollama_health() -> bool:
    """Return True if Ollama is reachable, False otherwise."""

    try:
        response = requests.get(
            f"{OLLAMA_URL}/api/tags",
            timeout=5
        )

        return response.status_code == 200

    except requests.exceptions.RequestException:
        return False


# ── Endpoints ──────────────────────────────────────────────────────────────

@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    """Retrieve context and generate a grounded answer."""

    chunks = retrieve(
        req.question,
        req.n_results,
        req.max_distance
    )

    if not chunks:
        return AskResponse(
            answer="No relevant documents found.",
            sources=[],
            confidence="low"
        )

    context = "\n\n".join(
        f"Source: {chunk['source']}\n{chunk['text']}"
        for chunk in chunks
    )

    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT
        },
        {
            "role": "user",
            "content": f"Context:\n{context}\n\nQuestion: {req.question}"
        }
    ]

    answer = call_ollama(messages)

    return AskResponse(
        answer=answer,
        sources=[SourceChunk(**chunk) for chunk in chunks],
        confidence=compute_confidence(chunks)
    )


@app.post("/ingest", response_model=IngestResponse)
def ingest():
    """Load documents from docs/ into ChromaDB."""

    documents = load_documents(DOCS_DIR)

    if not documents:
        return IngestResponse(
            chunks_ingested=0,
            message="No documents found."
        )

    collection.upsert(
        ids=[doc["id"] for doc in documents],
        documents=[doc["text"] for doc in documents],
        metadatas=[
            {"source": doc["source"]}
            for doc in documents
        ]
    )

    return IngestResponse(
        chunks_ingested=len(documents),
        message="Documents successfully ingested."
    )

@app.get("/stats")
def stats():
    """Return document count and model info."""

    return {
        "document_count": collection.count(),
        "model": MODEL,
        "db_path": DB_PATH
    }
@app.get("/health")
def health():
    """Check ChromaDB and Ollama liveness."""

    try:
        document_count = collection.count()
        chromadb_status = "ok"

    except Exception:
        document_count = 0
        chromadb_status = "error"

    ollama_status = (
        "connected" if check_ollama_health()
        else "disconnected"
    )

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