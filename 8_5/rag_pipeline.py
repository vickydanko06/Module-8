"""
L4 — Reliability & Guardrails: Enhanced RAG Pipeline  (STARTER)
================================================================
Run with:
    python rag_pipeline.py

Prerequisites:
    pip install chromadb requests
    Ollama running with a model pulled.
    A docs/ folder populated (reuse from Lesson 3 / building-the-rag-pipeline).

Your goal: extend the basic RAG pipeline with 4 production guardrails.

Guardrails to add:
    1. Distance threshold filtering — discard chunks with distance >= THRESHOLD
       before passing them to the LLM; return a "no relevant info" response if
       all chunks are filtered out
    2. Confidence levels — compute "high" / "medium" / "low" from the best
       (lowest) distance among the kept chunks
    3. Strengthened system prompt — explicitly forbid making up information,
       require "I don't know" for uncertain answers, require source citation
    4. Structured response — return a dict instead of a plain string:
           {"answer": str, "sources": list[str], "confidence": str,
            "chunks_retrieved": int}

Key concepts:
    Distance threshold:
        ChromaDB uses L2 distance — lower = more similar.
        A distance of 0.0 is a perfect match; ~1.5 is quite dissimilar.
        Start with DISTANCE_THRESHOLD = 1.0 and tune from there.

    Confidence mapping:
        best_distance = min(chunk["distance"] for chunk in kept_chunks)
        "high"   if best_distance < 0.5
        "medium" if best_distance < 1.0
        "low"    otherwise

    Structured return:
        return {
            "answer": "...",
            "sources": ["doc1.txt", "doc2.md"],   # unique source filenames
            "confidence": "high",
            "chunks_retrieved": 3,
        }
"""

import chromadb
import requests
import json
import os

OLLAMA_URL = "http://localhost:11434"
MODEL = "llama3.2:1b"
DISTANCE_THRESHOLD = 1.0   # Guardrail 1 — tune as needed


# ── Guardrail 3: Strengthened system prompt ────────────────────────────────
# TODO: Write a SYSTEM_PROMPT that:
#   - Instructs the model to answer ONLY from the provided context
#   - Explicitly says: never make up information
#   - Requires "I don't know" when the answer isn't in the context
#   - Requires source citation by document name
SYSTEM_PROMPT = (
    "Answer only using the provided context. "
    "Never make up information or invent facts. "
    "If the answer is not in the context, respond with I don't know. "
    "Always cite your sources by document name."
)

# ── Core pipeline functions ────────────────────────────────────────────────
# (Copy / adapt from your my_rag.py from Lesson 3)

def load_documents(directory: str) -> list[dict]:
    """Load all .txt and .md files from directory, chunk by paragraph."""
    docs = []

    for filename in sorted(os.listdir(directory)):
        if filename.endswith(('.txt', '.md')):
            with open(os.path.join(directory, filename), 'r', encoding='utf-8') as f:
                content = f.read()

            # Split by paragraphs for chunking
            paragraphs = [
                p.strip() for p in content.split('\n\n')
                if p.strip()
            ]

            for i, para in enumerate(paragraphs):
                docs.append({
                    "text": para,
                    "id": f"{filename}_{i}",
                    "metadata": {
                        "source": filename,
                        "chunk_index": str(i)
                    }
                })

    return docs


def ingest(collection, docs_directory: str) -> int:
    """Chunk and store all documents in ChromaDB. Returns chunk count."""

    chunks = load_documents(docs_directory)

    if not chunks:
        print("No documents found!")
        return 0

    collection.upsert(
        documents=[c["text"] for c in chunks],
        metadatas=[c["metadata"] for c in chunks],
        ids=[c["id"] for c in chunks]
    )

    return len(chunks)


# ── Step 2: Retrieval ──────────────────────────────────────────────────────

def retrieve(collection, query: str, n_results: int = 3) -> list[dict]:
    """Query ChromaDB, return top chunks as list of dicts."""
    # TODO: collection.query(query_texts=[query], n_results=min(n_results, collection.count()))
    # TODO: Build and return a list of {"text", "metadata", "distance"} dicts
    results = collection.query(
        query_texts=[query],
        n_results=min(n_results, collection.count())
    )

    chunks = []
    for i in range(len(results['documents'][0])):
        chunks.append({
            "text": results['documents'][0][i],
            "metadata": results['metadatas'][0][i],
            "distance": results['distances'][0][i]
        })
    return chunks


def generate(messages: list[dict]) -> str:
    """Call Ollama and return response text."""

    payload = {
        "model": MODEL,
        "messages": messages,
        "stream": False
    }

    try:
        response = requests.post(
            f"{OLLAMA_URL}/api/chat",
            json=payload
        )

        response.raise_for_status()

        return response.json()["message"]["content"]

    except requests.exceptions.ConnectionError:
        return "Unable to connect to Ollama. Please make sure it is running."

    except requests.exceptions.RequestException as e:
        return f"Ollama request failed: {e}"

# ── Guardrail 1 + 2: Filter and score ─────────────────────────────────────

def filter_chunks(chunks: list[dict], threshold: float = DISTANCE_THRESHOLD) -> list[dict]:
    """Discard chunks with distance >= threshold."""
    return [c for c in chunks if c["distance"] < threshold]


def compute_confidence(chunks: list[dict]) -> str:
    """Return confidence based on the best distance."""

    if not chunks:
        return "low"

    best_distance = min(chunk["distance"] for chunk in chunks)

    if best_distance < 0.5:
        return "high"
    elif best_distance < 1.0:
        return "medium"
    else:
        return "low"


# ── Guardrail 4: Structured RAG query ─────────────────────────────────────

def rag_query(collection, question: str) -> dict:
    """Full guardrailed pipeline. Returns a structured result dict."""

    # Retrieve raw chunks
    raw_chunks = retrieve(collection, question)

    # Guardrail 1: Filter irrelevant chunks
    kept_chunks = filter_chunks(raw_chunks)

    # Return early if no relevant chunks remain
    if not kept_chunks:
        return {
            "answer": "I couldn't find relevant information to answer your question.",
            "sources": [],
            "confidence": "low",
            "chunks_retrieved": 0
        }

    # Guardrail 2: Compute confidence
    confidence = compute_confidence(kept_chunks)

    # Build context with source names
    context = "\n\n".join(
        f"Source: {chunk['metadata']['source']}\n{chunk['text']}"
        for chunk in kept_chunks
    )

    # Guardrail 3: Apply strengthened system prompt
    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT
        },
        {
            "role": "user",
            "content": f"Context:\n{context}\n\nQuestion: {question}"
        }
    ]

    # Generate the answer
    answer = generate(messages)

    # Collect unique source filenames
    sources = sorted(set(
        chunk["metadata"]["source"]
        for chunk in kept_chunks
    ))

    # Guardrail 4: Return structured response
    return {
        "answer": answer,
        "sources": sources,
        "confidence": confidence,
        "chunks_retrieved": len(kept_chunks)
    }


# ── Main: test with 4 query types ─────────────────────────────────────────

if __name__ == "__main__":
    client = chromadb.PersistentClient(path="./rag_db")
    collection = client.get_or_create_collection(
        "course_docs", configuration={"hnsw": {"space": "cosine"}}
    )

    if collection.count() == 0:
        count = ingest(collection, "docs")
        print(f"Ingested {count} chunks.")
    else:
        print(f"Using existing collection: {collection.count()} chunks.")

    # TODO: Define 4 test questions (in-scope, partial, out-of-scope, ambiguous)
    test_questions = [
    ("in-scope", "What benefits are available to employees?"),
    ("partial", "What employee benefits are offered and how do they compare to Google?"),
    ("out-of-scope", "Who won the 2024 Super Bowl?"),
    ("ambiguous", "How does it work?")
]

    for label, question in test_questions:
        print(f"\n{'='*60}")
        print(f"[{label.upper()}] {question}")
        result = rag_query(collection, question)
        print(f"Confidence   : {result['confidence']}")
        print(f"Chunks used  : {result['chunks_retrieved']}")
        print(f"Sources      : {result['sources']}")
        print(f"Answer       :\n{result['answer']}")