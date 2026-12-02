"""
L3 — Building the RAG Pipeline  (STARTER)
==========================================
Run with:
    python my_rag.py

Prerequisites:
    pip install chromadb requests
    Ollama running (`ollama serve`) with a model pulled.
    A docs/ folder containing at least 6 .txt or .md files.

Your goal: build a complete RAG pipeline — ingest → retrieve → generate.

Required features:
    1. load_documents(directory) — load .txt/.md files, chunk by paragraph,
       return list of {"text", "id", "metadata"} dicts
    2. ingest(collection, docs_directory) — upsert all chunks into ChromaDB,
       return chunk count
    3. retrieve(collection, query, n_results=3) — query ChromaDB, return list
       of {"text", "metadata", "distance"} dicts
    4. build_messages(question, chunks) — assemble RAG prompt with a system
       prompt that instructs citation, plus the retrieved context
    5. generate(messages) — POST to Ollama /api/chat (stream=True),
       print tokens as they arrive, return the full response string;
       handle ConnectionError gracefully
    6. rag_query(collection, question) — wire up retrieve → build_messages →
       generate; print retrieved chunks before the answer
    7. A __main__ block with a persistent ChromaDB client, ingest-on-first-run
       logic, and an interactive loop that exits on "quit"

Key concepts:
    ChromaDB persistent client:
        import chromadb
        client = chromadb.PersistentClient(path="./rag_db")
        collection = client.get_or_create_collection(
            "course_docs", configuration={"hnsw": {"space": "cosine"}}
        )

    Upsert (add or update):
        collection.upsert(documents=[...], metadatas=[...], ids=[...])

    Query:
        results = collection.query(query_texts=[question], n_results=3)
        # results["documents"][0]  → list of chunk texts
        # results["metadatas"][0]  → list of metadata dicts
        # results["distances"][0]  → list of distance floats

    Streaming from Ollama:
        response = requests.post(url, json=payload, stream=True)
        for line in response.iter_lines():
            if line:
                data = json.loads(line)
                token = data.get("message", {}).get("content", "")
                print(token, end="", flush=True)
"""

import chromadb
import requests
import json
import os
import time

OLLAMA_URL = "http://localhost:11434"
MODEL = "llama3.2:1b"  # Adjust to your downloaded model


# ── Step 1: Ingestion ──────────────────────────────────────────────────────

import os

# ── Step 1: Ingestion ──────────────────────────────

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


# ── Step 3: Prompt building ────────────────────────────────────────────────

SYSTEM_PROMPT = """You are a helpful AI assistant.
Answer the user's question based ONLY on the context provided below.

Rules:
- Only use information from the CONTEXT section.
- If the context doesn't contain the answer, say "I don't have enough information to answer that."
- Cite your sources by mentioning the document name in parentheses.
- Keep your response under 200 words.
"""


def build_messages(question: str, chunks: list[dict]) -> list[dict]:
    """Build the RAG messages list: system (with context) + user question."""

    # Format each chunk with its source
    formatted_chunks = []

    for chunk in chunks:
        source = chunk["metadata"]["source"]
        text = chunk["text"]
        formatted_chunks.append(f"[Source: {source}]\n{text}")

    # Join chunks with a separator
    context = "\n\n---\n\n".join(formatted_chunks)

    # Append context to SYSTEM_PROMPT
    system_content = f"{SYSTEM_PROMPT}\n\nCONTEXT:\n{context}"

    # Return the messages
    return [
        {"role": "system", "content": system_content},
        {"role": "user", "content": question}
    ]


# ── Step 4: Generation ─────────────────────────────────────

def generate(messages: list[dict]) -> str:
    """Stream a response from Ollama, return the full text."""

    payload = {
        "model": MODEL,
        "messages": messages,
        "stream": True
    }

    full_response = ""

    try:
        with requests.post(
            f"{OLLAMA_URL}/api/chat",
            json=payload,
            stream=True
        ) as response:

            response.raise_for_status()

            # Process each streamed response
            for line in response.iter_lines():
                if line:
                    data = json.loads(line)
                    token = data.get("message", {}).get("content", "")

                    # Print token as it arrives
                    print(token, end="", flush=True)

                    # Accumulate the full response
                    full_response += token

    except requests.exceptions.ConnectionError:
        error = "Unable to connect to Ollama. Please make sure it is running."
        print(error)
        return error

    except requests.exceptions.RequestException as e:
        error = f"Ollama request failed: {e}"
        print(error)
        return error

    return full_response
# ── Step 5: Full RAG query ─────────────────────────────────────────────────

def rag_query(collection, question: str) -> str:
    """Retrieve → build prompt → generate. Prints retrieved chunks first."""

    start_time = time.perf_counter()

    # Print a header with the question
    print(f"\nQuestion: {question}")
    print("-" * 50)

    # Retrieve relevant chunks
    chunks = retrieve(collection, question)

    # Print retrieved chunks
    print("\nRetrieved Chunks:")

    for i, chunk in enumerate(chunks, start=1):
        print(f"\nChunk {i}")
        print(f"Distance: {chunk['distance']:.4f}")
        print(f"Source: {chunk['metadata']['source']}")
        print(f"Text: {chunk['text']}")

    # Build the RAG messages
    messages = build_messages(question, chunks)

    # Generate the AI response
    print("\nAnswer:")
    answer = generate(messages)

    # Calculate and print elapsed time
    elapsed_time = time.perf_counter() - start_time
    print(f"\n\nElapsed time: {elapsed_time:.2f} seconds")

    return answer

# ── Main ───────────────────────────────────────────────────────────────────

if __name__ == "__main__":

    # Create a persistent ChromaDB client
    client = chromadb.PersistentClient(path="./rag_db")

    # Get or create the collection
    collection = client.get_or_create_collection(
        "course_docs",
        configuration={"hnsw": {"space": "cosine"}}
    )

    # Ingest documents if the collection is empty
    if collection.count() == 0:
        print("Ingesting documents...")
        chunk_count = ingest(collection, "docs")
        print(f"Successfully ingested {chunk_count} chunks.")
    else:
        print(f"Database already contains {collection.count()} chunks.")

    # Start the interactive loop
    print("\nRAG Assistant Ready!")
    print("Ask a question about your documents.")
    print("Type 'quit', 'exit', or 'q' to exit.")

    while True:
        question = input("\nYou: ").strip()

        # Exit the program
        if question.lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break

        # Process non-empty questions
        if question:
            rag_query(collection, question)