# L5 - Connecting RAG to FastAPI

## Overview

This project connects a Retrieval-Augmented Generation (RAG)
pipeline to a FastAPI application using ChromaDB and Ollama.

## Features

- Document ingestion and embedding storage
- Semantic document retrieval
- AI-generated answers with source citations
- Confidence ratings
- Input validation
- Service health monitoring
- HTTP 503 error handling

## Technologies

- Python
- FastAPI
- ChromaDB
- Ollama (llama3.2:1b)
- Pydantic
- Uvicorn
- Requests

## Installation

```bash
pip install fastapi uvicorn chromadb requests pydantic
```

## Run the Application

Ensure Ollama is running and the required model is installed.

```bash
python -m uvicorn my_rag_api:app --reload --port 8000
```

Open Swagger UI:

http://localhost:8000/docs

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | /ask | Generate an answer using retrieved documents |
| POST | /ingest | Load documents into ChromaDB |
| GET | /stats | Return database and model information |
| GET | /health | Check service availability |

## Testing

- Health check: Passed
- Document ingestion: Passed (40 chunks)
- Remaining endpoint and validation tests: Not yet verified