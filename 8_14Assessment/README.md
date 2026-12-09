# Containerized RAG Assistant

## Project Overview

A containerized Retrieval-Augmented Generation (RAG) assistant that answers questions using a collection of technical reference documents. The application retrieves relevant document chunks, generates grounded responses using a local language model, and displays answers with source citations and retrieval confidence indicators.

## Features

- Document ingestion and vector storage using ChromaDB
- Overlapping document chunking
- Semantic similarity search
- Local AI generation using Ollama
- Grounded prompts and insufficient-information guardrail
- Source citations and retrieval confidence indicators
- Interactive Streamlit chat interface
- Session-based chat history
- Service health monitoring
- Document re-indexing
- Persistent Docker volumes
- Automated API tests

## Technology Stack

| Component | Technology |
|---|---|
| Backend | FastAPI |
| Frontend | Streamlit |
| Vector Database | ChromaDB |
| Language Model | Ollama — llama3.2:1b |
| Programming Language | Python 3.11 |
| Containerization | Docker and Docker Compose |
| Testing | Pytest |

## Architecture

```
                  User
                    |
                    v
            Streamlit Frontend
                Port 8501
                    |
                    v
              FastAPI Backend
                Port 8000
                /        \
               v          v
           ChromaDB     Ollama
          Vector Store  Port 11434
               |          |
               v          v
          chroma_data  ollama_data
             Volume       Volume
```

The Streamlit frontend sends user questions to the FastAPI backend. The backend retrieves relevant document chunks from ChromaDB, constructs a grounded prompt, and sends the prompt to Ollama for answer generation.

The backend returns the generated answer, retrieved sources, and retrieval confidence to the frontend.

## Prerequisites

- Docker Desktop or Docker Engine with Docker Compose
- Internet connection for initial dependency and model downloads
- Sufficient disk space for Docker images and the language model

## Installation and Setup

### 1. Configure environment variables

```bash
cp .env.example .env
```

### 2. Build and start the application

```bash
docker compose up --build -d
```

### 3. Download the language model

```bash
docker compose exec ollama ollama pull llama3.2:1b
```

### 4. Index the reference documents

```bash
curl -X POST http://localhost:8000/ingest
```

Alternatively, use the re-index button in the Streamlit sidebar.

### 5. Access the application

- Streamlit: http://localhost:8501
- FastAPI Swagger documentation: http://localhost:8000/docs
- API health: http://localhost:8000/health

## Environment Variables

| Variable | Default Docker Value |
|---|---|
| OLLAMA_URL | http://ollama:11434 |
| MODEL_NAME | llama3.2:1b |
| CHROMA_PATH | /app/rag_db |
| MAX_RESULTS | 3 |
| CONFIDENCE_THRESHOLD | 1.0 |
| BACKEND_URL | http://backend:8000 |
| DEBUG | false |

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | / | API welcome message |
| GET | /health | Service health information |
| GET | /stats | Collection statistics |
| POST | /ingest | Index reference documents |
| POST | /ask | Submit a question |

## Document Collection

The application includes five technical reference documents covering:

- Python fundamentals
- FastAPI fundamentals
- Retrieval-Augmented Generation
- Docker and containerization
- Streamlit application development

The collection contains approximately 3,680 words and produces 33 overlapping chunks using the current chunking configuration.

Documents are divided into chunks of up to 150 words with a 30-word overlap. Each chunk includes source filename and chunk index metadata.

## Example Questions

- What is FastAPI?
- How does retrieval-augmented generation work?
- How do Docker named volumes preserve data?
- What is Streamlit session state?
- How does Docker Compose manage multiple services?

## RAG Guardrails

The language model is instructed to answer using retrieved document context and cite its sources.

When no document chunks satisfy the configured retrieval threshold, the backend returns an insufficient-information response instead of requesting a generated answer.

Retrieved sources are displayed in the interface so users can inspect supporting information.

## Persistent Storage

Docker named volumes preserve ChromaDB document embeddings and downloaded Ollama models when containers are removed and recreated.

To stop the application while retaining persistent data:

```bash
docker compose down
```

Avoid using the `-v` option unless permanent removal of stored data is intended.

## Testing

Run the automated API tests inside the backend container:

```bash
docker compose exec backend python -m pytest tests/ -v
```

The automated test suite verifies:

- Root endpoint availability
- Health endpoint response structure
- Statistics endpoint response structure

Current test results: 3 passed.

Manual integration testing also covered document ingestion, question submission, source display, conversation history, Docker service connectivity, and persistent storage.

## Known Limitations

- Retrieval confidence does not guarantee factual answer accuracy.
- The lightweight language model may occasionally generate unsupported information.
- Conversation history is maintained in the frontend session but is not passed to the language model for contextual follow-up questions.
- Initial model and embedding downloads require internet connectivity.

## Future Improvements

- Context-aware follow-up questions
- Additional document formats
- Improved retrieval and answer validation
- Persistent conversation history
- Expanded automated testing
- User authentication and authorization

## Author

Vicky Danko

Coding Temple — AI Software Engineering

Module 8: RAG Introduction and Docker Deployment