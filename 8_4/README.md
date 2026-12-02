
# RAG Pipeline

A Retrieval-Augmented Generation (RAG) application built with Python, ChromaDB, and Ollama. The application retrieves relevant information from local documents and generates AI-powered responses with source citations.

## Features

- Load and chunk `.txt` and `.md` documents
- Store document embeddings in a persistent ChromaDB database
- Retrieve relevant chunks using semantic search
- Generate AI responses using Ollama
- Stream responses in real time
- Provide source citations and execution time
- Interactive command-line interface

## Technologies

- Python
- ChromaDB
- Ollama (Llama 3.2:1b)
- Requests

## Project Structure

```text
project/
├── my_rag.py
├── docs/
│   ├── company_overview.txt
│   ├── employee_policies.txt
│   ├── it_security.txt
│   ├── software_development.txt
│   ├── employee_benefits.txt
│   └── technical_support.txt
├── rag_db/
└── README.md
```

## Installation

Install the required dependencies:

```bash
pip install chromadb requests
```

Install Ollama and download the model:

```bash
ollama pull llama3.2:1b
```

Start Ollama if it is not already running:

```bash
ollama serve
```

## Usage

Run the application:

```bash
python my_rag.py
```

Documents are automatically ingested on the first run. Subsequent runs reuse the persistent database.

Example questions:

- How many PTO days do employees receive?
- What is the minimum password length?
- What is the company's 401(k) match?

Type `quit`, `exit`, or `q` to close the application.

## How It Works

1. **Ingest:** Load, chunk, and store documents.
2. **Retrieve:** Find relevant document chunks using cosine distance.
3. **Build:** Assemble the system prompt, context, and question.
4. **Generate:** Stream an AI-generated response using Ollama.

## Dataset

The documents contain fictional company information created for educational and testing purposes.

## Purpose

This project demonstrates the implementation of a complete RAG pipeline using local documents, vector storage, semantic retrieval, and a locally hosted language model.
