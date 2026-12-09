"""
Module 8 Project — Containerized RAG Assistant
Backend: API Tests

Verifies API availability, health reporting,
and collection statistics.
"""

import sys
import os

from fastapi.testclient import TestClient

sys.path.insert(
    0,
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)

from main import app  # noqa: E402

client = TestClient(app)


def test_root():
    """Verify the root endpoint returns a welcome message."""
    response = client.get("/")

    assert response.status_code == 200
    assert "message" in response.json()


def test_health():
    """Verify the health endpoint returns service statuses."""
    response = client.get("/health")

    assert response.status_code == 200
    assert "status" in response.json()
    assert "chromadb" in response.json()
    assert "ollama" in response.json()


def test_stats():
    """Verify the statistics endpoint returns collection details."""
    response = client.get("/stats")

    assert response.status_code == 200
    assert "document_count" in response.json()
    assert "model" in response.json()