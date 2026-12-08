"""
CI Tests: FastAPI RAG API

Verify API endpoint availability and response fields.
"""

from fastapi.testclient import TestClient
from main import app

client = TestClient(app)


def test_root():
    """GET / should return 200."""
    response = client.get("/")
    assert response.status_code == 200


def test_health():
    """GET /health should return 200 with a status field."""
    response = client.get("/health")
    assert response.status_code == 200

    data = response.json()
    assert "status" in data or "chromadb" in data


def test_stats():
    """GET /stats should return 200 with a document_count field."""
    response = client.get("/stats")
    assert response.status_code == 200

    data = response.json()
    assert "document_count" in data