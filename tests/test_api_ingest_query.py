"""End-to-end API tests. Skipped automatically unless Qdrant AND Ollama are
reachable, so `pytest` never hard-fails in an environment without those
services running (e.g. plain `pytest` with no docker compose up)."""

import httpx
import pytest
from fastapi.testclient import TestClient

from app.config import get_settings


def _services_available() -> bool:
    settings = get_settings()
    try:
        httpx.get(f"{settings.qdrant_url}/collections", timeout=1.0).raise_for_status()
        httpx.get(f"{settings.ollama_base_url}/api/tags", timeout=1.0).raise_for_status()
        return True
    except (httpx.HTTPError, OSError):
        return False


pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        not _services_available(), reason="requires live Qdrant + Ollama (docker compose up)"
    ),
]


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path))
    get_settings.cache_clear()
    from app.main import app

    return TestClient(app)


def test_ingest_then_query_returns_grounded_answer(client, tmp_path):
    sample = tmp_path / "sample.txt"
    sample.write_text("The DocAgent project uses Qdrant as its vector database.")

    with open(sample, "rb") as f:
        ingest_resp = client.post("/ingest", files={"file": ("sample.txt", f, "text/plain")})
    assert ingest_resp.status_code == 200
    doc_id = ingest_resp.json()["doc_id"]
    assert ingest_resp.json()["num_chunks"] >= 1

    query_resp = client.post(
        "/query", json={"question": "What vector database does DocAgent use?", "doc_id": doc_id}
    )
    assert query_resp.status_code == 200
    body = query_resp.json()
    assert "qdrant" in body["answer"].lower()
    assert len(body["citations"]) >= 1
