import asyncio
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient

from app.agent.graph import run_agent
from app.agent.tools import _SCOPED_DOC_ID, retrieve_documents
from app.config import get_settings
from app.main import app
from app.schemas import AnswerResponse, ToolCallLog


@pytest.fixture
def api_client(tmp_path, monkeypatch):
    monkeypatch.setenv("RUNS_DIR", str(tmp_path / "runs"))
    get_settings.cache_clear()
    yield TestClient(app)
    get_settings.cache_clear()


def test_health_reports_down_services_cleanly(api_client, monkeypatch):
    def fail_qdrant():
        raise OSError("qdrant unreachable")

    class FailAsyncClient:
        def __init__(self, **_kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return False

        async def get(self, _url):
            raise OSError("ollama unreachable")

    monkeypatch.setattr("app.api.routes_health.get_client", fail_qdrant)
    monkeypatch.setattr("app.api.routes_health.httpx.AsyncClient", FailAsyncClient)

    resp = api_client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok", "qdrant": False, "ollama": False}


def test_query_validates_request_and_returns_response(api_client, monkeypatch):
    assert api_client.post("/query", json={"question": ""}).status_code == 422

    captured = {}

    def fake_retrieve(question, doc_id=None):
        captured["doc_id"] = doc_id
        return []

    monkeypatch.setattr("app.api.routes_query.retrieve", fake_retrieve)
    monkeypatch.setattr("app.api.routes_query.rerank", lambda _q, chunks: chunks)
    monkeypatch.setattr(
        "app.api.routes_query.answer_question",
        lambda _q, _c: AnswerResponse(answer="No context.", citations=[], grounded=False),
    )

    resp = api_client.post("/query", json={"question": "What is this?", "doc_id": "doc-1"})
    assert resp.status_code == 200
    assert captured["doc_id"] == "doc-1"
    assert resp.json()["grounded"] is False


def test_query_hides_internal_errors(api_client, monkeypatch):
    def boom(_q, doc_id=None):
        raise RuntimeError("/internal/secret/path failure")

    monkeypatch.setattr("app.api.routes_query.retrieve", boom)
    resp = api_client.post("/query", json={"question": "Test?"})
    assert resp.status_code == 500
    assert "/internal/secret/path" not in resp.text


def test_agent_chat_passes_doc_id_and_separates_citations(api_client, monkeypatch):
    assert api_client.post("/agent/chat", json={"message": ""}).status_code == 422

    captured = {}

    def fake_run_agent(message, doc_id=None):
        captured["doc_id"] = doc_id
        tool_out = (
            "[d1_p1_c0] doc_id=d1 file=notes.txt page=1 score=0.900\nAlpha.\n\n---\n\n"
            "[d1_p1_c1] doc_id=d1 file=notes.txt page=1 score=0.800\nBeta."
        )
        return "Alpha is true [d1_p1_c0].", [
            ToolCallLog(
                tool="retrieve_documents", input={"query": message}, output=tool_out, latency_ms=2.0
            )
        ]

    monkeypatch.setattr("app.api.routes_agent.run_agent", fake_run_agent)

    resp = api_client.post("/agent/chat", json={"message": "Summarize", "doc_id": "d1"})
    assert resp.status_code == 200
    body = resp.json()
    assert captured["doc_id"] == "d1"
    assert [c["chunk_id"] for c in body["citations"]] == ["d1_p1_c0"]
    assert {c["chunk_id"] for c in body["retrieved_citations"]} == {"d1_p1_c0", "d1_p1_c1"}


@pytest.mark.asyncio
async def test_concurrent_agent_requests_isolate_doc_id_contextvar(api_client, monkeypatch):
    seen_doc_ids = []

    class FakeAgent:
        def invoke(self, inputs):
            import time

            msg = inputs["messages"][0][1]
            time.sleep(0.05)
            # Even if tool is called with doc_id=None or another doc_id, ContextVar wins
            retrieve_documents.invoke({"query": msg, "doc_id": "injected-other-doc"})
            return {"messages": [SimpleNamespace(content="Done.")]}

    def fake_retrieve(_query, doc_id=None):
        seen_doc_ids.append(doc_id)
        return []

    monkeypatch.setattr("app.agent.graph.get_agent", lambda: FakeAgent())
    monkeypatch.setattr("app.agent.tools.retrieve", fake_retrieve)
    monkeypatch.setattr("app.agent.tools.rerank", lambda _q, chunks: chunks)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        r1, r2 = await asyncio.gather(
            client.post("/agent/chat", json={"message": "Q1", "doc_id": "doc-A"}),
            client.post("/agent/chat", json={"message": "Q2", "doc_id": "doc-B"}),
        )

    assert r1.status_code == 200
    assert r2.status_code == 200
    assert set(seen_doc_ids) == {"doc-A", "doc-B"}
    assert _SCOPED_DOC_ID.get() is None

    # Verify run_agent resets ContextVar even on exception
    class FailingAgent:
        def invoke(self, _inputs):
            raise RuntimeError("boom")

    monkeypatch.setattr("app.agent.graph.get_agent", lambda: FailingAgent())
    with pytest.raises(RuntimeError, match="boom"):
        run_agent("Q3", doc_id="doc-C")
    assert _SCOPED_DOC_ID.get() is None
