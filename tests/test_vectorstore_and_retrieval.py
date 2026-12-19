from types import SimpleNamespace

import pytest

from app.ingestion.chunking import Chunk
from app.retrieval.reranker import rerank
from app.retrieval.retriever import RetrievedChunk
from app.vectorstore.qdrant_store import _point_id, search, upsert_chunks


class FakeQdrantClient:
    def __init__(self, exists: bool = True, vector_size: int = 3):
        self.exists = exists
        self.vector_size = vector_size
        self.upserted = []
        self.last_query_kwargs = None

    def collection_exists(self, _name):
        return self.exists

    def get_collection(self, _name):
        return SimpleNamespace(
            config=SimpleNamespace(
                params=SimpleNamespace(vectors=SimpleNamespace(size=self.vector_size))
            )
        )

    def create_collection(self, **_kwargs):
        self.exists = True

    def upsert(self, collection_name, points):
        self.upserted.append((collection_name, points))

    def query_points(self, **kwargs):
        self.last_query_kwargs = kwargs
        return SimpleNamespace(points=[])


def test_upsert_chunks_rejects_count_mismatch():
    chunks = [Chunk(chunk_id="d1_p1_c0", doc_id="d1", page=1, text="hello")]
    with pytest.raises(ValueError, match="does not match"):
        upsert_chunks(chunks, [[0.1, 0.2], [0.3, 0.4]], filename="a.txt")


def test_upsert_chunks_rejects_empty_and_inconsistent_dimensions():
    chunks = [
        Chunk(chunk_id="d1_p1_c0", doc_id="d1", page=1, text="a"),
        Chunk(chunk_id="d1_p1_c1", doc_id="d1", page=1, text="b"),
    ]
    with pytest.raises(ValueError, match="non-empty"):
        upsert_chunks(chunks, [[], []], filename="a.txt")

    with pytest.raises(ValueError, match="dimension mismatch"):
        upsert_chunks(chunks, [[0.1, 0.2], [0.3]], filename="a.txt")


def test_upsert_chunks_rejects_collection_dimension_mismatch(monkeypatch):
    fake_client = FakeQdrantClient(exists=True, vector_size=4)
    monkeypatch.setattr("app.vectorstore.qdrant_store.get_client", lambda: fake_client)

    chunks = [Chunk(chunk_id="d1_p1_c0", doc_id="d1", page=1, text="a")]
    with pytest.raises(ValueError, match="collection expects 4, got 2"):
        upsert_chunks(chunks, [[0.1, 0.2]], filename="a.txt")


def test_upsert_chunks_deterministic_point_ids_on_duplicate(monkeypatch):
    fake_client = FakeQdrantClient(exists=False, vector_size=2)
    monkeypatch.setattr("app.vectorstore.qdrant_store.get_client", lambda: fake_client)

    chunks = [Chunk(chunk_id="doc1_p1_c0", doc_id="doc1", page=1, text="hello")]
    upsert_chunks(chunks, [[0.1, 0.2]], filename="a.txt")
    upsert_chunks(chunks, [[0.1, 0.2]], filename="a.txt")

    id1 = fake_client.upserted[0][1][0].id
    id2 = fake_client.upserted[1][1][0].id
    assert id1 == id2 == _point_id("doc1_p1_c0")


def test_search_applies_doc_id_filter_and_validates_inputs(monkeypatch):
    fake_client = FakeQdrantClient(exists=True, vector_size=2)
    monkeypatch.setattr("app.vectorstore.qdrant_store.get_client", lambda: fake_client)

    with pytest.raises(ValueError, match="query_vector"):
        search([], top_k=5)
    with pytest.raises(ValueError, match="top_k"):
        search([0.1, 0.2], top_k=0)

    search([0.1, 0.2], top_k=5, doc_id="doc-xyz")
    q_filter = fake_client.last_query_kwargs["query_filter"]
    assert q_filter is not None
    assert q_filter.must[0].key == "doc_id"
    assert q_filter.must[0].match.value == "doc-xyz"


def test_rerank_orders_by_score_and_handles_empty(monkeypatch):
    assert rerank("q", []) == []

    class FakeModel:
        def predict(self, pairs):
            return [0.1, 0.9, -0.5]

    monkeypatch.setattr("app.retrieval.reranker.get_reranker", lambda: FakeModel())
    chunks = [
        RetrievedChunk("c1", "d1", "a.txt", 1, "first", 0.5),
        RetrievedChunk("c2", "d1", "a.txt", 1, "second", 0.4),
        RetrievedChunk("c3", "d1", "a.txt", 1, "third", 0.6),
    ]
    top = rerank("q", chunks, top_k=2)
    assert [c.chunk_id for c in top] == ["c2", "c1"]
    assert top[0].score == 0.9
