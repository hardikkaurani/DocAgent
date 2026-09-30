import uuid
from functools import lru_cache

from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels

from app.config import get_settings
from app.ingestion.chunking import Chunk


@lru_cache
def get_client() -> QdrantClient:
    return QdrantClient(url=get_settings().qdrant_url)


def _point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))


def ensure_collection(vector_size: int) -> None:
    settings = get_settings()
    client = get_client()
    if client.collection_exists(settings.qdrant_collection):
        return
    client.create_collection(
        collection_name=settings.qdrant_collection,
        vectors_config=qmodels.VectorParams(
            size=vector_size, distance=qmodels.Distance.COSINE
        ),
    )


def upsert_chunks(
    chunks: list[Chunk],
    vectors: list[list[float]],
    filename: str,
) -> None:
    if not chunks:
        return
    ensure_collection(vector_size=len(vectors[0]))
    settings = get_settings()
    points = [
        qmodels.PointStruct(
            id=_point_id(chunk.chunk_id),
            vector=vector,
            payload={
                "chunk_id": chunk.chunk_id,
                "doc_id": chunk.doc_id,
                "filename": filename,
                "page": chunk.page,
                "text": chunk.text,
            },
        )
        for chunk, vector in zip(chunks, vectors)
    ]
    get_client().upsert(collection_name=settings.qdrant_collection, points=points)


def search(
    query_vector: list[float],
    top_k: int,
    doc_id: str | None = None,
) -> list[qmodels.ScoredPoint]:
    settings = get_settings()
    client = get_client()
    if not client.collection_exists(settings.qdrant_collection):
        return []
    query_filter = None
    if doc_id:
        query_filter = qmodels.Filter(
            must=[qmodels.FieldCondition(key="doc_id", match=qmodels.MatchValue(value=doc_id))]
        )
    result = client.query_points(
        collection_name=settings.qdrant_collection,
        query=query_vector,
        limit=top_k,
        query_filter=query_filter,
        with_payload=True,
    )
    return result.points
