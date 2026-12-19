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
    if vector_size <= 0:
        raise ValueError("vector_size must be positive")
    settings = get_settings()
    client = get_client()
    if client.collection_exists(settings.qdrant_collection):
        info = client.get_collection(settings.qdrant_collection)
        vectors_cfg = getattr(getattr(info, "config", None), "params", None)
        vectors = getattr(vectors_cfg, "vectors", None)
        existing_size = getattr(vectors, "size", None)
        if isinstance(existing_size, int) and existing_size != vector_size:
            raise ValueError(
                f"Vector dimension mismatch: collection expects {existing_size}, got {vector_size}"
            )
        return
    client.create_collection(
        collection_name=settings.qdrant_collection,
        vectors_config=qmodels.VectorParams(size=vector_size, distance=qmodels.Distance.COSINE),
    )


def upsert_chunks(
    chunks: list[Chunk],
    vectors: list[list[float]],
    filename: str,
) -> None:
    if len(chunks) != len(vectors):
        raise ValueError(
            f"Chunk count ({len(chunks)}) does not match vector count ({len(vectors)})"
        )
    if not chunks:
        return

    vector_size = len(vectors[0])
    if vector_size == 0:
        raise ValueError("Embedding vectors must be non-empty")
    for idx, vec in enumerate(vectors):
        if len(vec) != vector_size:
            raise ValueError(
                f"Vector dimension mismatch at index {idx}: expected {vector_size}, got {len(vec)}"
            )

    ensure_collection(vector_size=vector_size)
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
    if not query_vector:
        raise ValueError("query_vector must be non-empty")
    if top_k <= 0:
        raise ValueError("top_k must be positive")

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
