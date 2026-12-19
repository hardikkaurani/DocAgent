from dataclasses import dataclass

from app.config import get_settings
from app.vectorstore.embeddings import embed_query
from app.vectorstore.qdrant_store import search


@dataclass
class RetrievedChunk:
    chunk_id: str
    doc_id: str
    filename: str
    page: int | None
    text: str
    score: float


def retrieve(
    question: str, doc_id: str | None = None, top_k: int | None = None
) -> list[RetrievedChunk]:
    settings = get_settings()
    top_k = top_k or settings.top_k_retrieve
    vector = embed_query(question)
    points = search(vector, top_k=top_k, doc_id=doc_id)
    return [
        RetrievedChunk(
            chunk_id=p.payload["chunk_id"],
            doc_id=p.payload["doc_id"],
            filename=p.payload["filename"],
            page=p.payload.get("page"),
            text=p.payload["text"],
            score=p.score,
        )
        for p in points
        if p.payload
    ]
