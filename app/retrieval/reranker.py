"""Cross-encoder reranking on top of the initial vector-similarity retrieval.

Uses a small HF sentence-transformers cross-encoder (not Ollama - Ollama has no
reranking model type). Runs on CPU; the model is tiny so this stays fast.
"""

from functools import lru_cache

from sentence_transformers import CrossEncoder

from app.config import get_settings
from app.retrieval.retriever import RetrievedChunk


@lru_cache
def get_reranker() -> CrossEncoder:
    return CrossEncoder(get_settings().reranker_model)


def rerank(
    question: str, chunks: list[RetrievedChunk], top_k: int | None = None
) -> list[RetrievedChunk]:
    if not chunks:
        return []
    top_k = top_k or get_settings().top_k_rerank
    model = get_reranker()
    pairs = [(question, c.text) for c in chunks]
    scores = model.predict(pairs)
    reranked = sorted(
        (
            RetrievedChunk(
                chunk_id=c.chunk_id,
                doc_id=c.doc_id,
                filename=c.filename,
                page=c.page,
                text=c.text,
                score=float(score),
            )
            for c, score in zip(chunks, scores)
        ),
        key=lambda c: c.score,
        reverse=True,
    )
    return reranked[:top_k]
