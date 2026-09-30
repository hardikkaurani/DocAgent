"""Grounded generation: answer strictly from retrieved context, cite chunk ids,
validated against a Pydantic schema with one repair retry if the model's JSON
doesn't parse (Ollama's JSON mode is best-effort, not a guaranteed schema)."""

import json

from pydantic import BaseModel, ValidationError

from app.generation.llm import get_llm
from app.retrieval.retriever import RetrievedChunk
from app.schemas import AnswerResponse, Citation

SYSTEM_PROMPT = """You are a document question-answering assistant. Answer the \
user's question using ONLY the information in the provided context chunks. \
Each chunk has a chunk_id. If the context does not contain enough information \
to answer, set "grounded" to false and say so in "answer".

Respond with ONLY a JSON object of this exact shape, no other text:
{"answer": "<your answer>", "citation_chunk_ids": ["<chunk_id>", ...], "grounded": true|false}
"""


class _RawAnswer(BaseModel):
    answer: str
    citation_chunk_ids: list[str] = []
    grounded: bool = True


def _build_context(chunks: list[RetrievedChunk]) -> str:
    return "\n\n".join(f"[{c.chunk_id}] {c.text}" for c in chunks)


def _parse(raw_content: str) -> _RawAnswer:
    return _RawAnswer.model_validate(json.loads(raw_content))


def answer_question(question: str, chunks: list[RetrievedChunk]) -> AnswerResponse:
    if not chunks:
        return AnswerResponse(
            answer="I couldn't find any relevant content in the ingested documents.",
            citations=[],
            grounded=False,
        )

    llm = get_llm(json_mode=True)
    context = _build_context(chunks)
    messages = [
        ("system", SYSTEM_PROMPT),
        ("human", f"Context:\n{context}\n\nQuestion: {question}"),
    ]

    raw: _RawAnswer | None = None
    last_error: Exception | None = None
    for attempt in range(2):
        response = llm.invoke(messages)
        try:
            raw = _parse(response.content)
            break
        except (json.JSONDecodeError, ValidationError) as exc:
            last_error = exc
            messages.append(("assistant", response.content))
            messages.append(
                (
                    "human",
                    "That was not valid JSON matching the required schema. "
                    "Respond again with ONLY the JSON object.",
                )
            )

    if raw is None:
        return AnswerResponse(
            answer=f"Generation failed to produce valid structured output: {last_error}",
            citations=[],
            grounded=False,
        )

    by_id = {c.chunk_id: c for c in chunks}
    citations = [
        Citation(
            chunk_id=c.chunk_id,
            doc_id=c.doc_id,
            filename=c.filename,
            page=c.page,
            text=c.text,
            score=c.score,
        )
        for cid in raw.citation_chunk_ids
        if (c := by_id.get(cid)) is not None
    ]
    return AnswerResponse(answer=raw.answer, citations=citations, grounded=raw.grounded)
