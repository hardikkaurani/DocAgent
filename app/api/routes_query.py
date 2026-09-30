from fastapi import APIRouter

from app.generation.qa_chain import answer_question
from app.retrieval.reranker import rerank
from app.retrieval.retriever import retrieve
from app.schemas import AnswerResponse, QueryRequest
from app.tracing.tracer import RunTracer

router = APIRouter()


@router.post("/query", response_model=AnswerResponse)
async def query(request: QueryRequest) -> AnswerResponse:
    tracer = RunTracer("query", request.model_dump())

    retrieved = retrieve(request.question, doc_id=request.doc_id)
    tracer.log_event("retrieve", {"num_chunks": len(retrieved)})

    top_chunks = rerank(request.question, retrieved)
    tracer.log_event("rerank", {"kept": [c.chunk_id for c in top_chunks]})

    result = answer_question(request.question, top_chunks)
    tracer.finish(result.model_dump())
    return result
