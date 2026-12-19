import logging

from fastapi import APIRouter, HTTPException
from starlette.concurrency import run_in_threadpool

from app.generation.qa_chain import answer_question
from app.retrieval.reranker import rerank
from app.retrieval.retriever import retrieve
from app.schemas import AnswerResponse, QueryRequest
from app.tracing.tracer import RunTracer

logger = logging.getLogger(__name__)
router = APIRouter()


def _execute_query(request: QueryRequest, tracer: RunTracer) -> AnswerResponse:
    retrieved = retrieve(request.question, doc_id=request.doc_id)
    tracer.log_event("retrieve", {"num_chunks": len(retrieved)})

    top_chunks = rerank(request.question, retrieved)
    tracer.log_event("rerank", {"kept": [c.chunk_id for c in top_chunks]})

    result = answer_question(request.question, top_chunks)
    tracer.finish(result.model_dump())
    return result


@router.post("/query", response_model=AnswerResponse)
async def query(request: QueryRequest) -> AnswerResponse:
    tracer = RunTracer("query", request.model_dump())
    try:
        return await run_in_threadpool(_execute_query, request, tracer)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Query failed")
        raise HTTPException(status_code=500, detail="Query processing failed") from exc
