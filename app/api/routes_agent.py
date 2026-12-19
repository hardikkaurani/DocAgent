import logging
import re

from fastapi import APIRouter, HTTPException
from starlette.concurrency import run_in_threadpool

from app.agent.graph import run_agent
from app.schemas import AgentChatRequest, AgentChatResponse, Citation
from app.tracing.tracer import RunTracer

logger = logging.getLogger(__name__)
router = APIRouter()

_CHUNK_BLOCK_RE = re.compile(
    r"\[(?P<chunk_id>[^\]\s]+)\]\s*doc_id=(?P<doc_id>\S+)\s*file=(?P<file>[^\n]+?)\s+"
    r"page=(?P<page>\d+|None)\s+score=(?P<score>[-+]?\d+(?:\.\d+)?)\n(?P<text>.*?)(?=\n\n---|\n---|\Z)",
    re.DOTALL,
)
_CITED_ID_RE = re.compile(r"\[([^\[\]\s]+)\]")


def _extract_retrieved_evidence(tool_calls) -> dict[str, Citation]:
    chunk_metadata: dict[str, Citation] = {}
    for call in tool_calls:
        if call.tool != "retrieve_documents":
            continue
        for match in _CHUNK_BLOCK_RE.finditer(call.output):
            page_raw = match["page"]
            chunk_metadata[match["chunk_id"]] = Citation(
                chunk_id=match["chunk_id"],
                doc_id=match["doc_id"],
                filename=match["file"].strip(),
                page=None if page_raw == "None" else int(page_raw),
                text=match["text"].strip(),
                score=float(match["score"]),
            )
    return chunk_metadata


def _extract_citations(answer_text: str, tool_calls) -> list[Citation]:
    chunk_metadata = _extract_retrieved_evidence(tool_calls)
    cited_ids = [cid for cid in _CITED_ID_RE.findall(answer_text) if cid in chunk_metadata]
    return [chunk_metadata[cid] for cid in dict.fromkeys(cited_ids)]


@router.post("/agent/chat", response_model=AgentChatResponse)
async def agent_chat(request: AgentChatRequest) -> AgentChatResponse:
    tracer = RunTracer("agent_chat", request.model_dump())

    try:
        answer_text, tool_calls = await run_in_threadpool(
            run_agent, request.message, request.doc_id
        )
    except Exception as exc:
        logger.exception("Agent chat failed")
        raise HTTPException(status_code=500, detail="Agent execution failed") from exc

    tracer.log_event(
        "tool_calls", {"count": len(tool_calls), "tools": [t.tool for t in tool_calls]}
    )

    retrieved_map = _extract_retrieved_evidence(tool_calls)
    citations = _extract_citations(answer_text, tool_calls)

    response = AgentChatResponse(
        answer=answer_text,
        citations=citations,
        retrieved_citations=list(retrieved_map.values()),
        tool_calls=tool_calls,
        run_id=tracer.run_id,
    )
    tracer.finish(response.model_dump())
    return response
