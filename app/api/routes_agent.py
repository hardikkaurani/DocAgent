import re

from fastapi import APIRouter

from app.agent.graph import run_agent
from app.schemas import AgentChatRequest, AgentChatResponse, Citation
from app.tracing.tracer import RunTracer

router = APIRouter()

_CHUNK_BLOCK_RE = re.compile(
    r"\[(?P<chunk_id>[^\]]+)\]\s*doc_id=(?P<doc_id>\S+)\s*file=(?P<file>.+?)\s*"
    r"page=(?P<page>\d+)\s*score=(?P<score>[\d.]+)\n(?P<text>.*?)(?=\n---|\Z)",
    re.DOTALL,
)
_CITED_ID_RE = re.compile(r"\[([\w.\-]+)\]")


def _extract_citations(answer_text: str, tool_calls) -> list[Citation]:
    chunk_metadata: dict[str, Citation] = {}
    for call in tool_calls:
        if call.tool != "retrieve_documents":
            continue
        for match in _CHUNK_BLOCK_RE.finditer(call.output):
            chunk_metadata[match["chunk_id"]] = Citation(
                chunk_id=match["chunk_id"],
                doc_id=match["doc_id"],
                filename=match["file"],
                page=int(match["page"]),
                text=match["text"].strip(),
                score=float(match["score"]),
            )

    cited_ids = [cid for cid in _CITED_ID_RE.findall(answer_text) if cid in chunk_metadata]
    if cited_ids:
        return [chunk_metadata[cid] for cid in dict.fromkeys(cited_ids)]
    return list(chunk_metadata.values())


@router.post("/agent/chat", response_model=AgentChatResponse)
async def agent_chat(request: AgentChatRequest) -> AgentChatResponse:
    tracer = RunTracer("agent_chat", request.model_dump())

    answer_text, tool_calls = run_agent(request.message)
    tracer.log_event("tool_calls", {"count": len(tool_calls), "tools": [t.tool for t in tool_calls]})

    citations = _extract_citations(answer_text, tool_calls)

    response = AgentChatResponse(
        answer=answer_text,
        citations=citations,
        tool_calls=tool_calls,
        run_id=tracer.run_id,
    )
    tracer.finish(response.model_dump())
    return response
