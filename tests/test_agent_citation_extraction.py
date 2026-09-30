from app.api.routes_agent import _extract_citations
from app.schemas import ToolCallLog

SAMPLE_TOOL_OUTPUT = (
    "[doc1_p1_c0] doc_id=doc1 file=annual report 2024.pdf page=1 score=0.842\n"
    "Revenue grew 12% year over year.\n\n"
    "---\n\n"
    "[doc1_p2_c1] doc_id=doc1 file=annual report 2024.pdf page=2 score=0.611\n"
    "Operating costs were flat."
)


def _tool_call(output: str) -> ToolCallLog:
    return ToolCallLog(tool="retrieve_documents", input={"query": "revenue"}, output=output, latency_ms=1.0)


def test_extract_citations_handles_filenames_with_spaces():
    citations = _extract_citations(
        "Revenue grew 12% [doc1_p1_c0].", [_tool_call(SAMPLE_TOOL_OUTPUT)]
    )
    assert len(citations) == 1
    assert citations[0].filename == "annual report 2024.pdf"
    assert citations[0].page == 1
    assert citations[0].score == 0.842


def test_extract_citations_falls_back_to_all_retrieved_when_uncited():
    citations = _extract_citations(
        "Revenue grew and costs stayed flat.", [_tool_call(SAMPLE_TOOL_OUTPUT)]
    )
    assert {c.chunk_id for c in citations} == {"doc1_p1_c0", "doc1_p2_c1"}


def test_extract_citations_ignores_non_retrieval_tool_calls():
    calc_call = ToolCallLog(tool="calculator", input={"expression": "1+1"}, output="2", latency_ms=1.0)
    assert _extract_citations("The answer is 2.", [calc_call]) == []
