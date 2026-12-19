from types import SimpleNamespace

from app.api.routes_agent import _extract_citations, _extract_retrieved_evidence
from app.generation.qa_chain import answer_question
from app.retrieval.retriever import RetrievedChunk
from app.schemas import ToolCallLog

SAMPLE_TOOL_OUTPUT = (
    "[doc1_p1_c0] doc_id=doc1 file=annual report 2024.pdf page=1 score=0.842\n"
    "Revenue grew 12% year over year.\n\n"
    "---\n\n"
    "[doc1_p2_c1] doc_id=doc1 file=annual report 2024.pdf page=2 score=-0.611\n"
    "Operating costs were flat."
)


def _tool_call(output: str) -> ToolCallLog:
    return ToolCallLog(
        tool="retrieve_documents", input={"query": "revenue"}, output=output, latency_ms=1.0
    )


def test_extract_citations_handles_filenames_with_spaces():
    citations = _extract_citations(
        "Revenue grew 12% [doc1_p1_c0].", [_tool_call(SAMPLE_TOOL_OUTPUT)]
    )
    assert len(citations) == 1
    assert citations[0].filename == "annual report 2024.pdf"
    assert citations[0].page == 1
    assert citations[0].score == 0.842


def test_extract_citations_handles_special_chars_negative_score_and_none_page():
    output = (
        "[doc2_p1_c0] doc_id=doc2 file=Q4 (Final) [v2] & Notes.md page=None score=-1.250\n"
        "Summary text."
    )
    citations = _extract_citations("See [doc2_p1_c0].", [_tool_call(output)])
    assert len(citations) == 1
    assert citations[0].filename == "Q4 (Final) [v2] & Notes.md"
    assert citations[0].page is None
    assert citations[0].score == -1.25


def test_extract_citations_does_not_fallback_to_all_retrieved_when_uncited():
    tool_calls = [_tool_call(SAMPLE_TOOL_OUTPUT)]
    citations = _extract_citations("Revenue grew and costs stayed flat.", tool_calls)
    assert citations == []

    retrieved = _extract_retrieved_evidence(tool_calls)
    assert set(retrieved.keys()) == {"doc1_p1_c0", "doc1_p2_c1"}


def test_extract_citations_ignores_unknown_and_malformed_citations():
    output = _tool_call(SAMPLE_TOOL_OUTPUT)
    citations = _extract_citations(
        "Claim [unknown_id] and [1] and [bad id] and [doc1_p2_c1] and [doc1_p2_c1].",
        [output],
    )
    assert [c.chunk_id for c in citations] == ["doc1_p2_c1"]


def test_extract_citations_ignores_non_retrieval_tool_calls():
    calc_call = ToolCallLog(
        tool="calculator", input={"expression": "1+1"}, output="2", latency_ms=1.0
    )
    assert _extract_citations("The answer is 2.", [calc_call]) == []


def test_extract_citations_handles_multiple_retrieval_tool_calls():
    call1 = _tool_call("[doc1_p1_c0] doc_id=doc1 file=a.pdf page=1 score=0.900\nFirst fact.")
    call2 = _tool_call(
        "[doc2_p3_c2] doc_id=doc2 file=b.pdf page=3 score=0.800\nSecond fact.\n\n---\n\n"
        "[doc2_p4_c0] doc_id=doc2 file=b.pdf page=4 score=0.700\nUncited fact."
    )
    citations = _extract_citations("Combined [doc1_p1_c0] and [doc2_p3_c2].", [call1, call2])
    assert [c.chunk_id for c in citations] == ["doc1_p1_c0", "doc2_p3_c2"]
    retrieved = _extract_retrieved_evidence([call1, call2])
    assert set(retrieved.keys()) == {"doc1_p1_c0", "doc2_p3_c2", "doc2_p4_c0"}


def test_qa_chain_filters_unknown_citations_and_repairs_json(monkeypatch):
    responses = iter(
        [
            SimpleNamespace(content="not valid json"),
            SimpleNamespace(
                content='{"answer": "Revenue grew.", "citation_chunk_ids": ["c1", "c1", "fake"], "grounded": true}'
            ),
        ]
    )

    class FakeLLM:
        def invoke(self, _messages):
            return next(responses)

    monkeypatch.setattr("app.generation.qa_chain.get_llm", lambda json_mode=True: FakeLLM())
    chunks = [
        RetrievedChunk(
            chunk_id="c1",
            doc_id="d1",
            filename="report.pdf",
            page=1,
            text="Revenue grew.",
            score=0.9,
        )
    ]
    res = answer_question("How was revenue?", chunks)
    assert res.grounded is True
    assert [c.chunk_id for c in res.citations] == ["c1"]


def test_qa_chain_marks_ungrounded_when_only_unknown_citations_returned(monkeypatch):
    class FakeLLM:
        def invoke(self, _messages):
            return SimpleNamespace(
                content='{"answer": "Claim.", "citation_chunk_ids": ["fabricated_id"], "grounded": true}'
            )

    monkeypatch.setattr("app.generation.qa_chain.get_llm", lambda json_mode=True: FakeLLM())
    chunks = [
        RetrievedChunk(
            chunk_id="c1", doc_id="d1", filename="report.pdf", page=1, text="Context.", score=0.9
        )
    ]
    res = answer_question("Question?", chunks)
    assert res.citations == []
    assert res.grounded is False
