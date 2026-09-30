import pytest
from pydantic import ValidationError

from app.schemas import AnswerResponse, Citation


def test_answer_response_requires_grounded():
    with pytest.raises(ValidationError):
        AnswerResponse(answer="hi", citations=[])


def test_answer_response_valid():
    resp = AnswerResponse(
        answer="The invoice total is $500 [doc1_p1_c0].",
        citations=[
            Citation(
                chunk_id="doc1_p1_c0",
                doc_id="doc1",
                filename="invoice.pdf",
                page=1,
                text="Total: $500",
                score=0.87,
            )
        ],
        grounded=True,
    )
    assert resp.grounded is True
    assert resp.citations[0].chunk_id == "doc1_p1_c0"
