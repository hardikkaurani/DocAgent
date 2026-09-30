from app.ingestion.chunking import chunk_pages
from app.ingestion.loaders import Page


def test_chunk_pages_splits_and_ids_are_unique():
    pages = [
        Page(page_number=1, text="Sentence one. " * 50, ocr=False),
        Page(page_number=2, text="Sentence two. " * 50, ocr=False),
    ]
    chunks = chunk_pages(pages, doc_id="doc123", chunk_size=100, chunk_overlap=20)

    assert len(chunks) > 2
    ids = [c.chunk_id for c in chunks]
    assert len(ids) == len(set(ids))
    assert all(c.doc_id == "doc123" for c in chunks)
    assert {c.page for c in chunks} == {1, 2}


def test_chunk_pages_skips_empty_pages():
    pages = [Page(page_number=1, text="   ", ocr=False)]
    assert chunk_pages(pages, doc_id="doc123") == []
