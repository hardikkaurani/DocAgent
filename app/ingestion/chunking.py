"""Split loaded pages into overlapping chunks for embedding."""

from dataclasses import dataclass

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.ingestion.loaders import Page


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    page: int
    text: str


def chunk_pages(
    pages: list[Page],
    doc_id: str,
    chunk_size: int = 800,
    chunk_overlap: int = 120,
) -> list[Chunk]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks: list[Chunk] = []
    for page in pages:
        if not page.text.strip():
            continue
        for i, piece in enumerate(splitter.split_text(page.text)):
            chunks.append(
                Chunk(
                    chunk_id=f"{doc_id}_p{page.page_number}_c{i}",
                    doc_id=doc_id,
                    page=page.page_number,
                    text=piece,
                )
            )
    return chunks
