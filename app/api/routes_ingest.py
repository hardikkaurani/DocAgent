import uuid
from pathlib import Path

from fastapi import APIRouter, HTTPException, UploadFile

from app.config import get_settings
from app.ingestion.chunking import chunk_pages
from app.ingestion.loaders import load_document
from app.schemas import IngestResponse
from app.vectorstore.embeddings import embed_texts
from app.vectorstore.qdrant_store import upsert_chunks

router = APIRouter()

ALLOWED_SUFFIXES = {".pdf", ".png", ".jpg", ".jpeg", ".tiff", ".bmp", ".txt", ".md"}


@router.post("/ingest", response_model=IngestResponse)
async def ingest_document(file: UploadFile) -> IngestResponse:
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in ALLOWED_SUFFIXES:
        raise HTTPException(400, f"Unsupported file type: {suffix}")

    settings = get_settings()
    upload_dir = Path(settings.upload_dir)
    upload_dir.mkdir(parents=True, exist_ok=True)

    doc_id = str(uuid.uuid4())
    dest = upload_dir / f"{doc_id}{suffix}"
    dest.write_bytes(await file.read())

    pages = load_document(str(dest))
    chunks = chunk_pages(pages, doc_id=doc_id)
    if chunks:
        vectors = embed_texts([c.text for c in chunks])
        upsert_chunks(chunks, vectors, filename=file.filename or dest.name)

    return IngestResponse(
        doc_id=doc_id,
        filename=file.filename or dest.name,
        num_pages=len(pages),
        num_chunks=len(chunks),
        ocr_pages=[p.page_number for p in pages if p.ocr],
    )
