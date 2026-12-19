import logging
import re
import uuid
from pathlib import Path

from fastapi import APIRouter, HTTPException, UploadFile
from starlette.concurrency import run_in_threadpool

from app.config import get_settings
from app.ingestion.chunking import chunk_pages
from app.ingestion.loaders import DocumentValidationError, load_document
from app.schemas import IngestResponse
from app.vectorstore.embeddings import embed_texts
from app.vectorstore.qdrant_store import upsert_chunks

logger = logging.getLogger(__name__)
router = APIRouter()

ALLOWED_SUFFIXES = {".pdf", ".png", ".jpg", ".jpeg", ".tiff", ".bmp", ".txt", ".md"}
_UPLOAD_READ_CHUNK_SIZE = 64 * 1024  # 64 KiB
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]+")


def _sanitize_filename(raw_filename: str | None, fallback: str) -> str:
    if not raw_filename:
        return fallback
    # Strip any directory components (both POSIX and Windows separators)
    basename = raw_filename.replace("\\", "/").split("/")[-1]
    cleaned = _CONTROL_CHARS_RE.sub(" ", basename).strip()
    if not cleaned or cleaned in {".", ".."}:
        return fallback
    return cleaned[:255]


def _ingest_sync(dest: Path, doc_id: str, safe_filename: str) -> IngestResponse:
    pages = load_document(str(dest))
    chunks = chunk_pages(pages, doc_id=doc_id)
    if chunks:
        vectors = embed_texts([c.text for c in chunks])
        upsert_chunks(chunks, vectors, filename=safe_filename)

    return IngestResponse(
        doc_id=doc_id,
        filename=safe_filename,
        num_pages=len(pages),
        num_chunks=len(chunks),
        ocr_pages=[p.page_number for p in pages if p.ocr],
    )


@router.post("/ingest", response_model=IngestResponse)
async def ingest_document(file: UploadFile) -> IngestResponse:
    raw_name = file.filename or ""
    suffix = Path(raw_name.replace("\\", "/").split("/")[-1]).suffix.lower()
    if suffix not in ALLOWED_SUFFIXES:
        raise HTTPException(status_code=400, detail=f"Unsupported file type: {suffix or 'none'}")

    settings = get_settings()
    upload_dir = Path(settings.upload_dir).resolve()
    upload_dir.mkdir(parents=True, exist_ok=True)

    doc_id = str(uuid.uuid4())
    dest = (upload_dir / f"{doc_id}{suffix}").resolve()
    if dest.parent != upload_dir:
        raise HTTPException(status_code=400, detail="Invalid upload destination")

    safe_filename = _sanitize_filename(file.filename, fallback=dest.name)
    max_bytes = settings.max_upload_size_bytes
    total_bytes = 0

    try:
        with dest.open("wb") as out:
            while True:
                chunk = await file.read(_UPLOAD_READ_CHUNK_SIZE)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > max_bytes:
                    raise HTTPException(
                        status_code=413,
                        detail=f"File exceeds maximum allowed size of {max_bytes} bytes",
                    )
                out.write(chunk)

        if total_bytes == 0:
            raise HTTPException(status_code=400, detail="Uploaded file is empty")

        return await run_in_threadpool(_ingest_sync, dest, doc_id, safe_filename)
    except HTTPException:
        dest.unlink(missing_ok=True)
        raise
    except DocumentValidationError as exc:
        dest.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        dest.unlink(missing_ok=True)
        logger.exception("Failed to ingest document %s", doc_id)
        raise HTTPException(status_code=500, detail="Failed to ingest document") from exc
    finally:
        await file.close()
