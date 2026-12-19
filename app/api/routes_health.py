import logging

import httpx
from fastapi import APIRouter
from qdrant_client.http.exceptions import UnexpectedResponse
from starlette.concurrency import run_in_threadpool

from app.config import get_settings
from app.schemas import HealthResponse
from app.vectorstore.qdrant_store import get_client

logger = logging.getLogger(__name__)
router = APIRouter()


@router.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    qdrant_ok = False
    try:
        await run_in_threadpool(lambda: get_client().get_collections())
        qdrant_ok = True
    except (UnexpectedResponse, httpx.HTTPError, OSError, RuntimeError, ValueError) as exc:
        logger.debug("Qdrant health check failed: %s", exc)

    ollama_ok = False
    try:
        settings = get_settings()
        async with httpx.AsyncClient(timeout=2.0) as client:
            resp = await client.get(f"{settings.ollama_base_url}/api/tags")
            ollama_ok = resp.status_code == 200
    except (httpx.HTTPError, OSError, ValueError) as exc:
        logger.debug("Ollama health check failed: %s", exc)

    return HealthResponse(status="ok", qdrant=qdrant_ok, ollama=ollama_ok)
