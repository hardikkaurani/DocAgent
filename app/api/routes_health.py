import httpx
from fastapi import APIRouter

from app.config import get_settings
from app.schemas import HealthResponse
from app.vectorstore.qdrant_store import get_client

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    qdrant_ok = False
    try:
        get_client().get_collections()
        qdrant_ok = True
    except Exception:
        pass

    ollama_ok = False
    try:
        settings = get_settings()
        resp = httpx.get(f"{settings.ollama_base_url}/api/tags", timeout=2.0)
        ollama_ok = resp.status_code == 200
    except Exception:
        pass

    return HealthResponse(status="ok", qdrant=qdrant_ok, ollama=ollama_ok)
