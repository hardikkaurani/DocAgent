from functools import lru_cache

from langchain_ollama import ChatOllama

from app.config import get_settings


@lru_cache
def get_llm(json_mode: bool = False, temperature: float = 0.0) -> ChatOllama:
    settings = get_settings()
    kwargs: dict = {
        "model": settings.ollama_llm_model,
        "base_url": settings.ollama_base_url,
        "temperature": temperature,
    }
    if json_mode:
        kwargs["format"] = "json"
    return ChatOllama(**kwargs)
