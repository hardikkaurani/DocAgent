from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    ollama_base_url: str = "http://localhost:11434"
    ollama_llm_model: str = "llama3.1"
    ollama_embed_model: str = "nomic-embed-text"

    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "docagent_chunks"

    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    top_k_retrieve: int = 20
    top_k_rerank: int = 5

    tavily_api_key: str = ""

    langchain_api_key: str = ""
    langchain_project: str = "docagent"

    upload_dir: str = "./data/uploads"
    runs_dir: str = "./runs"

    max_upload_size_bytes: int = 25 * 1024 * 1024  # 25 MiB
    max_pdf_pages: int = 200
    max_image_pixels: int = 40_000_000  # 40 MP
    ocr_dpi: int = 200


@lru_cache
def get_settings() -> Settings:
    return Settings()
