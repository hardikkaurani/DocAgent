from typing import Literal

from pydantic import BaseModel, Field


class IngestResponse(BaseModel):
    doc_id: str
    filename: str
    num_pages: int
    num_chunks: int
    ocr_pages: list[int] = Field(default_factory=list)


class QueryRequest(BaseModel):
    question: str
    doc_id: str | None = None


class Citation(BaseModel):
    chunk_id: str
    doc_id: str
    filename: str
    page: int | None = None
    text: str
    score: float


class AnswerResponse(BaseModel):
    answer: str
    citations: list[Citation]
    grounded: bool = Field(
        description="False if the retrieved context did not support a confident answer"
    )


class ToolCallLog(BaseModel):
    tool: str
    input: dict
    output: str
    latency_ms: float


class AgentChatRequest(BaseModel):
    message: str
    doc_id: str | None = None


class AgentChatResponse(BaseModel):
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    tool_calls: list[ToolCallLog] = Field(default_factory=list)
    run_id: str


class HealthResponse(BaseModel):
    status: Literal["ok"]
    qdrant: bool
    ollama: bool
