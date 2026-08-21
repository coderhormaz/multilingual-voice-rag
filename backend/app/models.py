from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field, field_validator


class PipelineStage(StrEnum):
    LISTENING = "listening"
    TRANSCRIBING = "transcribing"
    RETRIEVING = "retrieving"
    GENERATING = "generating"
    VERIFYING = "verifying"
    COMPLETE = "complete"


class ChunkStrategy(StrEnum):
    NATIVE = "native"
    FIXED_128 = "fixed_128"
    FIXED_256 = "fixed_256"
    FIXED_512 = "fixed_512"
    SENTENCE_WINDOW = "sentence_window"
    SEMANTIC = "semantic"
    PARENT_CHILD = "parent_child"
    HYBRID = "hybrid"


class LatencyTrace(BaseModel):
    stt_finalize: float | None = None
    embedding: float = 0
    dense_retrieval: float = 0
    sparse_retrieval: float = 0
    fusion: float = 0
    generation: float = 0
    grounding_check: float = 0
    rag_total: float = 0
    total: float = 0


class Source(BaseModel):
    passage: str
    language: str
    retrieval_score: float = Field(ge=0)
    chunking_strategy: str
    passage_id: str
    query_id: int | None = None
    source_lang: str = "eng_Latn"
    target_lang: str = ""
    dense_rank: int | None = None
    sparse_rank: int | None = None
    parent_passage: str | None = None
    relevance: int | None = Field(
        default=None,
        description="Evaluation-only label; never embedded or included in searchable text.",
    )


class RagRequest(BaseModel):
    query: str = Field(min_length=2, max_length=1000)
    language: str | None = Field(default=None, max_length=16)
    strategy: ChunkStrategy = ChunkStrategy.HYBRID
    inspector: bool = True
    stt_finalize_ms: float | None = Field(default=None, ge=0, le=30_000)

    @field_validator("query")
    @classmethod
    def clean_query(cls, value: str) -> str:
        return " ".join(value.split())


class RagResponse(BaseModel):
    answer: str
    language: str
    grounded: bool
    confidence: float = Field(ge=0, le=1)
    signal: Literal["found", "none"]
    reason: str | None = None
    sources: list[Source]
    latency: LatencyTrace
    trace_id: str
    states: list[PipelineStage]


class LabRequest(BaseModel):
    query: str = Field(min_length=2, max_length=1000)
    language: str | None = None
    strategies: list[ChunkStrategy] = Field(
        default_factory=lambda: [
            ChunkStrategy.NATIVE,
            ChunkStrategy.FIXED_128,
            ChunkStrategy.FIXED_256,
            ChunkStrategy.SEMANTIC,
            ChunkStrategy.PARENT_CHILD,
            ChunkStrategy.HYBRID,
        ]
    )


class LabStrategyResult(BaseModel):
    strategy: ChunkStrategy
    latency_ms: float
    results: list[Source]


class LabResponse(BaseModel):
    query: str
    trace_id: str
    strategies: list[LabStrategyResult]


class Readiness(BaseModel):
    status: Literal["ready", "unavailable"]
    retrieval: Literal["qdrant_local", "qdrant_remote", "unavailable"]
    embeddings: Literal["onnx_multilingual", "unavailable"]
    stt: Literal["configured", "missing_key"]
    generation: Literal["remote", "extractive"]
    details: list[str] = []
