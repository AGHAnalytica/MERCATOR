"""OpenAI model identifiers, concurrency limits, and retry policy parameters."""

from typing import Literal

from pydantic import BaseModel, Field

ReasoningEffortLevel = Literal["minimal", "low", "medium", "high"]


class ModelsHyperparams(BaseModel):
    """LLM and embedding model names alongside concurrency and exponential-backoff
    bounds.
    """

    llm: str
    embedding: str
    embedding_batch_size: int = 100
    max_article_chars: int = Field(default=12_000, ge=500)
    reasoning_effort: ReasoningEffortLevel | None = "low"
    severity_model: str
    max_workers: int = 2
    request_delay: float = 0.2
    retry_attempts: int = 12
    retry_min_wait: float = 4.0
    retry_max_wait: float = 60.0
