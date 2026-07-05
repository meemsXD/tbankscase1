"""Internal contract with the ML service (gpt-oss-20b behind an OpenAI-compatible REST API).

The model is a black box behind this contract; swapping gpt-oss-20b for
gemma-2-9b must not change anything outside `app/ml/`.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class MLItem(BaseModel):
    item_id: str
    rank: int
    # [0..1]; preferred source is the RAG retrieval score, self-reported
    # LLM confidence is only a backup signal — see app/ml/confidence.py.
    confidence: float = Field(ge=0.0, le=1.0)
    reason: str | None = None


class MLResponse(BaseModel):
    surface: str
    items: list[MLItem]
    response_confidence: float | None = None  # aggregate confidence, optional
    latency_ms: float
    partial: bool  # True if the answer was cut by the soft timeout
