from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field

LongMode = Literal["truncate", "chunk"]


class SummarizeRequest(BaseModel):
    text: str = Field(..., min_length=20, max_length=300_000, description="Plain-text legal document (UTF-8).")
    long_mode: LongMode = Field("truncate", description="What to do when the document exceeds BART's 1,024-token window.")
    guard: bool = Field(True, description="Remove summary sentences containing numbers not found in the source.")
    compression: Optional[float] = Field(None, ge=0.03, le=0.6, description="Target summary/source ratio. Omit for the adaptive default.")


class DryRunRequest(BaseModel):
    text: str = Field(..., min_length=20, max_length=300_000)
    steps: int = Field(8, ge=1, le=16)


class Grounding(BaseModel):
    num_score: float
    term_score: float
    n_numbers: int
    n_terms: int
    ungrounded_numbers: list[str]
    ungrounded_terms: list[str]


class SummarizeResponse(BaseModel):
    summary: str
    source_tokens: int
    summary_tokens: int
    compression: float
    route: str
    warning: Optional[str]
    dropped_sentences: list[str]
    grounding: Grounding
    guard_applied: bool
    model: str
    elapsed_ms: int
