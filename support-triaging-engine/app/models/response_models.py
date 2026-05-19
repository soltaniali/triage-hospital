"""Pydantic v2 response and analysis models."""

from __future__ import annotations

from typing import List, Literal

from pydantic import BaseModel, Field, field_validator

ALLOWED_DEPARTMENTS = [
    "Technical and Bug",
    "Financial and Invoice",
    "Sales and Upgrade",
    "Complaints",
]


class TicketAnalysis(BaseModel):
    """Core triage analysis result — strictly validated."""

    department: str = Field(..., description="One of the allowed department categories")
    en_summary: str = Field(
        ...,
        min_length=1,
        max_length=500,
        description="English summary, max 2 sentences",
    )
    urgency_level: int = Field(..., ge=1, le=5, description="Urgency 1 (low) to 5 (critical)")
    detected_bugs: List[str] = Field(default_factory=list, description="Detected bug names or empty list")

    @field_validator("department")
    @classmethod
    def validate_department(cls, v: str) -> str:
        if v not in ALLOWED_DEPARTMENTS:
            raise ValueError(f"Invalid department '{v}'. Must be one of: {ALLOWED_DEPARTMENTS}")
        return v

    @field_validator("en_summary")
    @classmethod
    def validate_en_summary(cls, v: str) -> str:
        # Enforce at most 2 sentences
        sentences = [s.strip() for s in v.replace("!", ".").replace("?", ".").split(".") if s.strip()]
        if len(sentences) > 2:
            raise ValueError("en_summary must be at most 2 sentences")
        return v.strip()


class TicketResponse(BaseModel):
    """Full triage API response including metadata."""

    ticket_id: str
    analysis: TicketAnalysis
    cached: bool = False
    similarity_score: float | None = None
    provider_used: str = ""
    input_chars: int = 0
    optimized_chars: int = 0
    processing_time_ms: int = 0
    tokens_used: int = 0
