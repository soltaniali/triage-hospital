"""Pydantic v2 request models."""

from pydantic import BaseModel, Field


class TicketRequest(BaseModel):
    """Incoming triage request."""

    ticket_id: str = Field(..., min_length=1, max_length=256, description="Unique ticket identifier")
    text: str = Field(..., min_length=1, description="Raw support conversation text")
