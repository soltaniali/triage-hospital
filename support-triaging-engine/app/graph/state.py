"""LangGraph state definition for the triage pipeline.

Defines the TriageState TypedDict that flows through all graph nodes.
"""

from __future__ import annotations

from typing import Any, Optional

from typing_extensions import TypedDict

from app.schemas.llm_tools import ClassifyTicketTool, ExtractEntitiesTool, GenerateResponseTool


class TriageState(TypedDict, total=False):
    """State flowing through the triage StateGraph.

    Each node reads from and writes to this shared state dictionary.
    LangGraph merges partial returns into the accumulating state.

    The "_runtime" key carries dependency objects (classifier, cache, optimizer, etc.)
    that graph nodes need. It must be set by the caller before invoking the graph.
    """

    # === input ===
    ticket_id: str
    raw_text: str

    # === context optimization ===
    optimized_text: str
    input_chars: int
    optimized_chars: int

    # === cache ===
    cache_hit: bool
    similarity_score: Optional[float]

    # === LLM tool-call outputs ===
    classification: Optional[ClassifyTicketTool]
    entities: Optional[ExtractEntitiesTool]
    response: Optional[GenerateResponseTool]

    # === analysis ===
    analysis: Optional[dict]  # TicketAnalysis as dict for serialization

    # === safety ===
    safety_safe: bool
    safety_violations: list[str]

    # === result ===
    result: Optional[dict]  # TicketResponse as dict
    error: Optional[str]
    tokens_used: int

    # === runtime dependencies (not serialized, injected by caller) ===
    _runtime: dict[str, Any]
