"""LangGraph StateGraph for the triage pipeline.

Flow:
    START → validate_input → optimize_context → check_cache
                                                    ├── cache-hit → build_response → END
                                                    └── cache-miss → classify → safety_check
                                                                       → store_cache → build_response → END

Dependencies are stored directly in the TriageState under a "_runtime" key.
This avoids issues with RunnableConfig context passing across async boundaries.
"""

from __future__ import annotations

import time
from typing import Literal, Any

from langgraph.graph import StateGraph, START, END

from app.core.config import get_settings
from app.core.exceptions import (
    InvalidTicketError,
    LLMProviderError,
    SafetyViolationError,
    StructuredOutputFailure,
    TriageEngineError,
)
from app.core.logging import get_logger
from app.graph.state import TriageState
from app.models.response_models import TicketAnalysis, TicketResponse
from app.schemas.llm_tools import ClassifyTicketTool, ExtractEntitiesTool, GenerateResponseTool

logger = get_logger(__name__)
settings = get_settings()


# =============================================================================
# Graph nodes — each receives state, reads dependencies from state["_runtime"]
# =============================================================================

async def _validate_input(state: TriageState) -> dict:
    """Validate ticket_id and raw_text are non-empty."""
    ticket_id: str = state.get("ticket_id", "")
    raw_text: str = state.get("raw_text", "")

    if not raw_text or not raw_text.strip():
        raise InvalidTicketError("Empty ticket content")

    if not ticket_id or not ticket_id.strip():
        raise InvalidTicketError("Empty ticket_id")

    return {
        "input_chars": len(raw_text),
        "tokens_used": 0,
    }


async def _optimize_context(state: TriageState) -> dict:
    """Run context optimization to reduce tokens, then validate size."""
    rt = state["_runtime"]
    raw_text: str = state["raw_text"]
    optimizer = rt["optimizer"]
    enhanced_optimizer = rt["enhanced_optimizer"]

    max_input = settings.CONTEXT_MAX_CHARS * 10
    if len(raw_text) > max_input:
        raise InvalidTicketError(f"Ticket too large: {len(raw_text)} chars (max {max_input})")

    try:
        optimized = optimizer.optimize(raw_text)
        optimized = enhanced_optimizer.optimize(optimized)
    except Exception as exc:
        raise TriageEngineError(f"Context optimization failed: {exc}") from exc

    logger.info(
        "Context optimized: %d -> %d chars (%.1f%% reduction)",
        len(raw_text), len(optimized),
        (1 - len(optimized) / max(len(raw_text), 1)) * 100,
    )

    return {
        "optimized_text": optimized,
        "optimized_chars": len(optimized),
    }


async def _check_cache(state: TriageState) -> dict:
    """Check hierarchical semantic cache (L1 exact + L2 semantic)."""
    rt = state["_runtime"]
    optimized: str = state["optimized_text"]
    ticket_id: str = state["ticket_id"]
    cache = rt["cache"]

    try:
        cached = await cache.get_cached_analysis(optimized)
    except Exception as exc:
        logger.warning("Cache lookup failed (non-fatal): %s", exc)
        return {"cache_hit": False}

    if cached is not None:
        analysis_obj, similarity_score = cached
        logger.info("Cache HIT for ticket %s (similarity=%.4f)", ticket_id, similarity_score)
        return {
            "cache_hit": True,
            "similarity_score": similarity_score,
            "analysis": analysis_obj.model_dump(),
        }

    return {"cache_hit": False}


async def _classify(state: TriageState) -> dict:
    """Run LLM tool-call classification via LangChain bind_tools."""
    rt = state["_runtime"]
    ticket_id: str = state["ticket_id"]
    optimized: str = state["optimized_text"]
    classifier = rt["classifier"]

    try:
        classification, entities, gen_response = await classifier.classify(
            ticket_text=optimized,
            ticket_id=ticket_id,
        )
    except StructuredOutputFailure:
        logger.error("LLM failed to produce valid output after all retries")
        raise
    except LLMProviderError:
        logger.error("LLM provider error during classification")
        raise
    except Exception as exc:
        logger.exception("Unexpected error during LLM classification")
        raise TriageEngineError(f"LLM classification failed: {exc}") from exc

    analysis = TicketAnalysis(
        department=classification.category,
        en_summary=classification.en_summary,
        urgency_level=classification.priority,
        detected_bugs=entities.detected_bugs,
    )

    tokens_used = getattr(classifier, "last_token_usage", 0)

    logger.info(
        "Classification complete: ticket=%s category=%s priority=%d confidence=%.2f",
        ticket_id, classification.category,
        classification.priority, classification.confidence,
    )

    return {
        "classification": classification,
        "entities": entities,
        "response": gen_response,
        "analysis": analysis.model_dump(),
        "tokens_used": tokens_used,
    }


async def _safety_check(state: TriageState) -> dict:
    """Run safety guardrails on the generated response text."""
    rt = state["_runtime"]
    gen_response: GenerateResponseTool | None = state.get("response")
    raw_text: str = state["raw_text"]
    safety_service = rt["safety_service"]

    if gen_response is None:
        return {"safety_safe": True, "safety_violations": []}

    try:
        safety_report = await safety_service.check_output(
            output_text=gen_response.response_text,
            input_text=raw_text,
        )
    except Exception as exc:
        logger.warning("Safety check failed (non-fatal): %s", exc)
        return {"safety_safe": True, "safety_violations": []}

    violations_list = [v.violation_type for v in safety_report.violations]

    if not safety_report.safe:
        corrected_text = safety_report.corrected_output
        if safety_report.recommended_action == "regenerate":
            corrected_text = settings.SAFETY_FALLBACK_RESPONSE

        requires_escalation = gen_response.requires_escalation
        if safety_report.recommended_action == "escalate":
            requires_escalation = True

        try:
            gen_response = GenerateResponseTool(
                response_text=corrected_text,
                tone=gen_response.tone,
                requires_escalation=requires_escalation,
            )
        except Exception:
            gen_response = GenerateResponseTool(
                response_text=settings.SAFETY_FALLBACK_RESPONSE,
                tone="professional",
                requires_escalation=True,
            )

        logger.warning(
            "Safety violation in response: action=%s types=%s",
            safety_report.recommended_action,
            violations_list,
        )
        if settings.SAFETY_STRICT_MODE:
            safety_service.raise_if_unsafe(safety_report)

    return {
        "safety_safe": safety_report.safe,
        "safety_violations": violations_list,
        "response": gen_response,
    }


async def _store_cache(state: TriageState) -> dict:
    """Store triage result in the hierarchical semantic cache (non-blocking)."""
    rt = state["_runtime"]
    analysis_dict: dict | None = state.get("analysis")
    ticket_id: str = state["ticket_id"]
    optimized: str = state["optimized_text"]
    cache = rt["cache"]

    if analysis_dict is None:
        return {}

    try:
        analysis = TicketAnalysis(**analysis_dict)
        await cache.store_analysis(
            ticket_id=ticket_id,
            ticket_text=optimized,
            analysis=analysis,
        )
    except Exception as exc:
        logger.warning("Failed to store in cache (non-fatal): %s", exc)

    return {}


async def _build_response(state: TriageState) -> dict:
    """Assemble the final TicketResponse from accumulated state."""
    rt = state["_runtime"]
    analysis_dict: dict | None = state.get("analysis")
    if analysis_dict is None:
        raise TriageEngineError("No analysis available to build response")

    start_time = rt.get("start_time") or time.monotonic()
    analysis = TicketAnalysis(**analysis_dict)
    cache_hit: bool = state.get("cache_hit", False)
    elapsed_ms = int((time.monotonic() - start_time) * 1000)

    result = TicketResponse(
        ticket_id=state["ticket_id"],
        analysis=analysis,
        cached=cache_hit,
        similarity_score=state.get("similarity_score") if cache_hit else None,
        provider_used="cache" if cache_hit else settings.LLM_MODEL,
        input_chars=state.get("input_chars", 0),
        optimized_chars=state.get("optimized_chars", 0),
        processing_time_ms=elapsed_ms,
        tokens_used=state.get("tokens_used", 0),
    )

    logger.info(
        "Triage complete: ticket=%s cached=%s department=%s elapsed=%dms",
        state["ticket_id"], cache_hit,
        analysis.department, elapsed_ms,
    )

    return {"result": result.model_dump()}


# =============================================================================
# Conditional edge: route after cache check
# =============================================================================

def _route_after_cache(state: TriageState) -> Literal["_classify", "_build_response"]:
    """If cache hit, skip LLM and go directly to build_response."""
    if state.get("cache_hit"):
        return "_build_response"
    return "_classify"


# =============================================================================
# Graph builder
# =============================================================================

def build_triage_graph() -> StateGraph:
    """Construct and compile the full triage StateGraph.

    Dependencies are passed in the initial state under the "_runtime" key.
    """
    graph = StateGraph(TriageState)

    graph.add_node("_validate_input", _validate_input)
    graph.add_node("_optimize_context", _optimize_context)
    graph.add_node("_check_cache", _check_cache)
    graph.add_node("_classify", _classify)
    graph.add_node("_safety_check", _safety_check)
    graph.add_node("_store_cache", _store_cache)
    graph.add_node("_build_response", _build_response)

    graph.add_edge(START, "_validate_input")
    graph.add_edge("_validate_input", "_optimize_context")
    graph.add_edge("_optimize_context", "_check_cache")

    graph.add_conditional_edges(
        "_check_cache",
        _route_after_cache,
        {"_classify": "_classify", "_build_response": "_build_response"},
    )

    graph.add_edge("_classify", "_safety_check")
    graph.add_edge("_safety_check", "_store_cache")
    graph.add_edge("_store_cache", "_build_response")
    graph.add_edge("_build_response", END)

    return graph.compile()


_triage_graph: StateGraph | None = None


def get_triage_graph() -> StateGraph:
    """Return the cached singleton compiled triage graph."""
    global _triage_graph
    if _triage_graph is None:
        _triage_graph = build_triage_graph()
    return _triage_graph
