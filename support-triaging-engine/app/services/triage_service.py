"""Triage Service — orchestrates the full triage pipeline via LangGraph.

The pipeline is defined as a compiled LangGraph StateGraph.
Each node is a pure function operating on TriageState.

Flow:
  START → validate_input → optimize_context → check_cache
                                                  ├── cache-hit → build_response → END
                                                  └── cache-miss → classify → safety_check
                                                                     → store_cache → build_response → END
"""

from __future__ import annotations

import re
import time
from typing import Optional

from app.core.config import get_settings
from app.core.exceptions import (
    CacheError,
    EmbeddingError,
    InvalidTicketError,
    LLMProviderError,
    SafetyViolationError,
    StructuredOutputFailure,
    TriageEngineError,
    VectorStoreError,
)
from app.core.logging import get_logger
from app.graph.state import TriageState
from app.graph.triage_graph import get_triage_graph
from app.models.response_models import TicketAnalysis, TicketResponse
from app.services.cache_service import SemanticCache
from app.services.classifier_service import ClassifierService
from app.services.context_optimizer import ContextOptimizer
from app.services.enhanced_context_optimizer import EnhancedContextOptimizer
from app.services.safety_service import SafetyService

logger = get_logger(__name__)
settings = get_settings()


class TriageService:
    """Orchestrates the full triage pipeline via a compiled LangGraph StateGraph.

    Dependencies (classifier, cache, optimizer, safety) are passed as runtime
    config via LangGraph's configurable mechanism, keeping nodes pure.
    """

    def __init__(
        self,
        context_optimizer: ContextOptimizer,
        cache: SemanticCache,
        safety_service: SafetyService | None = None,
        classifier_service: ClassifierService | None = None,
    ):
        self._classifier = classifier_service or ClassifierService()
        self._cache = cache
        self._optimizer = context_optimizer
        self._enhanced_optimizer = EnhancedContextOptimizer()
        self._safety = safety_service or SafetyService()
        self._graph = get_triage_graph()

    @staticmethod
    def _safe_summary(_: str) -> str:
        """Return a non-hallucinated, schema-safe summary."""
        return "User reported a support issue."

    @staticmethod
    def _extract_detected_bugs(text: str) -> list[str]:
        """Extract common error codes/exceptions without adding new facts."""
        patterns = [
            r"\b[A-Za-z]+Exception\b",
            r"\bERR-\d+\b",
            r"\b[A-Z]{2,}-\d+\b",
        ]
        found: set[str] = set()
        for pattern in patterns:
            for match in re.findall(pattern, text or ""):
                found.add(match)
        return sorted(found)

    def _build_fallback_analysis(self, raw_text: str) -> TicketAnalysis:
        """Deterministic, non-hallucinated analysis from keywords."""
        text = (raw_text or "").lower()

        if any(k in text for k in ["invoice", "bill", "payment", "refund", "charge", "فاکتور", "پرداخت", "مالی"]):
            dept = "مالی و فاکتور"
        elif any(k in text for k in ["upgrade", "pricing", "plan", "purchase", "خرید", "ارتقا", "فروش", "قیمت"]):
            dept = "فروش و ارتقا"
        elif any(k in text for k in ["complaint", "angry", "bad service", "شکایت", "نارضایتی"]):
            dept = "شکایات"
        else:
            dept = "فنی و باگ"

        if any(k in text for k in ["outage", "down", "critical", "قطع", "از کار افتاده", "فوری", "urgent", "asap"]):
            urgency = 5
        elif any(k in text for k in ["crash", "exception", "error", "fail", "خراب", "خطا", "ارور"]):
            urgency = 4
        else:
            urgency = 2

        summary = self._safe_summary(raw_text)
        bugs = self._extract_detected_bugs(raw_text)

        return TicketAnalysis(
            department=dept,
            en_summary=summary,
            urgency_level=urgency,
            detected_bugs=bugs,
        )

    def _apply_no_hallucination_guard(self, analysis: TicketAnalysis) -> TicketAnalysis:
        """Override summary to avoid unsupported claims when guard is enabled."""
        if not settings.NO_HALLUCINATION_GUARD:
            return analysis
        return analysis.model_copy(update={"en_summary": self._safe_summary("")})

    def _build_fallback_response(
        self,
        ticket_id: str,
        raw_text: str,
        start_time: float,
    ) -> TicketResponse:
        """Always return a valid structured response with safe defaults."""
        try:
            optimized = self._optimizer.optimize(raw_text)
            optimized = self._enhanced_optimizer.optimize(optimized)
        except Exception:
            optimized = raw_text.strip() if raw_text else ""

        analysis = self._build_fallback_analysis(raw_text)
        analysis = self._apply_no_hallucination_guard(analysis)

        elapsed_ms = int((time.monotonic() - start_time) * 1000)
        return TicketResponse(
            ticket_id=ticket_id,
            analysis=analysis,
            cached=False,
            similarity_score=None,
            provider_used="fallback",
            input_chars=len(raw_text),
            optimized_chars=len(optimized),
            processing_time_ms=elapsed_ms,
            tokens_used=0,
        )

    async def triage(self, ticket_id: str, raw_text: str) -> TicketResponse:
        """Execute the full triage pipeline via the compiled LangGraph.

        Builds the initial state, invokes the graph with runtime dependencies,
        and extracts the final TicketResponse from the state.
        """
        start_time = time.monotonic()

        initial_state: TriageState = {
            "ticket_id": ticket_id,
            "raw_text": raw_text,
            "input_chars": len(raw_text),
            "tokens_used": 0,
            "_runtime": {
                "classifier": self._classifier,
                "cache": self._cache,
                "optimizer": self._optimizer,
                "enhanced_optimizer": self._enhanced_optimizer,
                "safety_service": self._safety,
                "start_time": start_time,
            },
        }

        try:
            final_state = await self._graph.ainvoke(initial_state)
        except InvalidTicketError:
            raise
        except (StructuredOutputFailure, LLMProviderError, SafetyViolationError, TriageEngineError) as exc:
            if settings.OUTPUT_GUARANTEE_STRICT or settings.FALLBACK_ON_ERROR:
                logger.warning("Falling back to deterministic response: %s", exc)
                return self._build_fallback_response(ticket_id, raw_text, start_time)
            raise
        except Exception as exc:
            logger.exception("Unexpected triage graph error")
            if settings.OUTPUT_GUARANTEE_STRICT or settings.FALLBACK_ON_ERROR:
                logger.warning("Unexpected error, returning fallback response: %s", exc)
                return self._build_fallback_response(ticket_id, raw_text, start_time)
            raise TriageEngineError(f"Triage pipeline failed: {exc}") from exc

        result_dict = final_state.get("result")
        if result_dict is None:
            raise TriageEngineError("Triage graph did not produce a result")

        result = TicketResponse(**result_dict)
        analysis = self._apply_no_hallucination_guard(result.analysis)
        if analysis is not result.analysis:
            result = result.model_copy(update={"analysis": analysis})
        return result
