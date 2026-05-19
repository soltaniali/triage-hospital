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
        except StructuredOutputFailure:
            raise
        except LLMProviderError:
            raise
        except SafetyViolationError:
            raise
        except Exception as exc:
            logger.exception("Unexpected triage graph error")
            raise TriageEngineError(f"Triage pipeline failed: {exc}") from exc

        result_dict = final_state.get("result")
        if result_dict is None:
            raise TriageEngineError("Triage graph did not produce a result")

        return TicketResponse(**result_dict)
