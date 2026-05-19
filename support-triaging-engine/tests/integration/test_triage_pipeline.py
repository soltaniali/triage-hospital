"""Integration tests for the full triage pipeline via LangGraph.

Uses a mocked ClassifierService (mock LCEL chain) to test the
complete graph flow: validate → optimize → cache → classify → safety → store → respond.
"""

import pytest

from langchain_core.messages import HumanMessage

from app.core.config import get_settings
from app.core.exceptions import InvalidTicketError
from app.models.response_models import TicketAnalysis
from app.schemas.llm_tools import ClassifyTicketTool, ExtractEntitiesTool, GenerateResponseTool
from app.services.cache_service import SemanticCache
from app.services.classifier_service import ClassifierService
from app.services.context_optimizer import ContextOptimizer
from app.services.embedding_service import EmbeddingService
from app.services.triage_service import TriageService
from tests.fixtures.tickets import (
    BUG_TICKET,
    INVOICE_TICKET,
    SALES_TICKET,
    COMPLAINT_TICKET,
    EMPTY_TICKET,
    DUPLICATE_BUG,
)

settings = get_settings()


# =============================================================================
# Mock Layer: simulate LangChain AIMessage with tool_calls
# =============================================================================from langchain_core.messages import HumanMessage


class _MockResponse:
    """Mock LangChain AIMessage with tool_calls and response_metadata."""

    def __init__(self, tool_calls):
        self.tool_calls = tool_calls
        self.response_metadata = {
            "token_usage": {"total_tokens": 50},
            "finish_reason": "tool_calls",
        }


class _MockLCELChain:
    """Simulates the LangChain LCEL chain .ainvoke(messages)."""

    def __init__(self):
        self._call_count = 0

    async def ainvoke(self, messages) -> _MockResponse:
        self._call_count += 1
        # Only extract HumanMessage content — ignore SystemMessage (which
        # contains the "Complaints" category name that would cause false matches)
        user_text = ""
        for m in messages:
            if isinstance(m, HumanMessage):
                user_text = str(m.content)
                break
        user_msg = user_text.lower()

        if "nullpointer" in user_msg or "crash" in user_msg or "save" in user_msg:
            classify_args = {
                "category": "فنی و باگ",
                "subcategory": "Application crashes with NullPointerException on save",
                "en_summary": "Application crashes with NullPointerException when clicking Save button. This started after the latest update.",
                "priority": 4, "confidence": 0.95,
            }
            entity_args = {"order_id": None, "amount": None, "customer_id": None,
                           "detected_bugs": ["NullPointerException"]}
            response_args = {
                "response_text": "We have identified the NullPointerException issue and our team is working on a fix.",
                "tone": "empathetic", "requires_escalation": True,
            }
        elif "complaint" in user_msg or "terrible" in user_msg or "unacceptable" in user_msg:
            classify_args = {
                "category": "شکایات",
                "subcategory": "Customer service complaint about response time",
                "en_summary": "Customer complains about poor service and long wait times. No response received for over two weeks.",
                "priority": 3, "confidence": 0.90,
            }
            entity_args = {"order_id": None, "amount": None, "customer_id": None,
                           "detected_bugs": []}
            response_args = {
                "response_text": "We apologize for the delay. Your case has been escalated to our team lead.",
                "tone": "empathetic", "requires_escalation": True,
            }
        elif "charged" in user_msg or "invoice" in user_msg or "refund" in user_msg:
            classify_args = {
                "category": "مالی و فاکتور",
                "subcategory": "Double charge on subscription invoice",
                "en_summary": "Customer was charged twice for the same subscription. Invoice numbers INV-2026-1100 and INV-2026-1101 both show the same amount.",
                "priority": 3, "confidence": 0.92,
            }
            entity_args = {"order_id": "INV-2026-1100", "amount": None, "customer_id": None,
                           "detected_bugs": ["Payment Gateway"]}
            response_args = {
                "response_text": "We will review the double charge on your invoice and process a refund.",
                "tone": "professional", "requires_escalation": False,
            }
        elif "upgrade" in user_msg or "pricing" in user_msg or "enterprise" in user_msg:
            classify_args = {
                "category": "فروش و ارتقا",
                "subcategory": "Plan upgrade inquiry from Basic to Enterprise",
                "en_summary": "Customer wants to upgrade from Basic to Enterprise plan. Requesting pricing and feature details.",
                "priority": 2, "confidence": 0.88,
            }
            entity_args = {"order_id": None, "amount": None, "customer_id": None,
                           "detected_bugs": []}
            response_args = {
                "response_text": "Our Enterprise plan includes all features. A sales rep will contact you shortly.",
                "tone": "informational", "requires_escalation": False,
            }
        else:
            classify_args = {
                "category": "فنی و باگ",
                "subcategory": "General technical inquiry",
                "en_summary": "General technical inquiry received. No specific bug or error reported.",
                "priority": 2, "confidence": 0.70,
            }
            entity_args = {"order_id": None, "amount": None, "customer_id": None,
                           "detected_bugs": []}
            response_args = {
                "response_text": "Your request has been received and will be reviewed.",
                "tone": "professional", "requires_escalation": False,
            }

        tool_calls = [
            {"id": "call_001", "name": "classify_ticket", "args": classify_args},
            {"id": "call_002", "name": "extract_entities", "args": entity_args},
            {"id": "call_003", "name": "generate_response", "args": response_args},
        ]
        return _MockResponse(tool_calls)


class _MockClassifierService(ClassifierService):
    """ClassifierService whose LCEL chain is a deterministic mock."""

    def __init__(self):
        # Skip real ChatOpenAI init — directly assign mock chain
        self.chain = _MockLCELChain()
        self.last_token_usage = 50


# =============================================================================
# Fixtures
# =============================================================================

@pytest.fixture
async def embedding_service():
    return EmbeddingService()


@pytest.fixture
async def cache(embedding_service, tmp_path):
    cache = SemanticCache(
        embedding_service=embedding_service,
        persist_dir=str(tmp_path / "chroma_int"),
        similarity_threshold=0.90,
    )
    yield cache
    await cache.clear()


@pytest.fixture
def mock_classifier():
    return _MockClassifierService()


@pytest.fixture
def triage_service(cache, mock_classifier):
    optimizer = ContextOptimizer()
    return TriageService(
        classifier_service=mock_classifier,
        cache=cache,
        context_optimizer=optimizer,
    )


# =============================================================================
# Integration Tests
# =============================================================================

class TestTriagePipelineIntegration:
    """Full pipeline integration tests using mocked LLM chain."""

    @pytest.mark.asyncio
    async def test_triage_bug_ticket(self, triage_service):
        resp = await triage_service.triage("T001", BUG_TICKET)
        assert resp.ticket_id == "T001"
        assert resp.cached is False
        assert resp.analysis.department == "فنی و باگ"
        assert resp.analysis.urgency_level >= 3
        assert len(resp.analysis.detected_bugs) > 0
        assert resp.provider_used == settings.LLM_MODEL
        assert resp.processing_time_ms > 0

    @pytest.mark.asyncio
    async def test_triage_invoice_ticket(self, triage_service):
        resp = await triage_service.triage("T002", INVOICE_TICKET)
        assert resp.analysis.department == "مالی و فاکتور"
        assert resp.analysis.urgency_level >= 2

    @pytest.mark.asyncio
    async def test_triage_sales_ticket(self, triage_service):
        resp = await triage_service.triage("T003", SALES_TICKET)
        assert resp.analysis.department == "فروش و ارتقا"
        assert resp.analysis.urgency_level <= 3

    @pytest.mark.asyncio
    async def test_triage_complaint_ticket(self, triage_service):
        resp = await triage_service.triage("T004", COMPLAINT_TICKET)
        assert resp.analysis.department == "شکایات"
        assert resp.analysis.urgency_level >= 2

    @pytest.mark.asyncio
    async def test_triage_empty_ticket_raises(self, triage_service):
        with pytest.raises(InvalidTicketError):
            await triage_service.triage("T999", EMPTY_TICKET)

    @pytest.mark.asyncio
    async def test_semantic_cache_hit_in_pipeline(self, triage_service, cache):
        # First call: cache miss, uses LLM
        resp1 = await triage_service.triage("T005", BUG_TICKET)
        assert resp1.cached is False

        # Second call with similar ticket: cache hit
        resp2 = await triage_service.triage("T006", DUPLICATE_BUG)
        assert resp2.cached is True
        assert resp2.similarity_score is not None
        assert resp2.similarity_score > 0.85
        assert resp2.tokens_used == 0  # No LLM call
        assert resp2.provider_used == "cache"

    @pytest.mark.asyncio
    async def test_context_optimization_in_pipeline(self, triage_service):
        resp = await triage_service.triage("T007", BUG_TICKET)
        assert resp.input_chars > 0
        assert resp.optimized_chars > 0
        assert resp.optimized_chars <= resp.input_chars
