"""Unit tests for Pydantic models — validation & schema enforcement."""

import pytest
from pydantic import ValidationError

from app.models.request_models import TicketRequest
from app.models.response_models import TicketAnalysis, TicketResponse


class TestTicketRequest:
    """Tests for the TicketRequest model."""

    def test_valid_request(self):
        req = TicketRequest(ticket_id="123", text="Help needed")
        assert req.ticket_id == "123"
        assert req.text == "Help needed"

    def test_empty_ticket_id_raises(self):
        with pytest.raises(ValidationError):
            TicketRequest(ticket_id="", text="Help")

    def test_empty_text_raises(self):
        with pytest.raises(ValidationError):
            TicketRequest(ticket_id="123", text="")


class TestTicketAnalysis:
    """Tests for the TicketAnalysis model."""

    def test_valid_analysis_technical(self):
        analysis = TicketAnalysis(
            department="Technical and Bug",
            en_summary="The application crashes on save.",
            urgency_level=4,
            detected_bugs=["NullPointerException"],
        )
        assert analysis.department == "Technical and Bug"
        assert analysis.urgency_level == 4
        assert len(analysis.detected_bugs) == 1

    def test_valid_analysis_financial(self):
        analysis = TicketAnalysis(
            department="Financial and Invoice",
            en_summary="User was double charged for subscription.",
            urgency_level=3,
            detected_bugs=["Payment Gateway"],
        )
        assert analysis.department == "Financial and Invoice"

    def test_valid_analysis_no_bugs(self):
        analysis = TicketAnalysis(
            department="Sales and Upgrade",
            en_summary="User wants to upgrade plan.",
            urgency_level=2,
            detected_bugs=[],
        )
        assert analysis.detected_bugs == []

    def test_invalid_department_raises(self):
        with pytest.raises(ValidationError):
            TicketAnalysis(
                department="Invalid Department",
                en_summary="Test.",
                urgency_level=1,
            )

    def test_invalid_urgency_too_low(self):
        with pytest.raises(ValidationError):
            TicketAnalysis(
                department="Complaints",
                en_summary="Test.",
                urgency_level=0,
            )

    def test_invalid_urgency_too_high(self):
        with pytest.raises(ValidationError):
            TicketAnalysis(
                department="Complaints",
                en_summary="Test.",
                urgency_level=6,
            )

    def test_empty_summary_raises(self):
        with pytest.raises(ValidationError):
            TicketAnalysis(
                department="Technical and Bug",
                en_summary="",
                urgency_level=1,
            )

    def test_summary_too_long_raises(self):
        with pytest.raises(ValidationError):
            TicketAnalysis(
                department="Technical and Bug",
                en_summary="This is a first sentence. This is a second sentence. This is a third sentence that should fail.",
                urgency_level=1,
            )

    def test_detected_bugs_defaults_to_empty(self):
        analysis = TicketAnalysis(
            department="Complaints",
            en_summary="Customer unhappy.",
            urgency_level=1,
        )
        assert analysis.detected_bugs == []


class TestTicketResponse:
    """Tests for the TicketResponse model."""

    def test_cache_hit_response(self):
        analysis = TicketAnalysis(
            department="Technical and Bug",
            en_summary="App crashes.",
            urgency_level=4,
        )
        resp = TicketResponse(
            ticket_id="123",
            analysis=analysis,
            cached=True,
            similarity_score=0.95,
            provider_used="cache",
            input_chars=500,
            optimized_chars=100,
            processing_time_ms=10,
        )
        assert resp.cached is True
        assert resp.similarity_score == 0.95

    def test_cache_miss_response(self):
        analysis = TicketAnalysis(
            department="Financial and Invoice",
            en_summary="Double charge issue.",
            urgency_level=3,
        )
        resp = TicketResponse(
            ticket_id="456",
            analysis=analysis,
            cached=False,
            provider_used="ollama:llama3.2",
            input_chars=300,
            optimized_chars=150,
            processing_time_ms=500,
            tokens_used=120,
        )
        assert resp.cached is False
        assert resp.tokens_used == 120
