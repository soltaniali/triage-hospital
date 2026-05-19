"""API route definitions for the Support Triaging Engine."""

from fastapi import APIRouter, Depends, HTTPException, status

from app.api.dependencies import get_triage_service
from app.core.exceptions import (
    InvalidTicketError,
    LLMProviderError,
    StructuredOutputFailure,
    TriageEngineError,
)
from app.core.logging import get_logger
from app.models.request_models import TicketRequest
from app.models.response_models import TicketResponse
from app.services.triage_service import TriageService

logger = get_logger(__name__)

router = APIRouter()


@router.post("/triage", response_model=TicketResponse, status_code=status.HTTP_200_OK)
async def triage_ticket(
    req: TicketRequest,
    svc: TriageService = Depends(get_triage_service),
) -> TicketResponse:
    """
    Analyze a support ticket and return structured triage classification.

    - Uses semantic caching to skip LLM calls for similar tickets
    - Applies context optimization to reduce token costs
    - Guarantees strict Pydantic output with retry + repair
    """
    try:
        return await svc.triage(req.ticket_id, req.text)
    except InvalidTicketError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except StructuredOutputFailure as e:
        logger.error("Structured output failure: %s", e)
        raise HTTPException(status_code=502, detail="LLM produced invalid output")
    except LLMProviderError as e:
        logger.error("LLM provider error: %s", e)
        raise HTTPException(status_code=502, detail=f"LLM provider error: {e}")
    except TriageEngineError as e:
        logger.error("Triage engine error: %s", e)
        raise HTTPException(status_code=500, detail=str(e))
    except Exception:
        logger.exception("Unhandled triage error")
        raise HTTPException(status_code=500, detail="Internal server error")


@router.get("/health", status_code=status.HTTP_200_OK)
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy", "service": "support-triaging-engine"}
