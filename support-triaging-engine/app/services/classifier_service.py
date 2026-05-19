"""Classifier Service — uses LLM Tool Use / Function Calling for triage.

Replaces old prompt-based JSON generation with proper structured tool calls.
The LLM MUST respond by calling the classify_ticket tool.
"""

from __future__ import annotations

from typing import Optional

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import SystemMessage, HumanMessage

from app.core.config import get_settings
from app.core.exceptions import (
    LLMProviderError,
    StructuredOutputFailure,
)
from app.core.logging import get_logger
from app.schemas.llm_tools import (
    ClassifyTicketTool,
    ExtractEntitiesTool,
    GenerateResponseTool,
)

logger = get_logger(__name__)
settings = get_settings()

CLASSIFICATION_SYSTEM_PROMPT = """You are a support ticket triage engine. Your job is classification and entity extraction only.

- Analyze the user message (a support ticket in Persian or English).
- Call the classify_ticket tool with the correct category, subcategory, priority, and confidence.
- Call the extract_entities tool if you find order IDs, amounts, or customer IDs.
- Call the generate_response tool with a draft response.

Rules:
- category MUST be exactly one of: "Technical and Bug", "Financial and Invoice", "Sales and Upgrade", "Complaints"
- subcategory is a brief English description (1-5 words)
- priority: 1=low, 5=critical
- confidence: your confidence in the classification (0.0-1.0)
- Do NOT infer entities unless explicitly mentioned in the ticket
- response_text must be in English, professional tone
- requires_escalation: true if the issue seems critical or unresolved

You MUST call ALL three tools exactly once each."""


class ClassifierService:
    """Ticket classifier using LLM Function Calling via LangChain LCEL."""

    def __init__(self):
        self.llm = ChatOpenAI(
            model=settings.LLM_MODEL,
            api_key=settings.LLM_API_KEY,
            base_url=settings.LLM_BASE_URL.rstrip("/"),
            request_timeout=settings.LLM_TIMEOUT_SECONDS,
            temperature=0.0,
            max_tokens=512,
        )

        # Build the chain
        self.tools = [ClassifyTicketTool, ExtractEntitiesTool, GenerateResponseTool]
        
        # When using bind_tools, the LLM native output has `.tool_calls` which we can parse
        self.chain = self.llm.bind_tools(self.tools, tool_choice="any").with_retry(stop_after_attempt=settings.LLM_MAX_RETRIES)

    async def classify(
        self,
        ticket_text: str,
        ticket_id: str = "",
    ) -> tuple[ClassifyTicketTool, ExtractEntitiesTool, GenerateResponseTool]:
        """Classify a support ticket using LCEL Langchain."""
        messages = [
            SystemMessage(content=CLASSIFICATION_SYSTEM_PROMPT),
            HumanMessage(content=ticket_text)
        ]

        try:
            response = await self.chain.ainvoke(messages)
            
            # The token usage needs to be accessible downstream
            self.last_token_usage = response.response_metadata.get("token_usage", {}).get("total_tokens", 0)
        except Exception as e:
            logger.error("LLM provider failed during classification: %s", e)
            raise LLMProviderError(str(e))

        if not hasattr(response, 'tool_calls') or not response.tool_calls:
            raise StructuredOutputFailure("Classifier failed to produce valid tool calls")

        # Map response tool calls directly to Pydantic objects
        classification: Optional[ClassifyTicketTool] = None
        entities: Optional[ExtractEntitiesTool] = None
        gen_response: Optional[GenerateResponseTool] = None

        for tc in response.tool_calls:
            if tc['name'] == 'classify_ticket':
                classification = ClassifyTicketTool(**tc['args'])
            elif tc['name'] == 'extract_entities':
                entities = ExtractEntitiesTool(**tc['args'])
            elif tc['name'] == 'generate_response':
                gen_response = GenerateResponseTool(**tc['args'])

        # Fill defaults for any missing tool calls
        if classification is None:
            raise StructuredOutputFailure("LLM did not call classify_ticket")
        if entities is None:
            entities = ExtractEntitiesTool()
        if gen_response is None:
            gen_response = GenerateResponseTool(
                response_text="Thank you for contacting support. We will review your request and respond shortly.",
                tone="professional",
                requires_escalation=False,
            )

        logger.info(
            "Classification complete: ticket=%s category=%s priority=%d confidence=%.2f",
            ticket_id,
            classification.category,
            classification.priority,
            classification.confidence,
        )

        return (classification, entities, gen_response)
