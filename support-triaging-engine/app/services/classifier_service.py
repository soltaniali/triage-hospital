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
- Call the classify_ticket tool with the correct category, subcategory, priority, confidence, and en_summary.
- Call the extract_entities tool if you find order IDs, amounts, or customer IDs.
- Call the generate_response tool with a draft response.

Rules:
- category MUST be exactly one of: "فنی و باگ", "مالی و فاکتور", "فروش و ارتقا", "شکایات"
- subcategory is a brief English description (1-5 words)
- en_summary is a summary of the ticket in English, maximum 2 sentences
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
        """Classify a support ticket using LCEL Langchain with retry + self-correction.

        If the LLM produces tool call arguments that fail Pydantic validation
        (wrong department, missing fields, etc.), this method retries with
        the validation errors fed back to the LLM as correction hints.
        """
        from pydantic import ValidationError

        messages = [
            SystemMessage(content=CLASSIFICATION_SYSTEM_PROMPT),
            HumanMessage(content=ticket_text)
        ]

        last_error: str | None = None

        for attempt in range(1, settings.LLM_MAX_RETRIES + 1):
            # Append correction hints on retry
            if last_error and attempt > 1:
                correction_msg = (
                    f"\n\n[SYSTEM NOTE] Your previous tool call arguments had validation errors. "
                    f"Please correct them:\n{last_error}\n\n"
                    f"You MUST use one of these exact categories: "
                    f"'فنی و باگ', 'مالی و فاکتور', 'فروش و ارتقا', 'شکایات'\n"
                    f"en_summary must be at most 2 sentences."
                )
                messages.append(HumanMessage(content=correction_msg))

            try:
                response = await self.chain.ainvoke(messages)

                # Track token usage
                self.last_token_usage = response.response_metadata.get("token_usage", {}).get("total_tokens", 0)
            except Exception as e:
                logger.error("LLM provider failed during classification (attempt %d/%d): %s", attempt, settings.LLM_MAX_RETRIES, e)
                if attempt == settings.LLM_MAX_RETRIES:
                    raise LLMProviderError(str(e))
                continue

            if not hasattr(response, 'tool_calls') or not response.tool_calls:
                last_error = "No tool calls found in response."
                logger.warning("Classifier attempt %d/%d: no tool_calls", attempt, settings.LLM_MAX_RETRIES)
                continue

            # Map response tool calls directly to Pydantic objects
            classification: Optional[ClassifyTicketTool] = None
            entities: Optional[ExtractEntitiesTool] = None
            gen_response: Optional[GenerateResponseTool] = None
            parse_errors: list[str] = []

            for tc in response.tool_calls:
                try:
                    if tc['name'] == 'classify_ticket':
                        classification = ClassifyTicketTool(**tc['args'])
                    elif tc['name'] == 'extract_entities':
                        entities = ExtractEntitiesTool(**tc['args'])
                    elif tc['name'] == 'generate_response':
                        gen_response = GenerateResponseTool(**tc['args'])
                except ValidationError as ve:
                    parse_errors.append(f"{tc['name']}: {ve}")

            if parse_errors:
                last_error = "; ".join(parse_errors)
                logger.warning(
                    "Classifier attempt %d/%d: Pydantic validation failed: %s",
                    attempt, settings.LLM_MAX_RETRIES, last_error,
                )
                continue

            # Validate classification exists
            if classification is None:
                last_error = "LLM did not call classify_ticket tool"
                logger.warning("Classifier attempt %d/%d: %s", attempt, settings.LLM_MAX_RETRIES, last_error)
                continue

            # Final cross-check: category must be a valid Persian department
            VALID_DEPTS = {"فنی و باگ", "مالی و فاکتور", "فروش و ارتقا", "شکایات"}
            if classification.category not in VALID_DEPTS:
                last_error = f"Invalid department '{classification.category}'. Must be one of: {VALID_DEPTS}"
                logger.warning("Classifier attempt %d/%d: %s", attempt, settings.LLM_MAX_RETRIES, last_error)
                continue

            # Enforce en_summary max 2 sentences
            summary = classification.en_summary.strip()
            sentences = [s.strip() for s in summary.replace("!", ".").replace("?", ".").split(".") if s.strip()]
            if len(sentences) > 2:
                last_error = f"en_summary has {len(sentences)} sentences; max 2 allowed."
                logger.warning("Classifier attempt %d/%d: %s", attempt, settings.LLM_MAX_RETRIES, last_error)
                continue

            # Fill defaults for any missing optional tool calls
            if entities is None:
                entities = ExtractEntitiesTool()
            if gen_response is None:
                gen_response = GenerateResponseTool(
                    response_text="Thank you for contacting support. We will review your request and respond shortly.",
                    tone="professional",
                    requires_escalation=False,
                )

            logger.info(
                "Classification complete (attempt %d/%d): ticket=%s category=%s priority=%d confidence=%.2f",
                attempt, settings.LLM_MAX_RETRIES, ticket_id,
                classification.category,
                classification.priority, classification.confidence,
            )

            return (classification, entities, gen_response)

        raise StructuredOutputFailure(
            f"Failed to produce valid classification after {settings.LLM_MAX_RETRIES} attempts. "
            f"Last error: {last_error}"
        )
