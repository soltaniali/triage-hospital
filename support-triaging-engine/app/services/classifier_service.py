"""Classifier Service — uses LLM Tool Use / Function Calling for triage.

Primary path: LangChain bind_tools with function calling.
Fallback path: Raw JSON prompt when the LLM does not support tool calling
(e.g. cheaper models, some proxy APIs like metisai).
"""

from __future__ import annotations

from typing import Optional

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import SystemMessage, HumanMessage

from app.core.config import get_settings
from app.core.exceptions import (
    LLMProviderError,
    LLMAuthenticationError,
    StructuredOutputFailure,
)
from app.core.logging import get_logger
from app.models.response_models import TicketAnalysis
from app.prompts.triage_prompt import build_triage_prompt
from app.schemas.llm_tools import (
    ClassifyTicketTool,
    ExtractEntitiesTool,
    GenerateResponseTool,
)
from app.services.output_guard import OutputGuard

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
    """Ticket classifier using LLM Function Calling via LangChain LCEL.

    Two paths:
    1. If the LLM supports tool calling → bind_tools produces structured output.
    2. If tool calling is unsupported (e.g. cheap proxy models) →
       falls back to raw JSON via OutputGuard.
    """

    def __init__(self):
        if not settings.LLM_API_KEY:
            raise LLMAuthenticationError("LLM_API_KEY is required; set it in the environment")
        self.llm = ChatOpenAI(
            model=settings.LLM_MODEL,
            api_key=settings.LLM_API_KEY,
            base_url=settings.LLM_BASE_URL.rstrip("/"),
            temperature=0.0,
            max_tokens=512,  # type: ignore[call-arg]
        )

        # Build the chain — try tool calling first
        self.tools = [ClassifyTicketTool, ExtractEntitiesTool, GenerateResponseTool]
        self.chain = self.llm.bind_tools(self.tools, tool_choice="any").with_retry(stop_after_attempt=settings.LLM_MAX_RETRIES)

        # Fallback: raw LLM (plain text, no tools) for models that don't support tool calling.
        # We use self.llm directly (without bind_tools) via ainvoke with plain string.
        self._output_guard = OutputGuard(max_retries=settings.LLM_MAX_RETRIES)
        try:
            # Attempt to force JSON-only output for models that support response_format
            self._json_llm = self.llm.bind(response_format={"type": "json_object"})
        except Exception:
            # Fall back to the base client if response_format is not supported
            self._json_llm = self.llm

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
                # Tool calling not supported by this model → use fallback JSON path
                logger.info("Classifier attempt %d/%d: tool_calls not supported, switching to JSON fallback", attempt, settings.LLM_MAX_RETRIES)
                return await self._classify_via_raw_json(ticket_text, ticket_id)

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
                # LLM didn't call classify_ticket (only called other tools).
                # This model supports tool calling but won't classify → JSON fallback.
                logger.info("Classifier attempt %d/%d: classify_ticket not called, switching to JSON fallback", attempt, settings.LLM_MAX_RETRIES)
                return await self._classify_via_raw_json(ticket_text, ticket_id)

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
                entities = ExtractEntitiesTool(
                    order_id=None, amount=None, customer_id=None, detected_bugs=[],
                )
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

    # ------------------------------------------------------------------
    # Fallback: raw JSON prompt (for models without tool calling support)
    # ------------------------------------------------------------------

    async def _classify_via_raw_json(
        self,
        ticket_text: str,
        ticket_id: str,
    ) -> tuple[ClassifyTicketTool, ExtractEntitiesTool, GenerateResponseTool]:
        """Fallback path: use plain text prompt → JSON → OutputGuard → Pydantic.

        Used when the LLM does not support function calling (e.g. gpt-5.5
        via the metisai proxy, which returns text but never tool_calls).
        """
        from pydantic import ValidationError

        base_prompt = build_triage_prompt(ticket_text)
        prompt = base_prompt

        for attempt in range(1, settings.LLM_MAX_RETRIES + 1):
            # Add correction hints on retry to enforce strict JSON output
            if attempt > 1:
                prompt = (
                    base_prompt
                    + OutputGuard.CORRECTION_INSTRUCTION
                    + "\nAllowed departments: فنی و باگ, مالی و فاکتور, فروش و ارتقا, شکایات."
                    + "\nRemember: en_summary must be at most 2 sentences."
                )

            try:
                # Use JSON-capable client when supported
                raw_response = await self._json_llm.ainvoke(prompt)
                raw_text = str(raw_response.content) if hasattr(raw_response, 'content') else str(raw_response)
                self.last_token_usage = raw_response.response_metadata.get("token_usage", {}).get("total_tokens", 0) if hasattr(raw_response, 'response_metadata') else 0
            except Exception as e:
                logger.error("Raw JSON LLM call failed (attempt %d/%d): %s", attempt, settings.LLM_MAX_RETRIES, e)
                if attempt == settings.LLM_MAX_RETRIES:
                    raise LLMProviderError(str(e))
                continue

            try:
                # Validate against TicketAnalysis schema via OutputGuard
                analysis = await self._output_guard.validate_raw_output(
                    raw_text, TicketAnalysis,
                )
                # OutputGuard returns BaseModel — safe cast to TicketAnalysis
                assert isinstance(analysis, TicketAnalysis)

                # Extract attributes safely
                dept: str = analysis.department
                summary: str = analysis.en_summary
                urgency: int = analysis.urgency_level
                bugs: list[str] = analysis.detected_bugs

                # Convert TicketAnalysis to tool objects for downstream compatibility
                classification = ClassifyTicketTool(
                    category=dept,
                    subcategory=summary.split(".")[0].strip()[:200],
                    en_summary=summary,
                    priority=urgency,
                    confidence=0.95,
                )
                entities = ExtractEntitiesTool(
                    order_id=None,
                    amount=None,
                    customer_id=None,
                    detected_bugs=bugs,
                )
                gen_response = GenerateResponseTool(
                    response_text="Thank you for contacting support. We will review your request and respond shortly.",
                    tone="professional",
                    requires_escalation=(urgency >= 4),
                )

                logger.info(
                    "JSON fallback succeeded (attempt %d): ticket=%s department=%s priority=%d",
                    attempt, ticket_id, dept, urgency,
                )
                return (classification, entities, gen_response)

            except (ValidationError, StructuredOutputFailure) as e:
                # Attempt best-effort repair of malformed JSON
                repaired_payload = self._repair_analysis_payload(raw_text, ticket_text)
                if repaired_payload is not None:
                    try:
                        analysis = TicketAnalysis(**repaired_payload)

                        dept: str = analysis.department
                        summary: str = analysis.en_summary
                        urgency: int = analysis.urgency_level
                        bugs: list[str] = analysis.detected_bugs

                        classification = ClassifyTicketTool(
                            category=dept,
                            subcategory=summary.split(".")[0].strip()[:200],
                            en_summary=summary,
                            priority=urgency,
                            confidence=0.90,
                        )
                        entities = ExtractEntitiesTool(
                            order_id=None,
                            amount=None,
                            customer_id=None,
                            detected_bugs=bugs,
                        )
                        gen_response = GenerateResponseTool(
                            response_text="Thank you for contacting support. We will review your request and respond shortly.",
                            tone="professional",
                            requires_escalation=(urgency >= 4),
                        )

                        logger.info(
                            "JSON repair succeeded (attempt %d): ticket=%s department=%s priority=%d",
                            attempt, ticket_id, dept, urgency,
                        )
                        return (classification, entities, gen_response)
                    except Exception:
                        pass

                logger.warning("JSON fallback attempt %d/%d failed: %s", attempt, settings.LLM_MAX_RETRIES, e)
                if attempt == settings.LLM_MAX_RETRIES:
                    raise StructuredOutputFailure(
                        f"JSON fallback failed after {settings.LLM_MAX_RETRIES} attempts: {e}"
                    )

        raise StructuredOutputFailure(
            f"JSON fallback failed after {settings.LLM_MAX_RETRIES} attempts"
        )

    @staticmethod
    def _repair_analysis_payload(raw_text: str, ticket_text: str) -> dict | None:
        """Best-effort repair for malformed JSON outputs.

        Attempts to parse JSON from raw text, normalize keys, map English
        departments to Persian, clamp urgency, and enforce a short summary.
        Returns a dict compatible with TicketAnalysis or None.
        """
        # Try to extract JSON
        try:
            payload = OutputGuard._extract_json(raw_text)
        except Exception:
            payload = OutputGuard._repair_json(raw_text)

        if not isinstance(payload, dict):
            return None

        # If wrapped in {"analysis": {...}}, unwrap
        if isinstance(payload.get("analysis"), dict):
            payload = payload.get("analysis") or payload

        # Normalize keys
        dept = payload.get("department") or payload.get("category")
        summary = payload.get("en_summary") or payload.get("summary") or payload.get("subcategory") or ""
        urgency = payload.get("urgency_level") or payload.get("priority") or 3
        bugs = payload.get("detected_bugs") or payload.get("bugs") or []

        # Map English departments to Persian
        dept_map = {
            "Technical and Bug": "فنی و باگ",
            "Financial and Invoice": "مالی و فاکتور",
            "Sales and Upgrade": "فروش و ارتقا",
            "Complaints": "شکایات",
        }
        if isinstance(dept, str):
            dept = dept_map.get(dept.strip(), dept.strip())

        allowed = {"فنی و باگ", "مالی و فاکتور", "فروش و ارتقا", "شکایات"}
        if dept not in allowed:
            text = ticket_text.lower()
            if any(k in text for k in ["invoice", "bill", "payment", "refund", "charge", "فاکتور", "پرداخت", "مالی"]):
                dept = "مالی و فاکتور"
            elif any(k in text for k in ["upgrade", "pricing", "plan", "purchase", "خرید", "ارتقا", "فروش", "قیمت"]):
                dept = "فروش و ارتقا"
            elif any(k in text for k in ["complaint", "angry", "bad service", "شکایت", "نارضایتی"]):
                dept = "شکایات"
            else:
                dept = "فنی و باگ"

        # Normalize summary
        if not isinstance(summary, str) or not summary.strip():
            summary = "Customer reported an issue and requested support."
        summary = " ".join(summary.strip().split())
        sentences = [s.strip() for s in summary.replace("!", ".").replace("?", ".").split(".") if s.strip()]
        if len(sentences) > 2:
            summary = ". ".join(sentences[:2]) + "."

        # Normalize urgency
        try:
            urgency = int(urgency)
        except Exception:
            urgency = 3
        urgency = max(1, min(5, urgency))

        # Normalize bugs
        if isinstance(bugs, str):
            bugs = [bugs]
        if bugs is None:
            bugs = []

        return {
            "department": dept,
            "en_summary": summary,
            "urgency_level": urgency,
            "detected_bugs": list(bugs),
        }
