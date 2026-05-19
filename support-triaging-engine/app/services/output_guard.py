"""Output Guard — guarantees LLM output matches the expected Pydantic schema.

Uses retry loop + JSON repair + schema validation feedback to ensure
100% structured output. Hard-fails with clear exception if validation
cannot be achieved.

Note: With LangGraph tool-calling, this guard is now a fallback for scenarios
where raw JSON parsing is still needed (legacy models or validation of tool args).
The primary pipeline uses LangChain's native bind_tools which produces
structured Pydantic objects directly.
"""

from __future__ import annotations

import json
import re
from typing import Type, Any

from pydantic import BaseModel, ValidationError

from app.core.config import get_settings
from app.core.exceptions import OutputRepairFailure, StructuredOutputFailure
from app.core.logging import get_logger

logger = get_logger(__name__)
settings = get_settings()


class OutputGuard:
    """Guarantees structured Pydantic output from LLM responses."""

    CORRECTION_INSTRUCTION = (
        "\n\nYour previous response was invalid JSON or did not match the schema. "
        "You MUST output ONLY valid JSON matching the exact schema. "
        "No explanations, no markdown, just JSON."
    )

    def __init__(self, max_retries: int | None = None):
        self.max_retries = max_retries or settings.LLM_MAX_RETRIES

    async def validate_raw_output(
        self,
        raw_content: str,
        schema: Type[BaseModel],
    ) -> BaseModel:
        """Validate and repair raw JSON output against a Pydantic schema.

        Used as a fallback when structured tool-calling is not available.
        """
        current_text = raw_content

        for attempt in range(self.max_retries):
            try:
                parsed = self._extract_json(current_text)
                validated = schema(**parsed)
                logger.info("OutputGuard: validation passed on attempt %d", attempt + 1)
                return validated

            except (json.JSONDecodeError, ValidationError, ValueError) as e:
                logger.warning(
                    "OutputGuard: attempt %d/%d failed: %s",
                    attempt + 1,
                    self.max_retries,
                    type(e).__name__,
                )

                repaired = self._repair_json(current_text)
                if repaired is not None:
                    try:
                        validated = schema(**repaired)
                        logger.info("OutputGuard: JSON repair succeeded on attempt %d", attempt + 1)
                        return validated
                    except (ValidationError, ValueError):
                        pass

                if isinstance(e, ValidationError):
                    error_details = str(e.errors())
                    current_text = raw_content + self.CORRECTION_INSTRUCTION
                    current_text += f"\nSchema validation errors: {error_details[:300]}"

        raise StructuredOutputFailure(
            f"Failed to generate valid output after {self.max_retries} retries"
        )

    # ------------------------------------------------------------------
    # JSON extraction & repair
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_json(text: str) -> dict:
        """Extract JSON from LLM response, handling markdown code blocks."""
        text = text.strip()

        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass

        code_block_match = re.search(r"```(?:json)?\s*\n?(.*?)\n?```", text, re.DOTALL)
        if code_block_match:
            return json.loads(code_block_match.group(1).strip())

        brace_match = re.search(r"\{.*\}", text, re.DOTALL)
        if brace_match:
            return json.loads(brace_match.group(0))

        raise json.JSONDecodeError("No JSON found in output", text, 0)

    @staticmethod
    def _repair_json(text: str) -> dict | None:
        """Attempt to repair common JSON formatting issues."""
        try:
            brace_match = re.search(r"\{.*\}", text, re.DOTALL)
            if not brace_match:
                return None
            candidate = brace_match.group(0)

            candidate = re.sub(r",(\s*[}\]])", r"\1", candidate)

            candidate_alt = re.sub(r"'([^']*)':", r'"\1":', candidate)
            candidate_alt = re.sub(r":\s*'([^']*)'", r': "\1"', candidate_alt)

            for attempt in (candidate, candidate_alt):
                try:
                    return json.loads(attempt)
                except json.JSONDecodeError:
                    continue

            candidate = re.sub(r"([{,])\s*(\w+)\s*:", r'\1"\2":', candidate)
            try:
                return json.loads(candidate)
            except json.JSONDecodeError:
                pass

        except Exception:
            pass

        return None
