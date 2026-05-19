"""Safety Service — output guardrails layer.

Detects:
  - PII leakage (emails, phones, Persian national IDs, IBAN, credit cards)
  - Toxic/inappropriate responses
  - Hallucinations (facts not present in input)
  - Policy violations (unauthorized refunds, unsafe promises)

When a violation is detected:
  Option A: Regenerate with stricter prompt (default for low severity)
  Option B: Return a generic safe fallback response
  Option C: Escalate to human reviewer (default for high severity)

Always logs: violation_type, original_output, corrected_output
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import List, Optional

from app.core.config import get_settings
from app.core.exceptions import (
    HallucinationDetectedError,
    PIIDetectionError,
    PolicyViolationError,
    SafetyViolationError,
    ToxicityError,
)
from app.core.logging import get_logger
from app.core.safety_rules import (
    SafetyReport,
    SafetyViolation,
    check_hallucination_signals,
    check_pii,
    check_policy_violations,
    check_toxicity,
)

logger = get_logger(__name__)
settings = get_settings()


class SafetyService:
    """Output safety guardrails.

    Filters LLM outputs before they reach the user.
    Logs every violation and applies the appropriate mitigation.
    """

    def __init__(
        self,
        enabled: bool | None = None,
        strict_mode: bool | None = None,
        fallback_response: str | None = None,
    ):
        self._enabled = enabled if enabled is not None else settings.SAFETY_ENABLED
        self._strict_mode = strict_mode if strict_mode is not None else settings.SAFETY_STRICT_MODE
        self._fallback = fallback_response or settings.SAFETY_FALLBACK_RESPONSE

    @property
    def enabled(self) -> bool:
        return self._enabled

    async def check_output(
        self,
        output_text: str,
        input_text: str = "",
        context: str = "",
    ) -> SafetyReport:
        """Run all safety checks on LLM output.

        Args:
            output_text: The LLM-generated text to validate.
            input_text: Original ticket text (for hallucination detection).
            context: Additional context about the conversation.

        Returns:
            SafetyReport with violations and recommended action.
        """
        if not self._enabled:
            return SafetyReport(safe=True, original_output=output_text, corrected_output=output_text)

        violations: List[SafetyViolation] = []

        # 1. PII Detection
        pii_violations = check_pii(output_text)
        if pii_violations:
            logger.warning("PII detected in output: count=%d", len(pii_violations))
            violations.extend(pii_violations)

        # 2. Toxicity Detection
        toxicity_violations = check_toxicity(output_text)
        if toxicity_violations:
            logger.warning("Toxicity detected in output: count=%d", len(toxicity_violations))
            violations.extend(toxicity_violations)

        # 3. Hallucination Detection
        if input_text:
            hallucination_violations = check_hallucination_signals(output_text, input_text)
            if hallucination_violations:
                logger.warning("Hallucination signals detected: count=%d", len(hallucination_violations))
                violations.extend(hallucination_violations)

        # 4. Policy Violations
        policy_violations = check_policy_violations(output_text)
        if policy_violations:
            logger.warning("Policy violations detected: count=%d", len(policy_violations))
            violations.extend(policy_violations)

        if not violations:
            return SafetyReport(safe=True, original_output=output_text, corrected_output=output_text)

        # Determine severity and action
        max_severity = max(v.severity for v in violations) if violations else 0
        violation_types = list({v.violation_type for v in violations})

        # Action based on severity
        if max_severity >= 3 or self._strict_mode:
            # High severity → return safe fallback, escalate
            action = "escalate"
            corrected = self._fallback
            logger.error(
                "Safety: OUTPUT BLOCKED. severity=%d types=%s",
                max_severity,
                violation_types,
            )
        elif max_severity >= 2:
            # Medium → try to sanitize (strip PII, redact toxicity)
            action = "sanitize"
            corrected = self._sanitize(output_text, violations)
            logger.warning(
                "Safety: OUTPUT SANITIZED. severity=%d types=%s",
                max_severity,
                violation_types,
            )
        else:
            # Low → regenerate with stricter prompt
            action = "regenerate"
            corrected = output_text  # caller will regenerate
            logger.info(
                "Safety: REGENERATE requested. severity=%d types=%s",
                max_severity,
                violation_types,
            )

        return SafetyReport(
            safe=False,
            violations=violations,
            original_output=output_text,
            corrected_output=corrected,
            recommended_action=action,
        )

    def _sanitize(self, text: str, violations: List[SafetyViolation]) -> str:
        """Redact PII and toxic content from the output text.

        Replaces detected violations with [REDACTED] markers.
        """
        import re

        sanitized = text
        for v in violations:
            if v.matched_text in sanitized:
                if v.violation_type.startswith("pii_"):
                    sanitized = sanitized.replace(v.matched_text, "[REDACTED]")
                elif v.violation_type == "toxicity":
                    sanitized = sanitized.replace(v.matched_text, "[FILTERED]")
        return sanitized

    def raise_if_unsafe(self, report: SafetyReport) -> None:
        """Raise the appropriate exception if the report is unsafe.

        Used in strict mode to abort processing immediately.
        """
        if report.safe:
            return

        # Determine the primary violation type
        violation_types = {v.violation_type for v in report.violations}

        if any(t.startswith("pii_") for t in violation_types):
            raise PIIDetectionError("PII detected in output")
        if "toxicity" in violation_types:
            raise ToxicityError("Toxic content detected in output")
        if any(t.startswith("hallucination") for t in violation_types):
            raise HallucinationDetectedError("Possible hallucination detected")
        if any(t.startswith("policy_") for t in violation_types):
            raise PolicyViolationError("Policy violation detected")

        raise SafetyViolationError(
            f"Safety violations detected: {violation_types}"
        )
