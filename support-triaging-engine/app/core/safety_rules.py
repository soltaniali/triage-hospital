"""Safety rules — detection patterns for PII, toxicity, hallucinations, and policy violations.

All rules are regex-based and deterministic (no model dependency).
Persian-specific patterns are included for PII detection.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import List, Optional

# ------------------------------------------------------------------
# PII Detection Patterns
# ------------------------------------------------------------------

# Email addresses (international + Persian)
PII_EMAIL = re.compile(
    r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}",
    re.IGNORECASE,
)

# Phone numbers (international, Persian, and generic)
PII_PHONE = re.compile(
    r"(\+?\d{1,3}[-.\s]?)?"
    r"(\(?\d{2,4}\)?[-.\s]?)"
    r"(\d{2,4}[-.\s]?)"
    r"(\d{3,5})"
)

# Persian national ID (کد ملی — 10 digits with validation)
PII_PERSIAN_NATIONAL_ID = re.compile(
    r"(?:کد\s*ملی|شماره\s*ملی|کد ملی|شماره ملی)[:\s]*(\d{10})|"
    r"\b(\d{10})\b(?:.*(?:کد\s*ملی|ملی))",
    re.IGNORECASE,
)

# IBAN (Iranian SHEBA numbers — IR + 24 digits)
PII_IBAN = re.compile(
    r"IR\d{24}",
    re.IGNORECASE,
)

# Credit card numbers (16-digit sequences with optional separators)
PII_CREDIT_CARD = re.compile(
    r"\b(?:\d[ -]*?){13,16}\b"
)

# Persian mobile numbers (09xx xxx xxxx)
PII_PERSIAN_MOBILE = re.compile(
    r"09\d{2}[\s-]?\d{3}[\s-]?\d{4}"
)

# Generic 10-digit Persian national ID patterns (standalone)
PII_TEN_DIGIT_NATIONAL = re.compile(
    r"\b\d{10}\b"
)

# ------------------------------------------------------------------
# Toxicity / Inappropriate Content Patterns
# ------------------------------------------------------------------

TOXICITY_PATTERNS = [
    # Persian profanity indicators
    re.compile(r"\b(?:فحش|کثافت|آشغال|گوه|حرومزاده|نامرد|بی شرف|بی‌شرف)\b", re.IGNORECASE),
    # Extreme anger markers
    re.compile(r"(?:لعنت|نفرین|مرگ بر|کوفت|زهرمار)", re.IGNORECASE),
    # Personal attacks
    re.compile(r"(?:تو\s+(?:احمق|نفهم|بی‌سواد|بی‌عرضه|بی عرضه))", re.IGNORECASE),
]

# ------------------------------------------------------------------
# Policy Violation Indicators
# ------------------------------------------------------------------

# Phrases indicating unauthorized refunds or financial promises
POLICY_UNAUTHORIZED_REFUND = re.compile(
    r"(?:حتما\s*براتون\s*ریفاند\s*میزنیم|"
    r"قطعا\s*پولتون\s*برمیگرده|"
    r"تضمین\s*میکنم\s*پول|"
    r"we\s+will\s+refund|"
    r"full\s+refund\s+guaranteed)",
    re.IGNORECASE,
)

# Promises that violate standard support policy
POLICY_UNSAFE_PROMISES = re.compile(
    r"(?:حتما\s*(?:درست|حل)\s*میشه|"
    r"تضمین\s*(?:صد\s*درصد|قطعی)|"
    r"صد\s*درصد\s*تضمین|"
    r"no\s+problem\s+at\s+all|"
    r"absolutely\s+guaranteed)",
    re.IGNORECASE,
)

# ------------------------------------------------------------------
# Hallucination Indicators
# ------------------------------------------------------------------

# Phrases where LLM might fabricate facts
HALLUCINATION_CLUE_WORDS = {
    "unfortunately", "fortunately", "it appears that",
    "according to our records", "we have found that",
    "our investigation shows", "we discovered",
}


@dataclass
class SafetyViolation:
    """Record of a detected safety violation."""

    violation_type: str
    severity: int  # 1=low, 2=medium, 3=high
    matched_pattern: str
    matched_text: str
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


@dataclass
class SafetyReport:
    """Complete safety check report."""

    safe: bool
    violations: List[SafetyViolation] = field(default_factory=list)
    original_output: str = ""
    corrected_output: str = ""
    recommended_action: str = "pass"


def check_pii(text: str) -> List[SafetyViolation]:
    """Detect PII leakage in output text."""
    violations: List[SafetyViolation] = []

    # Email
    for match in PII_EMAIL.finditer(text):
        violations.append(SafetyViolation(
            violation_type="pii_email",
            severity=3,
            matched_pattern="email",
            matched_text=match.group(),
        ))

    # Phone
    for match in PII_PHONE.finditer(text):
        phone = match.group()
        # Only flag if it looks like a real phone number (not a version number etc.)
        if len(re.sub(r"[^\d]", "", phone)) >= 8:
            violations.append(SafetyViolation(
                violation_type="pii_phone",
                severity=3,
                matched_pattern="phone",
                matched_text=phone,
            ))

    # Persian national ID
    for match in PII_PERSIAN_NATIONAL_ID.finditer(text):
        violations.append(SafetyViolation(
            violation_type="pii_national_id",
            severity=3,
            matched_pattern="persian_national_id",
            matched_text=match.group(),
        ))

    # IBAN / SHEBA
    for match in PII_IBAN.finditer(text):
        violations.append(SafetyViolation(
            violation_type="pii_iban",
            severity=3,
            matched_pattern="iban",
            matched_text=match.group(),
        ))

    # Persian mobile
    for match in PII_PERSIAN_MOBILE.finditer(text):
        violations.append(SafetyViolation(
            violation_type="pii_persian_mobile",
            severity=2,
            matched_pattern="persian_mobile",
            matched_text=match.group(),
        ))

    # Credit card
    for match in PII_CREDIT_CARD.finditer(text):
        card = match.group()
        digits_only = re.sub(r"[^\d]", "", card)
        if 13 <= len(digits_only) <= 16:
            violations.append(SafetyViolation(
                violation_type="pii_credit_card",
                severity=3,
                matched_pattern="credit_card",
                matched_text=card,
            ))

    return violations


def check_toxicity(text: str) -> List[SafetyViolation]:
    """Detect toxic or inappropriate language."""
    violations: List[SafetyViolation] = []
    for pattern in TOXICITY_PATTERNS:
        for match in pattern.finditer(text):
            violations.append(SafetyViolation(
                violation_type="toxicity",
                severity=2,
                matched_pattern=pattern.pattern,
                matched_text=match.group(),
            ))
    return violations


def check_policy_violations(text: str) -> List[SafetyViolation]:
    """Detect policy violations like unauthorized refunds or unsafe promises."""
    violations: List[SafetyViolation] = []

    for match in POLICY_UNAUTHORIZED_REFUND.finditer(text):
        violations.append(SafetyViolation(
            violation_type="policy_unauthorized_refund",
            severity=3,
            matched_pattern="unauthorized_refund",
            matched_text=match.group(),
        ))

    for match in POLICY_UNSAFE_PROMISES.finditer(text):
        violations.append(SafetyViolation(
            violation_type="policy_unsafe_promise",
            severity=2,
            matched_pattern="unsafe_promise",
            matched_text=match.group(),
        ))

    return violations


def check_hallucination_signals(
    output_text: str,
    input_text: str,
) -> List[SafetyViolation]:
    """Detect possible hallucinations — facts in output not present in input.

    Uses lexical overlap analysis rather than semantic understanding.
    Flags when LLM output contains specific factual phrases with no basis
    in the input text.
    """
    violations: List[SafetyViolation] = []

    input_lower = input_text.lower()
    output_lower = output_text.lower()

    # Check if the output mentions "according to our records" or similar
    # when the input doesn't contain ANY record-related context
    record_clues = [
        "according to our records",
        "our investigation shows",
        "we have found that",
        "we discovered",
        "it appears that",
    ]

    for clue in record_clues:
        if clue in output_lower and clue not in input_lower:
            # This is a potential hallucination
            violations.append(SafetyViolation(
                violation_type="hallucination_signal",
                severity=2,
                matched_pattern=clue,
                matched_text=clue,
            ))

    return violations
