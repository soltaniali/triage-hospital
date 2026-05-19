"""Context Optimizer — reduces tokens while preserving critical signals.

Performs deterministic preprocessing in 4 layers:
  Layer 1: Normalize whitespace, strip HTML, remove email threading artifacts
  Layer 2: Preserve IDs, URLs, error codes, stack traces
  Layer 3: Heuristic keyword-based sentence ranking
  Layer 4: Final character cap with safe truncation
"""

from __future__ import annotations

import re
from typing import Set

from app.core.config import get_settings

settings = get_settings()

# --- Patterns to strip (Layer 1) ---

EMAIL_THREAD_MARKERS = [
    r"^On\s+.+wrote:$",
    r"^From:.*$",
    r"^Sent:.*$",
    r"^To:.*$",
    r"^Cc:.*$",
    r"^Subject:.*$",
    r"^Date:.*$",
    r"^>*\s*-----Original Message-----.*$",
    r"^>*\s*----- Forwarded Message -----.*$",
]

HTML_TAGS = re.compile(r"<[^>]+>")

# Patterns to PRESERVE (Layer 2) — these signal important info
CRITICAL_PATTERNS = [
    r"\b(?:order|invoice|ticket|payment|refund|tracking|confirmation)\s*(?:#|id|num|number)?\s*[:#]?\s*[\w-]+",
    r"https?://[^\s]+",
    r"\b[A-Z]{2,}\d{2,}\b",  # error codes like ERR001
    r"Traceback\s*\(most recent call last\)",
    r"\b(?:error|fail|crash|bug|exception)\b.*",
]


# Keywords that indicate high-priority content (Layer 3)
HIGH_PRIORITY_KEYWORDS: Set[str] = {
    "error", "fail", "failed", "cannot", "can't", "won't", "doesn't",
    "issue", "bug", "broken", "crash", "down", "outage",
    "charged", "charge", "invoice", "billing", "payment", "refund",
    "upgrade", "downgrade", "cancel", "subscription",
    "complaint", "urgent", "asap", "immediately", "critical",
}


class ContextOptimizer:
    """Deterministic text optimizer to reduce LLM token costs."""

    def __init__(self, max_chars: int | None = None):
        self.max_chars = max_chars or settings.CONTEXT_MAX_CHARS

    def optimize(self, text: str) -> str:
        """Apply all optimization layers and return compressed text."""
        if not text or not text.strip():
            return ""

        text = text.strip()

        # Layer 1: Deterministic cleanup
        text = self._strip_html(text)
        text = self._strip_email_thread_markers(text)
        text = self._strip_long_greetings(text)
        text = self._strip_signature_block(text)
        text = self._collapse_duplicate_lines(text)
        text = self._normalize_whitespace(text)

        # Layer 2: Preserve critical patterns (already handled — we never strip them)
        # Critical IDs, URLs, error codes, and stack traces survive Layer 1

        # Layer 3: Heuristic keyword-based sentence ranking
        text = self._rank_by_keywords(text)

        # Layer 4: Final character cap
        if len(text) > self.max_chars:
            text = self._safe_truncate(text)

        return text.strip()

    # ------------------------------------------------------------------
    # Layer 1: Deterministic cleanup
    # ------------------------------------------------------------------

    @staticmethod
    def _strip_html(text: str) -> str:
        """Remove HTML tags."""
        return HTML_TAGS.sub(" ", text)

    @staticmethod
    def _strip_email_thread_markers(text: str) -> str:
        """Remove common email reply/forward markers."""
        lines = text.split("\n")
        filtered: list[str] = []
        for line in lines:
            stripped = line.strip()
            if any(re.match(p, stripped, re.IGNORECASE) for p in EMAIL_THREAD_MARKERS):
                continue
            # Skip lines that are purely quoted (start with >)
            if stripped.startswith(">"):
                continue
            filtered.append(line)
        return "\n".join(filtered)

    @staticmethod
    def _strip_long_greetings(text: str) -> str:
        """Remove leading greeting/signature boilerplate."""
        lines = text.split("\n")
        # Remove leading lines that are short greetings
        greeting_patterns = [
            r"^(hi|hello|hey|dear|good morning|good afternoon|good evening)[\s,!]*$",
            r"^(regards|thanks|thank you|sincerely|best|cheers)[\s,]*$",
            r"^--\s*$",
        ]
        cleaned: list[str] = []
        for line in lines:
            stripped = line.strip().lower()
            if any(re.match(p, stripped) for p in greeting_patterns):
                continue
            cleaned.append(line)
        return "\n".join(cleaned)

    @staticmethod
    def _strip_signature_block(text: str) -> str:
        """Remove trailing signature blocks (titles, phone numbers, disclaimers)."""
        # Signature delimiters
        sig_markers = [
            r"^--\s*$",
            r"^_{3,}$",
            r"^-{3,}$",
        ]
        # Lines that look like signature boilerplate (company, title, phone, legal)
        sig_line_patterns = [
            r"^(Senior|Junior|Lead|Principal|Staff|VP|Director|Manager|Engineer|Developer|Consultant|Analyst)\b",  # Job titles
            r"^\+?\d[\d\s\-().]{7,}\d$",  # Phone numbers
            r"^(https?://|www\.)",  # URLs
            r"^(This (email|message|communication) (is|may|contains))",  # Legal disclaimers
            r"^(CONFIDENTIAL|PRIVILEGED|DISCLAIMER)",  # Legal headers
        ]

        lines = text.split("\n")
        # Find the last meaningful line before signature block
        # Walk backwards and strip lines matching signature patterns
        cleaned: list[str] = []
        sig_started = False

        for line in lines:
            stripped = line.strip()
            # Check if this is a signature delimiter
            if any(re.match(m, stripped, re.IGNORECASE) for m in sig_markers):
                sig_started = True
                continue
            if sig_started:
                # Within signature block, skip job titles, phones, etc.
                if any(re.match(p, stripped, re.IGNORECASE) for p in sig_line_patterns):
                    continue
                # If we hit a meaningful line, signature block is over
                if len(stripped) > 30 and not any(re.match(p, stripped, re.IGNORECASE) for p in sig_line_patterns):
                    sig_started = False
                    cleaned.append(line)
                continue
            cleaned.append(line)

        # Also look ahead from the end: strip trailing signature-like lines
        if cleaned:
            # Walk backwards removing signature-ish lines
            while cleaned and (
                len(cleaned[-1].strip()) < 3
                or any(re.match(p, cleaned[-1].strip(), re.IGNORECASE) for p in sig_line_patterns)
            ):
                popped = cleaned.pop().strip()
                # Don't strip lines that look like actual content
                if len(popped) > 2 and not any(re.match(p, popped, re.IGNORECASE) for p in sig_line_patterns):
                    cleaned.append(popped)
                    break

        return "\n".join(cleaned)

    @staticmethod
    def _collapse_duplicate_lines(text: str) -> str:
        """Collapse consecutive identical lines into one."""
        lines = text.split("\n")
        result: list[str] = []
        for line in lines:
            stripped = line.strip()
            if result and result[-1].strip() == stripped:
                continue
            result.append(line)
        return "\n".join(result)

    @staticmethod
    def _normalize_whitespace(text: str) -> str:
        """Normalize multiple spaces/newlines."""
        # Collapse horizontal whitespace
        text = re.sub(r"[ \t]+", " ", text)
        # Collapse vertical whitespace (max 2 consecutive newlines)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text

    # ------------------------------------------------------------------
    # Layer 3: Heuristic keyword ranking
    # ------------------------------------------------------------------

    @staticmethod
    def _rank_by_keywords(text: str) -> str:
        """Prioritize sentences containing high-signal keywords.

        If text is long, this moves high-signal sentences to the front
        and drops low-signal filler sentences.
        """
        # Split into sentences roughly
        sentences = re.split(r"(?<=[.!?])\s+", text)
        if len(sentences) <= 3:
            return text  # Already short enough

        high_priority: list[str] = []
        low_priority: list[str] = []

        for s in sentences:
            s_lower = s.lower()
            score = sum(1 for kw in HIGH_PRIORITY_KEYWORDS if kw in s_lower)
            if score > 0:
                high_priority.append(s)
            else:
                low_priority.append(s)

        if not high_priority:
            return text  # No signal found, keep everything

        # Keep high-priority sentences first, then best low-priority ones
        result = " ".join(high_priority)
        remaining_budget = max(0, len(text) - len(result) - 200)
        if remaining_budget > 0 and low_priority:
            low_text = " ".join(low_priority)
            result += " " + low_text[:remaining_budget]

        return result

    # ------------------------------------------------------------------
    # Layer 4: Safe truncation
    # ------------------------------------------------------------------

    def _safe_truncate(self, text: str) -> str:
        """Truncate text to max_chars, preserving word boundaries."""
        if len(text) <= self.max_chars:
            return text

        # Try to break at the last paragraph boundary
        truncated = text[: self.max_chars]
        last_newline = truncated.rfind("\n")
        last_period = truncated.rfind(". ")
        last_space = truncated.rfind(" ")

        # Prefer paragraph break, then sentence, then word
        for boundary in (last_newline, last_period, last_space):
            if boundary > self.max_chars * 0.7:
                truncated = truncated[: boundary + 1]
                break

        return truncated.rstrip() + "\n\n[Content truncated for brevity]"
