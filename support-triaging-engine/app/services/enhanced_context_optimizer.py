"""Enhanced Context Optimizer — advanced compression for Persian support tickets.

Adds to the existing 4-layer pipeline:
  4.1 Semantic deduplication (lexical fingerprinting)
  4.2 Conversation turn compression
  4.3 Entity preservation mapping
  4.4 Persian-specific boilerplate removal
  4.5 Adaptive compression ratio
  4.6 Numeric signal extraction
  4.7 Safety-first truncation
"""

from __future__ import annotations

import re
from typing import Dict, List, Set, Tuple

from app.core.config import get_settings
from app.core.logging import get_logger

logger = get_logger(__name__)
settings = get_settings()

# Persian filler phrases to strip
PERSIAN_FILLER_PHRASES = [
    "لطفا", "خواهشا", "ممنون میشم", "اگه ممکنه",
    "در صورت امکان", "در اسرع وقت", "لطفاً", "خواهشاً",
    "ممنون میشم", "ممنون می‌شم", "خواهش میکنم", "خواهش می‌کنم",
    "ببخشید", "معذرت میخوام", "عذر میخوام",
    "سلام", "سلام وقت بخیر", "سلام وقتتون بخیر",
    "با سلام", "با عرض سلام", "با سلام و احترام",
    "ارادتمند", "ارادتمند شما", "با تشکر", "با سپاس",
    "پاینده باشید", "موفق باشید", "موید باشید",
]

# Persian closing phrases
PERSIAN_CLOSING_PHRASES = [
    "با تشکر", "با سپاس", "ارادتمند", "پاینده باشید",
    "موفق باشید", "موید باشید", "با احترام", "با تقدیم احترام",
    "سپاسگزارم", "متشکرم", "ممنون", "مرسی",
]

# Persian greeting patterns
PERSIAN_GREETING_PATTERNS = [
    r"^(سلام|سلام علیکم|سلام وقت بخیر|سلام وقتتون بخیر|درود|عرض سلام|با سلام)[\s,!]*$",
    r"^(روز|روزتون|وقت|وقتتون)\s+(بخیر|بخیر باشه|خوش)[\s,!]*$",
]

# Conversation turn markers
TURN_MARKERS = [
    r"^(Agent|Support|Customer|User|مشتری|کاربر|پشتیبان|اپراتور|مشاور)\s*[:：]\s*",
    r"^(Agent|Support|Customer|User|مشتری|کاربر|پشتیبان|اپراتور|مشاور)\s*[-–—]\s*",
]

# Persian numeric sequences (digits, timestamps, amounts)
PERSIAN_NUMERIC = re.compile(
    r"[\d\u06F0-\u06F9]+(?:[.,\u066B][\d\u06F0-\u06F9]+)*"
)

# Persian digits mapping
PERSIAN_DIGITS = str.maketrans(
    "۰۱۲۳۴۵۶۷۸۹",
    "0123456789",
)


class EnhancedContextOptimizer:
    """Advanced context optimizer with Persian-specific features."""

    def __init__(self, max_chars: int | None = None):
        self.max_chars = max_chars or settings.CONTEXT_MAX_CHARS

    # ------------------------------------------------------------------
    # 4.1 Semantic Deduplication
    # ------------------------------------------------------------------

    @staticmethod
    def _semantic_deduplicate(text: str) -> str:
        """Remove semantically repeated sentences using lexical fingerprints.

        Algorithm:
          1. Split into sentences
          2. For each sentence, extract content words (length > 3)
          3. Build fingerprint = frozenset(first 5 content words)
          4. Skip sentences that share a fingerprint (unless fingerprint has < 2 elements)
        """
        sentences = re.split(r"(?<=[.!?])\s+", text)
        if len(sentences) <= 2:
            return text

        seen_fingerprints: Set[frozenset] = set()
        result: List[str] = []

        for sentence in sentences:
            # Extract content words (length > 3, alphabetic)
            words = re.findall(r"[a-zA-Z\u0600-\u06FF]{4,}", sentence.lower())
            if len(words) < 2:
                # Too short to fingerprint — keep it
                result.append(sentence)
                continue

            # Build fingerprint from first 5 content words
            fingerprint = frozenset(words[:5])
            if len(fingerprint) < 2:
                result.append(sentence)
                continue

            if fingerprint in seen_fingerprints:
                logger.debug("Semantic dedup: skipping duplicate sentence")
                continue

            seen_fingerprints.add(fingerprint)
            result.append(sentence)

        return " ".join(result)

    # ------------------------------------------------------------------
    # 4.2 Conversation Turn Compression
    # ------------------------------------------------------------------

    @staticmethod
    def _compress_conversation_turns(text: str, keep_last_n: int = 3) -> str:
        """Compress conversation turns.

        - Detect "Agent:", "Customer:", "User:", "Support:" turns
        - Keep last N turns unchanged
        - From older turns, keep only those containing HIGH_PRIORITY_KEYWORDS
        """
        from app.services.context_optimizer import HIGH_PRIORITY_KEYWORDS

        lines = text.split("\n")
        turns: List[str] = []
        current_turn: List[str] = []
        current_speaker = ""

        for line in lines:
            # Detect turn boundaries
            is_new_turn = False
            for marker_pattern in TURN_MARKERS:
                if re.match(marker_pattern, line, re.IGNORECASE):
                    if current_turn:
                        turns.append("\n".join(current_turn))
                    current_turn = [line]
                    is_new_turn = True
                    break

            if not is_new_turn:
                current_turn.append(line)

        if current_turn:
            turns.append("\n".join(current_turn))

        if len(turns) <= keep_last_n:
            return text  # Already short enough

        # Keep last N turns intact
        recent = turns[-keep_last_n:]
        older = turns[:-keep_last_n]

        # From older turns, keep only those with high-priority keywords
        filtered_older: List[str] = []
        for turn in older:
            turn_lower = turn.lower()
            if any(kw in turn_lower for kw in HIGH_PRIORITY_KEYWORDS):
                filtered_older.append(turn)

        result = filtered_older + recent
        return "\n".join(result)

    # ------------------------------------------------------------------
    # 4.3 Entity Preservation Mapping
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_preserve_entities(text: str) -> Tuple[str, Dict[str, str]]:
        """Extract and replace entities with placeholders.

        Preserves: order IDs, amounts, URLs, emails, Persian numeric sequences.
        Returns (compressed_text, mapping_dict).
        """
        mapping: Dict[str, str] = {}
        counter = 0

        # Order IDs (INV-XXXX, ORD-XXXX, etc.)
        def replace_order_id(match):
            nonlocal counter
            key = f"{{ENTITY_ORDER_{counter}}}"
            mapping[key] = match.group()
            counter += 1
            return key

        text = re.sub(
            r"\b(?:INV|ORD|TKT|REF|PAY)-\d{4,}\b",
            replace_order_id,
            text,
            flags=re.IGNORECASE,
        )

        # URLs
        def replace_url(match):
            nonlocal counter
            key = f"{{ENTITY_URL_{counter}}}"
            mapping[key] = match.group()
            counter += 1
            return key

        text = re.sub(r"https?://[^\s]+", replace_url, text)

        # Emails
        def replace_email(match):
            nonlocal counter
            key = f"{{ENTITY_EMAIL_{counter}}}"
            mapping[key] = match.group()
            counter += 1
            return key

        text = re.sub(
            r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}",
            replace_email,
            text,
        )

        # Persian numeric sequences (amounts, timestamps)
        def replace_persian_numeric(match):
            nonlocal counter
            key = f"{{ENTITY_NUM_{counter}}}"
            mapping[key] = match.group()
            counter += 1
            return key

        text = re.sub(
            r"[\d\u06F0-\u06F9]+(?:[.,\u066B][\d\u06F0-\u06F9]+)*",
            replace_persian_numeric,
            text,
        )

        return (text, mapping)

    @staticmethod
    def _restore_entities(text: str, mapping: Dict[str, str]) -> str:
        """Restore preserved entities from mapping back into text."""
        for placeholder, original in mapping.items():
            text = text.replace(placeholder, original)
        return text

    # ------------------------------------------------------------------
    # 4.4 Persian-Specific Optimization
    # ------------------------------------------------------------------

    @staticmethod
    def _strip_persian_boilerplate(text: str) -> str:
        """Remove Persian filler phrases, greetings, and closings.

        Handles:
          - Persian greetings (سلام, درود, etc.)
          - Persian closings (با تشکر, با سپاس, etc.)
          - Persian filler phrases (لطفا, خواهشا, etc.)
          - ZWNJ and mixed Unicode
        """
        lines = text.split("\n")
        cleaned: List[str] = []

        for line in lines:
            stripped = line.strip()

            # Skip Persian greetings
            if any(re.match(p, stripped) for p in PERSIAN_GREETING_PATTERNS):
                continue

            # Skip Persian closings
            if any(p in stripped for p in PERSIAN_CLOSING_PHRASES):
                continue

            # Remove Persian filler phrases from the line
            for filler in PERSIAN_FILLER_PHRASES:
                stripped = stripped.replace(filler, "")

            # Normalize ZWNJ (zero-width non-joiner)
            stripped = stripped.replace("\u200c", " ")

            if stripped.strip():
                cleaned.append(stripped)

        return "\n".join(cleaned)

    # ------------------------------------------------------------------
    # 4.5 Adaptive Compression Ratio
    # ------------------------------------------------------------------

    def _adaptive_compress(self, text: str) -> str:
        """Apply adaptive compression based on input length.

        Longer inputs get more aggressive compression.
        """
        input_len = len(text)

        if input_len < 500:
            # Short text — minimal compression
            return text
        elif input_len < 1500:
            # Medium text — moderate compression
            return self._semantic_deduplicate(text)
        else:
            # Long text — aggressive compression
            text = self._semantic_deduplicate(text)
            text = self._compress_conversation_turns(text)
            return text

    # ------------------------------------------------------------------
    # 4.6 Numeric Signal Extraction
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_numeric_signals(text: str) -> List[str]:
        """Extract and preserve numeric sequences (Persian or English digits).

        Returns list of numeric tokens found in the text.
        """
        # Normalize Persian digits to English
        normalized = text.translate(PERSIAN_DIGITS)
        # Find all numeric sequences
        numbers = re.findall(r"\d+", normalized)
        return numbers

    # ------------------------------------------------------------------
    # 4.7 Safety-first Truncation
    # ------------------------------------------------------------------

    def _safe_truncate_with_entities(self, text: str, mapping: Dict[str, str]) -> str:
        """Truncate text safely, ensuring preserved entities survive.

        Moves preserved entities, stack traces, and errors to the top
        before truncation.
        """
        if len(text) <= self.max_chars:
            return text

        # Extract critical lines (errors, stack traces, entities)
        lines = text.split("\n")
        critical_lines: List[str] = []
        normal_lines: List[str] = []

        for line in lines:
            line_lower = line.lower()
            if any(kw in line_lower for kw in ["error", "fail", "crash", "exception", "traceback", "stack trace"]):
                critical_lines.append(line)
            elif any(kw in line_lower for kw in ["order", "invoice", "payment", "refund", "amount"]):
                critical_lines.append(line)
            else:
                normal_lines.append(line)

        # Build result: critical first, then normal
        result_lines = critical_lines + normal_lines
        result = "\n".join(result_lines)

        if len(result) <= self.max_chars:
            return result

        # Still too long — truncate at paragraph boundary
        truncated = result[: self.max_chars]
        last_newline = truncated.rfind("\n")
        last_period = truncated.rfind(". ")
        last_space = truncated.rfind(" ")

        for boundary in (last_newline, last_period, last_space):
            if boundary > self.max_chars * 0.7:
                truncated = truncated[: boundary + 1]
                break

        return truncated.rstrip() + "\n\n[Content truncated]"

    # ------------------------------------------------------------------
    # Full optimization pipeline
    # ------------------------------------------------------------------

    def optimize(self, text: str) -> str:
        """Run the full enhanced optimization pipeline."""
        if not text or not text.strip():
            return ""

        # Step 1: Persian boilerplate removal
        text = self._strip_persian_boilerplate(text)

        # Step 2: Extract and preserve entities
        text, entity_mapping = self._extract_preserve_entities(text)

        # Step 3: Semantic deduplication
        text = self._semantic_deduplicate(text)

        # Step 4: Conversation turn compression
        text = self._compress_conversation_turns(text)

        # Step 5: Adaptive compression
        text = self._adaptive_compress(text)

        # Step 6: Safety-first truncation
        text = self._safe_truncate_with_entities(text, entity_mapping)

        # Step 7: Restore preserved entities
        text = self._restore_entities(text, entity_mapping)

        return text.strip()