"""Custom application exceptions with clear hierarchy."""


class TriageEngineError(Exception):
    """Base exception for the triage engine."""


class InvalidTicketError(TriageEngineError):
    """Raised when ticket input is invalid (empty, malformed)."""


class ContextOptimizationError(TriageEngineError):
    """Raised when context optimization fails."""


class EmbeddingError(TriageEngineError):
    """Raised when embedding generation fails."""


class VectorStoreError(TriageEngineError):
    """Raised when ChromaDB operations fail."""


class CacheError(TriageEngineError):
    """Raised when cache operations fail."""


class LLMProviderError(TriageEngineError):
    """Raised when the LLM provider is unavailable or times out."""


class LLMTimeoutError(LLMProviderError):
    """Raised when LLM request times out."""


class LLMAuthenticationError(LLMProviderError):
    """Raised when LLM API key is invalid."""


class StructuredOutputFailure(TriageEngineError):
    """Raised when LLM fails to produce valid structured output after all retries."""


class OutputRepairFailure(StructuredOutputFailure):
    """Raised when JSON repair also fails."""


class SafetyViolationError(TriageEngineError):
    """Raised when output safety check detects a violation."""


class PIIDetectionError(SafetyViolationError):
    """Raised when PII (emails, phone, national IDs) is detected in output."""


class ToxicityError(SafetyViolationError):
    """Raised when toxic or inappropriate content is detected in output."""


class HallucinationDetectedError(SafetyViolationError):
    """Raised when LLM output claims facts not present in the input."""


class PolicyViolationError(SafetyViolationError):
    """Raised when output violates business policies (e.g. unauthorized refunds)."""
