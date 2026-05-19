"""LLM Tool / Function Calling schemas using Pydantic v2.

These define the structured tools that the LLM can invoke.
The LLM is forced to output valid structured objects matching these schemas
via OpenAI Function Calling / Anthropic Tool Use protocol.
"""

from __future__ import annotations

from typing import Optional, List

from pydantic import BaseModel, Field


# ------------------------------------------------------------------
# Tool 1: classify_ticket
# ------------------------------------------------------------------

class ClassifyTicketTool(BaseModel):
    """Tool: classify_ticket — categorize the support ticket."""

    category: str = Field(
        ...,
        description="Primary category of the ticket. Must be one of: "
        "'فنی و باگ', 'مالی و فاکتور', 'فروش و ارتقا', 'شکایات'",
    )
    subcategory: str = Field(
        ...,
        min_length=1,
        max_length=200,
        description="Specific subcategory within the primary category (English)",
    )
    en_summary: str = Field(
        ...,
        min_length=1,
        max_length=500,
        description="Summary of the ticket in English, maximum 2 sentences",
    )
    priority: int = Field(
        ...,
        ge=1,
        le=5,
        description="Priority level: 1=low, 5=critical",
    )
    confidence: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Confidence score for this classification, between 0.0 and 1.0",
    )

    @classmethod
    def tool_name(cls) -> str:
        return "classify_ticket"

    @classmethod
    def tool_description(cls) -> str:
        return "Classify a support ticket with category, subcategory, priority, and confidence."

    @classmethod
    def openai_function_spec(cls) -> dict:
        """Return the OpenAI Function Calling specification for this tool."""
        return {
            "type": "function",
            "function": {
                "name": cls.tool_name(),
                "description": cls.tool_description(),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "category": {
                            "type": "string",
                            "enum": [
                                "فنی و باگ",
                                "مالی و فاکتور",
                                "فروش و ارتقا",
                                "شکایات",
                            ],
                            "description": "Primary category of the ticket",
                        },
                        "subcategory": {
                            "type": "string",
                            "description": "Specific subcategory in English",
                        },
                        "en_summary": {
                            "type": "string",
                            "description": "Summary of the ticket in English, maximum 2 sentences",
                        },
                        "priority": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": 5,
                            "description": "Priority 1-5",
                        },
                        "confidence": {
                            "type": "number",
                            "minimum": 0.0,
                            "maximum": 1.0,
                            "description": "Confidence score 0.0-1.0",
                        },
                    },
                    "required": ["category", "subcategory", "en_summary", "priority", "confidence"],
                },
            },
        }


# ------------------------------------------------------------------
# Tool 2: extract_entities
# ------------------------------------------------------------------

class ExtractEntitiesTool(BaseModel):
    """Tool: extract_entities — extract structured entities from the ticket."""

    order_id: Optional[str] = Field(
        None,
        description="Order or invoice ID found in the ticket text, e.g. INV-2026-0982",
    )
    amount: Optional[float] = Field(
        None,
        ge=0,
        description="Monetary amount mentioned in the ticket, if any",
    )
    customer_id: Optional[str] = Field(
        None,
        description="Customer identifier, if present in the ticket",
    )
    detected_bugs: List[str] = Field(
        default_factory=list,
        description="List of detected bugs or technical errors mentioned in the ticket (e.g. 'NullPointerException', 'Payment Gateway error')",
    )

    @classmethod
    def tool_name(cls) -> str:
        return "extract_entities"

    @classmethod
    def tool_description(cls) -> str:
        return "Extract key entities (order_id, amount, customer_id, detected_bugs) from the ticket."

    @classmethod
    def openai_function_spec(cls) -> dict:
        return {
            "type": "function",
            "function": {
                "name": cls.tool_name(),
                "description": cls.tool_description(),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "order_id": {
                            "type": ["string", "null"],
                            "description": "Order or invoice ID",
                        },
                        "amount": {
                            "type": ["number", "null"],
                            "description": "Monetary amount",
                        },
                        "customer_id": {
                            "type": ["string", "null"],
                            "description": "Customer identifier",
                        },
                        "detected_bugs": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "List of detected bugs or technical errors",
                        },
                    },
                    "required": ["order_id", "amount", "customer_id", "detected_bugs"],
                },
            },
        }


# ------------------------------------------------------------------
# Tool 3: generate_response
# ------------------------------------------------------------------

class GenerateResponseTool(BaseModel):
    """Tool: generate_response — produce a draft support response."""

    response_text: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="Draft response text for the support agent (English)",
    )
    tone: str = Field(
        ...,
        description="Response tone: 'empathetic', 'professional', 'urgent', 'informational'",
    )
    requires_escalation: bool = Field(
        False,
        description="Whether this ticket should be escalated to a human reviewer",
    )

    @classmethod
    def tool_name(cls) -> str:
        return "generate_response"

    @classmethod
    def tool_description(cls) -> str:
        return "Generate a draft support response with tone and escalation flag."

    @classmethod
    def openai_function_spec(cls) -> dict:
        return {
            "type": "function",
            "function": {
                "name": cls.tool_name(),
                "description": cls.tool_description(),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "response_text": {
                            "type": "string",
                            "description": "Draft response text in English",
                        },
                        "tone": {
                            "type": "string",
                            "enum": ["empathetic", "professional", "urgent", "informational"],
                            "description": "Response tone",
                        },
                        "requires_escalation": {
                            "type": "boolean",
                            "description": "Whether escalation is needed",
                        },
                    },
                    "required": ["response_text", "tone", "requires_escalation"],
                },
            },
        }


# ------------------------------------------------------------------
# All available tools registry
# ------------------------------------------------------------------

ALL_TOOLS: list[type[BaseModel]] = [
    ClassifyTicketTool,
    ExtractEntitiesTool,
    GenerateResponseTool,
]

ALL_TOOL_NAMES: set[str] = {t.tool_name() for t in ALL_TOOLS}


def get_openai_tools_spec() -> list[dict]:
    """Return the complete OpenAI tools specification for all tools."""
    return [
        ClassifyTicketTool.openai_function_spec(),
        ExtractEntitiesTool.openai_function_spec(),
        GenerateResponseTool.openai_function_spec(),
    ]


def parse_tool_call(tool_name: str, arguments: dict) -> BaseModel:
    """Parse a raw tool call into its Pydantic model.

    Args:
        tool_name: The name of the tool that was called.
        arguments: The raw arguments dict from the LLM.

    Returns:
        Instantiated and validated Pydantic model.

    Raises:
        ValueError: If tool_name is unknown or validation fails.
    """
    tool_map: dict[str, type[BaseModel]] = {
        ClassifyTicketTool.tool_name(): ClassifyTicketTool,
        ExtractEntitiesTool.tool_name(): ExtractEntitiesTool,
        GenerateResponseTool.tool_name(): GenerateResponseTool,
    }

    model_cls = tool_map.get(tool_name)
    if model_cls is None:
        raise ValueError(f"Unknown tool name: {tool_name}. Allowed: {list(tool_map)}")

    return model_cls(**arguments)
