"""Unit tests for the OutputGuard (raw JSON validation path).

Tests the validate_raw_output method which validates/repairs
raw LLM JSON output against a Pydantic schema.
"""

import json

import pytest
from pydantic import BaseModel, ValidationError

from app.core.exceptions import StructuredOutputFailure
from app.services.output_guard import OutputGuard


class _TestSchema(BaseModel):
    name: str
    value: int


class TestOutputGuard:
    """Tests for the OutputGuard validate_raw_output method."""

    def setup_method(self):
        self.guard = OutputGuard(max_retries=3)

    # ------------------------------------------------------------------
    # Happy path
    # ------------------------------------------------------------------

    @pytest.mark.asyncio
    async def test_valid_json_first_try(self):
        result = await self.guard.validate_raw_output(
            '{"name": "test", "value": 42}', _TestSchema,
        )
        assert result.name == "test"
        assert result.value == 42

    @pytest.mark.asyncio
    async def test_json_repair_trailing_comma(self):
        result = await self.guard.validate_raw_output(
            '{"name": "test", "value": 42,}', _TestSchema,
        )
        assert result.name == "test"
        assert result.value == 42

    @pytest.mark.asyncio
    async def test_json_from_code_block(self):
        result = await self.guard.validate_raw_output(
            '```json\n{"name": "test", "value": 42}\n```', _TestSchema,
        )
        assert result.name == "test"
        assert result.value == 42

    @pytest.mark.asyncio
    async def test_single_quote_repair(self):
        result = await self.guard.validate_raw_output(
            "{'name': 'test', 'value': 42}", _TestSchema,
        )
        assert result.name == "test"
        assert result.value == 42

    # ------------------------------------------------------------------
    # Retry behavior (no LLM to re-call, so repair must handle)
    # ------------------------------------------------------------------

    @pytest.mark.asyncio
    async def test_validation_error_repaired_by_repair(self):
        # Missing required field — repair can't invent 'value', so this fails fast
        with pytest.raises(StructuredOutputFailure):
            await self.guard.validate_raw_output(
                '{"name": "partial"}', _TestSchema,
            )

    @pytest.mark.asyncio
    async def test_fails_after_max_retries(self):
        # repair cannot fix this
        with pytest.raises(StructuredOutputFailure):
            await self.guard.validate_raw_output(
                "this is not json at all, just garbage {", _TestSchema,
            )

    # ------------------------------------------------------------------
    # Static helpers
    # ------------------------------------------------------------------

    def test_extract_json_direct(self):
        result = OutputGuard._extract_json('{"key": "val"}')
        assert result == {"key": "val"}

    def test_extract_json_from_code_block(self):
        result = OutputGuard._extract_json('```json\n{"key": "val"}\n```')
        assert result == {"key": "val"}

    def test_extract_json_from_text(self):
        result = OutputGuard._extract_json('Here is the result: {"key": "val"} end.')
        assert result == {"key": "val"}

    def test_extract_json_raises_on_invalid(self):
        with pytest.raises(json.JSONDecodeError):
            OutputGuard._extract_json("no json here at all")

    def test_repair_json_trailing_comma(self):
        result = OutputGuard._repair_json('{"a": 1,}')
        assert result == {"a": 1}

    def test_repair_json_returns_none_for_garbage(self):
        result = OutputGuard._repair_json("complete garbage")
        assert result is None
