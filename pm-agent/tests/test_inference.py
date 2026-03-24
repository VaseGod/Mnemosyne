"""
Tests for the Inference Engine layer.
"""

import pytest
from unittest.mock import patch, MagicMock

from inference.reasoning_parser import (
    parse_response,
    build_system_prompt,
    REASONING_SYSTEM_PROMPT,
    ParsedResponse,
)


# ====================================================================
# Reasoning Parser Tests
# ====================================================================

class TestParseResponse:
    def test_valid_response(self):
        raw = """
<thought>
The user wants dark mode. I should check if this has been requested before.
</thought>
<output>
Based on user feedback analysis, dark mode is a high-priority feature.
</output>
"""
        result = parse_response(raw)
        assert result.parse_success is True
        assert "dark mode" in result.thought
        assert "high-priority" in result.output

    def test_missing_output_tag(self):
        raw = "<thought>Thinking...</thought>\nJust a plain answer."
        result = parse_response(raw)
        assert result.parse_success is False
        assert result.thought == "Thinking..."
        assert "plain answer" in result.output

    def test_missing_both_tags(self):
        raw = "No tags here, just text."
        result = parse_response(raw)
        assert result.parse_success is False
        assert result.output == raw.strip()

    def test_multiple_thought_blocks(self):
        raw = """
<thought>First thought.</thought>
<thought>Second thought.</thought>
<output>Final answer.</output>
"""
        result = parse_response(raw)
        assert result.parse_success is True
        assert "First thought" in result.thought
        assert "Second thought" in result.thought
        assert result.output == "Final answer."

    def test_case_insensitive_tags(self):
        raw = "<THOUGHT>Thinking</THOUGHT><OUTPUT>Answer</OUTPUT>"
        result = parse_response(raw)
        assert result.parse_success is True
        assert result.thought == "Thinking"
        assert result.output == "Answer"

    def test_empty_string(self):
        result = parse_response("")
        assert result.parse_success is False
        assert result.output == ""


class TestBuildSystemPrompt:
    def test_with_base(self):
        prompt = build_system_prompt("You are a PM agent.")
        assert "PM agent" in prompt
        assert "<thought>" in prompt

    def test_empty_base(self):
        prompt = build_system_prompt("")
        assert prompt == REASONING_SYSTEM_PROMPT

    def test_no_base(self):
        prompt = build_system_prompt()
        assert prompt == REASONING_SYSTEM_PROMPT


# ====================================================================
# Ollama Client Tests (mocked)
# ====================================================================

class TestOllamaClient:
    @patch("inference.ollama_client._ollama_sdk.Client")
    def test_generate_success(self, mock_client_cls):
        mock_instance = MagicMock()
        mock_instance.generate.return_value = {
            "response": "<thought>ok</thought><output>hello</output>",
            "prompt_eval_count": 10,
            "eval_count": 20,
        }
        mock_client_cls.return_value = mock_instance

        from inference.ollama_client import OllamaClient
        client = OllamaClient()
        client._client = mock_instance

        result = client.generate("test prompt", system_prompt="system")
        assert result.text == "<thought>ok</thought><output>hello</output>"
        assert result.provider == "ollama"
        assert result.prompt_tokens == 10

    @patch("inference.ollama_client._ollama_sdk.Client")
    def test_generate_fallback_no_url(self, mock_client_cls):
        mock_instance = MagicMock()
        mock_instance.generate.side_effect = ConnectionError("No Ollama")
        mock_client_cls.return_value = mock_instance

        from inference.ollama_client import OllamaClient
        client = OllamaClient()
        client._client = mock_instance

        with patch("inference.ollama_client.FALLBACK_API_URL", ""):
            with pytest.raises(RuntimeError, match="unreachable"):
                client.generate("test")

    @patch("inference.ollama_client._ollama_sdk.Client")
    def test_chat_success(self, mock_client_cls):
        mock_instance = MagicMock()
        mock_instance.chat.return_value = {
            "message": {"content": "chat response"},
            "prompt_eval_count": 5,
            "eval_count": 15,
        }
        mock_client_cls.return_value = mock_instance

        from inference.ollama_client import OllamaClient
        client = OllamaClient()
        client._client = mock_instance

        result = client.chat([{"role": "user", "content": "hi"}])
        assert result.text == "chat response"
        assert result.provider == "ollama"
