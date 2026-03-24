"""
Ollama API client wrapper.

Provides synchronous inference via the local Ollama API endpoint.
Falls back to an OpenAI-compatible API if Ollama is unreachable.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import httpx
import ollama as _ollama_sdk

from config import (
    OLLAMA_HOST,
    OLLAMA_MODEL,
    OLLAMA_MAX_TOKENS,
    OLLAMA_TEMPERATURE,
    FALLBACK_API_URL,
    FALLBACK_API_KEY,
    FALLBACK_MODEL,
)

logger = logging.getLogger(__name__)


@dataclass
class InferenceResponse:
    """Raw response from the inference engine."""
    text: str
    model: str
    provider: str  # "ollama" | "fallback"
    prompt_tokens: int = 0
    completion_tokens: int = 0


class OllamaClient:
    """Wrapper around the local Ollama endpoint with web-API fallback."""

    def __init__(
        self,
        host: str = OLLAMA_HOST,
        model: str = OLLAMA_MODEL,
        temperature: float = OLLAMA_TEMPERATURE,
        max_tokens: int = OLLAMA_MAX_TOKENS,
    ):
        self.host = host.rstrip("/")
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._client = _ollama_sdk.Client(host=self.host)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def generate(
        self,
        prompt: str,
        system_prompt: str = "",
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> InferenceResponse:
        """Generate a completion. Tries Ollama first, then fallback API."""
        temp = temperature if temperature is not None else self.temperature
        tokens = max_tokens if max_tokens is not None else self.max_tokens

        try:
            return self._ollama_generate(prompt, system_prompt, temp, tokens)
        except Exception as exc:
            logger.warning("Ollama unavailable (%s), attempting fallback…", exc)
            if FALLBACK_API_URL:
                return self._fallback_generate(prompt, system_prompt, temp, tokens)
            raise RuntimeError(
                f"Ollama unreachable and no fallback configured: {exc}"
            ) from exc

    def chat(
        self,
        messages: list[dict],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> InferenceResponse:
        """Multi-turn chat. Tries Ollama first, then fallback API."""
        temp = temperature if temperature is not None else self.temperature
        tokens = max_tokens if max_tokens is not None else self.max_tokens

        try:
            return self._ollama_chat(messages, temp, tokens)
        except Exception as exc:
            logger.warning("Ollama chat unavailable (%s), attempting fallback…", exc)
            if FALLBACK_API_URL:
                return self._fallback_chat(messages, temp, tokens)
            raise RuntimeError(
                f"Ollama unreachable and no fallback configured: {exc}"
            ) from exc

    # ------------------------------------------------------------------
    # Ollama backends
    # ------------------------------------------------------------------

    def _ollama_generate(
        self, prompt: str, system_prompt: str, temperature: float, max_tokens: int
    ) -> InferenceResponse:
        response = self._client.generate(
            model=self.model,
            prompt=prompt,
            system=system_prompt,
            options={"temperature": temperature, "num_predict": max_tokens},
        )
        return InferenceResponse(
            text=response["response"],
            model=self.model,
            provider="ollama",
            prompt_tokens=response.get("prompt_eval_count", 0),
            completion_tokens=response.get("eval_count", 0),
        )

    def _ollama_chat(
        self, messages: list[dict], temperature: float, max_tokens: int
    ) -> InferenceResponse:
        response = self._client.chat(
            model=self.model,
            messages=messages,
            options={"temperature": temperature, "num_predict": max_tokens},
        )
        msg = response["message"]
        return InferenceResponse(
            text=msg["content"],
            model=self.model,
            provider="ollama",
            prompt_tokens=response.get("prompt_eval_count", 0),
            completion_tokens=response.get("eval_count", 0),
        )

    # ------------------------------------------------------------------
    # Fallback (OpenAI-compatible API)
    # ------------------------------------------------------------------

    def _fallback_generate(
        self, prompt: str, system_prompt: str, temperature: float, max_tokens: int
    ) -> InferenceResponse:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        return self._fallback_chat(messages, temperature, max_tokens)

    def _fallback_chat(
        self, messages: list[dict], temperature: float, max_tokens: int
    ) -> InferenceResponse:
        headers = {"Content-Type": "application/json"}
        if FALLBACK_API_KEY:
            headers["Authorization"] = f"Bearer {FALLBACK_API_KEY}"

        model = FALLBACK_MODEL or self.model
        payload = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }

        with httpx.Client(timeout=120) as http:
            r = http.post(
                f"{FALLBACK_API_URL}/v1/chat/completions",
                json=payload,
                headers=headers,
            )
            r.raise_for_status()
            data = r.json()

        choice = data["choices"][0]["message"]["content"]
        usage = data.get("usage", {})
        return InferenceResponse(
            text=choice,
            model=model,
            provider="fallback",
            prompt_tokens=usage.get("prompt_tokens", 0),
            completion_tokens=usage.get("completion_tokens", 0),
        )
