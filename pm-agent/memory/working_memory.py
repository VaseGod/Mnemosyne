"""
Working Memory — Dynamic context window management.

Maintains a rolling window of messages, automatically summarizing
older content when the window approaches the configured token limit.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Optional

from config import WORKING_MEMORY_MAX_TOKENS

logger = logging.getLogger(__name__)


@dataclass
class Message:
    """A single message in the conversation."""
    role: str           # "system" | "user" | "assistant" | "tool"
    content: str
    timestamp: float = field(default_factory=time.time)
    token_estimate: int = 0

    def __post_init__(self):
        if self.token_estimate == 0:
            # Rough estimate: 1 token ≈ 4 characters
            self.token_estimate = max(1, len(self.content) // 4)


class WorkingMemory:
    """
    Manages a token-bounded context window.

    When the total token count exceeds `max_tokens`, older messages are
    compressed via an LLM-generated summary.
    """

    def __init__(
        self,
        max_tokens: int = WORKING_MEMORY_MAX_TOKENS,
        summary_ratio: float = 0.3,
    ):
        self.max_tokens = max_tokens
        self.summary_ratio = summary_ratio  # compress when at this % of max
        self._messages: list[Message] = []
        self._summary: str = ""
        self._inference_fn: Optional[callable] = None

    # ------------------------------------------------------------------
    # Configuration
    # ------------------------------------------------------------------

    def set_inference_fn(self, fn: callable) -> None:
        """
        Register the function used to generate summaries.

        Signature: fn(prompt: str) -> str
        """
        self._inference_fn = fn

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def add_message(self, role: str, content: str) -> None:
        """Append a message, compressing if necessary."""
        msg = Message(role=role, content=content)
        self._messages.append(msg)

        if self._total_tokens() > self.max_tokens:
            self._compress()

    def get_context(self) -> list[dict]:
        """
        Return the current context window as a list of message dicts
        suitable for LLM chat APIs.
        """
        result = []
        if self._summary:
            result.append({
                "role": "system",
                "content": f"[Conversation summary so far]\n{self._summary}",
            })
        for m in self._messages:
            result.append({"role": m.role, "content": m.content})
        return result

    def get_message_count(self) -> int:
        return len(self._messages)

    def get_token_count(self) -> int:
        return self._total_tokens()

    def clear(self) -> None:
        """Reset the working memory entirely."""
        self._messages.clear()
        self._summary = ""

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _total_tokens(self) -> int:
        summary_tokens = len(self._summary) // 4 if self._summary else 0
        return summary_tokens + sum(m.token_estimate for m in self._messages)

    def _compress(self) -> None:
        """Summarize the oldest messages to free up token budget."""
        if len(self._messages) <= 2:
            return  # nothing meaningful to compress

        # Take the older half of messages
        split = len(self._messages) // 2
        old_msgs = self._messages[:split]
        self._messages = self._messages[split:]

        old_text = "\n".join(
            f"[{m.role}]: {m.content}" for m in old_msgs
        )

        if self._inference_fn:
            prompt = (
                "Summarize the following conversation concisely, "
                "preserving all key facts, decisions, and action items:\n\n"
                f"{old_text}"
            )
            try:
                new_summary = self._inference_fn(prompt)
            except Exception as exc:
                logger.warning("Summary generation failed: %s", exc)
                new_summary = old_text[:500] + "…"
        else:
            # Fallback: brute truncation
            new_summary = old_text[:500] + "…"

        if self._summary:
            self._summary = f"{self._summary}\n\n{new_summary}"
        else:
            self._summary = new_summary

        logger.info(
            "Compressed %d messages → summary (%d tokens). "
            "Remaining: %d messages, %d total tokens.",
            len(old_msgs),
            len(self._summary) // 4,
            len(self._messages),
            self._total_tokens(),
        )
