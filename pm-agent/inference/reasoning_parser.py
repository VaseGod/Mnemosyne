"""
Reasoning parser — forces and extracts <thought>/<output> tags.

The system prompt instructs the model to always wrap its internal
chain-of-thought inside <thought>…</thought> and its final answer
inside <output>…</output>.  This module provides:

  - REASONING_SYSTEM_PROMPT: the injection text
  - parse_response():      extracts the two sections from raw text
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional


# ---------------------------------------------------------------------------
# System-prompt fragment that enforces reasoning-parser mode
# ---------------------------------------------------------------------------

REASONING_SYSTEM_PROMPT = """
You MUST structure every response using exactly two XML blocks:

1. <thought>
   Your internal chain-of-thought reasoning. Analyze the problem,
   weigh alternatives, think step-by-step. This section is for your
   working process only.
</thought>

2. <output>
   Your final, polished answer that will be shown to the user or
   used as the action result. This must be self-contained and
   actionable.
</output>

IMPORTANT: Always include BOTH tags in every response. Never place
content outside these two blocks.
""".strip()


# ---------------------------------------------------------------------------
# Parsed response dataclass
# ---------------------------------------------------------------------------

@dataclass
class ParsedResponse:
    """Result of parsing a reasoning response."""
    thought: str
    output: str
    raw: str
    parse_success: bool


# ---------------------------------------------------------------------------
# Regex patterns
# ---------------------------------------------------------------------------

_THOUGHT_RE = re.compile(
    r"<thought>(.*?)</thought>", re.DOTALL | re.IGNORECASE
)
_OUTPUT_RE = re.compile(
    r"<output>(.*?)</output>", re.DOTALL | re.IGNORECASE
)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def parse_response(raw_text: str) -> ParsedResponse:
    """
    Extract <thought> and <output> blocks from a raw LLM response.

    Handles common edge cases:
    - Missing tags  → entire text goes into `output`, `parse_success=False`
    - Multiple tags → concatenate with newlines
    - Extra whitespace is stripped from each section
    """
    thought_matches = _THOUGHT_RE.findall(raw_text)
    output_matches = _OUTPUT_RE.findall(raw_text)

    thought = "\n\n".join(m.strip() for m in thought_matches) if thought_matches else ""
    output = "\n\n".join(m.strip() for m in output_matches) if output_matches else ""

    if not output:
        # Fallback: if no <output> tag found, treat everything as output
        # (strip any thought tags first)
        cleaned = _THOUGHT_RE.sub("", raw_text).strip()
        return ParsedResponse(
            thought=thought,
            output=cleaned if cleaned else raw_text.strip(),
            raw=raw_text,
            parse_success=False,
        )

    return ParsedResponse(
        thought=thought,
        output=output,
        raw=raw_text,
        parse_success=True,
    )


def build_system_prompt(base_prompt: str = "") -> str:
    """
    Merge a base system prompt with the reasoning-parser instructions.
    """
    parts = [p for p in [base_prompt.strip(), REASONING_SYSTEM_PROMPT] if p]
    return "\n\n".join(parts)
