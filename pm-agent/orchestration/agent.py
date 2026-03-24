"""
Core Agent — Smolagents CodeAgent with Ollama backend and memory tools.

Initialises the agentic framework, binds the memory tools and utility
tools, and exposes a `process_feedback()` method for the PM pipeline.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Optional

from smolagents import CodeAgent, tool, LiteLLMModel

from config import OLLAMA_HOST, OLLAMA_MODEL, OLLAMA_TEMPERATURE, OLLAMA_MAX_TOKENS
from inference.ollama_client import OllamaClient
from inference.reasoning_parser import (
    build_system_prompt,
    parse_response,
    ParsedResponse,
)
from memory.episodic_memory import EpisodicMemory
from memory.semantic_memory import SemanticMemory
from memory.working_memory import WorkingMemory
from memory.tools import (
    MEMORY_TOOLS,
    init_memory_tools,
)
from orchestration.system_prompt import PM_SYSTEM_PROMPT

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Utility tools (bound to the agent)
# ---------------------------------------------------------------------------

@tool
def web_fetch(url: str) -> str:
    """
    Fetch the text content of a web page.

    Args:
        url: The URL to fetch.

    Returns:
        The page text (first 5000 chars) or an error message.
    """
    import httpx
    try:
        r = httpx.get(url, timeout=15, follow_redirects=True)
        r.raise_for_status()
        return r.text[:5000]
    except Exception as exc:
        return f"Error fetching {url}: {exc}"


@tool
def format_as_json(data: str) -> str:
    """
    Parse and pretty-print a JSON string.

    Args:
        data: A raw JSON string to format.

    Returns:
        Formatted JSON string.
    """
    try:
        parsed = json.loads(data)
        return json.dumps(parsed, indent=2, default=str)
    except json.JSONDecodeError as exc:
        return f"Invalid JSON: {exc}"


@tool
def format_as_markdown_table(headers: str, rows: str) -> str:
    """
    Format data as a markdown table.

    Args:
        headers: Comma-separated column headers.
        rows: JSON array of arrays (each inner array is a row).

    Returns:
        Markdown table string.
    """
    try:
        cols = [h.strip() for h in headers.split(",")]
        data_rows = json.loads(rows)
        lines = [
            "| " + " | ".join(cols) + " |",
            "| " + " | ".join(["---"] * len(cols)) + " |",
        ]
        for row in data_rows:
            lines.append("| " + " | ".join(str(c) for c in row) + " |")
        return "\n".join(lines)
    except Exception as exc:
        return f"Error formatting table: {exc}"


# All utility tools
UTILITY_TOOLS = [web_fetch, format_as_json, format_as_markdown_table]


# ---------------------------------------------------------------------------
# PM Agent class
# ---------------------------------------------------------------------------

class PMAgent:
    """
    Product Manager AI Agent built on Smolagents + Ollama.

    Orchestrates feedback processing through:
    1. Historical context retrieval (episodic memory)
    2. Roadmap alignment check (semantic memory)
    3. Synthesis and PRD generation
    """

    def __init__(
        self,
        ollama_host: str = OLLAMA_HOST,
        ollama_model: str = OLLAMA_MODEL,
    ):
        # --- Inference ---
        self.inference = OllamaClient(host=ollama_host, model=ollama_model)

        # --- Memory ---
        self.episodic = EpisodicMemory()
        self.semantic = SemanticMemory()
        self.working = WorkingMemory()

        # Wire working-memory compression to the inference engine
        self.working.set_inference_fn(
            lambda prompt: self.inference.generate(prompt).text
        )

        # Register memory singletons with the tool functions
        init_memory_tools(self.episodic, self.semantic, self.working)

        # --- Smolagents Agent ---
        # Use LiteLLM model to connect to Ollama's OpenAI-compatible endpoint
        self.model = LiteLLMModel(
            model_id=f"ollama_chat/{ollama_model}",
            api_base=f"{ollama_host}",
            api_key="ollama",  # Ollama doesn't need a real key
            temperature=OLLAMA_TEMPERATURE,
            max_tokens=OLLAMA_MAX_TOKENS,
        )

        all_tools = MEMORY_TOOLS + UTILITY_TOOLS
        self.agent = CodeAgent(
            tools=all_tools,
            model=self.model,
            additional_authorized_imports=[
                "json", "re", "datetime", "collections",
            ],
        )

        logger.info("PMAgent initialised with model %s", ollama_model)

    # ------------------------------------------------------------------
    # Core pipeline
    # ------------------------------------------------------------------

    def process_feedback(
        self,
        feedback_text: str,
        user_id: str = "anonymous",
        channel: str = "direct",
    ) -> dict[str, Any]:
        """
        Run the full PM pipeline on a piece of user feedback.

        Returns a dict with keys:
        - thought: agent's internal reasoning
        - analysis: structured analysis of the feedback
        - prd: generated PRD (if applicable)
        - actions: list of actions taken (memory writes, etc.)
        """
        # 1. Store in working memory
        self.working.add_message("user", f"[{user_id}@{channel}]: {feedback_text}")

        # 2. Store in episodic memory
        self.episodic.store(
            text=feedback_text,
            metadata={
                "user_id": user_id,
                "channel": channel,
                "category": "feedback",
            },
        )

        # 3. Have the agent process the feedback
        prompt = f"""
A user has submitted the following feedback:

---
USER: {user_id}
CHANNEL: {channel}
FEEDBACK: {feedback_text}
---

Follow this process:
1. Use `search_historical_archives` to find any related past feedback from this user or on this topic.
2. Use `get_roadmap_alignment` to check how this request aligns with the current product roadmap.
3. If the user expressed a preference, use `store_user_preference` to record it.
4. If the feedback reveals a new product fact or relationship, use `update_project_fact`.
5. Analyze the feedback considering: priority, frequency of similar requests, roadmap alignment, estimated effort, and user impact.
6. Generate a complete Product Requirements Document (PRD) with these sections:
   - **Title**
   - **Problem Statement**
   - **User Stories** (in "As a... I want... So that..." format)
   - **Functional Requirements** (numbered list)
   - **Acceptance Criteria** (checkboxes)
   - **Priority** (P0-P4 with justification)
   - **Roadmap Alignment** (how this fits the current roadmap)

Return the complete PRD as your final answer.
"""

        try:
            result = self.agent.run(prompt)

            # Parse for thought/output if present
            parsed = parse_response(str(result))

            # Store assistant response in working memory
            self.working.add_message("assistant", str(result))

            return {
                "thought": parsed.thought,
                "analysis": parsed.output if parsed.parse_success else str(result),
                "prd": str(result),
                "actions": ["feedback_stored", "history_checked", "prd_generated"],
                "model": self.inference.model,
            }

        except Exception as exc:
            logger.error("Agent processing failed: %s", exc)
            return {
                "thought": "",
                "analysis": f"Processing failed: {exc}",
                "prd": "",
                "actions": ["error"],
                "model": self.inference.model,
            }

    # ------------------------------------------------------------------
    # Direct query (for non-feedback interactions)
    # ------------------------------------------------------------------

    def query(self, question: str) -> str:
        """Run an ad-hoc query through the agent."""
        return str(self.agent.run(question))
