"""
PRD Generator — Formats agent output into structured PRDs.

Takes the agent's synthesized reasoning and memory context,
and produces a polished Product Requirements Document in Markdown.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Optional

logger = logging.getLogger(__name__)


@dataclass
class PRD:
    """A structured Product Requirements Document."""
    title: str
    problem_statement: str
    user_stories: list[str]
    functional_requirements: list[str]
    acceptance_criteria: list[str]
    priority: str
    priority_justification: str
    roadmap_alignment: str
    metadata: dict[str, Any] = field(default_factory=dict)
    raw_agent_output: str = ""
    created_at: float = field(default_factory=time.time)

    def to_markdown(self) -> str:
        """Render the PRD as a Markdown document."""
        lines = [
            f"# PRD: {self.title}",
            "",
            f"**Priority**: {self.priority}  ",
            f"**Created**: {time.strftime('%Y-%m-%d %H:%M', time.localtime(self.created_at))}  ",
            "",
            "---",
            "",
            "## Problem Statement",
            "",
            self.problem_statement,
            "",
            "## User Stories",
            "",
        ]

        for story in self.user_stories:
            lines.append(f"- {story}")

        lines.extend([
            "",
            "## Functional Requirements",
            "",
        ])
        for i, req in enumerate(self.functional_requirements, 1):
            lines.append(f"{i}. {req}")

        lines.extend([
            "",
            "## Acceptance Criteria",
            "",
        ])
        for crit in self.acceptance_criteria:
            lines.append(f"- [ ] {crit}")

        lines.extend([
            "",
            "## Priority Justification",
            "",
            self.priority_justification,
            "",
            "## Roadmap Alignment",
            "",
            self.roadmap_alignment,
            "",
        ])

        if self.metadata:
            lines.extend([
                "---",
                "",
                "## Metadata",
                "",
            ])
            for k, v in self.metadata.items():
                lines.append(f"- **{k}**: {v}")

        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Parser — extracts structured PRD from agent free-text output
# ---------------------------------------------------------------------------

class PRDGenerator:
    """
    Extracts and formats PRDs from agent output.

    The agent is prompted to produce PRDs in a specific format.
    This class parses that format and can also use the LLM to
    refine incomplete outputs.
    """

    def __init__(self, inference_fn: Optional[callable] = None):
        """
        Args:
            inference_fn: Optional function(prompt: str) -> str for
                          LLM-assisted refinement.
        """
        self._inference_fn = inference_fn

    def generate(
        self,
        agent_output: str,
        feedback_text: str = "",
        user_id: str = "anonymous",
        channel: str = "unknown",
    ) -> PRD:
        """
        Parse agent output into a structured PRD.

        Falls back to LLM refinement if the output can't be
        cleanly parsed.
        """
        prd = self._parse_sections(agent_output)

        # Fill in metadata
        prd.metadata = {
            "source_user": user_id,
            "source_channel": channel,
            "original_feedback": feedback_text[:200],
        }
        prd.raw_agent_output = agent_output

        # If key sections are empty, try LLM refinement
        if self._inference_fn and (not prd.user_stories or not prd.functional_requirements):
            prd = self._refine_with_llm(prd, agent_output, feedback_text)

        return prd

    def _parse_sections(self, text: str) -> PRD:
        """Best-effort parsing of markdown-formatted PRD sections."""
        import re

        def _extract_section(header: str) -> str:
            pattern = rf"##\s*{re.escape(header)}\s*\n(.*?)(?=\n##\s|\Z)"
            match = re.search(pattern, text, re.DOTALL | re.IGNORECASE)
            return match.group(1).strip() if match else ""

        def _extract_list(section_text: str) -> list[str]:
            items = []
            for line in section_text.splitlines():
                line = line.strip()
                # Match "- [ ] item", "- item", "1. item"
                cleaned = re.sub(r"^[-*]\s*(\[[ x]\]\s*)?|^\d+\.\s*", "", line)
                if cleaned:
                    items.append(cleaned)
            return items

        # Extract title from "# PRD: ..." or "# Title"
        title_match = re.search(r"#\s*(?:PRD:\s*)?(.+)", text)
        title = title_match.group(1).strip() if title_match else "Untitled PRD"

        problem = _extract_section("Problem Statement")
        stories_raw = _extract_section("User Stories")
        reqs_raw = _extract_section("Functional Requirements")
        criteria_raw = _extract_section("Acceptance Criteria")
        priority_raw = _extract_section("Priority")
        priority_just = _extract_section("Priority Justification")
        roadmap = _extract_section("Roadmap Alignment")

        # Parse priority level
        priority = "P2"  # default
        pri_match = re.search(r"(P[0-4])", priority_raw or priority_just or text)
        if pri_match:
            priority = pri_match.group(1)

        return PRD(
            title=title,
            problem_statement=problem or "See agent analysis output.",
            user_stories=_extract_list(stories_raw),
            functional_requirements=_extract_list(reqs_raw),
            acceptance_criteria=_extract_list(criteria_raw),
            priority=priority,
            priority_justification=priority_just or priority_raw or "Priority determined by agent analysis.",
            roadmap_alignment=roadmap or "Roadmap alignment pending review.",
        )

    def _refine_with_llm(
        self, prd: PRD, agent_output: str, feedback: str
    ) -> PRD:
        """Use the LLM to fill in missing PRD sections."""
        prompt = f"""
Given this user feedback and analysis, fill in any missing PRD sections.
Return ONLY the missing section content, clearly labelled.

FEEDBACK: {feedback}

CURRENT PRD ANALYSIS:
{agent_output}

MISSING SECTIONS: {
    ', '.join([
        s for s, v in [
            ('User Stories', prd.user_stories),
            ('Functional Requirements', prd.functional_requirements),
            ('Acceptance Criteria', prd.acceptance_criteria),
        ] if not v
    ])
}
"""
        try:
            refined = self._inference_fn(prompt)
            # Re-parse the refined output and merge
            refined_prd = self._parse_sections(refined)
            if not prd.user_stories and refined_prd.user_stories:
                prd.user_stories = refined_prd.user_stories
            if not prd.functional_requirements and refined_prd.functional_requirements:
                prd.functional_requirements = refined_prd.functional_requirements
            if not prd.acceptance_criteria and refined_prd.acceptance_criteria:
                prd.acceptance_criteria = refined_prd.acceptance_criteria
        except Exception as exc:
            logger.warning("LLM refinement failed: %s", exc)

        return prd
