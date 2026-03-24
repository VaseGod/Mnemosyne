"""
End-to-end pipeline test with mock data.

Tests the complete flow: feedback → memory writes → PRD generation → publish.
Uses mocks for Ollama and external APIs.
"""

import json
import pytest
from unittest.mock import patch, MagicMock

from memory.episodic_memory import EpisodicMemory
from memory.semantic_memory import SemanticMemory
from memory.working_memory import WorkingMemory
from memory.tools import init_memory_tools, store_user_preference, update_project_fact, search_historical_archives
from workflow.prd_generator import PRDGenerator, PRD
from workflow.github_publisher import GitHubPublisher
from workflow.jira_publisher import JiraPublisher
from workflow.slack_listener import SlackListener


# ====================================================================
# PRD Generator Tests
# ====================================================================

class TestPRDGenerator:
    SAMPLE_AGENT_OUTPUT = """
# PRD: Dark Mode Support

## Problem Statement
Users have consistently requested a dark mode option to reduce eye strain during nighttime usage.

## User Stories
- As a user, I want to toggle dark mode so that I can use the app comfortably at night.
- As a power user, I want the app to auto-switch themes based on system preferences.

## Functional Requirements
1. Add a theme toggle in the settings menu.
2. Implement CSS dark theme variables.
3. Persist theme preference across sessions.
4. Support system-level dark mode detection.

## Acceptance Criteria
- [ ] Theme toggle is accessible from settings.
- [ ] Dark mode covers all pages and components.
- [ ] Theme preference is saved and restored.
- [ ] System preference is detected on first launch.

## Priority
P1 — High user demand and low implementation effort.

## Roadmap Alignment
Aligns with Q2 UX improvements milestone.
"""

    def test_parse_full_prd(self):
        gen = PRDGenerator()
        prd = gen.generate(self.SAMPLE_AGENT_OUTPUT, feedback_text="dark mode please")

        assert prd.title == "Dark Mode Support"
        assert "eye strain" in prd.problem_statement
        assert len(prd.user_stories) >= 2
        assert len(prd.functional_requirements) >= 3
        assert len(prd.acceptance_criteria) >= 3
        assert prd.priority == "P1"
        assert "Q2" in prd.roadmap_alignment

    def test_prd_to_markdown(self):
        gen = PRDGenerator()
        prd = gen.generate(self.SAMPLE_AGENT_OUTPUT)
        md = prd.to_markdown()

        assert "# PRD:" in md
        assert "## Problem Statement" in md
        assert "## User Stories" in md
        assert "## Acceptance Criteria" in md

    def test_empty_input(self):
        gen = PRDGenerator()
        prd = gen.generate("")
        assert prd.title  # should have a default title


# ====================================================================
# GitHub Publisher (dry-run)
# ====================================================================

class TestGitHubPublisher:
    def test_dry_run_issue(self):
        gh = GitHubPublisher(dry_run=True)
        result = gh.publish_as_issue(
            title="Test PRD",
            body="# Test\nThis is a test PRD.",
        )
        assert result.success
        assert result.dry_run
        assert "DRY RUN" in result.message

    def test_dry_run_file(self):
        gh = GitHubPublisher(dry_run=True)
        result = gh.publish_as_file(
            file_path="docs/prds/test.md",
            content="# Test PRD",
        )
        assert result.success
        assert result.dry_run

    def test_no_token_raises(self):
        gh = GitHubPublisher(token="", dry_run=False)
        with pytest.raises(RuntimeError, match="GITHUB_TOKEN"):
            gh._connect()


# ====================================================================
# Jira Publisher (dry-run)
# ====================================================================

class TestJiraPublisher:
    def test_dry_run_story(self):
        jp = JiraPublisher(dry_run=True, project_key="TEST")
        result = jp.publish_story(
            title="Dark Mode",
            description="Implement dark mode",
            priority="P1",
        )
        assert result.success
        assert result.dry_run
        assert "DRY RUN" in result.message

    def test_dry_run_epic(self):
        jp = JiraPublisher(dry_run=True, project_key="TEST")
        result = jp.publish_epic(
            title="Q2 UX Improvements",
            description="Epic for Q2",
            stories=[{"title": "Dark Mode", "description": "..."}],
        )
        assert result.success
        assert "1 stories" in result.message


# ====================================================================
# Slack Listener (mock mode)
# ====================================================================

class TestSlackListener:
    def test_mock_message(self):
        results = []

        def callback(text, user_id, channel):
            results.append({"text": text, "user": user_id})
            return {"prd": "mock prd content"}

        listener = SlackListener(callback=callback, mock_mode=True)
        listener.start()  # should not block in mock mode

        result = listener.simulate_message(
            "Add dark mode support",
            user_id="U123",
            channel="C456",
        )

        assert len(results) == 1
        assert results[0]["text"] == "Add dark mode support"
        assert results[0]["user"] == "U123"
        assert result["prd"] == "mock prd content"


# ====================================================================
# Memory Tools Integration
# ====================================================================

class TestMemoryToolsIntegration:
    @pytest.fixture
    def setup_memory(self, tmp_path):
        episodic = EpisodicMemory(persist_dir=str(tmp_path / "chroma_e2e"))
        semantic = SemanticMemory(graph_path=str(tmp_path / "kg_e2e.json"))
        working = WorkingMemory()
        init_memory_tools(episodic, semantic, working)
        return episodic, semantic, working

    def test_store_user_preference_tool(self, setup_memory):
        episodic, semantic, _ = setup_memory
        result = store_user_preference("U001", "Prefers dark mode", "Said it in feedback")
        assert "Stored preference" in result
        assert episodic.count() >= 1
        assert semantic.get_entity("U001") is not None

    def test_update_project_fact_tool(self, setup_memory):
        _, semantic, _ = setup_memory
        result = update_project_fact(
            "Auth Module", "depends_on", "Database",
            entity_type="feature", target_type="feature",
        )
        assert "Updated knowledge graph" in result
        neighbors = semantic.get_neighbors("Auth Module")
        assert any(n.target == "Database" for n in neighbors)

    def test_search_archives_tool(self, setup_memory):
        episodic, _, _ = setup_memory
        episodic.store("Dark mode has been requested many times", metadata={"user_id": "U002"})

        result = search_historical_archives("dark mode", top_k=3)
        parsed = json.loads(result)
        assert len(parsed) >= 1
        assert "dark mode" in parsed[0]["text"].lower()


# ====================================================================
# Full Pipeline (mocked LLM)
# ====================================================================

class TestFullPipeline:
    """
    Simulates the complete PM pipeline without a real LLM.
    """

    def test_end_to_end_mock(self, tmp_path):
        """Test: feedback → memory → PRD → publish (all mocked)."""
        # Setup memory
        episodic = EpisodicMemory(persist_dir=str(tmp_path / "chroma_pipeline"))
        semantic = SemanticMemory(graph_path=str(tmp_path / "kg_pipeline.json"))

        # Seed some historical data
        episodic.store(
            "User U001 asked for dark mode 3 months ago",
            metadata={"user_id": "U001", "category": "feature_request"},
        )
        semantic.add_entity("Q2 Release", "milestone", {
            "status": "planned",
            "description": "Q2 2025 release",
        })

        # Mock agent output
        mock_agent_output = TestPRDGenerator.SAMPLE_AGENT_OUTPUT

        # Generate PRD
        gen = PRDGenerator()
        prd = gen.generate(
            agent_output=mock_agent_output,
            feedback_text="We really need dark mode, our users keep asking!",
            user_id="U001",
            channel="C_feedback",
        )

        assert prd.title == "Dark Mode Support"
        assert prd.priority == "P1"
        assert len(prd.user_stories) >= 2

        # Publish (dry run)
        gh = GitHubPublisher(dry_run=True)
        gh_result = gh.publish_as_issue(title=prd.title, body=prd.to_markdown())
        assert gh_result.success

        jira = JiraPublisher(dry_run=True, project_key="PM")
        jira_result = jira.publish_story(
            title=prd.title,
            description=prd.to_markdown(),
            priority=prd.priority,
            acceptance_criteria=prd.acceptance_criteria,
        )
        assert jira_result.success

        # Verify memory was seeded
        search_results = episodic.search("dark mode", top_k=5)
        assert len(search_results) >= 1

        roadmap = semantic.get_roadmap_context()
        assert "Q2" in roadmap
