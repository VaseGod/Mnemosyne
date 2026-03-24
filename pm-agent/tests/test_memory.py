"""
Tests for the Memory Management layer.
"""

import json
import os
import tempfile

import pytest

from memory.working_memory import WorkingMemory, Message
from memory.episodic_memory import EpisodicMemory
from memory.semantic_memory import SemanticMemory


# ====================================================================
# Working Memory
# ====================================================================

class TestWorkingMemory:
    def test_add_and_get(self):
        wm = WorkingMemory(max_tokens=10000)
        wm.add_message("user", "Hello")
        wm.add_message("assistant", "Hi there")

        ctx = wm.get_context()
        assert len(ctx) == 2
        assert ctx[0]["role"] == "user"
        assert ctx[1]["content"] == "Hi there"

    def test_token_estimation(self):
        msg = Message(role="user", content="a" * 100)
        assert msg.token_estimate == 25  # 100 / 4

    def test_compression_triggers(self):
        wm = WorkingMemory(max_tokens=50)
        # Add enough messages to trigger compression
        for i in range(10):
            wm.add_message("user", f"Message {i} " + "x" * 50)

        # Should have compressed — fewer messages than added
        assert wm.get_message_count() < 10

    def test_clear(self):
        wm = WorkingMemory()
        wm.add_message("user", "Hello")
        wm.clear()
        assert wm.get_message_count() == 0
        assert wm.get_context() == []

    def test_summary_in_context(self):
        wm = WorkingMemory(max_tokens=50)
        for i in range(20):
            wm.add_message("user", f"Long message {i} " + "y" * 100)

        ctx = wm.get_context()
        # First message should be the summary
        if len(ctx) > 0 and ctx[0]["role"] == "system":
            assert "Conversation summary" in ctx[0]["content"]


# ====================================================================
# Episodic Memory (ChromaDB)
# ====================================================================

class TestEpisodicMemory:
    @pytest.fixture
    def episodic(self, tmp_path):
        return EpisodicMemory(persist_dir=str(tmp_path / "chroma_test"))

    def test_store_and_search(self, episodic):
        episodic.store(
            text="User wants dark mode in the app",
            metadata={"user_id": "u1", "category": "feature_request"},
        )
        episodic.store(
            text="User reports login bug on mobile",
            metadata={"user_id": "u2", "category": "bug_report"},
        )

        results = episodic.search("dark mode theme", top_k=2)
        assert len(results) >= 1
        assert "dark mode" in results[0].text

    def test_count(self, episodic):
        assert episodic.count() == 0
        episodic.store("test record")
        assert episodic.count() == 1

    def test_delete(self, episodic):
        rid = episodic.store("to be deleted")
        assert episodic.count() == 1
        episodic.delete(rid)
        assert episodic.count() == 0

    def test_metadata_preserved(self, episodic):
        episodic.store(
            text="Feedback about performance",
            metadata={"user_id": "u5", "category": "performance"},
        )
        results = episodic.search("performance", top_k=1)
        assert results[0].metadata["user_id"] == "u5"
        assert results[0].metadata["category"] == "performance"

    def test_clear(self, episodic):
        episodic.store("record 1")
        episodic.store("record 2")
        episodic.clear()
        assert episodic.count() == 0


# ====================================================================
# Semantic Memory (NetworkX)
# ====================================================================

class TestSemanticMemory:
    @pytest.fixture
    def semantic(self, tmp_path):
        return SemanticMemory(graph_path=str(tmp_path / "kg.json"))

    def test_add_entity(self, semantic):
        semantic.add_entity("Auth Module", "feature", {"status": "in_progress"})
        entity = semantic.get_entity("Auth Module")
        assert entity is not None
        assert entity.entity_type == "feature"
        assert entity.properties["status"] == "in_progress"

    def test_add_relationship(self, semantic):
        semantic.add_entity("Auth", "feature")
        semantic.add_entity("Database", "feature")
        semantic.add_relationship("Auth", "Database", "depends_on")

        neighbors = semantic.get_neighbors("Auth")
        assert len(neighbors) == 1
        assert neighbors[0].target == "Database"
        assert neighbors[0].relation == "depends_on"

    def test_query_subgraph(self, semantic):
        semantic.add_entity("A", "feature")
        semantic.add_entity("B", "feature")
        semantic.add_entity("C", "feature")
        semantic.add_relationship("A", "B", "depends_on")
        semantic.add_relationship("B", "C", "blocks")

        subgraph = semantic.query_subgraph("A", depth=2)
        node_names = {n["node"] for n in subgraph}
        assert "A" in node_names
        assert "B" in node_names
        assert "C" in node_names

    def test_get_roadmap_context_empty(self, semantic):
        ctx = semantic.get_roadmap_context()
        assert "No roadmap" in ctx

    def test_get_roadmap_context(self, semantic):
        semantic.add_entity("Q1 Release", "milestone", {
            "status": "in_progress",
            "description": "First quarter release",
        })
        semantic.add_entity("Dark Mode", "feature")
        semantic.add_relationship("Q1 Release", "Dark Mode", "part_of")

        ctx = semantic.get_roadmap_context()
        assert "Q1 Release" in ctx
        assert "Dark Mode" in ctx

    def test_persistence(self, tmp_path):
        path = str(tmp_path / "persist_kg.json")
        sm1 = SemanticMemory(graph_path=path)
        sm1.add_entity("Persisted", "feature")
        sm1.save()

        sm2 = SemanticMemory(graph_path=path)
        assert sm2.get_entity("Persisted") is not None

    def test_remove_entity(self, semantic):
        semantic.add_entity("ToRemove", "feature")
        semantic.remove_entity("ToRemove")
        assert semantic.get_entity("ToRemove") is None

    def test_clear(self, semantic):
        semantic.add_entity("A", "feature")
        semantic.add_entity("B", "feature")
        semantic.clear()
        assert semantic.node_count() == 0
