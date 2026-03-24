"""
Memory Tools — Agent-callable functions for Smolagents.

Provides decorated tools that the agent can invoke to read/write
across all three memory tiers.
"""

from __future__ import annotations

import json
import logging
import time
from typing import Optional

from smolagents import tool

from memory.episodic_memory import EpisodicMemory
from memory.semantic_memory import SemanticMemory
from memory.working_memory import WorkingMemory

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Module-level singletons (initialised by orchestration layer)
# ---------------------------------------------------------------------------

_episodic: Optional[EpisodicMemory] = None
_semantic: Optional[SemanticMemory] = None
_working: Optional[WorkingMemory] = None


def init_memory_tools(
    episodic: EpisodicMemory,
    semantic: SemanticMemory,
    working: WorkingMemory,
) -> None:
    """Inject the initialised memory instances."""
    global _episodic, _semantic, _working
    _episodic = episodic
    _semantic = semantic
    _working = working


# =========================================================================
# Agent Tools
# =========================================================================


@tool
def store_user_preference(
    user_id: str,
    preference: str,
    context: str,
) -> str:
    """
    Store a user preference in both episodic and semantic memory.

    Args:
        user_id: Unique identifier for the user (e.g. Slack user id).
        preference: The preference statement (e.g. "Prefers dark mode").
        context: Additional context about how this preference was expressed.

    Returns:
        A confirmation message with the record id.
    """
    if not _episodic or not _semantic:
        return "ERROR: Memory not initialised."

    # Episodic: store the raw preference event
    record_id = _episodic.store(
        text=f"User {user_id} preference: {preference}. Context: {context}",
        metadata={
            "user_id": user_id,
            "category": "preference",
            "timestamp": time.time(),
        },
    )

    # Semantic: create/update entities and relationship
    _semantic.add_entity(user_id, "user")
    pref_node = f"pref:{preference[:60]}"
    _semantic.add_entity(
        pref_node,
        "preference",
        {"description": preference, "context": context},
    )
    _semantic.add_relationship(user_id, pref_node, "requested_by")

    return f"Stored preference for user {user_id} (record: {record_id})"


@tool
def update_project_fact(
    entity: str,
    relationship: str,
    target_entity: str,
    entity_type: str = "feature",
    target_type: str = "feature",
    properties: str = "{}",
) -> str:
    """
    Update the product knowledge graph with a new fact or relationship.

    Args:
        entity: The source entity name (e.g. "Authentication Module").
        relationship: Relationship type (e.g. "depends_on", "blocks", "part_of").
        target_entity: The target entity name.
        entity_type: Type of the source entity (feature, milestone, product, etc.).
        target_type: Type of the target entity.
        properties: JSON string of additional properties for the relationship.

    Returns:
        Confirmation message.
    """
    if not _semantic:
        return "ERROR: Semantic memory not initialised."

    try:
        props = json.loads(properties) if properties else {}
    except json.JSONDecodeError:
        props = {}

    _semantic.add_entity(entity, entity_type)
    _semantic.add_entity(target_entity, target_type)
    _semantic.add_relationship(entity, target_entity, relationship, props)

    return (
        f"Updated knowledge graph: {entity} -[{relationship}]-> {target_entity}"
    )


@tool
def search_historical_archives(
    query: str,
    top_k: int = 5,
    user_id: str = "",
) -> str:
    """
    Search episodic memory for past conversations, actions, and requests.

    Args:
        query: Natural-language search query.
        top_k: Number of results to return (default 5).
        user_id: Optional user id to filter results.

    Returns:
        JSON array of matching records with text, metadata, and relevance.
    """
    if not _episodic:
        return "ERROR: Episodic memory not initialised."

    where = {"user_id": user_id} if user_id else None
    results = _episodic.search(query=query, top_k=top_k, where=where)

    return json.dumps(
        [
            {
                "id": r.id,
                "text": r.text,
                "metadata": r.metadata,
                "relevance": round(1 - r.distance, 4),
            }
            for r in results
        ],
        indent=2,
        default=str,
    )


@tool
def get_roadmap_alignment(query: str = "") -> str:
    """
    Get the current product roadmap from the knowledge graph
    to check alignment of new features/requests.

    Args:
        query: Optional entity name to focus the roadmap context around.

    Returns:
        A markdown-formatted summary of the roadmap.
    """
    if not _semantic:
        return "ERROR: Semantic memory not initialised."

    if query:
        subgraph = _semantic.query_subgraph(query, depth=2)
        if subgraph:
            lines = [f"## Subgraph around '{query}'\n"]
            for node_info in subgraph:
                lines.append(
                    f"- **{node_info['node']}** ({node_info['type']})"
                )
                for edge in node_info.get("edges", []):
                    lines.append(
                        f"  → {edge['target']} [{edge['relation']}]"
                    )
            return "\n".join(lines)

    return _semantic.get_roadmap_context()


# ---------------------------------------------------------------------------
# Collect all tools for agent binding
# ---------------------------------------------------------------------------

MEMORY_TOOLS = [
    store_user_preference,
    update_project_fact,
    search_historical_archives,
    get_roadmap_alignment,
]
