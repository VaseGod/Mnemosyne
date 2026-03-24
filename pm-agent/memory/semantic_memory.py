"""
Semantic Memory — NetworkX knowledge graph.

Stores the software development roadmap, entity relationships,
and core product facts as a directed graph persisted to JSON.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import networkx as nx
from networkx.readwrite import json_graph

from config import KNOWLEDGE_GRAPH_PATH

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Node / Edge types for the Product domain
# ---------------------------------------------------------------------------

ENTITY_TYPES = {
    "feature", "user", "milestone", "product", "team",
    "requirement", "bug", "epic", "preference",
}

RELATIONSHIP_TYPES = {
    "depends_on", "requested_by", "part_of", "blocks",
    "assigned_to", "relates_to", "prioritized_over",
    "belongs_to", "implements",
}


@dataclass
class GraphEntity:
    name: str
    entity_type: str
    properties: dict[str, Any]


@dataclass
class GraphRelationship:
    source: str
    target: str
    relation: str
    properties: dict[str, Any]


class SemanticMemory:
    """
    Directed knowledge graph backed by NetworkX, persisted as JSON.
    """

    def __init__(self, graph_path: str = KNOWLEDGE_GRAPH_PATH):
        self.graph_path = Path(graph_path)
        self.graph_path.parent.mkdir(parents=True, exist_ok=True)
        self._graph: nx.DiGraph = self._load()
        logger.info(
            "SemanticMemory ready — %d nodes, %d edges",
            self._graph.number_of_nodes(),
            self._graph.number_of_edges(),
        )

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def _load(self) -> nx.DiGraph:
        if self.graph_path.exists():
            with open(self.graph_path, "r") as f:
                data = json.load(f)
            return json_graph.node_link_graph(data, directed=True)
        return nx.DiGraph()

    def save(self) -> None:
        data = json_graph.node_link_data(self._graph)
        with open(self.graph_path, "w") as f:
            json.dump(data, f, indent=2, default=str)
        logger.debug("Knowledge graph saved (%d nodes)", self._graph.number_of_nodes())

    # ------------------------------------------------------------------
    # Write
    # ------------------------------------------------------------------

    def add_entity(
        self,
        name: str,
        entity_type: str,
        properties: Optional[dict[str, Any]] = None,
    ) -> None:
        """Add or update a node in the knowledge graph."""
        props = properties or {}
        props["entity_type"] = entity_type
        self._graph.add_node(name, **props)
        self.save()
        logger.debug("Added entity: %s (%s)", name, entity_type)

    def add_relationship(
        self,
        source: str,
        target: str,
        relation: str,
        properties: Optional[dict[str, Any]] = None,
    ) -> None:
        """Add a directed edge between two entities."""
        props = properties or {}
        props["relation"] = relation

        # Ensure both nodes exist
        if source not in self._graph:
            self._graph.add_node(source, entity_type="unknown")
        if target not in self._graph:
            self._graph.add_node(target, entity_type="unknown")

        self._graph.add_edge(source, target, **props)
        self.save()
        logger.debug("Added relationship: %s -[%s]-> %s", source, relation, target)

    def remove_entity(self, name: str) -> None:
        if name in self._graph:
            self._graph.remove_node(name)
            self.save()

    def remove_relationship(self, source: str, target: str) -> None:
        if self._graph.has_edge(source, target):
            self._graph.remove_edge(source, target)
            self.save()

    # ------------------------------------------------------------------
    # Read / Query
    # ------------------------------------------------------------------

    def get_entity(self, name: str) -> Optional[GraphEntity]:
        if name not in self._graph:
            return None
        data = dict(self._graph.nodes[name])
        return GraphEntity(
            name=name,
            entity_type=data.pop("entity_type", "unknown"),
            properties=data,
        )

    def get_neighbors(
        self, name: str, relation: Optional[str] = None
    ) -> list[GraphRelationship]:
        """Get all outgoing relationships from an entity."""
        results: list[GraphRelationship] = []
        if name not in self._graph:
            return results

        for _, target, data in self._graph.edges(name, data=True):
            edge_relation = data.get("relation", "unknown")
            if relation and edge_relation != relation:
                continue
            props = {k: v for k, v in data.items() if k != "relation"}
            results.append(
                GraphRelationship(
                    source=name,
                    target=target,
                    relation=edge_relation,
                    properties=props,
                )
            )
        return results

    def query_subgraph(
        self,
        center: str,
        depth: int = 2,
    ) -> list[dict[str, Any]]:
        """
        BFS from `center` up to `depth` hops.
        Returns a list of {node, type, edges: [{target, relation}]}.
        """
        if center not in self._graph:
            return []

        visited: set[str] = set()
        queue: list[tuple[str, int]] = [(center, 0)]
        result: list[dict[str, Any]] = []

        while queue:
            node, d = queue.pop(0)
            if node in visited or d > depth:
                continue
            visited.add(node)

            node_data = dict(self._graph.nodes[node])
            edges = [
                {"target": t, "relation": edata.get("relation", "unknown")}
                for _, t, edata in self._graph.edges(node, data=True)
            ]
            result.append({
                "node": node,
                "type": node_data.get("entity_type", "unknown"),
                "properties": {k: v for k, v in node_data.items() if k != "entity_type"},
                "edges": edges,
            })

            if d < depth:
                for neighbor in self._graph.successors(node):
                    queue.append((neighbor, d + 1))
                for neighbor in self._graph.predecessors(node):
                    queue.append((neighbor, d + 1))

        return result

    def get_roadmap_context(self) -> str:
        """Return a human-readable summary of the roadmap from the graph."""
        milestones = [
            n for n, d in self._graph.nodes(data=True)
            if d.get("entity_type") in ("milestone", "epic")
        ]
        if not milestones:
            return "No roadmap milestones found in the knowledge graph."

        lines = ["## Current Roadmap\n"]
        for ms in milestones:
            data = dict(self._graph.nodes[ms])
            desc = data.get("description", "")
            status = data.get("status", "unknown")
            lines.append(f"- **{ms}** ({status}): {desc}")

            # Show features under this milestone
            for _, feat, edata in self._graph.edges(ms, data=True):
                rel = edata.get("relation", "")
                feat_data = dict(self._graph.nodes.get(feat, {}))
                feat_type = feat_data.get("entity_type", "")
                if feat_type in ("feature", "requirement"):
                    lines.append(f"  - {feat} [{rel}]")

        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Stats
    # ------------------------------------------------------------------

    def node_count(self) -> int:
        return self._graph.number_of_nodes()

    def edge_count(self) -> int:
        return self._graph.number_of_edges()

    def clear(self) -> None:
        self._graph.clear()
        self.save()
