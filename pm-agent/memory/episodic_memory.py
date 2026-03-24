"""
Episodic Memory — ChromaDB vector store for conversation history.

Stores all past conversations, agent actions, and customer requests
as embedded vectors for semantic retrieval.
"""

from __future__ import annotations

import logging
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import chromadb
from chromadb.config import Settings as ChromaSettings

from config import CHROMA_PERSIST_DIR

logger = logging.getLogger(__name__)


@dataclass
class EpisodicRecord:
    """A retrieved memory record."""
    id: str
    text: str
    metadata: dict[str, Any]
    distance: float = 0.0
    timestamp: float = 0.0


class EpisodicMemory:
    """
    Persistent vector store backed by ChromaDB.

    Each record contains: text, embedding, and metadata
    (user_id, channel, timestamp, category).
    """

    COLLECTION_NAME = "pm_agent_episodes"

    def __init__(
        self,
        persist_dir: str = CHROMA_PERSIST_DIR,
    ):
        self.persist_dir = persist_dir
        Path(persist_dir).mkdir(parents=True, exist_ok=True)

        self._client = chromadb.PersistentClient(
            path=persist_dir,
            settings=ChromaSettings(anonymized_telemetry=False),
        )

        # Use Chroma's default embedding function (no external deps)
        self._collection = self._client.get_or_create_collection(
            name=self.COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )

        logger.info(
            "EpisodicMemory ready — %d records in '%s'",
            self._collection.count(),
            persist_dir,
        )

    # ------------------------------------------------------------------
    # Write
    # ------------------------------------------------------------------

    def store(
        self,
        text: str,
        metadata: Optional[dict[str, Any]] = None,
        record_id: Optional[str] = None,
    ) -> str:
        """
        Embed and store a text record.

        Returns the record id.
        """
        rid = record_id or str(uuid.uuid4())
        meta = metadata or {}
        meta.setdefault("timestamp", time.time())
        meta.setdefault("category", "general")

        self._collection.add(
            ids=[rid],
            documents=[text],
            metadatas=[meta],
        )
        logger.debug("Stored episode %s (len=%d)", rid, len(text))
        return rid

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------

    def search(
        self,
        query: str,
        top_k: int = 5,
        where: Optional[dict] = None,
    ) -> list[EpisodicRecord]:
        """Semantic search against the vector store."""
        kwargs: dict[str, Any] = {
            "query_texts": [query],
            "n_results": min(top_k, max(self._collection.count(), 1)),
        }
        if where:
            kwargs["where"] = where

        results = self._collection.query(**kwargs)

        records: list[EpisodicRecord] = []
        if results and results["ids"]:
            for i, rid in enumerate(results["ids"][0]):
                records.append(
                    EpisodicRecord(
                        id=rid,
                        text=results["documents"][0][i],
                        metadata=results["metadatas"][0][i] if results["metadatas"] else {},
                        distance=results["distances"][0][i] if results["distances"] else 0.0,
                        timestamp=results["metadatas"][0][i].get("timestamp", 0)
                        if results["metadatas"]
                        else 0.0,
                    )
                )
        return records

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    def count(self) -> int:
        return self._collection.count()

    def delete(self, record_id: str) -> None:
        self._collection.delete(ids=[record_id])

    def clear(self) -> None:
        """Drop and recreate the collection."""
        self._client.delete_collection(self.COLLECTION_NAME)
        self._collection = self._client.get_or_create_collection(
            name=self.COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
