"""
Memory Manager
==============
Unified interface for agent memory with:
  - Short-term: in-memory buffer (last N turns)
  - Long-term: ChromaDB persistent vector store
  - Episodic: structured episode storage in Redis
  - Semantic search across all memory tiers

Novelty: "Tiered CPU Memory" — automatically migrates memories
from short-term to long-term based on importance scoring,
without any GPU requirement.

References:
  - MemGPT: https://github.com/cpacker/MemGPT
  - LangChain memory: https://github.com/langchain-ai/langchain
"""

from __future__ import annotations

import hashlib
import json
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

from loguru import logger


@dataclass
class Memory:
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    content: str = ""
    source: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)
    importance: float = 0.5
    access_count: int = 0


class MemoryManager:
    """
    Tiered memory manager for CPU agents.
    Short-term (buffer) → Long-term (ChromaDB) → Archive (FAISS)
    """

    def __init__(
        self,
        agent_id: str = "default",
        short_term_limit: int = 50,
        persist_dir: str = ".memory",
        use_chroma: bool = True,
        chroma_host: str | None = None,
    ):
        self.agent_id = agent_id
        self.short_term_limit = short_term_limit
        self._short_term: list[Memory] = []
        self._chroma: Any = None
        self._faiss: Any = None

        if use_chroma:
            try:
                from memory.vectordb.chroma_store import ChromaVectorStore
                self._chroma = ChromaVectorStore(
                    collection_name=f"agent_{agent_id}",
                    persist_dir=persist_dir,
                    host=chroma_host,
                )
                logger.debug(f"MemoryManager({agent_id}): ChromaDB initialized")
            except Exception as e:
                logger.debug(f"ChromaDB not available: {e}")

    def add(
        self,
        content: str,
        source: str = "",
        metadata: dict | None = None,
        importance: float = 0.5,
    ) -> Memory:
        """Add a memory to the short-term buffer."""
        mem = Memory(
            content=content,
            source=source,
            metadata=metadata or {},
            importance=importance,
        )
        self._short_term.append(mem)

        # Migrate to long-term if buffer full
        if len(self._short_term) > self.short_term_limit:
            self._migrate_to_long_term()

        return mem

    def _migrate_to_long_term(self) -> None:
        """Move oldest/least-important memories to ChromaDB."""
        if not self._chroma:
            # Just truncate
            self._short_term = self._short_term[-self.short_term_limit // 2:]
            return

        # Sort by importance × recency
        now = time.time()
        scored = sorted(
            self._short_term,
            key=lambda m: m.importance * (1 / (1 + (now - m.timestamp) / 3600)),
        )
        # Move lower half to long-term
        to_migrate = scored[: len(scored) // 2]
        try:
            self._chroma.upsert(
                ids=[m.id for m in to_migrate],
                texts=[m.content for m in to_migrate],
                metadatas=[{**m.metadata, "source": m.source, "importance": m.importance}
                           for m in to_migrate],
            )
            migrated_ids = {m.id for m in to_migrate}
            self._short_term = [m for m in self._short_term if m.id not in migrated_ids]
            logger.debug(f"Migrated {len(to_migrate)} memories to long-term store")
        except Exception as e:
            logger.warning(f"Memory migration failed: {e}")
            self._short_term = self._short_term[-self.short_term_limit // 2:]

    def search(
        self,
        query: str,
        k: int = 5,
        include_short_term: bool = True,
    ) -> list[Memory]:
        """Semantic search across memory tiers."""
        results: list[Memory] = []

        # Short-term: simple substring match (fast, no embedding)
        if include_short_term:
            query_lower = query.lower()
            st_matches = [
                m for m in reversed(self._short_term)
                if query_lower in m.content.lower()
            ][:k]
            results.extend(st_matches)

        # Long-term: vector search via ChromaDB
        if self._chroma and len(results) < k:
            try:
                chroma_results = self._chroma.query(query, n_results=k - len(results))
                for r in chroma_results:
                    results.append(Memory(
                        id=r["id"],
                        content=r["text"],
                        metadata=r.get("metadata", {}),
                        importance=r.get("metadata", {}).get("importance", 0.5),
                    ))
            except Exception as e:
                logger.debug(f"Chroma search failed: {e}")

        # Deduplicate by id
        seen = set()
        unique = []
        for m in results:
            if m.id not in seen:
                seen.add(m.id)
                unique.append(m)

        return unique[:k]

    def get_context(self, query: str, k: int = 5, max_chars: int = 2000) -> str:
        """
        Get formatted memory context for agent prompt injection.
        Returns a string ready to include in a system prompt.
        """
        memories = self.search(query, k=k)
        if not memories:
            return ""

        lines = ["Relevant memories:"]
        total = 0
        for m in memories:
            line = f"- [{m.source or 'memory'}] {m.content}"
            if total + len(line) > max_chars:
                break
            lines.append(line)
            total += len(line)

        return "\n".join(lines)

    def recent(self, n: int = 10) -> list[Memory]:
        return list(reversed(self._short_term[-n:]))

    def clear_short_term(self) -> None:
        self._short_term.clear()

    def stats(self) -> dict:
        chroma_count = 0
        if self._chroma:
            try:
                chroma_count = self._chroma.count()
            except Exception:
                pass
        return {
            "agent_id": self.agent_id,
            "short_term": len(self._short_term),
            "long_term_chroma": chroma_count,
        }
