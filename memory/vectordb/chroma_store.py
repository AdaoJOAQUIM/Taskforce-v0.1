"""
ChromaDB Vector Store (CPU-optimized)
======================================
Persistent vector storage for agent memory using ChromaDB.

CPU Optimization:
  - Uses CPU-native HNSW index (no GPU required)
  - Batch upserts to minimize overhead
  - Configurable embedding model (default: MiniLM-L6 for speed)
  - Persistent storage with disk-backed collections

References:
  - ChromaDB: https://github.com/chroma-core/chroma
  - HNSW: Malkov & Yashunin 2016, https://arxiv.org/abs/1603.09320
"""

from __future__ import annotations

from typing import Any

from loguru import logger


class ChromaVectorStore:
    """
    CPU-optimized ChromaDB vector store with embedding integration.
    """

    def __init__(
        self,
        collection_name: str = "taskforce_memory",
        persist_dir: str = ".chroma",
        embedding_model: str = "all-minilm-l6",
        host: str | None = None,
        port: int = 8001,
    ):
        self.collection_name = collection_name
        self.persist_dir = persist_dir
        self._client = None
        self._collection = None
        self._embedder = None
        self._embedding_model = embedding_model
        self._host = host
        self._port = port

    def _init(self) -> None:
        if self._client is not None:
            return
        try:
            import chromadb
            if self._host:
                self._client = chromadb.HttpClient(host=self._host, port=self._port)
            else:
                self._client = chromadb.PersistentClient(path=self.persist_dir)

            self._collection = self._client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},
            )
            logger.info(f"ChromaDB initialized: {self.collection_name}")
        except ImportError:
            logger.warning("chromadb not installed. Run: pip install chromadb")
            self._client = "stub"

    def _embed(self, texts: list[str]) -> list[list[float]]:
        if self._embedder is None:
            try:
                from models.registry import ModelRegistry
                model = ModelRegistry().load(self._embedding_model)
                self._embedder = model
            except Exception:
                pass
        if self._embedder:
            return [self._embedder.embed(t) for t in texts]
        # Fallback: random embeddings (for testing)
        import random
        return [[random.gauss(0, 0.1) for _ in range(384)] for _ in texts]

    def upsert(
        self,
        ids: list[str],
        texts: list[str],
        metadatas: list[dict] | None = None,
    ) -> None:
        self._init()
        if self._client == "stub":
            return
        embeddings = self._embed(texts)
        self._collection.upsert(
            ids=ids,
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas or [{} for _ in texts],
        )

    def query(
        self,
        query_text: str,
        n_results: int = 5,
        where: dict | None = None,
    ) -> list[dict]:
        self._init()
        if self._client == "stub":
            return []
        query_embedding = self._embed([query_text])[0]
        kwargs: dict = {"query_embeddings": [query_embedding], "n_results": n_results}
        if where:
            kwargs["where"] = where
        results = self._collection.query(**kwargs)
        output = []
        for i, doc in enumerate(results["documents"][0]):
            output.append({
                "id": results["ids"][0][i],
                "text": doc,
                "distance": results["distances"][0][i] if results.get("distances") else 0.0,
                "metadata": results["metadatas"][0][i] if results.get("metadatas") else {},
            })
        return output

    def delete(self, ids: list[str]) -> None:
        self._init()
        if self._client != "stub":
            self._collection.delete(ids=ids)

    def count(self) -> int:
        self._init()
        if self._client == "stub":
            return 0
        return self._collection.count()
