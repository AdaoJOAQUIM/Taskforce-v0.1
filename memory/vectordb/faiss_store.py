"""
FAISS CPU Vector Store
========================
High-performance CPU vector search using Facebook FAISS.

CPU Optimization:
  - IVF-PQ index (Inverted File + Product Quantization)
    → reduces RAM by ~8x vs flat index
  - Multi-threaded search via OpenMP
  - Supports 1M+ vectors on CPU

References:
  - FAISS: Johnson et al. 2017, https://arxiv.org/abs/1702.08734
  - faiss-cpu: https://github.com/facebookresearch/faiss
"""

from __future__ import annotations

import os
import pickle
from typing import Any

import numpy as np
from loguru import logger


class FAISSCPUStore:
    """
    CPU-optimized FAISS store with IVF-PQ indexing.
    Best for large-scale similarity search (100K+ vectors).
    """

    def __init__(
        self,
        dim: int = 384,
        index_type: str = "ivf_pq",  # flat, ivf_flat, ivf_pq
        nlist: int = 100,
        m: int = 8,                  # PQ subquantizers
        persist_path: str = ".faiss/index.faiss",
        n_threads: int = 4,
    ):
        self.dim = dim
        self.index_type = index_type
        self.nlist = nlist
        self.m = m
        self.persist_path = persist_path
        self.n_threads = n_threads
        self._index = None
        self._id_map: list[str] = []
        self._meta_map: list[dict] = []
        self._trained = False

    def _init_index(self) -> None:
        try:
            import faiss
            faiss.omp_set_num_threads(self.n_threads)

            if self.index_type == "flat":
                self._index = faiss.IndexFlatIP(self.dim)  # Inner product (cosine after norm)
            elif self.index_type == "ivf_flat":
                quantizer = faiss.IndexFlatL2(self.dim)
                self._index = faiss.IndexIVFFlat(quantizer, self.dim, self.nlist)
            elif self.index_type == "ivf_pq":
                quantizer = faiss.IndexFlatL2(self.dim)
                self._index = faiss.IndexIVFPQ(quantizer, self.dim, self.nlist, self.m, 8)
            else:
                self._index = faiss.IndexFlatL2(self.dim)

            logger.info(f"FAISS index initialized: {self.index_type} dim={self.dim}")
        except ImportError:
            logger.warning("faiss-cpu not installed. Run: pip install faiss-cpu")
            self._index = "stub"

    def _normalize(self, vectors: np.ndarray) -> np.ndarray:
        """L2 normalize for cosine similarity."""
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1, norms)
        return vectors / norms

    def add(self, ids: list[str], vectors: list[list[float]], metadatas: list[dict] | None = None) -> None:
        if self._index is None:
            self._init_index()
        if self._index == "stub":
            return

        arr = np.array(vectors, dtype=np.float32)
        arr = self._normalize(arr)

        # Train IVF index if needed
        if not self._trained and hasattr(self._index, "train"):
            if len(arr) >= self.nlist:
                self._index.train(arr)
                self._trained = True
                logger.info(f"FAISS index trained on {len(arr)} vectors")
            elif self.index_type != "flat":
                # Fall back to flat for small datasets
                import faiss
                self._index = faiss.IndexFlatIP(self.dim)
                self._trained = True

        self._index.add(arr)
        self._id_map.extend(ids)
        self._meta_map.extend(metadatas or [{} for _ in ids])

    def search(
        self,
        query_vector: list[float],
        k: int = 5,
    ) -> list[dict]:
        if self._index is None or self._index == "stub":
            return []

        q = np.array([query_vector], dtype=np.float32)
        q = self._normalize(q)

        # Set nprobe for IVF indexes
        if hasattr(self._index, "nprobe"):
            self._index.nprobe = min(10, self.nlist)

        distances, indices = self._index.search(q, k)

        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if 0 <= idx < len(self._id_map):
                results.append({
                    "id": self._id_map[idx],
                    "score": float(dist),
                    "metadata": self._meta_map[idx] if idx < len(self._meta_map) else {},
                })
        return results

    def save(self) -> None:
        if self._index is None or self._index == "stub":
            return
        import faiss
        os.makedirs(os.path.dirname(self.persist_path), exist_ok=True)
        faiss.write_index(self._index, self.persist_path)
        meta_path = self.persist_path + ".meta"
        with open(meta_path, "wb") as f:
            pickle.dump({"id_map": self._id_map, "meta_map": self._meta_map}, f)
        logger.info(f"FAISS index saved: {self.persist_path}")

    def load(self) -> bool:
        if not os.path.exists(self.persist_path):
            return False
        try:
            import faiss
            self._index = faiss.read_index(self.persist_path)
            meta_path = self.persist_path + ".meta"
            if os.path.exists(meta_path):
                with open(meta_path, "rb") as f:
                    meta = pickle.load(f)
                self._id_map = meta["id_map"]
                self._meta_map = meta["meta_map"]
            self._trained = True
            logger.info(f"FAISS index loaded: {len(self._id_map)} vectors")
            return True
        except Exception as e:
            logger.warning(f"FAISS load failed: {e}")
            return False

    def __len__(self) -> int:
        if self._index is None or self._index == "stub":
            return 0
        return len(self._id_map)
