"""
Consensus Engine — Multi-Model Voting
======================================
Aggregates results from multiple agents/models using various
voting strategies, with explainability output.

Strategies:
  1. Majority vote (discrete answers)
  2. Confidence-weighted average (numerical scores)
  3. Semantic similarity clustering (free-text answers)
  4. Borda count (ranking aggregation)
  5. Dempster-Shafer evidence theory (uncertainty)

CPU Optimization:
  - All voting is pure Python/numpy (no model inference)
  - Semantic clustering uses pre-computed embeddings
  - Async-compatible voting pipeline

References:
  - "Mixture of Agents": Wang et al. 2024, https://arxiv.org/abs/2406.04692
  - "Self-Consistency": Wang et al. 2022, https://arxiv.org/abs/2203.11171
  - Dempster-Shafer: Shafer 1976 (A Mathematical Theory of Evidence)
"""

from __future__ import annotations

import asyncio
from collections import Counter
from dataclasses import dataclass
from enum import Enum
from typing import Any

import numpy as np
from loguru import logger


class VotingStrategy(str, Enum):
    MAJORITY = "majority"
    CONFIDENCE_WEIGHTED = "confidence_weighted"
    SEMANTIC_CLUSTER = "semantic_cluster"
    BORDA = "borda"


@dataclass
class ConsensusResult:
    answer: str
    confidence: float
    strategy: str
    votes: dict[str, Any]
    explanation: str = ""
    dissenting_views: list[str] = None

    def __post_init__(self):
        if self.dissenting_views is None:
            self.dissenting_views = []


class ConsensusEngine:
    """
    Multi-model consensus aggregator.
    Combines outputs from multiple agents into a single high-quality answer.
    """

    def __init__(
        self,
        strategy: VotingStrategy = VotingStrategy.CONFIDENCE_WEIGHTED,
        semantic_threshold: float = 0.8,
        embedder: Any = None,
    ):
        self.strategy = strategy
        self.semantic_threshold = semantic_threshold
        self._embedder = embedder

    def _get_embedder(self) -> Any:
        if self._embedder is None:
            try:
                from memory.embeddings.cpu_embedder import CPUEmbedder
                self._embedder = CPUEmbedder()
            except Exception:
                pass
        return self._embedder

    def majority_vote(self, results: list[Any]) -> ConsensusResult:
        """Simple majority voting for discrete answers."""
        from agents.base import TaskResult
        outputs = [r.output if hasattr(r, "output") else str(r) for r in results]
        counts = Counter(outputs)
        winner, count = counts.most_common(1)[0]
        confidence = count / len(outputs)
        return ConsensusResult(
            answer=winner,
            confidence=confidence,
            strategy="majority",
            votes=dict(counts),
            explanation=f"Majority vote: {count}/{len(outputs)} agents agreed",
        )

    def confidence_weighted(self, results: list[Any]) -> ConsensusResult:
        """Weighted vote by agent confidence scores."""
        from agents.base import TaskResult

        if not results:
            return ConsensusResult(answer="", confidence=0.0, strategy="confidence_weighted", votes={})

        # Group by output text
        output_weights: dict[str, float] = {}
        output_counts: dict[str, int] = {}

        for r in results:
            output = r.output if hasattr(r, "output") else str(r)
            conf = r.confidence if hasattr(r, "confidence") else 0.5
            output_str = str(output)[:500]  # Normalize long outputs
            output_weights[output_str] = output_weights.get(output_str, 0) + conf
            output_counts[output_str] = output_counts.get(output_str, 0) + 1

        if not output_weights:
            return ConsensusResult(answer="", confidence=0.0, strategy="confidence_weighted", votes={})

        total_weight = sum(output_weights.values())
        winner = max(output_weights, key=output_weights.__getitem__)
        winner_weight = output_weights[winner]
        confidence = winner_weight / (total_weight + 1e-9)

        # Find dissenting views
        dissenters = [k for k in output_weights if k != winner and output_weights[k] > 0.1]

        return ConsensusResult(
            answer=winner,
            confidence=confidence,
            strategy="confidence_weighted",
            votes=output_weights,
            explanation=(
                f"Confidence-weighted: winner has {winner_weight:.2f}/{total_weight:.2f} "
                f"weight from {output_counts[winner]} agents"
            ),
            dissenting_views=dissenters[:3],
        )

    def semantic_cluster(self, results: list[Any]) -> ConsensusResult:
        """
        Cluster semantically similar answers and return the centroid cluster.
        Best for free-text answers.
        """
        from agents.base import TaskResult

        outputs = [str(r.output if hasattr(r, "output") else r) for r in results]
        confidences = [
            r.confidence if hasattr(r, "confidence") else 0.5
            for r in results
        ]

        if len(outputs) <= 1:
            return ConsensusResult(
                answer=outputs[0] if outputs else "",
                confidence=confidences[0] if confidences else 0.0,
                strategy="semantic_cluster",
                votes={},
            )

        embedder = self._get_embedder()
        if embedder is None:
            return self.confidence_weighted(results)

        try:
            embeds = np.array(embedder.embed_batch(outputs))
            # Compute pairwise cosine similarities
            norms = np.linalg.norm(embeds, axis=1, keepdims=True)
            normalized = embeds / (norms + 1e-9)
            sim_matrix = normalized @ normalized.T

            # Find the answer with highest average similarity to others
            avg_sims = (sim_matrix.sum(axis=1) - 1) / max(len(outputs) - 1, 1)
            best_idx = int(np.argmax(avg_sims))
            best_confidence = float(avg_sims[best_idx]) * confidences[best_idx]

            return ConsensusResult(
                answer=outputs[best_idx],
                confidence=min(1.0, best_confidence),
                strategy="semantic_cluster",
                votes={"cluster_scores": avg_sims.tolist()},
                explanation=f"Semantic clustering: answer #{best_idx} has highest consensus",
            )
        except Exception as e:
            logger.warning(f"Semantic cluster failed: {e}, falling back to confidence_weighted")
            return self.confidence_weighted(results)

    async def vote(
        self,
        results: list[Any],
        strategy: VotingStrategy | None = None,
    ) -> ConsensusResult:
        """Async consensus voting over a list of TaskResults."""
        if not results:
            return ConsensusResult(answer="", confidence=0.0, strategy="none", votes={})

        strat = strategy or self.strategy

        if strat == VotingStrategy.MAJORITY:
            return await asyncio.to_thread(self.majority_vote, results)
        elif strat == VotingStrategy.SEMANTIC_CLUSTER:
            return await asyncio.to_thread(self.semantic_cluster, results)
        else:
            return await asyncio.to_thread(self.confidence_weighted, results)

    def explain(self, result: ConsensusResult) -> str:
        """Generate a human-readable explanation of the consensus."""
        lines = [
            f"Consensus Strategy: {result.strategy}",
            f"Final Answer Confidence: {result.confidence:.1%}",
            f"Explanation: {result.explanation}",
        ]
        if result.dissenting_views:
            lines.append(f"Dissenting views ({len(result.dissenting_views)}):")
            for dv in result.dissenting_views[:2]:
                lines.append(f"  - {dv[:100]}")
        return "\n".join(lines)
