"""
Self-Learning Pipeline (CPU)
=============================
Implements continuous self-improvement via:
  1. Task execution → result collection
  2. Quality scoring of results
  3. High-quality pairs → training data
  4. Online fine-tuning with QLoRA
  5. Model evaluation + version gating

Novelty: "CPU Self-Improving Loop" — the agent generates training
data from its own successful task executions, filters by confidence,
and continuously fine-tunes without GPU.

References:
  - Self-Play: Silver et al. (AlphaGo Zero) 2017
  - Constitutional AI: Bai et al. 2022, https://arxiv.org/abs/2212.08073
  - RLHF on CPU: https://github.com/CarperAI/trlx
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from loguru import logger


@dataclass
class TrainingExample:
    instruction: str
    output: str
    confidence: float
    source_agent: str
    timestamp: float = field(default_factory=time.time)
    quality_score: float = 0.0


class SelfLearningPipeline:
    """
    Continuously collects high-quality agent outputs and
    uses them to fine-tune the base model.
    """

    def __init__(
        self,
        output_dir: str = "data/self_learning",
        min_confidence: float = 0.75,
        min_examples_before_train: int = 100,
        model_id: str = "microsoft/phi-2",
    ):
        self.output_dir = Path(output_dir)
        self.min_confidence = min_confidence
        self.min_examples_before_train = min_examples_before_train
        self.model_id = model_id
        self._buffer: list[TrainingExample] = []
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._load_buffer()

    def _load_buffer(self) -> None:
        path = self.output_dir / "buffer.jsonl"
        if path.exists():
            with open(path) as f:
                for line in f:
                    if line.strip():
                        d = json.loads(line)
                        self._buffer.append(TrainingExample(**d))
            logger.info(f"Self-learning: loaded {len(self._buffer)} buffered examples")

    def _save_buffer(self) -> None:
        path = self.output_dir / "buffer.jsonl"
        with open(path, "w") as f:
            for ex in self._buffer:
                f.write(json.dumps({
                    "instruction": ex.instruction,
                    "output": ex.output,
                    "confidence": ex.confidence,
                    "source_agent": ex.source_agent,
                    "timestamp": ex.timestamp,
                    "quality_score": ex.quality_score,
                }) + "\n")

    def score_example(self, example: TrainingExample) -> float:
        """
        Score a training example for quality.
        Uses heuristics; can be replaced with a reward model.
        """
        score = example.confidence

        # Penalize very short outputs
        if len(example.output) < 20:
            score *= 0.5

        # Penalize error-like outputs
        error_patterns = ["[Error", "[error", "failed", "Error:", "Exception"]
        if any(p in example.output for p in error_patterns):
            score *= 0.3

        # Reward structured outputs
        if any(p in example.output for p in ["```", "1.", "•", "Step"]):
            score *= 1.1

        return min(1.0, score)

    def collect(
        self,
        instruction: str,
        output: str,
        confidence: float,
        source_agent: str = "unknown",
    ) -> bool:
        """
        Collect a task result. Returns True if accepted into buffer.
        """
        if confidence < self.min_confidence:
            return False

        example = TrainingExample(
            instruction=instruction,
            output=output,
            confidence=confidence,
            source_agent=source_agent,
        )
        example.quality_score = self.score_example(example)

        if example.quality_score < 0.5:
            return False

        self._buffer.append(example)
        logger.debug(f"Self-learning: collected example (score={example.quality_score:.2f})")

        if len(self._buffer) % 10 == 0:
            self._save_buffer()

        return True

    def should_train(self) -> bool:
        return len(self._buffer) >= self.min_examples_before_train

    def export_training_data(self, path: str | None = None) -> str:
        """Export buffer as JSONL for QLoRA training."""
        path = path or str(self.output_dir / f"train_{int(time.time())}.jsonl")
        # Sort by quality, take top examples
        sorted_examples = sorted(self._buffer, key=lambda x: x.quality_score, reverse=True)
        top_examples = sorted_examples[:500]

        with open(path, "w") as f:
            for ex in top_examples:
                f.write(json.dumps({
                    "instruction": ex.instruction,
                    "output": ex.output,
                }) + "\n")

        logger.info(f"Exported {len(top_examples)} training examples to {path}")
        return path

    async def maybe_train(self) -> bool:
        """Trigger training if buffer is large enough."""
        if not self.should_train():
            logger.debug(
                f"Not enough examples ({len(self._buffer)}/{self.min_examples_before_train})"
            )
            return False

        data_path = self.export_training_data()
        output_path = str(self.output_dir / f"model_{int(time.time())}")

        logger.info(f"Triggering self-learning QLoRA fine-tune: {data_path}")

        # Run QLoRA training in subprocess to avoid blocking
        cmd = [
            "python", "training/qlora/train.py",
            "--model", self.model_id,
            "--dataset", data_path,
            "--output", output_path,
            "--epochs", "1",
            "--max-steps", "200",
        ]
        import subprocess
        result = await asyncio.to_thread(
            subprocess.run, cmd, capture_output=True, text=True, timeout=7200
        )

        if result.returncode == 0:
            logger.info(f"Self-learning training complete: {output_path}")
            self._buffer.clear()
            self._save_buffer()
            return True
        else:
            logger.error(f"Training failed:\n{result.stderr[-500:]}")
            return False

    def stats(self) -> dict:
        return {
            "buffer_size": len(self._buffer),
            "min_confidence": self.min_confidence,
            "ready_to_train": self.should_train(),
            "avg_quality": (
                sum(e.quality_score for e in self._buffer) / len(self._buffer)
                if self._buffer else 0.0
            ),
        }
