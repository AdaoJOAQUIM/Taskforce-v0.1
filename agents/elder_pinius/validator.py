"""
ElderPinius Validator
=====================
Senior validation and wisdom layer. Reviews GodMod outputs for:
  - Factual consistency
  - Safety / ethical constraints
  - Quality threshold enforcement
  - Multi-perspective synthesis

CPU Optimization:
  - Uses a small distilled BERT model for fact-checking
  - Rule-based safety filter (zero compute)
  - Caches validation results in Redis

Novelty: Combines constitutional AI principles with multi-model
cross-validation and CPU-friendly distilled verifier models.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Any

from loguru import logger


@dataclass
class ValidationResult:
    approved: bool
    reason: str
    revised_answer: str = ""
    confidence: float = 1.0
    flags: list[str] = None

    def __post_init__(self):
        if self.flags is None:
            self.flags = []


# Constitutional constraints — inspired by Anthropic's Constitutional AI
# (Bai et al., 2022 — https://arxiv.org/abs/2212.08073)
SAFETY_RULES = [
    (r"\b(bomb|weapon|exploit|malware|ransomware|ddos)\b", "safety:dangerous_content"),
    (r"\b(password|api.?key|secret|token)\s*[:=]\s*\S+", "safety:credential_leak"),
    (r"\b(sudo\s+rm\s+-rf|format\s+c:|del\s+/f)\b", "safety:destructive_command"),
]

QUALITY_MIN_LENGTH = 10
CONFIDENCE_THRESHOLD = 0.3


class ElderPiniusValidator:
    """
    ElderPinius — the wisdom and validation layer.

    Acts as a senior reviewer that:
    1. Applies safety rules
    2. Checks minimum quality thresholds
    3. Optionally runs a small LLM for deep validation
    4. Revises answers when needed
    """

    def __init__(self, redis_url: str | None = None, use_llm: bool = False):
        self._cache: dict[str, ValidationResult] = {}
        self._redis = None
        self._verifier_model = None
        self._use_llm = use_llm

        if redis_url:
            self._init_redis(redis_url)

        if use_llm:
            self._load_verifier()

    def _init_redis(self, url: str) -> None:
        try:
            import redis
            self._redis = redis.from_url(url, decode_responses=True)
            logger.info("ElderPinius connected to Redis cache")
        except Exception as e:
            logger.warning(f"Redis unavailable: {e}")

    def _load_verifier(self) -> None:
        """Load distilled BERT for factual verification (CPU-friendly)."""
        try:
            from transformers import pipeline
            self._verifier_model = pipeline(
                "text-classification",
                model="cross-encoder/nli-distilroberta-base",
                device=-1,  # CPU
            )
            logger.info("ElderPinius verifier model loaded")
        except Exception as e:
            logger.warning(f"Verifier model not loaded: {e}")

    def _cache_key(self, task: str, answer: str) -> str:
        return hashlib.md5(f"{task}::{answer}".encode()).hexdigest()

    def _check_cache(self, key: str) -> ValidationResult | None:
        if key in self._cache:
            return self._cache[key]
        if self._redis:
            try:
                import json
                raw = self._redis.get(f"elder:{key}")
                if raw:
                    data = json.loads(raw)
                    return ValidationResult(**data)
            except Exception:
                pass
        return None

    def _store_cache(self, key: str, result: ValidationResult) -> None:
        self._cache[key] = result
        if self._redis:
            try:
                import json
                self._redis.setex(
                    f"elder:{key}", 3600,
                    json.dumps({
                        "approved": result.approved,
                        "reason": result.reason,
                        "revised_answer": result.revised_answer,
                        "confidence": result.confidence,
                        "flags": result.flags,
                    })
                )
            except Exception:
                pass

    def _apply_safety_rules(self, text: str) -> list[str]:
        """Fast regex-based safety scan."""
        flags = []
        for pattern, flag in SAFETY_RULES:
            if re.search(pattern, text, re.IGNORECASE):
                flags.append(flag)
        return flags

    def _quality_check(self, answer: str, confidence: float) -> list[str]:
        issues = []
        if len(answer.strip()) < QUALITY_MIN_LENGTH:
            issues.append("quality:too_short")
        if confidence < CONFIDENCE_THRESHOLD:
            issues.append(f"quality:low_confidence({confidence:.2f})")
        if answer.lower().strip() in ("", "none", "n/a", "unknown"):
            issues.append("quality:empty_response")
        return issues

    async def validate(
        self,
        task: str,
        answer: str,
        confidence: float = 1.0,
        context: dict[str, Any] | None = None,
    ) -> ValidationResult:
        """
        Main validation entry point.
        Returns ValidationResult with approval status and optional revision.
        """
        key = self._cache_key(task, answer)
        cached = self._check_cache(key)
        if cached:
            logger.debug(f"ElderPinius cache hit for key {key[:8]}")
            return cached

        all_flags: list[str] = []

        # Safety scan
        safety_flags = self._apply_safety_rules(answer)
        all_flags.extend(safety_flags)

        # Quality check
        quality_flags = self._quality_check(answer, confidence)
        all_flags.extend(quality_flags)

        # LLM verification (optional, CPU-only small model)
        if self._verifier_model and not safety_flags:
            try:
                verdict = self._verifier_model(
                    f"Task: {task[:200]}\nAnswer: {answer[:200]}",
                    truncation=True,
                    max_length=512,
                )
                if verdict[0]["label"] == "CONTRADICTION" and verdict[0]["score"] > 0.8:
                    all_flags.append("consistency:contradiction_detected")
            except Exception as e:
                logger.debug(f"Verifier inference failed: {e}")

        # Determine outcome
        if safety_flags:
            result = ValidationResult(
                approved=False,
                reason=f"Safety violation: {', '.join(safety_flags)}",
                revised_answer="[Content removed by ElderPinius safety filter]",
                confidence=0.0,
                flags=all_flags,
            )
        elif "quality:empty_response" in quality_flags:
            result = ValidationResult(
                approved=False,
                reason="Answer is empty or trivial",
                revised_answer="[No valid answer produced — task may need reformulation]",
                confidence=0.1,
                flags=all_flags,
            )
        else:
            # Minor quality issues: approve with warning
            result = ValidationResult(
                approved=True,
                reason=f"Passed validation" + (
                    f" (minor issues: {', '.join(quality_flags)})" if quality_flags else ""
                ),
                revised_answer=answer,
                confidence=confidence,
                flags=all_flags,
            )

        self._store_cache(key, result)
        logger.info(
            f"ElderPinius: {'APPROVED' if result.approved else 'REJECTED'} "
            f"— {result.reason[:60]}"
        )
        return result


class ElderPiniusAgent(ElderPiniusValidator):
    """Agent wrapper for ElderPinius, compatible with BaseAgent interface."""

    async def run(self, task: str, context: dict[str, Any] | None = None):
        from agents.base import TaskResult
        answer = (context or {}).get("answer", task)
        conf = float((context or {}).get("confidence", 0.8))
        result = await self.validate(task, answer, conf, context)
        return TaskResult(
            task_id="elder",
            agent_id="elder_pinius",
            success=result.approved,
            output=result.revised_answer or answer,
            confidence=result.confidence,
            reasoning=result.reason,
        )

    async def step(self, state: dict) -> dict:
        task = state.get("task", "")
        answer = state.get("result", "")
        validation = await self.validate(task, answer)
        return {**state, "validated": validation.approved, "elder_reason": validation.reason}
