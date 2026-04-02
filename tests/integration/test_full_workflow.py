"""Integration tests for full workflow execution."""

import asyncio
import pytest


@pytest.mark.asyncio
@pytest.mark.timeout(60)
async def test_godmod_full_run():
    """Test GodMod orchestrator end-to-end without model."""
    from agents.godmod.orchestrator import GodModOrchestrator
    from agents.autogpt_cpu.agent import AutoGPTCPUAgent
    from agents.openclaw.agent import OpenClawAgent
    from agents.base import AgentConfig, TaskResult

    orc = GodModOrchestrator()
    orc._register_agent("autogpt_cpu", AutoGPTCPUAgent())
    orc._register_agent("openclaw", OpenClawAgent())

    result = await orc.run("What is the capital of France?")
    assert isinstance(result, TaskResult)
    assert result.success is True


@pytest.mark.asyncio
@pytest.mark.timeout(30)
async def test_elder_pinius_integration():
    """Test ElderPinius validates GodMod output."""
    from agents.elder_pinius.validator import ElderPiniusValidator

    validator = ElderPiniusValidator()
    result = await validator.validate(
        task="What is the capital of France?",
        answer="The capital of France is Paris, a city of 2 million people.",
        confidence=0.9,
    )
    assert result.approved is True


@pytest.mark.asyncio
@pytest.mark.timeout(30)
async def test_meta_explorer_cycle():
    """Test Meta-Explorer generates and scores ideas."""
    import tempfile
    import os
    from agents.meta_explorer.explorer import MetaExplorerAgent

    with tempfile.TemporaryDirectory() as tmpdir:
        explorer = MetaExplorerAgent(state_path=os.path.join(tmpdir, "state.json"))
        ideas = explorer.generate_ideas(n=3)
        assert len(ideas) > 0
        assert all(hasattr(i, "combined_score") for i in ideas)
        assert all(i.combined_score > 0 for i in ideas)


@pytest.mark.asyncio
@pytest.mark.timeout(30)
async def test_self_learning_collect():
    """Test self-learning pipeline collects high-quality examples."""
    import tempfile
    from training.pipelines.self_learning import SelfLearningPipeline

    with tempfile.TemporaryDirectory() as tmpdir:
        pipeline = SelfLearningPipeline(output_dir=tmpdir, min_confidence=0.5)
        accepted = pipeline.collect(
            instruction="Explain Python generators",
            output="Python generators use yield to produce values lazily, saving memory.",
            confidence=0.9,
            source_agent="test_agent",
        )
        assert accepted is True
        stats = pipeline.stats()
        assert stats["buffer_size"] >= 1
