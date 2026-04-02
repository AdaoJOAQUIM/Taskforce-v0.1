"""Unit tests for memory components."""

import pytest


class TestMemoryManager:
    @pytest.fixture
    def manager(self, tmp_path):
        from memory.retrieval.manager import MemoryManager
        return MemoryManager(
            agent_id="test_agent",
            short_term_limit=10,
            persist_dir=str(tmp_path / "memory"),
            use_chroma=False,
        )

    def test_add_memory(self, manager):
        mem = manager.add("Test memory content", source="test")
        assert mem.content == "Test memory content"
        assert mem.source == "test"

    def test_search_short_term(self, manager):
        manager.add("Python is a programming language")
        manager.add("JavaScript runs in browsers")
        results = manager.search("Python")
        assert any("Python" in m.content for m in results)

    def test_recent_returns_latest(self, manager):
        for i in range(5):
            manager.add(f"Memory {i}")
        recent = manager.recent(3)
        assert len(recent) == 3

    def test_get_context_formats_string(self, manager):
        manager.add("The capital of France is Paris", importance=0.9)
        ctx = manager.get_context("France capital")
        assert isinstance(ctx, str)

    def test_stats(self, manager):
        manager.add("test")
        stats = manager.stats()
        assert stats["agent_id"] == "test_agent"
        assert stats["short_term"] == 1

    def test_clear_short_term(self, manager):
        manager.add("test 1")
        manager.add("test 2")
        manager.clear_short_term()
        assert len(manager.recent()) == 0


class TestCPUEmbedder:
    @pytest.fixture
    def embedder(self):
        from memory.embeddings.cpu_embedder import CPUEmbedder
        return CPUEmbedder(model_name="sentence-transformers/all-MiniLM-L6-v2")

    def test_embed_returns_list(self, embedder):
        vec = embedder.embed("hello world")
        assert isinstance(vec, list)
        assert len(vec) > 0

    def test_embed_batch(self, embedder):
        texts = ["first text", "second text", "third text"]
        vecs = embedder.embed_batch(texts)
        assert len(vecs) == 3
        assert all(isinstance(v, list) for v in vecs)

    def test_cache_hit(self, embedder):
        text = "cached text"
        v1 = embedder.embed(text)
        v2 = embedder.embed(text)
        assert v1 == v2

    def test_similarity_same_text(self, embedder):
        text = "hello world"
        v = embedder.embed(text)
        sim = embedder.similarity(v, v)
        assert abs(sim - 1.0) < 0.01


class TestConsensusEngine:
    @pytest.fixture
    def engine(self):
        from consensus.voting import ConsensusEngine
        return ConsensusEngine()

    def test_confidence_weighted_single_result(self, engine):
        from agents.base import TaskResult
        results = [TaskResult(task_id="1", agent_id="a", success=True,
                              output="The answer is 42", confidence=0.9)]
        consensus = engine.confidence_weighted(results)
        assert "42" in consensus.answer
        assert consensus.confidence > 0

    def test_majority_vote(self, engine):
        from agents.base import TaskResult
        results = [
            TaskResult(task_id="1", agent_id="a", success=True, output="Paris", confidence=0.9),
            TaskResult(task_id="2", agent_id="b", success=True, output="Paris", confidence=0.8),
            TaskResult(task_id="3", agent_id="c", success=True, output="London", confidence=0.7),
        ]
        consensus = engine.majority_vote(results)
        assert consensus.answer == "Paris"
        assert consensus.confidence > 0.5

    @pytest.mark.asyncio
    async def test_vote_async(self, engine):
        from agents.base import TaskResult
        results = [
            TaskResult(task_id="1", agent_id="a", success=True, output="answer A", confidence=0.8),
        ]
        result = await engine.vote(results)
        assert result.answer == "answer A"
