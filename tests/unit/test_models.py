"""Unit tests for model registry and quantization."""

import pytest


class TestModelRegistry:
    @pytest.fixture
    def registry(self):
        from models.registry import ModelRegistry
        return ModelRegistry()

    def test_list_models_returns_catalog(self, registry):
        models = registry.list_models()
        assert len(models) >= 10

    def test_list_models_filter_by_tag(self, registry):
        embedding_models = registry.list_models(tag="embedding")
        assert all("embedding" in m.tags for m in embedding_models)

    def test_load_creates_cpu_model(self, registry):
        from models.registry import CPUModel
        model = registry.load("phi3-mini-q4")
        assert isinstance(model, CPUModel)

    def test_load_stub_for_unknown_model(self, registry):
        model = registry.load("nonexistent-model-xyz")
        assert model is not None

    def test_model_generates_stub(self, registry):
        model = registry.load("phi3-mini-q4")
        result = model.generate("hello")
        assert isinstance(result, str)

    def test_model_embeds_stub(self, registry):
        model = registry.load("all-minilm-l6")
        embedding = model.embed("hello world")
        assert isinstance(embedding, list)
        assert len(embedding) > 0

    def test_register_custom_model(self, registry):
        from models.registry import ModelSpec, ModelBackend
        custom = ModelSpec(
            name="custom-test", backend=ModelBackend.STUB,
            model_id="test", description="Test model",
        )
        registry.register(custom)
        assert registry.get_spec("custom-test") is not None

    def test_unload_removes_from_cache(self, registry):
        registry.load("phi3-mini-q4")
        registry.unload("phi3-mini-q4")
        assert "phi3-mini-q4" not in registry._loaded


class TestMoE:
    def test_moe_creation(self):
        from models.moe.mixture_of_experts import build_default_moe
        moe = build_default_moe()
        assert len(moe.experts) == 5

    def test_cpu_router_routes_code(self):
        from models.moe.mixture_of_experts import CPURouter, ExpertSpec
        experts = [
            ExpertSpec(0, "General", "phi3-mini-q4", "general"),
            ExpertSpec(1, "Code", "deepseek-coder-6.7b-q4", "code"),
        ]
        routing = CPURouter.keyword_route("write a python function", experts)
        # Should prefer code expert
        expert_ids = [eid for eid, _ in routing]
        assert 1 in expert_ids

    @pytest.mark.asyncio
    async def test_moe_generate(self):
        from models.moe.mixture_of_experts import build_default_moe
        moe = build_default_moe()
        result = await moe.generate("hello", max_tokens=50)
        assert isinstance(result, str)
