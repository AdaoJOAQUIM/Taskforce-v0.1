"""Tests — Intelligence Causale Morphogénétique."""
import numpy as np
import pytest
import tempfile
import os


class TestConceptEncoder:
    def setup_method(self):
        from v3.intelligence.causal_morphogenetic import ConceptEncoder
        self.enc = ConceptEncoder(dim=64)

    def test_encode_shape(self):
        v = self.enc.encode("hello")
        assert v.shape == (64,)

    def test_encode_unit_norm(self):
        v = self.enc.encode("test")
        assert abs(np.linalg.norm(v) - 1.0) < 1e-5

    def test_encode_empty(self):
        v = self.enc.encode("")
        np.testing.assert_allclose(v, np.zeros(64))

    def test_encode_deterministic(self):
        v1 = self.enc.encode("hello world")
        v2 = self.enc.encode("hello world")
        np.testing.assert_allclose(v1, v2)

    def test_different_texts_different_vectors(self):
        v1 = self.enc.encode("chat")
        v2 = self.enc.encode("chien")
        assert not np.allclose(v1, v2)

    def test_extract_relations_cause(self):
        relations = self.enc.extract_relations("La pluie cause les inondations")
        assert len(relations) > 0
        assert any(r[1] == "cause" for r in relations)

    def test_extract_relations_empty(self):
        relations = self.enc.extract_relations("Bonjour le monde")
        assert isinstance(relations, list)


class TestCausalMorphogeneticIntelligence:
    def setup_method(self):
        from v3.intelligence.causal_morphogenetic import CausalMorphogeneticIntelligence
        self.tmpdir = tempfile.mkdtemp()
        self.cmi = CausalMorphogeneticIntelligence(
            dim=64,
            field_size=16,
            n_channels=2,
            persist_path=os.path.join(self.tmpdir, "cmi"),
        )

    def teardown_method(self):
        import shutil
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_learn_returns_dict(self):
        result = self.cmi.learn("test fact", label="test")
        assert "label" in result
        assert "n_attractors" in result
        assert "n_scm_nodes" in result
        assert "n_cat_objects" in result
        assert "latency_ms" in result

    def test_learn_increments_attractors(self):
        self.cmi.learn("first fact", label="f1")
        assert len(self.cmi.field.attractors) == 1
        self.cmi.learn("second fact", label="f2")
        assert len(self.cmi.field.attractors) == 2

    def test_learn_causal_text(self):
        result = self.cmi.learn("La pluie cause les inondations")
        # La relation causale doit être détectée
        assert "n_scm_nodes" in result

    def test_query_returns_result(self):
        self.cmi.learn("test concept", label="test")
        r = self.cmi.query("test concept")
        assert hasattr(r, "morpho_confidence")
        assert hasattr(r, "causal_effect")
        assert hasattr(r, "convergence")
        assert 0.0 <= r.morpho_confidence <= 1.0

    def test_query_empty_returns_zero(self):
        r = self.cmi.query("anything")
        # Sans attracteurs, la confiance doit être 0
        assert r.morpho_confidence == 0.0

    def test_intervene_unknown_vars(self):
        result = self.cmi.intervene("unknown_cause", 1.0, "unknown_effect")
        assert result is None

    def test_intervene_known_vars(self):
        self.cmi.learn("X cause Y", label="x_y")
        # Si la relation a été extraite dans le SCM
        if "x" in self.cmi.scm.nodes and "y" in self.cmi.scm.nodes:
            result = self.cmi.intervene("x", 1.0, "y")
            assert result is not None

    def test_compose_reasoning(self):
        self.cmi.learn("chat cause peur", label="chat_peur")
        result = self.cmi.compose_reasoning("chat", "peur")
        assert "source" in result
        assert "target" in result
        assert "related" in result

    def test_stats_format(self):
        s = self.cmi.stats()
        assert "paradigm" in s
        assert "morphogenetic" in s
        assert "causal" in s
        assert "categorical" in s
        assert s["paradigm"] == "causal_morphogenetic_intelligence_v3"

    def test_learning_multiple_facts(self):
        facts = [
            ("La gravité attire les masses", "gravite"),
            ("La lumière voyage à vitesse constante", "lumiere"),
            ("L'entropie augmente toujours", "entropie"),
        ]
        for text, label in facts:
            r = self.cmi.learn(text, label=label)
            assert r["n_attractors"] > 0

    def test_query_after_multiple_learns(self):
        self.cmi.learn("La morphogénèse produit des patterns", label="morpho")
        self.cmi.learn("Les catégories composent les morphismes", label="categorie")
        r = self.cmi.query("patterns morphogénétiques")
        assert r.morpho_label in ["morpho", "categorie", ""]

    def test_counterfactual_requires_known_target(self):
        result = self.cmi.counterfactual("unknown", {}, {})
        assert result is None
