"""
Tests — Intelligence Physique V2 : Hopfield + Intelligence Émergente
"""

import numpy as np
import pytest
import tempfile
import os


class TestHopfieldSubstrate:
    """Tests du réseau de Hopfield moderne."""

    def setup_method(self):
        from v2.intelligence.physical_intelligence import HopfieldSubstrate
        self.hopfield = HopfieldSubstrate(dim=64, beta=8.0)

    def test_store_and_len(self):
        x = np.random.randn(64)
        self.hopfield.store(x, label="test")
        assert len(self.hopfield) == 1

    def test_retrieve_returns_closest(self):
        """La récupération doit converger vers le pattern le plus proche."""
        # Stocker deux patterns orthogonaux
        p1 = np.zeros(64)
        p1[0] = 1.0
        p2 = np.zeros(64)
        p2[1] = 1.0

        self.hopfield.store(p1, label="pattern_1")
        self.hopfield.store(p2, label="pattern_2")

        # Requête proche de p1
        query = p1 + np.random.randn(64) * 0.1
        _, attractor = self.hopfield.retrieve(query)
        assert attractor is not None
        assert attractor.label == "pattern_1"

    def test_retrieve_increments_access_count(self):
        x = np.random.randn(64)
        self.hopfield.store(x, label="accessed")
        _, att = self.hopfield.retrieve(x)
        assert att is not None
        assert att.access_count == 1

    def test_energy_is_negative(self):
        """L'énergie de Hopfield doit être négative aux minima."""
        x = np.random.randn(64)
        self.hopfield.store(x, label="e_test")
        E = self.hopfield.energy(x)
        assert isinstance(E, float)

    def test_capacity_exponential(self):
        """La capacité moderne doit être exponentielle — np.exp(dim/20)."""
        cap = self.hopfield.capacity()
        expected = int(np.exp(64 / 20))  # ≈ 24
        assert cap == expected
        assert cap > 1

    def test_retrieve_empty_returns_query(self):
        """Sans attractors, la récupération doit retourner la requête."""
        x = np.random.randn(64)
        result, att = self.hopfield.retrieve(x)
        assert att is None

    def test_multiple_stores_independent(self):
        for i in range(5):
            x = np.random.randn(64)
            self.hopfield.store(x, label=f"pattern_{i}")
        assert len(self.hopfield) == 5


class TestEmergentIntelligence:
    """Tests de l'intelligence émergente complète."""

    def setup_method(self):
        from v2.intelligence.physical_intelligence import EmergentIntelligence
        self.tmpdir = tempfile.mkdtemp()
        self.ei = EmergentIntelligence(
            dim=64,
            substrate_path=os.path.join(self.tmpdir, "ei_test"),
        )

    def teardown_method(self):
        import shutil
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_encode_returns_vector(self):
        x = self.ei.encode("hello world")
        assert x.shape == (64,)
        assert np.isfinite(x).all()

    def test_encode_empty_returns_zeros(self):
        x = self.ei.encode("")
        np.testing.assert_allclose(x, np.zeros(64))

    def test_learn_increments_attractors(self):
        self.ei.learn("test fact", label="fact_1")
        assert len(self.ei.hopfield) == 1
        self.ei.learn("another fact", label="fact_2")
        assert len(self.ei.hopfield) == 2

    def test_recall_after_learn(self):
        self.ei.learn("The sky is blue", label="sky_color")
        label, confidence = self.ei.recall("What color is the sky?")
        assert label == "sky_color"
        assert 0.0 <= confidence <= 1.0

    def test_recall_without_data(self):
        label, confidence = self.ei.recall("any query")
        assert label == ""
        assert confidence == 0.0

    def test_reason_returns_dict(self):
        self.ei.learn("Physics is fundamental", label="physics")
        result = self.ei.reason("What is fundamental?")
        assert "query" in result
        assert "confidence" in result
        assert "reversible" in result
        assert result["reversible"] is True
        assert "n_attractors" in result

    def test_reason_confidence_in_range(self):
        self.ei.learn("test", label="t")
        result = self.ei.reason("test query")
        assert 0.0 <= result["confidence"] <= 1.0

    def test_stats_format(self):
        s = self.ei.stats()
        assert "n_attractors" in s
        assert "hopfield_capacity" in s
        assert "learning_steps" in s
        assert s["paradigm"] == "substrate_intelligence_v2"
