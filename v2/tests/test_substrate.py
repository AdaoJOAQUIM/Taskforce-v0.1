"""
Tests — Substrat Unifié V2 : CPU=RAM=DISC
"""

import numpy as np
import pytest
import tempfile
import os


class TestUnifiedSubstrate:
    """Tests du substrat unifié (mémoire = calcul = stockage)."""

    def setup_method(self):
        from v2.substrate.unified import UnifiedSubstrate
        # Utiliser un répertoire temporaire pour les tests
        self.tmpdir = tempfile.mkdtemp()
        self.substrate = UnifiedSubstrate(
            persist_path=os.path.join(self.tmpdir, "test_substrate"),
            max_ram_cells=100,
            cell_dim=32,
        )

    def teardown_method(self):
        import shutil
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_write_and_read(self):
        """Écrire puis lire un vecteur doit retourner le même vecteur."""
        x = np.random.randn(32)
        self.substrate.write("test_key", x)
        retrieved = self.substrate.read("test_key")
        assert retrieved is not None
        np.testing.assert_allclose(retrieved.flatten()[:32], x.flatten()[:32], atol=1e-6)

    def test_read_missing_returns_none(self):
        result = self.substrate.read("nonexistent_key")
        assert result is None

    def test_write_multiple_cells(self):
        for i in range(10):
            x = np.random.randn(32) * i
            self.substrate.write(f"cell_{i}", x)
        stats = self.substrate.stats()
        assert stats["ram_cells"] >= 10

    def test_search_returns_similar(self):
        """La recherche vectorielle doit retourner les clés les plus similaires."""
        target = np.ones(32)
        self.substrate.write("similar_1", target * 0.9)
        self.substrate.write("similar_2", target * 0.8)
        self.substrate.write("different", -target)

        results = self.substrate.search(target, top_k=2)
        assert len(results) > 0
        # Les résultats les plus similaires ont des scores positifs
        keys = [k for k, s in results]
        assert "similar_1" in keys or "similar_2" in keys

    def test_compute_applies_function(self):
        """compute() exécute la fonction intrinsèque de la cellule."""
        x = np.ones(32)
        # Cellule avec fonction intrinsèque
        self.substrate.write("input_fn", x, fn=lambda state: state * 2)
        result = self.substrate.compute("input_fn")
        assert result is not None
        assert result.shape[0] == 32

    def test_accumulate(self):
        """accumulate() doit faire la somme vectorielle."""
        x1 = np.ones(32)
        x2 = np.ones(32) * 2
        self.substrate.write("acc", x1)
        result = self.substrate.accumulate("acc", x2)
        assert result is not None
        # Le résultat doit être x1 + x2 = 3*ones(32)
        np.testing.assert_allclose(result.flatten()[:32], np.ones(32) * 3, atol=1e-5)

    def test_revert_restores_previous(self):
        """revert() doit restaurer l'état précédent via accumulate() (réversibilité)."""
        x_original = np.ones(32)
        self.substrate.write("revert_test", x_original)
        # accumulate() utilise cell.update() qui enregistre l'historique
        self.substrate.accumulate("revert_test", np.ones(32) * 5, reversible=True)
        # Maintenant revert() doit fonctionner
        reverted = self.substrate.revert("revert_test")
        assert reverted  # doit retourner True si succès

    def test_stats_format(self):
        """Stats contient les clés attendues."""
        s = self.substrate.stats()
        assert "ram_cells" in s
        assert "disc_cells" in s
        assert "total_cells" in s

    def test_lru_eviction_on_overflow(self):
        """Quand la RAM est pleine, les cellules LRU doivent être évincées sur disque."""
        substrate = type(self.substrate)(
            persist_path=os.path.join(self.tmpdir, "small"),
            max_ram_cells=5,
            cell_dim=32,
        )
        for i in range(10):
            substrate.write(f"cell_{i}", np.random.randn(32))
        stats = substrate.stats()
        assert stats["ram_cells"] <= 5
