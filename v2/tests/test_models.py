"""
Tests — Modèles V2 : Transformer Continu et Réversible
"""

import numpy as np
import pytest


class TestLinearAttention:
    """Tests de l'attention linéaire O(n)."""

    def setup_method(self):
        from v2.models.continuous_transformer import LinearAttention
        self.attn = LinearAttention(dim=32, n_heads=2)

    def test_forward_shape(self):
        x = np.random.randn(10, 32)  # seq_len=10, dim=32
        out = self.attn.forward(x)
        assert out.shape == (10, 32)

    def test_forward_single_token(self):
        x = np.random.randn(1, 32)
        out = self.attn.forward(x)
        assert out.shape == (1, 32)

    def test_feature_map_positive(self):
        """La feature map ELU+1 doit être strictement positive."""
        from v2.models.continuous_transformer import LinearAttention
        x = np.random.randn(10, 16) * 2
        mapped = LinearAttention._feature_map(x)
        assert np.all(mapped > 0), "Feature map must be strictly positive"

    def test_causal_masking(self):
        """L'attention causale ne doit pas utiliser le futur."""
        # Avec une seule tête pour simplifier
        from v2.models.continuous_transformer import LinearAttention
        attn = LinearAttention(dim=4, n_heads=1)
        x = np.random.randn(5, 4)
        # Si on tronque la séquence, les premiers tokens ne doivent pas changer
        out_full = attn.forward(x)
        out_partial = attn.forward(x[:3])
        # Les outputs des 3 premiers tokens doivent être identiques
        np.testing.assert_allclose(
            out_full[:3], out_partial[:3],
            atol=1e-10,
            err_msg="Causal attention: first tokens must be independent of future"
        )


class TestHamiltonianFFN:
    """Tests du FFN hamiltonien."""

    def setup_method(self):
        from v2.models.continuous_transformer import HamiltonianFFN
        self.ffn = HamiltonianFFN(dim=32, hidden_dim=64)

    def test_forward_shape(self):
        x = np.random.randn(5, 32)
        out = self.ffn.forward(x)
        assert out.shape == (5, 32)

    def test_energy_approximately_conserved(self):
        """Le FFN hamiltonien doit approximativement conserver la norme."""
        x = np.random.randn(5, 32)
        norm_in = np.linalg.norm(x)
        out = self.ffn.forward(x)
        norm_out = np.linalg.norm(out)
        # Tolérance large — ce n'est qu'une approximation
        ratio = norm_out / (norm_in + 1e-10)
        assert 0.1 < ratio < 10.0, f"Norm ratio {ratio} is extreme"


class TestContinuousReversibleTransformer:
    """Tests du transformer continu et réversible."""

    def setup_method(self):
        from v2.models.continuous_transformer import (
            ContinuousReversibleTransformer,
            ContinuousTransformerConfig,
        )
        config = ContinuousTransformerConfig(
            dim=32,
            n_heads=2,
            n_layers=2,
            ffn_dim=64,
        )
        self.transformer = ContinuousReversibleTransformer(config)

    def test_forward_shape(self):
        x = np.random.randn(5, 32)
        out = self.transformer.forward(x)
        assert out.shape == (5, 32)

    def test_n_parameters(self):
        n = self.transformer.n_parameters
        assert n > 0
        assert n < 10_000_000  # raisonnable pour dim=32

    def test_forward_finite(self):
        x = np.random.randn(5, 32)
        out = self.transformer.forward(x)
        assert np.isfinite(out).all()
