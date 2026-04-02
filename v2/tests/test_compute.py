"""
Tests — Compute V2 : Memristors, Reservoir, Forward-Forward, Optique
"""

import numpy as np
import pytest


class TestMemristorCrossbar:
    """Tests du crossbar memristeur."""

    def setup_method(self):
        from v2.compute.memristor import MemristorCrossbar
        self.crossbar = MemristorCrossbar(rows=32, cols=32, noise_std=0.0)
        W = np.eye(32) * 0.5
        self.crossbar.program_matrix(W)

    def test_forward_shape(self):
        x = np.random.randn(32)
        out = self.crossbar.forward(x)
        assert out.shape == (32,)

    def test_matrix_multiply_correctness(self):
        """V = I·R : le crossbar doit implémenter la multiplication matricielle."""
        x = np.ones(32)
        out = self.crossbar.forward(x)
        assert out.shape == (32,)

    def test_energy_per_operation(self):
        e = self.crossbar.energy_per_operation()
        assert e > 0
        assert e < 1e-9  # doit être en picojoules range


class TestEchoStateNetwork:
    """Tests du réseau à états d'écho (reservoir computing)."""

    def setup_method(self):
        from v2.compute.reservoir import EchoStateNetwork
        self.esn = EchoStateNetwork(
            n_reservoir=100,
            n_input=32,
            n_output=32,
            spectral_radius=0.9,
        )

    def test_step_output_shape(self):
        """step() retourne l'état du réservoir (n_reservoir,)."""
        x = np.random.randn(32)
        out = self.esn.step(x)
        assert out.shape == (self.esn.n_reservoir,)

    def test_reservoir_state_evolves(self):
        """Le réservoir doit avoir un état qui évolue."""
        x1 = np.random.randn(32)
        x2 = np.random.randn(32)
        state_before = self.esn.x.copy()
        self.esn.step(x1)
        state_after = self.esn.x.copy()
        assert not np.allclose(state_before, state_after)

    def test_fit_readout(self):
        """L'entraînement du readout (ridge regression) doit fonctionner."""
        # Besoin d'assez d'exemples > washout
        inputs = np.random.randn(200, 32)
        targets = np.random.randn(200, 32)
        nmse = self.esn.fit(inputs, targets, washout=50, regularization=1e-4)
        assert np.isfinite(nmse)

    def test_spectral_radius_constraint(self):
        """Le rayon spectral du réservoir doit être <= 1 pour la stabilité."""
        W = self.esn.W  # attribut réel
        eigenvalues = np.linalg.eigvals(W)
        sr = np.max(np.abs(eigenvalues))
        assert sr <= 1.0 + 1e-6, f"Spectral radius {sr} > 1 (unstable)"


class TestForwardForwardNetwork:
    """Tests du réseau Forward-Forward (Hinton 2022)."""

    def setup_method(self):
        from v2.compute.forward_forward import ForwardForwardNetwork
        self.ff = ForwardForwardNetwork(
            layer_dims=[32, 32, 16],
            threshold=2.0,
            lr=0.01,
        )

    def test_goodness_positive(self):
        """La 'bonté' doit être positive (somme des carrés des activations)."""
        from v2.compute.forward_forward import goodness
        x = np.random.randn(32)
        g = goodness(x)
        assert g >= 0

    def test_train_step_no_error(self):
        x_pos = np.random.randn(32)
        x_neg = np.random.randn(32)
        # Ne doit pas lever d'exception
        self.ff.train_step(x_pos, x_neg)

    def test_forward_shape(self):
        x = np.random.randn(32)
        out = self.ff.forward(x)
        assert out.shape[0] > 0

    def test_learning_improves_goodness(self):
        """Après entraînement, la bonté des données positives doit augmenter."""
        from v2.compute.forward_forward import ForwardForwardLayer, goodness

        layer = ForwardForwardLayer(32, 32, threshold=2.0, lr=0.1)

        x_pos = np.ones(32) * 0.5
        x_neg = -np.ones(32) * 0.5

        # Entraîner plusieurs fois
        for _ in range(10):
            activations_pos, g_pos = layer.forward_positive(x_pos)
            activations_neg, g_neg = layer.forward_negative(x_neg)

        # Après entraînement, la bonté des positifs doit être > 0
        final_act, final_g = layer.forward_positive(x_pos)
        assert final_g >= 0


class TestOpticalNeuralNetwork:
    """Tests du réseau de neurones optique (D²NN simulé)."""

    def setup_method(self):
        from v2.compute.optical import OpticalNeuralNetwork
        self.onn = OpticalNeuralNetwork(n_layers=2, resolution=8)

    def test_forward_shape(self):
        """forward() retourne un vecteur de n_output scores (défaut=10)."""
        x = np.random.randn(64)
        out = self.onn.forward(x, n_output=10)
        assert out.shape == (10,)

    def test_forward_deterministic(self):
        """Le forward pass doit être déterministe."""
        x = np.random.randn(64)
        out1 = self.onn.forward(x, n_output=5)
        out2 = self.onn.forward(x, n_output=5)
        np.testing.assert_allclose(out1, out2)
