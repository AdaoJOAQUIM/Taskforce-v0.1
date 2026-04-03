"""Tests — Reaction-Diffusion (Turing 1952)."""
import numpy as np
import pytest


class TestRDState:
    def setup_method(self):
        from v3.kernel.reaction_diffusion import RDState
        self.state = RDState(
            u=np.ones((16, 16)) * 0.5,
            v=np.ones((16, 16)) * 0.25,
        )

    def test_energy_positive(self):
        E = self.state.energy()
        assert E >= 0

    def test_fingerprint_deterministic(self):
        f1 = self.state.fingerprint()
        f2 = self.state.fingerprint()
        assert f1 == f2

    def test_to_vector_shape(self):
        v = self.state.to_vector(size=64)
        assert v.shape == (64,)

    def test_clone_independent(self):
        clone = self.state.clone()
        clone.u[0, 0] = 999.0
        assert self.state.u[0, 0] != 999.0


class TestReactionDiffusionField:
    def setup_method(self):
        from v3.kernel.reaction_diffusion import ReactionDiffusionField
        self.rd = ReactionDiffusionField(height=16, width=16, F=0.035, k=0.065)

    def test_init_shape(self):
        assert self.rd.state.u.shape == (16, 16)
        assert self.rd.state.v.shape == (16, 16)

    def test_step_changes_state(self):
        u_before = self.rd.state.u.copy()
        self.rd.step(10)
        assert not np.allclose(self.rd.state.u, u_before)

    def test_step_keeps_bounds(self):
        self.rd.step(100)
        assert np.all(self.rd.state.u >= 0)
        assert np.all(self.rd.state.u <= 1)
        assert np.all(self.rd.state.v >= 0)
        assert np.all(self.rd.state.v <= 1)

    def test_perturb_changes_state(self):
        u_before = self.rd.state.u.copy()
        vec = np.random.randn(32)
        self.rd.perturb(vec)
        assert not np.allclose(self.rd.state.u, u_before)

    def test_laplacian_periodic(self):
        """Le Laplacien doit respecter les conditions périodiques."""
        Z = np.ones((16, 16))
        L = self.rd._laplacian(Z)
        np.testing.assert_allclose(L, np.zeros((16, 16)), atol=1e-10)

    def test_similarity_self(self):
        snap = self.rd.snapshot()
        sim = self.rd.similarity(snap)
        assert abs(sim - 1.0) < 1e-6

    def test_similarity_different(self):
        snap1 = self.rd.snapshot()
        self.rd.step(200)
        snap2 = self.rd.snapshot()
        sim = self.rd.similarity(snap2)
        assert -1.0 <= sim <= 1.0

    def test_evolve_to_attractor(self):
        state, n_steps = self.rd.evolve_to_attractor(max_steps=500, check_every=50)
        assert n_steps > 0
        assert state.u.shape == (16, 16)

    def test_reset_changes_params(self):
        self.rd.reset("stripes")
        assert abs(self.rd.F - 0.060) < 1e-6

    def test_stats_keys(self):
        s = self.rd.stats()
        assert "energy" in s
        assert "fingerprint" in s
        assert "F" in s
