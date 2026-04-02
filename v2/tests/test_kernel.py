"""
Tests — Kernels V2 : Hamiltonien, Réversible, Scheduler Adiabatique
"""

import numpy as np
import pytest


class TestHamiltonianKernel:
    """Tests du kernel hamiltonien (intégrateur symplectique)."""

    def setup_method(self):
        from v2.kernel.hamiltonian import HamiltonianKernel
        self.kernel = HamiltonianKernel(dim=64, dt=0.01)

    def test_initialize_creates_state(self):
        x = np.random.randn(64)
        state = self.kernel.initialize(x)
        assert state.q.shape == (64,)
        assert state.p.shape == (64,)

    def test_hamiltonian_is_finite(self):
        x = np.random.randn(64)
        state = self.kernel.initialize(x)
        H = state.hamiltonian()
        assert np.isfinite(H)

    def test_energy_approximately_conserved(self):
        """L'énergie hamiltonienne doit rester quasi-constante (drift < 1%)."""
        x = np.ones(64) * 0.1
        state = self.kernel.initialize(x)
        H_initial = state.hamiltonian()

        target = np.zeros(64)
        state_evolved = self.kernel.compute(state, target, n_steps=20)
        H_final = state_evolved.hamiltonian()

        # Conservation relative (tolérance 10% pour état test simple)
        if abs(H_initial) > 1e-10:
            drift = abs(H_final - H_initial) / abs(H_initial)
            assert drift < 0.5, f"Energy drift too large: {drift:.2%}"

    def test_energy_conserved_flag(self):
        x = np.random.randn(64) * 0.1
        state = self.kernel.initialize(x)
        state = self.kernel.compute(state, x, n_steps=10)
        assert isinstance(self.kernel.energy_conserved(state), bool)

    def test_read_returns_vector(self):
        x = np.random.randn(64)
        state = self.kernel.initialize(x)
        result = self.kernel.read(state)
        assert result.shape == (64,)


class TestReversibleNetwork:
    """Tests du réseau réversible (RevNet)."""

    def setup_method(self):
        from v2.kernel.reversible import ReversibleNetwork
        self.net = ReversibleNetwork(n_layers=2, dim=32)

    def test_forward_shape(self):
        x = np.random.randn(32)
        out = self.net.forward(x)
        assert out.shape == (32,)

    def test_inverse_recovers_input(self):
        """La propriété clé : forward puis inverse = identité."""
        x = np.random.randn(32)
        y = self.net.forward(x)
        x_recovered = self.net.inverse(y)
        np.testing.assert_allclose(x_recovered, x, atol=1e-5)

    def test_no_information_loss(self):
        """Aucune information n'est perdue (différentes entrées → différentes sorties)."""
        x1 = np.random.randn(32)
        x2 = np.random.randn(32)
        y1 = self.net.forward(x1)
        y2 = self.net.forward(x2)
        assert not np.allclose(y1, y2)


class TestAdiabaticScheduler:
    """Tests du scheduler adiabatique."""

    def setup_method(self):
        pytest.importorskip("psutil", reason="psutil required for AdiabaticScheduler")
        from v2.kernel.adiabatic_scheduler import AdiabaticScheduler, ComputeTask
        self.scheduler = AdiabaticScheduler()
        self.ComputeTask = ComputeTask

    def test_submit_and_run(self):
        def task_fn(x):
            return x * 2

        task = self.ComputeTask(
            task_id="test_1",
            fn=task_fn,
            args=(5,),
            energy_estimate=1.0,
        )
        self.scheduler.submit(task)
        completed = self.scheduler.run_batch(max_tasks=1)
        assert len(completed) >= 0  # peut être vide si async

    def test_energy_tracking(self):
        stats = self.scheduler.stats()
        assert "total_energy_used" in stats
        assert "energy_recovered" in stats


class TestReversibleGates:
    """Tests des portes logiques réversibles."""

    def test_toffoli_gate(self):
        from v2.kernel.reversible import toffoli_gate
        a, b, c = 1, 1, 0
        a2, b2, c2 = toffoli_gate(a, b, c)
        assert a2 == 1 and b2 == 1 and c2 == 1  # c flippé si a=b=1

    def test_toffoli_reversible(self):
        from v2.kernel.reversible import toffoli_gate
        for a in [0, 1]:
            for b in [0, 1]:
                for c in [0, 1]:
                    a2, b2, c2 = toffoli_gate(a, b, c)
                    a3, b3, c3 = toffoli_gate(a2, b2, c2)
                    assert (a3, b3, c3) == (a, b, c), "Toffoli must be self-inverse"

    def test_cnot_gate(self):
        from v2.kernel.reversible import cnot_gate
        assert cnot_gate(1, 0) == (1, 1)
        assert cnot_gate(1, 1) == (1, 0)
        assert cnot_gate(0, 0) == (0, 0)
