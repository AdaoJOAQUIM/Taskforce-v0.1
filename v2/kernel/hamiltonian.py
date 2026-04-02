"""
Hamiltonian Intelligence Kernel
=================================
Principe : tout calcul est une évolution hamiltonienne.
H(q, p) = énergie cinétique + énergie potentielle = constante.

En computation :
  q = état de la mémoire (positions généralisées)
  p = momentum de calcul (impulsions généralisées)
  H = énergie totale du système = invariant de calcul

Un système hamiltonien :
  - Conserve l'énergie totale
  - Est réversible dans le temps
  - Ne dissipe aucune chaleur
  - Peut "défaire" n'importe quel calcul

Références :
  - Hamiltonian Neural Networks : Greydanus et al. 2019
    https://arxiv.org/abs/1906.01563
  - Symplectic Integrators : Leimkuhler & Reich 2004
  - Classical Mechanics : Goldstein, Poole & Safko
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field
from typing import Callable, Any
import time


@dataclass
class HamiltonianState:
    """
    État complet d'un système hamiltonien.
    q = positions (mémoire/état)
    p = impulsions (vitesse de calcul)
    t = temps (progression du calcul)
    H = énergie totale (invariant — ne doit jamais changer)
    """
    q: np.ndarray          # positions généralisées
    p: np.ndarray          # impulsions généralisées
    t: float = 0.0         # temps de calcul
    H0: float = 0.0        # énergie initiale (référence)
    history: list = field(default_factory=list)

    def energy_drift(self) -> float:
        """Mesure de la dérive d'énergie — doit rester ~0."""
        return abs(self.hamiltonian() - self.H0) / (abs(self.H0) + 1e-10)

    def hamiltonian(self) -> float:
        """H = T + V = énergie cinétique + potentielle."""
        T = 0.5 * np.sum(self.p ** 2)           # cinétique
        V = 0.5 * np.sum(self.q ** 2)           # potentielle (harmonique)
        return float(T + V)

    def snapshot(self) -> dict:
        return {
            "t": self.t,
            "q_norm": float(np.linalg.norm(self.q)),
            "p_norm": float(np.linalg.norm(self.p)),
            "H": self.hamiltonian(),
            "energy_drift": self.energy_drift(),
        }


class SymplecticIntegrator:
    """
    Intégrateur symplectique (Störmer-Verlet / Leapfrog).

    Propriété clé : préserve exactement le volume de l'espace de phases.
    → La transformation est réversible à précision machine.
    → Aucune énergie dissipée numériquement.

    Superieur à Runge-Kutta pour les systèmes hamiltoniens
    car RK4 dissipe de l'énergie numériquement.
    """

    def __init__(self, dt: float = 0.01):
        self.dt = dt

    def step(
        self,
        state: HamiltonianState,
        grad_V: Callable[[np.ndarray], np.ndarray],
        grad_T: Callable[[np.ndarray], np.ndarray] | None = None,
    ) -> HamiltonianState:
        """
        Un pas Störmer-Verlet (réversible, symplectique).

        p_{n+1/2} = p_n - (dt/2) * ∇V(q_n)
        q_{n+1}   = q_n + dt * ∇T(p_{n+1/2})
        p_{n+1}   = p_{n+1/2} - (dt/2) * ∇V(q_{n+1})
        """
        dt = self.dt
        if grad_T is None:
            grad_T = lambda p: p  # T = p²/2 → ∇T = p

        # Demi-pas d'impulsion
        p_half = state.p - (dt / 2) * grad_V(state.q)
        # Pas complet de position
        q_new = state.q + dt * grad_T(p_half)
        # Demi-pas d'impulsion (avec nouvelle position)
        p_new = p_half - (dt / 2) * grad_V(q_new)

        new_state = HamiltonianState(
            q=q_new,
            p=p_new,
            t=state.t + dt,
            H0=state.H0,
            history=state.history,
        )
        return new_state

    def step_reverse(
        self,
        state: HamiltonianState,
        grad_V: Callable[[np.ndarray], np.ndarray],
    ) -> HamiltonianState:
        """Pas réversible — défait exactement le pas forward."""
        # Inverser p, avancer, réinverser p
        reversed_state = HamiltonianState(
            q=state.q, p=-state.p, t=state.t, H0=state.H0
        )
        forward = self.step(reversed_state, grad_V)
        return HamiltonianState(
            q=forward.q, p=-forward.p,
            t=state.t - self.dt, H0=state.H0
        )

    def evolve(
        self,
        state: HamiltonianState,
        grad_V: Callable,
        n_steps: int,
        record: bool = False,
    ) -> HamiltonianState:
        """Évolution hamiltonienne sur n_steps pas."""
        current = state
        for i in range(n_steps):
            current = self.step(current, grad_V)
            if record and i % 10 == 0:
                current.history.append(current.snapshot())
        return current


class HamiltonianKernel:
    """
    Kernel de calcul hamiltonien.

    Toute opération de calcul est encodée comme une évolution
    hamiltonienne d'un état (q, p).

    Cela garantit :
      1. Réversibilité totale (défaire n'importe quel calcul)
      2. Conservation d'énergie (pas de dissipation)
      3. Déterminisme (même état initial → même trajectoire)
      4. Continuité (valeurs continues, pas binaires)
    """

    def __init__(self, dim: int = 512, dt: float = 0.01):
        self.dim = dim
        self.dt = dt
        self.integrator = SymplecticIntegrator(dt)
        self._operations: dict[str, Callable] = {}
        self._register_core_ops()

    def _register_core_ops(self) -> None:
        """Enregistre les opérations fondamentales comme potentiels hamiltoniens."""

        # Potentiel harmonique : V(q) = ||q - target||² / 2
        # → le système "tombe" vers le target naturellement
        def harmonic_potential(target: np.ndarray):
            def V(q): return 0.5 * np.sum((q - target) ** 2)
            def grad_V(q): return q - target
            return V, grad_V

        # Potentiel de Morse : V(q) = D(1 - e^(-a(q-q0)))²
        # → attraction à longue portée, répulsion à courte portée
        def morse_potential(q0: np.ndarray, D: float = 1.0, a: float = 1.0):
            def grad_V(q):
                r = np.linalg.norm(q - q0) + 1e-10
                e = np.exp(-a * (r - 1.0))
                return 2 * D * a * e * (1 - e) * (q - q0) / r
            return grad_V

        self._operations["harmonic"] = harmonic_potential
        self._operations["morse"] = morse_potential

    def initialize(
        self,
        data: np.ndarray,
        momentum_scale: float = 0.1,
    ) -> HamiltonianState:
        """
        Initialise un état hamiltonien depuis des données.
        Les données deviennent les positions q.
        L'impulsion p est initialisée aléatoirement (énergie cinétique initiale).
        """
        q = data.astype(np.float64).flatten()[:self.dim]
        if len(q) < self.dim:
            q = np.pad(q, (0, self.dim - len(q)))
        p = np.random.randn(self.dim) * momentum_scale
        state = HamiltonianState(q=q, p=p)
        state.H0 = state.hamiltonian()
        return state

    def compute(
        self,
        state: HamiltonianState,
        target: np.ndarray,
        n_steps: int = 100,
    ) -> HamiltonianState:
        """
        Calcul hamiltonien : évolution vers un état cible.
        La solution est atteinte quand le système se stabilise autour de target.
        """
        target_flat = target.astype(np.float64).flatten()[:self.dim]
        if len(target_flat) < self.dim:
            target_flat = np.pad(target_flat, (0, self.dim - len(target_flat)))

        _, grad_V = self._operations["harmonic"](target_flat)
        return self.integrator.evolve(state, grad_V, n_steps, record=True)

    def reverse(
        self,
        state: HamiltonianState,
        n_steps: int,
        grad_V: Callable | None = None,
    ) -> HamiltonianState:
        """
        RÉVERSIBILITÉ : refaire exactement n_steps en arrière.
        Propriété fondamentale — aucune information perdue.
        """
        if grad_V is None:
            grad_V = lambda q: q  # potentiel par défaut
        current = state
        for _ in range(n_steps):
            current = self.integrator.step_reverse(current, grad_V)
        return current

    def energy_conserved(self, state: HamiltonianState, tol: float = 1e-4) -> bool:
        """Vérifie la conservation d'énergie."""
        return state.energy_drift() < tol

    def read(self, state: HamiltonianState) -> np.ndarray:
        """
        Lecture non-destructive de l'état.
        Contrairement à un bit flip, lire l'état ne le détruit pas.
        """
        return state.q.copy()
