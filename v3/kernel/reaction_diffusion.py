"""
Reaction-Diffusion Intelligence Substrate
==========================================
Alan Turing (1952) : "The Chemical Basis of Morphogenesis"

Découverte : 2 produits chimiques avec des règles locales simples
génèrent TOUTE la complexité biologique.

Personne n'a jamais utilisé ça comme substrat de mémoire et de calcul IA.

Équations de Gray-Scott :
  du/dt = Du·∇²u  -  u·v²  +  F·(1-u)
  dv/dt = Dv·∇²v  +  u·v²  -  (F+k)·v

  u = activateur   (idée, concept)
  v = inhibiteur   (contexte, contrainte)
  F = feed rate    (influx de nouvelles informations)
  k = kill rate    (oubli sélectif)

Patterns stables = attracteurs = MÉMOIRE
Chaque concept mémorisé = un pattern de Turing unique
Penser = perturber le champ et observer la convergence
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field
from typing import Optional
import hashlib


# ─────────────────────────────────────────────────────────────────────────────
# Paramètres de pattern (chaque combinaison donne un pattern unique)
# ─────────────────────────────────────────────────────────────────────────────

# Paramètres classiques de Gray-Scott → types de patterns connus
PATTERN_PRESETS = {
    "spots":       dict(F=0.035, k=0.065),   # spots isolés
    "stripes":     dict(F=0.060, k=0.062),   # rayures
    "spirals":     dict(F=0.018, k=0.051),   # spirales
    "labyrinth":   dict(F=0.040, k=0.060),   # labyrinthe
    "worms":       dict(F=0.078, k=0.061),   # vers
    "holes":       dict(F=0.039, k=0.058),   # trous
    "chaos":       dict(F=0.026, k=0.051),   # chaos
    "coral":       dict(F=0.0545, k=0.062),  # corail
}


@dataclass
class RDState:
    """
    État du champ de réaction-diffusion.
    u = activateur, v = inhibiteur.
    Shape : (height, width)
    """
    u: np.ndarray  # activateur
    v: np.ndarray  # inhibiteur
    t: float = 0.0
    n_steps: int = 0

    @property
    def shape(self):
        return self.u.shape

    def energy(self) -> float:
        """Énergie totale du système (u·v² intégré)."""
        return float(np.sum(self.u * self.v ** 2))

    def fingerprint(self) -> str:
        """Hash du pattern courant — identifiant de concept."""
        arr = (self.u * 1000).astype(np.int16)
        return hashlib.md5(arr.tobytes()).hexdigest()[:12]

    def clone(self) -> "RDState":
        return RDState(
            u=self.u.copy(),
            v=self.v.copy(),
            t=self.t,
            n_steps=self.n_steps,
        )

    def to_vector(self, size: int = 256) -> np.ndarray:
        """Projette le pattern en vecteur de dimension fixe."""
        flat = self.u.flatten()
        if len(flat) >= size:
            indices = np.linspace(0, len(flat) - 1, size, dtype=int)
            return flat[indices]
        return np.pad(flat, (0, size - len(flat)))

    def from_perturbation(self, vec: np.ndarray) -> "RDState":
        """
        Initialise un état depuis un vecteur externe.
        Le vecteur devient une perturbation initiale du champ.
        """
        h, w = self.shape
        v_norm = (vec - vec.min()) / (vec.ptp() + 1e-10)
        perturb = v_norm[:h * w].reshape(h, w) if len(v_norm) >= h * w else \
                  np.pad(v_norm, (0, h * w - len(v_norm))).reshape(h, w)
        new_state = self.clone()
        new_state.u = 1.0 - 0.5 * perturb
        new_state.v = 0.5 * perturb
        return new_state


class ReactionDiffusionField:
    """
    Champ de réaction-diffusion — le substrat physique de la mémoire.

    Propriétés :
    ─────────────
    • Mémoire = patterns stables (attracteurs de Turing)
    • Apprentissage = modifier F, k pour créer un nouvel attracteur
    • Inférence = laisser le système converger depuis une perturbation
    • Aucun poids matriciel — la mémoire EST la physique du champ
    • Computation locale : chaque cellule ne voit que ses voisins
    • Parallélisable naturellement (SIMD / NumPy vectorisé)

    Params Gray-Scott standard :
      Du = 0.16 (diffusion activateur — lente)
      Dv = 0.08 (diffusion inhibiteur — rapide)
    """

    def __init__(
        self,
        height: int = 64,
        width: int = 64,
        Du: float = 0.16,
        Dv: float = 0.08,
        F: float = 0.035,
        k: float = 0.065,
        dt: float = 1.0,
        noise: float = 0.02,
    ):
        self.height = height
        self.width = width
        self.Du = Du
        self.Dv = Dv
        self.F = F
        self.k = k
        self.dt = dt
        self.noise = noise

        # Initialisation : état homogène + petite perturbation centrale
        self.state = self._init_state()

    def _init_state(self) -> RDState:
        u = np.ones((self.height, self.width), dtype=np.float64)
        v = np.zeros((self.height, self.width), dtype=np.float64)

        # Graine : carré central perturbé
        h2, w2 = self.height // 2, self.width // 2
        sq = 8
        u[h2-sq:h2+sq, w2-sq:w2+sq] = 0.5
        v[h2-sq:h2+sq, w2-sq:w2+sq] = 0.25
        u += np.random.randn(self.height, self.width) * self.noise
        v += np.random.randn(self.height, self.width) * self.noise * 0.5
        u = np.clip(u, 0, 1)
        v = np.clip(v, 0, 1)
        return RDState(u=u, v=v)

    def _laplacian(self, Z: np.ndarray) -> np.ndarray:
        """Laplacien discret 2D avec conditions aux limites périodiques."""
        return (
            np.roll(Z, 1, axis=0) + np.roll(Z, -1, axis=0) +
            np.roll(Z, 1, axis=1) + np.roll(Z, -1, axis=1) -
            4 * Z
        )

    def step(self, n: int = 1) -> RDState:
        """
        Avance le système de n pas de temps.
        Euler explicite — suffisant pour Turing patterns.
        """
        u, v = self.state.u, self.state.v

        for _ in range(n):
            uvv = u * v * v
            Lu = self._laplacian(u)
            Lv = self._laplacian(v)

            du = self.Du * Lu - uvv + self.F * (1.0 - u)
            dv = self.Dv * Lv + uvv - (self.F + self.k) * v

            u = np.clip(u + self.dt * du, 0.0, 1.0)
            v = np.clip(v + self.dt * dv, 0.0, 1.0)

        self.state = RDState(
            u=u, v=v,
            t=self.state.t + self.dt * n,
            n_steps=self.state.n_steps + n,
        )
        return self.state

    def evolve_to_attractor(
        self,
        max_steps: int = 2000,
        convergence_tol: float = 1e-5,
        check_every: int = 100,
    ) -> tuple[RDState, int]:
        """
        Laisse le système évoluer jusqu'à convergence vers un attracteur.
        L'attracteur stable = pattern mémorisé.

        Retourne : (état final, nombre de pas)
        """
        prev_energy = self.state.energy()

        for i in range(0, max_steps, check_every):
            self.step(check_every)
            curr_energy = self.state.energy()
            delta = abs(curr_energy - prev_energy) / (abs(prev_energy) + 1e-12)
            if delta < convergence_tol:
                break
            prev_energy = curr_energy

        return self.state, self.state.n_steps

    def perturb(self, vec: np.ndarray, region: Optional[tuple] = None) -> None:
        """
        Perturbe le champ avec un vecteur externe.
        C'est la 'question posée' au substrat.
        """
        h, w = self.height, self.width

        if region is None:
            # Perturbation globale encodée dans la fréquence spatiale
            v_norm = (vec - vec.min()) / (vec.max() - vec.min() + 1e-10) * 0.3
            size = min(len(v_norm), h * w)
            p = np.zeros(h * w)
            p[:size] = v_norm[:size]
            p = p.reshape(h, w)
            self.state.u += p * 0.1
            self.state.v += p * 0.05
        else:
            y0, x0, y1, x1 = region
            size = (y1 - y0) * (x1 - x0)
            v_norm = (vec - vec.min()) / (vec.ptp() + 1e-10)
            p = v_norm[:size].reshape(y1 - y0, x1 - x0)
            self.state.u[y0:y1, x0:x1] = 1.0 - p * 0.5
            self.state.v[y0:y1, x0:x1] = p * 0.25

        self.state.u = np.clip(self.state.u, 0, 1)
        self.state.v = np.clip(self.state.v, 0, 1)

    def reset(self, preset: str = "spots") -> None:
        """Réinitialise avec des paramètres de preset."""
        params = PATTERN_PRESETS.get(preset, PATTERN_PRESETS["spots"])
        self.F = params["F"]
        self.k = params["k"]
        self.state = self._init_state()

    def snapshot(self) -> np.ndarray:
        """Copie vectorisée de l'état courant."""
        return np.stack([self.state.u.copy(), self.state.v.copy()])

    def similarity(self, other_snapshot: np.ndarray) -> float:
        """Similarité cosinus entre deux snapshots."""
        a = self.snapshot().flatten()
        b = other_snapshot.flatten()
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-10))

    def is_stable(self, steps: int = 50, tol: float = 1e-4) -> bool:
        """Teste si le pattern courant est un attracteur stable."""
        s0 = self.snapshot()
        self.step(steps)
        s1 = self.snapshot()
        return bool(np.max(np.abs(s1 - s0)) < tol)

    def stats(self) -> dict:
        return {
            "shape": (self.height, self.width),
            "t": self.state.t,
            "n_steps": self.state.n_steps,
            "energy": round(self.state.energy(), 4),
            "F": self.F,
            "k": self.k,
            "fingerprint": self.state.fingerprint(),
        }
