"""
Physical Intelligence — L'Intelligence Comme Phénomène Physique
================================================================
L'intelligence émerge de la dynamique du substrat.
Elle n'est pas programmée — elle est configurée.

Principes :
  1. Un attractor = une "connaissance" stabilisée dans le substrat
  2. La mémoire = bassin d'attraction du système hamiltonien
  3. La pensée = trajectoire vers l'attractor le plus proche
  4. L'apprentissage = déformer le paysage d'énergie (ajouter des attractors)
  5. L'oubli = fusion d'attractors (jamais d'effacement)

Analogie physique :
  Un paysage de collines et de vallées.
  Chaque vallée = une mémoire / connaissance.
  Poser une bille = poser une question.
  La bille roule vers la vallée la plus proche = la réponse.
  Creuser une nouvelle vallée = apprendre.

C'est exactement le modèle de Hopfield Network (1982)
  — mais en continu, hamiltonien, et sur substrat unifié.

Références :
  - Hopfield 1982, PNAS : "Neural networks and physical systems"
  - Modern Hopfield Networks : Ramsauer et al. 2020
    https://arxiv.org/abs/2008.02217
  - Hopfield capacity : 0.14N memories for N neurons
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field
from typing import Any
import time
from loguru import logger


@dataclass
class Attractor:
    """Un attractor = une mémoire/connaissance stabilisée."""
    key: str
    pattern: np.ndarray          # le pattern mémorisé
    energy: float = 0.0          # profondeur du bassin d'attraction
    access_count: int = 0
    created_at: float = field(default_factory=time.time)
    label: str = ""


class HopfieldSubstrate:
    """
    Réseau de Hopfield moderne sur substrat continu.

    Version moderne (Ramsauer 2020) : capacité exponentielle
    au lieu de 0.14N (version classique).

    La matrice de poids W = Σ ξ_i · ξ_i^T
    (somme des produits externes des patterns mémorisés)

    Récupération : x → W·x → sign(W·x) → pattern le plus proche

    Version continue : x → softmax(β · W · x) · X^T
    (attention = mémoire associative)

    Propriété adiabatique :
      Chaque pas de récupération diminue l'énergie.
      Le système converge toujours vers un minimum local.
      Aucune information n'est perdue — juste re-organisée.
    """

    def __init__(self, dim: int = 256, beta: float = 8.0):
        self.dim = dim
        self.beta = beta           # inverse température (sharper = plus précis)
        self._attractors: list[Attractor] = []
        self._W: np.ndarray | None = None  # matrice de poids (lazy)
        self._dirty = True         # recompiler W si nécessaire

    def store(self, pattern: np.ndarray, label: str = "", key: str = "") -> Attractor:
        """
        Mémorise un pattern en ajoutant un attractor.
        L'énergie du paysage est déformée — jamais effacée.
        """
        p = self._normalize(pattern)
        a = Attractor(
            key=key or f"att_{len(self._attractors)}",
            pattern=p,
            energy=float(np.sum(p ** 2)),
            label=label,
        )
        self._attractors.append(a)
        self._dirty = True
        logger.debug(f"Hopfield: stored '{label}' ({len(self._attractors)} total)")
        return a

    def _normalize(self, x: np.ndarray) -> np.ndarray:
        n = np.linalg.norm(x) + 1e-10
        return x.flatten()[:self.dim] / n

    def _build_weight_matrix(self) -> None:
        """Compile la matrice de poids depuis les attractors."""
        if not self._attractors:
            self._W = np.eye(self.dim) * 0.001
            return
        X = np.stack([a.pattern for a in self._attractors])  # (M, d)
        # Version moderne : W = X^T · X / M
        self._W = X.T @ X / len(self._attractors)
        self._dirty = False

    def retrieve(
        self,
        query: np.ndarray,
        n_steps: int = 10,
        track_energy: bool = False,
    ) -> tuple[np.ndarray, Attractor | None]:
        """
        Récupère le pattern le plus proche de la requête.
        Converge vers le minimum d'énergie le plus proche.

        Dynamique de mise à jour (moderne/continue) :
          x_new = X^T · softmax(β · X · x)
        """
        if self._dirty:
            self._build_weight_matrix()

        if not self._attractors:
            return query, None

        X = np.stack([a.pattern for a in self._attractors])  # (M, d)
        x = self._normalize(query)
        energies = []

        for _ in range(n_steps):
            # Similarités avec tous les patterns
            sims = X @ x                          # (M,)
            # Softmax avec température β
            sims_scaled = self.beta * sims
            sims_scaled -= sims_scaled.max()      # stabilité numérique
            weights = np.exp(sims_scaled)
            weights /= weights.sum() + 1e-10      # (M,)
            # Mise à jour : combinaison pondérée des patterns
            x_new = X.T @ weights                 # (d,)
            x_new = self._normalize(x_new)

            if track_energy:
                E = -float(x_new @ self._W @ x_new) / 2
                energies.append(E)

            x = x_new

        # Trouver l'attractor le plus proche
        final_sims = X @ x
        best_idx = int(np.argmax(final_sims))
        best_attractor = self._attractors[best_idx]
        best_attractor.access_count += 1

        return x, best_attractor

    def energy(self, x: np.ndarray) -> float:
        """Énergie de Hopfield : E = -½ x^T W x."""
        if self._dirty:
            self._build_weight_matrix()
        x_n = self._normalize(x)
        return float(-0.5 * x_n @ self._W @ x_n)

    def capacity(self) -> int:
        """Capacité théorique (version moderne : exponentielle en dim)."""
        return int(np.exp(self.dim / 20))

    def __len__(self) -> int:
        return len(self._attractors)


class EmergentIntelligence:
    """
    Couche d'intelligence émergente.

    Orchestre tous les composants V2 :
      - Hopfield pour la mémoire associative
      - Hamiltonien pour l'évolution physique
      - Forward-Forward pour l'apprentissage local
      - Reservoir pour la mémoire temporelle
      - Substrat pour la persistance

    L'intelligence n'est pas dans un seul composant.
    Elle émerge de leurs interactions.
    """

    def __init__(
        self,
        dim: int = 256,
        substrate_path: str = ".ei_substrate",
    ):
        self.dim = dim
        self.hopfield = HopfieldSubstrate(dim=dim, beta=8.0)

        from v2.substrate.unified import UnifiedSubstrate
        from v2.kernel.hamiltonian import HamiltonianKernel
        from v2.compute.reservoir import EchoStateNetwork
        from v2.compute.forward_forward import ForwardForwardNetwork

        self.substrate = UnifiedSubstrate(persist_path=substrate_path, cell_dim=dim)
        self.h_kernel = HamiltonianKernel(dim=dim, dt=0.005)
        self.reservoir = EchoStateNetwork(
            n_reservoir=800, n_input=dim, n_output=dim, spectral_radius=0.9
        )
        self.ff_net = ForwardForwardNetwork(
            layer_dims=[dim, dim, dim // 2], threshold=2.0
        )
        self._char_embed = np.random.randn(128, dim) * 0.1
        self._step = 0

    def encode(self, text: str) -> np.ndarray:
        """Encodage continu du texte."""
        if not text:
            return np.zeros(self.dim)
        idxs = [min(ord(c), 127) for c in text[:self.dim]]
        embeds = self._char_embed[idxs]
        # Pooling pondéré par position
        pos_weights = np.exp(-np.arange(len(embeds)) / max(len(embeds), 1))
        pos_weights /= pos_weights.sum()
        return embeds.T @ pos_weights

    def learn(self, text: str, label: str = "") -> None:
        """
        Apprendre un nouveau fait / pattern.
        Stocke dans Hopfield + Substrate + Forward-Forward.
        """
        x = self.encode(text)
        # Hopfield : mémoire associative
        self.hopfield.store(x, label=label or text[:30])
        # Substrat : persistance
        self.substrate.write(f"know_{self._step}", x, metadata={"text": text[:50]})
        # Forward-Forward : apprentissage discriminatif
        x_neg = x + np.random.randn(self.dim) * 0.3
        self.ff_net.train_step(x, x_neg)
        self._step += 1

    def recall(self, query: str) -> tuple[str, float]:
        """
        Rappel associatif : retrouve le pattern le plus proche.
        Retourne (label, confiance).
        """
        x = self.encode(query)
        retrieved, attractor = self.hopfield.retrieve(x, n_steps=10)
        if attractor is None:
            return "", 0.0
        confidence = float(np.dot(retrieved, attractor.pattern))
        return attractor.label, max(0.0, confidence)

    def reason(self, prompt: str, context: str = "") -> dict:
        """
        Raisonnement par évolution hamiltonienne dans le paysage d'attractors.

        1. Encoder la question
        2. Rappel associatif (Hopfield)
        3. Évolution hamiltonienne vers l'attractor
        4. Lecture de l'état final
        """
        x_query = self.encode(prompt)
        x_context = self.encode(context) if context else np.zeros(self.dim)

        # Entrée combinée
        x_input = 0.7 * x_query + 0.3 * x_context

        # Rappel depuis Hopfield
        retrieved, best_attractor = self.hopfield.retrieve(x_input)

        # Évolution hamiltonienne
        h_state = self.h_kernel.initialize(x_input)
        h_state = self.h_kernel.compute(h_state, retrieved, n_steps=30)
        result_vec = self.h_kernel.read(h_state)

        # Réservoir (mémoire temporelle)
        reservoir_state = self.reservoir.step(x_input)[:self.dim]
        final_vec = 0.6 * result_vec + 0.4 * reservoir_state

        # Énergie conservée ?
        energy_conserved = self.h_kernel.energy_conserved(h_state)

        # Confiance basée sur la similarité avec l'attractor
        confidence = float(np.dot(
            final_vec / (np.linalg.norm(final_vec) + 1e-10),
            retrieved / (np.linalg.norm(retrieved) + 1e-10)
        ))

        return {
            "query": prompt,
            "retrieved_label": best_attractor.label if best_attractor else "",
            "result_vector": final_vec,
            "confidence": max(0.0, confidence),
            "energy_conserved": energy_conserved,
            "h_energy": h_state.hamiltonian(),
            "n_attractors": len(self.hopfield),
            "reversible": True,
        }

    def stats(self) -> dict:
        return {
            "n_attractors": len(self.hopfield),
            "hopfield_capacity": self.hopfield.capacity(),
            "substrate": self.substrate.stats(),
            "learning_steps": self._step,
            "paradigm": "substrate_intelligence_v2",
        }
