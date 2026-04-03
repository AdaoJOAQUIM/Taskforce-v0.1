"""
Champ Morphogénétique — La Mémoire qui Pousse
==============================================
D'Arcy Thompson (1917) : "On Growth and Form"
Alan Turing (1952) : "The Chemical Basis of Morphogenesis"

Idée clé : Dans un organisme, la mémoire n'est pas STOCKÉE dans des synapses.
Elle est ENCODÉE dans la géométrie, les gradients, les patterns de concentration.
Un embryon "sait" devenir un humain parce que le champ morphogénétique
porte cette information dans sa dynamique.

Notre innovation : utiliser des CHAMPS MULTIPLES en interaction.
  • Chaque concept = une perturbation d'un champ spécifique
  • Les champs interagissent → émergence de relations entre concepts
  • L'apprentissage = modifier les paramètres de réaction des champs
  • La mémoire = les attracteurs stables du système multi-champs
  • La pensée = trajectoire du système dans l'espace d'états des champs

C'est fondamentalement différent de tout ce qui existe :
  Pas de poids, pas de matrices, pas de vecteurs d'embedding.
  La connaissance est dans la DYNAMIQUE, pas dans les paramètres.
"""

from __future__ import annotations

import numpy as np
import pickle
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from v3.kernel.reaction_diffusion import ReactionDiffusionField, RDState, PATTERN_PRESETS


# ─────────────────────────────────────────────────────────────────────────────
# Attractor — concept mémorisé comme pattern stable
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class MorphicAttractor:
    """
    Un concept mémorisé = un attracteur stable du champ RD.

    Le concept n'est PAS un vecteur.
    C'est un snapshot du champ (u, v) à l'équilibre.
    Deux occurrences du même concept → même attracteur.
    Deux concepts similaires → attracteurs voisins dans l'espace de phase.
    """
    label: str
    snapshot: np.ndarray          # shape (2, H, W) : [u_field, v_field]
    fingerprint: str              # hash du pattern
    F: float                      # paramètre feed rate utilisé
    k: float                      # paramètre kill rate utilisé
    energy: float                 # énergie du système à l'équilibre
    created_at: float = field(default_factory=time.time)
    access_count: int = 0
    concept_vector: Optional[np.ndarray] = None  # projection basse-dimension

    def similarity(self, other_snapshot: np.ndarray) -> float:
        """Similarité structurelle avec un autre snapshot."""
        a = self.snapshot.flatten().astype(np.float64)
        b = other_snapshot.flatten().astype(np.float64)
        norm = np.linalg.norm(a) * np.linalg.norm(b)
        return float(np.dot(a, b) / (norm + 1e-12))

    def distance(self, other_snapshot: np.ndarray) -> float:
        """Distance L2 normalisée."""
        a = self.snapshot.flatten()
        b = other_snapshot.flatten()
        return float(np.linalg.norm(a - b) / (np.linalg.norm(a) + 1e-10))


# ─────────────────────────────────────────────────────────────────────────────
# Champ Morphogénétique Multi-Canaux
# ─────────────────────────────────────────────────────────────────────────────

class MorphogeneticField:
    """
    Champ morphogénétique multi-canaux.

    Architecture :
    ─────────────
    • N champs RD indépendants (canaux)
    • Chaque canal a ses paramètres (F, k) propres → type de pattern différent
    • Les champs sont couplés : u[i] influence F[j] du canal j
    • Un concept = combinaison de perturbations sur plusieurs canaux
    • Apprentissage = créer un nouvel attracteur dans l'espace multi-canaux

    Couplage inter-canaux :
    ───────────────────────
    F_j_effective = F_j + coupling_strength × mean(u_i for i≠j)

    Ce couplage est la clé : les concepts ne sont pas isolés.
    Penser "chien" perturbe le canal "animal" ET le canal "domestique".
    La relation entre ces perturbations IS the semantics.
    """

    def __init__(
        self,
        n_channels: int = 4,
        field_size: int = 32,
        coupling: float = 0.01,
        persist_path: str = ".morpho_field",
    ):
        self.n_channels = n_channels
        self.field_size = field_size
        self.coupling = coupling
        self.persist_path = Path(persist_path)
        self.persist_path.mkdir(parents=True, exist_ok=True)

        # Initialiser les canaux avec des presets différents
        preset_names = list(PATTERN_PRESETS.keys())
        self.channels: list[ReactionDiffusionField] = []
        for i in range(n_channels):
            preset = preset_names[i % len(preset_names)]
            params = PATTERN_PRESETS[preset]
            ch = ReactionDiffusionField(
                height=field_size,
                width=field_size,
                F=params["F"],
                k=params["k"],
                noise=0.01,
            )
            self.channels.append(ch)

        # Base de données des attracteurs
        self.attractors: list[MorphicAttractor] = []
        self._load_attractors()

        # Statistiques
        self._n_learns = 0
        self._n_queries = 0

    # ── Apprentissage : créer un nouvel attracteur ────────────────────────────

    def learn(
        self,
        concept_vec: np.ndarray,
        label: str,
        convergence_steps: int = 1500,
    ) -> MorphicAttractor:
        """
        Mémorise un concept dans le champ morphogénétique.

        Processus :
        1. Perturber les champs avec le vecteur concept
        2. Activer le couplage inter-canaux
        3. Laisser évoluer jusqu'à l'attracteur stable
        4. Snapshot de l'attracteur = le concept mémorisé
        """
        # Distribuer la perturbation sur les canaux
        chunk = len(concept_vec) // self.n_channels
        for i, ch in enumerate(self.channels):
            start = i * chunk
            end = start + chunk if i < self.n_channels - 1 else len(concept_vec)
            ch_vec = concept_vec[start:end]
            if len(ch_vec) > 0:
                ch.perturb(ch_vec)

        # Évoluer avec couplage
        state, n_steps = self._evolve_coupled(convergence_steps)

        # Capturer l'attracteur
        snapshot = self._multi_snapshot()
        energy = sum(ch.state.energy() for ch in self.channels)
        fingerprint = self.channels[0].state.fingerprint()

        # Vecteur concept (projection)
        concept_vector = snapshot.flatten()[:256]

        attractor = MorphicAttractor(
            label=label,
            snapshot=snapshot,
            fingerprint=fingerprint,
            F=self.channels[0].F,
            k=self.channels[0].k,
            energy=energy,
            concept_vector=concept_vector,
        )
        self.attractors.append(attractor)
        self._save_attractors()
        self._n_learns += 1
        return attractor

    # ── Inférence : retrouver le concept le plus proche ──────────────────────

    def query(
        self,
        query_vec: np.ndarray,
        n_steps: int = 500,
    ) -> tuple[Optional[MorphicAttractor], float]:
        """
        Retrouve le concept le plus proche d'un vecteur requête.

        Processus :
        1. Perturber le champ avec la requête
        2. Laisser évoluer partiellement (relaxation)
        3. Comparer le snapshot intermédiaire avec tous les attracteurs
        4. Retourner l'attracteur le plus similaire

        C'est la "bille dans le paysage d'attracteurs".
        """
        if not self.attractors:
            return None, 0.0

        # Sauvegarder l'état courant
        saved_states = [(ch.state.u.copy(), ch.state.v.copy()) for ch in self.channels]

        # Perturber
        chunk = len(query_vec) // self.n_channels
        for i, ch in enumerate(self.channels):
            start = i * chunk
            end = start + chunk if i < self.n_channels - 1 else len(query_vec)
            ch_vec = query_vec[start:end]
            if len(ch_vec) > 0:
                ch.perturb(ch_vec)

        # Relaxation partielle
        self._evolve_coupled(n_steps)
        query_snapshot = self._multi_snapshot()

        # Trouver l'attracteur le plus similaire
        best_attractor = None
        best_sim = -1.0

        for att in self.attractors:
            sim = att.similarity(query_snapshot)
            if sim > best_sim:
                best_sim = sim
                best_attractor = att

        # Restaurer l'état
        for i, ch in enumerate(self.channels):
            ch.state.u = saved_states[i][0]
            ch.state.v = saved_states[i][1]

        if best_attractor:
            best_attractor.access_count += 1
            # Normaliser la similarité en [0, 1]
            confidence = (best_sim + 1) / 2
            self._n_queries += 1
            return best_attractor, confidence

        return None, 0.0

    # ── Couplage inter-canaux ─────────────────────────────────────────────────

    def _evolve_coupled(self, n_steps: int) -> tuple[list[RDState], int]:
        """
        Évolution couplée des N champs.
        F_j_eff = F_j + coupling × mean(u_i for i≠j)
        """
        step_size = 50
        total = 0

        for _ in range(0, n_steps, step_size):
            # Calculer les moyennes inter-canaux
            mean_u = np.mean([ch.state.u for ch in self.channels], axis=0)

            for i, ch in enumerate(self.channels):
                # F effectif avec couplage
                other_mean = (
                    np.mean([self.channels[j].state.u for j in range(self.n_channels) if j != i], axis=0)
                    if self.n_channels > 1 else np.zeros_like(ch.state.u)
                )
                ch.F = ch.F + self.coupling * float(np.mean(other_mean))
                ch.step(step_size)
                # Ramener F à sa valeur nominale (couplage transitoire)
                ch.F = PATTERN_PRESETS[list(PATTERN_PRESETS.keys())[i % len(PATTERN_PRESETS)]]["F"]

            total += step_size

        return [ch.state for ch in self.channels], total

    def _multi_snapshot(self) -> np.ndarray:
        """Snapshot de tous les canaux. Shape: (2*n_channels, H, W)."""
        return np.concatenate([
            np.stack([ch.state.u, ch.state.v])
            for ch in self.channels
        ], axis=0)

    # ── Persistance ───────────────────────────────────────────────────────────

    def _save_attractors(self) -> None:
        path = self.persist_path / "attractors.pkl"
        with open(path, "wb") as f:
            pickle.dump(self.attractors, f)

    def _load_attractors(self) -> None:
        path = self.persist_path / "attractors.pkl"
        if path.exists():
            with open(path, "rb") as f:
                self.attractors = pickle.load(f)

    # ── Statistiques ──────────────────────────────────────────────────────────

    def stats(self) -> dict:
        return {
            "n_channels": self.n_channels,
            "field_size": f"{self.field_size}×{self.field_size}",
            "n_attractors": len(self.attractors),
            "n_learns": self._n_learns,
            "n_queries": self._n_queries,
            "channel_stats": [ch.stats() for ch in self.channels],
            "coupling": self.coupling,
            "paradigm": "morphogenetic_field_memory",
        }
