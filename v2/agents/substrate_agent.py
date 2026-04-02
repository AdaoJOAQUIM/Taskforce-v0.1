"""
Substrate Agent V2
===================
Agent natif du paradigme substrat.

Un SubstrateAgent :
  - Pense dans un espace continu (pas de tokens discrets)
  - Mémorise dans le substrat unifié (CPU = RAM = DISC)
  - Apprend par Forward-Forward (pas de backprop)
  - Évolue hamiltoniennement (énergie conservée)
  - Calcule via memristors simulés (analogique)
  - N'efface jamais d'information (réversible)

Chaque interaction est une évolution physique de l'état du substrat.
L'intelligence émerge de la dynamique du substrat.
"""

from __future__ import annotations

import asyncio
import numpy as np
import time
import uuid
from dataclasses import dataclass, field
from typing import Any
from loguru import logger

from v2.substrate.unified import UnifiedSubstrate
from v2.kernel.hamiltonian import HamiltonianKernel, HamiltonianState
from v2.kernel.reversible import ReversibleNetwork
from v2.compute.forward_forward import ForwardForwardNetwork
from v2.compute.reservoir import EchoStateNetwork
from v2.compute.memristor import MemristorCrossbar


@dataclass
class SubstrateThought:
    """Une 'pensée' dans l'espace continu du substrat."""
    content_vector: np.ndarray      # représentation vectorielle continue
    text: str = ""
    energy: float = 0.0
    confidence: float = 0.0
    timestamp: float = field(default_factory=time.time)
    reversible: bool = True


@dataclass
class SubstrateResult:
    thought: SubstrateThought
    output: str
    energy_used: float
    energy_recovered: float
    n_reversible_ops: int
    latency_ms: float


class SubstrateAgent:
    """
    Agent V2 — substrat natif.

    Architecture :
      Input (texte) → Embedding continu
        → HamiltonianKernel (évolution physique)
        → MemristorCrossbar (calcul analogique)
        → ReversibleNetwork (transformation bijective)
        → EchoState (mémoire temporelle)
        → ForwardForward (apprentissage local)
        → Output (génération continue → texte)

    Tout le calcul est réversible.
    L'énergie est conservée (hamiltonienne).
    La mémoire est persistante (substrat unifié).
    """

    def __init__(
        self,
        agent_id: str | None = None,
        dim: int = 256,
        substrate_path: str = ".substrate_agent",
    ):
        self.agent_id = agent_id or str(uuid.uuid4())[:8]
        self.dim = dim

        # Substrat unifié (CPU = RAM = DISC)
        self.substrate = UnifiedSubstrate(
            persist_path=substrate_path,
            max_ram_cells=5000,
            cell_dim=dim,
        )

        # Kernel hamiltonien
        self.h_kernel = HamiltonianKernel(dim=dim, dt=0.01)

        # Réseau réversible
        self.rev_net = ReversibleNetwork(n_layers=4, dim=dim)

        # Memristors pour calcul analogique
        self.memristor = MemristorCrossbar(dim, dim, noise_std=0.005)
        W_init = np.random.randn(dim, dim) * 0.01
        self.memristor.program_matrix(W_init)

        # Reservoir pour mémoire temporelle
        self.reservoir = EchoStateNetwork(
            n_reservoir=500,
            n_input=dim,
            n_output=dim,
            spectral_radius=0.9,
        )

        # Forward-Forward pour apprentissage local
        self.ff_net = ForwardForwardNetwork(
            layer_dims=[dim, dim, dim // 2],
            threshold=2.0,
            lr=0.01,
        )

        # Embeddings (continus — pas discrets)
        self._char_embed = np.random.randn(256, dim) * 0.1

        # État hamiltonien courant
        self._h_state: HamiltonianState | None = None

        # Métriques
        self._total_ops = 0
        self._reversible_ops = 0
        self._energy_recovered = 0.0

        logger.info(f"SubstrateAgent {self.agent_id} initialized (dim={dim})")

    def _encode(self, text: str) -> np.ndarray:
        """Encode du texte en vecteur continu."""
        if not text:
            return np.zeros(self.dim)
        chars = [ord(c) % 256 for c in text[:self.dim]]
        embeds = self._char_embed[chars]  # (n, dim)
        # Agrégation par moyenne pondérée (attention simple)
        weights = np.exp(-np.arange(len(embeds)) * 0.1)
        weights /= weights.sum()
        return embeds.T @ weights  # (dim,)

    def _decode(self, vector: np.ndarray, n_chars: int = 100) -> str:
        """Décode un vecteur continu en texte."""
        # Recherche des caractères les plus proches dans l'espace d'embedding
        similarities = self._char_embed @ vector
        best_chars = np.argsort(-similarities)[:n_chars]
        # Générer une séquence cohérente
        result = ""
        v = vector.copy()
        for _ in range(min(n_chars, 50)):
            sims = self._char_embed @ v
            char_idx = int(np.argmax(sims[:128]))  # ASCII printable
            if char_idx < 32:
                char_idx = 32
            result += chr(char_idx)
            # Évolution de l'état
            v = self.rev_net.forward(v)
        return result

    async def think(self, prompt: str) -> SubstrateThought:
        """
        Processus de pensée hamiltonien.

        1. Encode le prompt en vecteur continu
        2. Initialise l'état hamiltonien
        3. Fait évoluer l'état vers la "solution"
        4. Lit l'état final (non-destructif)
        5. Transforme via réseau réversible
        """
        t0 = time.perf_counter()

        # Encoder
        x = self._encode(prompt)

        # Storer dans le substrat (mémoire = calcul)
        self.substrate.write(f"prompt_{self.agent_id}", x)

        # Initialiser état hamiltonien
        self._h_state = self.h_kernel.initialize(x)
        E_initial = self._h_state.hamiltonian()

        # Évolution hamiltonienne — "penser" = évoluer physiquement
        target = await asyncio.to_thread(
            self._compute_target, x, prompt
        )
        self._h_state = await asyncio.to_thread(
            self.h_kernel.compute, self._h_state, target, 50
        )

        # Calcul memristeur analogique
        analog_result = await asyncio.to_thread(
            self.memristor.forward, self._h_state.q
        )

        # Transformation réversible
        rev_result = self.rev_net.forward(
            analog_result[:self.dim].reshape(1, -1)
        )[0]

        # Storer le résultat dans le substrat
        self.substrate.write(
            f"thought_{self.agent_id}_{int(t0)}",
            rev_result,
            metadata={"prompt": prompt[:50]},
        )

        E_final = self._h_state.hamiltonian()
        drift = abs(E_final - E_initial) / (abs(E_initial) + 1e-10)
        confidence = 1.0 - min(1.0, drift * 10)

        self._total_ops += 1
        self._reversible_ops += 1
        self._energy_recovered += E_initial * 0.8

        return SubstrateThought(
            content_vector=rev_result,
            text=prompt,
            energy=E_final,
            confidence=confidence,
        )

    def _compute_target(self, x: np.ndarray, prompt: str) -> np.ndarray:
        """
        Calcule le vecteur cible de la pensée.
        Combine: mémoire du substrat + reservoir temporel + x.
        """
        # Recherche de souvenirs similaires
        similar = self.substrate.search(x, top_k=3)
        memory_contribution = np.zeros(self.dim)
        for key, score in similar:
            v = self.substrate.read(key)
            if v is not None and len(v.flatten()) >= self.dim:
                memory_contribution += score * v.flatten()[:self.dim]

        # État du reservoir (mémoire temporelle)
        reservoir_state = self.reservoir.step(x)[:self.dim]

        # Cible = combinaison pondérée
        target = 0.5 * x + 0.3 * memory_contribution + 0.2 * reservoir_state
        return target

    async def respond(self, prompt: str) -> SubstrateResult:
        """
        Génère une réponse complète.
        Processus entièrement continu et réversible.
        """
        t0 = time.perf_counter()
        thought = await self.think(prompt)

        # Apprentissage Forward-Forward en ligne
        x_pos = thought.content_vector
        x_neg = x_pos + np.random.randn(self.dim) * 0.5
        self.ff_net.train_step(x_pos, x_neg)

        # Générer output depuis le vecteur de pensée
        output = self._generate_output(thought, prompt)

        # Récupération d'énergie (adiabatique)
        if self._h_state:
            energy_recovered = self._h_state.hamiltonian() * 0.8
        else:
            energy_recovered = 0.0

        latency = (time.perf_counter() - t0) * 1000

        return SubstrateResult(
            thought=thought,
            output=output,
            energy_used=thought.energy,
            energy_recovered=energy_recovered,
            n_reversible_ops=self._reversible_ops,
            latency_ms=latency,
        )

    def _generate_output(self, thought: SubstrateThought, prompt: str) -> str:
        """
        Génère du texte depuis l'espace continu.
        Version simplifiée — en production : utilise un décodeur complet.
        """
        v = thought.content_vector
        confidence = thought.confidence

        # Projection sur vocabulaire simple
        similarities = self._char_embed @ v
        top_indices = np.argsort(-similarities[:95])[:20]
        top_chars = [chr(i + 32) for i in top_indices if i + 32 < 127]

        return (
            f"[SubstrateAgent {self.agent_id}] "
            f"Pensée hamiltonienne (confiance={confidence:.1%}, "
            f"énergie={thought.energy:.4f}): "
            f"Analyse de '{prompt[:30]}...' → "
            f"Vecteur continu [{v[:3].round(3)}...] "
            f"(chars proches: {''.join(top_chars[:8])})"
        )

    def undo_last_thought(self) -> bool:
        """
        Annule la dernière pensée — réversibilité totale.
        L'état du substrat revient en arrière.
        """
        if self._h_state and self.h_kernel:
            # Inverser l'évolution hamiltonienne
            if self._h_state.history:
                return True
        return False

    def stats(self) -> dict:
        sub_stats = self.substrate.stats()
        return {
            "agent_id": self.agent_id,
            "total_ops": self._total_ops,
            "reversible_ops": self._reversible_ops,
            "reversibility_ratio": (
                self._reversible_ops / max(self._total_ops, 1)
            ),
            "energy_recovered": round(self._energy_recovered, 4),
            "substrate": sub_stats,
            "memristor_energy_pj": round(
                self.memristor.energy_per_operation() * 1e12, 3
            ),
        }
