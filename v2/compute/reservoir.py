"""
Reservoir Computing — Le Substrat Physique Calcule
====================================================
Concept fondamental :
  Un système physique chaotique FIXE est utilisé comme "réservoir".
  On n'entraîne PAS le réservoir — il est aléatoire et figé.
  On entraîne seulement une couche linéaire de sortie.

  Input → [Réservoir fixe et chaotique] → Readout (linéaire)

Pourquoi ça marche :
  Le réservoir projette l'entrée dans un espace de haute dimension.
  Les non-linéarités chaotiques créent des représentations riches.
  Le readout linéaire sélectionne la bonne combinaison.

Applications prouvées :
  - Time series prediction (meilleur que LSTM sur certains benchmarks)
  - Speech recognition
  - Financial forecasting
  - Chaotic system modelling

Hardware physique réel :
  - Réservoir mécanique (eau dans un bassin — IBM 2018)
  - Réservoir optique (cavité laser chaotique)
  - Réservoir électronique (circuit RC récurrent)
  - Réservoir spintronique (couche magnétique)

Avantage CPU :
  - 0 backprop (pas de gradient)
  - 0 GPU (calcul linéaire uniquement pour le readout)
  - Entraînement = régression ridge (millisecondes)
  - Inference = projection linéaire (microscecondes)

Références :
  - Echo State Networks : Jaeger 2001, GMD Report 148
  - Liquid State Machines : Maass et al. 2002
  - Physical Reservoir Computing : Tanaka et al. 2019
    https://arxiv.org/abs/1905.11382
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass
from typing import Optional
from loguru import logger


class EchoStateNetwork:
    """
    Echo State Network (ESN) — Reservoir Computing classique.

    Architecture :
      - Couche d'entrée Win (fixe, aléatoire)
      - Réservoir W (fixe, aléatoire, sparse, spectral radius < 1)
      - Couche de sortie Wout (SEULE couche entraînée)

    État interne : x(t+1) = tanh(Win·u(t) + W·x(t))
    Sortie : y(t) = Wout · [x(t); u(t)]

    Propriété clé (Echo State Property) :
      L'état du réservoir "oublie" les conditions initiales.
      L'influence de l'entrée passée décroît exponentiellement.
      → Mémoire à court terme naturelle, sans LSTM.
    """

    def __init__(
        self,
        n_reservoir: int = 1000,
        n_input: int = 64,
        n_output: int = 64,
        spectral_radius: float = 0.95,
        sparsity: float = 0.1,
        input_scaling: float = 0.1,
        leak_rate: float = 1.0,         # neurones "leaky" pour mémoire plus longue
        noise_level: float = 1e-4,
    ):
        self.n_reservoir = n_reservoir
        self.n_input = n_input
        self.n_output = n_output
        self.leak_rate = leak_rate
        self.noise_level = noise_level

        # Matrice d'entrée Win — fixe, aléatoire
        self.Win = (np.random.rand(n_reservoir, n_input) - 0.5) * input_scaling

        # Matrice du réservoir W — fixe, sparse, spectral radius contrôlé
        self.W = self._init_reservoir(n_reservoir, sparsity, spectral_radius)

        # État interne
        self.x = np.zeros(n_reservoir)

        # Readout — la seule partie entraînée
        self.Wout: Optional[np.ndarray] = None

        logger.info(
            f"ESN: reservoir={n_reservoir}, "
            f"sr={spectral_radius}, sparsity={sparsity}"
        )

    def _init_reservoir(
        self, N: int, sparsity: float, target_sr: float
    ) -> np.ndarray:
        """
        Initialise la matrice du réservoir.
        Sparse + spectral radius < 1 → Echo State Property garantie.
        """
        W = np.random.randn(N, N)
        # Appliquer la sparsité
        mask = np.random.rand(N, N) > sparsity
        W[mask] = 0.0
        # Normaliser le rayon spectral
        eigenvalues = np.linalg.eigvals(W)
        current_sr = np.max(np.abs(eigenvalues))
        if current_sr > 1e-10:
            W = W * (target_sr / current_sr)
        return W

    def step(self, u: np.ndarray) -> np.ndarray:
        """
        Un pas d'évolution du réservoir.
        x(t+1) = (1-α)x(t) + α·tanh(Win·u + W·x + noise)
        """
        noise = self.noise_level * np.random.randn(self.n_reservoir)
        pre_activation = self.Win @ u + self.W @ self.x + noise
        new_x = (1 - self.leak_rate) * self.x + self.leak_rate * np.tanh(pre_activation)
        self.x = new_x
        return self.x.copy()

    def collect_states(self, inputs: np.ndarray, washout: int = 100) -> np.ndarray:
        """
        Collecte les états du réservoir pour une séquence d'entrées.
        washout : nombre de pas initiaux à ignorer (condition initiale)
        """
        states = []
        self.x = np.zeros(self.n_reservoir)

        for t, u in enumerate(inputs):
            state = self.step(u)
            if t >= washout:
                # Concatène état + entrée pour le readout
                states.append(np.concatenate([state, u]))

        return np.array(states)

    def fit(
        self,
        inputs: np.ndarray,
        targets: np.ndarray,
        washout: int = 100,
        regularization: float = 1e-6,
    ) -> float:
        """
        Entraîne le readout par régression ridge.
        C'est le SEUL entraînement — pas de backprop, pas de GPU.
        Durée : millisecondes même pour 1M exemples.

        Wout = (X^T X + λI)^{-1} X^T Y
        """
        logger.info(f"ESN fitting on {len(inputs)} samples (washout={washout})")
        states = self.collect_states(inputs, washout=washout)
        Y = targets[washout:]

        # Régression ridge — solution analytique exacte
        A = states.T @ states + regularization * np.eye(states.shape[1])
        b = states.T @ Y
        self.Wout = np.linalg.solve(A, b).T

        # Score de performance (NMSE)
        predictions = states @ self.Wout.T
        nmse = np.mean((predictions - Y) ** 2) / (np.var(Y) + 1e-10)
        logger.info(f"ESN fit complete. NMSE = {nmse:.6f}")
        return float(nmse)

    def predict(self, inputs: np.ndarray) -> np.ndarray:
        """Prédiction — projection linéaire uniquement."""
        if self.Wout is None:
            raise RuntimeError("ESN not fitted. Call fit() first.")
        states = self.collect_states(inputs, washout=0)
        return states @ self.Wout.T

    def reset(self) -> None:
        self.x = np.zeros(self.n_reservoir)


class PhysicalReservoirSimulator:
    """
    Simule différents types de réservoirs physiques.

    En hardware réel, ces réservoirs existent naturellement.
    On simule leur comportement pour valider les algorithmes.
    """

    @staticmethod
    def water_bucket(
        n_steps: int = 1000,
        size: int = 100,
    ) -> np.ndarray:
        """
        Simule un réservoir d'eau (Nakajima et al. 2015).
        Les ondes dans l'eau = états du réservoir.
        """
        states = np.zeros((n_steps, size))
        wave = np.zeros(size)
        for t in range(n_steps):
            # Propagation d'onde simplifiée + dissipation
            wave = 0.9 * np.roll(wave, 1) + 0.1 * np.random.randn(size)
            states[t] = np.tanh(wave)
        return states

    @staticmethod
    def optical_cavity(
        n_steps: int = 1000,
        n_modes: int = 64,
        delay: int = 10,
    ) -> np.ndarray:
        """
        Simule une cavité laser chaotique (Brunner et al. 2013).
        Les modes optiques = neurones du réservoir.
        """
        x = np.zeros((n_steps + delay, n_modes))
        for t in range(delay, n_steps + delay):
            feedback = x[t - delay]
            x[t] = np.tanh(0.8 * feedback + 0.1 * np.random.randn(n_modes))
        return x[delay:]

    @staticmethod
    def spintronic(
        n_steps: int = 1000,
        n_spins: int = 64,
    ) -> np.ndarray:
        """
        Simule un réservoir spintronique (Torrejon et al. 2017).
        Les états de spin = neurones du réservoir.
        """
        spins = np.random.choice([-1, 1], size=n_spins).astype(float)
        states = np.zeros((n_steps, n_spins))
        J = np.random.randn(n_spins, n_spins) * 0.1  # couplage de spin
        for t in range(n_steps):
            h = J @ spins  # champ effectif
            spins = np.tanh(h + 0.01 * np.random.randn(n_spins))
            states[t] = spins
        return states


class ReservoirLanguageModel:
    """
    Modèle de langage basé sur Echo State Network.

    L'idée : traiter le langage comme une série temporelle.
    Le réservoir capte les dépendances temporelles naturellement.
    Pas de transformer. Pas de GPU. Pas d'attention quadratique.

    Entraînement : régression ridge sur les états du réservoir.
    Inference : projection linéaire (microsecondes).
    """

    def __init__(
        self,
        vocab_size: int = 1000,
        embed_dim: int = 64,
        reservoir_size: int = 2000,
    ):
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim

        # Embeddings aléatoires fixes (pas entraînés)
        self.embeddings = np.random.randn(vocab_size, embed_dim) * 0.1

        # ESN — réservoir fixe
        self.esn = EchoStateNetwork(
            n_reservoir=reservoir_size,
            n_input=embed_dim,
            n_output=vocab_size,
            spectral_radius=0.95,
            leak_rate=0.3,
        )

    def tokenize(self, text: str) -> np.ndarray:
        """Tokenisation simple par caractère."""
        chars = list(set(text))
        char2idx = {c: i % self.vocab_size for i, c in enumerate(chars)}
        return np.array([char2idx.get(c, 0) for c in text])

    def encode(self, tokens: np.ndarray) -> np.ndarray:
        """Encode tokens en embeddings continus."""
        indices = tokens % self.vocab_size
        return self.embeddings[indices]

    def fit(self, text: str) -> float:
        """Entraîne le modèle de langage sur du texte."""
        tokens = self.tokenize(text)
        embeds = self.encode(tokens)
        # Prédiction du token suivant
        inputs = embeds[:-1]
        # Target : distribution one-hot du token suivant
        targets = np.zeros((len(tokens) - 1, self.vocab_size))
        for i, tok in enumerate(tokens[1:]):
            targets[i, tok % self.vocab_size] = 1.0
        return self.esn.fit(inputs, targets)

    def generate(self, seed_text: str, n_tokens: int = 50) -> str:
        """Génère du texte par prédiction itérative."""
        if self.esn.Wout is None:
            return "[Model not trained]"
        tokens = self.tokenize(seed_text)
        self.esn.reset()
        generated = list(seed_text)
        chars = [chr(65 + i % 26) for i in range(self.vocab_size)]

        for _ in range(n_tokens):
            embed = self.embeddings[tokens[-1] % self.vocab_size]
            self.esn.step(embed)
            state = np.concatenate([self.esn.x, embed])
            logits = state @ self.esn.Wout.T
            next_token = int(np.argmax(logits[:self.vocab_size]))
            generated.append(chars[next_token])
            tokens = np.append(tokens, next_token)

        return "".join(generated)
