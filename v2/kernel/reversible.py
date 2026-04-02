"""
Opérations Réversibles — Zéro Effacement de Bits
==================================================
Principe de Landauer : effacer 1 bit = kT·ln(2) joules dissipés.
Solution : ne jamais effacer. Toute opération doit être inversible.

Implémente :
  - Portes logiques réversibles (Toffoli, Fredkin, CNOT)
  - Couches de réseau de neurones réversibles (RevNet)
  - Transformations bijectives continues (Normalizing Flows)
  - Opérations d'activation réversibles

Références :
  - Fredkin & Toffoli 1982 : Conservative Logic
  - RevNet : Gomez et al. 2017, https://arxiv.org/abs/1707.04585
  - i-RevNet : Jacobsen et al. 2018, https://arxiv.org/abs/1802.07088
  - Normalizing Flows : Rezende & Mohamed 2015
"""

from __future__ import annotations

import numpy as np
from typing import Tuple, Callable


# ─── Portes Logiques Réversibles ──────────────────────────────────────────────

def toffoli_gate(a: int, b: int, c: int) -> Tuple[int, int, int]:
    """
    Porte de Toffoli (CCNOT) — porte universelle réversible.
    (a, b, c) → (a, b, c ⊕ (a ∧ b))

    Propriété : toute logique irréversible peut être encodée
    en une séquence de portes Toffoli (universalité).
    Inverse : appliquer deux fois = identité.
    """
    return a, b, c ^ (a & b)


def fredkin_gate(c: int, a: int, b: int) -> Tuple[int, int, int]:
    """
    Porte de Fredkin (CSWAP) — réversible, conserve le nombre de 1.
    Si c=1 : échange a et b
    Si c=0 : identité

    Propriété : conserve le poids de Hamming → bilan énergétique nul.
    """
    if c:
        return c, b, a
    return c, a, b


def cnot_gate(control: int, target: int) -> Tuple[int, int]:
    """Porte CNOT — réversible, auto-inverse."""
    return control, target ^ control


# ─── Réseau de Neurones Réversible (RevNet) ───────────────────────────────────

class ReversibleLayer:
    """
    Couche de réseau de neurones réversible.

    Architecture RevNet :
      x = (x1, x2)  — entrée splitée en deux moitiés

      Forward :
        y1 = x1 + F(x2)
        y2 = x2 + G(y1)

      Inverse EXACT :
        x2 = y2 - G(y1)
        x1 = y1 - F(x2)

    Propriété clé :
      - Inverse calculé sans stocker les activations intermédiaires
      - Mémoire O(1) au lieu de O(depth) pendant le backprop
      - Parfaitement réversible — aucune information perdue

    Référence : Gomez et al. 2017
    """

    def __init__(self, dim: int, activation: str = "relu"):
        half = dim // 2
        # Poids aléatoires pour F et G
        self.W_F = np.random.randn(half, half) * 0.01
        self.b_F = np.zeros(half)
        self.W_G = np.random.randn(half, half) * 0.01
        self.b_G = np.zeros(half)
        self._act = self._get_activation(activation)

    def _get_activation(self, name: str) -> Callable:
        acts = {
            "relu": lambda x: np.maximum(0, x),
            "tanh": np.tanh,
            "gelu": lambda x: 0.5 * x * (1 + np.tanh(np.sqrt(2/np.pi) * (x + 0.044715 * x**3))),
            "swish": lambda x: x / (1 + np.exp(-x)),
        }
        return acts.get(name, np.tanh)

    def F(self, x: np.ndarray) -> np.ndarray:
        return self._act(x @ self.W_F.T + self.b_F)

    def G(self, x: np.ndarray) -> np.ndarray:
        return self._act(x @ self.W_G.T + self.b_G)

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Forward pass réversible."""
        x1, x2 = np.split(x, 2, axis=-1)
        y1 = x1 + self.F(x2)
        y2 = x2 + self.G(y1)
        return np.concatenate([y1, y2], axis=-1)

    def inverse(self, y: np.ndarray) -> np.ndarray:
        """Inverse EXACT — récupère l'entrée depuis la sortie."""
        y1, y2 = np.split(y, 2, axis=-1)
        x2 = y2 - self.G(y1)
        x1 = y1 - self.F(x2)
        return np.concatenate([x1, x2], axis=-1)

    def verify_reversibility(self, x: np.ndarray, tol: float = 1e-6) -> bool:
        """Vérifie que inverse(forward(x)) == x."""
        reconstructed = self.inverse(self.forward(x))
        return float(np.max(np.abs(reconstructed - x))) < tol


class ReversibleNetwork:
    """
    Réseau de neurones entièrement réversible.
    Chaque couche est une ReversibleLayer.

    Applications :
      - Inference sans stocker les activations (mémoire O(1))
      - Calcul adiabatique : défaire l'inférence = récupérer l'entrée
      - Représentation générative bijective
    """

    def __init__(self, n_layers: int = 6, dim: int = 512):
        self.layers = [ReversibleLayer(dim) for _ in range(n_layers)]
        self.dim = dim

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Forward pass — O(1) mémoire (pas de stockage d'activations)."""
        h = x
        for layer in self.layers:
            h = layer.forward(h)
        return h

    def inverse(self, y: np.ndarray) -> np.ndarray:
        """Inverse exact — reconstruit l'entrée depuis la sortie."""
        h = y
        for layer in reversed(self.layers):
            h = layer.inverse(h)
        return h

    def jacobian_logdet(self, x: np.ndarray) -> float:
        """
        Log-déterminant du Jacobien.
        Pour les ReversibleLayers : det(J) = 1 (volume préservé)
        → Distribution préservée → pas de mode collapse
        """
        return 0.0  # volume-preserving par construction


# ─── Activation Réversible ────────────────────────────────────────────────────

class InvertibleActivation:
    """
    Fonctions d'activation inversibles (pas de ReLU — non-inversible).

    ReLU(x) = max(0, x) → perte d'information pour x < 0 → irréversible

    Alternatives réversibles :
      - ELU avec α : continue et inversible sur ℝ
      - Leaky ReLU : inversible (pas de zone morte)
      - Swish : lisse, inversible
      - Softplus : inversible analytiquement
    """

    @staticmethod
    def softplus(x: np.ndarray) -> np.ndarray:
        """log(1 + e^x) — inversible, lisse."""
        return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0)

    @staticmethod
    def softplus_inverse(y: np.ndarray) -> np.ndarray:
        """Inverse de softplus : log(e^y - 1)."""
        return np.log(np.expm1(np.clip(y, 1e-6, 100)))

    @staticmethod
    def leaky_relu(x: np.ndarray, alpha: float = 0.2) -> np.ndarray:
        return np.where(x >= 0, x, alpha * x)

    @staticmethod
    def leaky_relu_inverse(y: np.ndarray, alpha: float = 0.2) -> np.ndarray:
        return np.where(y >= 0, y, y / alpha)

    @staticmethod
    def swish(x: np.ndarray) -> np.ndarray:
        """x * sigmoid(x) — inversible numériquement."""
        return x / (1 + np.exp(-x))

    @staticmethod
    def verify(fn: Callable, fn_inv: Callable, x: np.ndarray) -> float:
        """Vérifie la réversibilité : retourne l'erreur de reconstruction."""
        return float(np.mean(np.abs(fn_inv(fn(x)) - x)))
