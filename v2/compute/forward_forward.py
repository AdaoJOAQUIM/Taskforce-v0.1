"""
Forward-Forward Algorithm (Hinton, 2022)
=========================================
Remplacement de la backpropagation par un apprentissage local.

Principe :
  Au lieu d'un forward pass + backward pass (backprop),
  on fait DEUX forward passes :
    1. Forward "positif"  : données réelles  → maximiser la "goodness"
    2. Forward "négatif"  : données négatives → minimiser la "goodness"

  Chaque couche apprend LOCALEMENT — sans signal global.
  Aucun gradient ne remonte à travers les couches.

Avantages CPU :
  - Pas de graphe de calcul à stocker en mémoire
  - Apprentissage couche par couche (pipeline possible)
  - Naturellement compatible avec le calcul adiabatique
  - Biologiquement plausible (le cerveau ne fait pas de backprop)

"Goodness" = Σ y_i² (somme des carrés des activations)
  Données réelles → goodness > seuil θ
  Données négatives → goodness < seuil θ

Référence originale :
  Geoffrey Hinton 2022 : "The Forward-Forward Algorithm"
  https://arxiv.org/abs/2212.13345
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field
from typing import Optional
from loguru import logger


def goodness(activations: np.ndarray) -> float:
    """Mesure de 'bonté' d'une activation — Σ y_i²."""
    return float(np.sum(activations ** 2))


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + np.exp(-x))


@dataclass
class FFLayerState:
    """État d'une couche Forward-Forward."""
    weights: np.ndarray
    bias: np.ndarray
    goodness_pos: list = field(default_factory=list)
    goodness_neg: list = field(default_factory=list)
    loss_history: list = field(default_factory=list)


class ForwardForwardLayer:
    """
    Couche d'un réseau Forward-Forward.

    Apprentissage LOCAL — la couche apprend indépendamment.
    Pas de signal venant des couches supérieures.
    Biologiquement plausible : ressemble aux règles de Hebb.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        threshold: float = 2.0,
        lr: float = 0.03,
        activation: str = "relu",
    ):
        self.in_features = in_features
        self.out_features = out_features
        self.threshold = threshold
        self.lr = lr

        # Initialisation
        scale = np.sqrt(2.0 / in_features)
        self.W = np.random.randn(out_features, in_features) * scale
        self.b = np.zeros(out_features)

        self.state = FFLayerState(weights=self.W, bias=self.b)

        self._act = {
            "relu": lambda x: np.maximum(0, x),
            "tanh": np.tanh,
            "gelu": lambda x: 0.5 * x * (1 + np.tanh(
                np.sqrt(2/np.pi) * (x + 0.044715 * x**3)
            )),
        }.get(activation, lambda x: np.maximum(0, x))

    def _normalize_input(self, x: np.ndarray) -> np.ndarray:
        """
        Normalisation L2 de l'entrée.
        Important : empêche la croissance des activations
        et rend la 'goodness' significative.
        """
        norm = np.linalg.norm(x) + 1e-8
        return x / norm

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Forward pass pur — pas d'apprentissage."""
        x_norm = self._normalize_input(x)
        h = self.W @ x_norm + self.b
        return self._act(h)

    def forward_positive(self, x: np.ndarray) -> tuple[np.ndarray, float]:
        """
        Forward pass avec données RÉELLES.
        Objectif : augmenter la goodness au-dessus du seuil θ.
        """
        x_norm = self._normalize_input(x)
        h = self.W @ x_norm + self.b
        act = self._act(h)
        g = goodness(act)
        self.state.goodness_pos.append(g)

        # Gradient local : maximiser goodness
        # loss = log(1 + exp(θ - g))  →  gradient ∝ -act (si g < θ)
        loss = np.log(1 + np.exp(self.threshold - g))
        grad_g_w = 2 * act.reshape(-1, 1) @ x_norm.reshape(1, -1)
        # Signe négatif : maximiser g = minimiser -g
        self.W += self.lr * sigmoid(self.threshold - g) * grad_g_w
        self.b += self.lr * sigmoid(self.threshold - g) * 2 * act

        self.state.loss_history.append(loss)
        return act, g

    def forward_negative(self, x: np.ndarray) -> tuple[np.ndarray, float]:
        """
        Forward pass avec données NÉGATIVES (bruit / données incorrectes).
        Objectif : diminuer la goodness en dessous du seuil θ.
        """
        x_norm = self._normalize_input(x)
        h = self.W @ x_norm + self.b
        act = self._act(h)
        g = goodness(act)
        self.state.goodness_neg.append(g)

        # Gradient local : minimiser goodness
        loss = np.log(1 + np.exp(g - self.threshold))
        grad_g_w = 2 * act.reshape(-1, 1) @ x_norm.reshape(1, -1)
        # Signe positif : minimiser g
        self.W -= self.lr * sigmoid(g - self.threshold) * grad_g_w
        self.b -= self.lr * sigmoid(g - self.threshold) * 2 * act

        self.state.loss_history.append(loss)
        return act, g

    def is_positive(self, x: np.ndarray) -> bool:
        """Classifie x comme positif (réel) ou négatif."""
        act = self.forward(x)
        return goodness(act) > self.threshold

    @property
    def avg_goodness_gap(self) -> float:
        """Écart moyen de goodness entre positif et négatif."""
        if not self.state.goodness_pos or not self.state.goodness_neg:
            return 0.0
        return np.mean(self.state.goodness_pos) - np.mean(self.state.goodness_neg)


class ForwardForwardNetwork:
    """
    Réseau complet Forward-Forward — sans backpropagation.

    Architecture : stack de couches FF.
    Entraînement : chaque couche apprend indépendamment.
    Inference : forward pass standard.

    Applications :
      - Classification (supervision locale)
      - Feature extraction sans labels (self-supervised)
      - On-device learning (apprentissage continu sur CPU)
    """

    def __init__(
        self,
        layer_dims: list[int],
        threshold: float = 2.0,
        lr: float = 0.03,
    ):
        self.layers = []
        for i in range(len(layer_dims) - 1):
            self.layers.append(ForwardForwardLayer(
                in_features=layer_dims[i],
                out_features=layer_dims[i+1],
                threshold=threshold,
                lr=lr,
            ))
        logger.info(f"FF Network: {layer_dims}, {len(self.layers)} layers")

    def _create_negative_data(self, x: np.ndarray) -> np.ndarray:
        """
        Crée des données négatives.
        Méthode simple : permutation des dimensions.
        """
        neg = x.copy()
        idx = np.random.permutation(len(neg))
        return neg[idx]

    def train_step(
        self,
        x_pos: np.ndarray,
        x_neg: Optional[np.ndarray] = None,
    ) -> dict:
        """
        Un pas d'entraînement Forward-Forward.
        Couche par couche — aucun gradient global.
        """
        if x_neg is None:
            x_neg = self._create_negative_data(x_pos)

        h_pos, h_neg = x_pos, x_neg
        metrics = {"goodness_pos": [], "goodness_neg": []}

        for layer in self.layers:
            h_pos, g_pos = layer.forward_positive(h_pos)
            h_neg, g_neg = layer.forward_negative(h_neg)
            metrics["goodness_pos"].append(g_pos)
            metrics["goodness_neg"].append(g_neg)

        return metrics

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Inference — forward pass standard."""
        h = x
        for layer in self.layers:
            h = layer.forward(h)
        return h

    def classify(self, x: np.ndarray) -> bool:
        """Retourne True si x est classifié comme données réelles."""
        return all(layer.is_positive(x) for layer in self.layers[:2])

    def fit(
        self,
        X: np.ndarray,
        X_neg: Optional[np.ndarray] = None,
        epochs: int = 10,
    ) -> list:
        """Entraîne le réseau sur un dataset."""
        losses = []
        for epoch in range(epochs):
            epoch_loss = 0.0
            for i, x in enumerate(X):
                x_neg = X_neg[i] if X_neg is not None else None
                metrics = self.train_step(x, x_neg)
                # Loss approximée : gap de goodness
                gap = np.mean(metrics["goodness_pos"]) - np.mean(metrics["goodness_neg"])
                epoch_loss -= gap  # on veut maximiser le gap

            avg_loss = epoch_loss / len(X)
            losses.append(avg_loss)
            if epoch % 2 == 0:
                logger.info(f"FF Epoch {epoch+1}/{epochs}: loss={avg_loss:.4f}")

        return losses
