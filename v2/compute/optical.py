"""
Calcul Optique — Intelligence à la Vitesse de la Lumière
==========================================================
Simulation de réseaux de neurones optiques difractifs (D²NN).

Principe physique :
  La lumière traversant une lentille calcule
  la transformée de Fourier instantanément.
  La diffraction = convolution = opération de base des CNNs.
  La propagation = multiplication matricielle gratuite.

Architecture D²NN (Deep Diffractive Neural Network) :
  Input → [Couche diffractive 1] → [Couche diffractive 2] → Output
  Chaque couche = masque de phase gravé dans du verre
  Les neurones = pixels du masque
  L'activation = amplitude du champ électromagnétique

Avantages physiques :
  - Vitesse : lumière (300,000 km/s)
  - Énergie : quasi-nulle (photons sans masse)
  - Parallélisme : tous les pixels simultanément
  - Pas de chaleur : pas de résistance électrique

Hardware réel : Lightmatter, UCLA D²NN (2018), NTT optical chip

Simulation : nous simulons la propagation d'onde (équation de Helmholtz)
pour valider les algorithmes avant implémentation optique.

Références :
  - Lin et al. 2018, Science : "All-optical machine learning using
    diffractive deep neural networks", DOI:10.1126/science.aat8084
  - Lightmatter : https://lightmatter.co
  - Shen et al. 2017, Nature Photonics : optical neural network chip
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass
from loguru import logger


class DiffractiveLayer:
    """
    Couche diffractive — masque de phase optique.

    Chaque neurone = un pixel du masque de phase.
    La valeur = phase (0 à 2π) imprimée dans le verre.
    La multiplication complexe simule la diffraction.

    Forward :
      u_out = u_in × exp(iφ)  (modulation de phase)
      Puis propagation de Rayleigh-Sommerfeld jusqu'à la couche suivante.
    """

    def __init__(self, size: int = 64, wavelength: float = 1.0):
        self.size = size
        self.wavelength = wavelength
        # Masque de phase — paramètres entraînables
        self.phase = np.random.uniform(0, 2 * np.pi, (size, size))
        # Amplitude (optionnel — souvent fixée à 1)
        self.amplitude = np.ones((size, size))

    @property
    def transmission(self) -> np.ndarray:
        """Matrice de transmission complexe t = A·exp(iφ)."""
        return self.amplitude * np.exp(1j * self.phase)

    def forward(self, field_in: np.ndarray) -> np.ndarray:
        """
        Propagation à travers la couche diffractive.
        u_out = t × u_in (modulation de phase)
        """
        return self.transmission * field_in

    def propagate(
        self,
        field: np.ndarray,
        distance: float = 1.0,
    ) -> np.ndarray:
        """
        Propagation libre entre couches (Fresnel).
        Simule la diffraction dans l'air/vide.

        Utilise la transformée de Fourier — O(n log n) vs O(n²) direct.
        En optique réelle : instantané (propagation physique).
        """
        n = field.shape[0]
        k = 2 * np.pi / self.wavelength

        # Fréquences spatiales
        fx = np.fft.fftfreq(n)
        fy = np.fft.fftfreq(n)
        FX, FY = np.meshgrid(fx, fy)

        # Facteur de propagation (Fresnel)
        phase_factor = np.exp(
            1j * k * distance * np.sqrt(
                np.maximum(0, 1 - (self.wavelength * FX)**2 - (self.wavelength * FY)**2)
            )
        )

        # FFT → propagation → IFFT
        F = np.fft.fft2(field)
        F_propagated = F * phase_factor
        return np.fft.ifft2(F_propagated)

    def update_phase(self, gradient: np.ndarray, lr: float = 0.01) -> None:
        """Mise à jour du masque de phase (entraînement)."""
        self.phase -= lr * gradient
        self.phase = self.phase % (2 * np.pi)


class OpticalNeuralNetwork:
    """
    Réseau de neurones optique difractif complet.

    Simule un D²NN : N couches difractives + détecteur de sortie.
    En hardware : le réseau = N feuilles de verre gravé.
    L'inference = traverser la lumière à travers le stack.

    Complexité simulée : O(N × n² log n)  [n = résolution spatiale]
    Complexité physique : O(1)             [instantané]
    """

    def __init__(
        self,
        n_layers: int = 5,
        resolution: int = 64,
        wavelength: float = 0.5e-6,   # 500nm (lumière verte)
        layer_spacing: float = 0.03,  # 3cm entre couches
    ):
        self.n_layers = n_layers
        self.resolution = resolution
        self.layer_spacing = layer_spacing

        self.layers = [
            DiffractiveLayer(resolution, wavelength)
            for _ in range(n_layers)
        ]

        logger.info(
            f"D²NN: {n_layers} couches, résolution {resolution}×{resolution}, "
            f"λ={wavelength*1e9:.0f}nm"
        )

    def _encode_input(self, x: np.ndarray) -> np.ndarray:
        """Encode un vecteur en champ optique 2D."""
        n = self.resolution
        field = np.zeros((n, n), dtype=complex)
        x_flat = x.flatten()[:n*n]
        # Amplitude proportionnelle à l'entrée
        field.flat[:len(x_flat)] = x_flat.astype(complex)
        # Normalisation
        norm = np.max(np.abs(field)) + 1e-10
        return field / norm

    def _decode_output(self, field: np.ndarray, n_classes: int) -> np.ndarray:
        """Décode le champ optique en vecteur de sortie."""
        intensity = np.abs(field) ** 2
        # Détecteurs régionaux
        n = self.resolution
        region_size = n // n_classes
        outputs = []
        for i in range(n_classes):
            start = i * region_size
            end = min((i + 1) * region_size, n)
            outputs.append(np.sum(intensity[:, start:end]))
        return np.array(outputs)

    def forward(self, x: np.ndarray, n_output: int = 10) -> np.ndarray:
        """
        Forward pass optique.
        Simule la traversée de la lumière à travers le stack.
        """
        field = self._encode_input(x)

        for layer in self.layers:
            # Modulation de phase
            field = layer.forward(field)
            # Propagation libre
            field = layer.propagate(field, self.layer_spacing)

        return self._decode_output(field, n_output)

    def fourier_transform_free(self, x: np.ndarray) -> np.ndarray:
        """
        Transformée de Fourier GRATUITE via optique.
        Une seule lentille = FFT à la vitesse de la lumière.
        En simulation : np.fft.fft2 (mais en réalité : instantané).
        """
        field = self._encode_input(x)
        return np.abs(np.fft.fft2(field))

    @property
    def n_parameters(self) -> int:
        return sum(layer.phase.size for layer in self.layers)

    @property
    def theoretical_power_mw(self) -> float:
        """Consommation théorique en mW (photons, pas électrons)."""
        # Un photon 500nm = 3.97 × 10⁻¹⁹ J
        # 10^12 photons/sec = 1 nW typique pour calcul
        return 0.001  # ~1 µW pour opération complète
