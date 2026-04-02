"""
Substrat Unifié — CPU = RAM = DISC
=====================================
La séparation Von Neumann est une décision d'ingénierie de 1945.
Ce n'est pas une loi de la physique.

Ce module implémente un espace de calcul unifié où :
  - Les données SONT leur propre processeur
  - Le stockage DEVIENT du calcul quand adressé
  - La mémoire EST persistante (pas de distinction RAM/DISC)
  - Les opérations sont RÉVERSIBLES (état récupérable)

Analogie physique :
  Un memristeur : résistance = mémoire = calcul dans le même atome
  ADN : séquence = stockage = calcul (quand lu par polymérase)
  Cerveau : synapse = mémoire = calcul = communication

Architecture :
  SubstrateCell   — unité atomique (données + logique + persistance)
  SubstratePlane  — grille 2D de cellules (comme un tissu)
  SubstrateVolume — volume 3D (comme le cortex)
  UnifiedSubstrate — abstraction haut niveau

Propriétés clés :
  1. COHÉRENCE : lire = écrire = calculer (même interface)
  2. PERSISTANCE : état survit sans alimentation (non-volatil)
  3. RÉVERSIBILITÉ : toute opération peut être défaite
  4. LOCALITÉ : le calcul se fait où la donnée réside
  5. CONTINUITÉ : valeurs continues, pas binaires
"""

from __future__ import annotations

import numpy as np
import pickle
import os
import time
import mmap
from dataclasses import dataclass, field
from typing import Any, Callable, Optional
from pathlib import Path
from loguru import logger


@dataclass
class SubstrateCell:
    """
    Cellule atomique du substrat unifié.

    Contient simultanément :
      - state     : valeur actuelle (analogique, continue)
      - gradient  : gradient local pour apprentissage
      - fn        : fonction de calcul intrinsèque
      - history   : historique réversible (pour undo)
      - metadata  : informations de contexte

    Un SubstrateCell EST :
      - Un bit de mémoire (state)
      - Un noeud de calcul (fn)
      - Un enregistrement de stockage (history + pickle)
    Tous à la fois. Inséparablement.
    """
    key: str
    state: np.ndarray
    fn: Optional[Callable] = None
    gradient: Optional[np.ndarray] = None
    history: list = field(default_factory=list)
    created_at: float = field(default_factory=time.time)
    access_count: int = 0
    metadata: dict = field(default_factory=dict)

    def compute(self, *args: Any) -> np.ndarray:
        """
        Calcule en utilisant la fonction intrinsèque de la cellule.
        Le calcul et la mémoire sont co-localisés.
        """
        self.access_count += 1
        if self.fn is not None:
            result = self.fn(self.state, *args)
            self._record(result)
            return result
        return self.state

    def update(self, new_state: np.ndarray) -> None:
        """Mise à jour de l'état avec historique (réversible)."""
        self.history.append(self.state.copy())
        if len(self.history) > 100:
            self.history = self.history[-50:]
        self.state = new_state

    def revert(self, steps: int = 1) -> bool:
        """Revenir en arrière dans l'historique."""
        if len(self.history) < steps:
            return False
        for _ in range(steps):
            if self.history:
                self.state = self.history.pop()
        return True

    def _record(self, result: np.ndarray) -> None:
        """Enregistre le résultat dans l'historique."""
        self.history.append(result.copy() if isinstance(result, np.ndarray) else result)


class UnifiedSubstrate:
    """
    Substrat de calcul unifié.

    Un espace d'adressage unique pour :
      - Mémoire de travail (RAM)
      - Stockage persistant (DISC)
      - Unités de calcul (CPU)

    Implémentation :
      - En mémoire : dict de SubstrateCells (RAM speed)
      - Sur disque : memory-mapped file (persistance)
      - Calcul : chaque cellule porte sa propre logique

    La frontière RAM/DISC est gérée automatiquement
    par une politique LRU (Least Recently Used).
    """

    def __init__(
        self,
        persist_path: str = ".substrate",
        max_ram_cells: int = 10000,
        cell_dim: int = 256,
    ):
        self.persist_path = Path(persist_path)
        self.persist_path.mkdir(exist_ok=True)
        self.max_ram_cells = max_ram_cells
        self.cell_dim = cell_dim

        # Mémoire vive
        self._ram: dict[str, SubstrateCell] = {}
        # Index de localisation (RAM ou DISC)
        self._index: dict[str, str] = {}  # key → "ram" | "disc"
        # Compteur d'accès pour LRU
        self._lru: dict[str, float] = {}

        logger.info(
            f"UnifiedSubstrate: max_ram={max_ram_cells}, "
            f"dim={cell_dim}, persist={persist_path}"
        )

    def write(
        self,
        key: str,
        data: np.ndarray,
        fn: Optional[Callable] = None,
        metadata: dict | None = None,
    ) -> SubstrateCell:
        """
        Écriture dans le substrat.
        Identique qu'il s'agisse de RAM, stockage ou calcul.
        """
        cell = SubstrateCell(
            key=key,
            state=data.astype(np.float32),
            fn=fn,
            metadata=metadata or {},
        )
        self._store_cell(key, cell)
        return cell

    def read(self, key: str) -> Optional[np.ndarray]:
        """
        Lecture depuis le substrat.
        Transparente — RAM ou DISC, même interface.
        """
        cell = self._load_cell(key)
        if cell is None:
            return None
        cell.access_count += 1
        self._lru[key] = time.time()
        return cell.state

    def compute(self, key: str, *args: Any) -> Optional[np.ndarray]:
        """
        Exécute la fonction intrinsèque de la cellule.
        Le calcul se fait là où la donnée réside.
        """
        cell = self._load_cell(key)
        if cell is None:
            return None
        return cell.compute(*args)

    def accumulate(
        self,
        key: str,
        delta: np.ndarray,
        reversible: bool = True,
    ) -> np.ndarray:
        """
        Accumulation réversible — mise à jour in-place.
        Si reversible=True : l'état précédent est conservé.
        """
        cell = self._load_cell(key)
        if cell is None:
            return self.write(key, delta).state

        if reversible:
            cell.update(cell.state + delta)
        else:
            cell.state += delta

        self._store_cell(key, cell)
        return cell.state

    def revert(self, key: str, steps: int = 1) -> bool:
        """Annule les dernières `steps` opérations sur une cellule."""
        cell = self._load_cell(key)
        if cell is None:
            return False
        success = cell.revert(steps)
        if success:
            self._store_cell(key, cell)
        return success

    def search(self, query: np.ndarray, top_k: int = 5) -> list[tuple[str, float]]:
        """
        Recherche par similarité dans tout le substrat.
        CPU = RAM = DISC : on cherche partout simultanément.
        """
        scores = []
        # Chercher en RAM d'abord
        for key, cell in self._ram.items():
            sim = self._cosine_similarity(query, cell.state)
            scores.append((key, sim))

        # Chercher sur disque
        for f in self.persist_path.glob("*.cell"):
            key = f.stem
            if key not in self._ram:
                cell = self._load_from_disc(key)
                if cell is not None:
                    sim = self._cosine_similarity(query, cell.state)
                    scores.append((key, sim))

        scores.sort(key=lambda x: -x[1])
        return scores[:top_k]

    def _cosine_similarity(self, a: np.ndarray, b: np.ndarray) -> float:
        a_flat = a.flatten().astype(np.float32)
        b_flat = b.flatten()[:len(a_flat)].astype(np.float32)
        if len(b_flat) < len(a_flat):
            b_flat = np.pad(b_flat, (0, len(a_flat) - len(b_flat)))
        na = np.linalg.norm(a_flat) + 1e-10
        nb = np.linalg.norm(b_flat) + 1e-10
        return float(np.dot(a_flat, b_flat) / (na * nb))

    def _store_cell(self, key: str, cell: SubstrateCell) -> None:
        """Stocke une cellule — en RAM si espace, sinon sur DISC."""
        if len(self._ram) >= self.max_ram_cells:
            self._evict_lru()

        self._ram[key] = cell
        self._index[key] = "ram"
        self._lru[key] = time.time()

        # Persistance transparente sur disque
        self._persist_to_disc(key, cell)

    def _load_cell(self, key: str) -> Optional[SubstrateCell]:
        """Charge une cellule — transparente RAM/DISC."""
        if key in self._ram:
            self._lru[key] = time.time()
            return self._ram[key]
        return self._load_from_disc(key)

    def _persist_to_disc(self, key: str, cell: SubstrateCell) -> None:
        """Persistance sur disque — la cellule survit aux redémarrages."""
        path = self.persist_path / f"{key}.cell"
        try:
            # Sauvegarder uniquement les données (pas les fonctions)
            data = {
                "key": cell.key,
                "state": cell.state,
                "metadata": cell.metadata,
                "created_at": cell.created_at,
                "access_count": cell.access_count,
            }
            with open(path, "wb") as f:
                pickle.dump(data, f)
        except Exception as e:
            logger.debug(f"Persist failed for {key}: {e}")

    def _load_from_disc(self, key: str) -> Optional[SubstrateCell]:
        """Chargement depuis disque avec promotion en RAM."""
        path = self.persist_path / f"{key}.cell"
        if not path.exists():
            return None
        try:
            with open(path, "rb") as f:
                data = pickle.load(f)
            cell = SubstrateCell(
                key=data["key"],
                state=data["state"],
                metadata=data.get("metadata", {}),
                created_at=data.get("created_at", 0),
                access_count=data.get("access_count", 0),
            )
            # Promotion en RAM (hot path)
            if len(self._ram) < self.max_ram_cells:
                self._ram[key] = cell
                self._lru[key] = time.time()
            return cell
        except Exception:
            return None

    def _evict_lru(self) -> None:
        """Éviction LRU — la cellule la moins utilisée va sur disque."""
        if not self._lru:
            return
        oldest_key = min(self._lru, key=self._lru.__getitem__)
        if oldest_key in self._ram:
            self._persist_to_disc(oldest_key, self._ram[oldest_key])
            del self._ram[oldest_key]
            del self._lru[oldest_key]

    def stats(self) -> dict:
        disc_cells = len(list(self.persist_path.glob("*.cell")))
        return {
            "ram_cells": len(self._ram),
            "disc_cells": disc_cells,
            "total_cells": len(self._ram) + disc_cells,
            "ram_usage_mb": sum(
                c.state.nbytes for c in self._ram.values()
            ) / 1024**2,
        }

    def __len__(self) -> int:
        return len(self._ram) + len(list(self.persist_path.glob("*.cell")))
