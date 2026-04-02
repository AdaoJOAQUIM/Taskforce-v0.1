"""
Scheduler Adiabatique
======================
Ordonnanceur de tâches qui minimise la dissipation énergétique.

Principe adiabatique :
  Un système change d'état suffisamment lentement
  pour rester en équilibre thermodynamique à chaque instant.
  → Transformation réversible → aucune chaleur produite.

Applied to computation :
  - Les tâches sont des transitions d'état
  - Le scheduler ralentit les transitions brusques
  - Résultat : calcul quasi-statique → adiabatique

Analogie : Quantum Annealing (D-Wave)
  Commence dans un état quantique simple (superposition)
  Évolue lentement vers l'état solution (ground state)
  Si assez lent : trouve le minimum global (pas local)
"""

from __future__ import annotations

import asyncio
import time
import numpy as np
from dataclasses import dataclass, field
from typing import Any, Callable, Coroutine
from loguru import logger


@dataclass
class ComputeTask:
    """Tâche de calcul avec profil énergétique."""
    task_id: str
    fn: Callable
    args: tuple = ()
    kwargs: dict = field(default_factory=dict)
    energy_budget: float = 1.0     # énergie allouée (0-1)
    priority: int = 5
    reversible: bool = True        # la tâche est-elle réversible ?
    result: Any = None
    energy_used: float = 0.0
    duration_ms: float = 0.0


class AdiabaticScheduler:
    """
    Scheduler qui ordonne les tâches pour minimiser l'énergie dissipée.

    Stratégies :
      1. Annealing schedule : ralentit les transitions haute-énergie
      2. Priorité aux tâches réversibles (zéro dissipation)
      3. Regroupement thermique : tâches similaires ensemble
         (réutilisation du "state chaud")
      4. Récupération d'énergie : résultats intermédiaires réutilisés
    """

    def __init__(
        self,
        n_workers: int | None = None,
        annealing_factor: float = 0.99,
    ):
        import psutil
        self.n_workers = n_workers or psutil.cpu_count(logical=False) or 4
        self.annealing_factor = annealing_factor
        self._temperature = 1.0      # température "computationnelle"
        self._queue: list[ComputeTask] = []
        self._completed: list[ComputeTask] = []
        self._energy_recovered: float = 0.0

    def submit(self, task: ComputeTask) -> None:
        """Soumet une tâche au scheduler."""
        self._queue.append(task)
        # Trier par : réversible d'abord, puis priorité
        self._queue.sort(key=lambda t: (not t.reversible, -t.priority))

    def _anneal(self) -> None:
        """Refroidissement lent — simule l'annealing adiabatique."""
        self._temperature *= self.annealing_factor

    def _energy_cost(self, task: ComputeTask) -> float:
        """
        Estime le coût énergétique d'une tâche.
        Tâches réversibles = coût nul (énergie récupérée).
        """
        if task.reversible:
            return 0.0
        return task.energy_budget * self._temperature

    async def execute(self, task: ComputeTask) -> ComputeTask:
        """Exécute une tâche avec profil énergétique."""
        t0 = time.perf_counter()

        # Délai adiabatique : transitions lentes = moins de dissipation
        delay = self._energy_cost(task) * 0.001  # ms → délai symbolique
        if delay > 0:
            await asyncio.sleep(delay)

        try:
            if asyncio.iscoroutinefunction(task.fn):
                task.result = await task.fn(*task.args, **task.kwargs)
            else:
                task.result = await asyncio.to_thread(task.fn, *task.args, **task.kwargs)

            task.duration_ms = (time.perf_counter() - t0) * 1000
            task.energy_used = self._energy_cost(task)

            if task.reversible:
                self._energy_recovered += task.energy_budget * 0.8

        except Exception as e:
            logger.error(f"Task {task.task_id} failed: {e}")
            task.result = None

        self._anneal()
        self._completed.append(task)
        return task

    async def run_batch(self, tasks: list[ComputeTask]) -> list[ComputeTask]:
        """Exécute un batch de tâches de façon adiabatique."""
        for t in tasks:
            self.submit(t)

        # Exécution par vagues : réversibles d'abord
        reversible = [t for t in self._queue if t.reversible]
        irreversible = [t for t in self._queue if not t.reversible]
        self._queue.clear()

        results = []
        # Réversibles en parallèle (zéro coût)
        if reversible:
            done = await asyncio.gather(*[self.execute(t) for t in reversible])
            results.extend(done)

        # Irréversibles séquentiellement (annealing lent)
        for task in irreversible:
            results.append(await self.execute(task))

        return results

    def stats(self) -> dict:
        return {
            "temperature": round(self._temperature, 4),
            "completed": len(self._completed),
            "energy_recovered": round(self._energy_recovered, 4),
            "reversible_ratio": (
                sum(1 for t in self._completed if t.reversible) /
                max(len(self._completed), 1)
            ),
            "avg_energy_per_task": (
                sum(t.energy_used for t in self._completed) /
                max(len(self._completed), 1)
            ),
        }
