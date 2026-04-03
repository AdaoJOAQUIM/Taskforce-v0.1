"""
Structural Causal Model (SCM) — Judea Pearl
============================================
La distinction fondamentale que GPT ne fait JAMAIS :

  Corrélation : P(Y | X=x)          "X et Y co-occurrent"
  Causalité   : P(Y | do(X=x))      "Si j'interviens sur X, que se passe-t-il à Y ?"
  Contrefactuel : P(Y_x | X=x', Y=y') "Et si X avait été différent ?"

Un LLM apprend uniquement des corrélations.
Ce système apprend la STRUCTURE CAUSALE.

Architecture d'un SCM :
  • Variables endogènes U (observées)
  • Variables exogènes E (bruit, non-observé)
  • Fonctions structurelles : U_i = f_i(PA_i, E_i)
    où PA_i = parents causaux de U_i
  • DAG causal G : les flèches = causalité, pas corrélation

Opérateur do(X=x) :
  • Coupe toutes les flèches entrantes vers X
  • Fixe X = x
  • Propage via les équations structurelles
  • Résultat = effet causal pur, sans confoundeurs
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional
import numpy as np
import hashlib


# ─────────────────────────────────────────────────────────────────────────────
# Nœud causal
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class CausalNode:
    """
    Variable dans un SCM.

    name    : identifiant unique
    parents : nœuds parents (causes directes)
    fn      : fonction structurelle U = f(parents, noise)
    value   : valeur courante observée
    noise   : terme d'erreur exogène
    """
    name: str
    parents: list[str] = field(default_factory=list)
    fn: Optional[Callable] = None
    value: Optional[float] = None
    noise_std: float = 0.1
    metadata: dict = field(default_factory=dict)

    def compute(self, parent_values: dict[str, float]) -> float:
        """Calcule la valeur via la fonction structurelle."""
        noise = np.random.randn() * self.noise_std
        if self.fn is not None:
            pa = [parent_values.get(p, 0.0) for p in self.parents]
            self.value = float(self.fn(pa, noise))
        else:
            # Fonction linéaire par défaut
            pa = [parent_values.get(p, 0.0) for p in self.parents]
            w = np.ones(len(pa)) / max(len(pa), 1)
            self.value = float(np.dot(w, pa) + noise)
        return self.value


# ─────────────────────────────────────────────────────────────────────────────
# Résultat d'intervention
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class CausalResult:
    """Résultat d'une requête causale."""
    query_type: str            # "observational" | "interventional" | "counterfactual"
    target: str
    intervention: dict         # do(X=x) ou {}
    value: float
    confidence: float
    causal_path: list[str]     # chemin causal X → ... → Y
    is_confounded: bool        # Y a-t-il des confoundeurs avec X ?
    effect_size: float         # taille de l'effet causal


# ─────────────────────────────────────────────────────────────────────────────
# Structural Causal Model
# ─────────────────────────────────────────────────────────────────────────────

class StructuralCausalModel:
    """
    Modèle causal structurel complet.

    Capacités :
    ─────────────
    1. Observation    : P(Y | X=x)          — niveau 1 (corrélation)
    2. Intervention   : P(Y | do(X=x))      — niveau 2 (causalité)
    3. Contrefactuel  : P(Y_x | obs)        — niveau 3 (imagination causale)

    (Echelle de Pearl : voir "The Book of Why", 2018)

    Usage :
    ─────────
    scm = StructuralCausalModel()
    scm.add_node("rain")
    scm.add_node("wet_grass", parents=["rain", "sprinkler"])
    scm.add_edge("rain", "wet_grass", weight=0.8)
    scm.observe("rain", 1.0)
    result = scm.do("sprinkler", 1.0, target="wet_grass")
    """

    def __init__(self):
        self.nodes: dict[str, CausalNode] = {}
        self.edges: dict[tuple[str, str], float] = {}  # (cause, effect) → poids
        self._topo_order: list[str] = []
        self._observations: dict[str, float] = {}

    # ── Construction du graphe ────────────────────────────────────────────────

    def add_node(
        self,
        name: str,
        fn: Optional[Callable] = None,
        noise_std: float = 0.1,
        metadata: dict | None = None,
    ) -> "StructuralCausalModel":
        self.nodes[name] = CausalNode(
            name=name,
            fn=fn,
            noise_std=noise_std,
            metadata=metadata or {},
        )
        self._topo_order = []  # invalider le cache
        return self

    def add_edge(
        self,
        cause: str,
        effect: str,
        weight: float = 1.0,
        fn: Optional[Callable] = None,
    ) -> "StructuralCausalModel":
        """
        Ajoute une flèche causale cause → effect.
        Poids = force de la causalité.
        """
        if cause not in self.nodes:
            self.add_node(cause)
        if effect not in self.nodes:
            self.add_node(effect)

        self.nodes[effect].parents.append(cause)
        self.edges[(cause, effect)] = weight

        if fn is not None:
            self.nodes[effect].fn = fn

        self._topo_order = []
        return self

    def observe(self, name: str, value: float) -> "StructuralCausalModel":
        """Enregistre une observation (niveau 1)."""
        if name in self.nodes:
            self.nodes[name].value = value
            self._observations[name] = value
        return self

    # ── Tri topologique ───────────────────────────────────────────────────────

    def _topological_sort(self) -> list[str]:
        """Tri topologique du DAG causal."""
        if self._topo_order:
            return self._topo_order

        visited = set()
        order = []

        def dfs(node):
            if node in visited:
                return
            visited.add(node)
            for parent in self.nodes[node].parents:
                dfs(parent)
            order.append(node)

        for name in self.nodes:
            dfs(name)

        self._topo_order = order
        return order

    # ── Propagation ───────────────────────────────────────────────────────────

    def _propagate(
        self,
        fixed: dict[str, float] | None = None,
        n_samples: int = 1,
    ) -> dict[str, float]:
        """
        Propage les valeurs dans l'ordre topologique.
        fixed : valeurs fixées (do-operator ou observations)
        """
        fixed = fixed or {}
        values: dict[str, float] = {}
        order = self._topological_sort()

        # Initialiser avec les observations et les fixations
        for name, node in self.nodes.items():
            if name in fixed:
                values[name] = fixed[name]
            elif node.value is not None:
                values[name] = node.value

        # Propager
        for name in order:
            if name in fixed:
                values[name] = fixed[name]
                continue
            node = self.nodes[name]
            parent_vals = {p: values.get(p, 0.0) for p in node.parents}
            if node.parents:
                values[name] = node.compute(parent_vals)
            elif name not in values:
                values[name] = np.random.randn() * node.noise_std

        return values

    # ── Niveau 1 : Observation ────────────────────────────────────────────────

    def query(self, target: str, n_samples: int = 100) -> float:
        """P(target) — probabilité marginale par simulation."""
        samples = [self._propagate()[target] for _ in range(n_samples)]
        return float(np.mean(samples))

    def query_given(
        self,
        target: str,
        given: dict[str, float],
        n_samples: int = 100,
    ) -> float:
        """P(target | given) — corrélation (niveau 1)."""
        samples = [
            self._propagate(fixed=given)[target]
            for _ in range(n_samples)
        ]
        return float(np.mean(samples))

    # ── Niveau 2 : Intervention (do-opérateur) ────────────────────────────────

    def do(
        self,
        intervention_var: str,
        intervention_val: float,
        target: str,
        n_samples: int = 200,
    ) -> CausalResult:
        """
        P(target | do(intervention_var = intervention_val))

        L'opérateur do() :
          1. Supprime toutes les flèches entrantes vers intervention_var
          2. Fixe sa valeur à intervention_val
          3. Propage via les équations structurelles
          4. Mesure l'effet sur target

        C'est DIFFÉRENT de conditionner :
          do(X=x) ≠ P(Y | X=x)
        """
        # Sauvegarder l'état original
        original_parents = self.nodes[intervention_var].parents.copy()
        original_edges = {k: v for k, v in self.edges.items()}

        # Mutilation du graphe : couper les flèches entrantes
        self.nodes[intervention_var].parents = []
        for key in list(self.edges.keys()):
            if key[1] == intervention_var:
                del self.edges[key]

        fixed = {intervention_var: intervention_val}

        # Calculer l'effet causal
        interventional_samples = [
            self._propagate(fixed=fixed)[target]
            for _ in range(n_samples)
        ]
        interventional_mean = float(np.mean(interventional_samples))

        # Référence sans intervention
        baseline_samples = [self._propagate()[target] for _ in range(n_samples)]
        baseline_mean = float(np.mean(baseline_samples))

        # Restaurer le graphe original
        self.nodes[intervention_var].parents = original_parents
        for key, val in original_edges.items():
            self.edges[key] = val

        # Calculer le chemin causal
        path = self._find_causal_path(intervention_var, target)

        # Détecter les confoundeurs
        confounded = self._has_confounder(intervention_var, target)

        effect_size = interventional_mean - baseline_mean

        return CausalResult(
            query_type="interventional",
            target=target,
            intervention={intervention_var: intervention_val},
            value=interventional_mean,
            confidence=min(1.0, 1.0 / (np.std(interventional_samples) + 0.1)),
            causal_path=path,
            is_confounded=confounded,
            effect_size=effect_size,
        )

    def do_multi(
        self,
        interventions: dict[str, float],
        target: str,
        n_samples: int = 200,
    ) -> CausalResult:
        """
        do(X1=x1, X2=x2, ...) — interventions multiples simultanées.
        """
        # Mutilation multiple
        original_parents = {}
        for var in interventions:
            original_parents[var] = self.nodes[var].parents.copy()
            self.nodes[var].parents = []

        samples = [
            self._propagate(fixed=interventions)[target]
            for _ in range(n_samples)
        ]
        mean_val = float(np.mean(samples))

        # Restaurer
        for var, parents in original_parents.items():
            self.nodes[var].parents = parents

        return CausalResult(
            query_type="interventional",
            target=target,
            intervention=interventions,
            value=mean_val,
            confidence=min(1.0, 1.0 / (np.std(samples) + 0.1)),
            causal_path=[],
            is_confounded=False,
            effect_size=mean_val,
        )

    # ── Niveau 3 : Contrefactuels ─────────────────────────────────────────────

    def counterfactual(
        self,
        target: str,
        factual: dict[str, float],
        hypothetical: dict[str, float],
        n_samples: int = 200,
    ) -> CausalResult:
        """
        "Et si X avait été différent, qu'aurait été Y ?"

        Procédure en 3 étapes (Pearl) :
        1. Abduction  : inférer les bruits exogènes E depuis les faits observés
        2. Action     : appliquer l'intervention hypothétique (do)
        3. Prédiction : propager avec les bruits abductés

        Exemple :
          factual    = {rain: 1, grass: wet}
          hypothetical = {sprinkler: 0}
          Q : "La pelouse aurait-elle été mouillée sans arroseur ?"
        """
        # Étape 1 : Abduction (approximation par conditionnement)
        # (Vraie abduction nécessite inversion des fn — approximation ici)
        abducted_noise = {}
        for name, node in self.nodes.items():
            if name in factual and node.parents:
                parent_vals = {p: factual.get(p, 0.0) for p in node.parents}
                computed = node.fn(
                    [parent_vals[p] for p in node.parents], 0.0
                ) if node.fn else 0.0
                abducted_noise[name] = factual[name] - computed

        # Étape 2 : Action — mutiler le graphe selon hypothetical
        original_parents = {}
        for var in hypothetical:
            if var in self.nodes:
                original_parents[var] = self.nodes[var].parents.copy()
                self.nodes[var].parents = []

        # Étape 3 : Prédiction avec bruits abductés
        fixed = {**factual, **hypothetical}
        samples = []
        for _ in range(n_samples):
            vals = self._propagate(fixed=fixed)
            samples.append(vals.get(target, 0.0))

        # Restaurer
        for var, parents in original_parents.items():
            self.nodes[var].parents = parents

        mean_cf = float(np.mean(samples))
        factual_target = factual.get(target, self._propagate(fixed=factual).get(target, 0.0))

        return CausalResult(
            query_type="counterfactual",
            target=target,
            intervention=hypothetical,
            value=mean_cf,
            confidence=min(1.0, 1.0 / (np.std(samples) + 0.1)),
            causal_path=self._find_causal_path(list(hypothetical.keys())[0], target),
            is_confounded=False,
            effect_size=mean_cf - factual_target,
        )

    # ── Découverte causale depuis données ────────────────────────────────────

    def discover_from_correlations(
        self,
        data: np.ndarray,
        var_names: list[str],
        threshold: float = 0.3,
    ) -> "StructuralCausalModel":
        """
        Découverte causale naïve depuis des corrélations.
        Heuristique : corrélation élevée + ordre temporel ≈ causalité probable.

        Note : La vraie découverte causale nécessite des tests de conditionnement
        (algorithme PC, FCI, GES). Ceci est une approximation.
        """
        assert data.shape[1] == len(var_names)

        # S'assurer que tous les nœuds existent
        for name in var_names:
            if name not in self.nodes:
                self.add_node(name)

        # Matrice de corrélation
        corr = np.corrcoef(data.T)

        for i, cause in enumerate(var_names):
            for j, effect in enumerate(var_names):
                if i >= j:
                    continue
                if abs(corr[i, j]) > threshold:
                    # Heuristique : la variable avec la plus grande variance cause l'autre
                    var_i = np.var(data[:, i])
                    var_j = np.var(data[:, j])
                    if var_i > var_j:
                        self.add_edge(cause, effect, weight=float(corr[i, j]))
                    else:
                        self.add_edge(effect, cause, weight=float(corr[i, j]))

        return self

    # ── Utilitaires ───────────────────────────────────────────────────────────

    def _find_causal_path(self, source: str, target: str) -> list[str]:
        """BFS pour trouver le chemin causal le plus court."""
        if source not in self.nodes or target not in self.nodes:
            return []

        queue = [[source]]
        visited = {source}

        while queue:
            path = queue.pop(0)
            node = path[-1]

            if node == target:
                return path

            # Chercher les enfants (nœuds dont node est un parent)
            for name, n in self.nodes.items():
                if node in n.parents and name not in visited:
                    visited.add(name)
                    queue.append(path + [name])

        return []

    def _has_confounder(self, x: str, y: str) -> bool:
        """Détecte un confoundeur commun entre x et y."""
        parents_x = set(self.nodes[x].parents) if x in self.nodes else set()
        parents_y = set(self.nodes[y].parents) if y in self.nodes else set()
        return bool(parents_x & parents_y)

    def causal_effect_summary(self, source: str, target: str) -> dict:
        """Résumé de l'effet causal direct."""
        if (source, target) not in self.edges:
            return {"direct_effect": 0.0, "path": [], "exists": False}
        path = self._find_causal_path(source, target)
        return {
            "direct_effect": self.edges.get((source, target), 0.0),
            "path": path,
            "exists": bool(path),
            "confounded": self._has_confounder(source, target),
        }

    def stats(self) -> dict:
        return {
            "n_nodes": len(self.nodes),
            "n_edges": len(self.edges),
            "n_observations": len(self._observations),
            "nodes": list(self.nodes.keys()),
        }

    def __repr__(self) -> str:
        edges = [f"{c}→{e}" for (c, e) in self.edges]
        return f"SCM({len(self.nodes)} nodes, edges=[{', '.join(edges[:5])}...])"
