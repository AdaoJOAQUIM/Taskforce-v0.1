"""
Théorie des Catégories comme Langage de Pensée
===============================================
Saunders Mac Lane (1945) : "Categories for the Working Mathematician"

Pourquoi la théorie des catégories ?
  • L'algèbre linéaire (poids matriciels) impose une géométrie euclidienne
  • La théorie des catégories est PLUS GÉNÉRALE — sans métrique imposée
  • Les concepts sont des OBJETS, les relations sont des MORPHISMES
  • La composition est le raisonnement : A→B→C = A→C
  • Les foncteurs préservent la STRUCTURE entre domaines de connaissance
  • Les transformations naturelles = méta-raisonnement sur les foncteurs

Ce que ça change :
  GPT : "chat" et "chien" sont proches dans un espace vectoriel (cos sim)
  V3  : "chat" et "chien" ont un morphisme "est_un_mammifère" vers "mammifère"
        et un foncteur F: Animaux → Êtres_Vivants qui préserve toutes les relations

Aucun système d'IA existant n'utilise la théorie des catégories comme
moteur de raisonnement (la catégorie-théorie ML existe mais c'est de l'analyse,
pas du calcul).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional
import numpy as np


# ─────────────────────────────────────────────────────────────────────────────
# Objet catégoriel
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class CatObject:
    """
    Objet dans une catégorie.
    Un objet peut représenter n'importe quoi : concept, type, structure.
    Sa nature interne n'importe pas — seules ses relations importent.
    """
    name: str
    embedding: Optional[np.ndarray] = None   # représentation vectorielle optionnelle
    metadata: dict = field(default_factory=dict)

    def __hash__(self):
        return hash(self.name)

    def __eq__(self, other):
        return self.name == other.name


# ─────────────────────────────────────────────────────────────────────────────
# Morphisme
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class Morphism:
    """
    Flèche A → B dans une catégorie.

    Propriétés axiomatiques :
    • Composition : si f: A→B et g: B→C alors g∘f: A→C existe
    • Identité    : pour tout A, existe id_A : A→A tel que f∘id_A = f

    Sémantique :
      "chat" →[est_un]→ "mammifère"      (relation taxonomique)
      "pluie" →[cause]→ "inondation"     (relation causale)
      "2" →[double]→ "4"                 (relation fonctionnelle)
    """
    name: str
    source: CatObject
    target: CatObject
    fn: Optional[Callable] = None      # transformation concrète
    weight: float = 1.0                # force/certitude de la relation
    relation_type: str = "generic"     # taxonomic | causal | functional | ...
    metadata: dict = field(default_factory=dict)

    def apply(self, x: Any = None) -> Any:
        """Applique le morphisme à une valeur concrète."""
        if self.fn is not None:
            return self.fn(x)
        if isinstance(x, np.ndarray):
            return x * self.weight
        return x

    def compose(self, other: "Morphism") -> "Morphism":
        """
        Composition : self ∘ other (si other.target == self.source).
        Note : compose(f, g) signifie "d'abord g, ensuite f".
        """
        assert other.target == self.source, (
            f"Cannot compose {other.name}: {other.source.name}→{other.target.name} "
            f"with {self.name}: {self.source.name}→{self.target.name}"
        )
        composed_fn = None
        if self.fn and other.fn:
            composed_fn = lambda x: self.fn(other.fn(x))
        elif self.fn:
            composed_fn = self.fn
        elif other.fn:
            composed_fn = other.fn

        return Morphism(
            name=f"{self.name}∘{other.name}",
            source=other.source,
            target=self.target,
            fn=composed_fn,
            weight=self.weight * other.weight,
            relation_type=f"{other.relation_type}+{self.relation_type}",
        )

    def __repr__(self):
        return f"{self.source.name} →[{self.name}]→ {self.target.name}"


# ─────────────────────────────────────────────────────────────────────────────
# Catégorie
# ─────────────────────────────────────────────────────────────────────────────

class Category:
    """
    Catégorie = (Objets, Morphismes, Composition, Identités).

    Usage comme graphe de connaissance :
    ─────────────────────────────────────
    cat = Category("Monde")
    chat = cat.add_object("chat")
    animal = cat.add_object("animal")
    cat.add_morphism("est_un", chat, animal, weight=1.0)
    cat.add_morphism("mange", chat, animal, weight=0.5)

    # Raisonnement : trouver tous les paths entre deux concepts
    paths = cat.find_paths("chat", "être_vivant")
    """

    def __init__(self, name: str = "K"):
        self.name = name
        self.objects: dict[str, CatObject] = {}
        self.morphisms: list[Morphism] = []
        # Index pour accès rapide
        self._by_source: dict[str, list[Morphism]] = {}
        self._by_target: dict[str, list[Morphism]] = {}

    def add_object(
        self,
        name: str,
        embedding: Optional[np.ndarray] = None,
        metadata: dict | None = None,
    ) -> CatObject:
        obj = CatObject(name=name, embedding=embedding, metadata=metadata or {})
        self.objects[name] = obj
        # Morphisme identité (axiome catégoriel)
        self._add_identity(obj)
        return obj

    def _add_identity(self, obj: CatObject) -> None:
        """Ajoute le morphisme identité id_obj: obj → obj."""
        identity = Morphism(
            name=f"id_{obj.name}",
            source=obj,
            target=obj,
            fn=lambda x: x,
            weight=1.0,
            relation_type="identity",
        )
        self.morphisms.append(identity)
        self._by_source.setdefault(obj.name, []).append(identity)
        self._by_target.setdefault(obj.name, []).append(identity)

    def add_morphism(
        self,
        name: str,
        source: str | CatObject,
        target: str | CatObject,
        fn: Optional[Callable] = None,
        weight: float = 1.0,
        relation_type: str = "generic",
        bidirectional: bool = False,
    ) -> Morphism:
        """
        Ajoute un morphisme A → B.
        Si bidirectional=True, ajoute aussi B → A.
        """
        # Résoudre les objets
        if isinstance(source, str):
            if source not in self.objects:
                self.add_object(source)
            source = self.objects[source]
        if isinstance(target, str):
            if target not in self.objects:
                self.add_object(target)
            target = self.objects[target]

        m = Morphism(
            name=name,
            source=source,
            target=target,
            fn=fn,
            weight=weight,
            relation_type=relation_type,
        )
        self.morphisms.append(m)
        self._by_source.setdefault(source.name, []).append(m)
        self._by_target.setdefault(target.name, []).append(m)

        if bidirectional:
            inv_fn = None
            self.add_morphism(
                f"inv_{name}", target, source,
                fn=inv_fn, weight=weight, relation_type=relation_type,
            )

        return m

    def compose(self, f_name: str, g_name: str) -> Optional[Morphism]:
        """
        Compose f ∘ g si f.source == g.target.
        (D'abord g, ensuite f)
        """
        f = self._find_morphism(f_name)
        g = self._find_morphism(g_name)
        if f is None or g is None:
            return None
        if f.source != g.target:
            return None
        composed = f.compose(g)
        self.morphisms.append(composed)
        self._by_source.setdefault(g.source.name, []).append(composed)
        self._by_target.setdefault(f.target.name, []).append(composed)
        return composed

    def _find_morphism(self, name: str) -> Optional[Morphism]:
        for m in self.morphisms:
            if m.name == name:
                return m
        return None

    def find_paths(
        self,
        source: str,
        target: str,
        max_depth: int = 5,
    ) -> list[list[Morphism]]:
        """
        Trouve tous les chemins morphiques de source vers target.
        Un chemin = une chaîne de raisonnement.
        """
        if source not in self.objects or target not in self.objects:
            return []

        results = []
        visited_paths = []

        def dfs(current: str, path: list[Morphism], depth: int):
            if depth > max_depth:
                return
            if current == target and path:
                results.append(path.copy())
                return
            for m in self._by_source.get(current, []):
                if m.relation_type == "identity":
                    continue
                if m not in path:
                    path.append(m)
                    dfs(m.target.name, path, depth + 1)
                    path.pop()

        dfs(source, [], 0)
        return results

    def reason(self, source: str, target: str) -> dict:
        """
        Raisonnement catégoriel : trouver les relations entre deux concepts.

        Retourne :
        - paths    : tous les chemins morphiques
        - best     : chemin avec le poids le plus élevé
        - strength : force totale de la relation
        - relation : type de relation dominante
        """
        paths = self.find_paths(source, target)

        if not paths:
            return {
                "source": source,
                "target": target,
                "related": False,
                "paths": [],
                "best_path": [],
                "strength": 0.0,
                "relation": "none",
            }

        # Scorer chaque chemin par produit des poids
        def path_weight(p):
            return np.prod([m.weight for m in p])

        best = max(paths, key=path_weight)
        best_strength = path_weight(best)

        # Relation dominante
        relation_types = [m.relation_type for m in best if m.relation_type != "identity"]
        dominant = max(set(relation_types), key=relation_types.count) if relation_types else "generic"

        return {
            "source": source,
            "target": target,
            "related": True,
            "n_paths": len(paths),
            "best_path": [str(m) for m in best],
            "strength": round(best_strength, 4),
            "relation": dominant,
            "path_length": len(best),
        }

    def stats(self) -> dict:
        non_identity = [m for m in self.morphisms if m.relation_type != "identity"]
        return {
            "n_objects": len(self.objects),
            "n_morphisms": len(non_identity),
            "n_total_morphisms": len(self.morphisms),
            "objects": list(self.objects.keys())[:20],
        }

    def __repr__(self):
        return f"Category({self.name}: {len(self.objects)} obj, {len(self.morphisms)} morph)"


# ─────────────────────────────────────────────────────────────────────────────
# Foncteur
# ─────────────────────────────────────────────────────────────────────────────

class Functor:
    """
    Foncteur F : C → D

    Un foncteur est une transformation entre catégories qui PRÉSERVE LA STRUCTURE :
    • F(id_A) = id_{F(A)}
    • F(g ∘ f) = F(g) ∘ F(f)

    Application : transférer des raisonnements entre domaines.
    Exemple : F: Mathématiques → Physique
      F(addition) = superposition quantique
      F(multiplication) = convolution
    """

    def __init__(
        self,
        name: str,
        source_cat: Category,
        target_cat: Category,
        object_map: dict[str, str] | None = None,
        morphism_map: dict[str, str] | None = None,
    ):
        self.name = name
        self.source = source_cat
        self.target = target_cat
        self.object_map = object_map or {}
        self.morphism_map = morphism_map or {}

    def map_object(self, obj_name: str) -> Optional[CatObject]:
        """F(A) — image d'un objet."""
        target_name = self.object_map.get(obj_name)
        if target_name and target_name in self.target.objects:
            return self.target.objects[target_name]
        return None

    def map_morphism(self, morph_name: str) -> Optional[Morphism]:
        """F(f) — image d'un morphisme."""
        target_name = self.morphism_map.get(morph_name)
        if target_name:
            return self.target._find_morphism(target_name)
        return None

    def transfer_reasoning(self, source_path: list[Morphism]) -> list[Optional[Morphism]]:
        """
        Transfère un raisonnement de C vers D via F.
        Si un raisonnement est valide dans C, son image F est valide dans D.
        """
        return [self.map_morphism(m.name) for m in source_path]

    def __repr__(self):
        return f"Functor({self.name}: {self.source.name} → {self.target.name})"
