"""
Intelligence Causale Morphogénétique
=====================================
La synthèse des trois paradigmes :

  Morphogénèse  × Causalité  × Catégories
  (Turing 1952)   (Pearl 2018)  (Mac Lane 1945)

Ce que chaque composant apporte :
  • Morphogénèse  : la mémoire POUSSE, elle n'est pas stockée
  • Causalité     : le raisonnement est INTERVENTIONNEL, pas corrélationnel
  • Catégories    : la structure est COMPOSABLE, pas vectorielle

Ce que ça produit :

  input "La pluie cause les inondations"
    → morphogénèse : crée un attracteur "pluie-inondation" dans le champ
    → causalité    : ajoute l'arête pluie→inondation dans le SCM
    → catégorie    : ajoute le morphisme pluie →[cause]→ inondation dans K

  query "Si j'empêche la pluie, aura-t-on des inondations ?"
    → catégorie    : trouve le chemin pluie→inondation dans K
    → causalité    : applique do(pluie=0), mesure P(inondation)
    → morphogénèse : perturbe le champ avec la requête, retrouve l'attracteur

  La réponse est la CONVERGENCE des trois systèmes.
"""

from __future__ import annotations

import hashlib
import re
import time
from dataclasses import dataclass
from typing import Optional

import numpy as np

from v3.morphogenesis.field import MorphogeneticField, MorphicAttractor
from v3.causal.scm import StructuralCausalModel, CausalResult
from v3.causal.category import Category, Functor


# ─────────────────────────────────────────────────────────────────────────────
# Encodeur Textuel → Vecteur Continu
# ─────────────────────────────────────────────────────────────────────────────

class ConceptEncoder:
    """
    Encode un texte en vecteur continu pour le substrat morphogénétique.

    Méthode : bag-of-chars avec hash stabilisé.
    Simple, déterministe, sans modèle pré-entraîné.
    Le substrat ajoute la sémantique via sa dynamique.
    """

    def __init__(self, dim: int = 256):
        self.dim = dim
        # Projection stable : chaque caractère → direction dans R^dim
        rng = np.random.RandomState(42)
        self._char_vectors = {
            chr(i): rng.randn(dim) for i in range(256)
        }
        # Vecteurs pour les relations causales
        self._relation_vectors = {
            "cause":       rng.randn(dim),
            "effect":      rng.randn(dim),
            "coexist":     rng.randn(dim),
            "contradict":  rng.randn(dim),
            "imply":       rng.randn(dim),
            "precede":     rng.randn(dim),
        }

    def encode(self, text: str) -> np.ndarray:
        """Encode un texte en vecteur de dimension dim."""
        if not text:
            return np.zeros(self.dim)
        vec = np.zeros(self.dim)
        for i, ch in enumerate(text.lower()):
            weight = 1.0 / (1.0 + i * 0.01)  # mots du début = plus importants
            vec += weight * self._char_vectors.get(ch, np.zeros(self.dim))
        norm = np.linalg.norm(vec)
        return vec / (norm + 1e-10)

    def extract_relations(self, text: str) -> list[tuple[str, str, str]]:
        """
        Extrait les relations causales d'un texte.
        Retourne une liste de (cause, relation_type, effect).

        Patterns reconnus :
          "X cause Y", "X provoque Y", "X → Y"
          "X implique Y", "si X alors Y"
          "X précède Y", "X vient avant Y"
        """
        text_l = text.lower()
        relations = []

        # Patterns français + anglais
        causal_patterns = [
            (r"(\w+)\s+cause[s]?\s+(\w+)", "cause"),
            (r"(\w+)\s+provoque[s]?\s+(\w+)", "cause"),
            (r"(\w+)\s+→\s+(\w+)", "cause"),
            (r"si\s+(\w+)\s+alors\s+(\w+)", "cause"),
            (r"(\w+)\s+implique\s+(\w+)", "imply"),
            (r"(\w+)\s+précède\s+(\w+)", "precede"),
            (r"(\w+)\s+precedes?\s+(\w+)", "precede"),
            (r"(\w+)\s+causes?\s+(\w+)", "cause"),
            (r"(\w+)\s+implies?\s+(\w+)", "imply"),
        ]

        for pattern, rel_type in causal_patterns:
            matches = re.findall(pattern, text_l)
            for m in matches:
                if len(m) == 2:
                    relations.append((m[0], rel_type, m[1]))

        return relations


# ─────────────────────────────────────────────────────────────────────────────
# Résultat d'inférence unifié
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class MorphoCausalResult:
    """Résultat de l'intelligence causale morphogénétique."""
    query: str

    # Composante morphogénétique
    morpho_label: str
    morpho_confidence: float
    morpho_attractor_energy: float

    # Composante causale
    causal_effect: float
    causal_path: list[str]
    causal_confounded: bool
    has_causal_structure: bool

    # Composante catégorielle
    categorical_paths: int
    categorical_strength: float
    categorical_relation: str

    # Méta
    convergence: float          # accord entre les 3 systèmes
    latency_ms: float
    paradigm: str = "morphogenetic_causal"


# ─────────────────────────────────────────────────────────────────────────────
# Intelligence Causale Morphogénétique
# ─────────────────────────────────────────────────────────────────────────────

class CausalMorphogeneticIntelligence:
    """
    L'intelligence qui POUSSE, CAUSE et COMPOSE.

    Trois systèmes en symbiose :
    ─────────────────────────────
    1. MorphogeneticField  : mémoire dans la dynamique des champs
    2. StructuralCausalModel : raisonnement causal (do-calcul)
    3. Category            : structure composable des concepts

    Un apprentissage alimente les trois simultanément.
    Une requête consulte les trois et retourne le consensus.

    Ce que cela rend possible :
    ───────────────────────────
    • "Apprendre" = perturber le champ + ajouter une arête causale + un morphisme
    • "Savoir" = retrouver un attracteur stable dans le champ
    • "Raisonner" = do(intervention) sur le SCM
    • "Comprendre" = trouver le chemin morphique dans la catégorie
    • "Imaginer" = contrefactuel sur le SCM + perturbation hypothétique du champ
    """

    def __init__(
        self,
        dim: int = 256,
        field_size: int = 32,
        n_channels: int = 4,
        persist_path: str = ".cmi_substrate",
    ):
        self.dim = dim
        self.encoder = ConceptEncoder(dim=dim)

        # Champ morphogénétique (mémoire physique)
        self.field = MorphogeneticField(
            n_channels=n_channels,
            field_size=field_size,
            persist_path=f"{persist_path}/morpho",
        )

        # Modèle causal structurel (raisonnement causal)
        self.scm = StructuralCausalModel()

        # Catégorie (structure composable)
        self.category = Category("K")

        # Statistiques
        self._n_learns = 0
        self._n_queries = 0
        self._start_time = time.time()

    # ── Apprentissage ─────────────────────────────────────────────────────────

    def learn(self, text: str, label: str = "") -> dict:
        """
        Mémorise un fait dans les trois substrats simultanément.

        1. Encode le texte en vecteur
        2. Morpho  : perturbe le champ → créé un attracteur
        3. Causal  : extrait les relations causales → construit le SCM
        4. Catégorie : ajoute les objets et morphismes
        """
        t0 = time.perf_counter()
        label = label or text[:50]
        vec = self.encoder.encode(text)

        # 1. Morphogénèse : mémoriser dans le champ
        attractor = self.field.learn(vec, label=label, convergence_steps=800)

        # 2. Causalité : extraire les relations causales
        relations = self.encoder.extract_relations(text)
        causal_added = []
        for (cause, rel_type, effect) in relations:
            # SCM
            self.scm.add_node(cause)
            self.scm.add_node(effect)
            self.scm.add_edge(cause, effect, weight=0.8)
            # Catégorie
            self.category.add_morphism(rel_type, cause, effect, weight=0.8, relation_type=rel_type)
            causal_added.append(f"{cause}→{effect}")

        # 3. Catégorie : ajouter le concept lui-même
        self.category.add_object(label, embedding=vec)

        # Lier les concepts du texte entre eux (cooccurrence)
        words = [w for w in re.findall(r'\w+', text.lower()) if len(w) > 3]
        for i in range(len(words) - 1):
            self.category.add_morphism(
                "cooccurs", words[i], words[i + 1],
                weight=0.3, relation_type="coexist",
            )

        self._n_learns += 1
        latency = (time.perf_counter() - t0) * 1000

        return {
            "label": label,
            "attractor_fingerprint": attractor.fingerprint,
            "attractor_energy": round(attractor.energy, 4),
            "causal_relations": causal_added,
            "n_attractors": len(self.field.attractors),
            "n_scm_nodes": len(self.scm.nodes),
            "n_cat_objects": len(self.category.objects),
            "latency_ms": round(latency, 2),
        }

    # ── Requête unifiée ───────────────────────────────────────────────────────

    def query(self, text: str) -> MorphoCausalResult:
        """
        Requête unifiée sur les trois substrats.

        Retourne le consensus des trois systèmes :
        morphogénétique × causal × catégoriel
        """
        t0 = time.perf_counter()
        self._n_queries += 1
        vec = self.encoder.encode(text)

        # 1. Morphogénétique : retrouver l'attracteur le plus proche
        attractor, morpho_conf = self.field.query(vec, n_steps=300)
        morpho_label = attractor.label if attractor else ""
        morpho_energy = attractor.energy if attractor else 0.0

        # 2. Causal : si des mots-clés causal existent dans le SCM
        words = [w for w in re.findall(r'\w+', text.lower()) if len(w) > 3]
        causal_effect = 0.0
        causal_path: list[str] = []
        causal_confounded = False
        has_causal = False

        # Chercher des paires (cause, effect) dans la requête présentes dans le SCM
        for i, w1 in enumerate(words):
            for w2 in words[i + 1:]:
                if w1 in self.scm.nodes and w2 in self.scm.nodes:
                    summary = self.scm.causal_effect_summary(w1, w2)
                    if summary["exists"]:
                        causal_effect = float(summary["direct_effect"])
                        causal_path = summary["path"]
                        causal_confounded = summary["confounded"]
                        has_causal = True
                        break
            if has_causal:
                break

        # 3. Catégoriel : trouver des chemins entre mots du texte dans la catégorie
        cat_paths = 0
        cat_strength = 0.0
        cat_relation = "none"

        for i, w1 in enumerate(words[:3]):
            for w2 in words[i + 1:4]:
                if w1 in self.category.objects and w2 in self.category.objects:
                    result = self.category.reason(w1, w2)
                    if result["related"]:
                        cat_paths += result["n_paths"]
                        cat_strength = max(cat_strength, result["strength"])
                        cat_relation = result["relation"]

        # Convergence : accord entre les 3 systèmes
        signals = [
            morpho_conf,
            min(abs(causal_effect), 1.0) if has_causal else 0.0,
            cat_strength,
        ]
        convergence = float(np.mean([s for s in signals if s > 0]) if any(s > 0 for s in signals) else 0.0)

        latency = (time.perf_counter() - t0) * 1000

        return MorphoCausalResult(
            query=text[:100],
            morpho_label=morpho_label,
            morpho_confidence=round(morpho_conf, 4),
            morpho_attractor_energy=round(morpho_energy, 4),
            causal_effect=round(causal_effect, 4),
            causal_path=causal_path,
            causal_confounded=causal_confounded,
            has_causal_structure=has_causal,
            categorical_paths=cat_paths,
            categorical_strength=round(cat_strength, 4),
            categorical_relation=cat_relation,
            convergence=round(convergence, 4),
            latency_ms=round(latency, 2),
        )

    # ── Intervention causale ──────────────────────────────────────────────────

    def intervene(
        self,
        cause: str,
        cause_value: float,
        effect: str,
    ) -> Optional[CausalResult]:
        """
        do(cause = cause_value) → effet sur `effect`.
        Requête causale pure (niveau 2 de Pearl).
        """
        if cause not in self.scm.nodes or effect not in self.scm.nodes:
            return None
        return self.scm.do(cause, cause_value, effect)

    # ── Contrefactuel ─────────────────────────────────────────────────────────

    def counterfactual(
        self,
        target: str,
        what_happened: dict[str, float],
        what_if: dict[str, float],
    ) -> Optional[CausalResult]:
        """
        "Qu'aurait été `target` si `what_if` au lieu de `what_happened` ?"
        Requête causale de niveau 3.
        """
        if target not in self.scm.nodes:
            return None
        return self.scm.counterfactual(target, what_happened, what_if)

    # ── Raisonnement catégoriel ────────────────────────────────────────────────

    def compose_reasoning(self, concept_a: str, concept_b: str) -> dict:
        """
        Trouve tous les chemins de raisonnement entre deux concepts.
        Un chemin = une chaîne de morphismes = un argument logique.
        """
        return self.category.reason(concept_a, concept_b)

    # ── Statistiques ──────────────────────────────────────────────────────────

    def stats(self) -> dict:
        return {
            "paradigm": "causal_morphogenetic_intelligence_v3",
            "n_learns": self._n_learns,
            "n_queries": self._n_queries,
            "uptime_s": round(time.time() - self._start_time, 1),
            "morphogenetic": self.field.stats(),
            "causal": self.scm.stats(),
            "categorical": self.category.stats(),
            "novelty": {
                "vs_gpt": "GPT prédit tokens. V3 construit une structure causale.",
                "vs_v2":  "V2 stocke des vecteurs. V3 POUSSE des attracteurs.",
                "principle": "Intelligence = Morphogénèse × Causalité × Catégories",
            },
        }
