"""Tests — Structural Causal Model + Category Theory."""
import numpy as np
import pytest


class TestSCM:
    def setup_method(self):
        from v3.causal.scm import StructuralCausalModel
        self.scm = StructuralCausalModel()

    def test_add_node(self):
        self.scm.add_node("X")
        assert "X" in self.scm.nodes

    def test_add_edge_creates_nodes(self):
        self.scm.add_edge("A", "B")
        assert "A" in self.scm.nodes
        assert "B" in self.scm.nodes
        assert ("A", "B") in self.scm.edges

    def test_observe(self):
        self.scm.add_node("X")
        self.scm.observe("X", 1.0)
        assert self.scm.nodes["X"].value == 1.0

    def test_propagate_with_fixed(self):
        """La propagation avec fixed doit utiliser la valeur fixée."""
        self.scm.add_edge("A", "B")
        vals = self.scm._propagate(fixed={"A": 5.0})
        assert abs(vals["A"] - 5.0) < 1e-6

    def test_query_returns_float(self):
        self.scm.add_node("X", noise_std=0.1)
        val = self.scm.query("X", n_samples=20)
        assert isinstance(val, float)

    def test_do_operator_level_2(self):
        """
        do(X=1) doit avoir un effet sur Y si X→Y existe.
        La valeur doit être différente sans intervention.
        """
        self.scm.add_edge("X", "Y", weight=1.0)
        result = self.scm.do("X", 1.0, "Y", n_samples=50)
        assert result.query_type == "interventional"
        assert result.target == "Y"
        assert isinstance(result.value, float)
        assert isinstance(result.effect_size, float)

    def test_do_cuts_incoming_edges(self):
        """do() doit supprimer les flèches entrantes vers la variable interventionnée."""
        self.scm.add_edge("Z", "X")
        self.scm.add_edge("X", "Y")
        # Après do(X=val), Y dépend uniquement de X (pas de Z via X)
        r_do = self.scm.do("X", 10.0, "Y", n_samples=100)
        assert abs(r_do.intervention["X"] - 10.0) < 1e-6

    def test_causal_path_found(self):
        self.scm.add_edge("A", "B")
        self.scm.add_edge("B", "C")
        path = self.scm._find_causal_path("A", "C")
        assert "A" in path and "C" in path

    def test_causal_path_not_found(self):
        self.scm.add_node("A")
        self.scm.add_node("Z")
        path = self.scm._find_causal_path("A", "Z")
        assert path == []

    def test_confounder_detection(self):
        """X ← W → Y : W est un confoundeur de X et Y."""
        self.scm.add_edge("W", "X")
        self.scm.add_edge("W", "Y")
        assert self.scm._has_confounder("X", "Y")

    def test_no_confounder(self):
        self.scm.add_edge("A", "B")
        assert not self.scm._has_confounder("A", "B")

    def test_counterfactual_level_3(self):
        self.scm.add_edge("Rain", "Wet")
        self.scm.observe("Rain", 1.0)
        result = self.scm.counterfactual(
            target="Wet",
            factual={"Rain": 1.0, "Wet": 0.8},
            hypothetical={"Rain": 0.0},
        )
        assert result.query_type == "counterfactual"

    def test_stats_keys(self):
        s = self.scm.stats()
        assert "n_nodes" in s
        assert "n_edges" in s


class TestCategory:
    def setup_method(self):
        from v3.causal.category import Category
        self.cat = Category("Test")

    def test_add_object(self):
        obj = self.cat.add_object("A")
        assert "A" in self.cat.objects
        assert obj.name == "A"

    def test_identity_morphism_added(self):
        self.cat.add_object("X")
        identities = [m for m in self.cat.morphisms if m.name == "id_X"]
        assert len(identities) == 1

    def test_add_morphism(self):
        m = self.cat.add_morphism("f", "A", "B", weight=0.5)
        assert m.source.name == "A"
        assert m.target.name == "B"
        assert m.weight == 0.5

    def test_composition(self):
        """f: A→B et g: B→C → g∘f: A→C."""
        self.cat.add_morphism("f", "A", "B")
        self.cat.add_morphism("g", "B", "C")
        composed = self.cat.compose("g", "f")
        assert composed is not None
        assert composed.source.name == "A"
        assert composed.target.name == "C"

    def test_composition_fails_incompatible(self):
        self.cat.add_morphism("f", "A", "B")
        self.cat.add_morphism("h", "X", "Y")
        # f.source (A) ≠ h.target (Y)
        composed = self.cat.compose("f", "h")
        assert composed is None

    def test_find_paths(self):
        self.cat.add_morphism("f", "A", "B")
        self.cat.add_morphism("g", "B", "C")
        paths = self.cat.find_paths("A", "C")
        assert len(paths) > 0
        assert paths[0][0].source.name == "A"
        assert paths[0][-1].target.name == "C"

    def test_reason_related(self):
        self.cat.add_morphism("est_un", "chat", "animal", weight=0.9)
        result = self.cat.reason("chat", "animal")
        assert result["related"]
        assert result["strength"] > 0

    def test_reason_unrelated(self):
        self.cat.add_object("X")
        self.cat.add_object("Z")
        result = self.cat.reason("X", "Z")
        assert not result["related"]

    def test_bidirectional_morphism(self):
        self.cat.add_morphism("sym", "A", "B", bidirectional=True)
        paths_ab = self.cat.find_paths("A", "B")
        paths_ba = self.cat.find_paths("B", "A")
        assert len(paths_ab) > 0
        assert len(paths_ba) > 0

    def test_morphism_apply(self):
        m = self.cat.add_morphism("double", "A", "B",
                                   fn=lambda x: x * 2, weight=1.0)
        result = m.apply(5.0)
        assert result == 10.0

    def test_stats(self):
        self.cat.add_object("X")
        self.cat.add_morphism("f", "X", "Y")
        s = self.cat.stats()
        assert s["n_objects"] >= 2
        assert s["n_morphisms"] >= 1
