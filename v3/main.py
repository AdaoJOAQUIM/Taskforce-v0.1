"""
Taskforce V3 — CLI
===================
Intelligence Causale Morphogénétique.

Usage :
  python -m v3.main serve
  python -m v3.main learn "La pluie cause les inondations"
  python -m v3.main query "les inondations viennent de quoi ?"
  python -m v3.main intervene --cause pluie --value 0 --effect inondation
  python -m v3.main demo
"""

from __future__ import annotations

import asyncio
import json
import time

import typer
import numpy as np

app_cli = typer.Typer(name="taskforce-v3", add_completion=False,
                      help="Taskforce V3 — Causal Morphogenetic Intelligence")


def _get_cmi(path=".cmi_cli"):
    from v3.intelligence.causal_morphogenetic import CausalMorphogeneticIntelligence
    return CausalMorphogeneticIntelligence(
        dim=256, field_size=32, n_channels=4, persist_path=path
    )


@app_cli.command()
def serve(host: str = "0.0.0.0", port: int = 8002, reload: bool = False):
    """Démarre le serveur FastAPI V3 (port 8002)."""
    typer.echo("Taskforce V3 — Causal Morphogenetic Intelligence API")
    from v3.api import serve as api_serve
    api_serve(host=host, port=port, reload=reload)


@app_cli.command()
def learn(
    text: str = typer.Argument(...),
    label: str = typer.Option(""),
    path: str = typer.Option(".cmi_cli"),
):
    """Mémorise un fait dans les 3 substrats."""
    cmi = _get_cmi(path)
    result = cmi.learn(text, label=label)
    typer.echo(f"Learned '{result['label']}'")
    typer.echo(f"  Morpho attractor : {result['attractor_fingerprint']} (E={result['attractor_energy']})")
    typer.echo(f"  Causal relations : {result['causal_relations'] or 'none detected'}")
    typer.echo(f"  N attractors     : {result['n_attractors']}")
    typer.echo(f"  N causal nodes   : {result['n_scm_nodes']}")
    typer.echo(f"  N cat objects    : {result['n_cat_objects']}")
    typer.echo(f"  Latency          : {result['latency_ms']:.1f}ms")


@app_cli.command()
def query(
    text: str = typer.Argument(...),
    path: str = typer.Option(".cmi_cli"),
):
    """Requête unifiée sur les 3 substrats."""
    cmi = _get_cmi(path)
    r = cmi.query(text)
    typer.echo(f"\nQuery: '{r.query}'")
    typer.echo(f"  [Morpho]     label={r.morpho_label!r}, conf={r.morpho_confidence:.1%}")
    typer.echo(f"  [Causal]     effect={r.causal_effect:.3f}, path={r.causal_path}")
    typer.echo(f"  [Category]   relation={r.categorical_relation}, strength={r.categorical_strength:.3f}")
    typer.echo(f"  [Consensus]  convergence={r.convergence:.3f}")
    typer.echo(f"  Latency: {r.latency_ms:.1f}ms")


@app_cli.command()
def intervene(
    cause: str = typer.Option(...),
    value: float = typer.Option(...),
    effect: str = typer.Option(...),
    path: str = typer.Option(".cmi_cli"),
):
    """do(cause=value) → mesure l'effet causal sur `effect`."""
    cmi = _get_cmi(path)
    result = cmi.intervene(cause, value, effect)
    if result is None:
        typer.echo(f"Variables inconnues. Apprenez d'abord les relations causales.")
        return
    typer.echo(f"\nIntervention : do({cause}={value})")
    typer.echo(f"  Effet sur '{effect}' : {result.effect_size:.4f}")
    typer.echo(f"  Valeur absolue     : {result.value:.4f}")
    typer.echo(f"  Confiance          : {result.confidence:.1%}")
    typer.echo(f"  Chemin causal      : {' → '.join(result.causal_path)}")
    typer.echo(f"  Confondeurs        : {result.is_confounded}")


@app_cli.command()
def demo(path: str = typer.Option(".cmi_demo")):
    """Démonstration complète du paradigme V3."""
    typer.echo("\n" + "=" * 65)
    typer.echo("TASKFORCE V3 — Causal Morphogenetic Intelligence Demo")
    typer.echo("=" * 65)
    typer.echo("Paradigme : Intelligence qui POUSSE × CAUSE × COMPOSE")
    typer.echo("-" * 65)

    cmi = _get_cmi(path)

    typer.echo("\n[1/4] Apprentissage dans les 3 substrats...")
    facts = [
        ("La pluie cause les inondations", "pluie_inondation"),
        ("Le soleil implique la chaleur", "soleil_chaleur"),
        ("L'apprentissage précède la compétence", "apprentissage_competence"),
        ("La morphogénèse génère des patterns complexes depuis des règles locales", "morphogenese"),
        ("La causalité diffère de la corrélation", "causalite_correlation"),
        ("Les catégories composent les raisonnements", "categorie_raisonnement"),
    ]
    for text, label in facts:
        r = cmi.learn(text, label=label)
        typer.echo(f"  + {label!r} | attractor={r['attractor_fingerprint']} | causal={r['causal_relations']}")

    typer.echo(f"\n  Total attracteurs : {len(cmi.field.attractors)}")
    typer.echo(f"  Nœuds SCM        : {len(cmi.scm.nodes)}")
    typer.echo(f"  Objets catégoriel: {len(cmi.category.objects)}")

    typer.echo("\n[2/4] Requêtes unifiées...")
    queries = [
        "Que cause la pluie ?",
        "Qu'est-ce que la morphogénèse ?",
        "Causalité et corrélation",
    ]
    for q in queries:
        r = cmi.query(q)
        typer.echo(f"  Q: {q!r}")
        typer.echo(f"     Morpho: {r.morpho_label!r} ({r.morpho_confidence:.0%})")
        typer.echo(f"     Causal: effect={r.causal_effect:.3f}, path={r.causal_path}")
        typer.echo(f"     Conv.: {r.convergence:.3f}\n")

    typer.echo("[3/4] Intervention causale (do-opérateur)...")
    result = cmi.intervene("pluie", 1.0, "inondations")
    if result:
        typer.echo(f"  do(pluie=1) → inondations : {result.effect_size:.4f}")
        typer.echo(f"  Confiance : {result.confidence:.1%}")
    else:
        typer.echo("  (Variables pas encore dans le SCM — apprendre plus de faits)")

    typer.echo("\n[4/4] Raisonnement catégoriel (composition)...")
    r_cat = cmi.compose_reasoning("apprentissage", "competence")
    typer.echo(f"  apprentissage → compétence : {r_cat}")

    typer.echo("\n" + "=" * 65)
    typer.echo("Aucun poids. Aucun token. Aucun GPU.")
    typer.echo("La mémoire POUSSE. Le raisonnement CAUSE. La structure COMPOSE.")
    typer.echo("=" * 65)


@app_cli.command()
def stats(path: str = typer.Option(".cmi_cli"), json_out: bool = typer.Option(False, "--json")):
    """Métriques des 3 substrats."""
    cmi = _get_cmi(path)
    s = cmi.stats()
    if json_out:
        typer.echo(json.dumps(s, indent=2, default=str))
    else:
        typer.echo(f"Morpho  : {s['morphogenetic']['n_attractors']} attracteurs")
        typer.echo(f"Causal  : {s['causal']['n_nodes']} nœuds, {s['causal']['n_edges']} arêtes")
        typer.echo(f"Category: {s['categorical']['n_objects']} objets, {s['categorical']['n_morphisms']} morphismes")


if __name__ == "__main__":
    app_cli()
