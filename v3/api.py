"""
Taskforce V3 — API de Production
==================================
Intelligence Causale Morphogénétique

POST /v3/learn       — mémoriser (morpho + causal + catégoriel)
POST /v3/query       — requête unifiée (3 substrats en consensus)
POST /v3/intervene   — do(X=x) → effet sur Y (causalité pure)
POST /v3/counterfact — contrefactuel (niveau 3 Pearl)
POST /v3/compose     — raisonnement catégoriel (chemin morphique)
GET  /v3/health      — santé du système
GET  /v3/stats       — métriques complètes
"""

from __future__ import annotations

import asyncio
import time
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import uvicorn
from loguru import logger

from v3.intelligence.causal_morphogenetic import CausalMorphogeneticIntelligence


app = FastAPI(
    title="Taskforce V3 — Causal Morphogenetic Intelligence",
    description=(
        "Intelligence qui POUSSE (morphogénèse) + CAUSE (Pearl) + COMPOSE (catégories). "
        "Aucun poids matriciel. Aucun token. Aucun GPU."
    ),
    version="3.0.0",
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

_cmi: CausalMorphogeneticIntelligence | None = None
_start = time.time()
_n_requests = 0


def get_cmi() -> CausalMorphogeneticIntelligence:
    global _cmi
    if _cmi is None:
        _cmi = CausalMorphogeneticIntelligence(
            dim=256, field_size=32, n_channels=4,
            persist_path=".cmi_api",
        )
        logger.info("CausalMorphogeneticIntelligence initialized")
    return _cmi


class LearnReq(BaseModel):
    text: str
    label: str = ""


class QueryReq(BaseModel):
    text: str


class InterveneReq(BaseModel):
    cause: str
    cause_value: float
    effect: str


class CounterfactReq(BaseModel):
    target: str
    what_happened: dict[str, float]
    what_if: dict[str, float]


class ComposeReq(BaseModel):
    concept_a: str
    concept_b: str


@app.get("/v3/health")
async def health():
    cmi = get_cmi()
    s = cmi.stats()
    return {
        "status": "healthy",
        "paradigm": "causal_morphogenetic",
        "uptime_s": round(time.time() - _start, 1),
        "n_attractors": s["morphogenetic"]["n_attractors"],
        "n_causal_nodes": s["causal"]["n_nodes"],
        "n_cat_objects": s["categorical"]["n_objects"],
        "version": "3.0.0",
    }


@app.get("/v3/stats")
async def stats():
    return get_cmi().stats()


@app.post("/v3/learn")
async def learn(req: LearnReq):
    global _n_requests
    _n_requests += 1
    cmi = get_cmi()
    result = await asyncio.to_thread(cmi.learn, req.text, req.label)
    return result


@app.post("/v3/query")
async def query(req: QueryReq):
    global _n_requests
    _n_requests += 1
    cmi = get_cmi()
    result = await asyncio.to_thread(cmi.query, req.text)
    return {
        "query": result.query,
        "morpho_label": result.morpho_label,
        "morpho_confidence": result.morpho_confidence,
        "causal_effect": result.causal_effect,
        "causal_path": result.causal_path,
        "has_causal_structure": result.has_causal_structure,
        "categorical_paths": result.categorical_paths,
        "categorical_relation": result.categorical_relation,
        "convergence": result.convergence,
        "latency_ms": result.latency_ms,
    }


@app.post("/v3/intervene")
async def intervene(req: InterveneReq):
    """do(cause = value) → effet sur `effect`. Causalité niveau 2."""
    cmi = get_cmi()
    result = await asyncio.to_thread(cmi.intervene, req.cause, req.cause_value, req.effect)
    if result is None:
        raise HTTPException(400, f"Variables '{req.cause}' ou '{req.effect}' inconnues du SCM")
    return {
        "type": result.query_type,
        "intervention": result.intervention,
        "target": result.target,
        "causal_effect": result.effect_size,
        "value": result.value,
        "confidence": result.confidence,
        "path": result.causal_path,
        "confounded": result.is_confounded,
    }


@app.post("/v3/counterfact")
async def counterfact(req: CounterfactReq):
    """Contrefactuel niveau 3 de Pearl."""
    cmi = get_cmi()
    result = await asyncio.to_thread(
        cmi.counterfactual, req.target, req.what_happened, req.what_if
    )
    if result is None:
        raise HTTPException(400, f"Variable '{req.target}' inconnue du SCM")
    return {
        "type": "counterfactual",
        "target": result.target,
        "factual_effect": result.value - result.effect_size,
        "counterfactual_effect": result.value,
        "effect_delta": result.effect_size,
        "confidence": result.confidence,
    }


@app.post("/v3/compose")
async def compose(req: ComposeReq):
    """Raisonnement catégoriel : trouver les chemins morphiques entre deux concepts."""
    cmi = get_cmi()
    return cmi.compose_reasoning(req.concept_a, req.concept_b)


def serve(host: str = "0.0.0.0", port: int = 8002, reload: bool = False):
    uvicorn.run("v3.api:app", host=host, port=port, reload=reload, log_level="info")


if __name__ == "__main__":
    serve()
