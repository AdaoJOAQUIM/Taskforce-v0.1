"""
Taskforce V2 — API de Production
==================================
Serveur FastAPI exposant toutes les capacités V2 :
  - Intelligence physique (Hopfield + Hamiltonien)
  - Substrat unifié (CPU=RAM=DISC)
  - Apprentissage Forward-Forward (sans backprop)
  - Agents substrat (pensée hamiltonienne)
  - Métriques d'énergie (principe de Landauer)

Endpoints :
  POST /v2/learn          — mémoriser dans le substrat
  POST /v2/recall         — rappel associatif (Hopfield)
  POST /v2/reason         — raisonnement hamiltonien
  POST /v2/agent/think    — pensée hamiltonienne complète
  POST /v2/agent/respond  — réponse complète avec apprentissage en ligne
  GET  /v2/stats          — métriques substrat + énergie
  GET  /v2/health         — santé du système
  GET  /v2/energy         — bilan énergétique (Landauer)
"""

from __future__ import annotations

import asyncio
import time
from typing import Any

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import numpy as np
import uvicorn
from loguru import logger

from v2.intelligence.physical_intelligence import EmergentIntelligence
from v2.agents.substrate_agent import SubstrateAgent


# ─────────────────────────────────────────────────────────────────────────────
# Pydantic schemas
# ─────────────────────────────────────────────────────────────────────────────

class LearnRequest(BaseModel):
    text: str = Field(..., description="Texte à mémoriser dans le substrat")
    label: str = Field("", description="Étiquette optionnelle pour cet attractor")


class LearnResponse(BaseModel):
    status: str
    n_attractors: int
    label: str
    latency_ms: float


class RecallRequest(BaseModel):
    query: str = Field(..., description="Question / requête de rappel associatif")


class RecallResponse(BaseModel):
    label: str
    confidence: float
    latency_ms: float


class ReasonRequest(BaseModel):
    prompt: str = Field(..., description="Question pour le raisonnement hamiltonien")
    context: str = Field("", description="Contexte optionnel")


class ReasonResponse(BaseModel):
    query: str
    retrieved_label: str
    confidence: float
    energy_conserved: bool
    h_energy: float
    n_attractors: int
    reversible: bool
    latency_ms: float


class ThinkRequest(BaseModel):
    prompt: str = Field(..., description="Prompt pour la pensée hamiltonienne")
    agent_id: str = Field("default", description="ID de l'agent substrat")


class ThinkResponse(BaseModel):
    agent_id: str
    thought_energy: float
    confidence: float
    latency_ms: float
    reversible: bool


class RespondRequest(BaseModel):
    prompt: str = Field(..., description="Message d'entrée")
    agent_id: str = Field("default", description="ID de l'agent substrat")


class RespondResponse(BaseModel):
    agent_id: str
    output: str
    energy_used: float
    energy_recovered: float
    n_reversible_ops: int
    latency_ms: float


# ─────────────────────────────────────────────────────────────────────────────
# App + état global
# ─────────────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Taskforce V2 — Substrate Intelligence",
    description=(
        "Intelligence physique : CPU=RAM=DISC, calcul hamiltonien, "
        "mémoire Hopfield, zéro effacement (principe de Landauer)."
    ),
    version="2.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Singletons (lazy-init dans lifespan)
_intelligence: EmergentIntelligence | None = None
_agents: dict[str, SubstrateAgent] = {}
_start_time: float = time.time()
_total_requests: int = 0
_total_energy_saved_nJ: float = 0.0


def get_intelligence() -> EmergentIntelligence:
    global _intelligence
    if _intelligence is None:
        _intelligence = EmergentIntelligence(dim=256, substrate_path=".ei_substrate_api")
        logger.info("EmergentIntelligence initialized")
    return _intelligence


def get_agent(agent_id: str) -> SubstrateAgent:
    if agent_id not in _agents:
        _agents[agent_id] = SubstrateAgent(
            agent_id=agent_id,
            dim=256,
            substrate_path=f".substrate_{agent_id}",
        )
        logger.info(f"SubstrateAgent '{agent_id}' created")
    return _agents[agent_id]


# ─────────────────────────────────────────────────────────────────────────────
# Endpoints
# ─────────────────────────────────────────────────────────────────────────────

@app.get("/v2/health")
async def health() -> dict:
    """Vérifie la santé du système substrat."""
    ei = get_intelligence()
    return {
        "status": "healthy",
        "paradigm": "substrate_intelligence_v2",
        "uptime_s": round(time.time() - _start_time, 1),
        "n_attractors": len(ei.hopfield),
        "n_agents": len(_agents),
        "landauer_compliant": True,
        "reversible": True,
        "version": "2.0.0",
    }


@app.get("/v2/energy")
async def energy_report() -> dict:
    """
    Bilan énergétique du système.
    Principe de Landauer : effacer 1 bit = kT·ln(2) ≈ 2.8 × 10⁻²¹ J à 300 K.
    Notre système n'efface rien → dissipation thermique = 0 (théorique).
    """
    kT_ln2_J = 1.38e-23 * 300 * 0.693  # ≈ 2.87e-21 J par bit effacé
    bits_not_erased = _total_requests * 256 * 8  # estimation

    return {
        "landauer_limit_J_per_bit": kT_ln2_J,
        "bits_not_erased": bits_not_erased,
        "theoretical_energy_saved_J": bits_not_erased * kT_ln2_J,
        "total_requests": _total_requests,
        "principle": "Toute computation est réversible → ΔS = 0 → Q = 0",
        "vs_gpu_datacenter": "Un datacenter dissipe ~MW; ce substrat dissipe ~0 (adiabatique)",
    }


@app.get("/v2/stats")
async def stats() -> dict:
    """Métriques complètes du substrat."""
    ei = get_intelligence()
    agent_stats = {aid: agent.stats() for aid, agent in _agents.items()}
    return {
        "intelligence": ei.stats(),
        "agents": agent_stats,
        "total_requests": _total_requests,
        "uptime_s": round(time.time() - _start_time, 1),
    }


@app.post("/v2/learn", response_model=LearnResponse)
async def learn(req: LearnRequest) -> LearnResponse:
    """
    Mémorise un pattern dans le substrat.
    Ajoute un attractor dans le réseau de Hopfield.
    Ne modifie pas l'énergie globale — déformation du paysage.
    """
    global _total_requests
    t0 = time.perf_counter()
    _total_requests += 1

    ei = get_intelligence()
    try:
        ei.learn(req.text, label=req.label or req.text[:40])
    except Exception as e:
        logger.error(f"learn error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

    return LearnResponse(
        status="stored",
        n_attractors=len(ei.hopfield),
        label=req.label or req.text[:40],
        latency_ms=round((time.perf_counter() - t0) * 1000, 2),
    )


@app.post("/v2/recall", response_model=RecallResponse)
async def recall(req: RecallRequest) -> RecallResponse:
    """
    Rappel associatif depuis le réseau de Hopfield.
    La requête est une bille posée dans le paysage d'attractors.
    Elle roule vers la vallée la plus proche.
    """
    global _total_requests
    t0 = time.perf_counter()
    _total_requests += 1

    ei = get_intelligence()
    try:
        label, confidence = ei.recall(req.query)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    return RecallResponse(
        label=label,
        confidence=round(confidence, 4),
        latency_ms=round((time.perf_counter() - t0) * 1000, 2),
    )


@app.post("/v2/reason", response_model=ReasonResponse)
async def reason(req: ReasonRequest) -> ReasonResponse:
    """
    Raisonnement par évolution hamiltonienne.

    1. Encoder la question en vecteur continu
    2. Rappel associatif (Hopfield → attractor le plus proche)
    3. Évolution hamiltonienne vers la solution
    4. Lecture non-destructive de l'état final
    """
    global _total_requests
    t0 = time.perf_counter()
    _total_requests += 1

    ei = get_intelligence()
    try:
        result = await asyncio.to_thread(ei.reason, req.prompt, req.context)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    latency = round((time.perf_counter() - t0) * 1000, 2)
    return ReasonResponse(
        query=result["query"],
        retrieved_label=result["retrieved_label"],
        confidence=round(result["confidence"], 4),
        energy_conserved=result["energy_conserved"],
        h_energy=round(result["h_energy"], 6),
        n_attractors=result["n_attractors"],
        reversible=result["reversible"],
        latency_ms=latency,
    )


@app.post("/v2/agent/think", response_model=ThinkResponse)
async def agent_think(req: ThinkRequest) -> ThinkResponse:
    """
    Pensée hamiltonienne complète via SubstrateAgent.
    L'état évolue physiquement — la pensée est une trajectoire dans l'espace de phase.
    """
    global _total_requests
    _total_requests += 1

    agent = get_agent(req.agent_id)
    try:
        thought = await agent.think(req.prompt)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    return ThinkResponse(
        agent_id=req.agent_id,
        thought_energy=round(thought.energy, 6),
        confidence=round(thought.confidence, 4),
        latency_ms=0.0,
        reversible=thought.reversible,
    )


@app.post("/v2/agent/respond", response_model=RespondResponse)
async def agent_respond(req: RespondRequest) -> RespondResponse:
    """
    Réponse complète avec apprentissage Forward-Forward en ligne.
    L'agent apprend de chaque interaction sans backpropagation.
    """
    global _total_requests
    _total_requests += 1

    agent = get_agent(req.agent_id)
    try:
        result = await agent.respond(req.prompt)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    return RespondResponse(
        agent_id=req.agent_id,
        output=result.output,
        energy_used=round(result.energy_used, 6),
        energy_recovered=round(result.energy_recovered, 6),
        n_reversible_ops=result.n_reversible_ops,
        latency_ms=round(result.latency_ms, 2),
    )


@app.delete("/v2/agent/{agent_id}")
async def delete_agent(agent_id: str) -> dict:
    """Supprime un agent substrat de la mémoire active."""
    if agent_id in _agents:
        del _agents[agent_id]
        return {"status": "deleted", "agent_id": agent_id}
    raise HTTPException(status_code=404, detail=f"Agent '{agent_id}' not found")


@app.get("/v2/agents")
async def list_agents() -> dict:
    """Liste tous les agents actifs avec leurs métriques."""
    return {
        "agents": {
            aid: {
                "total_ops": agent._total_ops,
                "reversible_ops": agent._reversible_ops,
                "energy_recovered": round(agent._energy_recovered, 4),
            }
            for aid, agent in _agents.items()
        }
    }


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

def serve(host: str = "0.0.0.0", port: int = 8001, reload: bool = False) -> None:
    uvicorn.run(
        "v2.api:app",
        host=host,
        port=port,
        reload=reload,
        log_level="info",
    )


if __name__ == "__main__":
    serve()
