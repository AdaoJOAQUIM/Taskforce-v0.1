"""GodMod entry point — CLI + HTTP server."""

from __future__ import annotations

import asyncio
import os
from typing import Any

import uvicorn
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from loguru import logger
from pydantic import BaseModel

from agents.autogpt_cpu.agent import AutoGPTCPUAgent
from agents.base import AgentConfig
from agents.elder_pinius.validator import ElderPiniusValidator
from agents.godmod.orchestrator import GodModOrchestrator
from agents.openclaw.agent import OpenClawAgent
from consensus.voting import ConsensusEngine

app = FastAPI(title="GodMod Orchestrator", version="0.1.0")
orchestrator: GodModOrchestrator | None = None


class TaskRequest(BaseModel):
    task: str
    context: dict[str, Any] = {}
    stream: bool = False


def build_orchestrator() -> GodModOrchestrator:
    orc = GodModOrchestrator()

    # Register sub-agents
    orc._register_agent("autogpt_cpu", AutoGPTCPUAgent(AgentConfig(name="autogpt_cpu")))
    orc._register_agent("openclaw", OpenClawAgent(AgentConfig(name="openclaw")))

    # Wire in Elder Pinius and consensus
    orc._elder_pinius = ElderPiniusValidator()
    orc._consensus_engine = ConsensusEngine()

    return orc


@app.on_event("startup")
async def startup():
    global orchestrator
    orchestrator = build_orchestrator()
    logger.info("GodMod orchestrator ready")


@app.get("/health")
async def health():
    return {"status": "ok", "agent": "godmod"}


@app.get("/ready")
async def ready():
    return {"ready": orchestrator is not None}


@app.post("/run")
async def run_task(req: TaskRequest):
    if orchestrator is None:
        return JSONResponse({"error": "not ready"}, status_code=503)
    result = await orchestrator.run(req.task, req.context)
    return {
        "task_id": result.task_id,
        "output": result.output,
        "confidence": result.confidence,
        "success": result.success,
        "reasoning": result.reasoning,
    }


@app.get("/metrics")
async def metrics():
    from prometheus_client import generate_latest, CONTENT_TYPE_LATEST
    from starlette.responses import Response
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


def main(task: str = "", config: str = "", serve: bool = False):
    """CLI entry point."""
    if serve or os.getenv("GODMOD_SERVE"):
        uvicorn.run(
            "agents.godmod.main:app",
            host="0.0.0.0",
            port=int(os.getenv("GODMOD_PORT", "8000")),
            workers=1,
            log_level="info",
        )
    elif task:
        orc = build_orchestrator()
        result = asyncio.run(orc.run(task))
        print(f"\n{'='*60}")
        print(f"Result: {result.output}")
        print(f"Confidence: {result.confidence:.2%}")
        print(f"{'='*60}")
    else:
        import typer
        print("Usage: godmod --task 'your task here'  OR  godmod --serve")


if __name__ == "__main__":
    import sys
    serve_mode = "--serve" in sys.argv
    task_idx = sys.argv.index("--task") if "--task" in sys.argv else -1
    task_str = sys.argv[task_idx + 1] if task_idx >= 0 else ""
    main(task=task_str, serve=serve_mode)
