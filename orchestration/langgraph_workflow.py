"""
LangGraph CPU Workflow
=======================
Stateful agentic workflow using LangGraph with CPU-optimized agents.

Workflow DAG:
  START → decompose → [parallel: autogpt, openclaw] → consensus
        → elder_pinius → self_learning_collect → END

CPU Optimization:
  - Async node execution
  - Shared state object (minimal copies)
  - Early exit on high-confidence answers

References:
  - LangGraph: https://github.com/langchain-ai/langgraph
  - "Cognitive Architectures for Language Agents": Sumers et al. 2023
    https://arxiv.org/abs/2309.02427
"""

from __future__ import annotations

import asyncio
from typing import Any, TypedDict

from loguru import logger


class WorkflowState(TypedDict):
    task: str
    context: dict
    subtasks: list
    agent_results: list
    consensus_result: str
    confidence: float
    validated: bool
    elder_reason: str
    final_answer: str
    iteration: int


def build_taskforce_graph():
    """
    Build the LangGraph workflow for Taskforce.
    Returns a compiled StateGraph ready for execution.
    """
    try:
        from langgraph.graph import StateGraph, END
    except ImportError:
        logger.warning("langgraph not installed. Run: pip install langgraph")
        return None

    from agents.autogpt_cpu.agent import AutoGPTCPUAgent
    from agents.openclaw.agent import OpenClawAgent
    from agents.elder_pinius.validator import ElderPiniusValidator
    from consensus.voting import ConsensusEngine

    autogpt = AutoGPTCPUAgent()
    openclaw = OpenClawAgent()
    validator = ElderPiniusValidator()
    consensus = ConsensusEngine()

    # ── Node definitions ────────────────────────────────────────────────────
    async def node_decompose(state: WorkflowState) -> WorkflowState:
        """Break task into parallel workstreams."""
        task = state["task"]
        logger.info(f"[Graph] decompose: {task[:60]}")
        # Simple decomposition: parallel research + reasoning
        state["subtasks"] = [
            {"id": "research", "task": f"Research: {task}", "agent": "openclaw"},
            {"id": "reason", "task": f"Analyze and reason about: {task}", "agent": "autogpt"},
        ]
        return state

    async def node_autogpt(state: WorkflowState) -> WorkflowState:
        """Run AutoGPT-CPU agent."""
        task = next(
            (s["task"] for s in state.get("subtasks", []) if s.get("agent") == "autogpt"),
            state["task"],
        )
        result = await autogpt.run(task, state.get("context"))
        results = list(state.get("agent_results", []))
        results.append(result)
        state["agent_results"] = results
        return state

    async def node_openclaw(state: WorkflowState) -> WorkflowState:
        """Run OpenClaw action agent."""
        task = next(
            (s["task"] for s in state.get("subtasks", []) if s.get("agent") == "openclaw"),
            state["task"],
        )
        result = await openclaw.run(task, state.get("context"))
        results = list(state.get("agent_results", []))
        results.append(result)
        state["agent_results"] = results
        return state

    async def node_consensus(state: WorkflowState) -> WorkflowState:
        """Aggregate agent results via voting."""
        agent_results = state.get("agent_results", [])
        if not agent_results:
            state["consensus_result"] = "No results"
            state["confidence"] = 0.0
            return state
        result = await consensus.vote(agent_results)
        state["consensus_result"] = result.answer
        state["confidence"] = result.confidence
        logger.info(f"[Graph] consensus confidence: {result.confidence:.1%}")
        return state

    async def node_elder_pinius(state: WorkflowState) -> WorkflowState:
        """Validate via ElderPinius."""
        validation = await validator.validate(
            task=state["task"],
            answer=state["consensus_result"],
            confidence=state.get("confidence", 0.5),
        )
        state["validated"] = validation.approved
        state["elder_reason"] = validation.reason
        if validation.approved:
            state["final_answer"] = validation.revised_answer or state["consensus_result"]
        else:
            state["final_answer"] = f"[Rejected] {validation.reason}"
        return state

    def should_retry(state: WorkflowState) -> str:
        """Conditional edge: retry if validation failed and iterations < 3."""
        if not state.get("validated") and state.get("iteration", 0) < 2:
            state["iteration"] = state.get("iteration", 0) + 1
            return "retry"
        return "done"

    # ── Build graph ─────────────────────────────────────────────────────────
    graph = StateGraph(WorkflowState)

    graph.add_node("decompose", node_decompose)
    graph.add_node("autogpt", node_autogpt)
    graph.add_node("openclaw", node_openclaw)
    graph.add_node("consensus", node_consensus)
    graph.add_node("elder_pinius", node_elder_pinius)

    graph.set_entry_point("decompose")
    graph.add_edge("decompose", "autogpt")
    graph.add_edge("decompose", "openclaw")
    graph.add_edge("autogpt", "consensus")
    graph.add_edge("openclaw", "consensus")
    graph.add_edge("consensus", "elder_pinius")
    graph.add_conditional_edges(
        "elder_pinius",
        should_retry,
        {"retry": "decompose", "done": END},
    )

    return graph.compile()


async def run_workflow(task: str, context: dict | None = None) -> dict:
    """Execute the full Taskforce workflow for a given task."""
    graph = build_taskforce_graph()
    if graph is None:
        return {"error": "langgraph not available", "task": task}

    initial_state: WorkflowState = {
        "task": task,
        "context": context or {},
        "subtasks": [],
        "agent_results": [],
        "consensus_result": "",
        "confidence": 0.0,
        "validated": False,
        "elder_reason": "",
        "final_answer": "",
        "iteration": 0,
    }

    final_state = await graph.ainvoke(initial_state)
    return {
        "answer": final_state.get("final_answer", ""),
        "confidence": final_state.get("confidence", 0.0),
        "validated": final_state.get("validated", False),
        "elder_reason": final_state.get("elder_reason", ""),
    }
