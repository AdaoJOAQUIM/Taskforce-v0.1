"""
AutoGPT-CPU Agent
=================
CPU-optimized autonomous task agent inspired by AutoGPT
(https://github.com/Significant-Gravitas/AutoGPT).

Key differences from original AutoGPT:
  - Uses quantized GGUF models via llama.cpp (no GPU required)
  - Async tool execution with CPU-friendly batching
  - Memory managed via ChromaDB + FAISS (CPU)
  - Integrated with Taskforce's tool registry (OpenClaw)

References:
  - AutoGPT: https://github.com/Significant-Gravitas/AutoGPT
  - ReAct pattern: Yao et al. 2022 (https://arxiv.org/abs/2210.03629)
  - Reflexion: Shinn et al. 2023 (https://arxiv.org/abs/2303.11366)
"""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from typing import Any

from loguru import logger

from agents.base import AgentConfig, AgentStatus, BaseAgent, TaskResult


SYSTEM_PROMPT = """You are AutoGPT-CPU, an autonomous AI agent running on CPU.
You solve tasks step by step using the ReAct framework (Reason → Act → Observe).

Available tools: {tools}

Format each step as JSON:
{{
  "thought": "...",
  "action": "tool_name",
  "action_input": {{...}},
  "observation": null
}}

When you have the final answer:
{{
  "thought": "I now have the answer",
  "action": "finish",
  "action_input": {{"answer": "..."}}
}}
"""


class AutoGPTCPUAgent(BaseAgent):
    """
    Autonomous CPU agent using ReAct loop.
    Supports pluggable tools via OpenClaw action registry.
    """

    def __init__(self, config: AgentConfig | None = None):
        if config is None:
            config = AgentConfig(name="autogpt_cpu", max_iterations=10)
        super().__init__(config)
        self._tools: dict[str, Any] = {}
        self._model: Any = None
        self._memory: Any = None

    def register_tool(self, name: str, fn: Any, description: str = "") -> None:
        self._tools[name] = {"fn": fn, "description": description}

    def _load_model(self) -> None:
        if self._model is not None:
            return
        try:
            from models.registry import ModelRegistry
            self._model = ModelRegistry().load(self.config.model_name)
        except Exception as e:
            logger.warning(f"AutoGPT model load failed: {e}")

    def _load_memory(self) -> None:
        if self._memory is not None:
            return
        try:
            from memory.retrieval.manager import MemoryManager
            self._memory = MemoryManager()
        except Exception as e:
            logger.debug(f"Memory init skipped: {e}")

    def _format_tools(self) -> str:
        if not self._tools:
            return "search, code_exec, web_browse, file_read, finish"
        return ", ".join(
            f"{name}: {info['description']}" for name, info in self._tools.items()
        )

    async def _execute_tool(self, action: str, action_input: dict) -> str:
        """Execute a tool and return its observation."""
        if action == "finish":
            return action_input.get("answer", "Done")

        tool = self._tools.get(action)
        if tool is None:
            return f"[Error] Unknown tool: {action}. Available: {list(self._tools.keys())}"

        try:
            fn = tool["fn"]
            if asyncio.iscoroutinefunction(fn):
                result = await fn(**action_input)
            else:
                result = await asyncio.to_thread(fn, **action_input)
            return str(result)[:2000]
        except Exception as e:
            return f"[Tool Error] {action}: {e}"

    def _parse_step(self, raw: str) -> dict:
        """Parse LLM output as JSON step, with fallback."""
        try:
            # Extract JSON block if wrapped in markdown
            if "```" in raw:
                raw = raw.split("```")[1].strip()
                if raw.startswith("json"):
                    raw = raw[4:].strip()
            return json.loads(raw)
        except json.JSONDecodeError:
            # Heuristic fallback
            return {
                "thought": raw[:200],
                "action": "finish",
                "action_input": {"answer": raw},
            }

    async def run(self, task: str, context: dict[str, Any] | None = None) -> TaskResult:
        self.status = AgentStatus.RUNNING
        self._load_model()
        self._load_memory()

        task_id = str(uuid.uuid4())[:8]
        history: list[dict] = []
        system = SYSTEM_PROMPT.format(tools=self._format_tools())

        logger.info(f"[AutoGPT-CPU] Task: {task[:80]}")

        for i in range(self.config.max_iterations):
            self._iteration = i

            # Build prompt
            messages = [{"role": "system", "content": system}]
            messages.append({"role": "user", "content": f"Task: {task}"})
            for h in history[-6:]:  # Keep last 3 turns in context
                messages.append(h)

            # Generate next step
            if self._model:
                prompt_text = "\n".join(
                    f"{m['role'].upper()}: {m['content']}" for m in messages
                )
                raw = self._model.generate(prompt_text, max_tokens=512, temperature=0.3)
            else:
                # Stub for testing without model
                raw = json.dumps({
                    "thought": f"Analyzing task: {task}",
                    "action": "finish",
                    "action_input": {"answer": f"[CPU] Processed: {task}"},
                })

            step = self._parse_step(raw)
            history.append({"role": "assistant", "content": raw})

            action = step.get("action", "finish")
            action_input = step.get("action_input", {})

            # Execute action
            observation = await self._execute_tool(action, action_input)
            history.append({"role": "user", "content": f"Observation: {observation}"})

            self.remember({"iteration": i, "action": action, "observation": observation[:200]})

            if action == "finish":
                answer = action_input.get("answer", observation)
                self.status = AgentStatus.COMPLETED
                return TaskResult(
                    task_id=task_id,
                    agent_id=self.agent_id,
                    success=True,
                    output=answer,
                    confidence=0.85,
                    reasoning=f"Completed in {i+1} steps",
                )

        # Max iterations reached
        self.status = AgentStatus.COMPLETED
        last_obs = history[-1]["content"] if history else "No result"
        return TaskResult(
            task_id=task_id,
            agent_id=self.agent_id,
            success=True,
            output=last_obs,
            confidence=0.5,
            reasoning=f"Reached max iterations ({self.config.max_iterations})",
        )

    async def step(self, state: dict[str, Any]) -> dict[str, Any]:
        result = await self.run(state.get("task", ""))
        return {**state, "result": result.output}
