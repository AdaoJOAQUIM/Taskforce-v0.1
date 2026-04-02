"""
Code Execution Skill Pack
==========================
Safe code generation and execution for agents.

Skills:
  - Generate Python code from description
  - Execute in sandbox
  - Debug and fix errors
  - Create files and scripts

CPU Optimization: Code generation via smallest GGUF model.
"""

from __future__ import annotations

import asyncio
from typing import Any

from loguru import logger


class CodeSkill:
    """Code generation and execution skill pack."""

    def __init__(self, model_name: str = "deepseek-coder-6.7b-q4"):
        self._model: Any = None
        self._model_name = model_name

    def _load(self) -> None:
        if self._model is not None:
            return
        try:
            from models.registry import ModelRegistry
            self._model = ModelRegistry().load(self._model_name)
        except Exception as e:
            logger.debug(f"Code model not loaded: {e}")

    async def generate_code(self, description: str, language: str = "python") -> str:
        """Generate code from a description."""
        self._load()
        if self._model is None:
            return f"# Generated {language} code\n# TODO: {description}\npass"

        prompt = (
            f"Write {language} code that: {description}\n"
            f"Output only the code, no explanation.\n"
            f"```{language}\n"
        )
        code = self._model.generate(prompt, max_tokens=512, stop=["```"])
        return code.strip()

    async def run_code(self, code: str) -> str:
        """Execute Python code safely."""
        from agents.openclaw.agent import OpenClawAction
        return await OpenClawAction.run_python(code)

    async def generate_and_run(self, description: str) -> dict:
        """Generate code from description, run it, return result."""
        code = await self.generate_code(description)
        output = await self.run_code(code)
        return {"code": code, "output": output, "description": description}
