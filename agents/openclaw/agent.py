"""
OpenClaw Agent
==============
Action execution framework for real-world tasks:
  - Web browsing and scraping
  - API calls (REST/GraphQL)
  - OS operations (file, shell)
  - DuckDuckGo search
  - Code execution sandbox

CPU Optimization:
  - All I/O is async (non-blocking CPU)
  - No model inference needed for basic actions
  - Uses httpx async client (efficient connection pooling)

Inspiration:
  - AutoGPT tools: https://github.com/Significant-Gravitas/AutoGPT
  - OpenInterpreter: https://github.com/OpenInterpreter/open-interpreter
  - SuperAGI tools: https://github.com/TransformerOptimus/SuperAGI
"""

from __future__ import annotations

import asyncio
import os
import subprocess
import tempfile
from typing import Any

import httpx
from loguru import logger

from agents.base import AgentConfig, AgentStatus, BaseAgent, TaskResult


class OpenClawAction:
    """Registry of available actions."""

    @staticmethod
    async def web_search(query: str, max_results: int = 5) -> str:
        """DuckDuckGo search (no API key needed)."""
        try:
            from duckduckgo_search import DDGS
            with DDGS() as ddgs:
                results = list(ddgs.text(query, max_results=max_results))
            return "\n".join(
                f"[{i+1}] {r['title']}: {r['body'][:200]}"
                for i, r in enumerate(results)
            )
        except ImportError:
            return f"[Search unavailable] duckduckgo-search not installed. Query: {query}"
        except Exception as e:
            return f"[Search error] {e}"

    @staticmethod
    async def web_fetch(url: str, timeout: int = 15) -> str:
        """Fetch webpage content."""
        try:
            async with httpx.AsyncClient(timeout=timeout, follow_redirects=True) as client:
                resp = await client.get(url, headers={"User-Agent": "TaskforceBot/0.1"})
                resp.raise_for_status()
                text = resp.text
                # Simple HTML stripping
                import re
                text = re.sub(r"<[^>]+>", " ", text)
                text = re.sub(r"\s+", " ", text)
                return text[:3000]
        except Exception as e:
            return f"[Fetch error] {e}"

    @staticmethod
    async def api_call(
        url: str,
        method: str = "GET",
        headers: dict | None = None,
        body: dict | None = None,
        timeout: int = 30,
    ) -> str:
        """Generic HTTP API call."""
        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                fn = getattr(client, method.lower())
                kwargs: dict = {"headers": headers or {}}
                if body:
                    kwargs["json"] = body
                resp = await fn(url, **kwargs)
                return resp.text[:2000]
        except Exception as e:
            return f"[API error] {e}"

    @staticmethod
    async def read_file(path: str, max_chars: int = 5000) -> str:
        """Read a file from disk."""
        try:
            path = os.path.expanduser(path)
            if not os.path.exists(path):
                return f"[File not found] {path}"
            with open(path, "r", encoding="utf-8", errors="replace") as f:
                return f.read(max_chars)
        except Exception as e:
            return f"[File error] {e}"

    @staticmethod
    async def write_file(path: str, content: str) -> str:
        """Write content to a file."""
        try:
            path = os.path.expanduser(path)
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
            with open(path, "w", encoding="utf-8") as f:
                f.write(content)
            return f"[OK] Written {len(content)} chars to {path}"
        except Exception as e:
            return f"[Write error] {e}"

    @staticmethod
    async def run_python(code: str, timeout: int = 30) -> str:
        """Execute Python code in a subprocess sandbox."""
        with tempfile.NamedTemporaryFile(
            suffix=".py", mode="w", delete=False, encoding="utf-8"
        ) as f:
            f.write(code)
            tmp_path = f.name
        try:
            result = await asyncio.wait_for(
                asyncio.to_thread(
                    subprocess.run,
                    ["python3", tmp_path],
                    capture_output=True,
                    text=True,
                    timeout=timeout,
                ),
                timeout=timeout + 2,
            )
            out = result.stdout[-2000:] + (result.stderr[-500:] if result.stderr else "")
            return out or "[No output]"
        except asyncio.TimeoutError:
            return f"[Timeout] Code execution exceeded {timeout}s"
        except Exception as e:
            return f"[Exec error] {e}"
        finally:
            os.unlink(tmp_path)

    @staticmethod
    async def shell(cmd: str, timeout: int = 15) -> str:
        """Run a safe shell command (restricted set)."""
        ALLOWED = ["ls", "pwd", "cat", "echo", "grep", "find", "wc", "head", "tail", "date"]
        parts = cmd.strip().split()
        if not parts or parts[0] not in ALLOWED:
            return f"[Blocked] Only allowed commands: {ALLOWED}"
        try:
            result = await asyncio.to_thread(
                subprocess.run, cmd, shell=True, capture_output=True,
                text=True, timeout=timeout
            )
            return (result.stdout + result.stderr)[:1000]
        except Exception as e:
            return f"[Shell error] {e}"


class OpenClawAgent(BaseAgent):
    """
    OpenClaw — real-world action executor.
    Routes task descriptions to the appropriate action.
    """

    ACTION_MAP = {
        "web_search": OpenClawAction.web_search,
        "web_fetch": OpenClawAction.web_fetch,
        "api_call": OpenClawAction.api_call,
        "read_file": OpenClawAction.read_file,
        "write_file": OpenClawAction.write_file,
        "run_python": OpenClawAction.run_python,
        "shell": OpenClawAction.shell,
    }

    def __init__(self, config: AgentConfig | None = None):
        super().__init__(config or AgentConfig(name="openclaw"))

    async def run(self, task: str, context: dict[str, Any] | None = None) -> TaskResult:
        self.status = AgentStatus.RUNNING
        ctx = context or {}
        action = ctx.get("action", self._infer_action(task))
        params = ctx.get("params", {})

        if not params:
            params = self._extract_params(task, action)

        fn = self.ACTION_MAP.get(action)
        if fn is None:
            fn = OpenClawAction.web_search
            params = {"query": task}

        try:
            result = await fn(**params)
            self.status = AgentStatus.COMPLETED
            return TaskResult(
                task_id="openclaw",
                agent_id=self.agent_id,
                success=True,
                output=result,
                confidence=0.9,
                reasoning=f"Executed action: {action}",
            )
        except Exception as e:
            self.status = AgentStatus.FAILED
            return TaskResult(
                task_id="openclaw",
                agent_id=self.agent_id,
                success=False,
                output=None,
                error=str(e),
            )

    def _infer_action(self, task: str) -> str:
        tl = task.lower()
        if any(w in tl for w in ["search", "find", "look up", "who is", "what is"]):
            return "web_search"
        if any(w in tl for w in ["http://", "https://", "fetch", "browse", "url"]):
            return "web_fetch"
        if any(w in tl for w in ["read file", "open file", "load file"]):
            return "read_file"
        if any(w in tl for w in ["write", "save", "create file"]):
            return "write_file"
        if any(w in tl for w in ["run", "execute", "python", "code"]):
            return "run_python"
        return "web_search"

    def _extract_params(self, task: str, action: str) -> dict:
        if action == "web_search":
            return {"query": task}
        if action == "web_fetch":
            import re
            urls = re.findall(r"https?://\S+", task)
            return {"url": urls[0] if urls else task}
        return {"query": task}

    async def step(self, state: dict[str, Any]) -> dict[str, Any]:
        result = await self.run(state.get("task", ""))
        return {**state, "result": result.output}
