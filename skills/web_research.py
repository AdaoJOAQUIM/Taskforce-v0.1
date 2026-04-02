"""
Web Research Skill Pack
========================
High-level web research capabilities for agents.

Skills:
  - Deep web search (multi-query + dedup)
  - Webpage summarization
  - Fact extraction
  - Source credibility scoring

CPU Optimization: Pure I/O — no model inference for basic actions.
Optional LLM summarization uses smallest available model.
"""

from __future__ import annotations

import asyncio
from typing import Any

from loguru import logger


class WebResearchSkill:
    """Multi-source web research with optional LLM summarization."""

    def __init__(self, summarize: bool = False, summarizer_model: str = "tinyllama-1.1b-q4"):
        self.summarize = summarize
        self._summarizer: Any = None
        self._summarizer_model = summarizer_model

    def _load_summarizer(self) -> None:
        if not self.summarize or self._summarizer is not None:
            return
        try:
            from models.registry import ModelRegistry
            self._summarizer = ModelRegistry().load(self._summarizer_model)
        except Exception as e:
            logger.debug(f"Summarizer not loaded: {e}")

    async def search_and_summarize(
        self, query: str, max_results: int = 5
    ) -> dict[str, Any]:
        """Search web and optionally summarize results."""
        from agents.openclaw.agent import OpenClawAction

        raw = await OpenClawAction.web_search(query, max_results=max_results)
        if not self.summarize:
            return {"query": query, "results": raw, "summary": None}

        self._load_summarizer()
        summary = None
        if self._summarizer:
            prompt = f"Summarize these search results in 3 bullet points:\n{raw[:1000]}"
            summary = self._summarizer.generate(prompt, max_tokens=200)

        return {"query": query, "results": raw, "summary": summary}

    async def multi_search(self, queries: list[str]) -> list[dict]:
        """Run multiple searches concurrently."""
        tasks = [self.search_and_summarize(q) for q in queries]
        return await asyncio.gather(*tasks)

    async def fetch_and_extract(self, url: str, extract_key: str = "") -> dict:
        """Fetch a URL and extract key information."""
        from agents.openclaw.agent import OpenClawAction
        content = await OpenClawAction.web_fetch(url)
        result = {"url": url, "content": content[:2000]}
        if extract_key and self._summarizer:
            prompt = f"Extract information about '{extract_key}' from:\n{content[:800]}"
            result["extracted"] = self._summarizer.generate(prompt, max_tokens=200)
        return result
