"""OpenClaw standalone runner."""
import asyncio
import sys
from agents.openclaw.agent import OpenClawAgent
from agents.base import AgentConfig


async def main(task: str = "", **kwargs):
    agent = OpenClawAgent()
    if not task:
        task = " ".join(sys.argv[1:]) or "search for latest AI news"
    result = await agent.run(task)
    print(result.output)


if __name__ == "__main__":
    asyncio.run(main(" ".join(sys.argv[1:])))
