"""AutoGPT-CPU standalone runner."""
import asyncio
import sys
from agents.autogpt_cpu.agent import AutoGPTCPUAgent
from agents.base import AgentConfig


async def main(task: str = "", **kwargs):
    agent = AutoGPTCPUAgent(AgentConfig(name="autogpt_cpu", max_iterations=10))
    if not task:
        task = input("Enter task: ") if sys.stdin.isatty() else "Hello, test task"
    result = await agent.run(task)
    print(f"Output: {result.output}")
    print(f"Confidence: {result.confidence:.2%}")


if __name__ == "__main__":
    task_str = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else ""
    asyncio.run(main(task=task_str))
