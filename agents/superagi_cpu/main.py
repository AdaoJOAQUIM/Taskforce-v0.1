"""SuperAGI-CPU standalone runner."""
import asyncio
from agents.superagi_cpu.coordinator import SuperAGICPUCoordinator
from agents.autogpt_cpu.agent import AutoGPTCPUAgent
from agents.openclaw.agent import OpenClawAgent
from agents.base import AgentConfig


async def main(**kwargs):
    coord = SuperAGICPUCoordinator()
    coord.register_agent("autogpt", AutoGPTCPUAgent(), cpu_budget=2.0)
    coord.register_agent("openclaw", OpenClawAgent(), cpu_budget=1.0)

    result = await coord.run_agent("autogpt", "What is the meaning of 42?")
    print(result.output)
    print(coord.status())


if __name__ == "__main__":
    asyncio.run(main())
