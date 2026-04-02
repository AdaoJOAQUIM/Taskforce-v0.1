"""Meta-Explorer entry point."""
import asyncio
import sys
from agents.meta_explorer.explorer import MetaExplorerAgent


async def main(**kwargs):
    daemon = "--daemon" in sys.argv
    explorer = MetaExplorerAgent()

    if daemon:
        await explorer.run_daemon(interval_seconds=3600)
    else:
        ideas = await explorer.run_exploration_cycle()
        print(explorer.report())


if __name__ == "__main__":
    asyncio.run(main())
