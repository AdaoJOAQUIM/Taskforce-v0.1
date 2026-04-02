"""ElderPinius standalone runner."""
import asyncio
import sys
from agents.elder_pinius.validator import ElderPiniusValidator


async def main():
    validator = ElderPiniusValidator()
    if len(sys.argv) >= 3:
        task, answer = sys.argv[1], sys.argv[2]
        result = await validator.validate(task, answer)
        print(f"Approved: {result.approved}")
        print(f"Reason: {result.reason}")
        print(f"Flags: {result.flags}")
    else:
        print("Usage: python -m agents.elder_pinius.main '<task>' '<answer>'")


if __name__ == "__main__":
    asyncio.run(main())
