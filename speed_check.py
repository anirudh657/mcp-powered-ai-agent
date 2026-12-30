"""
SPEED CHECK: does this PC run MCP tool calls in parallel?

It runs two tests and prints the answer:
  1. MCP itself: a test tool that takes exactly 1 second, called 3 times.
     Parallel = about 1 s.  One by one = about 3 s.
  2. The weather tool (uses the internet): 3 cities, one by one and in parallel.

Run:   .\\.venv\\Scripts\\python.exe speed_check.py
You can delete this file afterwards; the agent does not need it.
"""

import asyncio
import sys
import tempfile
import time
from contextlib import AsyncExitStack
from pathlib import Path

from mcp import Client, StdioServerParameters

import chat

TEST_SERVER = '''
import time
from mcp.server.mcpserver import MCPServer

mcp = MCPServer("speed-test")

@mcp.tool()
def wait_one_second(n: int) -> str:
    time.sleep(1)
    return f"done {n}"

if __name__ == "__main__":
    mcp.run()
'''

CITIES = ["Delhi", "Mumbai", "Pune"]


async def compare(label, call):
    """Time 3 calls one by one, then 3 calls at the same time."""
    started = time.perf_counter()
    for i in range(3):
        await call(i)
    one_by_one = time.perf_counter() - started

    started = time.perf_counter()
    await asyncio.gather(*(call(i) for i in range(3)))
    parallel = time.perf_counter() - started

    verdict = "PARALLEL works" if parallel < one_by_one * 0.6 else "NOT parallel"
    print(f"{label:22} one by one {one_by_one:5.2f} s | parallel {parallel:5.2f} s  -> {verdict}")


async def main():
    print("Running the speed check (takes about 30 seconds)...\n")

    # Test 1: MCP itself, with a tool that always takes exactly 1 second.
    path = Path(tempfile.gettempdir()) / "mcp_speed_test_server.py"
    path.write_text(TEST_SERVER, encoding="utf-8")
    async with Client(StdioServerParameters(command=sys.executable, args=[str(path)])) as client:
        await compare("1. MCP test tool", lambda i: client.call_tool("wait_one_second", {"n": i}))

    # Test 2: the real weather tool from server.py (needs the internet).
    async with AsyncExitStack() as stack:
        toolbox = await chat.connect_all(stack)
        await compare("2. Weather (internet)", lambda i: toolbox.call_tool("get_weather", {"city": CITIES[i]}))

    print("\nSend these lines to Claude.")


if __name__ == "__main__":
    asyncio.run(main())
