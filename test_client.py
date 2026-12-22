"""
STEP 1: A small client to test our server.

There is no AI yet, so WE choose which tool to call.
In Step 2 the LLM will make that choice.
"""

import asyncio
import sys
from pathlib import Path

from mcp import Client, StdioServerParameters

# This tells the client how to start our server.
server = StdioServerParameters(
    command=sys.executable,
    args=[str(Path(__file__).parent / "server.py")],
)


async def use_tool(client, name, inputs):
    print(f"\nCalling {name} with {inputs}")
    result = await client.call_tool(name, inputs)
    print("Result:", result.content[0].text)


async def main():
    async with Client(server) as client:
        # 1. Ask the server: "What tools do you have?"
        answer = await client.list_tools()
        print("TOOLS FOUND:")
        for tool in answer.tools:
            inputs = list(tool.input_schema.get("properties", {}))
            print(f"- {tool.name} {inputs}: {tool.description}")

        # 2. Use the tools.
        await use_tool(client, "get_weather", {"city": "Delhi"})
        await use_tool(client, "save_note", {"text": "Finish step 1 of my MCP project"})
        await use_tool(client, "read_notes", {})


asyncio.run(main())